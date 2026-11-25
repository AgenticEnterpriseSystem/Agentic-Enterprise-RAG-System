"""Pre-retrieval query rewriting and its retrieval-only measurement; no model or network."""
import json
import socket
from types import SimpleNamespace

import pytest

from src.contracts import Chunk, Evidence, Usage
from src.evaluation import rewrite_retrieval
from src.retrieval.query_rewrite import (
    REWRITE_PROMPT, QueryRewrite, QueryRewriter, expand_queries, regex_anchors,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*_a, **_k): raise AssertionError('No network in rewrite tests')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket, 'create_connection', denied)


class ScriptedProvider:
    supports_structured_output = True

    def __init__(self, result):
        self.result, self.calls = result, []

    def complete_structured(self, system, prompt, schema):
        self.calls.append((system, json.loads(prompt), schema))
        return SimpleNamespace(text=json.dumps(self.result), truncated=False, stop_reason='end_turn',
                               usage=Usage(api_calls=1, input_tokens=300, output_tokens=60, estimated_cost_usd=0.0006))


@pytest.mark.parametrize('question,expected', [
    ('What caused Acme EU vectorization requests to route to Asia during the March 15 incident?',
     ('Acme EU', 'Asia', 'March 15')),
    ('Which build did on-call revert to in OPS-4471 for KV_CACHE on v1.18.0?', ('OPS-4471', 'v1.18.0', 'KV_CACHE')),
    ('how long are artifacts retained and who pays?', ()),
    ('Who signed the Halcyon Freight master services agreement?', ('Who', 'Halcyon Freight')),
])
def test_regex_anchors_extract_identifiers_without_a_model(question, expected):
    found = regex_anchors(question)
    for item in expected:
        if item == 'Who':
            assert 'Who' not in found  # A sentence opener is not an anchor.
        else:
            assert item in found
    assert len(found) <= 8


def test_expand_queries_keeps_the_question_first_dedupes_and_caps_at_route_limit():
    rewrite = QueryRewrite(anchors=('Acme EU', 'March 15'), variants=('acme eu routing asia incident',
                                                                        'Acme EU  routing Asia incident', 'policy cache ttl asia'))
    queries = expand_queries('Acme EU routing Asia incident', rewrite)
    # Variants equal to the question (ignoring case and spacing) collapse; the anchors query fills a slot.
    assert queries == ('Acme EU routing Asia incident', 'policy cache ttl asia', 'Acme EU March 15')
    full = QueryRewrite(anchors=('OPS-1',), variants=('a one', 'b two', 'c three'))
    assert expand_queries('the question', full) == ('the question', 'a one', 'b two', 'c three')  # cap drops anchors
    assert expand_queries('plain question') == ('plain question',)
    assert expand_queries('plain question', anchors=('OPS-1',)) == ('plain question', 'OPS-1')


def test_rewriter_sends_only_the_question_and_drops_anchors_not_in_it():
    provider = ScriptedProvider({'anchors': ['Halcyon Freight', 'Priya Natarajan'],
                                 'variants': ['Halcyon Freight MSA signature', 'Halcyon Freight contract signed by']})
    rewrite, usage = QueryRewriter(provider).rewrite('Who signed the Halcyon Freight master services agreement?')
    system, payload, schema = provider.calls[0]
    assert system == REWRITE_PROMPT and payload == {'question': 'Who signed the Halcyon Freight master services agreement?'}
    assert schema is QueryRewrite
    assert rewrite.anchors == ('Halcyon Freight',) and len(rewrite.variants) == 2
    assert usage.estimated_cost_usd == 0.0006


def test_rewriter_rejects_empty_or_oversized_questions_before_any_call():
    provider = ScriptedProvider({'anchors': [], 'variants': ['x']})
    for bad in ('', '   ', 'q' * 8001):
        with pytest.raises(ValueError):
            QueryRewriter(provider).rewrite(bad)
    assert not provider.calls


class FakeRetriever:
    """Returns documents whose ids contain any query word; exercises fusion across arms."""
    def __init__(self, docs):
        self.docs = docs
        self.doc_ids = tuple(docs)

    def search(self, request):
        words = set(request.query.lower().replace('-', ' ').split())
        hits = [d for d in self.docs if words & set(d.lower().replace('-', ' ').split('_'))]
        return tuple(Evidence(citation_id=f'{d}:0:4', score=1, retrieval_method='bm25',
                              chunk=Chunk(chunk_id=f'{d}:0:4', doc_id=d, source_type='docs', metadata_origin='synthetic',
                                          text='text', start_char=0, end_char=4)) for d in hits[:request.top_k])


def test_arm_queries_and_scoring_measure_what_each_arm_adds():
    retriever = FakeRetriever(['ops_4471_runbook', 'retention_policy', 'unrelated'])
    from src.contracts import UserContext
    user = UserContext(user_id='t', allowed_doc_ids=frozenset(retriever.doc_ids))
    question = 'what happened in OPS-4471'
    rewrite = QueryRewrite(anchors=('OPS-4471',), variants=('ops 4471 runbook',))
    assert rewrite_retrieval.arm_queries('original', question, rewrite) == (question,)
    assert rewrite_retrieval.arm_queries('regex', question, None) == (question, 'OPS-4471')
    assert rewrite_retrieval.arm_queries('rewrite', question, rewrite)[1] == 'ops 4471 runbook'
    assert rewrite_retrieval.arm_queries('rewrite', question, None) == (question,)
    docs, pool = rewrite_retrieval.fused_ranking(retriever, user, rewrite_retrieval.arm_queries('rewrite', question, rewrite), top_k=5)
    assert 'ops_4471_runbook' in docs and 'unrelated' not in pool
    row = rewrite_retrieval.score({'ops_4471_runbook'}, docs, pool)
    assert row['any@5'] and row['all@5'] and row['recall@5'] == 1 and row['pool_any']
    rows = {'q1': {'question_type': 'basic', 'original': rewrite_retrieval.score({'ops_4471_runbook'}, [], set()),
                   'rewrite': row}}
    summary = rewrite_retrieval.summarize(rows)
    assert summary['original']['any@5'] == 0 and summary['rewrite']['any@5'] == 1
    assert summary['rewrite']['paired_recall@5'] == {'improved': 1, 'worsened': 0, 'unchanged': 0}
    assert summary['rewrite']['by_type_any@5'] == {'basic': 1}


def test_cli_refuses_tuning_splits_and_existing_output(tmp_path):
    with pytest.raises(SystemExit):
        rewrite_retrieval.main(['--split', 'final', '--rewrites', str(tmp_path / 'r.json'), '--output', str(tmp_path / 'o.json')])
    existing = tmp_path / 'o.json'; existing.write_text('{}')
    with pytest.raises(SystemExit):
        rewrite_retrieval.main(['--rewrites', str(tmp_path / 'r.json'), '--output', str(existing)])
    with pytest.raises(SystemExit):  # --live needs model, budget and prices
        rewrite_retrieval.main(['--live', '--rewrites', str(tmp_path / 'r.json'), '--output', str(tmp_path / 'new.json')])


def test_rewriting_router_fans_out_in_round_one_and_defers_to_feedback_later():
    from src.agents.routing import RewritingRouter
    from src.contracts import CriticDecision, SearchRequest, UserContext
    provider = ScriptedProvider({'anchors': ['OPS-4471'], 'variants': ['ops 4471 rollback build', 'on-call revert OPS-4471']})
    router = RewritingRouter(QueryRewriter(provider))
    request = SearchRequest(query='Which build did on-call revert to in OPS-4471?',
                            user=UserContext(user_id='t', allowed_doc_ids=frozenset({'d'})), top_k=5, source_types=('jira',))
    route, usage = router.route(request, None, {})
    assert route.text_queries == ('Which build did on-call revert to in OPS-4471?', 'ops 4471 rollback build',
                                  'on-call revert OPS-4471', 'OPS-4471')
    assert route.source_types == ('jira',) and usage.estimated_cost_usd == 0.0006 and len(provider.calls) == 1
    feedback = CriticDecision(sufficient=False, confidence=0, reason='missing', missing_facts=('build',),
                              suggested_queries=('OPS-4471 reverted build version',))
    later, later_usage = router.route(request, feedback, {})
    assert later.text_queries == ('OPS-4471 reverted build version',) and later_usage.estimated_cost_usd == 0
    assert len(provider.calls) == 1  # No second rewrite once the critic has spoken.


def test_rewriting_router_falls_back_to_the_verbatim_question_when_the_rewrite_fails():
    from src.agents.routing import RewritingRouter
    from src.agents.search_critic import AgentError
    from src.contracts import SearchRequest, UserContext

    class Failing:
        def rewrite(self, question):
            raise AgentError('bad', Usage(api_calls=1, estimated_cost_usd=0.0002), code='invalid_schema')
    request = SearchRequest(query='plain question', user=UserContext(user_id='t', allowed_doc_ids=frozenset({'d'})), top_k=5)
    route, usage = RewritingRouter(Failing()).route(request, None, {})
    assert route.text_queries == ('plain question',) and usage.estimated_cost_usd == 0.0002


def test_runtime_setting_installs_the_rewriting_router_only_when_enabled():
    from src.agents.routing import RewritingRouter, TextRouter
    from src.api.runtime import FixtureProvider, FixtureRetriever, Runtime, WebSettings
    on = Runtime(WebSettings(mode='fixture', query_rewrite=True), FixtureRetriever(), FixtureProvider())
    off = Runtime(WebSettings(mode='fixture'), FixtureRetriever(), FixtureProvider())
    assert isinstance(on.agent.router, RewritingRouter) and isinstance(off.agent.router, TextRouter)
    assert WebSettings.model_fields['query_rewrite'].default is False
