"""Subject-match gate on critic approval: code check, no model, no network."""
import json
import socket
from types import SimpleNamespace

import pytest

from src.agents.search_critic import EvidenceCritic
from src.contracts import Chunk, Evidence, GenerationRequest, Usage, UserContext
from src.retrieval.query_rewrite import mentions_subject, subject_anchors


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*_a, **_k): raise AssertionError('No network in gate tests')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket, 'create_connection', denied)


@pytest.mark.parametrize('question,expected,rejected', [
    ('What caused Acme EU vectorization requests to route to Asia during the March 15 incident?', ('Acme EU',), ('Asia', 'What')),
    ('Who signed the Halcyon Freight master services agreement?', ('Halcyon Freight',), ('Who',)),
    ('Which build did on-call revert to in OPS-4471 for KV_CACHE on v1.18.0?', ('OPS-4471', 'KV_CACHE', 'v1.18.0'), ()),
    ('If the demo tenant returns 429s and the Console dashboards are empty, what do we do?', (), ('If', 'Console')),
    ('how long are artifacts retained and who pays?', (), ()),
])
def test_subject_anchors_keep_named_subjects_and_drop_lone_capitalized_words(question, expected, rejected):
    found = subject_anchors(question)
    for item in expected:
        assert item in found
    for item in rejected:
        assert item not in found


def test_mentions_subject_is_token_based_and_case_insensitive():
    assert mentions_subject('ACME eu region policy cache', ('Acme EU',))
    assert mentions_subject('ticket ops-4471 closed', ('OPS-4471',))
    assert not mentions_subject('BetaCorp regional rehearsal', ('Acme EU',))
    assert not mentions_subject('anything', ())


def passage(doc, text, title=''):
    chunk = Chunk(chunk_id=f'{doc}:0:{len(text)}', doc_id=doc, source_type='docs', metadata_origin='synthetic',
                  text=text, title=title, start_char=0, end_char=len(text))
    return Evidence(citation_id=chunk.chunk_id, chunk=chunk, score=1, retrieval_method='bm25')


class Scripted:
    supports_structured_output = True

    def __init__(self, cite_doc, read_more=()):
        self.cite_doc, self.read_more = cite_doc, read_more

    def complete_structured(self, system, prompt, schema):
        payload = json.loads(prompt)
        cid = next(e['citation_id'] for e in payload['evidence'] if e['citation_id'].startswith(self.cite_doc + ':'))
        body = {'facts': [{'fact': 'Cause of the Acme EU routing incident', 'status': 'supported', 'citation_ids': [cid],
                           'claims': [{'citation_id': cid, 'statement': 'TTL mismatch routed requests to Asia.',
                                       'scope_reason': 'Incident cause stated.', 'answers_requested_fact': True}]}],
                'suggested_queries': [], 'suggested_sources': [], 'read_more_doc_ids': list(self.read_more),
                'clarification_question': None}
        return SimpleNamespace(text=json.dumps(body), truncated=False, stop_reason='end_turn',
                               usage=Usage(api_calls=1, input_tokens=100, output_tokens=40, estimated_cost_usd=0.0003))


QUESTION = 'What caused Acme EU vectorization requests to route to Asia during the March 15 incident?'
RIGHT = passage('acme-postmortem', 'Acme EU March 15 postmortem: policy-cache TTL mismatch routed requests to Asia.')
WRONG = passage('beta-rehearsal', 'November 20 regional rehearsal for BetaCorp: TTL mismatch routed requests to Asia.')


def request(*evidence):
    return GenerationRequest(question=QUESTION, evidence=evidence,
                             user=UserContext(user_id='t', allowed_doc_ids=frozenset(e.chunk.doc_id for e in evidence)))


def test_gate_downgrades_a_fact_cited_from_a_passage_about_another_subject_and_asks_to_search():
    decision, _ = EvidenceCritic(Scripted('beta-rehearsal', read_more=('beta-rehearsal',)), subject_gate=True).assess(request(RIGHT, WRONG))
    assert decision.sufficient is False
    assert decision.facts[0].status == 'missing' and decision.facts[0].citation_ids == ()
    assert decision.missing_facts == ('Cause of the Acme EU routing incident',)
    assert decision.read_more_doc_ids == () and decision.clarification_question is None
    assert decision.suggested_queries == ('Acme EU Cause of the Acme EU routing incident',)


def test_gate_passes_when_the_cited_passage_names_the_subject():
    decision, _ = EvidenceCritic(Scripted('acme-postmortem'), subject_gate=True).assess(request(RIGHT, WRONG))
    assert decision.sufficient is True and decision.facts[0].status == 'supported'


def test_gate_is_off_by_default_and_inert_without_anchors():
    decision, _ = EvidenceCritic(Scripted('beta-rehearsal')).assess(request(RIGHT, WRONG))
    assert decision.sufficient is True  # Deployed behavior unchanged when the gate is off.
    plain = GenerationRequest(question='what caused requests to route to asia?', evidence=(WRONG,),
                              user=UserContext(user_id='t', allowed_doc_ids=frozenset({'beta-rehearsal'})))
    decision, _ = EvidenceCritic(Scripted('beta-rehearsal'), subject_gate=True).assess(plain)
    assert decision.sufficient is True  # No named subject in the question: nothing to gate on.


def test_runtime_setting_reaches_the_critic():
    from src.api.runtime import FixtureProvider, FixtureRetriever, Runtime, WebSettings
    on = Runtime(WebSettings(mode='fixture', subject_gate=True), FixtureRetriever(), FixtureProvider())
    off = Runtime(WebSettings(mode='fixture'), FixtureRetriever(), FixtureProvider())
    assert on.agent.critic.subject_gate is True and off.agent.critic.subject_gate is False


def test_mentions_subject_tolerates_word_endings_but_not_identifiers():
    assert mentions_subject('the autoscaling design for dedicated capacity', ('predictive headroom autoscaler',)) is False
    assert mentions_subject('predictive headroom autoscaling for dedicated capacity', ('predictive headroom autoscaler',))
    assert mentions_subject('closed OPS-4472 yesterday', ('OPS-4471',)) is False


def test_generation_request_anchor_field_defaults_empty_and_is_not_sent_to_the_model():
    req = GenerationRequest(question=QUESTION, evidence=(RIGHT,),
                            user=UserContext(user_id='t', allowed_doc_ids=frozenset({'acme-postmortem'})))
    assert req.subject_anchors == ()
    provider = Scripted('acme-postmortem')
    captured = {}
    def spy(system, prompt, schema):
        captured['prompt'] = prompt
        return Scripted.complete_structured(provider, system, prompt, schema)
    provider.complete_structured = spy
    EvidenceCritic(provider, subject_gate=True).assess(req.model_copy(update={'subject_anchors': ('Acme EU routing',)}))
    assert 'subject_anchors' not in captured['prompt'] and 'Acme EU routing' not in captured['prompt']


def test_router_anchors_reach_the_critic_through_the_agent():
    from src.agents.routing import RewritingRouter
    from src.agents.search_agent import AgentConfig, SearchAgent
    from src.retrieval.query_rewrite import QueryRewriter
    from tests.test_agents import Critic, Generator, Search, decision, request as agent_request
    from tests.test_query_rewrite import ScriptedProvider

    class CapturingCritic(Critic):
        def assess(self, req, **kw):
            seen.append(tuple(req.subject_anchors))
            return super().assess(req)
    seen = []
    router = RewritingRouter(QueryRewriter(ScriptedProvider({'anchors': ['upload limit'], 'variants': ['upload limit policy']})))
    from tests.test_agents import evidence
    # Three round-one searches: the question, the variant and the anchors query.
    SearchAgent(Search([(evidence(text='Uploads supported'),), (evidence('b'),), (evidence('b'),)]), CapturingCritic([decision(True)]),
                Generator(), router=router, config=AgentConfig(max_cost_usd=1)).run(agent_request())  # the rewrite call costs money
    assert seen == [('upload limit',)]
