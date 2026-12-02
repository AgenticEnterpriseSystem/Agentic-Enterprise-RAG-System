"""Experiment options on hira/testing: excerpt size, read-more size/off, clarification off,
the matching-source critic rule. Each default keeps main's behaviour."""
import pytest

from src.agents.search_agent import AgentConfig, SearchAgent
from src.agents.search_critic import MATCHING_SOURCE_RULE, SYSTEM_PROMPT, EvidenceCritic
from src.contracts import Answer, Chunk, Evidence, SearchRequest, UserContext
from src.retrieval.hybrid import HybridConfig, HybridRetriever
from tests.test_agents import ZERO, Critic, decision

USER = UserContext(user_id="jane", allowed_doc_ids=frozenset({"a", "b"}))
DOC = "".join(f"Sentence {i} about the gateway. " for i in range(800))  # ~24,000 characters


def hit(doc="a", start=0, end=None, text=None):
    text = text if text is not None else DOC[start:end]
    end = start + len(text)
    key = f"{doc}:{start}:{end}"
    return Evidence(citation_id=key, chunk=Chunk(chunk_id=key, doc_id=doc, source_type="docs",
                    text=text, start_char=start, end_char=end), score=1, retrieval_method="hybrid")


class Ranked:
    """One retriever of a hybrid pair: fixed results, and the whole document by ID."""
    doc_ids = ["a", "b"]

    def __init__(self, items):
        self.items = items

    def search(self, request):
        return self.items

    def full_text(self, doc_id):
        return DOC


def test_passage_chars_recuts_returned_results_around_the_match():
    match = hit(start=12000, end=12500)
    plain = HybridRetriever(Ranked((match,)), Ranked(()), config=HybridConfig())
    wide = HybridRetriever(Ranked((match,)), Ranked(()), config=HybridConfig(passage_chars=6000))
    request = SearchRequest(query="gateway", user=USER, top_k=5)
    assert plain.search(request)[0].chunk.text == match.chunk.text
    (result,) = wide.search(request)
    chunk = result.chunk
    assert chunk.end_char - chunk.start_char == 6000 == len(chunk.text)
    assert chunk.start_char <= 12000 and chunk.end_char >= 12500
    assert chunk.text == DOC[chunk.start_char:chunk.end_char]
    assert result.citation_id == f"a:{chunk.start_char}:{chunk.end_char}"


def test_passage_chars_keeps_an_excerpt_whose_offsets_are_not_the_whole_document():
    odd = hit(start=0, text="Not the indexed document text.")
    wide = HybridRetriever(Ranked((odd,)), Ranked(()), config=HybridConfig(passage_chars=6000))
    assert wide.search(SearchRequest(query="gateway", user=USER))[0].chunk == odd.chunk


class Expanding:
    """Search results plus a read-more that records its size."""
    doc_ids = ["a"]

    def __init__(self):
        self.read_sizes, self.searches = [], 0

    def search(self, request):
        self.searches += 1
        return (hit(start=0, end=3000),) if self.searches == 1 else (hit("b", text="Other."),)

    def read_more(self, request, anchors, *, max_chars):
        self.read_sizes.append(max_chars)
        return (hit(start=2800, end=2800 + max_chars),)


class Generator:
    def generate(self, request):
        return Answer(status="answered", text="Answer.", citation_ids=(request.evidence[0].citation_id,)), ZERO


def run(config, decisions):
    retriever = Expanding()
    agent = SearchAgent(retriever, Critic(decisions), Generator(), config=config)
    response = agent.run(SearchRequest(query="What is the gateway limit?", user=USER))
    return response, retriever


@pytest.mark.parametrize("chars,expected", [(3000, [3000]), (6000, [6000]), (0, [])])
def test_read_more_size_and_off_switch(chars, expected):
    wants_more = decision(False, missing_facts=("Limit",), read_more_doc_ids=("a",),
                          suggested_queries=("gateway limit value",))
    response, retriever = run(AgentConfig(max_rounds=2, read_more_chars=chars), [wants_more, decision(True)])
    assert retriever.read_sizes == expected
    assert retriever.searches == (1 if expected else 2)  # Off: the follow-up is a new search.
    assert response.answer.status == "answered"


def test_clarification_off_keeps_searching_instead_of_asking():
    ambiguous = decision(False, missing_facts=("Which incident",), clarification_question="Which incident?",
                         suggested_queries=("gateway incident March",))
    asked, _ = run(AgentConfig(max_rounds=2), [ambiguous])
    assert asked.trace.stop_reason == "clarification"
    searched, retriever = run(AgentConfig(max_rounds=2, clarification=False), [ambiguous, decision(True)])
    assert searched.trace.stop_reason == "sufficient" and retriever.searches == 2


def test_matching_source_rule_is_appended_and_keeps_the_native_checklist():
    plain = EvidenceCritic(object())
    strict = EvidenceCritic(object(), matching_source=True)
    assert plain.system_prompt == SYSTEM_PROMPT
    assert strict.system_prompt == SYSTEM_PROMPT + MATCHING_SOURCE_RULE
    assert plain.native_prompt and strict.native_prompt
    assert not EvidenceCritic(object(), system_prompt="Custom.", matching_source=True).native_prompt


def test_web_settings_read_the_experiment_options(monkeypatch):
    from src.api.runtime import WebSettings
    for name, value in {"PASSAGE_CHARS": "6000", "READ_MORE_CHARS": "0", "CLARIFICATION": "false",
                        "MATCHING_SOURCE": "true"}.items():
        monkeypatch.setenv("RAG_" + name, value)
    settings = WebSettings.from_env()
    assert (settings.passage_chars, settings.read_more_chars, settings.clarification,
            settings.matching_source) == (6000, 0, False, True)
    assert settings.hybrid_config().passage_chars == 6000
    defaults = WebSettings()
    assert (defaults.passage_chars, defaults.read_more_chars, defaults.clarification,
            defaults.matching_source) == (6000, 3000, True, False)
    monkeypatch.setenv('RAG_PASSAGE_CHARS', 'off')
    assert WebSettings.from_env().passage_chars is None


def test_over_long_critic_reply_is_repaired_instead_of_rejected():
    import json
    from src.agents.search_critic import AgentError
    from src.contracts import GenerationRequest
    from src.generation.generator import Completion

    item = hit(start=0, end=2000)
    cid = item.citation_id
    claim = {"citation_id": cid, "statement": "Limit is 10.", "scope_reason": "Same gateway.",
             "answers_requested_fact": True}
    reply = {"facts": [{"fact": "Limit", "claims": [claim, {**claim, "answers_requested_fact": False}, claim],
                        "status": "supported", "citation_ids": [cid] * 8}],
             "suggested_queries": [], "suggested_sources": [], "read_more_doc_ids": []}

    class Provider:
        supports_structured_output = True

        def complete_structured(self, system, prompt, schema):
            return Completion(json.dumps(reply), ZERO)

    request = GenerationRequest(question="What is the gateway limit?", user=USER, evidence=(item,))
    with pytest.raises(AgentError) as rejected:
        EvidenceCritic(Provider()).assess(request)
    assert rejected.value.code == "invalid_schema"  # main's behaviour
    decision, _ = EvidenceCritic(Provider(), repair_output=True).assess(request)
    (fact,) = decision.facts
    assert decision.sufficient and fact.status == "supported" and len(fact.claims) == 2
    assert all(c.answers_requested_fact for c in fact.claims) and fact.citation_ids == (cid,)


def test_repair_marks_a_supported_fact_without_any_citation_missing():
    from src.agents.search_critic import repair_assessment
    data, fixed = repair_assessment({"facts": [{"fact": " ", "claims": [], "status": "supported",
                                                "citation_ids": []}]})
    assert data["facts"][0]["status"] == "missing" and data["facts"][0]["fact"] == "Requested fact"
    assert fixed == {"supported_without_citation", "empty_text"}


def test_context_passage_size_reaches_the_critic_and_defaults_to_3000():
    from src.agents.context import select_shared_context
    from src.contracts import GenerationRequest
    from src.retrieval.passages import context_passage_size

    long_hit = hit(start=0, end=6000)
    request = GenerationRequest(question="gateway limit", user=USER, evidence=(long_hit,))
    shared = lambda: select_shared_context(request, 48000, {long_hit.citation_id}, document_limit=5)[0]
    assert len(shared()[0].chunk.text) == 3000  # main: every excerpt trimmed to 3,000
    with context_passage_size(6000):
        assert len(shared()[0].chunk.text) == 6000
    assert len(shared()[0].chunk.text) == 3000  # reset after the run


def test_agent_applies_its_context_passage_size_for_one_run():
    class Wide(Expanding):
        def search(self, request):
            self.searches += 1
            return (hit(start=0, end=6000),)

    class Seen(Critic):
        def assess(self, request):
            self.sizes = [len(e.chunk.text) for e in request.evidence]
            return super().assess(request)

    for chars, expected in ((None, [3000]), (6000, [6000])):
        critic = Seen([decision(True)])
        config = AgentConfig(max_rounds=1, evidence_doc_limit=5, max_tokens=43000, max_context_chars=48000,
                             critic_max_output_tokens=4096, generation_max_output_tokens=2048,
                             context_passage_chars=chars)
        SearchAgent(Wide(), critic, Generator(), config=config).run(SearchRequest(query="gateway limit", user=USER))
        assert critic.sizes == expected


def test_omitted_claims_become_a_missing_fact_instead_of_an_error():
    import json
    from src.agents.search_critic import AgentError
    from src.contracts import GenerationRequest
    from src.generation.generator import Completion

    item = hit(start=0, end=2000)
    reply = {"facts": [{"fact": "Limit", "claims": [], "status": "supported", "citation_ids": [item.citation_id]}],
             "suggested_queries": ["gateway limit value"], "suggested_sources": [], "read_more_doc_ids": []}

    class Provider:
        supports_structured_output = True

        def complete_structured(self, system, prompt, schema):
            return Completion(json.dumps(reply), ZERO)

    request = GenerationRequest(question="What is the gateway limit?", user=USER, evidence=(item,))
    with pytest.raises(AgentError) as rejected:
        EvidenceCritic(Provider()).assess(request)
    assert rejected.value.code == "missing_claims"  # main's behaviour
    decision_, _ = EvidenceCritic(Provider(), repair_output=True).assess(request)
    assert not decision_.sufficient and decision_.facts[0].status == "missing"
