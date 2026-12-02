"""The timing script's presets must set only settings this branch's runtime reads.

WebSettings.from_env reads RAG_<FIELD> for its declared fields and ignores every other
variable, so a preset key without a matching field silently leaves a run on the defaults. The
November copies of the script on jane/dev carried hira/testing's RAG_PASSAGE_CHARS and
RAG_MATCHING_SOURCE presets before this runtime had those fields, and nothing noticed.
"""
import pytest

from scripts import time_agent
from src.api.runtime import WebSettings


def every_preset_key():
    keys = set(time_agent.MAIN)
    for _, changes in time_agent.CONFIGS.values():
        keys |= set(changes)
    return sorted(keys)


def test_every_preset_key_is_a_setting_the_runtime_reads():
    fields = {"RAG_" + name.upper() for name in WebSettings.model_fields}
    assert [key for key in every_preset_key() if key not in fields] == []


def test_main_pins_this_branch_switches_off_and_13_is_12_plus_rewrite():
    assert time_agent.MAIN["RAG_QUERY_REWRITE"] == "false"
    assert time_agent.MAIN["RAG_SUBJECT_GATE"] == "false"
    twelve, thirteen = time_agent.CONFIGS["12"][1], time_agent.CONFIGS["13"][1]
    assert thirteen == {**twelve, "RAG_QUERY_REWRITE": "true"}


@pytest.mark.parametrize("preset,rewrite", [("12", False), ("13", True)])
def test_runtime_reads_a_preset_as_the_script_applies_it(monkeypatch, preset, rewrite):
    monkeypatch.setenv("RAG_QUERY_REWRITE", "true")  # a stale .env or shell value must not leak in
    monkeypatch.setenv("RAG_SUBJECT_GATE", "true")
    for key, value in {**time_agent.MAIN, **time_agent.CONFIGS[preset][1]}.items():
        monkeypatch.setenv(key, value)
    settings = WebSettings.from_env()
    assert (settings.query_rewrite, settings.subject_gate) == (rewrite, False)
    assert (settings.passage_chars, settings.context_passage_chars, settings.evidence_doc_limit,
            settings.max_tokens, settings.max_context_chars, settings.model_max_output_tokens,
            settings.critic_max_output_tokens, settings.repair_critic_output) == (
        6000, 6000, 5, 43000, 48000, 2048, 4096, True)
