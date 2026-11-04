"""The search query rewrite keeps to the words the query states.

Every word the rewrite adds is a guess the retrieval encoder then matches
against: "man washing" rewritten to "man washing clothes tutorial video"
ranks a laundry scene over the car wash the query found. Run on the served
model with the adapter the runtime installs, over every answer-phrase query
of the shipped evaluation corpus that names exactly one video.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import dspy
import pytest

from cogniverse_agents.search_agent import (
    QUERY_REWRITE_MAX_OUTPUT_TOKENS,
    SearchOptimizationModule,
)
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_foundation.dspy.lenient_json_adapter import LenientJSONAdapter

pytestmark = [pytest.mark.integration, pytest.mark.requires_lm]

from tests.agents.integration.conftest import skip_if_no_lm  # noqa: E402,F401

TRUTH = (
    Path(__file__).resolve().parents[3]
    / "data/testset/evaluation/sample_videos_retrieval_queries.json"
)
# Questions whose every word is framing: what remains after removing it is
# nothing, and the rewrite must still name something to search.
FRAMING_ONLY = (
    "Can you describe the video in detail?",
    "Can you describe the video content in detail?",
    "Can you describe what happens in the video?",
)
SAMPLES_PER_FRAMING_QUERY = 5


def _answer_phrases() -> list[str]:
    rows = json.loads(TRUTH.read_text())
    owners: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        owners[row["query"]].add(row["expected_videos"][0])
    return sorted(
        {
            row["query"]
            for row in rows
            if row["query_type"] == "answer_phrase" and len(owners[row["query"]]) == 1
        }
    )


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")))


@pytest.fixture(scope="module")
def rewrite():
    from tests.utils.hermetic_llm import MODEL, ensure_llm

    base = ensure_llm()
    if base is None:
        pytest.fail("the serving LM did not resolve; the rewrite runs on it")
    process_cache = dspy.cache
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    lm = create_dspy_lm(
        LLMEndpointConfig(
            model=f"openai/{MODEL}",
            api_base=base,
            temperature=0.1,
            max_tokens=QUERY_REWRITE_MAX_OUTPUT_TOKENS,
        )
    )
    lm.cache = False
    module = SearchOptimizationModule()

    def run(query: str) -> str:
        with dspy.context(lm=lm, adapter=LenientJSONAdapter()):
            return str(module(query=query, modality="video", top_k=10).enhanced_query)

    yield run
    dspy.cache = process_cache


def test_the_corpus_holds_the_answer_phrases_this_test_reads():
    assert len(_answer_phrases()) == 42


def test_answer_phrase_rewrites_add_no_word(rewrite):
    added = {}
    for query in _answer_phrases():
        extra = sorted(_words(rewrite(query)) - _words(query))
        if extra:
            added[query] = extra
    assert added == {}


def test_framing_only_questions_never_rewrite_to_nothing(rewrite):
    empty = [
        query
        for query in FRAMING_ONLY
        for _ in range(SAMPLES_PER_FRAMING_QUERY)
        if not rewrite(query).strip()
    ]
    assert empty == []
