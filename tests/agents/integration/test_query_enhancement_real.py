"""
Real integration tests for QueryEnhancementModule with real LLM inference.

Tests verify the DSPy-powered query enhancement actually expands and
enriches queries — not that the class initializes without error.
"""

import logging

import dspy
import pytest

from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from tests.utils.hermetic_llm import served_context_window

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.integration]

STUDENT_WINDOW = served_context_window("vllm_llm_student")


# Runtime gate via the requires_lm marker — see
# tests/agents/integration/conftest.py (an import-time skipif latches the
# pre-session-fixture endpoint state).
from tests.agents.integration.conftest import skip_if_no_lm  # noqa: F401


@pytest.fixture(scope="module")
def dspy_lm(ensure_host_ollama):
    """Module-scoped DSPy LM on the session's provisioned primary endpoint."""
    import json
    import os
    from pathlib import Path

    config_path = Path(os.environ["COGNIVERSE_CONFIG"])
    with open(config_path) as f:
        config = json.load(f)
    primary = config.get("llm_config", {}).get("primary", {})
    model = primary.get("model")
    api_base = primary.get("api_base")

    extra_body = None
    if model and ("qwen3" in model or "qwen-3" in model):
        extra_body = {"think": False}

    endpoint = LLMEndpointConfig(
        model=model,
        api_base=api_base,
        temperature=0.0,
        max_tokens=1000,
        extra_body=extra_body,
    )
    return create_dspy_lm(endpoint)


@pytest.fixture
def enhancement_module(dspy_lm, caplog):
    """QueryEnhancementModule (DSPy module, not the full A2A agent) on the
    session LM with the runtime's adapter; every test reaches the LM, so a
    fallback for a failed call fails the test."""
    from cogniverse_agents.query_enhancement_agent import QueryEnhancementModule
    from cogniverse_foundation.dspy import LenientJSONAdapter

    with (
        caplog.at_level(
            logging.WARNING, logger="cogniverse_agents.query_enhancement_agent"
        ),
        dspy.context(lm=dspy_lm, adapter=LenientJSONAdapter()),
    ):
        yield QueryEnhancementModule()
    assert [
        record.getMessage()
        for record in caplog.records
        if "reason=DSPy failure" in record.getMessage()
    ] == []


@skip_if_no_lm
def test_enhances_short_query(enhancement_module):
    """A single-word query is either rewritten by the LM or, when the LM
    echoes it, searched exactly as asked: never padded with words that change
    it."""
    result = enhancement_module.forward(query="cats")

    enhanced = result.enhanced_query
    assert (result.path_used, enhanced == "cats") in {
        ("lm", False),
        ("heuristic_fallback", True),
    }, (result.path_used, enhanced)
    assert "cat" in enhanced.lower(), enhanced


@skip_if_no_lm
def test_preserves_intent(enhancement_module):
    """Enhancement of 'machine learning tutorials' must keep ML semantics."""
    result = enhancement_module.forward(query="machine learning tutorials")

    enhanced = result.enhanced_query.lower()
    expansion = result.expansion_terms.lower()
    synonyms = result.synonyms.lower()

    all_output = f"{enhanced} {expansion} {synonyms}"

    ml_terms = [
        "machine learning",
        "ml",
        "deep learning",
        "neural",
        "algorithm",
        "model",
        "training",
        "learning",
    ]
    matched = [t for t in ml_terms if t in all_output]
    assert matched, (
        f"Enhanced output does not preserve ML intent. "
        f"enhanced_query={result.enhanced_query!r}, "
        f"expansion_terms={result.expansion_terms!r}, "
        f"synonyms={result.synonyms!r}"
    )


@skip_if_no_lm
def test_holdout_scoring_sends_one_request_per_distinct_input(
    enhancement_module, dspy_lm, monkeypatch
):
    """A served holdout repeats the same call; scoring it reaches the LM once
    per distinct input, as many times as scoring the distinct inputs alone."""
    from cogniverse_runtime.optimization_cli import (
        _query_enhancement_example,
        _query_enhancement_scores,
    )

    def _row(query: str, source_text: str) -> dict:
        return {
            "query": query,
            "source_text": source_text,
            "grounding_context": "",
            "enhanced_query": "",
            "expansion_terms": [],
            "synonyms": [],
            "context": [],
            "confidence": 0.0,
        }

    robots = _query_enhancement_example(
        _row(
            "find robots",
            "A humanoid robot assembles car parts on a factory floor while "
            "an engineer calibrates its servo motors.",
        )
    )
    reefs = _query_enhancement_example(
        _row(
            "coral reef footage",
            "Divers film bleached coral reefs and schools of parrotfish near "
            "the Great Barrier Reef.",
        )
    )
    requests = []
    send = dspy_lm.forward

    def _counted(*args, **kwargs):
        live_turn = kwargs["messages"][-1]["content"]
        requests.append(live_turn.split("\n")[1])
        return send(*args, **kwargs)

    monkeypatch.setattr(dspy_lm, "forward", _counted)

    _, distinct_rows = _query_enhancement_scores(enhancement_module, [robots, reefs])
    distinct_requests = list(requests)
    requests.clear()
    _, repeated_rows = _query_enhancement_scores(
        enhancement_module, [robots] * 4 + [reefs] * 2
    )

    assert (distinct_rows, repeated_rows) == (2, 6)
    assert requests == distinct_requests == ["find robots", "coral reef footage"]


_TOPICS = (
    "A humanoid robot assembles car doors on a factory floor while an "
    "engineer calibrates the servo motors in its wrist and records torque "
    "readings for the maintenance log. ",
    "Divers film bleached coral reefs and schools of parrotfish near the "
    "outer reef, measuring water temperature at each dive site. ",
    "A pastry chef laminates croissant dough, folding cold butter into the "
    "layers and resting the dough between turns in a walk-in fridge. ",
    "Volunteers restore a medieval stone bridge, replacing eroded mortar "
    "and photographing every arch before the river floods in spring. ",
)


def _long_record(index: int) -> dict:
    topic = _TOPICS[index % len(_TOPICS)]
    return {
        "query": f"clip {index} about {topic.split()[1]}",
        "source_text": f"Segment {index}. " + topic * 36,
        "grounding_context": "",
        "enhanced_query": f"clip {index} {topic.split()[1]} footage",
        "expansion_terms": [topic.split()[1], "footage"],
        "synonyms": ["video"],
        "context": ["documentary"],
        "confidence": 0.8,
        "reasoning": "The source text names the subject.",
    }


@pytest.fixture
def student_endpoint(dspy_lm):
    """The session's primary endpoint with the shipped primary reservation."""
    import json
    import os
    from pathlib import Path

    primary = json.loads(Path(os.environ["COGNIVERSE_CONFIG"]).read_text())[
        "llm_config"
    ]["primary"]
    shipped = json.loads(
        (Path(__file__).resolve().parents[3] / "configs" / "config.json").read_text()
    )["llm_config"]["primary"]
    return LLMEndpointConfig(
        model=primary["model"],
        api_base=primary["api_base"],
        temperature=0.0,
        max_tokens=shipped["max_tokens"],
    )


@skip_if_no_lm
def test_a_bounded_candidate_answers_where_sixteen_demos_overflow_the_student(
    dspy_lm, student_endpoint, caplog
):
    """Sixteen demonstrations with whole source texts, as BootstrapFewShot
    compiles them, overflow the served student's window: every call is
    refused and falls back. Bounded to the window the student publishes, the
    candidate keeps the longest prefix that fits and every call is answered
    by the LM under both the scoring and the serving adapter, inside the
    input budget by the student's own count."""
    from cogniverse_agents.query_enhancement_agent import QueryEnhancementModule
    from cogniverse_foundation.dspy import LenientJSONAdapter
    from cogniverse_runtime.optimization_cli import (
        _QUERY_ENHANCEMENT_INPUTS,
        _bound_candidate_demos,
        _query_enhancement_example,
        _student_demo_budget,
    )

    lm = create_dspy_lm(student_endpoint)
    demos = [_query_enhancement_example(_long_record(i)) for i in range(16)]
    calls = [
        {
            "query": "robot wrist calibration",
            "source_text": _TOPICS[0] * 6,
            "grounding_context": "",
        },
        {
            "query": "coral reef dives",
            "source_text": _TOPICS[1] * 3,
            "grounding_context": "",
        },
    ]
    unbounded = QueryEnhancementModule()
    unbounded.enhancer.predict.demos = list(demos)
    with (
        caplog.at_level(
            logging.WARNING, logger="cogniverse_agents.query_enhancement_agent"
        ),
        dspy.context(lm=lm, adapter=dspy.ChatAdapter()),
    ):
        refused = unbounded(**calls[0])
    assert refused.path_used == "heuristic_fallback"
    assert [
        record.getMessage().split(": ")[1]
        for record in caplog.records
        if "reason=DSPy failure" in record.getMessage()
    ] == ["ContextWindowExceededError"]
    caplog.clear()

    budget, count_tokens = _student_demo_budget(student_endpoint)
    assert (budget.context_window, budget.reserved_output) == (
        STUDENT_WINDOW,
        1000,
    )
    bounded = QueryEnhancementModule()
    bounded.enhancer.predict.demos = list(demos)
    [(kept, compiled)] = _bound_candidate_demos(
        bounded, budget=budget, count_tokens=count_tokens, inputs=calls
    ).values()
    assert (compiled, bounded.enhancer.predict.demos) == (16, demos[:kept])
    signature = bounded.enhancer.predict.signature
    adapters = (dspy.ChatAdapter(), LenientJSONAdapter())
    longest = [
        max(count_tokens(adapter.format(signature, demos[:n], call)) for call in calls)
        for adapter in adapters
        for n in (kept, kept + 1)
    ]
    # The kept prefix fits under both adapters; one more does not under at
    # least one of them.
    assert (
        longest[0] <= budget.input_budget,
        longest[2] <= budget.input_budget,
        max(longest[1], longest[3]) > budget.input_budget,
    ) == (True, True, True)

    answered = []
    with caplog.at_level(
        logging.WARNING, logger="cogniverse_agents.query_enhancement_agent"
    ):
        for adapter in adapters:
            with dspy.context(lm=lm, adapter=adapter):
                for call in calls:
                    before = len(lm.history)
                    result = bounded(
                        **{key: call[key] for key in _QUERY_ENHANCEMENT_INPUTS}
                    )
                    prompt_tokens = [
                        entry["usage"]["prompt_tokens"] for entry in lm.history[before:]
                    ]
                    answered.append(
                        (
                            result.path_used,
                            all(t <= budget.input_budget for t in prompt_tokens),
                        )
                    )
    assert answered == [("lm", True)] * 4
    assert [
        record.getMessage()
        for record in caplog.records
        if "reason=DSPy failure" in record.getMessage()
    ] == []


# Transcript lines as video sources carry them. The student's own tokenizer
# counts this text about a quarter higher than OpenAI's cl100k_base, which is
# what litellm counts a model it has no tokenizer for with.
_TRANSCRIPT = (
    "[00:01:23.456 --> 00:01:27.012] SPEAKER_01: the servo's torque reading "
    "was 4.37 N·m at 1,250 rpm, so we re-torqued it. "
)


def _transcript_record(index: int) -> dict:
    return {
        "query": f"servo torque clip {index}",
        "source_text": f"Segment {index}. " + _TRANSCRIPT * 18,
        "grounding_context": "",
        "enhanced_query": f"servo torque re-torque clip {index}",
        "expansion_terms": ["servo", "torque"],
        "synonyms": ["motor"],
        "context": ["maintenance"],
        "confidence": 0.8,
        "reasoning": "The transcript names the servo and its torque.",
    }


@skip_if_no_lm
def test_a_bounded_candidate_fits_the_student_by_the_student_s_own_count(
    dspy_lm, student_endpoint, caplog
):
    """Demonstrations whose source texts are transcripts, which the student's
    tokenizer counts well above cl100k_base. Bounded to the student's window,
    every call under the scoring and the serving adapter is answered by the
    LM, and the bound's count of each request sent is the prompt_tokens the
    student reports for it."""
    from cogniverse_agents.query_enhancement_agent import QueryEnhancementModule
    from cogniverse_foundation.dspy import LenientJSONAdapter
    from cogniverse_runtime.optimization_cli import (
        _QUERY_ENHANCEMENT_INPUTS,
        _bound_candidate_demos,
        _query_enhancement_example,
        _student_demo_budget,
    )

    lm = create_dspy_lm(student_endpoint)
    demos = [_query_enhancement_example(_transcript_record(i)) for i in range(16)]
    calls = [
        {
            "query": "servo re-torque",
            "source_text": _TRANSCRIPT * 6,
            "grounding_context": "",
        },
        {
            "query": "torque readings",
            "source_text": _TRANSCRIPT * 3,
            "grounding_context": "",
        },
    ]
    budget, count_tokens = _student_demo_budget(student_endpoint)
    assert (budget.context_window, budget.reserved_output) == (
        STUDENT_WINDOW,
        1000,
    )
    bounded = QueryEnhancementModule()
    bounded.enhancer.predict.demos = list(demos)
    [(kept, compiled)] = _bound_candidate_demos(
        bounded, budget=budget, count_tokens=count_tokens, inputs=calls
    ).values()
    assert compiled == 16
    assert 0 < kept < 16

    sent = []
    with caplog.at_level(
        logging.WARNING, logger="cogniverse_agents.query_enhancement_agent"
    ):
        for adapter in (dspy.ChatAdapter(), LenientJSONAdapter()):
            with dspy.context(lm=lm, adapter=adapter):
                for call in calls:
                    before = len(lm.history)
                    result = bounded(
                        **{key: call[key] for key in _QUERY_ENHANCEMENT_INPUTS}
                    )
                    sent.append(result.path_used)
                    for entry in lm.history[before:]:
                        prompt_tokens = entry["usage"]["prompt_tokens"]
                        assert count_tokens(entry["messages"]) == prompt_tokens
                        assert prompt_tokens <= budget.input_budget
    assert sent == ["lm"] * 4
    assert [
        record.getMessage()
        for record in caplog.records
        if "reason=DSPy failure" in record.getMessage()
    ] == []


@skip_if_no_lm
def test_an_overflowing_sub_query_is_cut_to_the_student_s_window_and_answered(
    dspy_lm, student_endpoint
):
    """A free-text prompt carrying more evidence than the student's window
    holds: sent as built it is refused and named a context overflow, the
    endpoint counting the prompt only as far as one token past its window;
    cut by the student's own count it is accepted, and that count is the
    prompt_tokens the student reports."""
    import litellm

    from cogniverse_foundation.config.routed_lm import (
        ContextWindowExceeded,
        classify_routed_failure,
    )
    from cogniverse_foundation.config.semantic_router import create_routed_lm
    from cogniverse_foundation.config.token_budget import (
        TokenBudget,
        cut_notice,
        fit_text,
    )
    from cogniverse_foundation.config.unified_config import SemanticRouterConfig

    instruction = "Say whether the evidence below mentions a servo. Evidence: "
    prompt = instruction + str(
        [{"segment_id": index, "text": _TRANSCRIPT * 2} for index in range(120)]
    )
    lm = create_dspy_lm(student_endpoint)

    with pytest.raises(litellm.ContextWindowExceededError) as refused:
        lm(prompt, cache=False)
    failure = classify_routed_failure(
        refused.value,
        tenant_id="acme:prod",
        tier="pro",
        routed_model="openai/cogniverse-classification",
    )
    assert type(failure) is ContextWindowExceeded
    assert (
        failure.status,
        failure.context_window,
        failure.prompt_tokens,
        failure.requested_output_tokens,
    ) == (400, STUDENT_WINDOW, STUDENT_WINDOW + 1, None)

    routed = create_routed_lm(
        endpoint=student_endpoint,
        config=SemanticRouterConfig(
            enabled=True, semantic_router_url="http://127.0.0.1:9/v1"
        ),
        tenant_id="acme:prod",
        tier="pro",
        call_site="orchestrator_agent",
    )
    allowance = routed.prompt_allowance()
    assert allowance.budget == TokenBudget(
        model=student_endpoint.model,
        context_window=STUDENT_WINDOW,
        reserved_output=1000,
    )
    assert allowance.tokens == STUDENT_WINDOW - 1000 - 32

    fitted = fit_text(prompt, allowance=allowance)
    kept = fitted.kept_chars
    assert fitted.total_chars == len(prompt)
    assert fitted.text == prompt[:kept] + cut_notice(kept, len(prompt))
    assert fitted.text.startswith(instruction)
    assert fitted.input_tokens <= allowance.tokens
    one_more = [
        {
            "role": "user",
            "content": prompt[: kept + 1] + cut_notice(kept + 1, len(prompt)),
        }
    ]
    assert allowance.count_tokens(one_more) > allowance.tokens

    before = len(lm.history)
    lm(fitted.text, cache=False)
    [entry] = lm.history[before:]
    assert entry["usage"]["prompt_tokens"] == fitted.input_tokens
