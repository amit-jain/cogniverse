"""ClaimExtractor must bind the per-tenant LM, not the ambient one."""

from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import dspy
import pytest

from cogniverse_agents.graph.claim_extractor import ClaimExtractor
from cogniverse_agents.graph.graph_schema import Mention

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class _CapturingModule:
    """Records the active ``dspy.settings.lm`` at invocation time."""

    def __init__(self) -> None:
        self.captured_lm: object = None
        self.call_count: int = 0

    def __call__(self, **_):
        self.captured_lm = dspy.settings.lm
        self.call_count += 1
        return MagicMock(claims=[])


def test_per_tenant_lm_wraps_module_call() -> None:
    sentinel = MagicMock(name="per_tenant_lm")
    ambient = MagicMock(name="ambient_global_lm")
    extractor = ClaimExtractor(llm_config=MagicMock())
    extractor._cot_module = _CapturingModule()

    with dspy.context(lm=ambient):
        # Patch where the ingest path binds the factory (semantic_router
        # imports the name at module level) — patching llm_factory only
        # works if this test happens to trigger semantic_router's first
        # import, which made the result depend on test order.
        with patch(
            "cogniverse_foundation.config.semantic_router.create_budgeted_dspy_lm",
            return_value=sentinel,
        ):
            extractor._invoke(
                text="some short text",
                entity_hints=["Alice"],
                modality_hint="text",
                tenant_id="acme",
                source_doc_id="doc1",
                segment_anchor=_anchor(),
            )

    assert extractor._cot_module.call_count == 1
    assert extractor._cot_module.captured_lm is sentinel, (
        f"Expected per-tenant LM; got {extractor._cot_module.captured_lm!r}"
    )


def test_no_llm_config_falls_through_to_ambient() -> None:
    ambient = MagicMock(name="ambient_global_lm")
    extractor = ClaimExtractor(llm_config=None)
    extractor._cot_module = _CapturingModule()

    with dspy.context(lm=ambient):
        extractor._invoke(
            text="hi",
            entity_hints=[],
            modality_hint="text",
            tenant_id="acme",
            source_doc_id="doc1",
            segment_anchor=_anchor(),
        )

    assert extractor._cot_module.captured_lm is ambient


class _ClaimsModule:
    """Returns a fixed claims list, mimicking a real LM's loose output."""

    def __init__(self, claims: list[dict]) -> None:
        self._claims = claims

    def __call__(self, **_):
        return dspy.Prediction(claims=self._claims)


def _anchor() -> Mention:
    return Mention(
        source_doc_id="doc1",
        segment_id="seg1",
        ts_start=0.0,
        ts_end=1.0,
        modality="text",
        evidence_span="Marie Curie was born in Warsaw",
    )


def test_numeric_confidence_forms_are_stored_as_their_level() -> None:
    """A level written as a number string or a percentage is stored as the
    level whose band holds it: "0.9" and "85%" are both high."""
    text = "Marie Curie was born in Warsaw, Poland."
    extractor = ClaimExtractor(llm_config=None)
    extractor._cot_module = _ClaimsModule(
        [
            {
                "subject": "Marie Curie",
                "predicate": "born_in",
                "object": "Warsaw",
                "confidence": "0.9",
                "evidence_span": "Marie Curie was born in Warsaw",
            },
            {
                "subject": "Marie Curie",
                "predicate": "born_in",
                "object": "Poland",
                "confidence": "85%",
                "evidence_span": "born in Warsaw, Poland",
            },
        ]
    )

    edges = extractor.extract(
        text=text,
        entity_hints=["Marie Curie"],
        modality_hint="text",
        segment_anchor=_anchor(),
        tenant_id="acme:acme",
        source_doc_id="doc1",
    )

    assert [e.confidence for e in edges] == [0.9, 0.9]
    assert [e.target for e in edges] == ["Warsaw", "Poland"]


LEVEL_CASES = [
    ("high", 0.9),
    ("medium", 0.5),
    ("low", 0.1),
    (" High ", 0.9),
    # The values one Sorbonne claim took across three runs of one prompt.
    (0.9, 0.9),
    (0.95, 0.9),
    (0.97, 0.9),
    (0.7, 0.9),
    (0.69, 0.5),
    (0.6, 0.5),
    (0.3, 0.5),
    (0.29, 0.1),
    (0.2, 0.1),
    ("not sure", 0.9),
]


def test_each_confidence_form_is_stored_as_its_level() -> None:
    text = "Marie Curie was born in Warsaw."
    extractor = ClaimExtractor(llm_config=None)
    extractor._cot_module = _ClaimsModule(
        [
            {
                "subject": "Marie Curie",
                "predicate": "born_in",
                "object": f"place {i}",
                "confidence": raw,
                "evidence_span": "Marie Curie was born in Warsaw",
            }
            for i, (raw, _) in enumerate(LEVEL_CASES)
        ]
    )

    edges = extractor.extract(
        text=text,
        entity_hints=["Marie Curie"],
        modality_hint="text",
        segment_anchor=_anchor(),
        tenant_id="acme:acme",
        source_doc_id="doc1",
    )

    assert [(e.target, e.confidence) for e in edges] == [
        (f"place {i}", stored) for i, (_, stored) in enumerate(LEVEL_CASES)
    ]


def test_the_claim_prompt_asks_for_one_of_three_levels() -> None:
    from cogniverse_agents.graph.dspy_signatures import ClaimExtractionSignature

    desc = ClaimExtractionSignature.output_fields["claims"].json_schema_extra["desc"]

    assert (
        '"evidence_span": str, "confidence": "high" | "medium" | "low"} dicts. '
        'confidence is "high" when text_segment states the claim outright, '
        '"medium" when it implies the claim, "low" when the claim goes beyond '
        "it. Predicate"
    ) in desc


def test_non_string_claim_fields_coerce_or_drop_instead_of_crashing() -> None:
    """LMs emit JSON scalars where the signature asks for strings ("object":
    1867 for born_in). A numeric subject/object must keep its text form and
    the claim must survive; list/dict/bool/None fields drop only that claim.
    Any non-string used to crash the whole segment's edge build with
    AttributeError, and ingestion's KG stage swallowed it — the document
    lost its entire graph while the ingest reported success."""
    text = "Marie Curie was born in 1867. Radium glows."
    extractor = ClaimExtractor(llm_config=None)
    extractor._cot_module = _ClaimsModule(
        [
            {
                "subject": "Marie Curie",
                "predicate": "born_in",
                "object": 1867,
                "evidence_span": "Marie Curie was born in 1867",
            },
            {
                "subject": "Marie Curie",
                "predicate": "born_in",
                "object": "Warsaw",
                "evidence_span": 99999,
            },
            {"subject": ["Radium"], "predicate": "born_in", "object": "light"},
            {"subject": "Radium", "predicate": {"r": "born_in"}, "object": "light"},
            {"subject": "Radium", "predicate": "born_in", "object": True},
            {"subject": None, "predicate": "born_in", "object": "light"},
        ]
    )

    edges = extractor.extract(
        text=text,
        entity_hints=["Marie Curie"],
        modality_hint="text",
        segment_anchor=_anchor(),
        tenant_id="acme:acme",
        source_doc_id="doc1",
    )

    assert [(e.source, e.relation, e.target) for e in edges] == [
        ("Marie Curie", "born_in", "1867"),
        ("Marie Curie", "born_in", "Warsaw"),
    ]
    # "99999" appears nowhere in the text, so the evidence falls back to
    # the leading span of the segment text.
    assert edges[1].evidence_span == text


def test_out_of_range_and_missing_confidence_are_stored_as_high() -> None:
    """A number above 1 saturates into the high band; a missing level is
    high."""
    text = "Marie Curie discovered radium."
    extractor = ClaimExtractor(llm_config=None)
    extractor._cot_module = _ClaimsModule(
        [
            {
                "subject": "Marie Curie",
                "predicate": "born_in",
                "object": "Warsaw",
                "confidence": 1.5,
            },
            {
                "subject": "Marie Curie",
                "predicate": "born_in",
                "object": "Paris",
            },
        ]
    )

    edges = extractor.extract(
        text=text,
        entity_hints=["Marie Curie"],
        modality_hint="text",
        segment_anchor=_anchor(),
        tenant_id="acme:acme",
        source_doc_id="doc1",
    )

    assert [e.confidence for e in edges] == [0.9, 0.9]


class _StaticResponse:
    def __init__(self, content: str, finish_reason: str) -> None:
        self.choices = [
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(
                    content=content,
                    reasoning_content=None,
                    tool_calls=None,
                    provider_specific_fields={},
                ),
            )
        ]
        self.usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        self.model = "dummy/static"
        self._hidden_params = {}

    def __getitem__(self, key: str):
        return getattr(self, key)


class _StaticCompletionLM(dspy.LM):
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        super().__init__(
            "openai/static",
            temperature=0.0,
            max_tokens=1000,
            cache=False,
            num_retries=0,
        )
        self._response = _StaticResponse(content, finish_reason)

    def forward(self, prompt=None, messages=None, **kwargs):
        del prompt, messages, kwargs
        return self._response


def test_signature_contract_is_reasoning_plus_claims_only() -> None:
    from cogniverse_agents.graph.claim_extractor import (
        CLAIM_EXTRACTION_MAX_CLAIMS,
        CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS,
        CLAIM_EXTRACTION_REASONING_TOKENS,
        CLAIM_EXTRACTION_TOKENS_PER_CLAIM,
    )
    from cogniverse_agents.graph.dspy_signatures import ClaimExtractionSignature

    assert list(ClaimExtractionSignature.output_fields.keys()) == ["claims"]
    assert list(
        dspy.ChainOfThought(ClaimExtractionSignature).predict.signature.output_fields
    ) == [
        "reasoning",
        "claims",
    ]
    assert CLAIM_EXTRACTION_MAX_CLAIMS == 4
    assert CLAIM_EXTRACTION_TOKENS_PER_CLAIM == 224
    assert CLAIM_EXTRACTION_REASONING_TOKENS == 256
    assert CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS == 1152
    assert (
        "Return at most four claims."
        in ClaimExtractionSignature.output_fields["claims"].json_schema_extra["desc"]
    )
    assert (
        "claims is the final output field."
        in ClaimExtractionSignature.output_fields["claims"].json_schema_extra["desc"]
    )
    assert (
        "evidence_span must be a verbatim substring"
        in ClaimExtractionSignature.output_fields["claims"].json_schema_extra["desc"]
    )


def test_output_budget_is_clamped_to_contract_cap() -> None:
    """The LM budget is derived from the four-claim contract."""
    from cogniverse_agents.graph.claim_extractor import (
        CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS,
        ClaimExtractor,
    )
    from cogniverse_foundation.config.unified_config import LLMEndpointConfig

    capped = LLMEndpointConfig(model="openai/auto", max_tokens=1000)
    extractor = ClaimExtractor(llm_config=capped)
    assert extractor._llm_config.max_tokens == CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS
    assert extractor._llm_config.model == "openai/auto"

    roomy = LLMEndpointConfig(model="openai/auto", max_tokens=8000)
    assert ClaimExtractor(llm_config=roomy)._llm_config.max_tokens == (
        CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS
    )
    assert ClaimExtractor(llm_config=None)._llm_config is None


def test_extraction_decodes_greedily_regardless_of_tenant_temperature() -> None:
    """Sampling temperatures let the model mis-attribute claim subjects (a 4B
    model at 0.1 swaps the SPO subject on real transcript segments), so the
    extractor pins its decoding temperature to 0.0 while carrying every other
    endpoint field through unchanged."""
    from cogniverse_agents.graph.claim_extractor import (
        CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS,
        ClaimExtractor,
    )
    from cogniverse_foundation.config.unified_config import LLMEndpointConfig

    sampled = LLMEndpointConfig(
        model="openai/auto",
        api_base="http://llm.test:8000/v1",
        temperature=0.1,
        max_tokens=8000,
    )
    extractor = ClaimExtractor(llm_config=sampled)
    assert extractor._llm_config.temperature == 0.0
    assert extractor._llm_config.model == "openai/auto"
    assert extractor._llm_config.api_base == "http://llm.test:8000/v1"
    assert extractor._llm_config.max_tokens == CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS

    greedy = LLMEndpointConfig(model="openai/auto", temperature=0.0, max_tokens=8000)
    greedy_extractor = ClaimExtractor(llm_config=greedy)
    assert greedy_extractor._llm_config.temperature == 0.0
    assert greedy_extractor._llm_config.max_tokens == CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS


_CUT_REASONING = "[[ ## reasoning ## ]]\nThe segment has two claims and the first"
_CUT_FIRST_CLAIM = (
    "[[ ## reasoning ## ]]\n"
    "The segment has one claim.\n\n"
    "[[ ## claims ## ]]\n"
    '[{"subject":"Marie Curie","predicate":"discovered",'
    '"object":"radium","evidence_span":"Marie Curie disc'
)
_CUT_SECOND_CLAIM = (
    "[[ ## reasoning ## ]]\n"
    "The segment has two claims.\n\n"
    "[[ ## claims ## ]]\n"
    '[{"subject":"Marie Curie","predicate":"discovered",'
    '"object":"radium","evidence_span":"Marie Curie discovered radium",'
    '"confidence":"medium"},\n'
    ' {"subject":"Marie Curie","predicate":"won","object":"Nobel Prize",'
    '"evidence_span":"won the Nob'
)


def _extract_from_capped_completion(content: str):
    from cogniverse_agents.graph.claim_extractor import ClaimExtractor
    from cogniverse_foundation.config.unified_config import LLMEndpointConfig

    lm = _StaticCompletionLM(content, finish_reason="length")
    extractor = ClaimExtractor(
        llm_config=LLMEndpointConfig(model="openai/auto", max_tokens=512)
    )
    with patch(
        "cogniverse_foundation.config.semantic_router.create_budgeted_dspy_lm",
        return_value=lm,
    ):
        return extractor.extract(
            text="Marie Curie discovered radium and won the Nobel Prize.",
            entity_hints=["Marie Curie", "radium", "Nobel Prize"],
            modality_hint="text",
            segment_anchor=_anchor(),
            tenant_id="acme:acme",
            source_doc_id="doc1",
        )


@pytest.mark.parametrize("content", [_CUT_REASONING, _CUT_FIRST_CLAIM])
def test_completion_capped_before_any_whole_claim_raises_with_source_and_segment(
    content: str,
) -> None:
    with pytest.raises(
        RuntimeError,
        match=(
            r"^Claim extraction failed for source 'doc1' segment 'seg1': "
            r"LM response hit max_tokens for source 'doc1' segment 'seg1'$"
        ),
    ):
        _extract_from_capped_completion(content)


def test_completion_capped_inside_a_claim_keeps_the_claims_before_it() -> None:
    edges = _extract_from_capped_completion(_CUT_SECOND_CLAIM)

    assert [
        (e.source, e.relation, e.target, e.evidence_span, e.confidence) for e in edges
    ] == [("Marie Curie", "discovered", "radium", "Marie Curie discovered radium", 0.5)]


def test_claims_before_cut_reads_whole_objects_only() -> None:
    from cogniverse_agents.graph.claim_extractor import ClaimExtractor

    braces = {"subject": "a", "evidence_span": 'x } ] , { "y', "confidence": 0.5}
    whole = {"subject": "b", "nested": {"k": [1, 2]}}
    array = json.dumps([braces, whole])

    read = ClaimExtractor._claims_before_cut
    assert read(f"[[ ## claims ## ]]\n{array}\n\n[[ ## completed ## ]]") == [
        braces,
        whole,
    ]
    assert read(f"[[ ## claims ## ]]\n{array[:-2]}") == [braces]
    assert read(f'{{"reasoning": "r", "claims": {array[:-2]}') == [braces]
    assert read(f"[[ ## claims ## ]]\n{array[:10]}") == []
    assert read("[[ ## claims ## ]]\n[]") == []
    assert read("[[ ## reasoning ## ]]\nno array yet") == []


def test_well_formed_completion_parses_to_exact_edges() -> None:
    from cogniverse_agents.graph.claim_extractor import ClaimExtractor

    content = (
        "[[ ## reasoning ## ]]\n"
        "The text contains two claims.\n\n"
        "[[ ## claims ## ]]\n"
        "["
        '{"subject":"Marie Curie","predicate":"discovered","object":"radium",'
        '"evidence_span":"Marie Curie discovered radium","confidence":"high"},'
        '{"subject":"Marie Curie","predicate":"won","object":"Nobel Prize",'
        '"evidence_span":"won the Nobel Prize.","confidence":"low"}'
        "]\n\n"
        "[[ ## completed ## ]]\n"
    )
    lm = _StaticCompletionLM(content, finish_reason="stop")
    extractor = ClaimExtractor(llm_config=None)
    text = "Marie Curie discovered radium and won the Nobel Prize."
    anchor = Mention(
        source_doc_id="doc1",
        segment_id="seg1",
        ts_start=12.0,
        ts_end=18.5,
        modality="text",
        evidence_span=text,
    )

    with dspy.context(lm=lm):
        edges = extractor.extract(
            text=text,
            entity_hints=["Marie Curie", "radium", "Nobel Prize"],
            modality_hint="text",
            segment_anchor=anchor,
            tenant_id="acme:acme",
            source_doc_id="doc1",
        )

    actual = [asdict(edge) for edge in edges]
    for edge in actual:
        edge.pop("created_at", None)
    assert actual == [
        {
            "tenant_id": "acme:acme",
            "source": "Marie Curie",
            "target": "radium",
            "relation": "discovered",
            "evidence_span": "Marie Curie discovered radium",
            "segment_id": "seg1",
            "ts_start": 12.0,
            "ts_end": 18.5,
            "modality": "text",
            "provenance": "EXTRACTED",
            "source_doc_id": "doc1",
            "confidence": 0.9,
        },
        {
            "tenant_id": "acme:acme",
            "source": "Marie Curie",
            "target": "Nobel Prize",
            "relation": "won",
            "evidence_span": "won the Nobel Prize.",
            "segment_id": "seg1",
            "ts_start": 12.0,
            "ts_end": 18.5,
            "modality": "text",
            "provenance": "EXTRACTED",
            "source_doc_id": "doc1",
            "confidence": 0.1,
        },
    ]


class _RecordingClaimsModule(_ClaimsModule):
    """Returns fixed claims and records the inputs of each call."""

    def __init__(self, claims: list[dict]) -> None:
        super().__init__(claims)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return super().__call__(**kwargs)


def test_recursive_module_takes_claims_from_the_claim_signature() -> None:
    """dspy.RLM shows a model the claims field by name and type only, so the
    recursive module's claims come from a tool that runs the chain-of-thought
    claim module on the passage it is given."""
    from tests.agents.unit.test_claim_extractor_concurrency import _served_lm

    claims = [
        {
            "subject": "Marie Curie",
            "predicate": "discovered",
            "object": "radium",
            "evidence_span": "Marie Curie discovered radium",
        }
    ]
    extractor = ClaimExtractor(llm_config=None, rlm_promotion_chars=10)
    extractor._cot_module = _RecordingClaimsModule(claims)
    with dspy.context(lm=_served_lm()):
        module = extractor._select_module(text="x" * 50, tenant_id="t:t")

    returned = module.tools["extract_claims"](
        text="Marie Curie discovered radium.",
        entity_hints=["Marie Curie", "radium"],
        modality_hint="transcript",
    )

    assert returned == claims
    assert extractor._cot_module.calls == [
        {
            "text_segment": "Marie Curie discovered radium.",
            "entity_hints": ["Marie Curie", "radium"],
            "modality_hint": "transcript",
        }
    ]
    assert "extract_claims(" in module.generate_action.signature.instructions


def test_an_endpoint_naming_a_hint_after_an_article_takes_the_hint() -> None:
    """ "the Sorbonne" for the hinted "Sorbonne" names the hinted entity, so
    the edge carries the hint and lands on that entity's node. An endpoint
    that names no hint keeps its own text."""
    text = "Marie Curie worked at the Sorbonne. The committee awarded a prize."
    extractor = ClaimExtractor(llm_config=None)
    extractor._cot_module = _ClaimsModule(
        [
            {
                "subject": "Marie Curie",
                "predicate": "worked_at",
                "object": "the Sorbonne",
                "evidence_span": "Marie Curie worked at the Sorbonne.",
            },
            {
                "subject": "the committee",
                "predicate": "won",
                "object": "a prize",
                "evidence_span": "The committee awarded a prize.",
            },
        ]
    )

    edges = extractor.extract(
        text=text,
        entity_hints=["Marie Curie", "Sorbonne"],
        modality_hint="text",
        segment_anchor=_anchor(),
        tenant_id="acme:acme",
        source_doc_id="doc1",
    )

    assert [(e.source, e.relation, e.target) for e in edges] == [
        ("Marie Curie", "worked_at", "Sorbonne"),
        ("the committee", "won", "a prize"),
    ]
    assert [e.target_node_id for e in edges] == ["sorbonne", "a_prize"]
