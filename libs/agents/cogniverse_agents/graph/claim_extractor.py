"""ClaimExtractor — DSPy ChainOfThought / InstrumentedRLM over the
ClaimExtractionSignature, producing real SPO Edge objects anchored to
a per-segment Mention.

Replaces the old co-occurrence "mentioned_with" edges from DocExtractor.
Compiled DSPy state persists as a JSON blob under ``("model",
"claim_extraction")`` via ``ArtifactManager.save_blob`` and is restored
with ``ArtifactManager.load_blob`` + ``module.load_state``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import threading
from typing import Any, Dict, List, Optional

import dspy
from dspy.utils.exceptions import AdapterParseError

from cogniverse_agents._confidence import _LABEL_BANDS, parse_confidence
from cogniverse_agents.graph.dspy_signatures import ClaimExtractionSignature
from cogniverse_agents.graph.graph_schema import Edge, Mention
from cogniverse_agents.inference.instrumented_rlm import (
    InstrumentedRLM,
    rlm_run_span,
)
from cogniverse_core.common.utils.async_bridge import run_coro_blocking
from cogniverse_foundation.config.budgeted_lm import BudgetedLM
from cogniverse_foundation.config.token_budget import (
    ContextWindowUnavailableError,
    TokenBudget,
)
from cogniverse_foundation.telemetry.manager import get_telemetry_manager

logger = logging.getLogger(__name__)


class RecursiveClaimBudgetError(RuntimeError):
    """The served window leaves no room for a recursive-claim transcript."""

    def __init__(
        self, *, model: str, context_window: int, reserved_output: int
    ) -> None:
        self.model = model
        self.context_window = context_window
        self.reserved_output = reserved_output
        super().__init__(
            f"{model} serves context_window={context_window} and reserves "
            f"reserved_output={reserved_output}, leaving no transcript "
            f"allowance for recursive claim extraction"
        )


# Characters of text above which the input is routed through the recursive LM
# path instead of a single ChainOfThought call. Tuned for typical
# transcript-segment sizes; long PDF / code chunks trip this.
RLM_PROMOTION_CHARS = 3000

# Claim output budget: 4 claims * 224 tokens/claim + 256 reasoning = 1152
# tokens. A claim whose 200-char evidence span is identifier-dense (image
# tags, hashes) measured 193 tokens in the adapter's pretty-printed JSON; the
# reasoning term also covers the adapter's section markers. 1152 / 11 tok/s
# ≈ 105s, inside the 120s request timeout while still failing fast on runaway
# completions.
CLAIM_EXTRACTION_MAX_CLAIMS = 4
CLAIM_EXTRACTION_TOKENS_PER_CLAIM = 224
CLAIM_EXTRACTION_REASONING_TOKENS = 256
CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS = (
    CLAIM_EXTRACTION_MAX_CLAIMS * CLAIM_EXTRACTION_TOKENS_PER_CLAIM
    + CLAIM_EXTRACTION_REASONING_TOKENS
)

# dspy.RLM binds the segment to a REPL variable, so its first prompt is a fixed
# harness and every later prompt carries one more tool output. The whole
# transcript has to fit the served window alongside that harness, which bounds
# the turns as much as it bounds the per-turn output.
RLM_TRANSCRIPT_TURNS = 4
# Tokens the RLM harness occupies before any transcript. Measured at 1258 for
# ClaimExtractionSignature against the served student model.
RLM_HARNESS_TOKENS = 1400
# REPL output is prose with JSON punctuation and tokenizes denser than plain
# text; measured at 2.6 characters per token, rounded down.
RLM_TRANSCRIPT_CHARS_PER_TOKEN = 2
# The server tokenizes the assembled prompt with its own tokenizer and counts
# more than the client's estimate of the same messages; measured at 5.9% on the
# served student model, held at twice that.
PROMPT_TOKENIZER_MARGIN_SHARE = 0.10

# Where the claims array opens in a completion, in the chat adapter's section
# form and in the JSON adapter's object form.
_CLAIMS_ARRAY_START = re.compile(r'(?:\[\[ ## claims ## \]\]|"claims"\s*:)\s*\[')

# Hard cap on the verbatim evidence_span length stored on each Edge.
_MAX_EVIDENCE_CHARS = 200

# What the promoted claim pass adds to its ``InstrumentedRLM.run`` span: the
# budget the module was sized against and the segment the call belongs to.
MAX_OUTPUT_CHARS_ATTRIBUTE = "max_output_chars"
CONTEXT_WINDOW_ATTRIBUTE = "context_window"
INPUT_CHARS_ATTRIBUTE = "input_chars"
SEGMENT_ID_ATTRIBUTE = "segment_id"
SOURCE_DOC_ID_ATTRIBUTE = "source_doc_id"
CLAIM_RLM_SPAN_ATTRIBUTES = frozenset(
    {
        MAX_OUTPUT_CHARS_ATTRIBUTE,
        CONTEXT_WINDOW_ATTRIBUTE,
        INPUT_CHARS_ATTRIBUTE,
        SEGMENT_ID_ATTRIBUTE,
        SOURCE_DOC_ID_ATTRIBUTE,
    }
)

# The locked predicate vocabulary. Edges whose ``relation`` does not
# fall into this set after normalization are dropped — the KG only
# carries claims expressed in the canonical 16 relations. Loose LLM
# outputs like ``yellow``, ``in``, ``glass``, ``feels``, ``looks_like``
# get filtered here instead of leaking into the graph as one-off edges.
PREDICATE_VOCABULARY = frozenset(
    {
        "born_in",
        "discovered",
        "discovered_in",
        "located_at",
        "won",
        "worked_at",
        "wrote",
        "invented",
        "studied",
        "contains",
        "occurred_at",
        "part_of",
        "preceded_by",
        "followed_by",
        "caused_by",
        "contradicts",
    }
)

# Map the most common LLM-emitted predicate variants into the locked
# 16-element vocabulary. The LM (especially small models like
# gemma-4-e4b-it) tends to copy verb tense and prepositions from the
# source text — "was born in" → "was_born_in" rather than the canonical
# "born_in". Without normalization the KG is fractured across surface
# variants of the same relation.
_PREDICATE_ALIASES = {
    "was_born_in": "born_in",
    "is_born_in": "born_in",
    "born_at": "born_in",
    "was_born_at": "born_in",
    "was_discovered_by": "discovered",
    "is_discovered_by": "discovered",
    "was_discovered_in": "discovered_in",
    "discovered_at": "worked_at",
    "discovered_during": "discovered_in",
    "was_invented_by": "invented",
    "was_written_by": "wrote",
    "wrote_by": "wrote",
    "was_won_by": "won",
    "won_by": "won",
    "was_studied_by": "studied",
    "is_located_at": "located_at",
    "was_located_at": "located_at",
    "is_at": "located_at",
    "located_in": "located_at",
    "is_part_of": "part_of",
    "was_part_of": "part_of",
    "contained_in": "part_of",
    "containing": "contains",
    "occurred_in": "occurred_at",
    "took_place_at": "occurred_at",
    "took_place_in": "occurred_at",
    "was_preceded_by": "preceded_by",
    "was_followed_by": "followed_by",
    "caused": "caused_by",
    "was_caused_by": "caused_by",
    "contradicted_by": "contradicts",
}


# Pronouns whose subject form starts a sentence. Lowercase comparison;
# substitution preserves the original casing of the antecedent.
_LEADING_PRONOUNS = ("she", "he", "they", "it")


def _resolve_leading_pronoun(text: str, entity_hints: List[str]) -> str:
    """Replace a leading subject pronoun with the first multi-word
    capitalized name in ``entity_hints`` that doesn't already appear in
    the text (heuristic antecedent — usually a Person introduced in an
    earlier segment).

    Conservative: only fires when the chunk starts with a pronoun AND
    a plausible Person-shaped name from a PRIOR segment is in the hints.
    Picking an antecedent already present in the text would substitute
    nonsense like "Nobel Prize later won the Nobel Prize in Physics."
    """
    if not text or not entity_hints:
        return text
    stripped = text.lstrip()
    if not stripped:
        return text
    first_word = stripped.split()[0].rstrip(",.;:!?").lower()
    if first_word not in _LEADING_PRONOUNS:
        return text
    text_lower = text.lower()
    antecedent = next(
        (
            h
            for h in entity_hints
            if " " in h and h[0].isupper() and h.lower() not in text_lower
        ),
        None,
    )
    if antecedent is None:
        return text
    leading_ws_len = len(text) - len(stripped)
    return text[:leading_ws_len] + antecedent + stripped[len(stripped.split()[0]) :]


# Articles an LM prefixes to an entity name ("the Sorbonne" for "Sorbonne").
_LEADING_ARTICLES = ("the ", "a ", "an ")


def _hinted_entity(name: str, entity_hints: List[str]) -> str:
    """The entity hint ``name`` names once a leading article is dropped.

    A name that carries no article, or whose remainder names no hint, is
    returned unchanged.
    """
    lowered = name.lower()
    for article in _LEADING_ARTICLES:
        if lowered.startswith(article):
            remainder = name[len(article) :].strip().lower()
            return next((h for h in entity_hints if h.lower() == remainder), name)
    return name


def _claim_confidence(raw: object) -> float:
    """The stored value of the confidence level a claim carries. A level
    written as a number or a percentage is the level whose band holds it
    (the bands meet halfway between neighbouring values); a missing or
    unreadable one is high."""
    value = parse_confidence(raw, default=_LABEL_BANDS["high"])
    if value >= 0.7:
        return _LABEL_BANDS["high"]
    if value >= 0.3:
        return _LABEL_BANDS["medium"]
    return _LABEL_BANDS["low"]


def _normalize_predicate(raw: str) -> str:
    """Map LLM-emitted predicate variants to the locked vocabulary."""
    p = raw.strip().lower().replace(" ", "_").replace("-", "_")
    if p in _PREDICATE_ALIASES:
        return _PREDICATE_ALIASES[p]
    # Strip a leading "was_" / "is_" / "were_" / "are_" auxiliary that the
    # LM copies from the source text but the canonical predicate omits.
    for prefix in ("was_", "is_", "were_", "are_", "has_been_", "have_been_"):
        if p.startswith(prefix):
            stripped = p[len(prefix) :]
            if stripped in _PREDICATE_ALIASES:
                return _PREDICATE_ALIASES[stripped]
            return stripped
    return p


def _recursive_claim_signature() -> type[dspy.Signature]:
    """ClaimExtractionSignature as the recursive path presents it.

    dspy.RLM shows its output fields to the model by name and type only, so
    the claims contract in the field description never reaches the REPL, and
    claims the model asks llm_query for come back under whatever contract its
    own prompt states. The recursive module gets its claims from the
    ``extract_claims`` tool, which runs this signature itself.
    """
    return ClaimExtractionSignature.with_instructions(
        f"{ClaimExtractionSignature.instructions}\n\n"
        "Get claims only from extract_claims(text, entity_hints, modality_hint), "
        "which extracts them under the claims contract; do not ask llm_query "
        "for claims. Call it on the parts of text_segment that state claims, "
        "keep what it returns in a variable, and SUBMIT at most four of those "
        "claims from that variable, without duplicates and without retyping."
    )


class ClaimExtractor:
    """Extract SPO edges from a text segment using a compiled DSPy module."""

    def __init__(
        self,
        artifact_manager: Optional[Any] = None,
        rlm_promotion_chars: int = RLM_PROMOTION_CHARS,
        llm_config: Optional[Any] = None,
        config_manager: Optional[Any] = None,
    ) -> None:
        self._artifact_manager = artifact_manager
        self._rlm_promotion_chars = rlm_promotion_chars
        self._cot_module: Optional[dspy.ChainOfThought] = None
        # One module per distinct transcript cap: the cap is derived from the
        # window the serving endpoint reports, and one extractor can be driven
        # against endpoints with different windows.
        self._rlm_modules: Dict[int, InstrumentedRLM] = {}
        # Guards the lazy module build below: the per-segment KG claim pass
        # invokes one shared extractor from several threads at once, so an
        # unguarded ``if self._cot_module is None`` would double-build the
        # module (and double-load its compiled state) on the first touch.
        self._module_lock = threading.Lock()
        # When set, every module invocation runs inside ``dspy.context(lm=...)``
        # bound from this config. None means the call falls through to the
        # ambient ``dspy.settings.lm`` (the worker-startup default).
        # The signature emits reasoning + claims JSON, with claims as the final
        # output field. The derived cap keeps the response short enough to fit
        # inside the 120s timeout at the measured ~11 tok/s.
        if llm_config is not None and dataclasses.is_dataclass(llm_config):
            llm_config = dataclasses.replace(
                llm_config, max_tokens=CLAIM_EXTRACTION_MAX_OUTPUT_TOKENS
            )
        # Claim extraction is a structured task: sampling temperatures let the
        # model mis-attribute claim subjects (a 4B model at 0.1 swaps the SPO
        # subject on real transcript segments), so this path decodes greedily
        # regardless of the tenant's conversational temperature.
        current_temperature = getattr(llm_config, "temperature", None)
        if (
            llm_config is not None
            and dataclasses.is_dataclass(llm_config)
            and isinstance(current_temperature, (int, float))
            and current_temperature != 0.0
        ):
            llm_config = dataclasses.replace(llm_config, temperature=0.0)
        self._llm_config = llm_config
        # Needed to resolve semantic routing per request; None keeps the direct
        # (direct) path.
        self._config_manager = config_manager

    def extract(
        self,
        *,
        text: str,
        entity_hints: List[str],
        modality_hint: str,
        segment_anchor: Mention,
        tenant_id: str,
        source_doc_id: str,
    ) -> List[Edge]:
        """Run the compiled claim extractor and return Edge objects."""
        if not text.strip():
            return []

        try:
            prediction = self._invoke(
                text=text,
                entity_hints=entity_hints,
                modality_hint=modality_hint,
                tenant_id=tenant_id,
                source_doc_id=source_doc_id,
                segment_anchor=segment_anchor,
            )
            claims = self._coerce_claims(prediction)
        except Exception as exc:
            raise RuntimeError(
                f"Claim extraction failed for source {source_doc_id!r} "
                f"segment {segment_anchor.segment_id!r}: {exc}"
            ) from exc
        return self._claims_to_edges(
            claims=claims,
            entity_hints=entity_hints,
            segment_anchor=segment_anchor,
            tenant_id=tenant_id,
            source_doc_id=source_doc_id,
            full_text=text,
        )

    def _invoke(
        self,
        *,
        text: str,
        entity_hints: List[str],
        modality_hint: str,
        tenant_id: str,
        source_doc_id: str,
        segment_anchor: Mention,
    ) -> dspy.Prediction:
        # Substitute leading subject pronouns with the most plausible
        # prior entity. Small LMs (gemma, Llama-3-8B) don't reliably
        # resolve coreference even when given the entity list — but they
        # do extract claims correctly when the explicit name is in the
        # surface text. The first multi-word capitalized name in
        # ``entity_hints`` is the heuristic antecedent (usually a Person).
        text_for_lm = _resolve_leading_pronoun(text, entity_hints)
        if self._llm_config is not None:
            from cogniverse_foundation.config.semantic_router import (
                ingest_lm_context_for,
            )

            with ingest_lm_context_for(self._llm_config):
                return self._run_module(
                    text=text,
                    text_for_lm=text_for_lm,
                    entity_hints=entity_hints,
                    modality_hint=modality_hint,
                    tenant_id=tenant_id,
                    source_doc_id=source_doc_id,
                    segment_anchor=segment_anchor,
                )
        return self._run_module(
            text=text,
            text_for_lm=text_for_lm,
            entity_hints=entity_hints,
            modality_hint=modality_hint,
            tenant_id=tenant_id,
            source_doc_id=source_doc_id,
            segment_anchor=segment_anchor,
        )

    def _run_module(
        self,
        *,
        text: str,
        text_for_lm: str,
        entity_hints: List[str],
        modality_hint: str,
        tenant_id: str,
        source_doc_id: str,
        segment_anchor: Mention,
    ) -> dspy.Prediction:
        """Call the selected module, under a run span when it is the recursive
        one.

        The recursive path is the expensive branch — several REPL turns against
        the served window — so it carries the span that attributes its iteration
        count and the budget it was sized against. The single-prompt path is
        one completion and emits nothing.
        """
        module = self._select_module(text=text, tenant_id=tenant_id)
        if isinstance(module, InstrumentedRLM):
            budget = self._serving_token_budget()
            with rlm_run_span(
                get_telemetry_manager(),
                tenant_id=tenant_id,
                max_iterations=module.max_iterations,
                attributes={
                    MAX_OUTPUT_CHARS_ATTRIBUTE: int(module.max_output_chars),
                    CONTEXT_WINDOW_ATTRIBUTE: int(budget.context_window),
                    INPUT_CHARS_ATTRIBUTE: len(text),
                    SEGMENT_ID_ATTRIBUTE: segment_anchor.segment_id,
                    SOURCE_DOC_ID_ATTRIBUTE: source_doc_id,
                },
            ) as run_span:
                prediction = module(
                    text_segment=text_for_lm,
                    entity_hints=entity_hints,
                    modality_hint=modality_hint,
                )
                run_span.record(prediction)
            self._raise_if_length_truncated(
                dspy.settings.lm,
                source_doc_id=source_doc_id,
                segment_anchor=segment_anchor,
            )
            return prediction
        try:
            prediction = module(
                text_segment=text_for_lm,
                entity_hints=entity_hints,
                modality_hint=modality_hint,
            )
        except AdapterParseError:
            if self._response_finish_reason(dspy.settings.lm) != "length":
                raise
        if self._response_finish_reason(dspy.settings.lm) != "length":
            return prediction
        claims = self._claims_before_cut(self._response_text(dspy.settings.lm))
        if not claims:
            self._raise_if_length_truncated(
                dspy.settings.lm,
                source_doc_id=source_doc_id,
                segment_anchor=segment_anchor,
            )
        logger.warning(
            "Claim completion for source %r segment %r hit max_tokens; "
            "kept the %d claims completed before the cut",
            source_doc_id,
            segment_anchor.segment_id,
            len(claims),
        )
        return dspy.Prediction(claims=claims)

    def _serving_token_budget(self) -> TokenBudget:
        """The input allowance of the window serving this extractor's calls."""
        lm = dspy.settings.lm
        if not isinstance(lm, BudgetedLM):
            raise ContextWindowUnavailableError(
                f"Claim extraction promoted to the recursive path but the "
                f"serving LM is {type(lm).__name__}, which reads no context "
                f"window; build it with create_budgeted_dspy_lm so the REPL "
                f"transcript is sized against the window the endpoint serves"
            )
        return lm.budget

    def _rlm_output_chars(self, budget: TokenBudget) -> int:
        """Characters of REPL output per turn that fit inside ``budget``."""
        transcript_tokens = (
            budget.input_budget
            - RLM_HARNESS_TOKENS
            - int(budget.input_budget * PROMPT_TOKENIZER_MARGIN_SHARE)
        )
        chars = (
            transcript_tokens // RLM_TRANSCRIPT_TURNS * RLM_TRANSCRIPT_CHARS_PER_TOKEN
        )
        if chars <= 0:
            raise RecursiveClaimBudgetError(
                model=budget.model,
                context_window=budget.context_window,
                reserved_output=budget.reserved_output,
            )
        return chars

    def _select_module(self, *, text: str, tenant_id: str):
        """Pick ChainOfThought for short text, RLM for long text.

        The build is double-checked-locked and only publishes the module after
        its compiled state is loaded, so concurrent first-touches build it once
        and no thread ever sees a half-loaded module.
        """
        if len(text) > self._rlm_promotion_chars:
            output_chars = self._rlm_output_chars(self._serving_token_budget())
            module = self._rlm_modules.get(output_chars)
            if module is None:
                chain_of_thought = self._chain_of_thought(tenant_id)
                with self._module_lock:
                    module = self._rlm_modules.get(output_chars)
                    if module is None:
                        module = InstrumentedRLM(
                            _recursive_claim_signature(),
                            max_iterations=RLM_TRANSCRIPT_TURNS,
                            max_output_chars=output_chars,
                            tools=[self._claims_tool(chain_of_thought)],
                        )
                        self._load_compiled_state(module, tenant_id)
                        self._rlm_modules[output_chars] = module
            return module

        return self._chain_of_thought(tenant_id)

    def _chain_of_thought(self, tenant_id: str) -> dspy.ChainOfThought:
        """The single-prompt claim module, built once with its compiled state."""
        if self._cot_module is None:
            with self._module_lock:
                if self._cot_module is None:
                    module = dspy.ChainOfThought(ClaimExtractionSignature)
                    self._load_compiled_state(module, tenant_id)
                    self._cot_module = module
        return self._cot_module

    @classmethod
    def _claims_tool(cls, chain_of_thought: dspy.ChainOfThought):
        """The recursive path's claim tool: ``chain_of_thought`` on one passage."""

        def extract_claims(
            text: str, entity_hints: List[str], modality_hint: str
        ) -> List[dict]:
            """Claims that text states, as subject/predicate/object/evidence_span/confidence dicts."""
            prediction = chain_of_thought(
                text_segment=text,
                entity_hints=list(entity_hints),
                modality_hint=modality_hint,
            )
            return cls._coerce_claims(prediction)

        return extract_claims

    def _load_compiled_state(self, module: dspy.Module, tenant_id: str) -> None:
        """Restore the compiled state persisted under
        ``("model", "claim_extraction")``; a tenant with none runs the base
        module. A store that cannot be read or a blob that does not load
        raises. The ArtifactManager is bound to its tenant, so ``tenant_id``
        is only for logging.
        """
        if self._artifact_manager is None:
            return
        blob = run_coro_blocking(
            self._artifact_manager.load_blob("model", "claim_extraction")
        )
        if not blob:
            return
        module.load_state(json.loads(blob))
        logger.info("ClaimExtractor loaded compiled state for tenant %s", tenant_id)

    @staticmethod
    def _coerce_claims(prediction: dspy.Prediction) -> List[dict]:
        """Normalize the LM output to a list of claim dicts.

        The model either returns an empty list or a list of dicts. Any
        missing or non-list claims payload is a failed completion.
        """
        claims = getattr(prediction, "claims", None)
        if claims is None:
            raise RuntimeError("LM response omitted claims")
        if isinstance(claims, list):
            if any(not isinstance(c, dict) for c in claims):
                raise RuntimeError("LM claims output must be a list of dicts")
            return claims
        raise RuntimeError(
            f"LM claims output must be a list, got {type(claims).__name__}"
        )

    @staticmethod
    def _response_finish_reason(lm: object) -> Optional[str]:
        """Return the finish reason for the latest LM response, when available."""
        history = getattr(lm, "history", None)
        if not history:
            return None
        entry = history[-1]
        if not isinstance(entry, dict):
            return None
        response = entry.get("response")
        if response is None:
            return None
        choices = getattr(response, "choices", None)
        if choices is None and isinstance(response, dict):
            choices = response.get("choices")
        if not choices:
            return None
        for choice in choices:
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason is None and isinstance(choice, dict):
                finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                return finish_reason
        return None

    @staticmethod
    def _response_text(lm: object) -> str:
        """The text of the latest LM completion."""
        output = lm.history[-1]["outputs"][0]
        if isinstance(output, dict):
            output = output.get("text")
        return output or ""

    @staticmethod
    def _claims_before_cut(text: str) -> List[dict]:
        """The claim objects a length-capped completion finished writing.

        Reads the claims array object by object and stops at the first one the
        cut left incomplete.
        """
        marker = _CLAIMS_ARRAY_START.search(text)
        if marker is None:
            return []
        decoder = json.JSONDecoder()
        claims: List[dict] = []
        position = marker.end()
        while True:
            while position < len(text) and text[position] in " \t\r\n,":
                position += 1
            if position >= len(text) or text[position] != "{":
                return claims
            try:
                claim, position = decoder.raw_decode(text, position)
            except json.JSONDecodeError:
                return claims
            claims.append(claim)

    @classmethod
    def _raise_if_length_truncated(
        cls,
        lm: object,
        *,
        source_doc_id: str,
        segment_anchor: Mention,
    ) -> None:
        finish_reason = cls._response_finish_reason(lm)
        if finish_reason == "length":
            raise RuntimeError(
                f"LM response hit max_tokens for source {source_doc_id!r} "
                f"segment {segment_anchor.segment_id!r}"
            )

    @staticmethod
    def _claim_field_text(value: object) -> str:
        """LMs emit JSON scalars where the signature asks for strings
        ("object": 1867 for born_in). Numbers carry meaning — keep their
        text form. Structured values (list/dict/bool/None) have no usable
        node text — map to "" so only that claim drops."""
        if isinstance(value, str):
            return value.strip()
        if value is None or isinstance(value, bool):
            return ""
        if isinstance(value, (int, float)):
            return str(value)
        return ""

    def _claims_to_edges(
        self,
        *,
        claims: List[dict],
        entity_hints: List[str],
        segment_anchor: Mention,
        tenant_id: str,
        source_doc_id: str,
        full_text: str,
    ) -> List[Edge]:
        edges: List[Edge] = []
        for claim in claims:
            subject = _hinted_entity(
                self._claim_field_text(claim.get("subject")), entity_hints
            )
            predicate_raw = self._claim_field_text(claim.get("predicate"))
            obj = _hinted_entity(
                self._claim_field_text(claim.get("object")), entity_hints
            )
            if not subject or not predicate_raw or not obj:
                continue
            predicate = _normalize_predicate(predicate_raw)
            if predicate not in PREDICATE_VOCABULARY:
                # Drop edges whose predicate falls outside the locked
                # vocabulary. The LM occasionally invents one-off relations
                # ("yellow", "in", "glass", "feels", "looks_like") on
                # content that doesn't carry the canonical predicates.
                # Keeping them would fracture the KG.
                continue

            evidence = self._claim_field_text(claim.get("evidence_span"))
            if not evidence or evidence not in full_text:
                evidence = full_text[:_MAX_EVIDENCE_CHARS]
            evidence = evidence[:_MAX_EVIDENCE_CHARS]

            confidence = _claim_confidence(claim.get("confidence"))
            edges.append(
                Edge(
                    tenant_id=tenant_id,
                    source=subject,
                    target=obj,
                    relation=predicate,
                    evidence_span=evidence,
                    segment_id=segment_anchor.segment_id,
                    ts_start=segment_anchor.ts_start,
                    ts_end=segment_anchor.ts_end,
                    modality=segment_anchor.modality,
                    provenance="EXTRACTED",
                    source_doc_id=source_doc_id,
                    confidence=confidence,
                )
            )
        return edges
