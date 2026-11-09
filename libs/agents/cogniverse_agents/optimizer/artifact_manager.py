"""
Artifact Manager — save/load DSPy optimization artifacts via telemetry stores.

Provides tenant-isolated, versioned artifact persistence using DatasetStore
for prompts, demonstrations, and experiment metrics.

Optimization metrics are stored as a typed ``ExperimentMetrics``
row in a dedicated dataset (``dspy-experiments-{tenant}-{agent}``). The
previous ``save_blob`` workaround papered over PhoenixProvider's
``save_experiment`` no-op stub and made metrics impossible to query
historically — every run overwrote the previous one. The dedicated dataset
appends per run so callers can fetch the latest, the full history, or
filter by score/timestamp/baseline.
"""

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from cogniverse_agents.optimizer.signature_variants import (
    DEFAULT_VARIANT_ID,
    variant_qualified_agent_key,
)
from cogniverse_foundation.telemetry.providers.base import (
    DatasetNotFoundError,
    DatasetStoreUnavailableError,
    TelemetryProvider,
    artifact_dataset_name,
)

logger = logging.getLogger(__name__)

_CACHE_MISS = object()

# Vocabulary of ``agent.artifact_load_status``. ``STORE_UNAVAILABLE`` is the
# one state a caller may not read as "this tenant has nothing promoted yet":
# the store could not answer, so what is promoted is unknown.
ARTIFACT_LOAD_NO_TELEMETRY = "no_telemetry"
ARTIFACT_LOAD_NO_ARTIFACT = "no_artifact"
ARTIFACT_LOAD_SIGNATURE_MISMATCH = "signature_mismatch"
ARTIFACT_LOAD_LOADED = "loaded"
ARTIFACT_LOAD_STORE_UNAVAILABLE = "store_unavailable"
ARTIFACT_LOAD_ERROR = "error"

# Serving revisions rotate through this many slot datasets. A publication
# writes the slot two revisions behind the committed one, so the committed
# revision and its predecessor each sit in a slot no concurrent publication
# targets.
_BLOB_RING_SLOTS = 3

# Scores are ratios of example counts, so a candidate that closes exactly the
# required gain (58/60 -> 59/60 for half the gap) differs from the bar only by
# float rounding; a shortfall this small counts as meeting it.
_SCORE_ROUNDING = 1e-9


@dataclass(frozen=True)
class PromotionGate:
    """When a candidate replaces what is served, and when a compile is not run.

    A candidate must beat the served score by ``improvement_threshold``, or by
    ``gap_share`` of the gap left to the metric's maximum when that is
    smaller. A served score at the maximum leaves nothing to gain, so no
    candidate promotes over it. A served score at or above
    ``skip_above_score`` is not worth a compile at all.
    """

    improvement_threshold: float
    gap_share: float
    skip_above_score: float

    def __post_init__(self) -> None:
        if self.improvement_threshold < 0:
            raise ValueError(
                f"improvement_threshold must be >= 0; got {self.improvement_threshold}"
            )
        if not 0 < self.gap_share <= 1:
            raise ValueError(f"gap_share must be in (0, 1]; got {self.gap_share}")
        if self.skip_above_score <= 0:
            raise ValueError(
                f"skip_above_score must be > 0; got {self.skip_above_score}"
            )

    def _check_max_score(self, max_score: float) -> None:
        if max_score <= 0:
            raise ValueError(f"max_score must be > 0; got {max_score}")
        if self.skip_above_score > max_score:
            raise ValueError(
                f"skip_above_score {self.skip_above_score} is above the metric's "
                f"maximum {max_score}"
            )

    def required_gain(self, served_score: float, max_score: float) -> float:
        """The gain a candidate must show over ``served_score``."""
        self._check_max_score(max_score)
        return min(
            self.improvement_threshold,
            self.gap_share * (max_score - served_score),
        )

    def promotes(
        self,
        candidate_score: float,
        served_score: float,
        max_score: float,
        *,
        tolerance: float = 0.0,
    ) -> bool:
        """Whether ``candidate_score`` earns promotion over ``served_score``."""
        required = self.required_gain(served_score, max_score)
        if served_score >= max_score:
            return False
        return candidate_score >= served_score + required - tolerance - _SCORE_ROUNDING

    def skips_compile(self, served_score: float, max_score: float) -> bool:
        """Whether ``served_score`` is already at the tenant's ceiling."""
        self._check_max_score(max_score)
        return served_score >= self.skip_above_score


@dataclass(frozen=True)
class ExperimentMetrics:
    """Typed record for a single optimization run.

    Stored as one row in the per-tenant per-agent experiments dataset. Fields
    are intentionally a small fixed set so the dataset stays queryable; ad-hoc
    metrics go under ``extra_metrics`` (serialised to JSON in storage).
    """

    tenant_id: str
    agent_type: str
    run_id: str  # caller-supplied ULID/UUID; used to dedupe + correlate
    timestamp: str  # ISO-8601 UTC
    optimizer: str  # e.g. "BootstrapFewShot", "MIPROv2"
    baseline_score: Optional[float] = None
    candidate_score: Optional[float] = None
    improvement: Optional[float] = None  # candidate - baseline
    promoted: bool = False  # True iff the candidate passed the gate
    train_examples: Optional[int] = None
    extra_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> Dict[str, Any]:
        """Flatten to a row suitable for DataFrame storage.

        ``extra_metrics`` is JSON-serialised to keep the dataset schema flat;
        consumers should ``json.loads`` it back when reading.
        """
        d = asdict(self)
        d["extra_metrics"] = json.dumps(d["extra_metrics"], default=str)
        return d

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "ExperimentMetrics":
        # Phoenix's ``to_dataframe()`` round-trip lands columns in one
        # of four shapes depending on how create_dataset was called:
        #   * flat with original names (when metadata_keys covers them all)
        #   * dict under ``input`` / ``output`` / ``metadata`` (Phoenix's
        #     default categorisation when no keys are specified — every
        #     column except input_keys/output_keys lands under ``input``)
        #   * nested dict under ``metadata`` (older Phoenix versions)
        #   * dotted-flat like ``metadata.tenant_id``
        # Normalise all four back to the flat layout the dataclass expects.
        if "tenant_id" not in row:
            promoted = {}
            for nested_key in ("input", "metadata", "output"):
                nested = row.get(nested_key)
                if isinstance(nested, dict):
                    promoted.update(nested)
            if promoted:
                row = {
                    **promoted,
                    **{
                        k: v
                        for k, v in row.items()
                        if k not in ("input", "metadata", "output")
                    },
                }
            elif any(k.startswith("metadata.") for k in row):
                row = {
                    **{
                        k.split(".", 1)[1]: v
                        for k, v in row.items()
                        if k.startswith("metadata.")
                    },
                    **{k: v for k, v in row.items() if not k.startswith("metadata.")},
                }
            if "tenant_id" not in row:
                raise KeyError(
                    f"ExperimentMetrics.from_row could not locate 'tenant_id' "
                    f"in any of: top-level row, nested input/output/metadata "
                    f"dicts, or 'metadata.<key>' dotted columns. "
                    f"Row columns: {sorted(row.keys())}"
                )

        extras = row.get("extra_metrics") or {}
        if isinstance(extras, str):
            try:
                extras = json.loads(extras)
            except json.JSONDecodeError:
                extras = {}
        return cls(
            tenant_id=row["tenant_id"],
            agent_type=row["agent_type"],
            run_id=row["run_id"],
            timestamp=row["timestamp"],
            optimizer=row["optimizer"],
            baseline_score=_optional_float(row.get("baseline_score")),
            candidate_score=_optional_float(row.get("candidate_score")),
            improvement=_optional_float(row.get("improvement")),
            promoted=_parse_bool(row.get("promoted", False)),
            train_examples=_optional_int(row.get("train_examples")),
            extra_metrics=extras,
        )


def _optional_float(v: Any) -> Optional[float]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_bool(v: Any) -> bool:
    """Round-trip-safe bool parse.

    Phoenix's dataset round-trip can stringify booleans (``True`` → ``"True"``
    and ``False`` → ``"False"``); a naked ``bool("False")`` is truthy. Treat
    common string spellings explicitly.
    """
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in {"true", "1", "yes"}
    if v is None:
        return False
    try:
        return bool(int(v))
    except (TypeError, ValueError):
        return bool(v)


def _optional_int(v: Any) -> Optional[int]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


BLOB_VERSION_DECISIONS = frozenset(
    {"promote", "keep", "rollback", "reject", "insufficient_population"}
)
"""What an optimization run decided about the version it persisted.

``promote``: the version is activated. ``keep``: the incumbent stays.
``rollback``: an older version is re-activated. ``reject``: nothing changes.
``insufficient_population``: the run saw too little data to optimize; the version records the run and its ledger but the served artifact is unchanged.
"""


def _validate_consumed_example_ids(consumed_example_ids: List[str]) -> List[str]:
    if not consumed_example_ids:
        raise ValueError("consumed_example_ids must name at least one example")
    if not all(isinstance(i, str) and i for i in consumed_example_ids):
        raise ValueError("consumed_example_ids must be non-empty strings")
    seen: set[str] = set()
    duplicates: List[str] = []
    for example_id in consumed_example_ids:
        if example_id in seen and example_id not in duplicates:
            duplicates.append(example_id)
        seen.add(example_id)
    if duplicates:
        raise ValueError(f"consumed_example_ids contains duplicates: {duplicates}")
    return list(consumed_example_ids)


class ArtifactManager:
    """Manage DSPy optimization artifacts through telemetry stores.

    Uses DatasetStore for prompts, demonstrations, and experiment-metric rows.
    Datasets are named by ``artifact_dataset_name``:
    ``dspy-{kind}-{tenant_id}-{key}``.
    """

    def __init__(self, telemetry_provider: TelemetryProvider, tenant_id: str) -> None:
        if not tenant_id:
            raise ValueError("tenant_id is required")
        # Canonicalize so a bare org id (``acme``) and the canonical
        # form (``acme:acme``) reach the SAME dataset name. Dispatchers
        # apply ``require_tenant_id`` at request boundaries which
        # canonicalizes; without matching that here, an artifact saved
        # under ``acme`` cannot be loaded by ``_load_artifact`` after
        # the dispatcher has rewritten the tenant to ``acme:acme``.
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        self._provider = telemetry_provider
        self._tenant_id = canonical_tenant_id(tenant_id)
        # Short-TTL per-request cache for the hot load_for_request path
        # (artefact state + resolved prompts). State changes only on
        # promote/retire, which invalidate via _save_artefact_state.
        self._request_cache: Dict[str, tuple[float, Any]] = {}

    _REQUEST_CACHE_TTL_SECONDS = 5.0

    def _request_cache_get(self, key: str) -> Any:
        entry = self._request_cache.get(key)
        if entry is None:
            return _CACHE_MISS
        expiry, value = entry
        if time.monotonic() >= expiry:
            self._request_cache.pop(key, None)
            return _CACHE_MISS
        return value

    def _request_cache_put(self, key: str, value: Any) -> None:
        self._request_cache[key] = (
            time.monotonic() + self._REQUEST_CACHE_TTL_SECONDS,
            value,
        )

    def _invalidate_request_cache(self, agent_type: str) -> None:
        for key in [k for k in self._request_cache if agent_type in k]:
            self._request_cache.pop(key, None)

    @staticmethod
    def qualified_agent_key(
        agent_type: str, variant_id: str = DEFAULT_VARIANT_ID
    ) -> str:
        """Public helper: build the per-(agent, variant) dataset key.

        The dataset-name builders treat their ``agent_type`` argument as
        already-qualified, so callers that want per-variant artefacts
        compute this key first and pass it through. The default variant
        maps to the bare agent_type (its canonical, unsuffixed key).
        """
        return variant_qualified_agent_key(agent_type, variant_id)

    def _prompt_dataset_name(self, agent_type: str) -> str:
        return artifact_dataset_name("prompts", self._tenant_id, agent_type)

    def _demo_dataset_name(self, agent_type: str) -> str:
        return artifact_dataset_name("demos", self._tenant_id, agent_type)

    def _experiment_name(self) -> str:
        return f"dspy-optimization-{self._tenant_id}"

    def _experiments_dataset_name(self, agent_type: str) -> str:
        """Dataset that stores typed ExperimentMetrics rows for an agent."""
        return artifact_dataset_name("experiments", self._tenant_id, agent_type)

    async def save_prompts(self, agent_type: str, prompts: Dict[str, str]) -> str:
        """Persist optimized prompts as a dataset.

        Args:
            agent_type: Agent identifier (e.g. ``agent_routing``, ``query_analysis``).
            prompts: Mapping of prompt key to prompt text.

        Returns:
            Dataset identifier assigned by the store.
        """
        rows = [{"name": k, "value": v} for k, v in prompts.items()]
        df = pd.DataFrame(rows)
        dataset_name = self._prompt_dataset_name(agent_type)
        # Replace (not append) on the stable name so the active prompts hold
        # exactly the latest write: create_dataset appends a version and
        # get_dataset would return the accumulated history (last-wins rescues
        # the served value but the dataset grows unboundedly per save).
        dataset_id = await self._provider.datasets.replace_dataset(
            name=dataset_name,
            data=df,
            metadata={
                "artifact_type": "dspy_prompts",
                "agent_type": agent_type,
                "tenant_id": self._tenant_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "input_keys": ["name"],
                "output_keys": ["value"],
            },
        )
        logger.info(
            "Saved %d prompts for %s/%s → dataset %s",
            len(prompts),
            self._tenant_id,
            agent_type,
            dataset_id,
        )
        return dataset_id

    async def load_prompts(self, agent_type: str) -> Optional[Dict[str, str]]:
        """Load optimized prompts from dataset.

        Returns:
            ``{key: prompt_text}`` or ``None`` if no dataset exists.

        Raises:
            Exception: Propagates store errors (connection, deserialization).
                ``DatasetNotFoundError``/``KeyError`` raised by the store when
                the dataset does not exist is treated as "no artifacts" and
                returns ``None``.
        """
        dataset_name = self._prompt_dataset_name(agent_type)
        try:
            df = await self._provider.datasets.get_dataset(name=dataset_name)
        except (KeyError, DatasetNotFoundError):
            logger.debug(
                "No prompt dataset found for %s/%s",
                self._tenant_id,
                agent_type,
            )
            return None

        if df is None or df.empty:
            return None

        prompts = self._extract_prompts_from_dataframe(df)
        logger.info(
            "Loaded %d prompts for %s/%s",
            len(prompts),
            self._tenant_id,
            agent_type,
        )
        return prompts

    @staticmethod
    def _extract_prompts_from_dataframe(df: pd.DataFrame) -> Dict[str, str]:
        """Extract name→value prompt dict from a Phoenix dataset DataFrame.

        Phoenix may return columns in different layouts depending on how
        ``input_keys``/``output_keys`` were specified at upload time:

        1. Flat columns ``name``, ``value`` (when keys were specified).
        2. A single ``input`` column containing dicts with ``name`` key,
           and an ``output`` column containing dicts with ``value`` key.
        3. A single ``input`` column containing dicts with both keys
           (when no keys were specified at all).
        """
        if "name" in df.columns and "value" in df.columns:
            return dict(zip(df["name"], df["value"]))

        prompts: Dict[str, str] = {}
        for _, row in df.iterrows():
            inp = row.get("input", {})
            out = row.get("output", {})
            if isinstance(inp, dict) and isinstance(out, dict):
                name = inp.get("name", "")
                value = out.get("value", "")
                if name:
                    prompts[name] = value
            elif isinstance(inp, dict):
                name = inp.get("name", "")
                value = inp.get("value", "")
                if name:
                    prompts[name] = value
        return prompts

    async def save_demonstrations(
        self, agent_type: str, demos: List[Dict[str, Any]]
    ) -> str:
        """Persist few-shot demonstrations as a dataset.

        Each demo is a dict with at least ``input`` and ``output`` keys,
        plus optional ``metadata``.

        Returns:
            Dataset identifier assigned by the store.
        """
        df = pd.DataFrame(demos)
        dataset_name = self._demo_dataset_name(agent_type)
        # Replace (not append) on the stable name: create_dataset appends, so
        # demonstrations accumulated stale + duplicate rows every save (no key
        # to dedup on read, unlike prompts) and a "restore previous" re-appended
        # rather than reverting.
        dataset_id = await self._provider.datasets.replace_dataset(
            name=dataset_name,
            data=df,
            metadata={
                "artifact_type": "dspy_demos",
                "agent_type": agent_type,
                "tenant_id": self._tenant_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "input_keys": ["input"],
                "output_keys": ["output"],
                "metadata_keys": ["metadata"] if "metadata" in df.columns else [],
            },
        )
        logger.info(
            "Saved %d demonstrations for %s/%s → dataset %s",
            len(demos),
            self._tenant_id,
            agent_type,
            dataset_id,
        )
        return dataset_id

    async def load_demonstrations(
        self, agent_type: str
    ) -> Optional[List[Dict[str, Any]]]:
        """Load few-shot demonstrations from dataset.

        Returns:
            List of demo dicts or ``None`` if no dataset exists.
        """
        dataset_name = self._demo_dataset_name(agent_type)
        try:
            df = await self._provider.datasets.get_dataset(name=dataset_name)
        except (KeyError, DatasetNotFoundError):
            logger.debug(
                "No demo dataset found for %s/%s",
                self._tenant_id,
                agent_type,
            )
            return None

        if df is None or df.empty:
            return None

        demos = self._extract_demos_from_dataframe(df)
        logger.info(
            "Loaded %d demonstrations for %s/%s",
            len(demos),
            self._tenant_id,
            agent_type,
        )
        return demos

    async def clear_demonstrations(self, agent_type: str) -> None:
        """Replace the stored demonstrations with the empty set.

        The counterpart to ``save_demonstrations`` for an empty list: deletes
        the demo dataset so a subsequent ``load_demonstrations`` returns None.
        ``create_dataset`` cannot persist a zero-row frame, so an empty set is
        represented by the dataset's absence rather than an empty dataset.
        No-op when no dataset exists.
        """
        await self._provider.datasets.delete_dataset(
            self._demo_dataset_name(agent_type)
        )

    @staticmethod
    def _extract_demos_from_dataframe(
        df: pd.DataFrame,
    ) -> List[Dict[str, Any]]:
        """Extract demo dicts from a Phoenix dataset DataFrame.

        Phoenix may return flat columns (``input``, ``output``, ``metadata``)
        when ``input_keys``/``output_keys``/``metadata_keys`` were set, or nested
        dicts in ``input``/``output`` columns otherwise.  This method normalises
        both layouts to ``[{"input": ..., "output": ..., "metadata": ...}, ...]``.
        """
        demos: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            inp = row.get("input", "")
            out = row.get("output", "")
            meta = row.get("metadata", "")

            # Phoenix wraps each role's columns into a dict when there's
            # exactly one column per role — unwrap the single value.
            if isinstance(inp, dict) and len(inp) == 1 and "input" in inp:
                inp = inp["input"]
            if isinstance(out, dict) and len(out) == 1 and "output" in out:
                out = out["output"]
            if isinstance(meta, dict) and len(meta) == 1 and "metadata" in meta:
                meta = meta["metadata"]

            demos.append({"input": inp, "output": out, "metadata": meta})
        return demos

    def _blob_dataset_name(self, kind: str, key: str) -> str:
        return artifact_dataset_name(kind, self._tenant_id, key)

    def _blob_slot_name(self, kind: str, key: str, revision: int) -> str:
        """Dataset holding serving revision ``revision`` of blob ``kind/key``.

        Revisions rotate through ``_BLOB_RING_SLOTS`` slots, so the store holds
        the current revision and its predecessor and nothing else, and the slot
        a publication writes is neither of them.
        """
        return f"{self._blob_dataset_name(kind, key)}--r{revision % _BLOB_RING_SLOTS}"

    async def _read_blob_slot(
        self, kind: str, key: str, revision_parity: int
    ) -> Optional[Dict[str, Any]]:
        """The ``{revision, content}`` record in one slot, or None if absent."""
        name = self._blob_slot_name(kind, key, revision_parity)
        try:
            df = await self._provider.datasets.get_dataset(name=name)
        except (KeyError, DatasetNotFoundError):
            return None
        if df is None or df.empty:
            return None
        if "content" in df.columns:
            rows = [row.to_dict() for _, row in df.iterrows()]
        elif "input" in df.columns:
            rows = [
                row if isinstance(row, dict) else {"content": row}
                for row in df["input"].tolist()
            ]
        else:
            logger.warning(
                "Blob dataset %s has unexpected columns: %s", name, list(df.columns)
            )
            return None
        best: Optional[Dict[str, Any]] = None
        for row in rows:
            content = row.get("content")
            if not isinstance(content, str):
                continue
            try:
                revision = int(row.get("blob_revision"))
            except (TypeError, ValueError):
                continue
            # A publication appends, so two publications of one revision leave
            # two rows in the slot. The earlier row wins the tie: a publication
            # held up at the store cannot displace one that already landed.
            if best is None or revision > best["revision"]:
                best = {"revision": revision, "content": content}
        return best

    async def _read_blob_slots(
        self, kind: str, key: str
    ) -> List[Optional[Dict[str, Any]]]:
        """Every serving slot of blob ``kind/key``, read concurrently.

        A store outage names the logical blob, not the slot that happened to
        fail first: the slots are read concurrently, so the failing one is
        completion order, and operators and alerts key on the blob. The
        transport failure stays the cause.
        """
        try:
            return list(
                await asyncio.gather(
                    *(
                        self._read_blob_slot(kind, key, slot)
                        for slot in range(_BLOB_RING_SLOTS)
                    )
                )
            )
        except DatasetStoreUnavailableError as exc:
            blob = self._blob_dataset_name(kind, key)
            raise DatasetStoreUnavailableError(
                f"dataset store at {exc.endpoint} could not answer for blob "
                f"{blob!r}: {type(exc.__cause__).__name__}: {exc.__cause__}",
                endpoint=exc.endpoint,
                dataset=blob,
            ) from exc.__cause__

    async def save_blob(self, kind: str, key: str, content: str) -> str:
        """Publish an arbitrary string blob as the next serving revision.

        Intended for serialized models (DSPy JSON, XGBoost JSON),
        checkpoints, embedding caches, and other opaque string payloads.

        Revisions rotate through ``_BLOB_RING_SLOTS`` single-row datasets. A
        publication only ever adds: it writes its revision into the slot two
        revisions behind the committed one, which no reader resolves, so the
        committed revision and its predecessor stay readable throughout and a
        failed or interrupted publication leaves both in place.

        The slot holding revision ``revision - 2`` is pruned afterwards, and
        only when a re-read shows it still holds a revision that far behind.
        Phoenix has no compare-and-set, so two publications that take the same
        revision both land in one slot and the one that landed first is served;
        because no publication deletes the slot it writes, and none deletes a
        slot a re-read showed carrying a newer revision, readers resolve a
        complete revision throughout.

        Args:
            kind: Category (e.g. ``model``, ``checkpoint``, ``embeddings``).
            key: Identifier within the category.
            content: The string payload to store.

        Returns:
            Dataset identifier assigned by the store.
        """
        slots = await self._read_blob_slots(kind, key)
        committed = max(
            (slot for slot in slots if slot is not None),
            key=lambda slot: slot["revision"],
            default=None,
        )
        revision = 1 if committed is None else committed["revision"] + 1
        dataset_name = self._blob_slot_name(kind, key, revision)
        metadata = {
            "artifact_type": f"blob_{kind}",
            "key": key,
            "tenant_id": self._tenant_id,
            "blob_revision": revision,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_keys": ["content", "blob_revision"],
            "output_keys": [],
        }
        dataset_id = await self._provider.datasets.create_dataset(
            name=dataset_name,
            data=pd.DataFrame([{"content": content, "blob_revision": str(revision)}]),
            metadata=metadata,
        )
        published = await self._read_blob_slot(kind, key, revision)
        if published is None or published["revision"] < revision:
            raise RuntimeError(
                f"Blob {kind}/{key} revision {revision} for tenant "
                f"{self._tenant_id} is not readable after publication"
            )
        await self._prune_superseded_slot(kind, key, revision)
        logger.info(
            "Published blob %s/%s r%d for %s → dataset %s",
            kind,
            key,
            revision,
            self._tenant_id,
            dataset_id,
        )
        return dataset_id

    async def _prune_superseded_slot(self, kind: str, key: str, revision: int) -> None:
        """Drop the slot two revisions behind ``revision`` once it is readable.

        The slot is re-read first and left alone unless it still holds a
        revision at least two behind: a publication that lost a race would
        otherwise delete the slot a newer publication has already filled.
        """
        superseded = revision - 2
        if superseded < 0:
            return
        occupant = await self._read_blob_slot(kind, key, superseded)
        if occupant is None or occupant["revision"] > superseded:
            return
        await self._provider.datasets.delete_dataset(
            self._blob_slot_name(kind, key, superseded)
        )

    async def delete_blob(self, kind: str, key: str) -> None:
        """Delete every revision of a blob; a blob with none is left as is."""
        for slot in range(_BLOB_RING_SLOTS):
            await self._provider.datasets.delete_dataset(
                f"{self._blob_dataset_name(kind, key)}--r{slot}"
            )

    async def load_blob(self, kind: str, key: str) -> Optional[str]:
        """Load a string blob from its greatest readable serving revision.

        Returns:
            The stored string or ``None`` if no revision exists.
        """
        slots = [
            slot for slot in await self._read_blob_slots(kind, key) if slot is not None
        ]
        if not slots:
            logger.debug(
                "No blob revision found for %s/%s/%s", self._tenant_id, kind, key
            )
            return None
        content = max(slots, key=lambda slot: slot["revision"])["content"]
        logger.info(
            "Loaded blob %s/%s for %s (%d chars)",
            kind,
            key,
            self._tenant_id,
            len(content),
        )
        return content

    # --- versioned blobs (optimizer ledger) --------------------------------

    def _blob_state_key(self, kind: str, key: str) -> str:
        return f"blob_state_{kind}_{key}"

    @staticmethod
    def _blob_version_row(df: pd.DataFrame) -> Dict[str, Any]:
        """The single row of a version dataset, as written or as Phoenix returns it."""
        if "content" in df.columns:
            return df.iloc[-1].to_dict()
        if "input" in df.columns:
            row = df["input"].iloc[-1]
            if isinstance(row, dict):
                return row
        raise ValueError(
            f"Blob version dataset has unexpected columns: {list(df.columns)}"
        )

    async def save_blob_versioned(
        self,
        kind: str,
        key: str,
        content: str,
        *,
        consumed_example_ids: List[str],
        decision: str,
        scored: bool,
        score: Optional[float] = None,
        base_score: Optional[float],
        candidate_score: Optional[float],
        metric_id: Optional[str] = None,
        extra_ledger_fields: Optional[Mapping[str, Any]] = None,
    ) -> tuple[str, int]:
        """Persist ``content`` as the next version of blob ``kind/key`` with its ledger.

        The ledger row records exactly which examples produced this version
        (``consumed_example_ids``, ``span:<id>`` or ``approved:<id>``), the
        run's decision, the version score used for confirmation, ``metric_id``
        naming the metric that produced it, and how base and candidate scored.
        A version that records a score must name its metric, so scores from
        different metrics are never compared. Saving never moves the active
        pointer; ``activate_version`` does.

        Returns:
            ``(dataset_id, version)``.
        """
        consumed = _validate_consumed_example_ids(consumed_example_ids)
        if decision not in BLOB_VERSION_DECISIONS:
            raise ValueError(
                f"decision must be one of {sorted(BLOB_VERSION_DECISIONS)}, "
                f"got {decision!r}"
            )
        if (scored or score is not None) and not metric_id:
            raise ValueError(
                "metric_id is required when a version records a score "
                f"(kind={kind!r}, key={key!r})"
            )
        version = await self._get_next_version(kind, key)
        ledger = {
            "version": version,
            "kind": kind,
            "key": key,
            "consumed_example_ids": consumed,
            "decision": decision,
            "scored": bool(scored),
            "score": score,
            "base_score": base_score,
            "candidate_score": candidate_score,
            "metric_id": metric_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra_ledger_fields:
            extra_ledger = dict(extra_ledger_fields)
            reserved = set(ledger).intersection(extra_ledger)
            if reserved:
                raise ValueError(
                    "extra_ledger_fields overlaps reserved ledger keys: "
                    f"{sorted(reserved)}"
                )
            ledger.update(extra_ledger)
        dataset_name = self._versioned_dataset_name(kind, key, version)
        dataset_id = await self._provider.datasets.create_dataset(
            name=dataset_name,
            data=pd.DataFrame([{"content": content, "ledger": json.dumps(ledger)}]),
            metadata={
                "artifact_type": f"blob_{kind}",
                "key": key,
                "tenant_id": self._tenant_id,
                "version": version,
                "created_at": ledger["created_at"],
                "input_keys": ["content", "ledger"],
                "output_keys": [],
            },
        )
        logger.info(
            "Saved blob %s/%s v%d for %s (%s, %d examples) → dataset %s",
            kind,
            key,
            version,
            self._tenant_id,
            decision,
            len(consumed),
            dataset_id,
        )
        return dataset_id, version

    async def load_blob_version(
        self, kind: str, key: str, version: int
    ) -> tuple[str, Dict[str, Any]]:
        """Return ``(content, ledger)`` for one persisted version.

        Raises ``ValueError`` when the version does not exist.
        """
        dataset_name = self._versioned_dataset_name(kind, key, version)
        try:
            df = await self._provider.datasets.get_dataset(name=dataset_name)
        except (KeyError, DatasetNotFoundError) as exc:
            raise ValueError(
                f"No version {version} of blob {kind}/{key} exists for tenant "
                f"{self._tenant_id}"
            ) from exc
        if df is None or df.empty:
            raise ValueError(
                f"No version {version} of blob {kind}/{key} exists for tenant "
                f"{self._tenant_id}"
            )
        row = self._blob_version_row(df)
        content = row.get("content")
        raw_ledger = row.get("ledger")
        if not isinstance(content, str) or not isinstance(raw_ledger, str):
            raise ValueError(
                f"Blob {kind}/{key} v{version} for tenant {self._tenant_id} has no "
                "content/ledger row"
            )
        return content, json.loads(raw_ledger)

    async def get_blob_state(self, kind: str, key: str) -> Dict[str, Any]:
        """The activation pointer for blob ``kind/key``.

        Schema: ``{"active": {"version": int, "activated_at": ISO} | None}``.
        """
        raw = await self.load_blob("config", self._blob_state_key(kind, key))
        if not raw:
            return {"active": None}
        state = json.loads(raw)
        return {"active": state.get("active")}

    async def active_blob_version(self, kind: str, key: str) -> int | None:
        state = await self.get_blob_state(kind, key)
        active = state.get("active")
        if not isinstance(active, dict):
            return None
        version = active.get("version")
        if version is None:
            return None
        return int(version)

    async def activate_version(
        self, kind: str, key: str, version: int
    ) -> Dict[str, Any]:
        """Serve ``version`` of blob ``kind/key``.

        Copies the version's content into the last-write-wins blob the served
        process loads (``load_blob`` / ``load_optimized_module``) and records
        the pointer. Activating an older version is the rollback path.
        """
        content, _ = await self.load_blob_version(kind, key, version)
        await self.save_blob(kind, key, content)
        state = {
            "active": {
                "version": version,
                "activated_at": datetime.now(timezone.utc).isoformat(),
            }
        }
        await self.save_blob(
            "config", self._blob_state_key(kind, key), json.dumps(state)
        )
        logger.info(
            "Activated blob %s/%s v%d for %s", kind, key, version, self._tenant_id
        )
        return state

    def _active_blob_state(self, version: int) -> Dict[str, Any]:
        return {
            "active": {
                "version": version,
                "activated_at": datetime.now(timezone.utc).isoformat(),
            }
        }

    async def activate_version_guarded(
        self, kind: str, key: str, version: int
    ) -> Dict[str, Any]:
        """Serve ``version`` unless a newer active version has already won.

        This helper is optimistic, not transactional: it re-reads the active
        version marker and the saved version history after publishing. If a
        newer version is visible, it repairs the active blob to that newer
        content before returning. That keeps the final active marker/content
        pair aligned with the highest version observed during the call, but it
        does not coordinate concurrent replicas.
        """
        desired_version = version
        desired_content, _ = await self.load_blob_version(kind, key, desired_version)

        while True:
            current_version = await self.active_blob_version(kind, key)

            if current_version is not None and current_version > desired_version:
                desired_version = current_version
                desired_content, _ = await self.load_blob_version(
                    kind, key, desired_version
                )

            await self.save_blob(kind, key, desired_content)
            await self.save_blob(
                "config",
                self._blob_state_key(kind, key),
                json.dumps(self._active_blob_state(desired_version)),
            )

            confirmed_version = await self.active_blob_version(kind, key)
            if confirmed_version is not None and confirmed_version > desired_version:
                desired_version = confirmed_version
                desired_content, _ = await self.load_blob_version(
                    kind, key, desired_version
                )
                continue

            latest_version = await self._get_next_version(kind, key) - 1
            if latest_version > desired_version:
                desired_version = latest_version
                desired_content, _ = await self.load_blob_version(
                    kind, key, desired_version
                )
                continue

            logger.info(
                "Activated blob %s/%s v%d for %s",
                kind,
                key,
                desired_version,
                self._tenant_id,
            )
            return await self.get_blob_state(kind, key)

    def _versioned_dataset_name(self, kind: str, agent_type: str, version: int) -> str:
        return artifact_dataset_name(kind, self._tenant_id, f"{agent_type}-v{version}")

    async def _get_next_version(self, kind: str, agent_type: str) -> int:
        """Probe versioned dataset names sequentially to find the next version.

        DatasetStore has no list_datasets(), so we probe v1, v2, ... until
        get_dataset raises DatasetNotFoundError/KeyError (not found).
        """
        v = 1
        while True:
            name = self._versioned_dataset_name(kind, agent_type, v)
            try:
                df = await self._provider.datasets.get_dataset(name=name)
                if df is None or df.empty:
                    break
                v += 1
            except (KeyError, DatasetNotFoundError):
                break
        return v

    async def save_prompts_versioned(
        self, agent_type: str, prompts: Dict[str, str]
    ) -> tuple[str, int]:
        """Save prompts with auto-incrementing version.

        Returns:
            Tuple of (dataset_id, version_number).
        """
        version = await self._get_next_version("prompts", agent_type)
        rows = [{"name": k, "value": v} for k, v in prompts.items()]
        df = pd.DataFrame(rows)
        dataset_name = self._versioned_dataset_name("prompts", agent_type, version)
        dataset_id = await self._provider.datasets.create_dataset(
            name=dataset_name,
            data=df,
            metadata={
                "artifact_type": "dspy_prompts",
                "agent_type": agent_type,
                "tenant_id": self._tenant_id,
                "version": version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "input_keys": ["name"],
                "output_keys": ["value"],
            },
        )
        logger.info(
            "Saved prompts v%d for %s/%s → dataset %s",
            version,
            self._tenant_id,
            agent_type,
            dataset_id,
        )
        return dataset_id, version

    async def save_demonstrations_versioned(
        self, agent_type: str, demos: List[Dict[str, Any]]
    ) -> tuple[str, int]:
        """Save demonstrations with auto-incrementing version.

        Returns:
            Tuple of (dataset_id, version_number).
        """
        version = await self._get_next_version("demos", agent_type)
        df = pd.DataFrame(demos)
        dataset_name = self._versioned_dataset_name("demos", agent_type, version)
        dataset_id = await self._provider.datasets.create_dataset(
            name=dataset_name,
            data=df,
            metadata={
                "artifact_type": "dspy_demos",
                "agent_type": agent_type,
                "tenant_id": self._tenant_id,
                "version": version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "input_keys": ["input"],
                "output_keys": ["output"],
                "metadata_keys": ["metadata"] if "metadata" in df.columns else [],
            },
        )
        logger.info(
            "Saved demonstrations v%d for %s/%s → dataset %s",
            version,
            self._tenant_id,
            agent_type,
            dataset_id,
        )
        return dataset_id, version

    async def list_versions(self, kind: str, agent_type: str) -> List[Dict[str, Any]]:
        """List all versions of a dataset kind for an agent type.

        Probes v1, v2, ... sequentially until no dataset is found.

        Args:
            kind: ``prompts`` or ``demos``.
            agent_type: Agent identifier.

        Returns:
            List of dicts with ``version`` and ``name`` keys,
            sorted by version ascending.
        """
        versions = []
        v = 1
        while True:
            name = self._versioned_dataset_name(kind, agent_type, v)
            try:
                df = await self._provider.datasets.get_dataset(name=name)
                if df is None or df.empty:
                    break
                versions.append({"version": v, "name": name})
                v += 1
            except (KeyError, DatasetNotFoundError):
                break
        return versions

    async def get_version_lineage(
        self, kind: str, agent_type: str
    ) -> List[Dict[str, Any]]:
        """Get version lineage with metadata for each version.

        Returns:
            List of version info dicts including metadata from each dataset.
        """
        versions = await self.list_versions(kind, agent_type)
        lineage = []
        for v_info in versions:
            entry = {**v_info}
            try:
                df = await self._provider.datasets.get_dataset(name=v_info["name"])
                entry["row_count"] = len(df) if df is not None else 0
            except (KeyError, DatasetNotFoundError):
                entry["row_count"] = 0
                df = None
            if df is not None and not df.empty:
                row = self._blob_version_row_or_none(df)
                raw_ledger = row.get("ledger") if row else None
                if isinstance(raw_ledger, str):
                    ledger = json.loads(raw_ledger)
                    entry.update(
                        {
                            field: ledger[field]
                            for field in (
                                "consumed_example_ids",
                                "decision",
                                "scored",
                                "base_score",
                                "candidate_score",
                                "created_at",
                            )
                        }
                    )
                    entry["score"] = ledger.get("score")
                    entry["metric_id"] = ledger.get("metric_id")
            lineage.append(entry)
        return lineage

    @classmethod
    def _blob_version_row_or_none(cls, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        try:
            return cls._blob_version_row(df)
        except ValueError:
            return None

    # --- canary state machine ---------------------------------------------

    def _state_blob_key(self, agent_type: str) -> str:
        return f"artefact_state_{agent_type}"

    async def get_artefact_state(self, agent_type: str) -> Dict[str, Any]:
        """Return the current state machine snapshot for an agent.

        Schema:
            {
              "active":   {"version": int, "promoted_at": ISO} | None,
              "canary":   {"version": int, "promoted_at": ISO,
                           "traffic_pct": int} | None,
              "retired":  [{"version": int, "retired_at": ISO,
                            "reason": str}, ...]
            }

        Backed by ``save_blob`` for atomicity (single JSON document).
        """
        raw = await self.load_blob("config", self._state_blob_key(agent_type))
        if not raw:
            return {"active": None, "canary": None, "retired": []}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "Artefact state blob for %s/%s was not JSON; resetting",
                self._tenant_id,
                agent_type,
            )
            return {"active": None, "canary": None, "retired": []}

    async def _save_artefact_state(
        self, agent_type: str, state: Dict[str, Any]
    ) -> None:
        await self.save_blob(
            "config",
            self._state_blob_key(agent_type),
            json.dumps(state, default=str),
        )
        self._invalidate_request_cache(agent_type)

    async def promote_to_canary(
        self,
        agent_type: str,
        version: int,
        *,
        traffic_pct: int = 10,
    ) -> Dict[str, Any]:
        """Mark a versioned artefact as the canary at ``traffic_pct`` % traffic.

        Replaces any existing canary (the previous canary moves to retired
        with a synthetic ``retired_at``). The active artefact is untouched.
        """
        if not 1 <= traffic_pct <= 100:
            raise ValueError(f"traffic_pct must be in [1, 100]; got {traffic_pct}")
        state = await self.get_artefact_state(agent_type)
        if state.get("canary"):
            state.setdefault("retired", []).append(
                {
                    "version": state["canary"]["version"],
                    "retired_at": datetime.now(timezone.utc).isoformat(),
                    "reason": "superseded_by_new_canary",
                }
            )
        state["canary"] = {
            "version": version,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
            "traffic_pct": traffic_pct,
        }
        await self._save_artefact_state(agent_type, state)
        return state

    async def _clear_active_prompts(self, agent_type: str) -> None:
        """Delete the un-versioned active prompts dataset (no-op if absent)."""
        await self._provider.datasets.delete_dataset(
            self._prompt_dataset_name(agent_type)
        )

    async def _clear_active_demonstrations(self, agent_type: str) -> None:
        """Delete the un-versioned active demos dataset (no-op if absent)."""
        await self.clear_demonstrations(agent_type)

    async def promote_canary_to_active(self, agent_type: str) -> Dict[str, Any]:
        """Promote the current canary to active. Previous active retired."""
        state = await self.get_artefact_state(agent_type)
        if not state.get("canary"):
            raise ValueError(
                f"no canary set for {self._tenant_id}/{agent_type}; "
                "call promote_to_canary first"
            )

        if state.get("active"):
            state.setdefault("retired", []).append(
                {
                    "version": state["active"]["version"],
                    "retired_at": datetime.now(timezone.utc).isoformat(),
                    "reason": "superseded_by_canary_promotion",
                }
            )

        canary_version = state["canary"]["version"]
        state["active"] = {
            "version": canary_version,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
        }
        state["canary"] = None
        # Active dataset content needs to land at the un-versioned name agents
        # read at __init__. Copy from the versioned snapshot. Pre-read the
        # current content first, then run the copy AND the state save inside one
        # compensation scope: the copy is itself two sequential writes (prompts
        # then demos), so a mid-copy failure (demos save fails after prompts
        # landed) is as torn as a state-save failure. On any failure the previous
        # active prompts + demos are restored so the un-versioned datasets and
        # the state blob never disagree about which version is live.
        previous_prompts = await self.load_prompts(agent_type)
        previous_demos = await self.load_demonstrations(agent_type)
        try:
            await self._restore_active_from_version(agent_type, canary_version)
            await self._save_artefact_state(agent_type, state)
        except Exception:
            try:
                if previous_prompts is not None:
                    await self.save_prompts(agent_type, previous_prompts)
                else:
                    await self._clear_active_prompts(agent_type)
                if previous_demos is not None:
                    await self.save_demonstrations(agent_type, previous_demos)
                else:
                    await self._clear_active_demonstrations(agent_type)
                logger.warning(
                    "Canary promotion failed for %s/%s; previous active "
                    "artefacts restored",
                    self._tenant_id,
                    agent_type,
                )
            except Exception:
                logger.exception(
                    "Canary promotion failed for %s/%s and the active restore "
                    "also failed; active content may be v%d but the state blob "
                    "still points at the previous version",
                    self._tenant_id,
                    agent_type,
                    canary_version,
                )
            raise
        return state

    async def retire_canary(
        self, agent_type: str, *, reason: str = "manual_retire"
    ) -> Dict[str, Any]:
        """Drop the current canary back to retired (active untouched)."""
        state = await self.get_artefact_state(agent_type)
        if not state.get("canary"):
            return state
        state.setdefault("retired", []).append(
            {
                "version": state["canary"]["version"],
                "retired_at": datetime.now(timezone.utc).isoformat(),
                "reason": reason,
            }
        )
        state["canary"] = None
        await self._save_artefact_state(agent_type, state)
        return state

    async def _restore_active_from_version(self, agent_type: str, version: int) -> None:
        """Copy a versioned artefact pair (prompts + demos) into the active slot.

        A version may legitimately carry prompts without demos (a prompts-only
        optimization never snapshots a demos dataset), so that shape restores the
        prompts and leaves the active demos as-is. The torn case is the reverse:
        the prompts snapshot lost while the demos survive — restoring only the
        demos would leave the active slot as old prompts + new demos while the
        state blob claims the new version. Refuse that with a raise so the
        caller's compensation restores the previous active. Reads happen before
        any write, so a refusal writes nothing; a real backend outage (any
        non-KeyError/DatasetNotFoundError from get_dataset) propagates unchanged.
        """
        prompts_name = self._versioned_dataset_name("prompts", agent_type, version)
        demos_name = self._versioned_dataset_name("demos", agent_type, version)

        _absent = object()
        prompts: Any = _absent
        try:
            df = await self._provider.datasets.get_dataset(name=prompts_name)
            prompts = self._extract_prompts_from_dataframe(df)
        except (KeyError, DatasetNotFoundError):
            pass
        demos: Any = _absent
        try:
            df = await self._provider.datasets.get_dataset(name=demos_name)
            demos = df.to_dict(orient="records")
        except (KeyError, DatasetNotFoundError):
            pass

        prompts_present = prompts is not _absent
        demos_present = demos is not _absent
        if demos_present and not prompts_present:
            raise ValueError(
                f"Asymmetric versioned snapshot for {self._tenant_id}/{agent_type} "
                f"v{version}: demos present but prompts absent; refusing to "
                "restore a torn active slot (old prompts + new demos)"
            )
        if not prompts_present and not demos_present:
            logger.warning(
                "No versioned artefacts at v%d for %s/%s; active left as-is",
                version,
                self._tenant_id,
                agent_type,
            )
            return
        if prompts_present:
            await self.save_prompts(agent_type, prompts)
        if demos_present:
            await self.save_demonstrations(agent_type, demos)

    @staticmethod
    def _route_to_canary(request_seed: str, traffic_pct: int) -> bool:
        """Stable routing decision: hash(request_seed) → canary iff in band."""
        import hashlib as _hashlib

        digest = _hashlib.sha1(request_seed.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 100
        return bucket < int(traffic_pct)

    async def load_for_request(
        self,
        agent_type: str,
        *,
        request_seed: str,
        variant_id: str = DEFAULT_VARIANT_ID,
    ) -> Dict[str, Any]:
        """Choose canary vs active for a given request and return its prompts.

        Returns ``{"prompts": ..., "served_from": "active|canary|default",
        "version": int | None, "variant_id": str}``. Stable per request_seed.

        When ``variant_id`` is non-default, the dataset names
        consulted are the variant-qualified ones
        (``dspy-prompts-{tenant}-{agent}::variant={vid}-vN``). Two variants
        of the same agent therefore have entirely separate canary state +
        prompts datasets, so an operator can canary a tenant-specific
        signature variant without disturbing the default.
        """
        # Apply variant qualification once; downstream lookups use this key.
        agent_key = self.qualified_agent_key(agent_type, variant_id)
        state = await self._request_state(agent_key)
        canary = state.get("canary")
        active = state.get("active")

        if canary and self._route_to_canary(
            request_seed, int(canary.get("traffic_pct", 10))
        ):
            try:
                prompts = await self._request_prompts(
                    self._versioned_dataset_name(
                        "prompts", agent_key, int(canary["version"])
                    )
                )
                return {
                    "prompts": prompts,
                    "served_from": "canary",
                    "version": int(canary["version"]),
                    "variant_id": variant_id,
                }
            except (KeyError, DatasetNotFoundError):
                logger.warning(
                    "canary v%d dataset missing for %s/%s (variant=%s); falling back",
                    canary["version"],
                    self._tenant_id,
                    agent_type,
                    variant_id,
                )

        if active is not None:
            try:
                prompts = await self._request_prompts(
                    self._versioned_dataset_name(
                        "prompts", agent_key, int(active["version"])
                    )
                )
                return {
                    "prompts": prompts,
                    "served_from": "active",
                    "version": int(active["version"]),
                    "variant_id": variant_id,
                }
            except (KeyError, DatasetNotFoundError):
                pass

        return {
            "prompts": await self._request_default_prompts(agent_key),
            "served_from": "default",
            "version": None,
            "variant_id": variant_id,
        }

    async def _request_state(self, agent_key: str) -> Dict[str, Any]:
        """Cached artefact-state read for the hot request path."""
        cached = self._request_cache_get(f"state::{agent_key}")
        if cached is not _CACHE_MISS:
            return cached
        state = await self.get_artefact_state(agent_key)
        self._request_cache_put(f"state::{agent_key}", state)
        return state

    async def _request_prompts(self, dataset_name: str) -> Dict[str, str]:
        """Cached versioned-prompts read; raises on a missing dataset so the
        caller's fallback logic still runs."""
        cached = self._request_cache_get(f"prompts::{dataset_name}")
        if cached is not _CACHE_MISS:
            return cached
        df = await self._provider.datasets.get_dataset(name=dataset_name)
        prompts = self._extract_prompts_from_dataframe(df)
        self._request_cache_put(f"prompts::{dataset_name}", prompts)
        return prompts

    async def _request_default_prompts(
        self, agent_key: str
    ) -> Optional[Dict[str, str]]:
        """Cached default (un-versioned) prompts read."""
        cached = self._request_cache_get(f"defaultprompts::{agent_key}")
        if cached is not _CACHE_MISS:
            return cached
        prompts = await self.load_prompts(agent_key)
        self._request_cache_put(f"defaultprompts::{agent_key}", prompts)
        return prompts

    async def snapshot_active(self, agent_type: str) -> Optional[Dict[str, Any]]:
        """Snapshot the current active prompts + demos as a versioned pair.

        Used by ``promote_if_better`` *before* it overwrites the active
        artefacts so a rollback CLI has something to restore. Returns a
        dict ``{prompts_version, demos_version}`` or None when there are no
        active artefacts to snapshot.
        """
        active_prompts = await self.load_prompts(agent_type)
        active_demos = await self.load_demonstrations(agent_type)
        if not active_prompts and not active_demos:
            return None

        snapshot: Dict[str, Any] = {}
        if active_prompts:
            _, v_p = await self.save_prompts_versioned(agent_type, active_prompts)
            snapshot["prompts_version"] = v_p
        if active_demos:
            _, v_d = await self.save_demonstrations_versioned(agent_type, active_demos)
            snapshot["demos_version"] = v_d
        return snapshot

    async def rollback_to_version(
        self,
        agent_type: str,
        prompts_version: Optional[int] = None,
        demos_version: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Restore active artefacts from a previously-snapshotted version.

        Reads the ``dspy-prompts-{tenant}-{agent}-v{N}`` (and demos) datasets,
        re-promotes their content as the active ones AND moves the artefact
        state machine ``load_for_request`` reads to that version, retiring the
        superseded active and any canary with reason ``rollback``. A
        demos-only rollback leaves the state alone: the served identity is the
        prompts version. The currently-active artefacts are themselves
        snapshotted first so the rollback is itself reversible. Returns a
        summary dict.
        """
        # Snapshot current state so the operator can undo the rollback.
        backup_versions = await self.snapshot_active(agent_type) or {}

        result: Dict[str, Any] = {
            "agent_type": agent_type,
            "backup_versions": backup_versions,
            "restored": {},
        }

        # Resolve BOTH target datasets before writing either, so a missing
        # version raises before any active write — never after save_prompts
        # already landed (which would leave new prompts + old demos torn).
        _absent = object()
        new_prompts: Any = _absent
        if prompts_version is not None:
            name = self._versioned_dataset_name("prompts", agent_type, prompts_version)
            try:
                df = await self._provider.datasets.get_dataset(name=name)
            except (KeyError, DatasetNotFoundError) as exc:
                raise ValueError(
                    f"prompts version {prompts_version} not found for "
                    f"{self._tenant_id}/{agent_type}"
                ) from exc
            new_prompts = self._extract_prompts_from_dataframe(df)

        new_demos: Any = _absent
        if demos_version is not None:
            name = self._versioned_dataset_name("demos", agent_type, demos_version)
            try:
                df = await self._provider.datasets.get_dataset(name=name)
            except (KeyError, DatasetNotFoundError) as exc:
                raise ValueError(
                    f"demos version {demos_version} not found for "
                    f"{self._tenant_id}/{agent_type}"
                ) from exc
            new_demos = df.to_dict(orient="records")

        if new_prompts is _absent and new_demos is _absent:
            raise ValueError(
                "rollback_to_version called with both prompts_version and "
                "demos_version as None — nothing to restore"
            )

        # Restore both under one compensation scope: a mid-rollback failure
        # (demos save fails after prompts landed) restores the previous active
        # pair so the slot never disagrees with itself.
        previous_prompts = await self.load_prompts(agent_type)
        previous_demos = await self.load_demonstrations(agent_type)
        previous_state = None
        rolled_back_state = None
        if new_prompts is not _absent:
            rolled_back_state = await self.get_artefact_state(agent_type)
            previous_state = json.loads(json.dumps(rolled_back_state, default=str))
            retired_at = datetime.now(timezone.utc).isoformat()
            retired = rolled_back_state.setdefault("retired", [])
            for slot in ("active", "canary"):
                superseded = rolled_back_state.get(slot)
                if superseded:
                    retired.append(
                        {
                            "version": superseded["version"],
                            "retired_at": retired_at,
                            "reason": "rollback",
                        }
                    )
            rolled_back_state["active"] = {
                "version": prompts_version,
                "promoted_at": retired_at,
            }
            rolled_back_state["canary"] = None
        try:
            if new_prompts is not _absent:
                await self.save_prompts(agent_type, new_prompts)
                result["restored"]["prompts_version"] = prompts_version
            if new_demos is not _absent:
                await self.save_demonstrations(agent_type, new_demos)
                result["restored"]["demos_version"] = demos_version
            if rolled_back_state is not None:
                await self._save_artefact_state(agent_type, rolled_back_state)
                result["state"] = rolled_back_state
        except Exception:
            try:
                if previous_prompts is not None:
                    await self.save_prompts(agent_type, previous_prompts)
                if previous_demos is not None:
                    await self.save_demonstrations(agent_type, previous_demos)
                if previous_state is not None:
                    await self._save_artefact_state(agent_type, previous_state)
                logger.warning(
                    "Rollback failed for %s/%s; previous active artefacts restored",
                    self._tenant_id,
                    agent_type,
                )
            except Exception:
                logger.exception(
                    "Rollback failed for %s/%s and the restore also failed; "
                    "active prompts/demos may be torn",
                    self._tenant_id,
                    agent_type,
                )
            raise
        logger.info(
            "Rolled back %s/%s to %s (backup snapshots: %s)",
            self._tenant_id,
            agent_type,
            result["restored"],
            backup_versions,
        )
        return result

    async def promote_if_better(
        self,
        agent_type: str,
        candidate_prompts: Dict[str, str],
        candidate_demos: Optional[List[Dict[str, Any]]],
        baseline_score: float,
        candidate_score: float,
        *,
        tolerance: float = 0.0,
        min_improvement: float = 0.0,
        gate: Optional[PromotionGate] = None,
        max_score: Optional[float] = None,
        serve_versioned: bool = False,
        optimizer: str = "unknown",
        train_examples: Optional[int] = None,
        run_id: Optional[str] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
        snapshot_before_promote: bool = True,
    ) -> ExperimentMetrics:
        """Regression-reject gate — promote a candidate only when it wins.

        Compares candidate against baseline on a held-out score. The candidate
        is *promoted* (prompts + demos saved, becoming the active artefact)
        only when ``candidate_score >= baseline_score - tolerance``. Otherwise
        it is *rejected*: prompts/demos are NOT saved, and the experiment is
        recorded with ``promoted=False`` plus a ``rejection_reason`` so
        operators can audit why a recompile did not flip active.

        Either outcome lands as a typed ``ExperimentMetrics`` row in the
        per-agent experiments dataset, so the loop is observable end-to-end:
        rejected runs stay in the ledger with their scores, not silently
        discarded.

        Args:
            agent_type: Agent identifier the artefacts belong to.
            candidate_prompts: New prompts to consider for promotion.
            candidate_demos: Optional new demos.
            baseline_score: Score of the currently-active artefacts.
            candidate_score: Score of the candidate on the same eval set.
            tolerance: Allowed regression band; defaults to 0 (strict win).
                Pass a small positive value (e.g. 0.005) to tolerate noise.
            min_improvement: Required margin over the baseline; the candidate
                must score at least ``baseline + min_improvement - tolerance``
                to promote.
            gate: The tenant's ``PromotionGate``. With it the required margin
                is ``gate.required_gain(baseline_score, max_score)`` and a
                baseline at ``max_score`` never promotes; ``min_improvement``
                must be left at 0.
            max_score: The metric's maximum; required with ``gate``.
            serve_versioned: When True, a winning candidate is served through
                the canary state machine (``save_prompts_versioned`` →
                ``promote_to_canary`` → ``promote_canary_to_active``) so both
                read seams — the init-time un-versioned active datasets and
                the request-time overlay keyed off the state blob — pick up
                the new version. The served version lands in
                ``extra_metrics["served_version"]``. When False (default),
                the win overwrites the un-versioned active artefacts only.
            optimizer: Name of the optimizer that produced the candidate.
            train_examples: Number of examples the optimizer compiled against.
            run_id: Caller-supplied id; auto-generated when omitted.
            extra_metrics: Additional metrics to log under ``extra_metrics``.

        Returns:
            The ``ExperimentMetrics`` record persisted for this run. Inspect
            ``record.promoted`` to branch on the outcome.
        """
        if tolerance < 0:
            raise ValueError(f"tolerance must be >= 0; got {tolerance}")
        if min_improvement < 0:
            raise ValueError(f"min_improvement must be >= 0; got {min_improvement}")
        if (gate is None) != (max_score is None):
            raise ValueError("gate and max_score are passed together")
        if gate is not None and min_improvement:
            raise ValueError(
                "min_improvement is derived from the gate; pass one or the other"
            )

        improvement = candidate_score - baseline_score
        at_max_score = False
        if gate is not None:
            min_improvement = gate.required_gain(baseline_score, max_score)
            at_max_score = baseline_score >= max_score
            promoted = gate.promotes(
                candidate_score, baseline_score, max_score, tolerance=tolerance
            )
        else:
            promoted = candidate_score >= baseline_score + min_improvement - tolerance
        threshold = baseline_score + min_improvement - tolerance

        rid = run_id or _generate_run_id()
        extras: Dict[str, Any] = dict(extra_metrics or {})
        extras["tolerance"] = tolerance
        extras["min_improvement"] = min_improvement
        if gate is not None:
            extras["improvement_threshold"] = gate.improvement_threshold
            extras["gap_share"] = gate.gap_share
            extras["max_score"] = max_score

        if promoted:
            # Snapshot the about-to-be-overwritten active artefacts as
            # versioned datasets so a future rollback can restore them. Best
            # effort: snapshot failures are logged and recorded in extras
            # but never block the promotion itself.
            if snapshot_before_promote:
                try:
                    snap = await self.snapshot_active(agent_type)
                    if snap:
                        extras["pre_promote_snapshot"] = snap
                except Exception as exc:
                    logger.warning(
                        "Pre-promote snapshot failed for %s/%s: %s — promotion "
                        "will proceed but rollback may not be available",
                        self._tenant_id,
                        agent_type,
                        exc,
                    )
            if serve_versioned:
                _, version = await self.save_prompts_versioned(
                    agent_type, candidate_prompts
                )
                if candidate_demos is not None:
                    _, demos_version = await self.save_demonstrations_versioned(
                        agent_type, candidate_demos
                    )
                    if demos_version != version:
                        # The state blob tracks one version number; the
                        # restore-from-version copy would miss demos at a
                        # different counter, so land them directly too.
                        await self.save_demonstrations(agent_type, candidate_demos)
                await self.promote_to_canary(agent_type, version, traffic_pct=100)
                try:
                    await self.promote_canary_to_active(agent_type)
                except Exception:
                    # promote_canary_to_active restores the active datasets on
                    # failure but leaves the canary@100% just persisted, which
                    # would serve the candidate to ALL traffic despite the
                    # promotion raising. Retire it so no unpromoted candidate
                    # silently serves.
                    try:
                        await self.retire_canary(
                            agent_type, reason="failed_active_promotion"
                        )
                    except Exception:
                        logger.exception(
                            "Active promotion failed for %s/%s and retiring the "
                            "canary@100%% also failed; the candidate may still "
                            "serve all traffic via the canary overlay",
                            self._tenant_id,
                            agent_type,
                        )
                    raise
                extras["served_version"] = version
            else:
                # save_prompts then save_demonstrations are two sequential
                # writes; a demos failure after prompts landed leaves the active
                # slot torn (new prompts + old demos). Pre-read and restore on
                # failure, mirroring promote_canary_to_active.
                previous_prompts = await self.load_prompts(agent_type)
                previous_demos = await self.load_demonstrations(agent_type)
                try:
                    await self.save_prompts(agent_type, candidate_prompts)
                    if candidate_demos is not None:
                        await self.save_demonstrations(agent_type, candidate_demos)
                except Exception:
                    try:
                        if previous_prompts is not None:
                            await self.save_prompts(agent_type, previous_prompts)
                        else:
                            await self._clear_active_prompts(agent_type)
                        if previous_demos is not None:
                            await self.save_demonstrations(agent_type, previous_demos)
                        else:
                            await self._clear_active_demonstrations(agent_type)
                        logger.warning(
                            "Non-versioned promotion failed for %s/%s; previous "
                            "active artefacts restored",
                            self._tenant_id,
                            agent_type,
                        )
                    except Exception:
                        logger.exception(
                            "Non-versioned promotion failed for %s/%s and the "
                            "restore also failed; active prompts/demos may be torn",
                            self._tenant_id,
                            agent_type,
                        )
                    raise
            logger.info(
                "Promoted candidate for %s/%s: candidate=%.4f baseline=%.4f "
                "(improvement=%.4f, min_improvement=%.4f, tolerance=%.4f)",
                self._tenant_id,
                agent_type,
                candidate_score,
                baseline_score,
                improvement,
                min_improvement,
                tolerance,
            )
        else:
            if at_max_score:
                extras["rejection_reason"] = (
                    f"baseline {baseline_score:.4f} is at the metric's maximum "
                    f"{max_score:.4f}; candidate_score={candidate_score:.4f} "
                    "cannot improve on it"
                )
            else:
                extras["rejection_reason"] = (
                    f"candidate_score={candidate_score:.4f} < required "
                    f"{threshold:.4f} (baseline {baseline_score:.4f} + "
                    f"min_improvement {min_improvement:.4f} - tolerance "
                    f"{tolerance:.4f}); improvement={improvement:.4f} — "
                    "regression-rejected"
                )
            logger.warning(
                "Rejected candidate for %s/%s: candidate=%.4f baseline=%.4f "
                "(regression=%.4f, tolerance=%.4f) — active artefacts "
                "unchanged, experiment logged for audit",
                self._tenant_id,
                agent_type,
                candidate_score,
                baseline_score,
                -improvement,
                tolerance,
            )

        record = ExperimentMetrics(
            tenant_id=self._tenant_id,
            agent_type=agent_type,
            run_id=rid,
            timestamp=datetime.now(timezone.utc).isoformat(),
            optimizer=optimizer,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            improvement=improvement,
            promoted=promoted,
            train_examples=train_examples,
            extra_metrics=extras,
        )
        await self.save_experiment(record)
        return record

    async def save_experiment(self, metrics: ExperimentMetrics) -> str:
        """Persist a typed ``ExperimentMetrics`` record.

        Each call appends a row to ``dspy-experiments-{tenant}-{agent}``.
        PhoenixProvider's ``append_to_dataset`` adds examples to the same
        dataset (a new Phoenix version), so ``get_dataset`` always returns
        the full history.

        The previous workaround (``save_blob`` overwriting per-agent) lost
        history every run; this implementation makes the experiment ledger
        a real, queryable artefact comparable to prompts/demos.
        """
        if metrics.tenant_id != self._tenant_id:
            raise ValueError(
                f"ExperimentMetrics.tenant_id={metrics.tenant_id!r} does not "
                f"match ArtifactManager.tenant_id={self._tenant_id!r}"
            )
        dataset_name = self._experiments_dataset_name(metrics.agent_type)
        row_df = pd.DataFrame([metrics.to_row()])

        # First run: create the dataset; subsequent runs: append. Every
        # metric column is sent as metadata_keys so Phoenix's
        # to_dataframe() round-trip preserves them under their original
        # names — without metadata_keys, Phoenix collapses unclassified
        # columns and the from_row read raises KeyError on tenant_id.
        all_columns = list(row_df.columns)
        try:
            await self._provider.datasets.append_to_dataset(
                name=dataset_name,
                data=row_df,
                metadata={"metadata_keys": all_columns},
            )
            return dataset_name
        except (KeyError, ValueError):
            dataset_id = await self._provider.datasets.create_dataset(
                name=dataset_name,
                data=row_df,
                metadata={
                    "artifact_type": "dspy_experiments",
                    "agent_type": metrics.agent_type,
                    "tenant_id": self._tenant_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "metadata_keys": all_columns,
                },
            )
            logger.info(
                "Created experiments dataset for %s/%s → %s",
                self._tenant_id,
                metrics.agent_type,
                dataset_id,
            )
            return dataset_id

    async def load_experiments(self, agent_type: str) -> List[ExperimentMetrics]:
        """Return the full experiment history for an agent in chronological order.

        ``get_dataset`` on the base name returns the latest Phoenix version,
        which carries every appended row. Empty list when no experiments
        have been logged.
        """
        dataset_name = self._experiments_dataset_name(agent_type)
        latest_df = await self._latest_versioned_dataset(dataset_name)
        if latest_df is None or latest_df.empty:
            return []

        records = [
            ExperimentMetrics.from_row(row.to_dict()) for _, row in latest_df.iterrows()
        ]
        # Defensive sort: timestamps are ISO-8601, so lexical sort == chronological.
        records.sort(key=lambda m: m.timestamp)
        return records

    async def load_latest_experiment(
        self, agent_type: str
    ) -> Optional[ExperimentMetrics]:
        """Return the most recent experiment record, or None if none exist."""
        history = await self.load_experiments(agent_type)
        return history[-1] if history else None

    async def _latest_versioned_dataset(self, base_name: str) -> Optional[pd.DataFrame]:
        """Load the dataset's full history.

        The base dataset carries every appended row (Phoenix versions the
        same dataset on append). The ``{base_name}_v{ts}`` enumeration below
        remains only to read side datasets written by the pre-native-append
        implementation.
        """
        # The base name is authoritative — appends land here.
        try:
            df = await self._provider.datasets.get_dataset(name=base_name)
            return df
        except (KeyError, DatasetNotFoundError):
            pass

        # Otherwise enumerate ``base_name_vYYYYMMDD_HHMMSS`` datasets via
        # the provider's listing API if available, fall back to a
        # bounded scan of recent timestamps.
        listing = getattr(self._provider.datasets, "list_datasets", None)
        if listing is not None:
            names = [dataset["name"] for dataset in await listing()]
            candidates = [n for n in names if n.startswith(f"{base_name}_v")]
            if candidates:
                latest = sorted(candidates)[-1]
                return await self._provider.datasets.get_dataset(name=latest)
        return None


def _generate_run_id() -> str:
    """Cheap monotonic-ish run id without pulling in extra deps."""
    import uuid

    return uuid.uuid4().hex


def _signature_contract(signature_state: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the DSPy signature contract persisted in module state."""
    if not isinstance(signature_state, Mapping):
        raise TypeError("DSPy signature state must be a mapping")

    fields = signature_state["fields"]
    if not isinstance(fields, list):
        raise TypeError("DSPy signature fields must be a list")

    return {
        "instructions": signature_state["instructions"],
        "fields": [
            {
                "prefix": field["prefix"],
                "description": field["description"],
            }
            for field in fields
        ],
    }


def _signature_mismatch_reason(
    live_signature: Mapping[str, Any], artifact_signature: Mapping[str, Any]
) -> Optional[str]:
    """Describe the first signature contract difference between two states."""
    if live_signature["instructions"] != artifact_signature["instructions"]:
        return "instructions"

    live_fields = live_signature["fields"]
    artifact_fields = artifact_signature["fields"]
    if len(live_fields) != len(artifact_fields):
        return f"field count {len(artifact_fields)} != {len(live_fields)}"

    for index, (live_field, artifact_field) in enumerate(
        zip(live_fields, artifact_fields, strict=False)
    ):
        if (
            live_field["prefix"] != artifact_field["prefix"]
            or live_field["description"] != artifact_field["description"]
        ):
            differences = []
            if live_field["prefix"] != artifact_field["prefix"]:
                differences.append("prefix")
            if live_field["description"] != artifact_field["description"]:
                differences.append("description")
            return f"field[{index}] {','.join(differences)}"
    return None


def signature_contract_mismatch(
    live_state: Mapping[str, Any], artifact_state: Mapping[str, Any]
) -> Optional[tuple[str, str]]:
    """Return the mismatched predictor name and reason, if any."""
    if not isinstance(live_state, Mapping) or not isinstance(artifact_state, Mapping):
        raise TypeError("DSPy module state must be a mapping")

    live_keys = list(live_state.keys())
    artifact_keys = list(artifact_state.keys())
    live_key_set = set(live_keys)
    artifact_key_set = set(artifact_keys)
    if live_key_set != artifact_key_set:
        missing = [key for key in live_keys if key not in artifact_state]
        extra = [key for key in artifact_keys if key not in live_state]
        predictor_name = missing[0] if missing else extra[0]
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"extra {extra}")
        return predictor_name, "; ".join(details)

    for predictor_name in live_keys:
        live_contract = _signature_contract(live_state[predictor_name]["signature"])
        artifact_contract = _signature_contract(
            artifact_state[predictor_name]["signature"]
        )
        reason = _signature_mismatch_reason(live_contract, artifact_contract)
        if reason is not None:
            return predictor_name, reason
    return None


def load_optimized_module(agent: Any, blob_key: str) -> None:
    """Load a compiled DSPy module blob into ``agent.dspy_module``.

    Shared ``_load_artifact`` body for the dispatcher-served DSPy agents.
    Records ``agent.artifact_load_status`` ∈ {``no_telemetry``,
    ``no_artifact``, ``signature_mismatch``, ``loaded``, ``store_unavailable``,
    ``error``} so a store outage (silent reversion to the base module) is
    distinguishable from "tenant never optimized" and from a saved DSPy
    signature contract that no longer matches the live module. Failures log at
    WARNING and never raise — the agent keeps serving on defaults.
    """
    agent.artifact_load_status = ARTIFACT_LOAD_NO_TELEMETRY
    if not getattr(agent, "telemetry_manager", None):
        logger.warning(
            "%s: no telemetry manager injected; skipping %s artifact load",
            type(agent).__name__,
            blob_key,
        )
        return
    try:
        from cogniverse_core.common.utils.async_bridge import run_coro_blocking

        tenant_id = getattr(agent, "_artifact_tenant_id", None)
        if not tenant_id:
            raise RuntimeError(
                f"{type(agent).__name__}._load_artifact called before the "
                f"dispatcher injected _artifact_tenant_id"
            )
        provider = agent.telemetry_manager.get_provider(tenant_id=tenant_id)
        am = ArtifactManager(provider, tenant_id)

        async def _load() -> Optional[str]:
            return await am.load_blob("model", blob_key)

        blob = run_coro_blocking(_load())
        if not blob:
            agent.artifact_load_status = ARTIFACT_LOAD_NO_ARTIFACT
            logger.info(
                "%s: no persisted %s artifact for tenant %s; using defaults",
                type(agent).__name__,
                blob_key,
                tenant_id,
            )
            return
        artifact_state = json.loads(blob)
        mismatch = signature_contract_mismatch(
            agent.dspy_module.dump_state(), artifact_state
        )
        if mismatch is not None:
            predictor_name, reason = mismatch
            try:
                artifact_version = run_coro_blocking(
                    am.active_blob_version("model", blob_key)
                )
            except Exception:
                artifact_version = None
            version_text = (
                f" v{artifact_version}" if artifact_version is not None else ""
            )
            logger.warning(
                "%s artifact %s%s signature mismatch for predictor %s (%s); "
                "using defaults",
                type(agent).__name__,
                blob_key,
                version_text,
                predictor_name,
                reason,
            )
            agent.artifact_load_status = ARTIFACT_LOAD_SIGNATURE_MISMATCH
            return
        agent.dspy_module.load_state(artifact_state)
        agent.artifact_load_status = ARTIFACT_LOAD_LOADED
        logger.info(
            "%s loaded optimized DSPy module from artifact", type(agent).__name__
        )
    except DatasetStoreUnavailableError as e:
        agent.artifact_load_status = ARTIFACT_LOAD_STORE_UNAVAILABLE
        logger.warning(
            "%s artifact store %s unreachable; using defaults: %s",
            type(agent).__name__,
            e.endpoint,
            e,
        )
    except Exception as e:
        agent.artifact_load_status = ARTIFACT_LOAD_ERROR
        logger.warning(
            "%s artifact load failed; using defaults: %s", type(agent).__name__, e
        )
