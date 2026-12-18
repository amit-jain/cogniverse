"""Golden-set ground truth stored as a tenant-owned blob.

The runtime admin upload path canonicalizes rows here, and the quality monitor
loads the active blob through the same seam. The loader renders the shared
ground-truth contract, so a tenant that never uploaded one skips the step while
a store outage fails it.

Each row names the ``modality`` it is searched on (the tenant's chosen profile
for that modality) and the ``set`` it is scored in.
"""

from __future__ import annotations

from typing import Any

from cogniverse_agents.optimizer.ground_truth_blob import (
    GroundTruthError,
    GroundTruthInvalidError,
    GroundTruthMissingError,
    GroundTruthStoreUnavailableError,
    load_ground_truth_rows,
)
from cogniverse_agents.optimizer.profile_selection_ground_truth import (
    canonicalize_profile_selection_ground_truth_rows,
)
from cogniverse_agents.optimizer.profile_selection_ground_truth import (
    serialize_profile_selection_ground_truth_rows as serialize_golden_set_ground_truth_rows,
)
from cogniverse_core.approval.training_schema import PROFILE_TRAINING_MODALITIES

__all__ = [
    "GOLDEN_SET_GROUND_TRUTH_BLOB_KEY",
    "GOLDEN_SET_GROUND_TRUTH_BLOB_KIND",
    "GOLDEN_SET_MODALITIES",
    "GoldenSetGroundTruthError",
    "GoldenSetGroundTruthInvalidError",
    "GoldenSetGroundTruthMissingError",
    "GoldenSetGroundTruthStoreUnavailableError",
    "canonicalize_golden_set_ground_truth_rows",
    "load_golden_set_ground_truth_rows",
    "serialize_golden_set_ground_truth_rows",
]

GOLDEN_SET_GROUND_TRUTH_BLOB_KIND = "config"
GOLDEN_SET_GROUND_TRUTH_BLOB_KEY = "golden_set_ground_truth"
GOLDEN_SET_MODALITIES = PROFILE_TRAINING_MODALITIES - {"text"}


def canonicalize_golden_set_ground_truth_rows(rows: Any) -> list[dict[str, Any]]:
    """Validate and normalize an uploaded golden set: the profile-selection
    row contract plus a ``modality`` from ``GOLDEN_SET_MODALITIES`` and a
    non-empty ``set`` name, both trimmed."""

    normalized_rows = canonicalize_profile_selection_ground_truth_rows(rows)
    for index, row in enumerate(normalized_rows, start=1):
        for key in ("modality", "set"):
            value = row.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"golden_set_ground_truth row {index} needs a non-empty "
                    f"{key!r} string, got {value!r}"
                )
            row[key] = value.strip()
        if row["modality"] not in GOLDEN_SET_MODALITIES:
            raise ValueError(
                f"golden_set_ground_truth row {index} modality "
                f"{row['modality']!r} is not one of {sorted(GOLDEN_SET_MODALITIES)}"
            )
    return normalized_rows


class GoldenSetGroundTruthError(GroundTruthError):
    """Base error for golden-set ground-truth loading."""


class GoldenSetGroundTruthMissingError(
    GoldenSetGroundTruthError, GroundTruthMissingError
):
    reason = "golden_set_missing"


class GoldenSetGroundTruthStoreUnavailableError(
    GoldenSetGroundTruthError, GroundTruthStoreUnavailableError
):
    reason = "golden_set_store_unavailable"


class GoldenSetGroundTruthInvalidError(
    GoldenSetGroundTruthError, GroundTruthInvalidError
):
    reason = "golden_set_invalid"


async def load_golden_set_ground_truth_rows(
    artifact_manager: Any,
) -> list[dict[str, Any]]:
    """Load the active tenant artifact and return canonicalized rows."""

    return await load_ground_truth_rows(
        artifact_manager,
        kind=GOLDEN_SET_GROUND_TRUTH_BLOB_KIND,
        key=GOLDEN_SET_GROUND_TRUTH_BLOB_KEY,
        canonicalize=canonicalize_golden_set_ground_truth_rows,
        missing_error=GoldenSetGroundTruthMissingError,
        unavailable_error=GoldenSetGroundTruthStoreUnavailableError,
        invalid_error=GoldenSetGroundTruthInvalidError,
    )
