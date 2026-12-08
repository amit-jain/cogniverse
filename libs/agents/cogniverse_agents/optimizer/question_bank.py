"""A tenant's question bank, stored as a tenant-owned blob.

Each row is a question the tenant's corpus can answer, with the ``set`` it
came from. The daily question run sends one day's slice of the bank through
the gateway, so a tenant without user traffic still produces the answers the
quality monitor scores and trains on. Rows may carry more keys (expected
sources, a reference answer); they are kept as uploaded.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from cogniverse_agents.optimizer.ground_truth_blob import (
    GroundTruthError,
    GroundTruthInvalidError,
    GroundTruthMissingError,
    GroundTruthStoreUnavailableError,
    load_ground_truth_rows,
)

QUESTION_BANK_BLOB_KIND = "config"
QUESTION_BANK_BLOB_KEY = "question_bank"


class QuestionBankError(GroundTruthError):
    """Base error for question-bank loading."""


class QuestionBankMissingError(QuestionBankError, GroundTruthMissingError):
    reason = "question_bank_missing"


class QuestionBankStoreUnavailableError(
    QuestionBankError, GroundTruthStoreUnavailableError
):
    reason = "question_bank_store_unavailable"


class QuestionBankInvalidError(QuestionBankError, GroundTruthInvalidError):
    reason = "question_bank_invalid"


def canonicalize_question_bank_rows(rows: Any) -> list[dict[str, Any]]:
    """Validate an uploaded bank: a non-empty array of objects, each with a
    non-empty ``question`` and ``set`` (trimmed), no question twice
    (compared case-insensitively)."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("question_bank must be a non-empty JSON array of rows")
    seen: dict[str, int] = {}
    canonical: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"question_bank row {index} must be an object")
        normalized = dict(row)
        for key in ("question", "set"):
            value = row.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"question_bank row {index} needs a non-empty {key!r} string, "
                    f"got {value!r}"
                )
            normalized[key] = value.strip()
        folded = normalized["question"].casefold()
        if folded in seen:
            raise ValueError(
                f"question_bank row {index} repeats the question of row "
                f"{seen[folded]}: {normalized['question']!r}"
            )
        seen[folded] = index
        canonical.append(normalized)
    return canonical


def serialize_question_bank_rows(rows: list[dict[str, Any]]) -> str:
    return json.dumps(rows, separators=(",", ":"), ensure_ascii=False)


async def load_question_bank_rows(artifact_manager: Any) -> list[dict[str, Any]]:
    """Load the tenant's active bank and return canonicalized rows."""
    return await load_ground_truth_rows(
        artifact_manager,
        kind=QUESTION_BANK_BLOB_KIND,
        key=QUESTION_BANK_BLOB_KEY,
        canonicalize=canonicalize_question_bank_rows,
        missing_error=QuestionBankMissingError,
        unavailable_error=QuestionBankStoreUnavailableError,
        invalid_error=QuestionBankInvalidError,
    )


def questions_for_day(
    rows: list[dict[str, Any]], day: date, count: int
) -> list[dict[str, Any]]:
    """Day ``day``'s ``count`` rows: the bank in its stored order, taken
    ``count`` at a time from where the previous day stopped and wrapping
    round, so every row is sent before any is sent again."""
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    if not rows:
        raise ValueError("an empty question bank has no questions for any day")
    size = len(rows)
    taken = min(count, size)
    start = (day.toordinal() * taken) % size
    return [rows[(start + offset) % size] for offset in range(taken)]
