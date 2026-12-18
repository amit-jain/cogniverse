"""Search-result span rows survive hostile inputs.

``search_result_row`` coerced ``float(score)`` unguarded — a non-numeric score
raised ValueError and a NaN passed through into ``output.value``, producing
invalid JSON (``"score": NaN``) that strict consumers (Phoenix UI, JS
``JSON.parse``) reject. ``add_search_results_to_span``'s top-3 event crashed on
dict rows and non-enum content types while its sibling ``search_result_row``
explicitly accepts dicts — an internal contract asymmetry.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from cogniverse_foundation.telemetry.context import (
    add_search_results_to_span,
    serialize_search_results,
)
from cogniverse_foundation.telemetry.span_contract import search_result_row
from cogniverse_sdk.document import HIT_TEXT_FIELDS, Document, SearchResult

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class _RecordingSpan:
    def __init__(self):
        self.attrs = {}
        self.events = []

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def add_event(self, name, payload):
        self.events.append((name, payload))


def test_non_numeric_score_coerces_to_zero_instead_of_raising():
    row = search_result_row({"id": "d1", "score": "high", "content": "x"})
    assert row["score"] == 0.0
    assert row["document_id"] == "d1"


def test_nan_score_never_reaches_the_json_payload():
    payload = serialize_search_results(
        [{"id": "d1", "score": float("nan"), "content": "x"}]
    )
    rows = json.loads(payload)  # strict json — NaN would fail to parse
    assert rows[0]["score"] == 0.0
    assert math.isfinite(rows[0]["score"])


def test_inf_score_never_reaches_the_json_payload():
    row = search_result_row({"id": "d1", "score": float("inf")})
    assert row["score"] == 0.0


def test_row_carries_the_stored_source_title_for_objects_and_dicts():
    doc = SimpleNamespace(
        id="c0ffee_seg_0",
        metadata={"source_id": "c0ffee", "source_title": "v_a.mp4"},
    )
    from_object = search_result_row(SimpleNamespace(document=doc, score=0.5))
    from_dict = search_result_row(
        {
            "document_id": "c0ffee_seg_0",
            "source_id": "c0ffee",
            "source_title": "v_a.mp4",
        }
    )
    untitled = search_result_row({"id": "d1", "source_id": "c0ffee", "score": 0.5})

    assert from_object == {
        "document_id": "c0ffee_seg_0",
        "video_id": "c0ffee",
        "source_id": "c0ffee",
        "source_title": "v_a.mp4",
        "id": "c0ffee_seg_0",
        "score": 0.5,
        "content": "",
    }
    assert (from_dict["source_id"], from_dict["source_title"]) == ("c0ffee", "v_a.mp4")
    assert untitled["source_title"] is None


# A video frame of the query-path corpus as its schema returns it.
FRAME_DESCRIPTION = (
    "This video frame captures a man performing a weightlifting exercise "
    "indoors.\n\n**Objects:**\n*   A barbell loaded with weight plates is "
    "visible, held by the man. The plates are green and red."
)
FRAME_TRANSCRIPT = "That'd do. More power! Not bad."
FRAME_SOURCE = "178dd6860d6bdc47cf1bd29a1ce6b29b684d8674a31fd58c9bb18e8b7064558c"


def _frame() -> SearchResult:
    return SearchResult(
        Document(
            id=f"{FRAME_SOURCE}_seg_7",
            metadata={
                "segment_description": FRAME_DESCRIPTION,
                "audio_transcript": FRAME_TRANSCRIPT,
                "source_id": FRAME_SOURCE,
                "source_title": "v_-HpCLXdtcas.mkv",
                "video_title": "v_-HpCLXdtcas.mkv",
            },
        ),
        7.834064245223999,
    )


def test_a_video_frame_row_carries_its_description_and_transcript():
    """The search agent records ``SearchResult.to_dict()``, which keeps the
    schema's fields under ``metadata``; the row reads them there as it does
    on the result itself."""
    expected = {
        "document_id": f"{FRAME_SOURCE}_seg_7",
        "video_id": FRAME_SOURCE,
        "source_id": FRAME_SOURCE,
        "source_title": "v_-HpCLXdtcas.mkv",
        "id": f"{FRAME_SOURCE}_seg_7",
        "score": 7.834064245223999,
        "content": f"{FRAME_DESCRIPTION}\n{FRAME_TRANSCRIPT}",
    }

    assert search_result_row(_frame()) == expected
    assert search_result_row(_frame().to_dict()) == expected


@pytest.mark.parametrize("field", HIT_TEXT_FIELDS)
def test_every_shipped_schema_text_field_is_a_rows_text(field):
    nested = search_result_row(
        {"document_id": "d1", "score": 0.5, "metadata": {field: f"text of {field}"}}
    )
    top_level = search_result_row({"id": "d1", "score": 0.5, field: f"text of {field}"})

    assert (nested["content"], top_level["content"]) == (
        f"text of {field}",
        f"text of {field}",
    )


def test_a_result_with_no_schema_text_field_falls_back_in_order():
    rows = [
        search_result_row({"id": "d1", **fields})
        for fields in (
            {"text_content": "body", "description": "about", "title": "Name"},
            {"description": "about", "text": "words", "title": "Name"},
            {"text": "words", "title": "Name"},
            {"title": "Name"},
            {},
        )
    ]

    assert [row["content"] for row in rows] == ["body", "about", "words", "Name", ""]


def test_a_result_field_beats_the_same_field_under_metadata():
    row = search_result_row(
        {
            "id": "d1",
            "content": "top",
            "source_title": "Top title",
            "metadata": {"content": "nested", "source_title": "Nested title"},
        }
    )

    assert (row["content"], row["source_title"]) == ("top", "Top title")


def test_top3_event_accepts_dict_rows():
    span = _RecordingSpan()
    add_search_results_to_span(
        span,
        [
            {"id": "d1", "score": 0.9, "source_id": "vid1", "content": "a"},
            {"id": "d2", "score": 0.5, "content": "b"},
        ],
    )
    assert span.attrs["num_results"] == 2
    assert span.attrs["top_score"] == 0.9
    (name, payload) = span.events[0]
    assert name == "search_results"
    assert "d1" in payload["top_3"]


def test_top3_event_accepts_string_content_type():
    doc = SimpleNamespace(id="d1", metadata={"source_id": "vid1"}, content_type="video")
    span = _RecordingSpan()
    add_search_results_to_span(span, [SimpleNamespace(document=doc, score=0.7)])
    (_, payload) = span.events[0]
    assert "video" in payload["top_3"]


class TestFirstAttributeLookup:
    """``_first`` must tolerate non-string attribute cells — a numpy-array
    value compared against "" yields an elementwise result whose truthiness
    raises, crashing the whole span batch read."""

    def test_numpy_array_cell_is_returned_not_crashed(self):
        import numpy as np

        from cogniverse_foundation.telemetry.span_contract import _first

        arr = np.array([1.0, 2.0, 3.0])
        assert _first({"output.value": arr}, "output.value") is arr

    def test_empty_string_still_skipped(self):
        from cogniverse_foundation.telemetry.span_contract import _first

        assert _first({"a": "", "b": "value"}, "a", "b") == "value"

    def test_none_still_skipped(self):
        from cogniverse_foundation.telemetry.span_contract import _first

        assert _first({"a": None}, "a", default="fallback") == "fallback"

    def test_read_span_io_survives_numpy_attribute_cell(self):
        import numpy as np
        import pandas as pd

        from cogniverse_foundation.telemetry.span_contract import read_span_io

        row = pd.Series(
            {
                "context.span_id": "s1",
                "name": "search_service.search",
                "attributes.output.value": np.array([1.0, 2.0]),
                "attributes.input.value": "query text",
            }
        )
        io = read_span_io(row)
        assert io is not None


class TestReadSpanId:
    def test_reads_context_span_id_column(self):
        import pandas as pd

        from cogniverse_foundation.telemetry.span_contract import read_span_id

        row = pd.Series(
            {"context.span_id": "abc123", "attributes.input.value": "q", "name": "s"}
        )
        assert read_span_id(row) == "abc123"

    def test_returns_none_when_absent(self):
        import pandas as pd

        from cogniverse_foundation.telemetry.span_contract import read_span_id

        assert read_span_id(pd.Series({"name": "s"})) is None

    def test_coerces_non_string_id_to_string(self):
        from cogniverse_foundation.telemetry.span_contract import read_span_id

        assert read_span_id({"context.span_id": 42}) == "42"
