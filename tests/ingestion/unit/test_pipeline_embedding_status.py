"""The embedding stage's outcome: completed, partial or failed.

A run that fed every document is ``completed``; one where some segments
failed and at least one document fed is ``partial``, naming each failed
segment; one that fed nothing is ``failed``.

The second half pins the upstream contract: a segment whose embedding fails
is recorded in ``EmbeddingResult.errors`` as a ``{segment_id, error_type,
error}`` record — not silently skipped — while the other segments feed.
"""

import logging
from pathlib import Path

import httpx
import numpy as np
import pytest
import requests

from cogniverse_core.ingestion.exceptions import (
    EmbeddingGenerationError,
    SegmentFailures,
    describe_segment_failures,
    is_transient_failure,
    segment_failure,
)
from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (  # noqa: E501
    EmbeddingGeneratorImpl,
)

REJECTED_0 = {
    "segment_id": "v_seg_0",
    "error_type": "FeedRejected",
    "error": "Vespa 400",
}
REJECTED_1 = {**REJECTED_0, "segment_id": "v_seg_1"}
SEGMENT_DOWN = {
    "segment_id": "v_seg_4",
    "error_type": "HTTPError",
    "error": "503 Server Error",
}


@pytest.mark.unit
class TestEmbeddingRunStatus:
    def test_built_docs_but_fed_none_is_failed(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": 5,
                    "documents_processed": 5,
                    "documents_fed": 0,
                    "errors": [REJECTED_0, REJECTED_1],
                }
            }
        )
        assert status == "failed"
        assert error == "embedding stage fed 0 of 5 documents to the backend"
        assert errors == [REJECTED_0, REJECTED_1]

    def test_all_fed_is_completed(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": 5,
                    "documents_processed": 5,
                    "documents_fed": 5,
                    "errors": [],
                }
            }
        )
        assert status == "completed"
        assert error is None
        assert errors == []

    def test_some_segments_failed_with_documents_fed_is_partial(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": 5,
                    "documents_processed": 4,
                    "documents_fed": 3,
                    "errors": [SEGMENT_DOWN, REJECTED_1],
                }
            }
        )
        assert status == "partial"
        assert error == "embedding stage fed 3 of 5 documents; 2 segments failed"
        assert errors == [SEGMENT_DOWN, REJECTED_1]

    def test_failures_with_no_document_to_feed_are_failed(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": 0,
                    "documents_processed": 0,
                    "documents_fed": 0,
                    "errors": [SEGMENT_DOWN],
                }
            }
        )
        assert status == "failed"
        assert error == "embedding stage fed no documents; 1 segment failed"
        assert errors == [SEGMENT_DOWN]

    def test_documents_lost_without_a_named_segment_are_failed(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": 5,
                    "documents_processed": 5,
                    "documents_fed": 4,
                    "errors": [],
                }
            }
        )
        assert status == "failed"
        assert error == "embedding stage fed 4 of 5 documents to the backend"
        assert errors == []

    def test_no_embedding_stage_is_completed(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {"keyframes": [1, 2, 3]}
        )
        assert status == "completed"
        assert error is None
        assert errors == []

    def test_present_non_object_embedding_result_is_failed(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {"embeddings": "generator not initialized"}
        )
        assert status == "failed"
        assert (
            error
            == "embedding stage returned malformed result: expected an object, got str"
        )
        assert errors == []

    def test_explicit_embedding_error_is_failed_with_exact_context(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {"embeddings": {"error": "Embedding generator not initialized"}}
        )
        assert status == "failed"
        assert error == "embedding stage failed: Embedding generator not initialized"
        assert errors == []

    @pytest.mark.parametrize(
        "missing_field",
        ["total_documents", "documents_processed", "documents_fed", "errors"],
    )
    def test_missing_canonical_field_is_failed(self, missing_field):
        embedding_result = {
            "total_documents": 1,
            "documents_processed": 1,
            "documents_fed": 1,
            "errors": [],
        }
        del embedding_result[missing_field]

        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {"embeddings": embedding_result}
        )

        assert status == "failed"
        assert (
            error == "embedding stage returned malformed result: "
            f"missing required field '{missing_field}'"
        )
        assert errors == []

    @pytest.mark.parametrize(
        ("field", "invalid_value", "type_name"),
        [
            ("total_documents", True, "bool"),
            ("documents_processed", 1.0, "float"),
            ("documents_fed", -1, "int"),
        ],
    )
    def test_invalid_count_field_is_failed(self, field, invalid_value, type_name):
        embedding_result = {
            "total_documents": 1,
            "documents_processed": 1,
            "documents_fed": 1,
            "errors": [],
        }
        embedding_result[field] = invalid_value

        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {"embeddings": embedding_result}
        )

        assert status == "failed"
        assert (
            error == "embedding stage returned malformed result: "
            f"field '{field}' must be a non-negative integer, got {type_name}"
        )
        assert errors == []

    def test_non_list_errors_field_is_failed(self):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": 1,
                    "documents_processed": 1,
                    "documents_fed": 1,
                    "errors": "Vespa rejected the document",
                }
            }
        )

        assert status == "failed"
        assert (
            error == "embedding stage returned malformed result: "
            "field 'errors' must be a list of segment failures, got str"
        )
        assert errors == []

    @pytest.mark.parametrize(
        "entry",
        [
            "Vespa rejected seg_0",
            {"segment_id": "v_seg_0", "error_type": "HTTPError", "error": "   "},
            {"segment_id": "v_seg_0", "error_type": "HTTPError"},
            {**{"segment_id": "v_seg_0", "error_type": "E", "error": "x"}, "at": 1},
        ],
    )
    def test_malformed_error_entry_is_failed(self, entry):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": 1,
                    "documents_processed": 1,
                    "documents_fed": 1,
                    "errors": [entry],
                }
            }
        )

        assert status == "failed"
        assert (
            error == "embedding stage returned malformed result: "
            "field 'errors[0]' must be an object of non-empty strings "
            "segment_id, error_type and error"
        )
        assert errors == []

    @pytest.mark.parametrize(
        ("embedding_result", "expected_error"),
        [
            (
                {
                    "total_documents": 1,
                    "documents_processed": 2,
                    "documents_fed": 1,
                    "errors": [],
                },
                "embedding stage returned malformed result: field "
                "'documents_processed' (2) must not exceed 'total_documents' (1)",
            ),
            (
                {
                    "total_documents": 2,
                    "documents_processed": 1,
                    "documents_fed": 2,
                    "errors": [],
                },
                "embedding stage returned malformed result: field "
                "'documents_fed' (2) must not exceed 'documents_processed' (1)",
            ),
        ],
    )
    def test_impossible_counts_are_failed(self, embedding_result, expected_error):
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {"embeddings": embedding_result}
        )

        assert status == "failed"
        assert error == expected_error
        assert errors == []


def _generator_with_failing_frames(monkeypatch, bad_names):
    """Real EmbeddingGeneratorImpl driving the real segment iterator, with
    the model-forward boundary stubbed: frames whose name is in ``bad_names``
    produce the None the generators emit on failure."""
    gen = object.__new__(EmbeddingGeneratorImpl)
    gen.logger = logging.getLogger("test-embed-failure")
    gen.model = object()
    gen.processor = object()

    def _frame(frame_path: Path):
        if frame_path.name in bad_names:
            return None
        return np.zeros((2, 128), dtype=np.float32)

    monkeypatch.setattr(gen, "_generate_frame_embeddings", _frame)
    return gen


def _segments(names):
    return [
        {
            "frame_path": f"/tmp/{name}",
            "frame_id": i,
            "start_time": float(i),
            "end_time": float(i + 1),
        }
        for i, name in enumerate(names)
    ]


NO_OUTPUT = "embedding generation returned no output (see error log)"

_VIDEO_DATA = {
    "video_id": "v1",
    "video_path": "/tmp/v1.mp4",
    "source_url": "s3://corpus/v1.mp4",
}


@pytest.mark.unit
class TestFailedSegmentEmbeddingsAreReported:
    def test_multi_doc_records_failed_segment_and_feeds_the_rest(self, monkeypatch):
        gen = _generator_with_failing_frames(monkeypatch, {"f1.png"})
        fed_docs: list = []
        monkeypatch.setattr(
            gen,
            "_feed_documents",
            lambda batch, errors=None: fed_docs.extend(batch) or len(batch),
        )

        result = gen._process_multi_documents(
            dict(_VIDEO_DATA), _segments(["f0.png", "f1.png", "f2.png"])
        )

        assert result.total_documents == 3
        assert result.documents_processed == 2
        assert result.documents_fed == 2
        assert result.errors == [
            {"segment_id": "v1_seg_1", "error_type": "ValueError", "error": NO_OUTPUT}
        ]
        assert [d.metadata["segment_index"] for d in fed_docs] == [0, 2]
        status, error, _ = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": result.total_documents,
                    "documents_processed": result.documents_processed,
                    "documents_fed": result.documents_fed,
                    "errors": result.errors,
                }
            }
        )
        assert status == "partial"
        assert error == "embedding stage fed 2 of 3 documents; 1 segment failed"

    def test_multi_doc_all_segments_failed_derives_failed_status(self, monkeypatch):
        gen = _generator_with_failing_frames(
            monkeypatch, {"f0.png", "f1.png", "f2.png"}
        )
        monkeypatch.setattr(
            gen, "_feed_documents", lambda batch, errors=None: len(batch)
        )

        result = gen._process_multi_documents(
            dict(_VIDEO_DATA), _segments(["f0.png", "f1.png", "f2.png"])
        )

        assert result.documents_processed == 0
        assert result.documents_fed == 0
        assert result.errors == [
            {
                "segment_id": f"v1_seg_{i}",
                "error_type": "ValueError",
                "error": NO_OUTPUT,
            }
            for i in range(3)
        ]
        status, error, _ = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": result.total_documents,
                    "documents_processed": result.documents_processed,
                    "documents_fed": result.documents_fed,
                    "errors": result.errors,
                }
            }
        )
        assert status == "failed"
        assert error == "embedding stage fed 0 of 3 documents to the backend"

    def test_single_doc_records_failed_segment_and_feeds_survivors(self, monkeypatch):
        gen = _generator_with_failing_frames(monkeypatch, {"f1.png"})
        monkeypatch.setattr(gen, "_feed_document", lambda doc: True)

        result = gen._process_single_document(
            dict(_VIDEO_DATA), _segments(["f0.png", "f1.png"])
        )

        assert result.documents_fed == 1
        assert result.documents_processed == 1
        assert result.errors == [
            {"segment_id": "v1_seg_1", "error_type": "ValueError", "error": NO_OUTPUT}
        ]
        status, error, errors = VideoIngestionPipeline._embedding_run_status(
            {
                "embeddings": {
                    "total_documents": result.total_documents,
                    "documents_processed": result.documents_processed,
                    "documents_fed": result.documents_fed,
                    "errors": result.errors,
                }
            }
        )
        assert status == "partial"
        assert error == "embedding stage fed 1 of 1 documents; 1 segment failed"
        assert errors == result.errors


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


def _chained(*errors: BaseException) -> BaseException:
    """``errors[0]`` raised from ``errors[1]`` raised from ... ``errors[-1]``."""
    for outer, inner in zip(errors, errors[1:]):
        outer.__cause__ = inner
    return errors[0]


def _httpx_status(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://embed/v1/embeddings")
    return httpx.HTTPStatusError(
        f"{status}", request=request, response=httpx.Response(status, request=request)
    )


@pytest.mark.unit
class TestTransientFailure:
    @pytest.mark.parametrize(
        ("error", "transient"),
        [
            (_http_error(503), True),
            (_http_error(500), True),
            (_http_error(429), False),
            (_http_error(400), False),
            (requests.ConnectionError("refused"), True),
            (requests.Timeout("read timed out"), True),
            (ConnectionResetError("reset by peer"), True),
            (TimeoutError("timed out"), True),
            (httpx.ConnectError("refused"), True),
            (_httpx_status(502), True),
            (_httpx_status(404), False),
            (ValueError("rejected the request (400)"), False),
            (RuntimeError("no vector"), False),
            (
                _chained(
                    EmbeddingGenerationError("segment failed"),
                    RuntimeError("vllm_omni_embed failed (503)"),
                    _http_error(503),
                ),
                True,
            ),
            (
                _chained(
                    EmbeddingGenerationError("segment failed"),
                    ValueError("rejected the request (400)"),
                ),
                False,
            ),
        ],
    )
    def test_only_transport_errors_timeouts_and_5xx_are_transient(
        self, error, transient
    ):
        assert is_transient_failure(error) is transient

    def test_a_segment_failure_names_the_root_cause_type(self):
        error = _chained(
            EmbeddingGenerationError("Time segment embedding failed: 503"),
            RuntimeError("vllm_omni_embed failed (503)"),
            _http_error(503),
        )

        assert segment_failure("v_seg_2", error) == {
            "segment_id": "v_seg_2",
            "error_type": "HTTPError",
            "error": "Time segment embedding failed: 503 (Context: "
            "model_name=None, segment_count=None, embedding_type=None)",
        }
        assert (
            describe_segment_failures(
                [segment_failure("v_seg_2", ValueError("bad")), REJECTED_0]
            )
            == "v_seg_2: ValueError: bad; v_seg_0: FeedRejected: Vespa 400"
        )


@pytest.mark.unit
class TestAnUnreachableModelIsWorthAnotherAttempt:
    """A run that indexed nothing is retried only when every failure is one
    another attempt can clear."""

    @pytest.mark.parametrize(
        ("failures", "transient"),
        [
            ([requests.ConnectionError("refused")], True),
            ([requests.ConnectionError("refused"), _http_error(503)], True),
            ([requests.ConnectionError("refused"), ValueError("bad text")], False),
            ([_http_error(400)], False),
            ([], False),
        ],
    )
    def test_only_all_transient_failures_make_the_run_transient(
        self, failures, transient
    ):
        errors = SegmentFailures()
        for index, failure in enumerate(failures):
            errors.add(f"w{index}", failure)

        assert errors.transient is transient
        assert list(errors) == [
            segment_failure(f"w{index}", failure)
            for index, failure in enumerate(failures)
        ]

    def test_a_rejected_document_makes_the_run_permanent(self):
        errors = SegmentFailures()
        errors.add("w0", requests.ConnectionError("refused"))
        errors.append(REJECTED_0)

        assert errors.transient is False

    @pytest.mark.parametrize(
        ("failure", "transient"),
        [
            (requests.ConnectionError("LateOn refused the connection"), True),
            (ValueError("no text"), False),
        ],
    )
    def test_the_generator_reports_it_with_the_run(
        self, monkeypatch, failure, transient
    ):
        generator = _generator_with_failing_frames(monkeypatch, bad_names=set())

        def _down(frame_path: Path):
            raise failure

        monkeypatch.setattr(generator, "_generate_frame_embeddings", _down)

        result = generator._process_multi_documents(
            dict(_VIDEO_DATA), _segments(["a.jpg", "b.jpg"])
        )

        assert result.documents_fed == 0
        assert [error["error_type"] for error in result.errors] == [
            type(failure).__name__
        ] * 2
        assert result.transient is transient
