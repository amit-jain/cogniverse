"""Correctness tests for VespaEmbeddingProcessor's sign-based binarization.

The ``lateon_mv`` schema (and the general ColBERT binary-quantization pattern)
stores per-token 128-dim embeddings both as bfloat16 (for MaxSim rerank) and
as 16-byte packed binary (for fast hamming-distance first-phase ranking).
These tests pin the packing rules so a refactor cannot silently change the
bit layout that the Vespa rank profiles depend on.
"""

from __future__ import annotations

from binascii import unhexlify

import numpy as np
import pytest

from cogniverse_vespa.embedding_processor import VespaEmbeddingProcessor
from tests.utils.vespa_test_helpers import load_raw_schema_json, shipped_profile


@pytest.fixture
def processor() -> VespaEmbeddingProcessor:
    return VespaEmbeddingProcessor()


def test_binary_conversion_packs_positives_as_one_negatives_as_zero(processor):
    """Sign → bit mapping: +ve ⇒ 1, <=0 ⇒ 0, packed MSB-first into bytes."""
    # Two tokens so we get the multi-token dict path; one row would be
    # treated as a single-vector and return a flat hex string instead.
    # Row 0 sign pattern: + + - - + + + - | - - - - + + + + → 0xCE 0x0F
    # Row 1 sign pattern: - + + + - + + + | + - + - + - + - → 0x77 0xAA
    vec = np.array(
        [
            [
                +0.1,
                +0.9,
                -0.1,
                -0.5,
                +0.2,
                +0.3,
                +0.4,
                -0.5,
                -0.1,
                -0.2,
                -0.3,
                -0.4,
                +0.1,
                +0.2,
                +0.3,
                +0.4,
            ],
            [
                -0.1,
                +0.2,
                +0.3,
                +0.4,
                -0.5,
                +0.6,
                +0.7,
                +0.8,
                +0.1,
                -0.2,
                +0.3,
                -0.4,
                +0.5,
                -0.6,
                +0.7,
                -0.8,
            ],
        ],
        dtype=np.float32,
    )
    out = processor._convert_to_binary_dict(vec)

    assert isinstance(out, dict)
    assert set(out.keys()) == {"0", "1"}
    assert unhexlify(out["0"]) == b"\xce\x0f"
    assert unhexlify(out["1"]) == b"\x77\xaa"


def test_binary_conversion_dim128_gives_16_bytes_per_token(processor):
    """LateOn outputs (N, 128); packing yields 16 bytes (=128 bits) per token."""
    rng = np.random.default_rng(seed=42)
    tokens = rng.normal(size=(7, 128)).astype(np.float32)
    out = processor._convert_to_binary_dict(tokens)

    assert set(out.keys()) == {str(i) for i in range(7)}
    for token_idx, hex_str in out.items():
        assert len(hex_str) == 32, (
            f"token {token_idx}: expected 32 hex chars (16 bytes), got {len(hex_str)}"
        )
        assert len(unhexlify(hex_str)) == 16


def test_binary_conversion_matches_manual_packbits(processor):
    """Parity with numpy.packbits is the ground-truth bit layout Vespa expects."""
    rng = np.random.default_rng(seed=1)
    tokens = rng.normal(size=(3, 48)).astype(np.float32)  # LateOn-Code-edge dim
    out = processor._convert_to_binary_dict(tokens)

    expected = np.packbits(np.where(tokens > 0, 1, 0), axis=1).astype(np.int8)
    for token_idx in range(3):
        packed = unhexlify(out[str(token_idx)])
        # Compare as unsigned bytes — packbits returns int8 but the wire format is bytes
        assert list(packed) == list(expected[token_idx].astype(np.uint8))


def test_binary_conversion_single_vector_returns_hex_string(processor):
    """1D inputs (global embeddings) return a flat hex string, not a dict."""
    vec = np.array([+1.0, -1.0, +1.0, -1.0, +1.0, -1.0, +1.0, -1.0], dtype=np.float32)
    out = processor._convert_to_binary_dict(vec)

    assert isinstance(out, str)
    # Pattern 10101010 = 0xAA
    assert unhexlify(out) == b"\xaa"


def test_full_process_embeddings_emits_both_fields(processor):
    """process_embeddings() must return both ``embedding`` and ``embedding_binary``
    for multi-vector inputs — this is what the lateon_mv Vespa schema requires."""
    rng = np.random.default_rng(seed=7)
    tokens = rng.normal(size=(5, 128)).astype(np.float32)
    out = processor.process_embeddings(tokens)

    assert set(out.keys()) == {"embedding", "embedding_binary"}
    assert isinstance(out["embedding"], dict)
    assert isinstance(out["embedding_binary"], dict)
    assert len(out["embedding"]) == 5
    assert len(out["embedding_binary"]) == 5
    for i in range(5):
        assert len(unhexlify(out["embedding_binary"][str(i)])) == 16


def test_binary_conversion_zero_collapses_to_zero_bit(processor):
    """``np.where(embeddings > 0, 1, 0)`` treats exact zero as negative — the
    hamming-distance rank profile relies on this stable tie-break rule."""
    vec = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    out = processor._convert_to_binary_dict(vec)
    assert unhexlify(out["0"]) == b"\x00"
    assert unhexlify(out["1"]) == b"\xa0"


@pytest.mark.unit
class TestSchemaNameAuthority:
    """A single-row (1, N) embedding fed to a ``_mv_`` schema must still be
    encoded as a mapped {patch_idx: hex} dict — the previous row-count
    heuristic produced a bare list / hex string which Vespa rejects as the
    wrong tensor shape."""

    @pytest.fixture
    def mv_profile(self):
        profile = shipped_profile(
            profile_type="video",
            embedding_type="multi_vector",
            process_type="video_chunks",
        )
        schema = load_raw_schema_json(profile.schema_name)
        fields = {
            field["name"]: field["type"] for field in schema["document"]["fields"]
        }
        assert schema["name"] == profile.schema_name
        assert fields["embedding"] == "tensor<bfloat16>(patch{}, v[320])"
        assert fields["embedding_binary"] == "tensor<int8>(patch{}, v[40])"
        return profile

    def test_single_row_mv_float_returns_mapped_dict(self, mv_profile):
        mv = VespaEmbeddingProcessor(schema_name=mv_profile.schema_name)
        embeddings = np.random.default_rng(7).random(
            (1, mv_profile.schema_config["embedding_dim"]), dtype=np.float32
        )
        out = mv._convert_to_float_dict(embeddings)
        assert isinstance(out, dict)
        assert list(out.keys()) == ["0"]
        assert out["0"] == _scalar_bfloat16_hex(embeddings[0])

    def test_single_row_mv_binary_returns_mapped_dict(self, mv_profile):
        mv = VespaEmbeddingProcessor(schema_name=mv_profile.schema_name)
        embeddings = np.random.default_rng(7).standard_normal(
            (1, mv_profile.schema_config["embedding_dim"]), dtype=np.float32
        )
        out = mv._convert_to_binary_dict(embeddings)
        assert isinstance(out, dict)
        assert list(out.keys()) == ["0"]
        assert out["0"] == np.packbits(embeddings[0] > 0).tobytes().hex()

    def test_sv_schema_returns_flat_list(self):
        profile = shipped_profile(
            profile_type="video",
            embedding_type="single_vector",
            model_loader="embeddinggemma2",
            modalities=("video", "audio"),
        )
        schema = load_raw_schema_json(profile.schema_name)
        fields = {
            field["name"]: field["type"] for field in schema["document"]["fields"]
        }
        assert schema["name"] == profile.schema_name
        assert fields["embedding"] == "tensor<float>(v[768])"
        assert fields["embedding_binary"] == "tensor<int8>(v[96])"
        sv = VespaEmbeddingProcessor(schema_name=profile.schema_name)
        embeddings = np.random.default_rng(7).random(
            (1, profile.schema_config["embedding_dim"]), dtype=np.float32
        )
        out = sv._convert_to_float_dict(embeddings)
        assert out == embeddings[0].tolist()
        assert len(out) == 768


# ── bfloat16 hex encoding ───────────────────────────────────────────────


def _scalar_bfloat16_hex(row: np.ndarray) -> str:
    """Independent per-float reference: truncate float32 to its high 16 bits
    (bfloat16) and format big-endian uppercase hex."""
    import struct

    out = []
    for f in np.asarray(row, dtype=np.float32).flatten():
        bits = struct.unpack("=H", struct.pack("=f", float(f))[2:])[0]
        out.append(format(bits, "04X"))
    return "".join(out)


def test_bfloat16_hex_matches_scalar_reference_bit_for_bit(processor):
    """The vectorized bfloat16 hex encode must be byte-identical to the
    per-float struct.pack reference across ordinary, denormal, zero,
    negative, and extreme values."""
    rng = np.random.default_rng(42)
    rows = np.vstack(
        [
            rng.standard_normal(128).astype(np.float32),
            np.array(
                [0.0, -0.0, 1.0, -1.0, 3.14159, -2.71828, 1e-40, -1e-40]
                + [65504.0, -65504.0, 1e30, -1e30, 0.5, -0.5, 2.0, -2.0]
                + [0.1] * 112,
                dtype=np.float32,
            ),
        ]
    )
    for row in rows:
        assert processor._numpy_to_hex_bfloat16(row) == _scalar_bfloat16_hex(row)


def test_float_dict_rows_match_scalar_reference(processor):
    """The multi-patch float dict must contain one bit-identical bfloat16 hex
    string per patch row, keyed by the row index."""
    rng = np.random.default_rng(7)
    embeddings = rng.standard_normal((5, 16)).astype(np.float32)

    result = processor._convert_to_float_dict(embeddings)

    assert sorted(result.keys()) == ["0", "1", "2", "3", "4"]
    for idx in range(5):
        expected = _scalar_bfloat16_hex(embeddings[idx])
        assert result[str(idx)] == expected
        assert len(result[str(idx)]) == 16 * 4


class TestModelEightBitVectors:
    """A model's own 8-bit vector (an int8 array) is stored as it is, in the
    schema's int8 field as wide as the vector, never re-binarized."""

    @staticmethod
    def _client(schema_name: str):
        from pathlib import Path

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_vespa.ingestion_client import VespaPyClient

        return VespaPyClient(
            {
                "schema_name": schema_name,
                "url": "http://localhost",
                "port": 8080,
                "schema_loader": FilesystemSchemaLoader(Path("configs/schemas")),
            }
        )

    @staticmethod
    def _document(vector: np.ndarray):
        from cogniverse_sdk.document import ContentType, Document

        doc = Document(id="pages_w0000", content_type=ContentType.DOCUMENT)
        doc.add_embedding("embedding", vector, {"type": vector.dtype.name})
        doc.add_metadata("document_id", "pages")
        return doc

    def test_an_8bit_vector_lands_as_its_bytes_in_the_matching_field(self):
        vector = np.zeros(1024, dtype=np.int8)
        vector[:4] = [59, -59, 127, -1]

        fields = self._client("document_text_pplx").process(self._document(vector))[
            "fields"
        ]

        assert fields["embedding"] == "3bc57fff" + "00" * 1020
        assert sorted(fields) == ["creation_timestamp", "document_id", "embedding"]

    def test_an_8bit_vector_with_no_field_of_its_width_is_refused(self):
        client = self._client("document_text_pplx")

        with pytest.raises(ValueError) as caught:
            client.process(self._document(np.zeros(512, dtype=np.int8)))

        assert str(caught.value) == (
            "Schema 'document_text_pplx' has 0 int8 fields 512 wide for an 8-bit "
            "vector; its int8 fields are {'embedding': 1024}"
        )

    def test_a_sign_bit_field_never_takes_an_8bit_vector(self):
        # The 30-second video schema's only int8 field holds 768 sign bits.
        client = self._client("video_embeddinggemma2_sv_chunk_30s")

        with pytest.raises(ValueError) as caught:
            client.process(self._document(np.zeros(768, dtype=np.int8)))

        assert str(caught.value) == (
            "Schema 'video_embeddinggemma2_sv_chunk_30s' has 0 int8 fields 768 "
            "wide for an 8-bit vector; its int8 fields are {'embedding_binary': 96}"
        )

    def test_a_float_vector_still_becomes_sign_bits(self):
        vector = np.full(768, -0.5, dtype=np.float32)
        vector[:8] = 0.5

        fields = self._client("video_embeddinggemma2_sv_chunk_30s").process(
            self._document(vector)
        )["fields"]

        assert fields["embedding_binary"] == "ff" + "00" * 95
