"""RankingStrategyExtractor: schema-name source and single-vector detection.

Two regressions guarded here:

* ``_parse_ranking_profile`` recomputed ``schema_name`` via
  ``schema_json.get("schema", "")`` — dropping the ``name`` fallback that
  ``extract_from_schema`` uses, so a schema keyed by ``name`` persisted an
  empty ``schema_name``.
* Single-vector detection used ``"_sv_" in name.lower()`` only, missing the
  ``_lvt_`` single-vector schemas the authoritative
  ``_is_single_vector_schema`` helper recognises — so an LVT schema never
  enabled nearestNeighbor.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cogniverse_vespa.ranking_strategy_extractor import (
    RankingStrategyExtractor,
    SearchStrategyType,
    extract_all_ranking_strategies,
)
from tests.fixtures.colpali_opt_in import COLPALI_SCHEMAS

_FLOAT_PROFILE = {
    "name": "float_float",
    "inputs": [{"name": "query(qt)", "type": "tensor<float>(x[128])"}],
}

_SINGLE_VECTOR_INPUTS = {
    "qtb": "tensor<int8>(v[96])",
    "qt": "tensor<float>(v[768])",
}
_COLPALI_INPUTS = {
    "qtb": "tensor<int8>(querytoken{}, v[40])",
    "qt": "tensor<float>(querytoken{}, v[320])",
}
_COLPALI_VIDEO_SCHEMAS = sorted(s for s in COLPALI_SCHEMAS if s.startswith("video_"))


def _write_schema(tmp_path, schema_dict):
    path = tmp_path / "s_schema.json"
    path.write_text(json.dumps(schema_dict))
    return path


def test_schema_name_populated_when_keyed_by_name(tmp_path):
    path = _write_schema(
        tmp_path,
        {
            "name": "video_colpali_sv_test",
            "document": {"fields": [{"name": "embedding", "type": "tensor"}]},
            "rank_profiles": [_FLOAT_PROFILE],
        },
    )

    strategies = RankingStrategyExtractor().extract_from_schema(path)

    assert strategies["float_float"].schema_name == "video_colpali_sv_test"


def test_lvt_schema_enables_nearest_neighbor(tmp_path):
    path = _write_schema(
        tmp_path,
        {
            "name": "video_embeddinggemma2_lvt_global",
            "document": {
                "fields": [{"name": "embedding", "type": "tensor<float>(x[128])"}]
            },
            "rank_profiles": [
                {**_FLOAT_PROFILE, "first_phase": "closeness(field, embedding)"}
            ],
        },
    )

    strategy = RankingStrategyExtractor().extract_from_schema(path)["float_float"]

    assert strategy.use_nearestneighbor is True
    assert strategy.nearestneighbor_field == "embedding"
    assert strategy.nearestneighbor_tensor == "qt"


def test_sv_schema_still_enables_nearest_neighbor(tmp_path):
    path = _write_schema(
        tmp_path,
        {
            "schema": "video_colpali_sv_frame",
            "document": {
                "fields": [{"name": "embedding", "type": "tensor<float>(x[128])"}]
            },
            "rank_profiles": [
                {**_FLOAT_PROFILE, "first_phase": "closeness(field, embedding)"}
            ],
        },
    )

    strategy = RankingStrategyExtractor().extract_from_schema(path)["float_float"]

    assert strategy.use_nearestneighbor is True


def test_extract_all_strips_only_trailing_schema_suffix(tmp_path):
    (tmp_path / "code_schema_index_schema.json").write_text(
        json.dumps(
            {
                "schema": "code_schema_index",
                "document": {"fields": [{"name": "embedding", "type": "tensor"}]},
                "rank_profiles": [_FLOAT_PROFILE],
            }
        )
    )

    all_strategies = extract_all_ranking_strategies(tmp_path)

    assert "code_schema_index" in all_strategies
    assert "code_index" not in all_strategies


def test_extract_all_ranking_strategies_memoized_and_invalidates(tmp_path):
    import os
    from unittest.mock import patch

    import cogniverse_vespa.ranking_strategy_extractor as rse

    _write_schema(
        tmp_path,
        {
            "schema": "memo_probe",
            "document": {"fields": [{"name": "embedding", "type": "tensor"}]},
            "rank_profiles": [_FLOAT_PROFILE],
        },
    )

    parsed = []
    real = rse.RankingStrategyExtractor.extract_from_schema

    def spy(self, path):
        parsed.append(path.name)
        return real(self, path)

    with patch.object(rse.RankingStrategyExtractor, "extract_from_schema", spy):
        first = extract_all_ranking_strategies(tmp_path)
        assert parsed == ["s_schema.json"]  # cold call parses the file
        assert "float_float" in first["s"]

        parsed.clear()
        second = extract_all_ranking_strategies(tmp_path)
        assert parsed == []  # unchanged dir -> cache hit, no re-parse
        assert second == first

        # A schema edit (new mtime) invalidates the memo and re-parses.
        parsed.clear()
        schema_file = tmp_path / "s_schema.json"
        st = schema_file.stat()
        os.utime(schema_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        extract_all_ranking_strategies(tmp_path)
        assert parsed == ["s_schema.json"]  # re-parsed after the edit


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMAS = _REPO_ROOT / "configs" / "schemas"


def _rank_profiles(path: Path) -> dict:
    data = json.loads(path.read_text())

    def find(o):
        if isinstance(o, dict):
            if "rank_profiles" in o:
                return o["rank_profiles"]
            for v in o.values():
                r = find(v)
                if r is not None:
                    return r
        return None

    return {r["name"]: r for r in (find(data) or []) if "name" in r}


def _normalized_profile(profile: dict) -> dict:
    return {
        key: value for key, value in profile.items() if key not in {"name", "inherits"}
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    "schema",
    ["video_embeddinggemma2_sv_chunk_30s", "video_embeddinggemma2_sv_chunk_6s"],
)
def test_single_vector_hybrids_honor_phase_order_naming(schema):
    """``hybrid_binary_bm25`` ranks every segment by the binary vector plus
    text; ``hybrid_bm25_binary`` ranks the text matches alone by the same sum."""
    profiles = _rank_profiles(_SCHEMAS / f"{schema}_schema.json")
    assert {
        name: (
            profiles[name]["first_phase"],
            profiles[name].get("candidates"),
            profiles[name].get("second_phase"),
        )
        for name in ("hybrid_binary_bm25", "hybrid_bm25_binary")
    } == {
        "hybrid_binary_bm25": ("visual_sim + text_sim", None, None),
        "hybrid_bm25_binary": ("visual_sim + text_sim", "text_matches", None),
    }


@pytest.mark.unit
@pytest.mark.colpali
@pytest.mark.parametrize("schema", _COLPALI_VIDEO_SCHEMAS)
def test_hybrid_rank_profiles_honor_phase_order_naming(schema):
    """A ``hybrid_binary_bm25*`` profile ranks every segment by binary MaxSim
    plus text and a ``hybrid_bm25_binary*`` profile ranks the text matches
    alone by the same sum; the ``_no_description`` pair were once
    byte-identical, silently giving hybrid_binary_bm25_no_description the
    wrong candidate set."""
    profiles = _rank_profiles(_SCHEMAS / f"{schema}_schema.json")
    for suffix, text in (("", "text_sim"), ("_no_description", "text_sim_no_desc")):
        binary_first = profiles[f"hybrid_binary_bm25{suffix}"]
        text_first = profiles[f"hybrid_bm25_binary{suffix}"]
        assert binary_first["first_phase"] == f"visual_sim_binary + {text}", (
            f"hybrid_binary_bm25{suffix} must rank binary MaxSim plus text"
        )
        assert "candidates" not in binary_first, (
            f"hybrid_binary_bm25{suffix} must rank every segment"
        )
        assert (text_first["first_phase"], text_first["candidates"]) == (
            f"visual_sim_binary + {text}",
            "text_matches",
        ), f"hybrid_bm25_binary{suffix} must rank the text matches alone"
        assert "second_phase" not in text_first


@pytest.mark.unit
@pytest.mark.parametrize(
    "schema",
    ["video_embeddinggemma2_sv_chunk_30s", "video_embeddinggemma2_sv_chunk_6s"],
)
def test_single_vector_video_default_ranks_as_phased_in_less_time(schema):
    profiles = _rank_profiles(_SCHEMAS / f"{schema}_schema.json")
    assert profiles["default"]["inherits"] == "phased"
    ranking = ("inputs", "functions", "first_phase", "second_phase")
    assert {key: profiles["default"][key] for key in ranking} == {
        key: profiles["phased"][key] for key in ranking
    }
    assert (profiles["default"]["timeout"], profiles["phased"]["timeout"]) == (2.0, 5.0)


@pytest.mark.unit
@pytest.mark.colpali
@pytest.mark.parametrize("schema", _COLPALI_VIDEO_SCHEMAS)
def test_video_default_profile_matches_phased_schema(schema):
    profiles = _rank_profiles(_SCHEMAS / f"{schema}_schema.json")
    assert profiles["default"]["inherits"] == "phased"
    assert _normalized_profile(profiles["default"]) == _normalized_profile(
        profiles["phased"]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("schema", "expected_inputs"),
    [
        ("video_embeddinggemma2_sv_chunk_30s", _SINGLE_VECTOR_INPUTS),
        ("video_embeddinggemma2_sv_chunk_6s", _SINGLE_VECTOR_INPUTS),
        *(
            pytest.param(schema, _COLPALI_INPUTS, marks=pytest.mark.colpali)
            for schema in _COLPALI_VIDEO_SCHEMAS
        ),
    ],
)
def test_video_default_profile_needs_both_query_tensors(schema, expected_inputs):
    strategy = RankingStrategyExtractor().extract_from_schema(
        _SCHEMAS / f"{schema}_schema.json"
    )["default"]

    assert strategy.inputs == expected_inputs
    assert strategy.needs_float_embeddings is True
    assert strategy.needs_binary_embeddings is True
    assert strategy.query_tensors_needed == ["qtb", "qt"]


def test_vanished_schema_file_is_skipped_not_fatal(tmp_path, monkeypatch):
    """A schema file that disappears between the directory glob and the
    signature stat() must be skipped — previously the unguarded stat in the
    memo-signature comprehension raised FileNotFoundError and 500'd every
    strategy listing during a concurrent schema rewrite."""
    from pathlib import Path

    _write_schema(
        tmp_path,
        {
            "schema": "survivor",
            "document": {"fields": [{"name": "embedding", "type": "tensor"}]},
            "rank_profiles": [_FLOAT_PROFILE],
        },
    )
    ghost = tmp_path / "ghost_schema.json"  # in the listing, never on disk

    real_glob = Path.glob

    def glob_with_ghost(self, pattern):
        results = list(real_glob(self, pattern))
        if self == tmp_path:
            results.append(ghost)
        return results

    monkeypatch.setattr(Path, "glob", glob_with_ghost)

    out = extract_all_ranking_strategies(tmp_path)

    assert "s" in out  # the survivor parsed
    assert "ghost" not in out


def test_memo_keeps_a_single_entry_per_directory(tmp_path):
    """Schema edits must REPLACE the dir's memo entry, not accrete new ones —
    the signature-keyed dict otherwise grows by one full strategies map per
    edit for the life of the process."""
    import os
    import time as _time

    import cogniverse_vespa.ranking_strategy_extractor as rse

    _write_schema(
        tmp_path,
        {
            "schema": "memo_bound",
            "document": {"fields": [{"name": "embedding", "type": "tensor"}]},
            "rank_profiles": [_FLOAT_PROFILE],
        },
    )
    schema_file = tmp_path / "s_schema.json"
    dir_key = str(tmp_path.resolve())

    for i in range(3):
        st = schema_file.stat()
        os.utime(
            schema_file,
            ns=(st.st_atime_ns, st.st_mtime_ns + (i + 1) * 1_000_000_000),
        )
        extract_all_ranking_strategies(tmp_path)
        _time.sleep(0.01)

    entries = [k for k in rse._ALL_STRATEGIES_CACHE if k[0] == dir_key]
    assert len(entries) == 1, f"{len(entries)} memo entries accreted for one directory"


def test_memo_hit_returns_a_fresh_dict_not_the_shared_one(tmp_path):
    """A caller mutating the returned mapping must not poison the memo for
    every later caller."""
    _write_schema(
        tmp_path,
        {
            "schema": "poison_probe",
            "document": {"fields": [{"name": "embedding", "type": "tensor"}]},
            "rank_profiles": [_FLOAT_PROFILE],
        },
    )

    first = extract_all_ranking_strategies(tmp_path)
    assert "s" in first
    first["INJECTED_SCHEMA"] = {}
    del first["s"]

    second = extract_all_ranking_strategies(tmp_path)
    assert "INJECTED_SCHEMA" not in second, "caller mutation poisoned the memo"
    assert "s" in second


def test_memo_hit_returns_fresh_nested_strategy_values(tmp_path):
    _write_schema(
        tmp_path,
        {
            "schema": "poison_probe",
            "document": {"fields": [{"name": "embedding", "type": "tensor"}]},
            "rank-profiles": [_FLOAT_PROFILE],
        },
    )

    first = extract_all_ranking_strategies(tmp_path)
    first["s"]["float_float"].inputs["injected"] = "tensor<float>(x[1])"
    first["s"]["float_float"].query_tensors_needed.append("injected")
    first["s"]["injected_strategy"] = first["s"]["float_float"]

    second = extract_all_ranking_strategies(tmp_path)

    assert set(second["s"]) == {"float_float"}
    assert second["s"]["float_float"].inputs == {"qt": "tensor<float>(x[128])"}
    assert second["s"]["float_float"].query_tensors_needed == ["qt"]


# nearestNeighbor is derived structurally from the schema: the profile's first
# phase must score against a dense 1-d embedding attribute. The previous
# profile-NAME allowlist silently dropped ANN for any profile named outside it
# (the wiki hybrid/semantic_search profiles ranked BM25-only with a dead
# closeness term), while text-first profiles must stay off ANN.

_WIKI_FIELDS = {
    "fields": [
        {"name": "title", "type": "string"},
        {"name": "content", "type": "string"},
        {"name": "embedding", "type": "tensor<float>(d0[768])"},
    ]
}


def test_wiki_hybrid_profile_gets_nearestneighbor(tmp_path):
    path = _write_schema(
        tmp_path,
        {
            "name": "wiki_pages",
            "document": _WIKI_FIELDS,
            "rank_profiles": [
                {
                    "name": "hybrid",
                    "inputs": [{"name": "query(q)", "type": "tensor<float>(d0[768])"}],
                    "first_phase": {
                        "expression": (
                            "0.6 * closeness(field, embedding) "
                            "+ 0.2 * bm25(title) + 0.2 * bm25(content)"
                        )
                    },
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["hybrid"]
    assert s.use_nearestneighbor is True
    assert s.nearestneighbor_field == "embedding"
    assert s.nearestneighbor_tensor == "q"
    assert s.needs_text_query is True


def test_wiki_semantic_search_profile_gets_nearestneighbor(tmp_path):
    path = _write_schema(
        tmp_path,
        {
            "name": "wiki_pages",
            "document": _WIKI_FIELDS,
            "rank_profiles": [
                {
                    "name": "semantic_search",
                    "inputs": [{"name": "query(q)", "type": "tensor<float>(d0[768])"}],
                    "first_phase": {"expression": "closeness(field, embedding)"},
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["semantic_search"]
    assert s.use_nearestneighbor is True
    assert s.nearestneighbor_field == "embedding"
    assert s.nearestneighbor_tensor == "q"


_SV_FIELDS = {
    "fields": [
        {"name": "video_title", "type": "string"},
        {"name": "embedding", "type": "tensor<float>(v[768])"},
        {"name": "embedding_binary", "type": "tensor<int8>(v[96])"},
    ]
}


def test_function_indirection_resolves_to_nearestneighbor(tmp_path):
    """hybrid_float_bm25 hides closeness behind the visual_sim function."""
    path = _write_schema(
        tmp_path,
        {
            "name": "video_test_sv_chunk",
            "document": _SV_FIELDS,
            "rank_profiles": [
                {
                    "name": "hybrid_float_bm25",
                    "inputs": [{"name": "query(qt)", "type": "tensor<float>(v[768])"}],
                    "functions": [
                        {
                            "name": "visual_sim",
                            "expression": "closeness(field, embedding)",
                        },
                        {"name": "text_sim", "expression": "bm25(video_title)"},
                    ],
                    "first_phase": "visual_sim",
                    "second_phase": {"expression": "text_sim", "rerank_count": 100},
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["hybrid_float_bm25"]
    assert s.use_nearestneighbor is True
    assert s.nearestneighbor_field == "embedding"
    assert s.nearestneighbor_tensor == "qt"


def test_attribute_first_phase_uses_binary_pair(tmp_path):
    """float_binary scores query(qt) against the unpacked binary attribute —
    ANN retrieval must target the binary field with the binary tensor."""
    path = _write_schema(
        tmp_path,
        {
            "name": "video_test_sv_chunk",
            "document": _SV_FIELDS,
            "rank_profiles": [
                {
                    "name": "float_binary",
                    "inputs": [
                        {"name": "query(qtb)", "type": "tensor<int8>(v[96])"},
                        {"name": "query(qt)", "type": "tensor<float>(v[768])"},
                    ],
                    "functions": [
                        {
                            "name": "unpack_binary_representation",
                            "expression": "2*unpack_bits(attribute(embedding_binary)) - 1",
                        }
                    ],
                    "first_phase": "sum(query(qt) * unpack_binary_representation, v)",
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["float_binary"]
    assert s.use_nearestneighbor is True
    assert s.nearestneighbor_field == "embedding_binary"
    assert s.nearestneighbor_tensor == "qtb"


def test_binary_first_phase_prefers_binary_tensor(tmp_path):
    """phased retrieves by binary closeness and reranks float — ANN must pair
    the binary field with qtb even though qt is also declared."""
    path = _write_schema(
        tmp_path,
        {
            "name": "video_test_sv_chunk",
            "document": _SV_FIELDS,
            "rank_profiles": [
                {
                    "name": "phased",
                    "inputs": [
                        {"name": "query(qtb)", "type": "tensor<int8>(v[96])"},
                        {"name": "query(qt)", "type": "tensor<float>(v[768])"},
                    ],
                    "first_phase": "closeness(field, embedding_binary)",
                    "second_phase": {
                        "expression": "sum(query(qt) * unpack, v)",
                        "rerank_count": 100,
                    },
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["phased"]
    assert s.use_nearestneighbor is True
    assert s.nearestneighbor_field == "embedding_binary"
    assert s.nearestneighbor_tensor == "qtb"


def test_text_first_phase_stays_off_ann(tmp_path):
    """hybrid_bm25_binary retrieves by text and reranks by vector — retrieval
    must stay text-driven, not switch to ANN."""
    path = _write_schema(
        tmp_path,
        {
            "name": "video_test_sv_chunk",
            "document": _SV_FIELDS,
            "rank_profiles": [
                {
                    "name": "hybrid_bm25_binary",
                    "inputs": [{"name": "query(qtb)", "type": "tensor<int8>(v[96])"}],
                    "functions": [
                        {
                            "name": "visual_sim",
                            "expression": "closeness(field, embedding_binary)",
                        },
                        {"name": "text_sim", "expression": "bm25(video_title)"},
                    ],
                    "first_phase": "text_sim",
                    "second_phase": {"expression": "visual_sim", "rerank_count": 100},
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["hybrid_bm25_binary"]
    assert s.use_nearestneighbor is False


def test_mapped_tensor_field_never_ann(tmp_path):
    """Multi-vector (mapped) embedding fields cannot be ANN targets, whatever
    the profile is named."""
    path = _write_schema(
        tmp_path,
        {
            "name": "code_lateon_mv",
            "document": {
                "fields": [
                    {
                        "name": "embedding",
                        "type": "tensor<float>(patch{}, v[48])",
                    }
                ]
            },
            "rank_profiles": [
                {
                    "name": "float_float",
                    "inputs": [
                        {
                            "name": "query(qt)",
                            "type": "tensor<float>(querytoken{}, v[48])",
                        }
                    ],
                    "functions": [
                        {
                            "name": "max_sim",
                            "expression": (
                                "sum(reduce(sum(query(qt) * attribute(embedding), v),"
                                " max, patch), querytoken)"
                            ),
                        }
                    ],
                    "first_phase": "max_sim",
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["float_float"]
    assert s.use_nearestneighbor is False


def test_substring_text_in_name_does_not_classify_text(tmp_path):
    """A profile whose NAME merely embeds the letters 'text' (context_boost)
    but ranks purely by closeness must stay PURE_VISUAL."""
    from cogniverse_vespa.ranking_strategy_extractor import SearchStrategyType

    path = _write_schema(
        tmp_path,
        {
            "name": "video_test_sv_chunk",
            "document": _SV_FIELDS,
            "rank_profiles": [
                {
                    "name": "context_boost",
                    "inputs": [{"name": "query(qt)", "type": "tensor<float>(v[768])"}],
                    "first_phase": "closeness(field, embedding)",
                }
            ],
        },
    )
    s = RankingStrategyExtractor().extract_from_schema(path)["context_boost"]
    assert s.strategy_type is SearchStrategyType.PURE_VISUAL


# The embedding each hybrid's first phase scores; text strategies score none.
# Whether retrieval is narrowed to text matches is text_candidates_only.
_FIRST_PHASE_EMBEDDING_FIELDS = {
    "video_embeddinggemma2_sv_chunk_30s": {
        "hybrid_binary_bm25": "embedding_binary",
        "hybrid_bm25_binary": "embedding_binary",
        "bm25_only": None,
    },
    "image_embeddinggemma2_sv": {"hybrid_binary_bm25": "embedding_binary"},
    "document_text": {
        "hybrid_float_bm25": "embedding",
        "hybrid_binary_bm25": "embedding_binary",
    },
    "lateon_mv": {
        "hybrid_float_bm25": "embedding",
        "hybrid_binary_bm25": "embedding_binary",
    },
    "code_lateon_mv": {"hybrid_float_bm25": "embedding"},
    "knowledge_graph": {
        "hybrid_float_bm25": "embedding",
        "hybrid_binary_bm25": "embedding_binary",
    },
    "audio_content": {
        "hybrid_semantic_bm25": "semantic_embedding_binary",
        "hybrid_acoustic_bm25": "acoustic_embedding",
        "transcript_search": None,
    },
    "video_embeddinggemma2_sv_chunk_6s": {
        "hybrid_float_bm25": "embedding",
        "hybrid_binary_bm25": "embedding_binary",
        "hybrid_bm25_float": "embedding",
        "hybrid_bm25_binary": "embedding_binary",
        "bm25_only": None,
        "float_float": "embedding",
    },
}


@pytest.mark.unit
def test_hybrid_descriptions_name_what_ranks_them():
    strategies = RankingStrategyExtractor().extract_from_schema(
        _SCHEMAS / "video_embeddinggemma2_sv_chunk_6s_schema.json"
    )

    assert {
        name: strategies[name].description
        for name in (
            "hybrid_float_bm25",
            "hybrid_binary_bm25",
            "hybrid_bm25_float",
            "hybrid_bm25_binary",
        )
    } == {
        "hybrid_float_bm25": "Combined visual (float) and text search",
        "hybrid_binary_bm25": "Combined visual (binary) and text search",
        "hybrid_bm25_float": "Text-first search reranked by visual and text",
        "hybrid_bm25_binary": "Text-first search reranked by visual and text",
    }


@pytest.mark.unit
@pytest.mark.colpali
def test_a_hybrid_that_leaves_out_descriptions_says_so():
    strategies = RankingStrategyExtractor().extract_from_schema(
        _SCHEMAS / "video_colpali_smol500_mv_frame_schema.json"
    )

    assert strategies["hybrid_bm25_binary_no_description"].description == (
        "Text-first search reranked by visual and text (excluding descriptions)"
    )


@pytest.mark.unit
def test_single_vector_hybrids_retrieve_as_their_first_phase_scores():
    """The fused dense hybrids keep nearestNeighbor retrieval on the field
    their first phase scores; the text-first ones retrieve by text."""
    schemas = _REPO_ROOT / "configs" / "schemas"
    video = RankingStrategyExtractor().extract_from_schema(
        schemas / "video_embeddinggemma2_sv_chunk_6s_schema.json"
    )
    audio = RankingStrategyExtractor().extract_from_schema(
        schemas / "audio_content_schema.json"
    )

    assert {
        name: (
            info.use_nearestneighbor,
            info.nearestneighbor_field,
            info.nearestneighbor_tensor,
            info.needs_text_query,
        )
        for name, info in (
            ("hybrid_float_bm25", video["hybrid_float_bm25"]),
            ("hybrid_binary_bm25", video["hybrid_binary_bm25"]),
            ("hybrid_bm25_float", video["hybrid_bm25_float"]),
            ("hybrid_bm25_binary", video["hybrid_bm25_binary"]),
            ("hybrid_acoustic_bm25", audio["hybrid_acoustic_bm25"]),
        )
    } == {
        "hybrid_float_bm25": (True, "embedding", "qt", True),
        "hybrid_binary_bm25": (True, "embedding_binary", "qtb", True),
        "hybrid_bm25_float": (False, None, None, True),
        "hybrid_bm25_binary": (False, None, None, True),
        "hybrid_acoustic_bm25": (True, "acoustic_embedding", "acoustic_query", True),
    }


_TEXT_FIRST = {
    "video_embeddinggemma2_sv_chunk_30s": ["hybrid_bm25_binary"],
    "video_embeddinggemma2_sv_chunk_6s": ["hybrid_bm25_binary", "hybrid_bm25_float"],
}


def _text_first_hybrids(schemas) -> dict:
    found = {}
    for path in schemas:
        for name, info in RankingStrategyExtractor().extract_from_schema(path).items():
            if info.text_candidates_only:
                found.setdefault(path.name.removesuffix("_schema.json"), []).append(
                    (name, info.use_nearestneighbor)
                )

    return found


@pytest.mark.unit
def test_only_the_text_first_hybrids_rank_text_matches_alone():
    shipped = [
        path
        for path in sorted(_SCHEMAS.glob("*_schema.json"))
        if path.name.removesuffix("_schema.json") not in COLPALI_SCHEMAS
    ]
    assert _text_first_hybrids(shipped) == {
        base: [(name, False) for name in names] for base, names in _TEXT_FIRST.items()
    }


@pytest.mark.unit
@pytest.mark.colpali
def test_only_the_text_first_colpali_hybrids_rank_text_matches_alone():
    text_first = [
        ("hybrid_bm25_binary", False),
        ("hybrid_bm25_float", False),
        ("hybrid_bm25_binary_no_description", False),
        ("hybrid_bm25_float_no_description", False),
    ]
    assert _text_first_hybrids(
        _SCHEMAS / f"{schema}_schema.json" for schema in sorted(COLPALI_SCHEMAS)
    ) == {schema: text_first for schema in _COLPALI_VIDEO_SCHEMAS}


@pytest.mark.unit
def test_rerank_count_is_the_second_phases_own_and_none_without_one():
    schemas = _REPO_ROOT / "configs" / "schemas"
    reranking = {}
    for path in sorted(schemas.glob("*embeddinggemma2*_schema.json")):
        strategies = RankingStrategyExtractor().extract_from_schema(path)
        reranking[path.name.removesuffix("_schema.json")] = {
            name: info.rerank_count for name, info in strategies.items()
        }

    assert reranking == {
        "audio_embeddinggemma2": {
            name: None
            for name in RankingStrategyExtractor().extract_from_schema(
                schemas / "audio_embeddinggemma2_schema.json"
            )
        },
        "audio_clap_embeddinggemma2": {
            "default": None,
            "transcript_search": None,
            "acoustic_similarity": None,
            "semantic_float": None,
            "hybrid_semantic_bm25": None,
            "hybrid_acoustic_bm25": None,
        },
        "code_embeddinggemma2_sv": {
            "float_float": None,
            "bm25_only": None,
            "hybrid_float_bm25": None,
        },
        "document_text_embeddinggemma2_sv": {
            "float_float": None,
            "bm25_only": None,
            "hybrid_float_bm25": None,
        },
        "image_embeddinggemma2_sv": {
            "default": 100,
            "bm25_only": None,
            "binary_binary": None,
            "float_binary": None,
            "phased": 100,
            "hybrid_binary_bm25": None,
        },
        "document_embeddinggemma2_sv": {
            "default": 100,
            "bm25_only": None,
            "binary_binary": None,
            "float_binary": None,
            "phased": 100,
            "hybrid_binary_bm25": None,
        },
        "video_embeddinggemma2_sv_chunk_30s": {
            "default": 100,
            "bm25_only": None,
            "binary_binary": None,
            "float_binary": None,
            "phased": 100,
            "hybrid_binary_bm25": None,
            "hybrid_bm25_binary": None,
        },
        "video_embeddinggemma2_sv_chunk_6s": {
            name: (100 if name in ("default", "phased") else None)
            for name in RankingStrategyExtractor().extract_from_schema(
                schemas / "video_embeddinggemma2_sv_chunk_6s_schema.json"
            )
        },
    }

    extractor = RankingStrategyExtractor()
    assert [
        extractor._rerank_count(profile)
        for profile in (
            {"second_phase": {"expression": "x", "rerank_count": 40}},
            {"second-phase": {"expression": "x", "rerank-count": 25}},
            {"second_phase": {"expression": "x"}},
            {"second_phase": "sum(x)"},
            {"second_phase": {}},
            {"first_phase": "bm25(title)"},
        )
    ] == [40, 25, 100, 100, None, None]


def _text_match_profile(**overrides):
    return {
        "name": "hybrid_bm25_float",
        "inputs": [{"name": "query(qt)", "type": "tensor<float>(v[768])"}],
        "functions": [
            {"name": "visual_sim", "expression": "closeness(field, embedding)"},
            {"name": "text_sim", "expression": "nativeRank(video_title)"},
        ],
        "first_phase": "visual_sim + text_sim",
        "candidates": "text_matches",
        **overrides,
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("schema", "text_score"), [("agent_memories", "nativeRank(text)")]
)
def test_a_native_rank_hybrid_reads_the_query_text(schema, text_score):
    """A hybrid whose only text score is nativeRank still needs the query
    text: without it the backend sends no terms and the hybrid ranks by
    closeness alone, exactly as semantic_search."""
    path = _REPO_ROOT / "configs" / "schemas" / f"{schema}_schema.json"
    (profile,) = [
        p
        for p in json.loads(path.read_text())["rank_profiles"]
        if p["name"] == "hybrid"
    ]
    info = RankingStrategyExtractor().extract_from_schema(path)["hybrid"]

    assert profile["first_phase"]["expression"] == (
        f"closeness(field, embedding) + {text_score}"
    )
    assert (
        info.needs_text_query,
        info.strategy_type,
        info.use_nearestneighbor,
        info.nearestneighbor_field,
    ) == (True, SearchStrategyType.HYBRID, True, "embedding")


@pytest.mark.unit
def test_text_match_candidates_turn_off_nearest_neighbor(tmp_path):
    """A dense first phase would retrieve by nearestNeighbor; ranking text
    matches only keeps retrieval on the text."""
    path = _write_schema(
        tmp_path,
        {
            "name": "video_test_sv_chunk",
            "document": _SV_FIELDS,
            "rank_profiles": [_text_match_profile()],
        },
    )

    info = RankingStrategyExtractor().extract_from_schema(path)["hybrid_bm25_float"]

    assert (
        info.text_candidates_only,
        info.first_phase_embedding_field,
        info.use_nearestneighbor,
        info.nearestneighbor_field,
    ) == (True, "embedding", False, None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"candidates": "everything"},
            "Rank profile 'hybrid_bm25_float' declares candidates 'everything'; "
            "the only declarable candidate set is 'text_matches'",
        ),
        (
            {"name": "visual_only", "first_phase": "visual_sim"},
            "Rank profile 'visual_only' ranks text matches only but reads no "
            "query text",
        ),
    ],
)
def test_an_undeclarable_candidate_set_is_refused(tmp_path, overrides, message):
    path = _write_schema(
        tmp_path,
        {
            "name": "video_test_sv_chunk",
            "document": _SV_FIELDS,
            "rank_profiles": [_text_match_profile(**overrides)],
        },
    )

    with pytest.raises(ValueError) as excinfo:
        RankingStrategyExtractor().extract_from_schema(path)

    assert str(excinfo.value) == message


@pytest.mark.unit
def test_text_match_candidates_reach_the_search_backend(tmp_path):
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_vespa.search_backend import VespaSearchBackend

    source = (
        _REPO_ROOT
        / "configs"
        / "schemas"
        / "video_embeddinggemma2_sv_chunk_6s_schema.json"
    )
    (tmp_path / source.name).write_text(source.read_text())
    backend = object.__new__(VespaSearchBackend)
    backend._schema_loader = FilesystemSchemaLoader(tmp_path)

    loaded = backend._load_ranking_strategies()["video_embeddinggemma2_sv_chunk_6s"]

    assert {
        name: loaded[name]["text_candidates_only"]
        for name in ("hybrid_bm25_float", "hybrid_float_bm25", "bm25_only")
    } == {"hybrid_bm25_float": True, "hybrid_float_bm25": False, "bm25_only": False}


@pytest.mark.unit
@pytest.mark.parametrize("schema", sorted(_FIRST_PHASE_EMBEDDING_FIELDS))
def test_first_phase_embedding_field_of_shipped_hybrids(schema):
    strategies = RankingStrategyExtractor().extract_from_schema(
        _REPO_ROOT / "configs" / "schemas" / f"{schema}_schema.json"
    )

    assert {
        name: strategies[name].first_phase_embedding_field
        for name in _FIRST_PHASE_EMBEDDING_FIELDS[schema]
    } == _FIRST_PHASE_EMBEDDING_FIELDS[schema]


@pytest.mark.unit
@pytest.mark.colpali
@pytest.mark.parametrize(
    ("schema", "fields"),
    [
        (
            "video_colpali_smol500_mv_frame",
            {
                "hybrid_float_bm25": "embedding",
                "hybrid_binary_bm25": "embedding_binary",
                "hybrid_float_bm25_no_description": "embedding",
                "hybrid_binary_bm25_no_description": "embedding_binary",
                "hybrid_bm25_float": "embedding",
                "hybrid_bm25_binary": "embedding_binary",
                "bm25_only": None,
                "float_float": "embedding",
            },
        ),
        (
            "video_colqwen_omni_mv_chunk_30s",
            {
                "hybrid_float_bm25": "embedding",
                "hybrid_binary_bm25": "embedding_binary",
                "hybrid_float_bm25_no_description": "embedding",
                "hybrid_binary_bm25_no_description": "embedding_binary",
                "hybrid_bm25_float": "embedding",
                "hybrid_bm25_binary": "embedding_binary",
            },
        ),
        (
            "image_colpali_mv",
            {
                "hybrid_float_bm25": "embedding",
                "hybrid_binary_bm25": "embedding_binary",
            },
        ),
        (
            "document_visual",
            {
                "hybrid_float_bm25": "colpali_embedding",
                "hybrid_binary_bm25": "colpali_embedding_binary",
            },
        ),
    ],
)
def test_first_phase_embedding_field_of_colpali_hybrids(schema, fields):
    strategies = RankingStrategyExtractor().extract_from_schema(
        _SCHEMAS / f"{schema}_schema.json"
    )

    assert {
        name: strategies[name].first_phase_embedding_field for name in fields
    } == fields


@pytest.mark.unit
def test_first_phase_embedding_field_reaches_the_search_backend(tmp_path):
    """The search backend builds its YQL from the serialized strategy dict."""
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_vespa.search_backend import VespaSearchBackend

    for schema in ("video_embeddinggemma2_sv_chunk_6s", "document_text"):
        source = _REPO_ROOT / "configs" / "schemas" / f"{schema}_schema.json"
        (tmp_path / source.name).write_text(source.read_text())
    backend = object.__new__(VespaSearchBackend)
    backend._schema_loader = FilesystemSchemaLoader(tmp_path)

    loaded = backend._load_ranking_strategies()

    assert {
        (schema, name): loaded[schema][name]["first_phase_embedding_field"]
        for schema in ("video_embeddinggemma2_sv_chunk_6s", "document_text")
        for name in ("hybrid_float_bm25", "hybrid_binary_bm25", "bm25_only")
    } == {
        ("video_embeddinggemma2_sv_chunk_6s", "hybrid_float_bm25"): "embedding",
        ("video_embeddinggemma2_sv_chunk_6s", "hybrid_binary_bm25"): "embedding_binary",
        ("video_embeddinggemma2_sv_chunk_6s", "bm25_only"): None,
        ("document_text", "hybrid_float_bm25"): "embedding",
        ("document_text", "hybrid_binary_bm25"): "embedding_binary",
        ("document_text", "bm25_only"): None,
    }


@pytest.mark.unit
def test_numeric_first_phase_attribute_is_not_an_embedding_field(tmp_path):
    """A hybrid whose first phase boosts text by a numeric attribute and
    reranks by an embedding retrieves by text: the attribute is no
    first-phase embedding field."""
    path = _write_schema(
        tmp_path,
        {
            "name": "boosted",
            "document": {
                "fields": [
                    {"name": "title", "type": "string"},
                    {"name": "popularity", "type": "double"},
                    {"name": "embedding", "type": "tensor<float>(token{}, v[4])"},
                ]
            },
            "rank_profiles": [
                {
                    "name": "hybrid_boosted_bm25",
                    "inputs": [
                        {
                            "name": "query(qt)",
                            "type": "tensor<float>(querytoken{}, v[4])",
                        }
                    ],
                    "first_phase": "bm25(title) + attribute(popularity)",
                    "second_phase": {
                        "expression": "sum(query(qt) * attribute(embedding))",
                        "rerank_count": 10,
                    },
                }
            ],
        },
    )

    strategy = RankingStrategyExtractor().extract_from_schema(path)[
        "hybrid_boosted_bm25"
    ]

    assert (strategy.needs_text_query, strategy.first_phase_embedding_field) == (
        True,
        None,
    )


_TIERED_FIELDS = {
    "fields": [
        {"name": "title", "type": "string"},
        {"name": "origin", "type": "string"},
        {"name": "embedding", "type": "tensor<float>(d0[8])"},
    ]
}
_ORIGIN_TIER = {
    "name": "origin_tier",
    "expression": 'if (attribute(origin) == "saved", 1, 0)',
}


@pytest.mark.unit
def test_a_string_attribute_a_profile_ranks_by_is_no_embedding_field(tmp_path):
    """A profile that ranks by a string attribute read before its embedding
    — through a function, or in the first phase itself — still searches and
    scores the embedding; a text profile reading it has no embedding field."""
    query = [{"name": "query(q)", "type": "tensor<float>(d0[8])"}]
    path = _write_schema(
        tmp_path,
        {
            "name": "tiered",
            "document": _TIERED_FIELDS,
            "rank_profiles": [
                {
                    "name": "hybrid",
                    "inputs": query,
                    "functions": [_ORIGIN_TIER],
                    "first_phase": (
                        "origin_tier + closeness(field, embedding) + bm25(title)"
                    ),
                },
                {
                    "name": "dot",
                    "inputs": query,
                    "first_phase": (
                        'if (attribute(origin) == "saved", 1, 0) '
                        "+ sum(query(q) * attribute(embedding))"
                    ),
                },
                {
                    "name": "bm25",
                    "functions": [_ORIGIN_TIER],
                    "first_phase": "origin_tier + bm25(title)",
                },
            ],
        },
    )

    strategies = RankingStrategyExtractor().extract_from_schema(path)

    assert {
        name: (
            s.embedding_field,
            s.first_phase_embedding_field,
            s.nearestneighbor_field,
            s.input_fields,
        )
        for name, s in strategies.items()
    } == {
        "hybrid": ("embedding", "embedding", "embedding", {"q": "embedding"}),
        "dot": ("embedding", "embedding", "embedding", {"q": "embedding"}),
        "bm25": (None, None, None, {}),
    }


@pytest.mark.unit
def test_the_shipped_wiki_profiles_search_the_page_embedding():
    """Every shipped wiki profile ranks by the page's origin; the ones with a
    query tensor search and score the page embedding all the same."""
    strategies = RankingStrategyExtractor().extract_from_schema(
        _REPO_ROOT / "configs" / "schemas" / "wiki_pages_schema.json"
    )

    assert {
        name: (
            s.strategy_type,
            s.embedding_field,
            s.first_phase_embedding_field,
            s.nearestneighbor_field,
            s.input_fields,
        )
        for name, s in strategies.items()
    } == {
        "semantic_search": (
            SearchStrategyType.PURE_VISUAL,
            "embedding",
            "embedding",
            "embedding",
            {"q": "embedding"},
        ),
        "bm25": (SearchStrategyType.PURE_TEXT, None, None, None, {}),
        "hybrid": (
            SearchStrategyType.HYBRID,
            "embedding",
            "embedding",
            "embedding",
            {"q": "embedding"},
        ),
    }


def _float_schema(name: str) -> dict:
    return {
        "name": name,
        "document": {"fields": [{"name": "embedding", "type": "tensor<float>(v[8])"}]},
        "rank_profiles": [
            {
                "name": "float_float",
                "inputs": [{"name": "query(qt)", "type": "tensor<float>(v[8])"}],
                "first_phase": "closeness(field, embedding)",
            }
        ],
    }


@pytest.mark.unit
def test_the_strategies_file_is_rebuilt_when_a_schema_is_newer(tmp_path):
    import os

    from cogniverse_vespa.ranking_strategy_extractor import (
        ensure_ranking_strategies_file,
    )

    (tmp_path / "alpha_schema.json").write_text(json.dumps(_float_schema("alpha")))
    path = ensure_ranking_strategies_file(tmp_path)
    assert sorted(json.loads(path.read_text())) == ["alpha"]

    beta = tmp_path / "beta_schema.json"
    beta.write_text(json.dumps(_float_schema("beta")))
    stamp = path.stat().st_mtime + 5
    os.utime(beta, (stamp, stamp))

    assert ensure_ranking_strategies_file(tmp_path) == path
    assert sorted(json.loads(path.read_text())) == ["alpha", "beta"]


@pytest.mark.unit
def test_a_current_strategies_file_is_left_as_written(tmp_path):
    from cogniverse_vespa.ranking_strategy_extractor import (
        ensure_ranking_strategies_file,
    )

    (tmp_path / "alpha_schema.json").write_text(json.dumps(_float_schema("alpha")))
    path = ensure_ranking_strategies_file(tmp_path)
    written = path.stat().st_mtime_ns

    ensure_ranking_strategies_file(tmp_path)

    assert path.stat().st_mtime_ns == written


@pytest.mark.unit
def test_concurrent_rebuilds_never_expose_a_partial_file(tmp_path):
    import os
    import threading

    from cogniverse_vespa.ranking_strategy_extractor import (
        ensure_ranking_strategies_file,
    )

    for i in range(40):
        (tmp_path / f"s{i:02d}_schema.json").write_text(
            json.dumps(_float_schema(f"s{i:02d}"))
        )
    path = ensure_ranking_strategies_file(tmp_path)
    barrier = threading.Barrier(8)
    seen: list = []

    def rebuild_and_read() -> None:
        barrier.wait()
        for _ in range(5):
            later = path.stat().st_mtime + 5
            os.utime(tmp_path / "s00_schema.json", (later, later))
            ensure_ranking_strategies_file(tmp_path)
            seen.append(sorted(json.loads(path.read_text())))

    threads = [threading.Thread(target=rebuild_and_read) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert seen == [[f"s{i:02d}" for i in range(40)]] * 40
    assert sorted(p.name for p in tmp_path.glob("*.tmp")) == []


@pytest.mark.unit
def test_a_failed_rename_keeps_the_previous_file(tmp_path, monkeypatch):
    import os

    from cogniverse_vespa import ranking_strategy_extractor as extractor

    (tmp_path / "alpha_schema.json").write_text(json.dumps(_float_schema("alpha")))
    path = extractor.ensure_ranking_strategies_file(tmp_path)
    previous = path.read_text()
    beta = tmp_path / "beta_schema.json"
    beta.write_text(json.dumps(_float_schema("beta")))
    later = path.stat().st_mtime + 5
    os.utime(beta, (later, later))

    def refuse(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(extractor.os, "replace", refuse)
    with pytest.raises(OSError) as caught:
        extractor.ensure_ranking_strategies_file(tmp_path)

    assert caught.value.errno == 28
    assert path.read_text() == previous
    assert sorted(p.name for p in tmp_path.glob("*.tmp")) == []


def _budget_schema(name: str, budgets: dict) -> dict:
    """A schema with one rank profile per entry of ``budgets``, each declaring
    that time budget."""
    return {
        "name": name,
        "document": {"fields": [{"name": "embedding", "type": "tensor<float>(v[8])"}]},
        "rank_profiles": [
            {
                "name": ranking,
                "inputs": [{"name": "query(qt)", "type": "tensor<float>(v[8])"}],
                "first_phase": "closeness(field, embedding)",
                "timeout": budget_s,
            }
            for ranking, budget_s in budgets.items()
        ],
    }


def _write_budget_schema(folder: Path, name: str, budgets: dict) -> Path:
    path = folder / f"{name}_schema.json"
    path.write_text(json.dumps(_budget_schema(name, budgets)))
    return path


@pytest.mark.unit
@pytest.mark.parametrize(
    ("schema", "ranking", "budget_s"),
    [
        ("document_pplx_page_mv", "default", 2.0),
        ("document_text", "hybrid_float_bm25", 2.0),
        ("image_embeddinggemma2_sv", "default", 2.0),
        ("image_embeddinggemma2_sv", "phased", 5.0),
        ("video_embeddinggemma2_sv_chunk_30s", "default", 2.0),
        ("video_embeddinggemma2_sv_chunk_30s", "phased", 5.0),
        ("video_embeddinggemma2_sv_chunk_30s", "binary_binary", 2.0),
        ("audio_content", "acoustic_similarity", 2.0),
        ("audio_embeddinggemma2", "acoustic_similarity", 2.0),
    ],
)
def test_a_shipped_rank_profile_has_the_budget_its_schema_declares(
    schema, ranking, budget_s
):
    _assert_shipped_budget(schema, ranking, budget_s)


@pytest.mark.unit
@pytest.mark.colpali
@pytest.mark.parametrize(
    ("schema", "ranking", "budget_s"),
    [
        ("document_visual", "phased", 5.0),
        ("image_colpali_mv", "phased", 5.0),
        ("video_colpali_smol500_mv_frame", "default", 10.0),
        ("video_colpali_smol500_mv_frame", "phased", 10.0),
        ("video_colpali_smol500_mv_frame", "binary_binary", 2.0),
    ],
)
def test_a_colpali_rank_profile_has_the_budget_its_schema_declares(
    schema, ranking, budget_s
):
    _assert_shipped_budget(schema, ranking, budget_s)


def _assert_shipped_budget(schema: str, ranking: str, budget_s: float) -> None:
    from cogniverse_vespa.ranking_strategy_extractor import rank_profile_timeout_s

    budget = rank_profile_timeout_s(_REPO_ROOT / "configs" / "schemas", schema, ranking)

    assert (type(budget), budget) == (float, budget_s)


@pytest.mark.unit
def test_each_rank_profile_reads_its_own_budget_in_seconds(tmp_path):
    from cogniverse_vespa.ranking_strategy_extractor import rank_profile_timeout_s

    _write_budget_schema(tmp_path, "pages", {"quick": 0.25, "deep": 7})
    _write_budget_schema(tmp_path, "clips", {"quick": 1.5})

    budgets = {
        (schema, ranking): rank_profile_timeout_s(tmp_path, schema, ranking)
        for schema, ranking in (
            ("pages", "quick"),
            ("pages", "deep"),
            ("clips", "quick"),
        )
    }

    assert budgets == {
        ("pages", "quick"): 0.25,
        ("pages", "deep"): 7.0,
        ("clips", "quick"): 1.5,
    }
    assert [type(budget) for budget in budgets.values()] == [float, float, float]


@pytest.mark.unit
def test_an_edited_budget_is_the_one_read_next(tmp_path):
    import os

    from cogniverse_vespa.ranking_strategy_extractor import rank_profile_timeout_s

    path = _write_budget_schema(tmp_path, "pages", {"deep": 1.0})
    first = rank_profile_timeout_s(tmp_path, "pages", "deep")

    _write_budget_schema(tmp_path, "pages", {"deep": 4.0})
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    assert (first, rank_profile_timeout_s(tmp_path, "pages", "deep")) == (1.0, 4.0)


@pytest.mark.unit
def test_a_callers_changes_to_its_copy_of_the_strategies_reach_no_budget(tmp_path):
    from cogniverse_vespa.ranking_strategy_extractor import (
        extract_all_ranking_strategies,
        rank_profile_timeout_s,
    )

    _write_budget_schema(tmp_path, "pages", {"quick": 0.25, "deep": 7.0})
    _write_budget_schema(tmp_path, "clips", {"quick": 1.5})
    before = rank_profile_timeout_s(tmp_path, "pages", "deep")

    copy = extract_all_ranking_strategies(tmp_path)
    copy["pages"]["deep"].timeout = 0.001
    del copy["pages"]["quick"]
    del copy["clips"]

    assert (
        before,
        rank_profile_timeout_s(tmp_path, "pages", "deep"),
        rank_profile_timeout_s(tmp_path, "pages", "quick"),
        rank_profile_timeout_s(tmp_path, "clips", "quick"),
    ) == (7.0, 7.0, 0.25, 1.5)
    assert {
        schema: {name: info.timeout for name, info in rankings.items()}
        for schema, rankings in extract_all_ranking_strategies(tmp_path).items()
    } == {"pages": {"quick": 0.25, "deep": 7.0}, "clips": {"quick": 1.5}}


@pytest.mark.unit
def test_a_budget_of_a_schema_the_folder_lacks_is_refused(tmp_path):
    from cogniverse_vespa.ranking_strategy_extractor import (
        RankProfileNotDeclaredError,
        rank_profile_timeout_s,
    )

    _write_budget_schema(tmp_path, "pages", {"deep": 7.0})
    _write_budget_schema(tmp_path, "clips", {"quick": 1.5})

    with pytest.raises(RankProfileNotDeclaredError) as refused:
        rank_profile_timeout_s(tmp_path, "songs", "deep")

    assert str(refused.value) == (
        f"Schema 'songs' is not declared in {tmp_path}, so ranking 'deep' has no "
        "time budget. Declared schemas: ['clips', 'pages']"
    )


@pytest.mark.unit
def test_a_budget_of_a_ranking_the_schema_lacks_is_refused(tmp_path):
    from cogniverse_vespa.ranking_strategy_extractor import (
        RankProfileNotDeclaredError,
        rank_profile_timeout_s,
    )

    _write_budget_schema(tmp_path, "pages", {"quick": 0.25, "deep": 7.0})

    with pytest.raises(RankProfileNotDeclaredError) as refused:
        rank_profile_timeout_s(tmp_path, "pages", "phased")

    assert str(refused.value) == (
        "Schema 'pages' declares no rank profile 'phased', so it has no time "
        "budget. Declared rank profiles: ['quick', 'deep']"
    )


@pytest.mark.unit
@pytest.mark.parametrize("fault", ["unreadable schema file", "absent folder"])
def test_a_schema_that_cannot_be_read_has_no_budget(tmp_path, fault):
    from cogniverse_vespa.ranking_strategy_extractor import (
        RankProfileNotDeclaredError,
        rank_profile_timeout_s,
    )

    if fault == "unreadable schema file":
        folder, declared = tmp_path, ["clips"]
        (folder / "pages_schema.json").write_text('{"name": "pages", "rank_prof')
        _write_budget_schema(folder, "clips", {"quick": 1.5})
    else:
        folder, declared = tmp_path / "absent", []

    with pytest.raises(RankProfileNotDeclaredError) as refused:
        rank_profile_timeout_s(folder, "pages", "quick")

    assert str(refused.value) == (
        f"Schema 'pages' is not declared in {folder}, so ranking 'quick' has no "
        f"time budget. Declared schemas: {declared}"
    )


@pytest.mark.unit
def test_concurrent_reads_of_two_folders_each_get_their_own_budget(tmp_path):
    """Sixteen first reads released together, eight per folder; both folders
    declare the same schema and ranking with different budgets."""
    import threading

    from cogniverse_vespa.ranking_strategy_extractor import rank_profile_timeout_s

    declared = {}
    for name, budget_s in (("one", 1.5), ("two", 6.0)):
        folder = tmp_path / name
        folder.mkdir()
        _write_budget_schema(folder, "pages", {"deep": budget_s})
        declared[folder] = budget_s
    barrier = threading.Barrier(16)
    read: list = []
    lock = threading.Lock()

    def read_budget(folder: Path) -> None:
        barrier.wait(timeout=30)
        budget = rank_profile_timeout_s(folder, "pages", "deep")
        with lock:
            read.append((folder, budget))

    threads = [
        threading.Thread(target=read_budget, args=(folder,))
        for folder in declared
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert sorted(read) == sorted(
        (folder, budget_s) for folder, budget_s in declared.items() for _ in range(8)
    )
