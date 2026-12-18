"""
Integration test: Code search via Vespa with LateOn-Code-edge.

Parses real Cogniverse source code with tree-sitter, encodes with
LateOn-Code-edge (48-dim ColBERT), deploys code_lateon_mv schema to Vespa,
feeds documents, searches, and verifies semantic results.
"""

import logging
from pathlib import Path

import pytest

from cogniverse_runtime.ingestion.strategies import CodeSegmentationStrategy

pytestmark = pytest.mark.integration

logger = logging.getLogger(__name__)


class TestCodeSegmentationRoundTrip:
    """Test the segmentation → metadata round-trip without Vespa.

    Exercises CodeSegmentationStrategy on real Cogniverse source files
    and validates the output structure matches what the ingestion pipeline
    and ProcessingStrategySet expect.
    """

    @pytest.fixture
    def strategy(self):
        return CodeSegmentationStrategy(languages=["python"])

    @pytest.fixture
    def cogniverse_source_dir(self):
        """Path to real Cogniverse agent source files."""
        p = (
            Path(__file__).resolve().parents[3]
            / "libs"
            / "agents"
            / "cogniverse_agents"
        )
        if not p.exists():
            pytest.skip(f"Source directory not found: {p}")
        return p

    def test_parse_real_agent_files(self, strategy, cogniverse_source_dir):
        """Parse real agent source files and validate segment structure."""
        agent_files = sorted(cogniverse_source_dir.glob("*.py"))
        assert len(agent_files) > 0, "No .py files found in cogniverse_agents"

        all_segments = []
        for f in agent_files[:5]:
            segments = strategy.parse_file(f)
            all_segments.extend(segments)

        assert len(all_segments) > 0, "No segments extracted from agent files"

        for seg in all_segments:
            assert "content" in seg
            assert "metadata" in seg
            meta = seg["metadata"]
            assert "file" in meta
            assert "type" in meta
            assert meta["type"] in ("function", "class", "variable", "module")
            assert "name" in meta
            assert "signature" in meta
            assert "line_start" in meta
            assert "line_end" in meta
            assert "language" in meta
            assert meta["language"] == "python"

    def test_parses_deep_research_agent(self, strategy):
        """Parse DeepResearchAgent and verify known classes/functions exist."""
        agent_path = (
            Path(__file__).resolve().parents[3]
            / "libs"
            / "agents"
            / "cogniverse_agents"
            / "deep_research_agent.py"
        )
        if not agent_path.exists():
            pytest.skip(f"File not found: {agent_path}")

        segments = strategy.parse_file(agent_path)
        names = [s["metadata"]["name"] for s in segments]

        assert "DeepResearchAgent" in names
        assert "DeepResearchInput" in names
        assert "DeepResearchOutput" in names
        assert "_process_impl" in names

    def test_parses_coding_agent(self, strategy):
        """Parse CodingAgent and verify known classes/functions exist."""
        agent_path = (
            Path(__file__).resolve().parents[3]
            / "libs"
            / "agents"
            / "cogniverse_agents"
            / "coding_agent.py"
        )
        if not agent_path.exists():
            pytest.skip(f"File not found: {agent_path}")

        segments = strategy.parse_file(agent_path)
        names = [s["metadata"]["name"] for s in segments]

        assert "CodingAgent" in names
        assert "CodingInput" in names
        assert "CodingOutput" in names
        assert "_process_impl" in names

    def test_segment_content_matches_source(self, strategy, cogniverse_source_dir):
        """Verify segment content actually contains the function body."""
        search_agent = cogniverse_source_dir / "search_agent.py"
        if not search_agent.exists():
            pytest.skip("search_agent.py not found")

        segments = strategy.parse_file(search_agent)
        class_segs = [s for s in segments if s["metadata"]["type"] == "class"]
        assert len(class_segs) > 0, "No class segments found in search_agent.py"

        for seg in class_segs:
            assert "class " in seg["content"]

    def test_code_file_list_matches_processing_set_format(self, strategy):
        """Verify parse_file output can be transformed to ProcessingStrategySet format."""
        agent_path = (
            Path(__file__).resolve().parents[3]
            / "libs"
            / "agents"
            / "cogniverse_agents"
            / "coding_agent.py"
        )
        if not agent_path.exists():
            pytest.skip(f"File not found: {agent_path}")

        segments = strategy.parse_file(agent_path)

        code_file_list = []
        for seg in segments:
            code_file_list.append(
                {
                    "document_id": f"{agent_path.stem}_{seg['metadata']['name']}_{seg['metadata']['line_start']}",
                    "path": str(agent_path),
                    "filename": agent_path.name,
                    "document_type": agent_path.suffix.lstrip("."),
                    "extracted_text": seg["content"],
                    "text_length": len(seg["content"]),
                    "chunk_type": seg["metadata"]["type"],
                    "chunk_name": seg["metadata"]["name"],
                    "signature": seg["metadata"]["signature"],
                    "line_start": seg["metadata"]["line_start"],
                    "line_end": seg["metadata"]["line_end"],
                    "language": seg["metadata"].get("language", "unknown"),
                }
            )

        assert len(code_file_list) > 0
        for item in code_file_list:
            assert item["extracted_text"]
            assert item["document_id"]
            assert item["language"] == "python"


class TestCodeSearchVespaEndToEnd:
    """End-to-end: parse code → encode with LateOn-Code-edge → deploy code schema → feed → search → verify.

    Spins up its own Vespa Docker container, deploys the code_lateon_mv schema
    (48-dim, native LateOn-Code-edge dimensions), feeds real code segments,
    and verifies semantic search returns relevant results.
    """

    @pytest.fixture(scope="class")
    def colbert_model(self, served_code_colbert):
        """Use the pinned code encoder served by the module's CPU sidecar."""
        return served_code_colbert

    @pytest.fixture
    def strategy(self):
        return CodeSegmentationStrategy(languages=["python"])

    def test_lateon_code_encodes_source(self, strategy, colbert_model):
        """LateOn-Code-edge produces 48-dim multi-vector embeddings for code."""
        import numpy as np

        agent_path = (
            Path(__file__).resolve().parents[3]
            / "libs"
            / "agents"
            / "cogniverse_agents"
            / "coding_agent.py"
        )
        if not agent_path.exists():
            pytest.skip(f"File not found: {agent_path}")

        segments = strategy.parse_file(agent_path)
        assert len(segments) > 0

        texts = [seg["content"][:8192] for seg in segments[:3]]
        embeddings = colbert_model.encode(texts, is_query=False)

        for emb in embeddings:
            emb_np = np.array(emb)
            assert emb_np.ndim == 2, f"Expected 2D, got shape {emb_np.shape}"
            assert emb_np.shape[1] == 48, f"Expected 48-dim, got {emb_np.shape[1]}"
            assert emb_np.shape[0] > 0, "Zero tokens in embedding"

        logger.info(
            f"Encoded {len(texts)} code segments, token counts: "
            f"{[np.array(e).shape[0] for e in embeddings]}"
        )

    def test_lateon_code_query_encoding(self, colbert_model):
        """LateOn-Code-edge encodes queries with is_query=True."""
        import numpy as np

        query = "agent base class with process method"
        query_emb = colbert_model.encode([query], is_query=True)[0]
        query_np = np.array(query_emb)

        assert query_np.ndim == 2
        assert query_np.shape[1] == 48
        assert query_np.shape[0] > 0

        logger.info(f"Query '{query}' encoded to shape {query_np.shape}")

    def test_code_search_vespa_round_trip(
        self, vespa_with_schema, strategy, colbert_model
    ):
        """Full round-trip: parse → encode with LateOn-Code-edge → feed the
        tenant's code_lateon_mv schema → search through SearchService with
        the code_lateon_mv profile → verify.

        SearchService is what the coding agent's code search (the agent
        dispatcher's ``_code_search``) and POST /search/ run; its query
        encoder is the profile's served LateOn-Code-edge.
        """
        import numpy as np
        import requests

        from cogniverse_agents.search.service import SearchService
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_foundation.config.utils import get_config
        from tests.utils.async_polling import wait_for_vespa_indexing
        from tests.utils.vespa_test_helpers import schema_full_name

        tenant_id = "test_tenant"
        base_url = vespa_with_schema["base_url"]
        manager = vespa_with_schema["manager"]
        config_manager = manager.config_manager
        backend = manager.get_backend_via_registry(
            tenant_id=tenant_id, config_manager=config_manager
        )
        schema_name = backend.schema_registry.deploy_schema(
            tenant_id=tenant_id, base_schema_name="code_lateon_mv", force=True
        )
        assert schema_name == schema_full_name("code_lateon_mv", tenant_id)

        # 1. Parse real agent files
        repo_root = Path(__file__).resolve().parents[3]
        agent_dir = repo_root / "libs" / "agents" / "cogniverse_agents"
        # Five segments from each file, so the deep-research query has to
        # rank one file's code above the other's.
        segments_to_ingest = []
        for name in ("deep_research_agent.py", "coding_agent.py"):
            segments_to_ingest.extend(strategy.parse_file(agent_dir / name)[:5])
        assert sorted({seg["metadata"]["file"] for seg in segments_to_ingest}) == [
            str(agent_dir / "coding_agent.py"),
            str(agent_dir / "deep_research_agent.py"),
        ]
        assert len(segments_to_ingest) == 10

        # 2. Encode with LateOn-Code-edge (native 48-dim)
        texts = [seg["content"][:8192] for seg in segments_to_ingest]
        doc_embeddings = colbert_model.encode(texts, is_query=False)

        # 3. Feed the tenant's code schema
        for idx, (seg, emb) in enumerate(zip(segments_to_ingest, doc_embeddings)):
            emb_np = np.array(emb, dtype=np.float32)[:2048]
            assert emb_np.shape[1] == 48
            binary = np.packbits(
                np.where(emb_np > 0, 1, 0).astype(np.uint8), axis=1
            ).astype(np.int8)
            meta = seg["metadata"]
            resp = requests.post(
                f"{base_url}/document/v1/{schema_name}/{schema_name}/docid/seg_{idx}",
                json={
                    "fields": {
                        "code_id": f"seg_{idx}",
                        "file_path": meta.get("file", ""),
                        "chunk_name": meta.get("name", ""),
                        "chunk_type": meta.get("type", ""),
                        "language": meta.get("language", "python"),
                        "signature": meta.get("signature", ""),
                        "line_start": meta.get("line_start", 0),
                        "line_end": meta.get("line_end", 0),
                        "source_code": seg["content"][:4096],
                        "embedding": {
                            str(i): row.tolist() for i, row in enumerate(emb_np)
                        },
                        "embedding_binary": {
                            str(i): row.tolist() for i, row in enumerate(binary)
                        },
                    }
                },
                timeout=10,
            )
            assert resp.status_code == 200, (
                f"Feed failed for seg_{idx}: {resp.status_code} - {resp.text}"
            )
        wait_for_vespa_indexing(delay=3)

        # 4. Search through the application's search service
        system = config_manager.get_system_config()
        system.inference_service_urls = {
            **system.inference_service_urls,
            "code_colbert_pylate": colbert_model.endpoint_url,
        }
        config_manager.set_system_config(system)
        service = SearchService(
            config=get_config(tenant_id=tenant_id, config_manager=config_manager),
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        )
        query = "deep research agent with iterative evidence gathering"
        hits = service.search(
            query=query,
            profile="code_lateon_mv",
            tenant_id=tenant_id,
            top_k=5,
            ranking_strategy="float_float",
        )

        for hit in hits:
            logger.info(
                f"  score={hit.score:.4f} name={hit.document.metadata['chunk_name']} "
                f"file={hit.document.metadata['file_path']}"
            )

        # 5. Verify: top result is a deep_research_agent.py segment about
        # research/evidence; every hit is an ingested segment, best first.
        ingested = {
            f"seg_{idx}": seg["metadata"].get("file", "")
            for idx, seg in enumerate(segments_to_ingest)
        }
        hit_ids = [hit.document.id for hit in hits]
        assert len(hit_ids) == 5
        assert len(set(hit_ids)) == 5
        assert set(hit_ids) <= set(ingested), hit_ids
        assert [hit.document.metadata["file_path"] for hit in hits] == [
            ingested[doc_id] for doc_id in hit_ids
        ]
        scores = [hit.score for hit in hits]
        assert scores == sorted(scores, reverse=True)

        top_meta = hits[0].document.metadata
        assert top_meta["file_path"] == str(agent_dir / "deep_research_agent.py"), (
            f"Top result should be from deep_research_agent.py, got "
            f"{top_meta['file_path']!r} name={top_meta['chunk_name']!r}. "
            f"All hits: {[(h.document.metadata['chunk_name'], h.document.id) for h in hits]}"
        )
        top_content = top_meta["source_code"].lower()
        assert "research" in top_content or "evidence" in top_content, (
            f"Top result content should mention 'research' or 'evidence', "
            f"got: {top_meta['source_code'][:200]!r}"
        )

        # Named no strategy, the search runs the profile's default: the code
        # schema has no `default` or `hybrid` rank profile, so its first,
        # float_float — the same ranking as asking for it by name.
        auto = service.search(
            query=query, profile="code_lateon_mv", tenant_id=tenant_id, top_k=5
        )
        assert [(hit.document.id, hit.score) for hit in auto] == [
            (hit.document.id, hit.score) for hit in hits
        ]
