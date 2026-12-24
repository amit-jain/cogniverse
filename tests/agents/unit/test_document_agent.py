"""
Unit tests for Document Agent

Tests dual-strategy document search over page images and text embeddings.
"""

import asyncio
import copy
import threading
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest

from cogniverse_agents.document_agent import (
    DocumentAgent,
    DocumentAgentDeps,
    DocumentResult,
)
from cogniverse_agents.search.vespa_query import (
    HTTP_TIMEOUT_MARGIN_S,
)
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.utils import RankingUnavailableError
from cogniverse_sdk.document import ContentType, Document, SearchResult
from cogniverse_vespa.search_backend import EMBEDDING_CLOSENESS_FEATURE
from tests.fixtures.shipped_config import shipped_profiles_config
from tests.utils.vespa_test_helpers import schemas_with_budgets

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _memory_config_manager():
    """The ConfigManager the runtime binds into this agent, over an in-memory store."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _grouped_response(*hits: dict) -> dict:
    """Vespa's answer to a document-grouped query: one group per document,
    each carrying its best hit, in the shape real Vespa returns."""
    groups = [
        {
            "id": f"group:string:{hit['fields']['document_id']}",
            "relevance": 1.0,
            "value": hit["fields"]["document_id"],
            "fields": {"count()": 1},
            "children": [
                {
                    "id": "hitlist:hits",
                    "relevance": 1.0,
                    "label": "hits",
                    "children": [hit],
                }
            ],
        }
        for hit in hits
    ]
    group_root = {"id": "group:root:0", "relevance": 1.0, "continuation": {"this": ""}}
    if groups:
        group_root["children"] = [
            {
                "id": "grouplist:document_id",
                "relevance": 1.0,
                "label": "document_id",
                "children": groups,
            }
        ]
    return {
        "root": {
            "id": "toplevel",
            "relevance": 1.0,
            "fields": {"totalCount": len(hits)},
            "children": [group_root],
        }
    }


class TestDocumentAgent:
    """Unit tests for DocumentAgent"""

    VISUAL_PROFILE = "document_pplx_page_mv"
    VISUAL_SCHEMA = "document_pplx_page_mv"
    DIMENSIONS = 1024
    # What the visual profile's default ranking is, reads and may take.
    DEFAULT_RANKING = ("default", ["input.query(qtb)"], "2.0s", 7.0)

    def setup_method(self):
        """Set up test fixtures"""
        self.agent = DocumentAgent(
            deps=DocumentAgentDeps(
                text_profile="document_text_semantic",
                visual_profile=self.VISUAL_PROFILE,
                tenant_id="test_tenant",
                vespa_endpoint="http://localhost:8080",
                deployed_document_schemas=("document_text", self.VISUAL_SCHEMA),
                encoder_config=shipped_profiles_config(),
                schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            ),
            port=8007,
        )
        self.agent.bind_config_manager(_memory_config_manager())

    def test_initialization(self):
        """Test agent initialization"""
        assert self.agent is not None
        assert self.agent._query_encoder is None  # Lazy loaded
        assert self.agent._vespa_endpoint == "http://localhost:8080"

    def test_agent_carries_no_separate_visual_model_name(self):
        """The visual model is the visual profile's embedding_model, resolved
        through QueryEncoderFactory; neither the deps nor the agent carry a
        second model name that could disagree with it."""
        assert "colpali_model" not in DocumentAgentDeps.model_fields
        assert [
            name
            for name in ("colpali_model", "colpali_processor")
            if hasattr(DocumentAgent, name)
        ] == []

    def test_select_strategy_visual(self):
        """Test strategy selection for visual queries"""
        queries = [
            "show me diagrams about neural networks",
            "find charts comparing performance",
            "what does the table show",
        ]
        for query in queries:
            strategy = self.agent._select_strategy(query)
            assert strategy == "visual", (
                f"Expected visual for '{query}', got {strategy}"
            )

    def test_select_strategy_text(self):
        """Test strategy selection for text queries"""
        queries = [
            "explain the concept of machine learning",
            "list all definitions in the document",
            "who is the author of this paper",
        ]
        for query in queries:
            strategy = self.agent._select_strategy(query)
            assert strategy == "text", f"Expected text for '{query}', got {strategy}"

    def test_select_strategy_hybrid(self):
        """Test strategy selection defaults to hybrid for uncertain queries"""
        query = "machine learning applications"
        strategy = self.agent._select_strategy(query)
        assert strategy == "hybrid"

    @pytest.mark.asyncio
    @patch.object(DocumentAgent, "query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_visual(self, mock_post, mock_query_encoder):
        """Test visual search strategy.

        End-to-end retrieval against real Vespa is covered by
        test_document_agent_visual_search_vespa.py; this unit guards the query
        contract the visual profile's schema declares (its default ranking,
        the mapped query tensors that reads, the tenant-scoped schema) and the
        document_path parse.
        """
        mock_encoder = MagicMock()
        mock_encoder.encode.return_value = np.zeros(
            (2, self.DIMENSIONS), dtype=np.float32
        )
        mock_query_encoder.return_value = mock_encoder

        # Mock Vespa response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _grouped_response(
            {
                "id": f"id:t:{self.VISUAL_SCHEMA}_t::c_doc_001_p1",
                "relevance": 0.95,
                "fields": {
                    "document_id": "doc_001",
                    "document_path": "s3://example/doc1.pdf",
                    "document_title": "Machine Learning Basics",
                    "page_number": 1,
                    "page_count": 10,
                    "document_type": "pdf",
                },
            }
        )
        mock_post.return_value = mock_response

        # Execute visual search
        results = await self.agent._search_visual("neural networks diagram", limit=20)

        # Verify results
        assert len(results) == 1
        assert results[0].document_id == "doc_001"
        assert results[0].document_url == "s3://example/doc1.pdf"
        assert results[0].title == "Machine Learning Basics"
        assert results[0].page_number == 1
        assert results[0].strategy_used == "visual"
        assert results[0].relevance_score == 0.95

        # The query ranks with the profile's default ranking and sends the
        # query tensors that ranking reads, one entry per token.
        ranking, inputs, timeout, http_wait = self.DEFAULT_RANKING
        mock_post.assert_called_once()
        sent = mock_post.call_args.kwargs["json"]
        assert sent["ranking.profile"] == ranking
        assert sorted(k for k in sent if k.startswith("input.query")) == inputs
        assert [sorted(sent[name]) for name in inputs] == [["0", "1"]] * len(inputs)
        assert {
            type(value)
            for name in inputs
            for row in sent[name].values()
            for value in row
        } <= {int, float}
        assert all(
            len(row) == self.DIMENSIONS
            for row in sent.get("input.query(qt)", {}).values()
        )
        # qtb is the packed binary form: one byte per eight dimensions.
        assert {k: len(v) for k, v in sent["input.query(qtb)"].items()} == {
            "0": self.DIMENSIONS // 8,
            "1": self.DIMENSIONS // 8,
        }
        # One group per document, carrying its best page, for the top 20.
        assert sent["yql"] == (
            f"select * from {self.VISUAL_SCHEMA}_test_tenant_test_tenant where true | "
            "all(group(document_id) max(20) "
            "order(-max(relevance()), max(document_id)) "
            "each(output(count()) max(1) each(output(summary()))))"
        )
        assert (sent["hits"], sent["grouping.globalMaxGroups"]) == (0, 40)
        # The shipped budget of that ranking, and the HTTP wait it bounds.
        assert (sent["timeout"], mock_post.call_args.kwargs["timeout"]) == (
            timeout,
            http_wait,
        )

    def _default_ranking(self, profile: str, ranking: str) -> None:
        config = copy.deepcopy(shipped_profiles_config())
        config["backend"]["profiles"][profile]["default_ranking"] = ranking
        self.agent._encoder_config = config

    def _distinct_budgets(self, tmp_path) -> dict:
        """Give every ranking of both document schemas a budget no other
        holds, and the agent the folder declaring them."""
        loader = FilesystemSchemaLoader(Path("configs/schemas"))
        budgets = {
            schema: {
                profile["name"]: first + n / 4
                for n, profile in enumerate(loader.load_schema(schema)["rank_profiles"])
            }
            for schema, first in ((self.VISUAL_SCHEMA, 3.0), ("document_text", 6.0))
        }
        self.agent.schema_loader = FilesystemSchemaLoader(
            schemas_with_budgets(tmp_path, budgets)
        )
        return budgets

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("ranking", "inputs"),
        [
            ("binary_binary", ["input.query(qtb)"]),
            ("float_binary", ["input.query(qt)"]),
            ("bm25_only", []),
        ],
    )
    @patch.object(DocumentAgent, "query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_visual_ranks_with_the_visual_profiles_default(
        self, mock_post, mock_query_encoder, ranking, inputs, tmp_path
    ):
        self._default_ranking(self.VISUAL_PROFILE, ranking)
        budget_s = self._distinct_budgets(tmp_path)[self.VISUAL_SCHEMA][ranking]
        mock_query_encoder.return_value = MagicMock(
            encode=MagicMock(
                return_value=np.ones((2, self.DIMENSIONS), dtype=np.float32)
            )
        )
        mock_post.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value=_grouped_response())
        )

        await self.agent._search_visual("q", limit=5)

        sent = mock_post.call_args.kwargs["json"]
        assert sent["ranking.profile"] == ranking
        assert sorted(k for k in sent if k.startswith("input.query")) == inputs
        assert (sent["timeout"], mock_post.call_args.kwargs["timeout"]) == (
            f"{budget_s}s",
            budget_s + HTTP_TIMEOUT_MARGIN_S,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("ranking", "inputs"),
        [
            ("bm25_only", []),
            ("hybrid_float_bm25", ["input.query(qt)"]),
            ("hybrid_binary_bm25", ["input.query(qtb)"]),
        ],
    )
    @patch.object(DocumentAgent, "text_query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_text_ranks_with_the_text_profiles_default(
        self, mock_post, mock_text_encoder, ranking, inputs, tmp_path
    ):
        self._default_ranking("document_text_semantic", ranking)
        budget_s = self._distinct_budgets(tmp_path)["document_text"][ranking]
        mock_text_encoder.return_value = MagicMock(
            encode=MagicMock(return_value=np.ones((2, 128), dtype=np.float32))
        )
        mock_post.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value=_grouped_response())
        )

        await self.agent._search_text("q", limit=5)

        sent = mock_post.call_args.kwargs["json"]
        assert sent["ranking.profile"] == ranking
        assert sorted(k for k in sent if k.startswith("input.query")) == inputs
        assert (sent["timeout"], mock_post.call_args.kwargs["timeout"]) == (
            f"{budget_s}s",
            budget_s + HTTP_TIMEOUT_MARGIN_S,
        )

    @pytest.mark.asyncio
    @patch.object(DocumentAgent, "text_query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_text_refuses_a_default_the_schema_lacks(
        self, mock_post, mock_text_encoder
    ):
        self._default_ranking("document_text_semantic", "acoustic_similarity")
        mock_text_encoder.return_value = MagicMock(
            encode=MagicMock(return_value=np.ones((2, 128), dtype=np.float32))
        )

        with pytest.raises(RankingUnavailableError) as refused:
            await self.agent._search_text("q", limit=5)

        assert str(refused.value) == (
            "default_ranking 'acoustic_similarity' of profile "
            "'document_text_semantic' is not one of its strategies. Available "
            "strategies: ['default', 'bm25_only', 'float_float', 'binary_binary', "
            "'float_binary', 'phased', 'hybrid_float_bm25', 'hybrid_binary_bm25']"
        )
        mock_post.assert_not_called()

    async def _sent_tensors(self, mock_post, mock_query_encoder, embedding) -> dict:
        """The query tensors a page search sends for ``embedding`` over the
        ranking that reads the float one and the ranking that reads the bits."""
        mock_query_encoder.return_value = MagicMock(
            encode=MagicMock(return_value=embedding)
        )
        mock_post.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value=_grouped_response())
        )
        sent = {}
        for ranking in ("float_binary", "binary_binary"):
            self._default_ranking(self.VISUAL_PROFILE, ranking)
            await self.agent._search_visual("q", limit=5)
            query = mock_post.call_args.kwargs["json"]
            sent |= {k: v for k, v in query.items() if k.startswith("input.query")}
        return sent

    @pytest.mark.asyncio
    @patch.object(DocumentAgent, "query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_visual_flat_qt_for_single_vector(
        self, mock_post, mock_query_encoder
    ):
        """A (dim,) query embedding must serialize as a flat list, not a
        dict of scalars keyed by element index."""
        emb = np.full(self.DIMENSIONS, -1.0, dtype=np.float32)
        emb[0] = 1.0

        sent = await self._sent_tensors(mock_post, mock_query_encoder, emb)

        assert sorted(sent) == ["input.query(qt)", "input.query(qtb)"]
        assert sent["input.query(qt)"] == [1.0] + [-1.0] * (self.DIMENSIONS - 1)
        # Packed binary of [1, 0, ..., 0]: first byte 0b10000000 as int8.
        assert sent["input.query(qtb)"] == [-128] + [0] * (self.DIMENSIONS // 8 - 1)

    @pytest.mark.asyncio
    @patch.object(DocumentAgent, "query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_visual_dict_qt_for_multivector(
        self, mock_post, mock_query_encoder
    ):
        """A (N, dim) query embedding serializes as {token_index: vector} with
        one packed-binary row per token."""
        dim, packed = self.DIMENSIONS, self.DIMENSIONS // 8
        emb = np.zeros((2, dim), dtype=np.float32)
        emb[0, 0] = 1.0
        emb[1, 8] = 1.0

        sent = await self._sent_tensors(mock_post, mock_query_encoder, emb)

        assert sorted(sent) == ["input.query(qt)", "input.query(qtb)"]
        assert sent["input.query(qt)"] == {
            "0": [1.0] + [0.0] * (dim - 1),
            "1": [0.0] * 8 + [1.0] + [0.0] * (dim - 9),
        }
        assert sent["input.query(qtb)"] == {
            "0": [-128] + [0] * (packed - 1),
            "1": [0, -128] + [0] * (packed - 2),
        }

    @pytest.mark.asyncio
    @patch.object(DocumentAgent, "text_query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_text_flat_qt_for_single_vector(self, mock_post, mock_encoder):
        """A (dim,) text query embedding must serialize as a flat list."""
        emb = np.full(128, 0.5, dtype=np.float32)
        emb[3] = -0.5
        enc = MagicMock()
        enc.encode.return_value = emb
        mock_encoder.return_value = enc

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _grouped_response()
        mock_post.return_value = mock_response

        await self.agent._search_text("q", limit=5)

        sent = mock_post.call_args.kwargs["json"]
        expected = [0.5] * 128
        expected[3] = -0.5
        assert sent["input.query(qt)"] == expected

    @pytest.mark.asyncio
    @patch.object(DocumentAgent, "text_query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_text(self, mock_post, mock_encoder):
        """Test text search strategy.

        End-to-end retrieval against real Vespa is covered by
        test_document_agent_text_search_vespa.py; this unit guards the query
        contract the document_text schema declares (profile, input name,
        tenant-scoped schema) and the document_path parse.
        """
        # ColBERT query encoder → 2 per-token 128-d vectors.
        enc = MagicMock()
        enc.encode.return_value = np.zeros((2, 128), dtype=np.float32)
        mock_encoder.return_value = enc

        # Mock Vespa response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _grouped_response(
            {
                "id": "id:t:document_text_t::c_doc_002_w0000",
                "relevance": 0.88,
                "fields": {
                    "document_id": "doc_002",
                    "document_path": "s3://example/doc2.pdf",
                    "document_title": "Deep Learning Theory",
                    "page_count": 25,
                    "document_type": "pdf",
                    "full_text": "Deep learning is a subset of machine learning...",
                },
            }
        )
        mock_post.return_value = mock_response

        # Execute text search
        results = await self.agent._search_text("definition of deep learning", limit=20)

        # Verify results
        assert len(results) == 1
        assert results[0].document_id == "doc_002"
        assert results[0].document_url == "s3://example/doc2.pdf"
        assert results[0].title == "Deep Learning Theory"
        assert results[0].strategy_used == "text"
        assert results[0].relevance_score == 0.88
        assert "Deep learning" in results[0].content_preview

        # The query must match the document_text schema's declared contract:
        # the hybrid_float_bm25 profile, the query(qt) mapped tensor input, and
        # the tenant-scoped schema name.
        sent = mock_post.call_args.kwargs["json"]
        assert sent["ranking.profile"] == "hybrid_float_bm25"
        assert "input.query(qt)" in sent
        assert isinstance(sent["input.query(qt)"], dict)
        assert "document_text_" in sent["yql"]
        # One group per document, carrying its best window, for the top 20.
        assert sent["yql"] == (
            "select * from document_text_test_tenant_test_tenant where userQuery() | "
            "all(group(document_id) max(20) "
            "order(-max(relevance()), max(document_id)) "
            "each(output(count()) max(1) each(output(summary()))))"
        )
        assert (sent["hits"], sent["grouping.globalMaxGroups"]) == (0, 40)
        assert "hybrid_bm25_semantic" not in str(mock_post.call_args)
        # The shipped budget of document_text's hybrid_float_bm25 ranking, and
        # the HTTP wait it bounds.
        assert (sent["timeout"], mock_post.call_args.kwargs["timeout"]) == (
            "2.0s",
            7.0,
        )

    @pytest.mark.asyncio
    @patch.object(DocumentAgent, "text_query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_text_raises_when_grouping_is_missing(
        self, mock_post, mock_encoder
    ):
        """A 200 whose body lost its grouping is a broken answer, never an
        empty result."""
        from vespa.exceptions import VespaError

        enc = MagicMock()
        enc.encode.return_value = np.zeros((2, 128), dtype=np.float32)
        mock_encoder.return_value = enc
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "root": {"id": "toplevel", "fields": {"totalCount": 3}, "children": []}
        }
        mock_post.return_value = mock_response

        with pytest.raises(VespaError) as excinfo:
            await self.agent._search_text("q", limit=5)

        assert str(excinfo.value) == (
            "[document_agent:test_tenant] Vespa response has no grouping root"
        )

    @pytest.mark.asyncio
    async def test_search_hybrid(self):
        """Test hybrid search combines both strategies"""
        # Mock both search methods
        visual_result = DocumentResult(
            document_id="doc_001",
            document_url="http://example.com/doc1.pdf",
            title="Doc 1",
            relevance_score=0.9,
            strategy_used="visual",
        )
        text_result = DocumentResult(
            document_id="doc_002",
            document_url="http://example.com/doc2.pdf",
            title="Doc 2",
            relevance_score=0.8,
            strategy_used="text",
        )

        with patch.object(self.agent, "_search_visual", return_value=[visual_result]):
            with patch.object(self.agent, "_search_text", return_value=[text_result]):
                results = await self.agent._search_hybrid("test query", limit=20)

                # Verify both strategies were called
                assert len(results) == 2
                # Results should be marked as hybrid
                for result in results:
                    assert result.strategy_used == "hybrid"

    def test_fuse_results(self):
        """A document takes the better of its two ranks; on the same rank the
        text search's document comes first."""

        def found(doc_id, **fields):
            return DocumentResult(
                document_id=doc_id,
                document_url=f"url/{doc_id}",
                title=doc_id,
                relevance_score=0.5,
                **fields,
            )

        visual_results = [found("doc_001", page_number=4), found("doc_002")]
        text_results = [
            found(
                "doc_002",
                content_preview="window",
                metadata={"full_text": "w"},
                similarity={
                    "model": "text-model",
                    "measure": "closeness(field,embedding)",
                    "value": 0.61,
                },
            ),
            found("doc_003"),
        ]

        fused = self.agent._fuse_results(visual_results, text_results, limit=10, k=60)

        assert [(r.document_id, r.relevance_score) for r in fused] == [
            ("doc_002", 1 / 61),
            ("doc_001", 1 / 61),
            ("doc_003", 1 / 62),
        ]
        assert [(r.page_number, r.content_preview, r.metadata) for r in fused[:2]] == [
            (None, "window", {"full_text": "w"}),
            (4, "", {}),
        ]
        assert [r.similarity for r in fused] == [
            {
                "model": "text-model",
                "measure": "closeness(field,embedding)",
                "value": 0.61,
            },
            None,
            None,
        ]

    def test_a_document_both_searches_hold_gets_no_credit_twice(self):
        """Pages index PDFs only. A note the text search ranks first stays
        above the PDFs that the page search and the text search both return."""

        def found(doc_id):
            return DocumentResult(
                document_id=doc_id,
                document_url=f"url/{doc_id}",
                title=doc_id,
                relevance_score=0.5,
            )

        visual_results = [found("pdf_a"), found("pdf_b")]
        text_results = [found("note"), found("pdf_a"), found("note_2"), found("pdf_b")]

        fused = self.agent._fuse_results(visual_results, text_results, limit=3, k=60)

        assert [(r.document_id, r.relevance_score) for r in fused] == [
            ("note", 1 / 61),
            ("pdf_a", 1 / 61),
            ("pdf_b", 1 / 62),
        ]

    @pytest.mark.asyncio
    async def test_search_documents_auto_strategy(self):
        """Test auto-strategy selection in search_documents"""
        with patch.object(self.agent, "_select_strategy", return_value="visual"):
            with patch.object(
                self.agent, "_search_visual", return_value=[]
            ) as mock_visual:
                await self.agent.search_documents(
                    "diagram of neural network", strategy="auto"
                )
                mock_visual.assert_called_once()

    @pytest.mark.asyncio
    async def test_dspy_to_a2a_output(self):
        """Test DSPy output to A2A format conversion"""
        results = [
            DocumentResult(
                document_id="doc_001",
                document_url="http://example.com/doc1.pdf",
                title="Test Document",
                page_number=1,
                page_count=10,
                document_type="pdf",
                content_preview="Preview text",
                relevance_score=0.95,
                strategy_used="hybrid",
            )
        ]

        a2a_output = self.agent._dspy_to_a2a_output({"results": results, "count": 1})

        # Verify format
        assert a2a_output["status"] == "success"
        assert a2a_output["result_type"] == "document_search_results"
        assert a2a_output["count"] == 1
        assert len(a2a_output["results"]) == 1
        assert a2a_output["results"][0]["document_id"] == "doc_001"
        assert a2a_output["results"][0]["strategy_used"] == "hybrid"

    def test_get_agent_skills(self):
        """Test agent skills definition"""
        skills = self.agent._get_agent_skills()

        # Verify skills
        assert len(skills) >= 1
        skill_names = [s["name"] for s in skills]
        assert "search_documents" in skill_names


@pytest.mark.colpali
class TestDocumentAgentOnColPaliPages(TestDocumentAgent):
    """The same searches for a tenant whose pages are on ColPali, whose
    default ranking recalls by bits and reranks by the float vectors."""

    VISUAL_PROFILE = "document_visual_colpali"
    VISUAL_SCHEMA = "document_visual"
    DIMENSIONS = 320
    DEFAULT_RANKING = (
        "phased",
        ["input.query(qt)", "input.query(qtb)"],
        "5.0s",
        10.0,
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


TEXT_PROFILE = "document_text_embeddinggemma2_sv"


def _window_hit(document_id: str, text: str, score: float) -> SearchResult:
    document = Document(id=f"{document_id}_0", content_type=ContentType.DOCUMENT)
    for name, value in {
        "document_id": document_id,
        "document_title": f"{document_id}.md",
        "document_path": f"/docs/{document_id}.md",
        "document_type": "md",
        "full_text": text,
        "section_headings": "Decision",
    }.items():
        document.add_metadata(name, value)
    return SearchResult(
        document,
        score,
        similarity=score - 0.25,
        similarity_measure=EMBEDDING_CLOSENESS_FEATURE,
    )


class TestTextWithOneVectorPerWindow:
    """A text profile with one vector per window is searched through the shared
    backend, with the profile's own ranking and encoder."""

    def _agent(self, search) -> DocumentAgent:
        agent = DocumentAgent(
            deps=DocumentAgentDeps(
                text_profile=TEXT_PROFILE,
                visual_profile="document_pplx_page_mv",
                tenant_id="test_tenant",
                vespa_endpoint="http://localhost:8080",
                deployed_document_schemas=(TEXT_PROFILE,),
                encoder_config=shipped_profiles_config(),
                schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            ),
            port=8007,
        )
        agent.bind_config_manager(_memory_config_manager())
        agent._search_backend = search
        return agent

    async def test_each_hit_carries_the_window_that_matched(self):
        asked = []

        def search(query_dict):
            asked.append(query_dict)
            return [
                _window_hit("plan", "Snow " * 60, 0.9),
                _window_hit("notes", "The wall clip was chosen.", 0.4),
            ]

        results = await self._agent(search)._search_text("which clip", limit=2)

        assert asked == [
            {
                "query": "which clip",
                "type": "document",
                "profile": TEXT_PROFILE,
                "tenant_id": "test_tenant",
                "top_k": 2,
            }
        ]
        assert [result.model_dump() for result in results] == [
            DocumentResult(
                document_id=document_id,
                document_url=f"/docs/{document_id}.md",
                title=f"{document_id}.md",
                document_type="md",
                content_preview=text[:200],
                relevance_score=score,
                strategy_used="text",
                similarity={
                    "model": "google/embeddinggemma-2",
                    "measure": "closeness(field,embedding)",
                    "value": score - 0.25,
                },
                metadata={"full_text": text, "section_headings": "Decision"},
            ).model_dump()
            for document_id, text, score in (
                ("plan", "Snow " * 60, 0.9),
                ("notes", "The wall clip was chosen.", 0.4),
            )
        ]

    async def test_a_backend_failure_reaches_the_caller(self):
        def search(query_dict):
            raise ConnectionError("vespa is down")

        with pytest.raises(ConnectionError, match="vespa is down"):
            await self._agent(search)._search_text("which clip", limit=2)

    async def test_two_searches_run_together_and_each_keeps_its_hits(self):
        barrier = threading.Barrier(2)

        def search(query_dict):
            barrier.wait(timeout=5)
            return [_window_hit(query_dict["query"], "text", 1.0)]

        agent = self._agent(search)
        found = await asyncio.gather(
            agent._search_text("snow", limit=1), agent._search_text("rain", limit=1)
        )

        assert [[hit.document_id for hit in hits] for hits in found] == [
            ["snow"],
            ["rain"],
        ]


class TestSearchDocumentsEventLoop:
    async def test_slow_memory_recall_does_not_block_event_loop(self):
        """Mem0 recall is a synchronous LLM/vector round trip —
        search_documents must run it off the loop (the orchestrator already
        does); a blocked loop stalls every concurrent request on the worker."""
        import asyncio
        import time as _time

        agent = DocumentAgent(
            deps=DocumentAgentDeps(
                text_profile="document_text_semantic",
                visual_profile="document_pplx_page_mv",
                tenant_id="test_tenant",
                vespa_endpoint="http://localhost:8080",
                deployed_document_schemas=("document_text", "document_pplx_page_mv"),
                encoder_config=shipped_profiles_config(),
            ),
            port=8007,
        )
        agent.bind_config_manager(_memory_config_manager())
        agent.is_memory_enabled = lambda: True

        def slow_recall(query, top_k=3):
            _time.sleep(0.2)
            return ""

        agent.get_relevant_context = slow_recall

        async def fake_text_search(query, limit):
            return []

        agent._search_text = fake_text_search

        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        task = asyncio.create_task(ticker())
        results = await agent.search_documents("cats", strategy="text", limit=1)
        task.cancel()

        assert results == []
        assert ticks >= 5, f"event loop starved during recall: {ticks} ticks"


class TestModuleDemo:
    """The module ``__main__`` demo (now ``_demo()``) constructs a DocumentAgent
    and formats its hits. Drive it with the live Vespa search stubbed so the demo
    body is covered surface — the search itself is exercised by the search
    tests."""

    async def test_demo_runs_and_returns_stubbed_hits(self):
        from cogniverse_agents import document_agent as mod

        hits = [
            DocumentResult(
                document_id="doc-1",
                document_url="http://x/doc-1",
                title="ML Paper",
                strategy_used="text",
                relevance_score=0.876,
            )
        ]

        schema_folders = []

        async def _fake_search(self, query, strategy="auto", limit=20):
            schema_folders.append(
                (type(self.schema_loader), self.schema_loader.base_path)
            )
            return hits

        with patch.object(mod.DocumentAgent, "search_documents", _fake_search):
            result = await mod._demo()

        assert schema_folders == [(FilesystemSchemaLoader, Path("configs/schemas"))]
        assert result == hits
        assert result[0].title == "ML Paper"
        assert result[0].strategy_used == "text"
        assert result[0].relevance_score == pytest.approx(0.876)


class TestDeployedStrategy:
    """Strategy is narrowed to the document schemas a tenant actually has.

    Tenant schemas deploy on first ingest, so a tenant that ingested only
    text documents has no page schema. Hybrid search fanned
    out to it regardless, and Vespa rejected the whole query with "Could
    not resolve source ref", failing a search the text half could answer.
    """

    @staticmethod
    def _agent(deployed):
        agent = DocumentAgent(
            deps=DocumentAgentDeps(
                text_profile="document_text_semantic",
                visual_profile="document_pplx_page_mv",
                tenant_id="test_tenant",
                vespa_endpoint="http://localhost:8080",
                deployed_document_schemas=deployed,
                encoder_config=shipped_profiles_config(),
            ),
            port=8007,
        )
        agent.bind_config_manager(_memory_config_manager())
        return agent

    def test_hybrid_stays_hybrid_when_both_schemas_are_deployed(self):
        agent = self._agent(("document_text", "document_pplx_page_mv"))

        assert agent._deployed_strategy("hybrid") == "hybrid"

    def test_hybrid_degrades_to_text_when_only_text_is_deployed(self):
        agent = self._agent(("document_text",))

        assert agent._deployed_strategy("hybrid") == "text"

    def test_hybrid_degrades_to_visual_when_only_visual_is_deployed(self):
        agent = self._agent(("document_pplx_page_mv",))

        assert agent._deployed_strategy("hybrid") == "visual"

    def test_unknown_strategy_normalizes_then_degrades(self):
        agent = self._agent(("document_text",))

        assert agent._deployed_strategy("nonsense") == "text"

    def test_explicitly_requesting_an_undeployed_modality_raises(self):
        agent = self._agent(("document_text",))

        with pytest.raises(ValueError) as excinfo:
            agent._deployed_strategy("visual")

        assert "document_pplx_page_mv" in str(excinfo.value)
        assert "test_tenant" in str(excinfo.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("deployed", "query", "searched"),
        [
            (("document_text",), "knowledge-graph agents enabled", ["text"]),
            (("document_pplx_page_mv",), "explain the summary section", ["visual"]),
            (
                ("document_text", "document_pplx_page_mv"),
                "knowledge-graph agents enabled",
                ["visual"],
            ),
        ],
    )
    async def test_an_automatic_strategy_searches_only_what_is_deployed(
        self, deployed, query, searched
    ):
        agent = self._agent(deployed)
        calls = []

        async def record(name, limit):
            calls.append(name)
            return []

        agent._search_visual = lambda q, limit: record("visual", limit)
        agent._search_text = lambda q, limit: record("text", limit)

        assert await agent.search_documents(query, strategy="auto", limit=3) == []
        assert calls == searched

    def test_a_tenant_with_no_document_schema_raises(self):
        agent = self._agent(())

        with pytest.raises(ValueError) as excinfo:
            agent._deployed_strategy("hybrid")

        assert "No document schema deployed" in str(excinfo.value)

    def test_a_deployed_modality_is_returned_unchanged(self):
        agent = self._agent(("document_text", "document_pplx_page_mv"))

        assert agent._deployed_strategy("visual") == "visual"
        assert agent._deployed_strategy("text") == "text"
