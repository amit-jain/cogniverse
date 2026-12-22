"""The /v1 harness surface on the deployed runtime.

The router is mounted unconditionally, so a 404 from ``GET /v1/models`` says
the deployed image predates the surface — the exact regression this file
exists to catch, and a failure naming the image rather than a skip.

The module owns everything it asserts on: it mints an org and tenant,
deploys the document profile into it, seeds the two annotated caption
documents and mints a harness key bound to that tenant. Nothing here reads
the shared seeded corpus, so the assertions cannot pass on what an earlier
run left behind.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from cogniverse_agents.graph.graph_schema import node_id_from_doc_id, normalize_name
from cogniverse_runtime.harness_turn import HIT_SNIPPET_CHARS
from tests.e2e.cluster import RUNTIME, TENANT_DEPLOY_TIMEOUT_S, runtime_available
from tests.e2e.conftest import (
    _CAPTION_CORPUS_DIR,
    SAMPLE_DOCUMENT_TITLES,
    _ingest_sample_documents,
)
from tests.e2e.tenants import register_tenant_and_wait, unique_id
from tests.e2e.test_api_e2e import DOCUMENT_PROFILE, _deploy_profile_for_tenant
from tests.fixtures.shipped_config import CHART, load_shipped_config

pytestmark = pytest.mark.e2e

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.json"

# The captions the tenant is seeded with, in the order the document route ranks
# them for this query.
DOCUMENT_QUERY = "find PDF documents about washing dishes"
EXPECTED_TITLE_ORDER = ("v_0BtHd6dvm78.txt", "v_-nl4G-00PtA.txt")

# The row and metadata shapes ``POST /search/`` serves for a document profile.
DOCUMENT_ROW_KEYS = {
    "document_id",
    "score",
    "metadata",
    "highlights",
    "source_id",
    "source_title",
    "matched_segments",
    "segments_in_window",
}
DOCUMENT_METADATA_KEYS = {
    "source_title",
    "chunk_index",
    "chunk_count",
    "chunk_start",
    "chunk_end",
    "creation_timestamp",
    "document_id",
    "document_path",
    "document_title",
    "document_type",
    "documentid",
    "full_text",
    "page_count",
    "page_number",
    "sddocname",
    "source_id",
}

# What the graph pass writes onto a document piece; a field it has no ids for
# is absent from the row.
GRAPH_LINK_KEYS = ("entity_ids", "relation_ids", "claim_ids")
VESPA_URL = "http://localhost:33080"

KEY_HASH = re.compile(r"[0-9a-f]{64}")
COMPLETION_ID = re.compile(r"chatcmpl-[0-9a-f]{32}")


def rendered_config() -> dict:
    """The shipped config with its deployment placeholders filled in."""
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    rendered = re.sub(r"\{\{[^}]*\}\}", "http://rendered.invalid", raw)
    return json.loads(rendered)


def harness_models() -> dict[str, str]:
    """The model -> agent map the runtime serves, from the shipped config."""
    return rendered_config()["harness"]["models"]


def document_schema_for(tenant_id: str) -> str:
    """The tenant-scoped Vespa schema the document profile writes into."""
    base = rendered_config()["backend"]["profiles"][DOCUMENT_PROFILE]["schema_name"]
    return f"{base}_{tenant_id.replace(':', '_')}"


def persisted_graph_links(tenant_id: str, source_id: str, text: str) -> dict:
    """The ids of the graph nodes and edges this tenant's graph holds from
    ``source_id``, as one piece holding all of ``text`` carries them: each
    node the text names and each edge whose evidence it holds."""
    schema = f"knowledge_graph_{tenant_id.replace(':', '_')}"
    response = httpx.post(
        f"{VESPA_URL}/search/",
        json={"yql": f"select * from {schema} where true", "hits": 400},
        timeout=30.0,
    )
    assert response.status_code == 200, response.text
    root = response.json()["root"]
    rows = [hit["fields"] for hit in root.get("children", [])]
    assert len(rows) == root["fields"]["totalCount"]
    words = f"_{normalize_name(text)}_"
    named = {
        node_id_from_doc_id(row["doc_id"], tenant_id)
        for row in rows
        if row["doc_type"] == "node"
        and source_id
        in {mention["source_doc_id"] for mention in json.loads(row["mentions"])}
    }
    edges = {
        row["doc_id"].rsplit("_", 1)[1]
        for row in rows
        if row["doc_type"] == "edge"
        and row["source_doc_id"] == source_id
        and " ".join(row["evidence_span"].split()) in " ".join(text.split())
    }
    return {
        "entity_ids": {node_id for node_id in named if f"_{node_id}_" in words},
        "relation_ids": edges,
        "claim_ids": edges,
    }


def require_runtime() -> None:
    assert runtime_available(), (
        f"the runtime is not reachable at {RUNTIME}; the e2e suite runs "
        "against a deployed k3d cluster (`cogniverse up`)"
    )


@pytest.fixture(scope="module")
def harness_tenant():
    """An owned tenant seeded with the caption documents, plus its key."""
    require_runtime()
    org_id = unique_id("pi_harness")
    tenant_id = f"{org_id}:t1"

    with httpx.Client(base_url=RUNTIME, timeout=TENANT_DEPLOY_TIMEOUT_S) as client:
        created_org = client.post(
            "/admin/organizations",
            json={
                "org_id": org_id,
                "org_name": org_id.replace("_", "-"),
                "created_by": "e2e",
            },
        )
        assert created_org.status_code in (200, 201), created_org.text

        register_tenant_and_wait(tenant_id, created_by="e2e")
        _deploy_profile_for_tenant(client, DOCUMENT_PROFILE, tenant_id)
        # Returns only once every seeded caption answers a search for its own
        # content id, so nothing below races indexing.
        seeded = _ingest_sample_documents(tenant_id=tenant_id)

        minted = client.post(
            "/admin/harness/keys",
            json={"tenant_id": tenant_id, "name": "pi-harness-e2e"},
        )
        assert minted.status_code == 200, minted.text
        record = minted.json()
        assert set(record) == {
            "key",
            "key_hash",
            "key_prefix",
            "tenant_id",
            "name",
            "created_at",
            "expires_at",
            "revoked",
        }
        assert record["expires_at"] is None
        assert record["tenant_id"] == tenant_id
        assert record["name"] == "pi-harness-e2e"
        assert record["revoked"] is False
        assert KEY_HASH.fullmatch(record["key_hash"])
        assert record["key_prefix"] == record["key_hash"][:12]

        try:
            yield tenant_id, seeded, record["key"]
        finally:
            revoked = client.delete(f"/admin/harness/keys/{record['key_hash']}")
            assert revoked.status_code == 200, revoked.text
            assert revoked.json() == {
                "revoked": True,
                "key_hash": record["key_hash"],
            }


def test_models_needs_a_key_and_lists_the_configured_catalogue(harness_tenant):
    _, _, key = harness_tenant

    with httpx.Client(base_url=RUNTIME, timeout=30.0) as client:
        unauthorized = client.get("/v1/models")
        listed = client.get("/v1/models", headers={"Authorization": f"Bearer {key}"})

    assert unauthorized.status_code == 401
    assert unauthorized.headers["www-authenticate"] == "Bearer"
    assert unauthorized.json()["error"]["code"] == "invalid_api_key"

    assert listed.status_code == 200, (
        f"GET /v1/models returned {listed.status_code}; the deployed runtime "
        f"image at {RUNTIME} does not serve the harness surface"
    )
    body = listed.json()
    assert body["object"] == "list"
    assert [model["id"] for model in body["data"]] == list(harness_models())
    assert {(model["object"], model["owned_by"]) for model in body["data"]} == {
        ("model", "cogniverse")
    }


def test_the_seeded_captions_are_the_documents_this_tenant_serves(harness_tenant):
    tenant_id, seeded, _ = harness_tenant
    assert set(seeded) == set(SAMPLE_DOCUMENT_TITLES)
    assert set(EXPECTED_TITLE_ORDER) == set(SAMPLE_DOCUMENT_TITLES)
    org_id, tenant_name = tenant_id.split(":", 1)

    with httpx.Client(base_url=RUNTIME, timeout=120.0) as client:
        response = client.post(
            "/search/",
            json={
                "query": DOCUMENT_QUERY,
                "profile": DOCUMENT_PROFILE,
                "top_k": 10,
                "tenant_id": tenant_id,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "query",
        "profile",
        "strategy",
        "results_count",
        "results",
        "session_id",
        "source_search_incomplete",
    }
    # Every seeded caption fits the source budget, so the search is complete.
    assert body["source_search_incomplete"] is False
    assert body["query"] == DOCUMENT_QUERY
    assert body["profile"] == DOCUMENT_PROFILE
    # A search naming no strategy runs the profile's own ranking from the
    # config the cluster serves.
    profiles = load_shipped_config(CHART / "files" / "config.json")["backend"][
        "profiles"
    ]
    assert body["strategy"] == profiles[DOCUMENT_PROFILE]["default_ranking"]
    assert body["session_id"] is None

    results = body["results"]
    assert body["results_count"] == len(EXPECTED_TITLE_ORDER)
    assert len(results) == len(EXPECTED_TITLE_ORDER)
    assert [set(result) for result in results] == [DOCUMENT_ROW_KEYS] * len(
        EXPECTED_TITLE_ORDER
    )
    # The model picks the names and relations, so each row's links are pinned
    # to the graph persisted from its own caption.
    links = [
        persisted_graph_links(
            tenant_id,
            seeded[title],
            (_CAPTION_CORPUS_DIR / title).read_text(encoding="utf-8"),
        )
        for title in EXPECTED_TITLE_ORDER
    ]
    assert [
        {key: sorted(result["metadata"].get(key, [])) for key in GRAPH_LINK_KEYS}
        for result in results
    ] == [{key: sorted(held[key]) for key in GRAPH_LINK_KEYS} for held in links]
    # Both captions are about a man, whatever else the model names.
    assert [
        any("man" in name.split("_") for name in held["entity_ids"]) for held in links
    ] == [True, True], links
    assert [set(result["metadata"]) for result in results] == [
        DOCUMENT_METADATA_KEYS | {key for key in GRAPH_LINK_KEYS if held[key]}
        for held in links
    ]

    # A document row carries the seeded content id as source_id and one chunk
    # per caption as document_id; the caption's own text and title ride in
    # metadata. There is no top-level "title" — that shape belongs to the
    # document agent's rows (tests/e2e/test_a2a_gateway_e2e.py), not to this
    # route.
    schema = document_schema_for(tenant_id)
    assert [result["source_id"] for result in results] == [
        seeded[title] for title in EXPECTED_TITLE_ORDER
    ]
    assert [result["document_id"] for result in results] == [
        f"{seeded[title]}_{seeded[title]}_w0000" for title in EXPECTED_TITLE_ORDER
    ]
    assert [result["highlights"] for result in results] == [{}, {}]
    # Each source is one caption chunk, so its window holds exactly that chunk.
    assert [result["segments_in_window"] for result in results] == [1, 1]
    assert [result["matched_segments"] for result in results] == [
        [{"document_id": result["document_id"], "score": result["score"]}]
        for result in results
    ]
    assert [result["source_title"] for result in results] == list(EXPECTED_TITLE_ORDER)
    assert [result["metadata"]["source_title"] for result in results] == list(
        EXPECTED_TITLE_ORDER
    )
    # Each caption fits one window of the embedding model, so its single
    # chunk spans the whole text.
    assert [
        (
            result["metadata"]["chunk_index"],
            result["metadata"]["chunk_count"],
            result["metadata"]["chunk_start"],
            result["metadata"]["chunk_end"],
        )
        for result in results
    ] == [
        (0, 1, 0, len((_CAPTION_CORPUS_DIR / title).read_text(encoding="utf-8")))
        for title in EXPECTED_TITLE_ORDER
    ]
    assert [result["metadata"]["document_title"] for result in results] == list(
        EXPECTED_TITLE_ORDER
    )
    assert [result["metadata"]["document_type"] for result in results] == ["txt", "txt"]
    assert [result["metadata"]["page_count"] for result in results] == [1, 1]
    assert [result["metadata"]["page_number"] for result in results] == [1, 1]
    assert [result["metadata"]["document_id"] for result in results] == [
        seeded[title] for title in EXPECTED_TITLE_ORDER
    ]
    assert [result["metadata"]["source_id"] for result in results] == [
        seeded[title] for title in EXPECTED_TITLE_ORDER
    ]
    assert [result["metadata"]["sddocname"] for result in results] == [schema, schema]
    assert [result["metadata"]["documentid"] for result in results] == [
        f"id:content:{schema}::{seeded[title]}_{seeded[title]}_w0000"
        for title in EXPECTED_TITLE_ORDER
    ]
    assert [result["metadata"]["full_text"] for result in results] == [
        (_CAPTION_CORPUS_DIR / title).read_text(encoding="utf-8")
        for title in EXPECTED_TITLE_ORDER
    ]
    for result, title in zip(results, EXPECTED_TITLE_ORDER):
        path = result["metadata"]["document_path"]
        assert f"/{org_id}/{tenant_name}/media/" in path, path
        assert path.endswith(f"/{seeded[title]}.txt"), path

    scores = [result["score"] for result in results]
    assert scores == sorted(scores, reverse=True)


def test_a_chat_completion_answers_from_the_seeded_documents(harness_tenant):
    tenant_id, seeded, key = harness_tenant
    assert set(seeded) == set(SAMPLE_DOCUMENT_TITLES)

    # "cogniverse" is the model that routes by modality, so a document query
    # reaches the document route and the answer is the tenant's own hits.
    with httpx.Client(base_url=RUNTIME, timeout=300.0) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": "cogniverse",
                "messages": [{"role": "user", "content": DOCUMENT_QUERY}],
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"id", "object", "created", "model", "choices", "usage"}
    assert COMPLETION_ID.fullmatch(body["id"])
    assert body["object"] == "chat.completion"
    assert body["model"] == "cogniverse"
    assert len(body["choices"]) == 1
    choice = body["choices"][0]
    assert set(choice) == {"index", "message", "finish_reason"}
    assert choice["index"] == 0
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["role"] == "assistant"
    usage = body["usage"]
    assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    # The answer is the rendered hit list a person reads: each hit by its
    # title in rank order, then the first line of its text cut under the
    # snippet cap; no backend document id appears anywhere.
    content = choice["message"]["content"]
    lines = content.split("\n")
    assert lines[0] == (
        f"Found {len(EXPECTED_TITLE_ORDER)} documents for '{DOCUMENT_QUERY}'"
    ), content
    assert len(lines) == len(EXPECTED_TITLE_ORDER) + 1, content
    rendered = [line.split(": ", 1) for line in lines[1:]]
    assert [part[0] for part in rendered] == [
        f"- {title}" for title in EXPECTED_TITLE_ORDER
    ], content
    for (_, snippet), title in zip(rendered, EXPECTED_TITLE_ORDER, strict=True):
        first_line = next(
            line.strip()
            for line in (_CAPTION_CORPUS_DIR / title)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
        # The hit's text is its first indexed window of the caption, so the
        # snippet is the caption's opening, at most the cap plus an ellipsis.
        opening = snippet.removesuffix("\u2026")
        assert len(snippet) <= HIT_SNIPPET_CHARS + 1, snippet
        assert len(opening) >= 40, snippet
        assert first_line.startswith(opening), (snippet, first_line)
    for content_id in seeded.values():
        assert content_id not in content, content


def test_the_summarizer_grounds_in_this_tenants_document_profile(harness_tenant):
    """A summary dispatch grounds in the profiles this tenant serves.

    The tenant deploys only the document profile, so the grounding search runs
    there and the envelope names it. Grounding used to read the system-level
    ``active_video_profile``, which this tenant never deployed: zero hits and a
    summary reporting that no content was provided.
    """
    tenant_id, seeded, _key = harness_tenant

    with httpx.Client(base_url=RUNTIME, timeout=300.0) as client:
        response = client.post(
            "/agents/summarizer_agent/process",
            json={
                "agent_name": "summarizer_agent",
                "query": DOCUMENT_QUERY,
                "context": {"tenant_id": tenant_id},
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"
    assert body["agent"] == "summarizer_agent"
    assert body["grounding"] == {
        "state": "searched_servable_profiles",
        "modalities": ["document"],
        "profiles": [DOCUMENT_PROFILE],
        "degraded_profiles": [],
        "degraded_query_rewrite": None,
        "undeployed_profiles": [],
        "result_count": len(EXPECTED_TITLE_ORDER),
    }
    assert body["result"]["metadata"]["results_analyzed"] == len(EXPECTED_TITLE_ORDER)
