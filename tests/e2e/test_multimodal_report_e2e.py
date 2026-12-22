"""End-to-end: what a retrieved video shows reaches the answer LLM.

The full multimodal flow against the live cluster, in one test:

  upload a video
    -> real ingestion indexes every segment with an ``s3://`` source_url in
       Vespa and, for a keyframe profile, uploads its keyframes to MinIO
    -> POST the detailed-report agent
    -> the agent runs a real search, resolves each hit's keyframe from object
       storage, and attaches the frames to the answer LLM

and asserts what reached the model. The default profile stores chunks and no
keyframes, so its report is grounded in the chunk's description and transcript
alone; ColPali's frame profile, where it is enabled, attaches the frames
(``keyframes_attached == min(len(search_results), 4)``).
The unit tests only exercise this with a faked MediaLocator / LM; this proves the
contract end to end across the real ingestion pipeline, MinIO, Vespa, the search
agent, and the report agent's LLM call.

The autouse E2E fixture provisions the stack. An unavailable runtime or tracked
video fixture fails with its exact endpoint or path.
"""

import time
from pathlib import Path

import httpx
import pytest
import requests

from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
from cogniverse_runtime.ingestion_worker.status_api import TERMINAL_STATES
from tests.e2e.sample_corpus import _expected_sample_documents_fed
from tests.e2e.tenants import _tenant_schema_name, register_tenant_and_wait, unique_id
from tests.e2e.test_api_e2e import PROFILE, _deploy_profile_for_tenant

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "tests/system/resources/videos/v_-D1gdv_gQyw.mp4"
RUNTIME_URL = "http://localhost:33000"
VESPA_URL = "http://localhost:33080"


pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module", autouse=True)
def _require_multimodal_prerequisites() -> None:
    if not SAMPLE_VIDEO.is_file():
        pytest.fail(
            f"multimodal fixture video unavailable at {SAMPLE_VIDEO}",
            pytrace=False,
        )
    health_url = f"{RUNTIME_URL}/health/live"
    try:
        response = requests.get(health_url, timeout=10)
    except requests.RequestException as exc:
        pytest.fail(
            f"cogniverse runtime unavailable at {health_url}: "
            f"{type(exc).__name__}: {exc}",
            pytrace=False,
        )
    if response.status_code != 200:
        pytest.fail(
            f"cogniverse runtime unavailable at {health_url}: "
            f"HTTP {response.status_code} body={response.text[:300]!r}",
            pytrace=False,
        )


def _wait_terminal(ingest_id: str, deadline_s: int = 2400) -> dict:
    # Same bound as the ingestion-upload e2e: a fresh force=true ingest of
    # the sample video re-runs the full pipeline, whose per-segment KG claim
    # extraction spends 60-90s of LM time per segment.
    deadline = time.time() + deadline_s
    last = None
    while time.time() < deadline:
        resp = requests.get(f"{RUNTIME_URL}/ingestion/{ingest_id}/status", timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        last = payload.get("latest", {})
        # The worker emits queued / running / complete / failed; the terminal
        # pair matches status_api.TERMINAL_STATES.
        if payload["state"] in TERMINAL_STATES:
            return payload
        time.sleep(5)
    pytest.fail(f"ingest {ingest_id} did not reach terminal in {deadline_s}s: {last}")


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((PROFILE, 0), id="chunks"),
        pytest.param(
            ("video_colpali_smol500_mv_frame", 10),
            id="colpali-frames",
            marks=pytest.mark.colpali,
        ),
    ],
)
def ingested_video(request) -> dict:
    """Upload the video to its own tenant under the profile, wait for terminal,
    return its identity and the keyframes the profile extracted from it."""
    profile, keyframes = request.param
    tenant_id = canonical_tenant_id(unique_id("ingest_e2e"))
    register_tenant_and_wait(tenant_id, created_by="e2e-test")
    with httpx.Client(base_url=RUNTIME_URL, timeout=600.0) as client:
        _deploy_profile_for_tenant(client, profile, tenant_id)
    with open(SAMPLE_VIDEO, "rb") as f:
        resp = requests.post(
            f"{RUNTIME_URL}/ingestion/upload",
            files={"file": (SAMPLE_VIDEO.name, f, "video/mp4")},
            data={"profile": profile, "tenant_id": tenant_id},
            params={"force": "true"},
            timeout=60,
        )
    assert resp.status_code == 200, (
        f"upload failed: {resp.status_code} {resp.text[:300]}"
    )
    upload = resp.json()
    assert upload["source_url"].startswith(f"s3://cogniverse-ingest/{tenant_id}/")
    final = _wait_terminal(upload["ingest_id"])
    assert final["state"] == "complete", final
    result = final["latest"]["result"]
    documents = _expected_sample_documents_fed(SAMPLE_VIDEO, profile, "video/mp4")
    assert (result["keyframes"], result["documents_fed"]) == (keyframes, documents), (
        f"expected {keyframes} keyframes and {documents} documents, got {result}"
    )
    return {
        "video_id": result["video_id"],
        "source_url": upload["source_url"],
        "profile": profile,
        "tenant_id": tenant_id,
        "keyframes": keyframes,
        "documents": documents,
    }


def _search_results_for_ingested_video(ingested_video: dict) -> list[dict]:
    """Fetch the clip's own search hits from the production search endpoint."""
    resp = requests.post(
        f"{RUNTIME_URL}/search",
        json={
            "query": "describe the outdoor scene and what the person is doing",
            "profile": ingested_video["profile"],
            "tenant_id": ingested_video["tenant_id"],
            "top_k": 20,
            "result_granularity": "segment",
            "filters": {"video_id": ingested_video["video_id"]},
        },
        timeout=120,
    )
    assert resp.status_code == 200, (
        f"search failed: {resp.status_code} {resp.text[:300]}"
    )
    body = resp.json()
    results = body["results"]
    assert body["results_count"] == len(results), (
        "search response must report the exact number of returned hits; "
        f"got body={body}"
    )
    return results


def test_indexed_segments_carry_s3_source_url(ingested_video):
    """Ingestion side of the contract: every indexed segment records the
    ``s3://`` source_url the answer path derives the keyframe bucket from —
    not the worker's local temp path."""
    video_id = ingested_video["video_id"]
    schema = _tenant_schema_name(ingested_video["profile"], ingested_video["tenant_id"])
    yql = (
        f'select source_url from sources {schema} where video_id contains "{video_id}"'
    )
    resp = httpx.post(f"{VESPA_URL}/search/", json={"yql": yql, "hits": 50}, timeout=15)
    resp.raise_for_status()
    children = resp.json().get("root", {}).get("children", [])
    source_urls = {c.get("fields", {}).get("source_url") for c in children}
    assert source_urls, f"no indexed segments found for video_id={video_id}"
    assert source_urls == {ingested_video["source_url"]}, (
        f"every segment must record the s3:// upload URL {ingested_video['source_url']}; "
        f"got {source_urls} — a file:// value means keyframes are unfetchable at answer time"
    )


def test_report_agent_answers_from_the_retrieved_video(ingested_video):
    """Answer side of the contract: the report agent resolves a supplied hit
    list, attaches the keyframes MinIO holds for it, and grounds the summary in
    the firewood/fire clip."""
    search_results = _search_results_for_ingested_video(ingested_video)
    assert len(search_results) == ingested_video["documents"], search_results
    resp = requests.post(
        f"{RUNTIME_URL}/agents/detailed_report_agent/process",
        json={
            "agent_name": "detailed_report_agent",
            "query": "describe the outdoor scene and what the person is doing",
            "context": {
                "tenant_id": ingested_video["tenant_id"],
                "search_results": search_results,
            },
        },
        timeout=300,
    )
    assert resp.status_code == 200, (
        f"report failed: {resp.status_code} {resp.text[:300]}"
    )
    body = resp.json()
    assert body["status"] == "success", body
    result = body["result"]
    metadata = result["metadata"]

    # The report is now grounded in the exact hit list the test supplied, so
    # the agent metadata must reflect that list, not a live search result set.
    assert metadata["results_analyzed"] == len(search_results), (
        "detailed-report dispatch must analyze the supplied hits exactly; "
        f"got metadata={metadata}, supplied={len(search_results)}"
    )
    keyframes = min(ingested_video["keyframes"], len(search_results), 4)
    assert metadata["keyframes_attached"] == keyframes, (
        f"{keyframes} keyframes must be attached to the LLM; "
        f"got metadata={metadata}, supplied={len(search_results)}"
    )

    # The report must be a REAL grounded summary, not the templated fallback
    # the agent emits when the answer LM call fails (e.g. a keyframe payload
    # overflow). Without this, a broken multimodal report is indistinguishable
    # from a real one — the fallback stub even echoes the query, so the
    # content checks below would be fooled.
    assert metadata.get("report_degraded") is False, (
        "detailed report degraded to the fallback stub — the answer LM call "
        f"failed: {metadata.get('report_degraded_reason')!r}"
    )

    # Content: the report answers "describe the outdoor scene and what the
    # person is doing" over the tracked clip (ground truth: a man in a yellow
    # t-shirt kneels in a wooded area and lights a stack of firewood with a
    # knife and fire starter), so the grounded summary must describe the
    # person, the outdoor setting, and the firewood/fire activity the clip
    # shows — not just be 50+ chars of anything. Robust to phrasing
    # via concept membership. (The query is stripped first so a bare echo of
    # it can't satisfy these on its own.)
    summary_lc = (
        result["executive_summary"]
        .lower()
        .replace("describe the outdoor scene and what the person is doing", "")
    )
    assert any(
        t in summary_lc
        for t in ("man", "person", "individual", "figure", "people", "someone")
    ), f"report does not describe the person in the clip: {summary_lc!r}"
    assert any(
        t in summary_lc
        for t in (
            "outdoor",
            "outside",
            "nature",
            "wooded",
            "forest",
            "dirt",
            "ground",
            "field",
            "wilderness",
            "gravel",
            "terrain",
            "scrub",
        )
    ), f"report does not describe the outdoor scene: {summary_lc!r}"
    assert any(
        t in summary_lc
        for t in (
            "fire",
            "smoke",
            "flame",
            "burn",
            "spark",
            "kindl",
            "ignit",
            "firewood",
            "wood",
            "log",
            "knife",
            "camp",
            "survival",
        )
    ), f"report does not describe the firewood/fire activity: {summary_lc!r}"
