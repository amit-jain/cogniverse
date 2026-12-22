"""End-to-end real-services test for ``POST /ingestion/upload``.

WHAT THIS PROVES
================

Uploads a real video file to the live ``cogniverse-runtime`` service
running in k3d (NodePort 28000). The runtime persists the file to
MinIO, enqueues an ingest job on Redis, and an ``cogniverse-ingestor``
worker pod picks it up. The worker runs the full pipeline:

  * Real Whisper (``cogniverse-vllm-asr``) transcribes the audio.
  * Real EmbeddingGemma 2 (``cogniverse-vllm-omni-embed``) embeds the chunk.
  * The vision chat model (``cogniverse-vllm-llm-pro``) describes it.
  * Real GLiNER (``cogniverse-gliner``) extracts entities.
  * Real ClaimExtractor with real gemma-4-e4b-it
    (``cogniverse-vllm-llm-student``) produces SPO edges.
  * Real GraphManager.upsert persists into a real Vespa instance
    (``cogniverse-vespa``).

The test then verifies the documents landed in Vespa by querying the
real schema directly. Every assertion is exact-value: integer counts
match the runtime's terminal-event ``result`` payload byte-equal, the
queried document's ``video_id`` matches the runtime-assigned id,
``start_time`` is a non-negative float, the back-ref arrays
(``entity_ids``/``relation_ids``/``claim_ids``) carry the per-segment
graph state.

PRE-REQS
========

* k3d cluster up with the cogniverse helm chart deployed.
* ``cogniverse-runtime`` at localhost:33000 (NodePort 28000).
* ``cogniverse-vespa`` at localhost:33080 (NodePort 8080).
* Tenant ``flywheel_org:production`` registered (the chart ships
  it as the default test tenant).
* Sample video at
  ``tests/system/resources/videos/v_-D1gdv_gQyw.mp4``.

The autouse E2E fixture provisions the stack. A missing runtime or tracked
video fails with its exact endpoint or path.
"""

import contextlib
import json
import re
import subprocess
import time
from pathlib import Path

import httpx
import pytest
import requests
import yaml

from cogniverse_agents.graph.graph_schema import (
    node_id_from_doc_id,
    normalize_name,
)
from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.config.utils import resolve_default_profile
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.ingestion_worker.idempotency import DONE_KEY_PREFIX
from cogniverse_runtime.ingestion_worker.status_api import TERMINAL_STATES
from cogniverse_runtime.routers.ingestion import MAX_UPLOAD_WAIT_S
from cogniverse_vespa.ingestion_client import document_namespace
from tests.e2e.artifacts import _atomic_artifact
from tests.e2e.cluster import KUBECTL_CONTEXT
from tests.e2e.conftest import E2E_ARTIFACT_DIR, _profile_selection_video_profiles
from tests.e2e.sample_corpus import _expected_sample_documents_fed
from tests.e2e.tenants import _tenant_schema_name, register_tenant_and_wait, unique_id
from tests.e2e.test_api_e2e import PROFILE, _deploy_profile_for_tenant
from tests.utils.kg_lookup import resolve_persisted_kg_nodes

pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "tests/system/resources/videos/v_-D1gdv_gQyw.mp4"
RUNTIME_URL = "http://localhost:33000"
VESPA_URL = "http://localhost:33080"
TENANT_FULL_ID = "flywheel_org:production"

# The sample clip is 17.98s and the profile cuts 30-second chunks, so the whole
# clip is one segment. Changing the profile's ``segment_duration`` changes this
# number; update it here with the same arithmetic rather than relaxing the
# equality.
EXPECTED_SEGMENTS = 1
CLIP_SECONDS = 17.98
SCHEMA_NAME = f"{PROFILE}_flywheel_org_production"
KG_SCHEMA_NAME = "knowledge_graph_flywheel_org_production"


# --------------------------------------------------------------------- #
# Prerequisite failures                                                  #
# --------------------------------------------------------------------- #


@pytest.fixture(scope="module", autouse=True)
def _require_ingestion_prerequisites() -> None:
    if not SAMPLE_VIDEO.is_file():
        pytest.fail(
            f"ingestion fixture video unavailable at {SAMPLE_VIDEO}",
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


# --------------------------------------------------------------------- #
# Helpers                                                                #
# --------------------------------------------------------------------- #


def _vespa_count(yql: str) -> int:
    resp = httpx.post(
        f"{VESPA_URL}/search/",
        json={"yql": yql, "hits": 0},
        timeout=10.0,
    )
    resp.raise_for_status()
    return resp.json().get("root", {}).get("fields", {}).get("totalCount", 0)


def _vespa_search(yql: str, hits: int = 50) -> list:
    resp = httpx.post(
        f"{VESPA_URL}/search/",
        json={"yql": yql, "hits": hits},
        timeout=10.0,
    )
    resp.raise_for_status()
    return [
        h.get("fields", {}) for h in resp.json().get("root", {}).get("children", [])
    ]


def _vespa_get_doc(doc_id: str, retries: int = 15) -> dict | None:
    url = f"{VESPA_URL}/document/v1/graph_content/{KG_SCHEMA_NAME}/docid/{doc_id}"
    for _ in range(retries):
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            # document/v1 wraps the document as {"pathId","id","fields":{...}};
            # callers assert on the document's own fields, so unwrap here rather
            # than at every call site.
            body = resp.json()
            fields = body.get("fields")
            assert isinstance(fields, dict), f"document/v1 GET has no fields: {body!r}"
            return fields
        time.sleep(1)
    return None


class _VespaNodeLookup:
    def get_node_doc(self, doc_id: str) -> dict | None:
        return _vespa_get_doc(doc_id)


def _wait_terminal(ingest_id: str, deadline_s: int = 2400) -> dict:
    """Block until the ingest reaches a terminal state. Returns the
    latest event dict. Fails the test on timeout.

    The bound covers the real pipeline on shared local hardware: the
    per-segment KG claim extraction spends 60-90s of LM time per segment.
    """
    deadline = time.time() + deadline_s
    last = None
    while time.time() < deadline:
        resp = requests.get(f"{RUNTIME_URL}/ingestion/{ingest_id}/status", timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        state = payload["state"]
        last = payload.get("latest", {})
        # The worker emits queued / running / complete / failed; the terminal
        # pair matches status_api.TERMINAL_STATES, which is what closes the
        # SSE stream and what `cogniverse index` waits on.
        if state in TERMINAL_STATES:
            return payload
        time.sleep(5)
    pytest.fail(
        f"ingest {ingest_id} did not reach terminal state in "
        f"{deadline_s}s. Last seen: {last}"
    )


def _wait_for_event(ingest_id: str, state: str, deadline_s: float) -> list[dict]:
    """The ingest's events once one of them is ``state``; fails the test when
    the ingest ends, or ``deadline_s`` passes, without it."""
    deadline = time.time() + deadline_s
    while True:
        resp = requests.get(f"{RUNTIME_URL}/ingestion/{ingest_id}/status", timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        history = payload["history"]
        if state in [event["state"] for event in history]:
            return history
        if payload["state"] in TERMINAL_STATES or time.time() > deadline:
            pytest.fail(f"ingest {ingest_id} was never {state!r}: {history}")
        time.sleep(5)


# --------------------------------------------------------------------- #
# E1 — Real upload completes successfully                                #
# --------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def upload_result():
    """POST the sample video, wait for terminal, return the final payload."""
    with open(SAMPLE_VIDEO, "rb") as f:
        resp = requests.post(
            f"{RUNTIME_URL}/ingestion/upload",
            files={"file": (SAMPLE_VIDEO.name, f, "video/mp4")},
            # force is a Query param — in form data it is silently ignored
            # and idempotency dedupe reuses the previous ingest of the
            # same content.
            data={
                "profile": PROFILE,
                "tenant_id": TENANT_FULL_ID,
            },
            params={"force": "true"},
            timeout=60,
        )
    assert resp.status_code == 200, (
        f"upload failed: HTTP {resp.status_code} body={resp.text[:300]}"
    )
    upload_payload = resp.json()
    ingest_id = upload_payload["ingest_id"]
    final = _wait_terminal(ingest_id, deadline_s=2400)
    return {"upload": upload_payload, "final": final}


def test_upload_returns_queued_ingest_id(upload_result):
    """The synchronous response carries the expected fields."""
    upload = upload_result["upload"]
    assert upload["state"] == "queued"
    assert upload["filename"] == "v_-D1gdv_gQyw.mp4"
    assert upload["ingest_id"].startswith("ingest_")
    assert upload["source_url"].startswith(f"s3://cogniverse-ingest/{TENANT_FULL_ID}/")
    assert upload["source_url"].endswith(".mp4")


def test_ingestion_reaches_terminal_complete_state(upload_result):
    """The async job completes (not failed, not stalled).

    ``complete`` is the exact literal the worker emits and the exact literal
    ``cogniverse index`` requires; any other spelling is a job the CLI
    reports as failed.
    """
    final = upload_result["final"]
    assert final["state"] == "complete", final
    latest = final["latest"]
    assert latest["state"] == "complete", latest
    result = latest["result"]
    # Pipeline's own counts. A chunk profile extracts no keyframes.
    assert result["keyframes"] == 0
    assert result["documents_fed"] == EXPECTED_SEGMENTS
    assert result["chunks"] == EXPECTED_SEGMENTS


# --------------------------------------------------------------------- #
# E2 — The documents land in Vespa under this video_id                   #
# --------------------------------------------------------------------- #


def test_persisted_document_count_matches_pipeline_result(upload_result):
    video_id = upload_result["final"]["latest"]["result"]["video_id"]
    expected = upload_result["final"]["latest"]["result"]["documents_fed"]
    yql = f'select * from sources {SCHEMA_NAME} where video_id contains "{video_id}"'
    actual = _vespa_count(yql)
    assert actual == expected, (
        f"expected {expected} docs for video_id={video_id} in {SCHEMA_NAME}, "
        f"got {actual}"
    )


# --------------------------------------------------------------------- #
# E3 — Per-document fields land in the expected shape                    #
# --------------------------------------------------------------------- #


def test_persisted_documents_carry_expected_fields(upload_result):
    """Every persisted doc has video_id + segment_id + start_time + end_time."""
    video_id = upload_result["final"]["latest"]["result"]["video_id"]
    yql = f'select * from sources {SCHEMA_NAME} where video_id contains "{video_id}"'
    docs = _vespa_search(yql, hits=50)
    assert len(docs) == EXPECTED_SEGMENTS

    # Every doc shares video_id.
    assert all(d.get("video_id") == video_id for d in docs)

    # One integer segment_id per chunk, from 0.
    seg_ids = sorted(int(d.get("segment_id")) for d in docs)
    assert seg_ids == list(range(EXPECTED_SEGMENTS))

    # The chunks run from the clip's start to its end, in segment order.
    by_seg = {int(d["segment_id"]): d for d in docs}
    starts = [float(by_seg[i]["start_time"]) for i in range(EXPECTED_SEGMENTS)]
    ends = [float(by_seg[i]["end_time"]) for i in range(EXPECTED_SEGMENTS)]
    assert starts[0] == 0.0
    assert ends[-1] == pytest.approx(CLIP_SECONDS, abs=0.05)
    assert all(e > s for s, e in zip(starts, ends, strict=True))
    assert starts == sorted(starts)  # monotonic across segment_ids
    # A chunk is never longer than the profile's 30 seconds.
    for s, e in zip(starts, ends, strict=True):
        assert e - s <= 30.0


def test_persisted_documents_have_kg_backrefs(upload_result):
    """KG back-refs (entity_ids) populate on the content docs with
    well-formed, deduplicated, node-normalized ids.

    The per-segment KG pass extracts entities from BOTH the aligned audio
    transcript AND the chunk's vision-model description, normalizes each
    to a node id via ``normalize_name`` (lowercased, non-alphanumerics →
    ``_``), and PATCHes the ids onto every content doc through the Vespa
    Document v1 update path.

    Exact entity strings vary with the ASR + LM output, so identity is not
    pinned; the contract has three layers:
      * CONTENT — the extraction captured what is actually in THIS clip: a
        man (person), a wooded/scrubland outdoor setting, and the fire or
        smoke of the fire he lights. Matched on token membership so wording
        varies freely but the subject matter must be present.
      * REFERENTIAL INTEGRITY — every backref resolves to a node genuinely
        persisted in the tenant's knowledge_graph schema (no dangling
        pointers; the ``_prune_failed_backrefs`` invariant, end to end).
      * SHAPE — backrefs populate the content segments and every id is a
        well-formed, deduplicated, node-normalized token.

    Before the claim-extraction output-token budget fix the extractor's
    response truncated before its final output field, the parse failed on
    every segment, and each content doc silently persisted an EMPTY
    entity_ids list while the job still reported success (an
    indexed-but-ungrounded corpus).
    """
    video_id = upload_result["final"]["latest"]["result"]["video_id"]
    yql = f'select * from sources {SCHEMA_NAME} where video_id contains "{video_id}"'
    docs = _vespa_search(yql, hits=50)
    assert len(docs) == EXPECTED_SEGMENTS

    by_seg = {int(d["segment_id"]): d for d in docs}
    per_seg = {
        i: list(by_seg[i].get("entity_ids") or []) for i in range(EXPECTED_SEGMENTS)
    }
    # Surface the real distribution in the run log — model output varies, so
    # this records what this run actually extracted for later inspection.
    print("KG entity_ids per segment:", per_seg)

    populated = [i for i, ids in per_seg.items() if ids]
    all_ids = [e for ids in per_seg.values() for e in ids]
    distinct = set(all_ids)

    # Extraction populated backrefs on every segment: the description alone
    # yields entities, so an empty one means the extraction/parse regressed to
    # the silent-empty behaviour.
    assert populated == list(range(EXPECTED_SEGMENTS)), per_seg

    # Content: the sample clip shows a man lighting a fire in a wooded /
    # scrubland outdoor area. Regardless of exact LM phrasing, the extraction
    # must capture those three semantic elements of THIS specific video —
    # a pipeline that extracted nothing relevant, or unrelated content, fails
    # here. Matched on token membership so wording variance ('man' vs
    # 'the_man' vs 'young_man') doesn't break the check.
    def _segments_with(*needles: str) -> list:
        return sorted(
            i
            for i, ids in per_seg.items()
            if any(any(n in e for n in needles) for e in ids)
        )

    person_segs = _segments_with("man", "person", "people", "human")
    outdoor_segs = _segments_with(
        "outdoor", "wood", "forest", "wilderness", "natural", "scrub", "grass", "field"
    )
    fire_segs = _segments_with("fire", "smoke", "flame", "ember", "burn")

    # The man, the outdoor / wooded setting and the fire he lights are all in
    # the clip's one chunk.
    assert person_segs == [0], per_seg
    assert outdoor_segs == [0], per_seg
    assert fire_segs == [0], per_seg

    node_id_re = re.compile(r"^[a-z0-9][a-z0-9_]*$")
    for seg, ids in per_seg.items():
        assert len(ids) == len(set(ids)), f"seg={seg} duplicate entity_ids: {ids}"
        assert len(ids) <= 30, f"seg={seg} implausible entity count {len(ids)}: {ids}"
        for e in ids:
            assert node_id_re.match(e), f"seg={seg} malformed entity_id: {e!r}"
            # Every id is a node identifier, i.e. re-normalizing is a no-op.
            assert normalize_name(e) == e, (
                f"seg={seg} entity_id not node-normalized: "
                f"{e!r} -> {normalize_name(e)!r}"
            )

    # Referential integrity against the REAL persisted graph: every backref
    # must resolve to an actual node written to the tenant's knowledge_graph
    # schema. This is the strong content assertion — it proves the ids point
    # at graph data that genuinely exists (not a dangling reference, not a
    # normalization mismatch between the backref writer and the node writer,
    # not a silently-failed node upsert) without asserting entity identity,
    # which varies by LM run.
    node_by_id, dangling = resolve_persisted_kg_nodes(
        distinct,
        tenant_id=TENANT_FULL_ID,
        backend=_VespaNodeLookup(),
    )
    # The graph is non-empty and every distinct backref resolves to a node.
    assert len(node_by_id) == len(distinct), (
        f"KG schema {KG_SCHEMA_NAME} holds too few nodes "
        f"({len(node_by_id)}) — node upsert path may have failed"
    )
    assert not dangling, (
        f"{len(dangling)} entity_id backrefs resolve to no persisted KG node "
        f"(dangling references): {sorted(dangling)}"
    )
    # Each node also carries the fields the traversal/search paths read.
    for e in sorted(distinct):
        node = node_by_id[e]
        assert node.get("doc_type") == "node", f"{e}: wrong doc_type {node!r}"
        assert node.get("tenant_id") == TENANT_FULL_ID, f"{e}: wrong tenant {node!r}"
        assert node_id_from_doc_id(str(node.get("doc_id", "")), TENANT_FULL_ID) == e, (
            f"{e}: wrong doc_id {node.get('doc_id')!r}"
        )
        assert normalize_name(str(node.get("name", ""))) == e, (
            f"{e}: node name {node.get('name')!r} does not normalize to its id"
        )

    # relation_ids / claim_ids (the SPO-edge back-refs) may or may not be
    # present depending on whether the LM emitted extractable relations for
    # this clip; assert only the shape and the same node-normalized id form
    # when present, never exact identity.
    for seg in range(EXPECTED_SEGMENTS):
        for field in ("relation_ids", "claim_ids"):
            vals = by_seg[seg].get(field) or []
            assert isinstance(vals, list), f"seg={seg} {field} not a list: {vals!r}"
            assert len(vals) == len(set(vals)), f"seg={seg} duplicate {field}: {vals}"
            for v in vals:
                assert isinstance(v, str) and v.strip(), (
                    f"seg={seg} malformed {field} entry: {v!r}"
                )


# --------------------------------------------------------------------- #
# Required transcription, and the scratch a run leaves behind            #
# --------------------------------------------------------------------- #

_CONFIG = json.loads((REPO_ROOT / "configs" / "config.json").read_text())

# The shorter-chunk profile the session already deploys beside the default.
# It transcribes audio, so a transcription outage reaches it, and it writes
# transcoded MP4 chunks to the ingestor's scratch.
CHUNK_PROFILE = _profile_selection_video_profiles(_CONFIG)[1]
CHUNK_SCHEMA = _CONFIG["backend"]["profiles"][CHUNK_PROFILE]["schema_name"]

# The chart renders each inference service as ``{fullName}-{name | kebabcase}``;
# this is the deployment behind the service ``test_asr_sidecar_e2e`` forwards.
ASR_DEPLOYMENT = "cogniverse-vllm-asr"
CLUSTER_NAMESPACE = "cogniverse"

# The ingestor image runs with WORKDIR /app, and OutputManager writes its
# processing tree under ``outputs/processing`` relative to it.
INGESTOR_SCRATCH_ROOT = "/app/outputs/processing"

REDIS_FORWARD_URL = "redis://localhost:26380/0"


def _kubectl(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["kubectl", "--context", KUBECTL_CONTEXT, "-n", CLUSTER_NAMESPACE, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _kubectl_out(*args: str, timeout: int = 60) -> str:
    result = _kubectl(*args, timeout=timeout)
    if result.returncode != 0:
        pytest.fail(
            f"kubectl {' '.join(args)} failed with exit {result.returncode}: "
            f"{(result.stderr or '').strip()[:500]}",
            pytrace=False,
        )
    return result.stdout


def _asr_probe() -> tuple[str, str]:
    """The (base_url, model) the session readiness gate probes ASR with."""
    from cogniverse_cli.images import detect_torch_backend

    from tests.e2e.inference import _E2E_ASR_MODELS, _e2e_required_model_probes

    backend = detect_torch_backend()
    expected_model = _E2E_ASR_MODELS[backend]
    for url, model in _e2e_required_model_probes(backend):
        if model == expected_model:
            return url, model
    pytest.fail(
        f"the e2e readiness gate probes no transcription model for backend "
        f"{backend!r}, so this test cannot prove the sidecar came back",
        pytrace=False,
    )


def _asr_serving() -> bool:
    from tests.utils.vllm_sidecar import serves_exact_model

    url, model = _asr_probe()
    return serves_exact_model(url, model, timeout=5.0)


def _asr_declared_replicas() -> int:
    return int(
        _kubectl_out(
            "get", "deployment", ASR_DEPLOYMENT, "-o", "jsonpath={.spec.replicas}"
        ).strip()
    )


def _asr_ready_replicas() -> str:
    return _kubectl_out(
        "get", "deployment", ASR_DEPLOYMENT, "-o", "jsonpath={.status.readyReplicas}"
    ).strip()


def _scale_asr(replicas: int) -> None:
    _kubectl_out("scale", "deployment", ASR_DEPLOYMENT, f"--replicas={replicas}")


def _wait_for_asr_absent(deadline_s: float = 180.0) -> None:
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        if _asr_ready_replicas() in ("", "0") and not _asr_serving():
            return
        time.sleep(3)
    pytest.fail(
        f"{ASR_DEPLOYMENT} still served the transcription model {deadline_s:.0f}s "
        "after it was scaled to zero",
        pytrace=False,
    )


def _wait_for_asr_serving(replicas: int, deadline_s: float = 900.0) -> None:
    """Block until the sidecar serves its model again.

    The session readiness gate probes the same endpoint, so the cluster must
    be handed back exactly as it was found.
    """
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        if _asr_ready_replicas() == str(replicas) and _asr_serving():
            return
        time.sleep(5)
    pytest.fail(
        f"{ASR_DEPLOYMENT} did not serve the transcription model again within "
        f"{deadline_s:.0f}s of being scaled back to {replicas} replica(s)",
        pytrace=False,
    )


@pytest.fixture
def asr_sidecar_scaled_to_zero():
    """Take the transcription sidecar down for one test and put it back.

    The restore runs on every outcome and waits for the model to be served
    again, so a failure inside the test cannot leave the shared cluster
    without transcription.
    """
    declared = _asr_declared_replicas()
    _scale_asr(0)
    _wait_for_asr_absent()
    try:
        yield declared
    finally:
        _scale_asr(declared)
        _wait_for_asr_serving(declared)


@contextlib.contextmanager
def _cluster_redis():
    """A sync Redis client on the cluster's queue, over the test's own tunnel."""
    import redis as sync_redis

    port = int(REDIS_FORWARD_URL.rsplit(":", 1)[1].split("/", 1)[0])
    proc = subprocess.Popen(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            CLUSTER_NAMESPACE,
            "port-forward",
            "svc/cogniverse-redis",
            f"{port}:6379",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = None
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                candidate = sync_redis.Redis.from_url(
                    REDIS_FORWARD_URL, socket_connect_timeout=3, decode_responses=True
                )
                candidate.ping()
                client = candidate
                break
            except Exception:
                time.sleep(0.5)
        if client is None:
            pytest.fail(
                f"cluster Redis not reachable at {REDIS_FORWARD_URL} within 30s of "
                "starting kubectl port-forward svc/cogniverse-redis",
                pytrace=False,
            )
        yield client
    finally:
        if client is not None:
            client.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _silent_video_fixture(source: Path, dest: Path) -> Path:
    """The tracked clip's video stream alone, in a container with no audio."""

    def write(staged: Path) -> None:
        import av

        with av.open(str(source)) as src:
            video_stream = src.streams.video[0]
            with av.open(str(staged), mode="w", format="mp4") as dst:
                out_stream = dst.add_stream(template=video_stream)
                for packet in src.demux(video_stream):
                    if packet.dts is None:
                        continue
                    packet.stream = out_stream
                    dst.mux(packet)

    return _atomic_artifact(dest, write)


def _upload_waiting(
    client: httpx.Client, path: Path, *, profile: str, tenant_id: str
) -> httpx.Response:
    """Upload ``path`` with the longest wait the route allows."""
    with open(path, "rb") as handle:
        return client.post(
            f"/ingestion/upload?wait=true&wait_timeout={MAX_UPLOAD_WAIT_S}",
            files={"file": (path.name, handle, "video/mp4")},
            data={"profile": profile, "tenant_id": tenant_id},
        )


def _upload_and_wait(
    client: httpx.Client, path: Path, *, profile: str, tenant_id: str
) -> dict:
    """Upload ``path`` and return its terminal reply."""
    resp = _upload_waiting(client, path, profile=profile, tenant_id=tenant_id)
    assert resp.status_code == 200, (
        f"upload of {path.name} failed: HTTP {resp.status_code} {resp.text[:500]}"
    )
    return resp.json()


def _chunk_documents(schema: str, video_id: str) -> list[dict]:
    return _vespa_search(
        f'select * from sources {schema} where video_id contains "{video_id}"'
    )


# --------------------------------------------------------------------- #
# An upload that names no profile                                        #
# --------------------------------------------------------------------- #


@pytest.mark.e2e
def test_an_upload_naming_no_profile_ingests_under_the_tenant_default(
    real_video_path,
):
    """With ``profile`` omitted the route resolves the tenant's default
    through ``resolve_default_profile`` — ``backend.default_profiles.video.
    profile`` first — and the run is queued, fed and indexed under exactly
    that profile."""
    default_profile = _CONFIG["backend"]["default_profiles"]["video"]["profile"]
    default_schema = _CONFIG["backend"]["profiles"][default_profile]["schema_name"]
    tenant_id = unique_id("prode2edefault")
    register_tenant_and_wait(tenant_id, created_by="e2e-test")
    schema = _tenant_schema_name(default_schema, canonical_tenant_id(tenant_id))
    expected_documents = _expected_sample_documents_fed(
        real_video_path, default_profile, "video/mp4"
    )

    with httpx.Client(base_url=RUNTIME_URL, timeout=1800.0) as client:
        _deploy_profile_for_tenant(client, default_profile, tenant_id)
        with open(real_video_path, "rb") as handle:
            resp = client.post(
                "/ingestion/upload",
                files={"file": (real_video_path.name, handle, "video/mp4")},
                data={"tenant_id": tenant_id},
            )
    assert resp.status_code == 200, (
        f"upload of {real_video_path.name} failed: HTTP {resp.status_code} "
        f"{resp.text[:500]}"
    )
    upload = resp.json()
    assert upload["state"] == "queued", upload
    assert upload["existing"] is False, upload

    final = _wait_terminal(upload["ingest_id"], deadline_s=2400)

    assert final["state"] == "complete", final
    history = final["history"]
    assert history[0]["state"] == "queued", history[0]
    assert history[0]["profile"] == default_profile, history[0]
    assert {event["profile"] for event in history if "profile" in event} == {
        default_profile
    }, history
    result = final["latest"]["result"]
    assert result["documents_fed"] == expected_documents, result
    documents = _chunk_documents(schema, result["video_id"])
    assert len(documents) == expected_documents


@pytest.mark.e2e
class TestRequiredTranscription:
    """A transcription outage holds the run; a silent container does not."""

    def test_transcription_outage_holds_the_run_until_the_sidecar_returns(
        self, asr_sidecar_scaled_to_zero, real_video_path
    ):
        """With the transcription sidecar down the longest waited upload is
        still answered through the load balancer, before the ingest has ended;
        the run is ``retrying`` with the reason, feeds no document and writes
        no completion marker, a resubmission joins it, and it indexes the clip
        once the sidecar returns.

        Counts come from the chunk count this profile's shipped segmentation
        parameters produce for this clip, through the helper the session
        fixture derives its own expectations with.
        """
        tenant_id = unique_id("prode2epipe")
        register_tenant_and_wait(tenant_id, created_by="e2e-test")
        schema = _tenant_schema_name(CHUNK_SCHEMA, canonical_tenant_id(tenant_id))
        expected_documents = _expected_sample_documents_fed(
            real_video_path, CHUNK_PROFILE, "video/mp4"
        )

        with httpx.Client(base_url=RUNTIME_URL, timeout=1800.0) as client:
            _deploy_profile_for_tenant(client, CHUNK_PROFILE, tenant_id)

            resp = _upload_waiting(
                client, real_video_path, profile=CHUNK_PROFILE, tenant_id=tenant_id
            )
            assert resp.status_code == 202, f"HTTP {resp.status_code} {resp.text[:500]}"
            held = resp.json()
            assert held["status"] == "wait_timeout", held
            assert held["wait_timed_out"] is True, held
            assert held["existing"] is False, held

            # A worker that has not used the sidecar yet waits out its boot
            # budget before the attempt fails, which can outlast the reply.
            history = _wait_for_event(held["ingest_id"], "retrying", deadline_s=900)
            assert [event["state"] for event in history[:3]] == [
                "queued",
                "running",
                "retrying",
            ], history
            retrying = history[2]
            assert retrying["error_type"] == "TransientIngestFailure", retrying
            # The transcription stage raises ContentProcessingError with this
            # message when the transcript carries an error, and the worker
            # reports the pipeline's own text.
            assert (
                retrying["error"].split(": ", 1)[0] == "Required transcription failed"
            )

            # Nothing for this content reached the tenant's index.
            assert (
                _vespa_count(
                    f"select * from sources {schema} where "
                    f'source_url contains "{held["source_url"]}"'
                )
                == 0
            )

            # No completion marker, and the run is still the content's: a plain
            # re-upload joins it rather than queueing a second one.
            with _cluster_redis() as redis:
                assert redis.get(f"{DONE_KEY_PREFIX}{held['sha']}") is None
            with open(real_video_path, "rb") as handle:
                resp = client.post(
                    "/ingestion/upload",
                    files={"file": (real_video_path.name, handle, "video/mp4")},
                    data={"profile": CHUNK_PROFILE, "tenant_id": tenant_id},
                )
            assert resp.status_code == 200, f"HTTP {resp.status_code} {resp.text[:500]}"
            joined = resp.json()
            assert joined["existing"] is True, joined
            assert joined["state"] == "in_flight", joined
            assert joined["sha"] == held["sha"], joined
            assert joined["ingest_id"] == held["ingest_id"], joined

            _scale_asr(asr_sidecar_scaled_to_zero)
            _wait_for_asr_serving(asr_sidecar_scaled_to_zero)

            final = _wait_terminal(held["ingest_id"], deadline_s=2400)
            assert final["state"] == "complete", final
            repaired = final["latest"]["result"]
            assert repaired["documents_fed"] == expected_documents, repaired
            assert repaired["chunks"] == expected_documents, repaired

            with _cluster_redis() as redis:
                assert redis.get(f"{DONE_KEY_PREFIX}{held['sha']}") == held["ingest_id"]

        documents = _chunk_documents(schema, repaired["video_id"])
        assert len(documents) == expected_documents
        assert sorted(int(d["segment_id"]) for d in documents) == list(
            range(expected_documents)
        )
        # The transcript the outage suppressed is on every chunk. Whisper
        # chooses the words, so what is pinned is the discrimination the fix
        # rests on: a served sidecar yields text, a container with no audio
        # yields the empty string (the case below).
        assert [d["audio_transcript"] == "" for d in documents] == [
            False
        ] * expected_documents

    def test_a_container_without_audio_completes_with_an_empty_transcript(
        self, real_video_path
    ):
        """A clip with no audio stream is not an outage: it reaches
        ``complete`` with the full document count and an empty transcript.

        This is the discrimination the failure above depends on — without it,
        failing on any transcript error would fail every silent video.
        """
        import av

        silent_path = _silent_video_fixture(
            real_video_path, E2E_ARTIFACT_DIR / "tracked_video_silent.mp4"
        )
        with av.open(str(silent_path)) as container:
            assert [stream.type for stream in container.streams] == ["video"]

        tenant_id = unique_id("prode2epipe")
        register_tenant_and_wait(tenant_id, created_by="e2e-test")
        schema = _tenant_schema_name(CHUNK_SCHEMA, canonical_tenant_id(tenant_id))
        expected_documents = _expected_sample_documents_fed(
            silent_path, CHUNK_PROFILE, "video/mp4"
        )

        with httpx.Client(base_url=RUNTIME_URL, timeout=1800.0) as client:
            _deploy_profile_for_tenant(client, CHUNK_PROFILE, tenant_id)
            result = _upload_and_wait(
                client, silent_path, profile=CHUNK_PROFILE, tenant_id=tenant_id
            )

        assert result["state"] == "complete", result
        assert result["status"] == "success", result
        assert result["documents_fed"] == expected_documents, result
        assert result["chunks_created"] == expected_documents, result

        documents = _chunk_documents(schema, result["video_id"])
        assert len(documents) == expected_documents
        assert sorted(int(d["segment_id"]) for d in documents) == list(
            range(expected_documents)
        )
        # The schema renders the transcript in every hit's summary, and Vespa
        # leaves a string field holding the empty string out of the summary,
        # so an empty transcript is a hit without the field. The chunks of the
        # clip with audio above carry it.
        transcript_fields = [
            field
            for field in json.loads(
                (
                    REPO_ROOT / "configs" / "schemas" / f"{CHUNK_SCHEMA}_schema.json"
                ).read_text()
            )["document"]["fields"]
            if field["name"] == "audio_transcript"
        ]
        assert [
            (field["type"], "summary" in field["indexing"])
            for field in transcript_fields
        ] == [("string", True)], transcript_fields
        assert ["audio_transcript" in d for d in documents] == [
            False
        ] * expected_documents, documents


def _ingestor_pod_names() -> list[str]:
    names = [
        line.split("/", 1)[1]
        for line in _kubectl_out(
            "get",
            "pods",
            "-l",
            "app.kubernetes.io/component=ingestor",
            "--field-selector=status.phase=Running",
            "-o",
            "name",
        ).split()
    ]
    if not names:
        pytest.fail(
            "no Running pod carries app.kubernetes.io/component=ingestor, so the "
            "scratch a job leaves behind cannot be read",
            pytrace=False,
        )
    return sorted(names)


def _scratch_snapshot(pod: str) -> tuple[list[str], int]:
    """Every path under the ingestor's scratch root, and its total size."""
    probe = _kubectl(
        "exec",
        pod,
        "--",
        "sh",
        "-c",
        f"mkdir -p {INGESTOR_SCRATCH_ROOT} && find {INGESTOR_SCRATCH_ROOT} | sort "
        f"&& echo --- && du -sb {INGESTOR_SCRATCH_ROOT} | cut -f1",
        timeout=180,
    )
    if probe.returncode != 0:
        pytest.fail(
            f"reading the ingestor scratch on {pod} failed with exit "
            f"{probe.returncode}: {(probe.stderr or '').strip()[:500]}",
            pytrace=False,
        )
    listing, _, total = probe.stdout.partition("---")
    return [line for line in listing.splitlines() if line], int(total.strip())


@pytest.mark.e2e
def test_chunk_profile_upload_reclaims_its_scratch(real_video_path):
    """A chunk-profile ingest leaves the ingestor's scratch exactly as it
    found it, on every worker, while still feeding the profile's documents.

    The transcoded chunk MP4s, rendered pages and extracted frames a run
    writes are the growth this pins: path-set and byte-total equality per
    pod, so a run that reclaims nothing is red by the size of what it wrote,
    and one that reclaims by skipping the stage is red on the count.
    """
    tenant_id = unique_id("prode2epipe")
    register_tenant_and_wait(tenant_id, created_by="e2e-test")
    expected_documents = _expected_sample_documents_fed(
        real_video_path, CHUNK_PROFILE, "video/mp4"
    )

    pods = _ingestor_pod_names()
    before = {pod: _scratch_snapshot(pod) for pod in pods}

    with httpx.Client(base_url=RUNTIME_URL, timeout=1800.0) as client:
        _deploy_profile_for_tenant(client, CHUNK_PROFILE, tenant_id)
        result = _upload_and_wait(
            client, real_video_path, profile=CHUNK_PROFILE, tenant_id=tenant_id
        )

    assert result["state"] == "complete", result
    assert result["documents_fed"] == expected_documents, result
    assert result["chunks_created"] == expected_documents, result

    assert _ingestor_pod_names() == pods, (
        "an ingestor pod restarted during the run, so its scratch was reset by "
        "the restart rather than released by the run"
    )
    assert {pod: _scratch_snapshot(pod) for pod in pods} == before


# --------------------------------------------------------------------- #
# The deployed composition ingests through the profile it selects        #
# --------------------------------------------------------------------- #

CHART_ROOT = REPO_ROOT / "charts" / "cogniverse"

# Runs inside the ingestor pod, so each model id comes from the endpoint the
# worker itself calls, through the probe the worker's own code uses.
_INGESTOR_MODEL_PROBE = """
import json, os, sys
from cogniverse_runtime.inference_health_check import probe_service_model
bindings = json.loads(sys.argv[1])
urls = json.loads(os.environ["INFERENCE_SERVICE_URLS"])
served = {
    role: probe_service_model(urls[key], timeout_seconds=30.0)
    for role, key in bindings.items()
}
print(json.dumps(served, sort_keys=True))
"""


def _composed_default_video_profile() -> str:
    """``config.defaultProfiles.video`` as the e2e deploy's values stack sets it."""
    from tests.e2e.deployment.conftest import deployment_helm_inputs

    inputs = deployment_helm_inputs(REPO_ROOT)
    assert "config.defaultProfiles.video" not in inputs["helm_set_overrides"]
    selected = ""
    for values_file in [CHART_ROOT / "values.yaml", *inputs["helm_values"]]:
        values = yaml.safe_load(Path(values_file).read_text()) or {}
        defaults = (values.get("config") or {}).get("defaultProfiles") or {}
        if "video" in defaults:
            selected = defaults["video"]
    return selected


def _deployed_chart_config() -> dict:
    configmap = json.loads(
        _kubectl_out("get", "configmap", "cogniverse-config", "-o", "json")
    )
    return json.loads(configmap["data"]["config.json"])


def _models_served_to_the_ingestor(bindings: dict) -> dict:
    return json.loads(
        _kubectl_out(
            "exec",
            "deploy/cogniverse-ingestor",
            "-c",
            "ingestor",
            "--",
            "python",
            "-c",
            _INGESTOR_MODEL_PROBE,
            json.dumps(bindings),
            timeout=900,
        )
    )


@pytest.mark.e2e
def test_the_deployed_composition_ingests_through_its_selected_profile(
    real_video_path,
):
    """An upload that names no profile runs on the profile the deployed values
    stack selected, against the exact models that profile binds, to
    ``complete`` with exactly the documents the profile produces."""
    deployed = _deployed_chart_config()
    profile_name = resolve_default_profile(deployed)

    assert (profile_name or "") == _composed_default_video_profile()
    assert profile_name, "the deployed composition selects no video profile"
    assert deployed["active_video_profile"] == profile_name
    profile = deployed["backend"]["profiles"][profile_name]
    bindings = profile["inference_services"]
    assert profile["strategies"]["description"] == {
        "class": "ChunkDescriptionStrategy",
        "params": {},
    }

    served = _models_served_to_the_ingestor(bindings)
    assert served == {
        role: get_inference_service_spec(key).model_id for role, key in bindings.items()
    }
    assert served["description"] == "google/gemma-4-12B-it-qat-w4a16-ct"
    assert served["embedding"] == profile["embedding_model"]

    tenant_id = unique_id("prode2epipe")
    register_tenant_and_wait(tenant_id, created_by="e2e-test")
    expected_documents = _expected_sample_documents_fed(
        real_video_path, profile_name, "video/mp4"
    )

    with open(real_video_path, "rb") as handle:
        resp = requests.post(
            f"{RUNTIME_URL}/ingestion/upload",
            files={"file": (real_video_path.name, handle, "video/mp4")},
            data={"tenant_id": tenant_id},
            params={"force": "true"},
            timeout=60,
        )
    assert resp.status_code == 200, (
        f"upload failed: HTTP {resp.status_code} body={resp.text[:300]}"
    )
    upload = resp.json()
    assert upload["state"] == "queued", upload

    final = _wait_terminal(upload["ingest_id"], deadline_s=2400)
    assert final["state"] == "complete", final
    latest = final["latest"]
    assert latest["state"] == "complete", latest
    result = latest["result"]
    assert result["documents_fed"] == expected_documents, result
    assert result["chunks"] == expected_documents, result

    schema = _tenant_schema_name(profile["schema_name"], canonical_tenant_id(tenant_id))
    video_id = result["video_id"]
    documents = _vespa_search(
        f'select documentid from sources {schema} where video_id contains "{video_id}"'
    )
    namespace = document_namespace(schema)
    assert sorted(d["documentid"] for d in documents) == sorted(
        f"id:{namespace}:{schema}::{video_id}_seg_{index}"
        for index in range(expected_documents)
    )
