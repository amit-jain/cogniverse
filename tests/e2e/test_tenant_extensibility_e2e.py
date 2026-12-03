"""E2E tests for tenant extensibility on k3d.

Tests instructions, memories, jobs, search, and agent behavior against
the live runtime stack with real Vespa, LM, and agents. All
assertions verify actual behavior, not just HTTP status codes.
"""

import json
import math
import re
import time
import uuid
from datetime import datetime, timezone

import httpx
import pytest

from cogniverse_agents.wiki.wiki_schema import generate_slug
from cogniverse_foundation.common.tenant_utils import (
    canonical_tenant_id,
    sanitize_k8s_label_value,
)
from cogniverse_runtime.config_loader import get_workflow_settings
from cogniverse_runtime.job_executor import ORCHESTRATOR_CALL_TIMEOUT_S
from cogniverse_runtime.memory_init import MEMORY_BASE_SCHEMA
from cogniverse_runtime.routers.tenant import _cron_workflow_name
from tests.e2e.cluster import RUNTIME, TENANT_ID
from tests.e2e.conftest import (
    _kubectl_e2e,
    _kubectl_e2e_command,
    _require_kubectl_success,
    assert_orchestrated,
    assert_searched_beside,
    expected_gateway_routing,
)
from tests.e2e.tenants import _tenant_schema_name, register_tenant_and_wait, unique_id
from tests.e2e.test_api_e2e import PROFILE, _deploy_profile_for_tenant
from tests.e2e.test_cronworkflow_execution_e2e import (
    _delete_workflow,
    _failed_step_logs,
    _seed_org_and_tenant,
    _submit_workflow_from_cron,
    _wait_for_workflow_terminal,
    _workflow_pod_logs,
)

VESPA_URL = "http://localhost:33080"

# DenseOn (768-dim, ModernBERT) served by vLLM (inference.denseon, vllm_embed).
# k3s NodePort wired in chart values: inference.denseon.service.nodePort.
DENSEON_URL = "http://localhost:33906"
# The namespace the runtime submits CronWorkflows into, as the chart sets it.
WORKFLOW_NAMESPACE = get_workflow_settings().namespace


def _embed(text: str) -> list:
    """Get a 768-dim DenseOn embedding for semantic similarity checks."""
    r = httpx.post(
        f"{DENSEON_URL}/v1/embeddings",
        json={"model": "lightonai/DenseOn", "input": text},
        timeout=30,
    )
    return r.json()["data"][0]["embedding"]


def _cosine_sim(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def _semantic_similarity(text_a: str, text_b: str) -> float:
    return _cosine_sim(_embed(text_a), _embed(text_b))


def _memory_rows_in_vespa(tenant_id: str, agent_name: str) -> int:
    """Rows the tenant's memory partition holds for one namespace.

    Archived rows are ordinary rows the listing route hides, so the store is
    the only place a clear can be proved complete.
    """
    schema = _tenant_schema_name(MEMORY_BASE_SCHEMA, canonical_tenant_id(tenant_id))
    resp = httpx.post(
        f"{VESPA_URL}/search/",
        json={
            "yql": (
                f'select * from sources {schema} where agent_id contains "{agent_name}"'
            ),
            "hits": 0,
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json()["root"]["fields"]["totalCount"]


# The namespace the user-memory routes write to, and the page the enumeration
# behind a clear walks. The corpus below crosses that page so an enumeration
# that stops at one page leaves rows behind.
USER_MEMORY_AGENT = "_user_memories"


@pytest.fixture
def owned_tenant():
    """A tenant each test creates, mutates and deletes.

    Instructions, jobs and memories are tenant-wide state; writing them on the
    shared tenant leaks into every other module and makes their counts depend
    on what earlier runs left behind. One tenant per test keeps each test's
    exact counts free of what another test wrote (the strategy-listing test
    leaves its preference memory in place), whatever order they run in.
    """
    org_id = unique_id("tenant_ext")
    tenant_id = f"{org_id}:t1"
    with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
        try:
            resp = client.post(
                "/admin/organizations",
                json={
                    "org_id": org_id,
                    "org_name": org_id.replace("_", "-"),
                    "created_by": "e2e",
                },
            )
            assert resp.status_code in (200, 201, 409), resp.text
            register_tenant_and_wait(tenant_id, created_by="e2e", timeout_s=600.0)
            # The first memory read deploys the tenant's memory and provenance
            # schemas; own that cost here so the tests probe a warm tenant.
            resp = client.get(
                f"/admin/tenant/{tenant_id}/memories",
                params={"type": "preference"},
                timeout=180.0,
            )
            assert resp.status_code == 200, resp.text
            assert resp.json() == {"memories": [], "count": 0}, resp.json()
            yield tenant_id
        finally:
            try:
                client.delete(f"/admin/tenants/{tenant_id}")
            except httpx.HTTPError:
                pass
            try:
                client.delete(f"/admin/organizations/{org_id}")
            except httpx.HTTPError:
                pass


def _assert_memory_backend_ready(tenant_id: str = TENANT_ID) -> None:
    response = httpx.get(
        f"{RUNTIME}/admin/tenant/{tenant_id}/memories?type=preference",
        timeout=10.0,
    )
    assert response.status_code == 200, (
        f"Memory backend route must be initialized and return HTTP 200; got "
        f"{response.status_code}: {response.text}"
    )

    body = response.json()
    assert set(body) == {"memories", "count"}, (
        f"Memory list response must contain only memories and count: {body}"
    )
    assert isinstance(body["memories"], list), body
    assert body["count"] == len(body["memories"]), body

    expected_item_fields = {
        "id",
        "memory",
        "type",
        "owned",
        "category",
        "metadata",
        "created_at",
    }
    for item in body["memories"]:
        assert set(item) == expected_item_fields, item


@pytest.mark.e2e
class TestTenantInstructions:
    def test_set_get_delete_round_trip(self, owned_tenant):
        with httpx.Client(base_url=RUNTIME, timeout=30.0) as client:
            resp = client.put(
                f"/admin/tenant/{owned_tenant}/instructions",
                json={"text": "Always prefer bullet-point summaries over prose"},
            )
            assert resp.status_code == 200
            put_body = resp.json()
            assert set(put_body) == {"text", "updated_at"}, put_body
            assert put_body["text"] == "Always prefer bullet-point summaries over prose"
            set_at = datetime.fromisoformat(put_body["updated_at"])
            assert set_at.tzinfo is not None, put_body["updated_at"]

            resp = client.get(f"/admin/tenant/{owned_tenant}/instructions")
            assert resp.status_code == 200
            assert resp.json() == put_body, resp.json()

            before_delete = datetime.now(timezone.utc)
            resp = client.delete(f"/admin/tenant/{owned_tenant}/instructions")
            assert resp.status_code == 200
            assert resp.json()["status"] == "cleared"

            # DELETE stores {"text": "", "updated_at": now}, which is a truthy
            # config value, so the follow-up GET is a 200 with an empty text —
            # never a 404. Reading `text` with a "" default made an error body
            # (or any body at all) satisfy this check.
            resp = client.get(f"/admin/tenant/{owned_tenant}/instructions")
            assert resp.status_code == 200, resp.text
            stored = resp.json()
            assert set(stored) == {"text", "updated_at"}, stored
            assert stored["text"] == ""
            cleared_at = datetime.fromisoformat(stored["updated_at"])
            assert cleared_at.tzinfo is not None, stored["updated_at"]
            assert cleared_at > before_delete, (cleared_at, before_delete)

    def test_instructions_influence_agent_context(self):
        """Instructions are injected into agent context and influence the response.

        Sets a specific instruction mentioning "ColPali retrieval system",
        queries an agent, checks the response is semantically closer to
        the instruction topic than a baseline without instructions.
        """
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            client.delete(f"/admin/tenant/{TENANT_ID}/instructions")

            baseline_resp = client.post(
                "/agents/text_analysis_agent/process",
                json={
                    "agent_name": "text_analysis_agent",
                    "query": "Describe the search capabilities available",
                    "context": {"tenant_id": TENANT_ID},
                },
            )
            baseline_result = baseline_resp.json().get("result", {})
            baseline_text = (
                baseline_result.get("result", "")
                if isinstance(baseline_result, dict)
                else str(baseline_result)
            )

            client.put(
                f"/admin/tenant/{TENANT_ID}/instructions",
                json={
                    "text": "Always emphasize that this system uses ColPali visual retrieval for frame-level video search. Mention ColPali in every response."
                },
            )

            instructed_resp = client.post(
                "/agents/text_analysis_agent/process",
                json={
                    "agent_name": "text_analysis_agent",
                    "query": "Describe the search capabilities available",
                    "context": {"tenant_id": TENANT_ID},
                },
            )

            def _analysis_text(resp) -> str:
                payload = resp.json().get("result", {})
                return (
                    payload.get("result", "")
                    if isinstance(payload, dict)
                    else str(payload)
                )

            # The agent reads instructions through a ConfigManager whose
            # scoped-config cache is staleness-bounded, and the admin write
            # lands on a different manager instance, so the update becomes
            # visible within that bound rather than on the very next request.
            # Poll for convergence instead of asserting an immediate-visibility
            # contract the config layer does not offer; the assertion below is
            # unchanged, so instructions that never take effect still fail.
            instructed_text = _analysis_text(instructed_resp)
            deadline = time.monotonic() + 60
            while (
                "colpali" not in instructed_text.lower() and time.monotonic() < deadline
            ):
                time.sleep(5)
                instructed_text = _analysis_text(
                    client.post(
                        "/agents/text_analysis_agent/process",
                        json={
                            "agent_name": "text_analysis_agent",
                            "query": "Describe the search capabilities available",
                            "context": {"tenant_id": TENANT_ID},
                        },
                    )
                )

            instruction_topic = "ColPali visual retrieval frame-level video search"
            baseline_sim = _semantic_similarity(instruction_topic, baseline_text)
            instructed_sim = _semantic_similarity(instruction_topic, instructed_text)

            assert (
                instructed_sim > baseline_sim or "colpali" in instructed_text.lower()
            ), (
                f"Instructions should influence response toward ColPali topic. "
                f"Baseline sim={baseline_sim:.2f}, Instructed sim={instructed_sim:.2f}\n"
                f"Baseline: {baseline_text[:200]}\nInstructed: {instructed_text[:200]}"
            )

            client.delete(f"/admin/tenant/{TENANT_ID}/instructions")


def _cron_workflow_names(selector: str) -> list[str]:
    """CronWorkflow names the release namespace holds for a label selector."""
    args = (
        "-n",
        WORKFLOW_NAMESPACE,
        "get",
        "cronworkflows.argoproj.io",
        "-l",
        selector,
        "-o",
        "jsonpath={.items[*].metadata.name}",
    )
    result = _kubectl_e2e(*args)
    _require_kubectl_success(result, _kubectl_e2e_command(*args))
    return sorted(result.stdout.split())


def _cron_workflow_labels(name: str) -> dict:
    """The labels one CronWorkflow carries."""
    args = (
        "-n",
        WORKFLOW_NAMESPACE,
        "get",
        f"cronworkflows.argoproj.io/{name}",
        "-o",
        "jsonpath={.metadata.labels}",
    )
    result = _kubectl_e2e(*args)
    _require_kubectl_success(result, _kubectl_e2e_command(*args))
    return json.loads(result.stdout)


def _kubectl_json(*args: str) -> dict:
    result = _kubectl_e2e(*args, "-o", "json")
    _require_kubectl_success(result, _kubectl_e2e_command(*args, "-o", "json"))
    return json.loads(result.stdout)


def _argo_creator_label() -> str:
    """The ``workflows.argoproj.io/creator`` value Argo stamps on a runtime job.

    The runtime submits through the argo-server its ``WORKFLOW_API_URL``
    names. In ``--auth-mode=server`` that server creates the object as its own
    ServiceAccount, and Argo records the creating username with every ``:``
    replaced by ``-``.
    """
    runtime = _kubectl_json("-n", "cogniverse", "get", "deployment/cogniverse-runtime")
    (container,) = [
        c
        for c in runtime["spec"]["template"]["spec"]["containers"]
        if c["name"] == "runtime"
    ]
    (api_url,) = [
        e["value"] for e in container["env"] if e["name"] == "WORKFLOW_API_URL"
    ]
    service, namespace = re.match(
        r"^https?://([a-z0-9-]+)\.([a-z0-9-]+)\.svc", api_url
    ).groups()
    server = _kubectl_json("-n", namespace, "get", f"deployment/{service}")
    pod_spec = server["spec"]["template"]["spec"]
    (server_container,) = pod_spec["containers"]
    assert "--auth-mode=server" in server_container["args"], server_container["args"]
    account = pod_spec.get("serviceAccountName") or "default"
    return f"system:serviceaccount:{namespace}:{account}".replace(":", "-")


@pytest.mark.e2e
class TestTenantJobs:
    def test_full_lifecycle_with_post_actions_preserved(self, owned_tenant):
        """Create → list → verify all fields → delete → verify gone."""
        with httpx.Client(base_url=RUNTIME, timeout=30.0) as client:
            resp = client.post(
                f"/admin/tenant/{owned_tenant}/jobs",
                json={
                    "name": "weekly_ai_research",
                    "schedule": "0 9 * * 1",
                    "query": "latest papers on video retrieval with ColPali",
                    "post_actions": [
                        "save to wiki",
                        "send me a summary on Telegram",
                    ],
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            job_id = data["job_id"]
            assert data["name"] == "weekly_ai_research"
            assert data["schedule"] == "0 9 * * 1"
            assert data["query"] == "latest papers on video retrieval with ColPali"
            assert data["post_actions"] == [
                "save to wiki",
                "send me a summary on Telegram",
            ]
            assert data["status"] == "created"
            assert datetime.fromisoformat(data["created_at"]).tzinfo is not None, data

            resp = client.get(f"/admin/tenant/{owned_tenant}/jobs")
            jobs = resp.json()["jobs"]
            # The owned tenant holds exactly the job this test created.
            assert [j["job_id"] for j in jobs] == [job_id], jobs
            match = [j for j in jobs if j["job_id"] == job_id]
            assert len(match) == 1, f"Job {job_id} not found in list"
            assert match[0]["name"] == "weekly_ai_research"
            assert match[0]["schedule"] == "0 9 * * 1"
            assert match[0]["query"] == "latest papers on video retrieval with ColPali"
            assert match[0]["post_actions"] == [
                "save to wiki",
                "send me a summary on Telegram",
            ]
            assert match[0]["status"] == "active"

            resp = client.delete(f"/admin/tenant/{owned_tenant}/jobs/{job_id}")
            assert resp.status_code == 200
            assert resp.json() == {"status": "deleted", "job_id": job_id}, resp.json()

            resp = client.get(f"/admin/tenant/{owned_tenant}/jobs")
            remaining_ids = [j["job_id"] for j in resp.json()["jobs"]]
            assert job_id not in remaining_ids, "Deleted job still in list"
            assert remaining_ids == [], remaining_ids

    def test_a_job_and_its_schedule_are_created_and_removed_together(self):
        """The rows a tenant lists and the schedules the cluster fires agree.

        The route submits the CronWorkflow and then writes the row that
        describes it. A tenant that lists a job and a cluster that fires one
        must name the same schedule, and deleting the job must leave neither
        behind.
        """
        tenant_id = f"{unique_id('tenant_jobs')}:t1"
        label = sanitize_k8s_label_value(tenant_id)
        selector = f"app=cogniverse,tenant={label}"

        assert _cron_workflow_names(selector) == [], selector

        with httpx.Client(base_url=RUNTIME, timeout=120.0) as client:
            created = client.post(
                f"/admin/tenant/{tenant_id}/jobs",
                json={
                    "name": "weekly_schedule_agreement",
                    "schedule": "0 9 * * 1",
                    "query": "papers on video retrieval",
                    "post_actions": [],
                },
            )
            assert created.status_code == 200, created.text
            job = created.json()
            job_id = job["job_id"]
            assert job["status"] == "created", job

            try:
                # The cluster fires exactly the schedule the route named.
                assert _cron_workflow_names(selector) == [
                    _cron_workflow_name(tenant_id, job_id)
                ]
                assert _cron_workflow_labels(
                    _cron_workflow_name(tenant_id, job_id)
                ) == {
                    "app": "cogniverse",
                    "tenant": label,
                    "job-id": job_id,
                    "workflows.argoproj.io/creator": _argo_creator_label(),
                }
                listed = client.get(f"/admin/tenant/{tenant_id}/jobs")
                assert listed.status_code == 200, listed.text
                assert [row["job_id"] for row in listed.json()["jobs"]] == [job_id]
            finally:
                removed = client.delete(f"/admin/tenant/{tenant_id}/jobs/{job_id}")

            assert removed.status_code == 200, removed.text
            assert removed.json() == {"status": "deleted", "job_id": job_id}
            # Neither the row nor the schedule survives the delete.
            assert _cron_workflow_names(selector) == []
            after = client.get(f"/admin/tenant/{tenant_id}/jobs")
            assert after.status_code == 200, after.text
            assert after.json()["jobs"] == []

    def test_delete_nonexistent_returns_404(self, owned_tenant):
        with httpx.Client(base_url=RUNTIME, timeout=10.0) as client:
            resp = client.delete(f"/admin/tenant/{owned_tenant}/jobs/nonexistent_xyz")
        assert resp.status_code == 404


@pytest.mark.e2e
class TestTenantMemories:
    def test_create_search_delete_with_semantic_verification(self, owned_tenant):
        """Full memory lifecycle: create → semantic search → verify content → delete → verify gone."""
        _assert_memory_backend_ready(owned_tenant)

        text = "I prefer using ColPali over CLIP for video retrieval"
        # Memory add makes an LLM extraction call per text (gemma4:e2b on
        # CPU takes ~60-90s) plus embedding via DenseOn, so a 60s
        # client timeout was tight.
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            resp = client.post(
                f"/admin/tenant/{owned_tenant}/memories",
                json={
                    "text": text,
                    "category": "search_preferences",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            memory_id = data["id"]
            assert uuid.UUID(memory_id).version == 4, data
            assert data == {
                "status": "saved",
                "id": memory_id,
                "type": "preference",
                "agent_name": USER_MEMORY_AGENT,
                "category": "search_preferences",
                "kind": None,
            }, data

            time.sleep(3)

            resp = client.get(
                f"/admin/tenant/{owned_tenant}/memories",
                params={"q": "ColPali video retrieval", "type": "preference"},
            )
            assert resp.status_code == 200
            memories = resp.json()["memories"]
            assert len(memories) >= 1, "Search should find the stored memory"
            # The owned tenant holds exactly the memory this test wrote; the
            # route stores the text verbatim (infer=False).
            assert [m["id"] for m in memories] == [memory_id], memories
            assert resp.json()["count"] == 1, resp.json()
            assert memories[0]["memory"] == text, memories[0]
            assert memories[0]["category"] == "search_preferences", memories[0]

            best_match = memories[0]["memory"]
            sim = _semantic_similarity(
                "I prefer using ColPali over CLIP for video retrieval",
                best_match,
            )
            assert sim > 0.6, (
                f"Stored memory should be semantically similar to input "
                f"(got {sim:.1%}): {best_match!r}"
            )

            for m in memories:
                assert m["type"] == "preference"
                assert m["owned"] is True

            resp = client.delete(f"/admin/tenant/{owned_tenant}/memories/{memory_id}")
            assert resp.status_code == 200
            assert resp.json() == {"status": "deleted"}, resp.json()

            time.sleep(2)

            resp = client.get(
                f"/admin/tenant/{owned_tenant}/memories",
                params={"q": "ColPali video retrieval", "type": "preference"},
            )
            for m in resp.json()["memories"]:
                assert m["id"] != memory_id, f"Deleted memory {memory_id} still visible"
            assert resp.json() == {"memories": [], "count": 0}, resp.json()

    def test_strategy_type_visible_not_owned(self, owned_tenant):
        """A user memory never surfaces as a strategy.

        Strategies are system-learned; on a tenant that has only seen a user
        preference write, the strategy listing is exactly empty.
        """
        _assert_memory_backend_ready(owned_tenant)

        # Memory add makes an LLM extraction call per text (gemma4:e2b on
        # CPU takes ~60-90s) plus embedding via DenseOn, so a 60s
        # client timeout was tight.
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            seeded = client.post(
                f"/admin/tenant/{owned_tenant}/memories",
                json={"text": "I prefer chunk-level retrieval for temporal queries"},
            )
            assert seeded.status_code == 200, seeded.text[:300]
            assert seeded.json()["status"] == "saved", seeded.json()
            time.sleep(2)

            resp = client.get(
                f"/admin/tenant/{owned_tenant}/memories",
                params={"type": "strategy"},
            )
            assert resp.status_code == 200
            data = resp.json()
            for mem in data["memories"]:
                assert mem["type"] == "strategy"
                assert mem["owned"] is False
            assert data == {"memories": [], "count": 0}, data

    def test_bulk_clear_preserves_strategies(self, owned_tenant):
        """Clearing user memories must not touch system strategies."""
        _assert_memory_backend_ready(owned_tenant)

        # Memory add makes an LLM extraction call per text (gemma4:e2b on
        # CPU takes ~60-90s) plus embedding via DenseOn, so a 60s
        # client timeout was tight.
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            seeded = client.post(
                f"/admin/tenant/{owned_tenant}/memories",
                json={"text": "I prefer dark mode for all dashboards"},
            )
            assert seeded.status_code == 200, seeded.text[:300]
            time.sleep(2)

            strategies_before = client.get(
                f"/admin/tenant/{owned_tenant}/memories",
                params={"type": "strategy"},
            ).json()["count"]
            assert strategies_before == 0, strategies_before

            resp = client.delete(f"/admin/tenant/{owned_tenant}/memories")
            assert resp.status_code == 200
            assert resp.json() == {
                "status": "cleared",
                "agent_name": USER_MEMORY_AGENT,
            }, resp.json()

            time.sleep(2)

            prefs = client.get(
                f"/admin/tenant/{owned_tenant}/memories",
                params={"type": "preference"},
            ).json()
            assert prefs["count"] == 0, "User memories should be cleared"
            assert prefs == {"memories": [], "count": 0}, prefs

            strategies_after = client.get(
                f"/admin/tenant/{owned_tenant}/memories",
                params={"type": "strategy"},
            ).json()["count"]
            assert strategies_after >= strategies_before, (
                f"Strategies should survive user clear: {strategies_before} → {strategies_after}"
            )
            assert strategies_after == 0, strategies_after

    @pytest.mark.parametrize("route", ["tenant", "admin"])
    def test_clear_all_removes_every_memory_including_archived(self, route):
        """Clearing a namespace removes every row it holds, past the page the
        enumeration reads and including rows marked archived.

        A clear that read one page and skipped archived rows answered
        ``cleared`` while leaving the older rows in place; here the store is
        read directly, so a listing that hides them cannot mask it.
        """
        active_rows = 130
        archived_rows = 20
        total_rows = active_rows + archived_rows

        tenant_id = unique_id("prode2epipe") + ":t1"
        register_tenant_and_wait(tenant_id, created_by="e2e-test")
        archived_at = datetime.now(timezone.utc).isoformat()

        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            assert client.get(f"/admin/tenant/{tenant_id}/memories").json() == {
                "memories": [],
                "count": 0,
            }
            written = []
            for index in range(total_rows):
                metadata = {"sequence": index}
                if index >= active_rows:
                    # The shape the retention sweep writes when it soft-deletes
                    # a row: the listing route hides it, the store still holds it.
                    metadata["archived"] = True
                    metadata["archived_at"] = archived_at
                resp = client.post(
                    f"/admin/tenant/{tenant_id}/memories",
                    json={
                        "text": f"retention corpus row {index}",
                        "kind": "conversation_turn",
                        "metadata": metadata,
                    },
                )
                assert resp.status_code == 200, resp.text[:300]
                written.append(resp.json()["id"])
            assert len(set(written)) == total_rows

            deadline = time.time() + 120
            while time.time() < deadline:
                if _memory_rows_in_vespa(tenant_id, USER_MEMORY_AGENT) == total_rows:
                    break
                time.sleep(2)
            assert _memory_rows_in_vespa(tenant_id, USER_MEMORY_AGENT) == total_rows

            # The listing shows only the unarchived rows, so it can never be
            # the evidence that a clear was complete.
            listed = client.get(
                f"/admin/tenant/{tenant_id}/memories",
                params={"type": "preference", "limit": 200},
            ).json()
            assert listed["count"] == active_rows, listed["count"]

            if route == "tenant":
                cleared = client.delete(f"/admin/tenant/{tenant_id}/memories")
                assert cleared.json() == {
                    "status": "cleared",
                    "agent_name": USER_MEMORY_AGENT,
                }, cleared.json()
            else:
                cleared = client.delete(
                    f"/admin/memories/{tenant_id}", params={"type": "preference"}
                )
                assert cleared.json() == {
                    "status": "cleared",
                    "type": "preference",
                }, cleared.json()
            assert cleared.status_code == 200, cleared.text[:300]

            deadline = time.time() + 180
            while time.time() < deadline:
                if _memory_rows_in_vespa(tenant_id, USER_MEMORY_AGENT) == 0:
                    break
                time.sleep(2)
            assert _memory_rows_in_vespa(tenant_id, USER_MEMORY_AGENT) == 0

            assert client.get(
                f"/admin/tenant/{tenant_id}/memories",
                params={"type": "preference", "limit": 200},
            ).json() == {"memories": [], "count": 0}


@pytest.mark.e2e
class TestAdminMemoryManagement:
    """Admin can delete any memory including system memories."""

    def test_admin_delete_any_memory(self, owned_tenant):
        _assert_memory_backend_ready(owned_tenant)

        # Memory add makes an LLM extraction call per text (gemma4:e2b on
        # CPU takes ~60-90s) plus embedding via DenseOn, so a 60s
        # client timeout was tight.
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            resp = client.post(
                f"/admin/tenant/{owned_tenant}/memories",
                json={"text": "I prefer using FAISS for nearest neighbor search"},
            )
            assert resp.status_code == 200, resp.text[:300]
            memory_id = resp.json()["id"]
            assert uuid.UUID(memory_id).version == 4, resp.json()

            time.sleep(2)

            resp = client.delete(f"/admin/memories/{owned_tenant}/{memory_id}")
            assert resp.status_code == 200
            assert resp.json() == {"status": "deleted", "memory_id": memory_id}, (
                resp.json()
            )

    def test_admin_clear_by_type(self, owned_tenant):
        _assert_memory_backend_ready(owned_tenant)

        # Memory add makes an LLM extraction call per text (gemma4:e2b on
        # CPU takes ~60-90s) plus embedding via DenseOn, so a 60s
        # client timeout was tight.
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            seeded = client.post(
                f"/admin/tenant/{owned_tenant}/memories",
                json={"text": "I prefer PostgreSQL over MySQL"},
            )
            assert seeded.status_code == 200, seeded.text[:300]
            time.sleep(2)

            resp = client.delete(
                f"/admin/memories/{owned_tenant}",
                params={"type": "preference"},
            )
            assert resp.status_code == 200
            assert resp.json() == {"status": "cleared", "type": "preference"}, (
                resp.json()
            )

            time.sleep(2)

            resp = client.get(
                f"/admin/tenant/{owned_tenant}/memories",
                params={"type": "preference"},
            )
            assert resp.json() == {"memories": [], "count": 0}, resp.json()


@pytest.mark.e2e
class TestJobExecution:
    """Job execution: query → gateway_agent → post_actions routed."""

    def test_gateway_agent_processes_search_query(self):
        """Routing agent receives a search query and routes to search_agent."""
        # LM-bound: the gateway's routed call can queue behind long
        # generations on the ~12 tok/s LM — same 900s budget the other
        # LM-bound tests in this file use.
        query = "find videos about outdoor nature scenes"
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            resp = client.post(
                "/agents/gateway_agent/process",
                json={
                    "agent_name": "gateway_agent",
                    "query": query,
                    "context": {"tenant_id": TENANT_ID},
                    "top_k": 3,
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        # The gateway stamps its triage on both dispatch paths; the route it
        # picked is checked against the shipped classification rules.
        gw = data["gateway"]
        assert (gw["complexity"], gw["routed_to"]) == expected_gateway_routing(gw)
        # The router ranks video first and image next without binding
        # either, so the image search runs beside the video one.
        assert gw["modality"] == "video", gw
        assert_searched_beside(data, gw, {"video", "image"})
        if gw["complexity"] == "simple":
            assert data["agent"] == "gateway_agent", data
            assert data["downstream_result"]["status"] == "success", data
            assert gw["confidence"] >= gw["fast_path_confidence_threshold"], gw
        else:
            assert_orchestrated(data, query, gw)

    def test_wiki_save_and_retrieve(self):
        """Save content to wiki → retrieve the topic by slug → verify content."""
        unique_marker = f"e2e_test_{uuid.uuid4().hex[:12]}"
        content = f"ColPali retrieval outperforms CLIP on temporal video queries ({unique_marker})"
        query = f"ColPali vs CLIP benchmark results {unique_marker}"
        # A fresh entity name gives this test its own topic page; the shared
        # ColPali / CLIP topics accumulate (and RLM-merge) across runs.
        entity = f"benchmark {unique_marker}"
        safe_tenant = TENANT_ID.replace(":", "_")

        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            resp = client.post(
                "/wiki/save",
                json={
                    "query": query,
                    "response": {"answer": content},
                    "entities": [entity],
                    "tenant_id": TENANT_ID,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            title = f"Session — {query[:60]}"
            assert data == {
                "status": "saved",
                "doc_id": data["doc_id"],
                "title": title,
                "slug": generate_slug(title),
            }, data
            assert re.fullmatch(
                rf"wiki_session_{safe_tenant}_\d{{20}}", data["doc_id"]
            ), data["doc_id"]
            slug = data["slug"]
            assert slug

            topic_slug = generate_slug(entity)
            topic = client.get(
                f"/wiki/topic/{topic_slug}", params={"tenant_id": TENANT_ID}
            )
            assert topic.status_code == 200, topic.text[:300]
            assert topic.json() == {
                "doc_id": f"wiki_topic_{safe_tenant}_{topic_slug}",
                "title": entity,
                "content": content,
                "page_type": "topic",
                "entities": json.dumps([entity]),
                "sources": "[]",
                "update_count": 1,
            }, topic.json()

    def test_a_job_saves_the_orchestrators_answer_to_the_tenants_wiki(self):
        """The job pod answers the query through the orchestrator and
        delivers that answer to the tenant's wiki as one session page."""
        tenant_id = _job_tenant()
        query = "summarize the videos about lifting"

        job_id, logs = _run_tenant_job(
            tenant_id,
            query=query,
            post_actions=["save to wiki"],
            orchestrator_calls=1,
        )

        answer_head = _logged_once(logs, f"Job {job_id} main query result: ")
        assert logs.count(f"Job {job_id} completed") == 1, logs[-4000:]
        with httpx.Client(base_url=RUNTIME, timeout=60.0) as client:
            found = client.post(
                "/wiki/search",
                json={"query": query, "tenant_id": tenant_id, "top_k": 10},
            )
        assert found.status_code == 200, found.text
        assert [
            (row["title"], row["content"][: len(answer_head)])
            for row in found.json()["results"]
            if row["page_type"] == "session"
        ] == [(f"Session — {query}", answer_head)]

    def test_a_job_summarizes_its_answer_and_sends_it_to_the_linked_chat(self):
        """A processing post-action runs a second orchestrator call over the
        main answer, and its result is enqueued for the tenant's linked
        Telegram chat. The Telegram API itself is outside the cluster; the
        outbound queue the messaging gateway drains is the boundary."""
        tenant_id = _job_tenant()
        chat_id = str(uuid.uuid4().int % 10**9)
        action = "summarize and send me a summary on Telegram"
        with httpx.Client(base_url=RUNTIME, timeout=60.0) as client:
            invite = client.post(
                "/admin/messaging/invite", json={"tenant_id": tenant_id}
            )
            assert invite.status_code == 200, invite.text
            registered = client.post(
                "/admin/messaging/register",
                json={
                    "platform": "telegram",
                    "external_user_id": chat_id,
                    "token": invite.json()["token"],
                },
            )
        assert (registered.status_code, registered.json()) == (
            200,
            {"tenant_id": canonical_tenant_id(tenant_id)},
        )

        job_id, logs = _run_tenant_job(
            tenant_id,
            query="find papers on ColPali retrieval",
            post_actions=[action],
            orchestrator_calls=2,
        )

        _logged_once(logs, f"Job {job_id} main query result: ")
        summary_head = _logged_once(
            logs, f"Job {job_id} post_action {action!r} result: "
        )
        assert (
            logs.count("Delivered to Telegram"),
            logs.count(f"Job {job_id} completed"),
        ) == (1, 1), logs[-4000:]
        with httpx.Client(base_url=RUNTIME, timeout=60.0) as client:
            drained = client.get("/admin/messaging/outbound/drain")
        assert drained.status_code == 200, drained.text
        assert [
            (
                message["chat_id"],
                message["platform"],
                message["text"][: len(summary_head)],
            )
            for message in drained.json()["messages"]
            if message["tenant_id"] == canonical_tenant_id(tenant_id)
        ] == [(chat_id, "telegram", summary_head)]


# A job step is its orchestrator calls plus pod start and delivery; a measured
# job spent 21 s outside its orchestrator call.
JOB_STEP_OVERHEAD_S = 120.0


def _job_tenant() -> str:
    """A fresh tenant with the video profile deployed, so the orchestrator's
    searches answer with zero hits instead of a profile-not-found error."""
    tenant_id = _seed_org_and_tenant()
    with httpx.Client(base_url=RUNTIME, timeout=300.0) as client:
        _deploy_profile_for_tenant(client, PROFILE, tenant_id)
    return tenant_id


def _run_tenant_job(
    tenant_id: str, *, query: str, post_actions: list[str], orchestrator_calls: int
) -> tuple[str, str]:
    """Create a job, run its CronWorkflow once on the cluster, and return the
    job id and the job pod's log once the run Succeeded."""
    with httpx.Client(base_url=RUNTIME, timeout=60.0) as client:
        created = client.post(
            f"/admin/tenant/{tenant_id}/jobs",
            json={
                "name": "real_job_run",
                "schedule": "0 0 1 1 *",
                "query": query,
                "post_actions": post_actions,
            },
        )
    assert created.status_code == 200, created.text
    job_id = created.json()["job_id"]
    workflow = _submit_workflow_from_cron(_cron_workflow_name(tenant_id, job_id))
    try:
        status = _wait_for_workflow_terminal(
            workflow,
            timeout_s=orchestrator_calls * ORCHESTRATOR_CALL_TIMEOUT_S
            + JOB_STEP_OVERHEAD_S,
        )
        logs = _workflow_pod_logs(workflow)
        assert status.get("phase") == "Succeeded", (
            status.get("message"),
            _failed_step_logs(workflow, status),
            logs[-4000:],
        )
    finally:
        _delete_workflow(workflow)
        with httpx.Client(base_url=RUNTIME, timeout=60.0) as client:
            client.delete(f"/admin/tenant/{tenant_id}/jobs/{job_id}")
    return job_id, logs


def _logged_once(logs: str, marker: str) -> str:
    """The rest of the one log line that carries ``marker``."""
    assert logs.count(marker) == 1, (marker, logs[-4000:])
    return logs.split(marker, 1)[1].split("\n", 1)[0]


@pytest.mark.e2e
class TestSearchBehavior:
    """Search endpoint returns real results with correct structure and ordering."""

    def test_search_results_descending_score_order(self):
        with httpx.Client(base_url=RUNTIME, timeout=120.0) as client:
            resp = client.post(
                "/search/",
                json={
                    "query": "outdoor scene nature",
                    "tenant_id": TENANT_ID,
                    "profile": PROFILE,
                    "top_k": 5,
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["results_count"] >= 1
        assert data["results_count"] == len(data["results"]), data
        assert data["results_count"] <= 5, data
        assert data["profile"] == PROFILE

        scores = [r["score"] for r in data["results"]]
        assert scores == sorted(scores, reverse=True), (
            f"Results not in descending score order: {scores}"
        )
        nonpositive = [
            {"id": r.get("document_id"), "score": r["score"]}
            for r in data["results"]
            if r["score"] <= 0
        ]
        assert not nonpositive, (
            f"All scores should be positive; offending results: {nonpositive} "
            f"(full score list: {scores}) — a zero score usually means a "
            f"partially-fed document matched while a concurrent ingest was "
            f"mid-flight"
        )

    def test_search_results_have_temporal_metadata(self):
        """Each video segment result includes temporal info and source."""
        with httpx.Client(base_url=RUNTIME, timeout=120.0) as client:
            resp = client.post(
                "/search/",
                json={
                    "query": "video content",
                    "tenant_id": TENANT_ID,
                    "profile": PROFILE,
                    "top_k": 3,
                },
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["results_count"] == len(body["results"]), body
        assert body["results_count"] <= 3, body
        for result in body["results"]:
            assert "document_id" in result
            assert "score" in result
            assert "metadata" in result
            meta = result["metadata"]
            assert "video_id" in meta, (
                f"Result missing video_id: {result['document_id']}"
            )
            assert "segment_id" in meta, (
                f"Result missing segment_id: {result['document_id']}"
            )
            temporal = result.get("temporal_info", {})
            assert "start_time" in temporal, (
                f"Missing start_time for {result['document_id']}"
            )
            assert "end_time" in temporal, (
                f"Missing end_time for {result['document_id']}"
            )
            assert temporal["end_time"] > temporal["start_time"]

    def test_agent_search_returns_structured_response(self):
        with httpx.Client(base_url=RUNTIME, timeout=120.0) as client:
            resp = client.post(
                "/agents/search_agent/process",
                json={
                    "agent_name": "search_agent",
                    "query": "video with outdoor scenes",
                    "context": {"tenant_id": TENANT_ID},
                    "top_k": 3,
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["agent"] == "search_agent"
        assert data["results_count"] >= 1
        assert len(data["results"]) == data["results_count"]

        for result in data["results"]:
            assert "document_id" in result
            assert result["score"] > 0

    def test_text_analysis_produces_relevant_response(self):
        """Text analysis response should be semantically relevant to the query."""
        with httpx.Client(base_url=RUNTIME, timeout=900.0) as client:
            resp = client.post(
                "/agents/text_analysis_agent/process",
                json={
                    "agent_name": "text_analysis_agent",
                    "query": "What are the main features of a video search system?",
                    "context": {"tenant_id": TENANT_ID},
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["agent"] == "text_analysis_agent"

        result = data.get("result", {})
        text = result.get("result", "") if isinstance(result, dict) else str(result)
        assert len(text) > 50, f"Response too short to be meaningful: {text!r}"

        sim = _semantic_similarity(
            "video search system features capabilities including search indexing retrieval ranking",
            text,
        )
        assert sim > 0.5, (
            f"Response should be semantically relevant to the query "
            f"(got {sim:.1%}):\n{text[:300]}"
        )
