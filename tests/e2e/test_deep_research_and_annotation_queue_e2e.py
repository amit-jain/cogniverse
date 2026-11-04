"""
E2E tests for new features against the live runtime.

Requires live runtime at http://localhost:33000 with LM + Vespa + Phoenix.
Each test exercises the full HTTP round-trip through the actual ASGI app.

Features tested:
1. Deep research agent — decompose → search → synthesize via runtime API
2. Annotation queue — GET/POST queue endpoints via runtime API
3. Content rails — blocked query returns error via routing agent
"""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import httpx
import pytest

from cogniverse_core.agents.rlm_options import RLMOptions
from cogniverse_core.common.tenant_utils import canonical_tenant_id
from tests.e2e.cluster import RUNTIME, TENANT_ID
from tests.e2e.conftest import GATEWAY_VIDEO_QUERIES, expected_gateway_routing
from tests.e2e.loop_probe import LoopProbe, assert_loop_served


def _replayed_workflow_events(workflow_id: str) -> list[dict]:
    """A finished workflow's task events, replayed from the start up to and
    including its terminal event."""
    events: list[dict] = []
    with httpx.stream(
        "GET", f"{RUNTIME}/events/workflows/{workflow_id}", timeout=60.0
    ) as stream:
        assert stream.status_code == 200, stream.read()[:500]
        for line in stream.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line.removeprefix("data: "))
            if event.get("type") == "connected":
                assert event["task_id"] == workflow_id, event
                continue
            events.append(event)
            if event["event_type"] in ("complete", "error") or event.get("state") in (
                "failed",
                "cancelled",
            ):
                break
    return events


@pytest.mark.e2e
class TestDeepResearchE2E:
    """Deep research agent through the runtime HTTP API."""

    def test_deep_research_returns_structured_report(self):
        """POST /agents/deep_research_agent/process → structured research output."""
        # Deep research chains 3 DSPy calls (decompose → evaluate → synthesize)
        # and each is 60-80s on CPU-served LM, so the 180s default was tight.
        query = "What visual patterns appear in outdoor activity videos?"
        with httpx.Client(base_url=RUNTIME, timeout=600.0) as client:
            resp = client.post(
                "/agents/deep_research_agent/process",
                json={
                    "agent_name": "deep_research_agent",
                    "query": query,
                    "context": {"tenant_id": TENANT_ID, "max_iterations": 1},
                },
            )

        assert resp.status_code == 200, (
            f"Expected 200, got {resp.status_code}: {resp.text[:500]}"
        )
        data = resp.json()
        assert set(data) == {
            "status",
            "agent",
            "message",
            "result",
            "answer",
            "workflow_id",
        }, data
        # The run reports progress as task events under the id it returns.
        events = _replayed_workflow_events(data["workflow_id"])
        assert events, data["workflow_id"]
        assert {event["task_id"] for event in events} == {data["workflow_id"]}
        assert {event["tenant_id"] for event in events} == {TENANT_ID}
        assert events[-1]["event_type"] == "complete", events[-1]
        assert events[-1]["result"] == {"status": "success"}, events[-1]
        assert events[-1]["summary"] == data["message"], events[-1]
        # The dispatch envelope carries the canonical answer text; for this
        # agent it is the output's summary field.
        assert data["answer"] == data["result"]["summary"]
        assert data["status"] == "success"
        assert data["agent"] == "deep_research_agent"
        assert data["message"] == f"Research complete for '{query}'"

        # DeepResearchOutput.model_dump(): the summary, the sub-questions and
        # the confidence are LM-chosen and bounded structurally; the evidence
        # rows are one search per sub-question in decomposition order, so the
        # first iteration's rows are pinned to the sub-question list exactly.
        result = data["result"]
        assert set(result) == {
            "summary",
            "sub_questions",
            "evidence",
            "citations",
            "iterations_used",
            "gaps_remaining",
            "confidence",
            "rlm_synthesis",
            "rlm_telemetry",
            "attachment_failures",
            "attachments_degraded",
        }, result
        assert result["attachment_failures"] == []
        assert result["attachments_degraded"] is False
        assert len(result["summary"]) > 50, (
            f"Summary too short ({len(result['summary'])} chars)"
        )
        assert len(result["sub_questions"]) >= 2, (
            f"Expected >=2 sub-questions, got {result['sub_questions']}"
        )
        assert len(result["sub_questions"]) <= 5, result["sub_questions"]
        # max_iterations=1: exactly one search per sub-question, in order.
        assert result["iterations_used"] == 1, result["iterations_used"]
        assert len(result["evidence"]) == len(result["sub_questions"]), result[
            "evidence"
        ]
        assert [row["question"] for row in result["evidence"]] == result[
            "sub_questions"
        ], result["evidence"]
        sub_question_count = len(result["sub_questions"])
        assert [
            row["question"] for row in result["evidence"][:sub_question_count]
        ] == result["sub_questions"], result["evidence"]
        for row in result["evidence"]:
            assert set(row) <= {"question", "results", "source", "error"}, row
            assert row["source"] == "search", row
            assert isinstance(row["results"], list), row
        assert result["confidence"] > 0.0
        assert result["confidence"] <= 1.0, result["confidence"]
        assert result["rlm_synthesis"] is None, result
        assert result["rlm_telemetry"] is None, result


@pytest.mark.e2e
class TestAnnotationQueueE2E:
    """Annotation queue REST endpoints through the runtime."""

    def test_queue_lifecycle_via_api(self):
        """Enqueue one owned request → pending → assign → complete → gone."""
        span_id = f"e2e-queue-{uuid.uuid4().hex}"
        timestamp = datetime.now(timezone.utc).replace(microsecond=0)
        request = {
            "span_id": span_id,
            "timestamp": timestamp.isoformat(),
            "query": "search for video clips of animals",
            "chosen_agent": "search_agent",
            "routing_confidence": 0.42,
            "outcome": "ambiguous",
            "priority": "medium",
            "reason": "e2e annotation queue lifecycle",
            "context": {"source": "test_queue_lifecycle_via_api"},
            "status": "pending",
            "assigned_to": None,
            "assigned_at": None,
            "sla_deadline": None,
            "completed_at": None,
            "label": None,
            "agent_type": "routing",
            "tenant_id": canonical_tenant_id(TENANT_ID),
        }
        owner = {"tenant_id": TENANT_ID}
        with httpx.Client(base_url=RUNTIME, timeout=60.0) as client:
            resp = client.get("/agents/annotations/queue", params=owner)
            assert resp.status_code == 200
            initial = resp.json()
            assert set(initial) == {"statistics", "pending", "assigned", "expired"}
            assert set(initial["statistics"]) == {"total", "by_status", "by_priority"}
            initial_total = initial["statistics"]["total"]
            absent = client.get(f"/agents/annotations/queue/{span_id}", params=owner)
            assert absent.status_code == 404, absent.text[:300]

            enqueue = client.post(
                "/agents/annotations/queue/enqueue",
                params=owner,
                json={"requests": [request]},
            )
            assert enqueue.status_code == 200, enqueue.text[:300]
            assert enqueue.json() == {
                "enqueued": 1,
                "skipped": 0,
                "queue_total": initial_total + 1,
            }

            resp = client.get("/agents/annotations/queue", params=owner)
            assert resp.status_code == 200
            data = resp.json()
            assert data["statistics"]["total"] == initial_total + 1
            item = client.get(f"/agents/annotations/queue/{span_id}", params=owner)
            assert item.status_code == 200, item.text[:300]
            assert item.json() == request, item.json()
            foreign = client.get(
                f"/agents/annotations/queue/{span_id}",
                params={"tenant_id": f"e2eother{uuid.uuid4().hex[:8]}:main"},
            )
            assert (foreign.status_code, foreign.json()) == (
                404,
                {"detail": f"Span {span_id} not in queue"},
            )

            assign = client.post(
                f"/agents/annotations/queue/{span_id}/assign",
                params=owner,
                json={"reviewer": "e2e-reviewer", "sla_hours": 1},
            )
            assert assign.status_code == 200, assign.text[:300]
            assigned = assign.json()
            assert set(assigned) == {"status", "annotation"}
            assert assigned["status"] == "assigned"
            assert assigned["annotation"]["span_id"] == span_id
            assert assigned["annotation"]["status"] == "assigned"
            assert assigned["annotation"]["assigned_to"] == "e2e-reviewer"
            assert datetime.fromisoformat(assigned["annotation"]["assigned_at"])
            assert datetime.fromisoformat(assigned["annotation"]["sla_deadline"])

            complete = client.post(
                f"/agents/annotations/queue/{span_id}/complete",
                params=owner,
                json={"reasoning": "e2e lifecycle", "annotator": "e2e"},
            )
            assert complete.status_code == 200, complete.text[:300]
            completed = complete.json()
            assert set(completed) == {"status", "persisted", "annotation"}
            assert completed["status"] == "completed"
            assert completed["persisted"] is False
            assert completed["annotation"]["span_id"] == span_id
            assert completed["annotation"]["status"] == "completed"
            assert completed["annotation"]["label"] is None
            assert datetime.fromisoformat(completed["annotation"]["completed_at"])
            item = client.get(f"/agents/annotations/queue/{span_id}", params=owner)
            assert item.status_code == 200, item.text[:300]
            assert item.json() == completed["annotation"], item.json()

            resp = client.get("/agents/annotations/queue", params=owner)
            assert resp.status_code == 200
            final = resp.json()
            assert span_id not in {r["span_id"] for r in final["pending"]}
            assert span_id not in {r["span_id"] for r in final["assigned"]}

    def test_assign_nonexistent_returns_404(self):
        owner = {"tenant_id": TENANT_ID}
        with httpx.Client(base_url=RUNTIME, timeout=10.0) as client:
            resp = client.post(
                "/agents/annotations/queue/nonexistent-span-id/assign",
                params=owner,
                json={"reviewer": "test"},
            )
            assert resp.status_code == 404

    def test_complete_nonexistent_returns_404(self):
        owner = {"tenant_id": TENANT_ID}
        with httpx.Client(base_url=RUNTIME, timeout=10.0) as client:
            resp = client.post(
                "/agents/annotations/queue/nonexistent-span-id/complete",
                params=owner,
                json={"label": "correct_routing"},
            )
            assert resp.status_code == 404


# The smallest budget the shipped options model accepts. Anything below it is
# refused by RLMOptions, so this is the tightest deadline a caller can set.
RLM_TIMEOUT_SECONDS = next(
    constraint.ge
    for constraint in RLMOptions.model_fields["timeout_seconds"].metadata
    if hasattr(constraint, "ge")
)


@pytest.mark.e2e
class TestRLMOptionsDoNotFreezeTheReplica:
    """An `rlm` turn runs off the serving loop and stops at its deadline."""

    def test_an_expired_rlm_budget_is_reported_and_the_replica_keeps_serving(self):
        query = "What visual patterns appear in outdoor activity videos?"
        neighbour_query = GATEWAY_VIDEO_QUERIES[0]

        def _neighbour() -> httpx.Response:
            return httpx.post(
                f"{RUNTIME}/agents/gateway_agent/process",
                json={
                    "agent_name": "gateway_agent",
                    "query": neighbour_query,
                    "context": {"tenant_id": TENANT_ID},
                    "top_k": 3,
                },
                timeout=900.0,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            probe = LoopProbe()
            probe.__enter__()
            neighbour = pool.submit(_neighbour)
            research = pool.submit(
                lambda: httpx.post(
                    f"{RUNTIME}/agents/deep_research_agent/process",
                    json={
                        "agent_name": "deep_research_agent",
                        "query": query,
                        "context": {"tenant_id": TENANT_ID, "max_iterations": 1},
                        "rlm": {
                            "enabled": True,
                            "timeout_seconds": RLM_TIMEOUT_SECONDS,
                            "cache": False,
                        },
                    },
                    timeout=900.0,
                )
            )
            response = research.result()
            neighbour_response = neighbour.result()
            served = probe.stop()

        assert response.status_code == 200, response.text[:500]
        data = response.json()
        assert data["status"] == "success", data
        assert data["agent"] == "deep_research_agent", data
        result = data["result"]
        # The budget expired inside the REPL loop, so no synthesis was
        # produced and the turn says which failure stopped it rather than
        # reporting a completed synthesis.
        assert result["rlm_synthesis"] is None, result
        assert result["rlm_telemetry"] == {
            "rlm_enabled": False,
            "rlm_attempted": True,
            "rlm_error": (f"RLM processing exceeded timeout of {RLM_TIMEOUT_SECONDS}s"),
        }, result["rlm_telemetry"]

        assert_loop_served(served)

        assert neighbour_response.status_code == 200, neighbour_response.text[:400]
        neighbour_body = neighbour_response.json()
        assert neighbour_body["status"] == "success", neighbour_body
        gw = neighbour_body["gateway"]
        assert (gw["complexity"], gw["routed_to"]) == expected_gateway_routing(
            neighbour_query, gw
        ), gw
