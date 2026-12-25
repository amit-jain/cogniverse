"""A running request is steered through its session's messages.

``POST /agents/{agent}/message`` reaches the session of a request the
gateway answers with more than its routed search; ``GET
/agents/{agent}/sessions/{id}`` says whether that session accepts messages.
"""

from __future__ import annotations

import os
import threading
import time
import uuid

import httpx
import pytest

from tests.e2e.cluster import PLANNED_PROCESS_TIMEOUT_S

RUNTIME_BASE = os.environ.get(
    "COGNIVERSE_RUNTIME_BASE",
    "http://localhost:33000",
)

pytestmark = [pytest.mark.e2e]


# --------------------------------------------------------------------- #
# 404 with exact detail when session never existed                       #
# --------------------------------------------------------------------- #


def test_post_message_unknown_session_returns_404_with_exact_detail():
    with httpx.Client(timeout=5.0) as c:
        resp = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "session_id": "e2e-never-existed",
                "tenant_id": "flywheel_org:production",
                "role": "user",
                "content": "hi",
                "tags": [],
            },
        )
    assert resp.status_code == 404
    # Exact match against the live runtime's response — this is the
    # contract the unit-test suite locks too. Drift between the two
    # surfaces means the live deployment doesn't match the contract.
    assert resp.json()["detail"] == "session 'e2e-never-existed' not active"


# --------------------------------------------------------------------- #
# GET session 404 mirrors the same detail                                #
# --------------------------------------------------------------------- #


def test_get_session_unknown_returns_404_with_exact_detail():
    with httpx.Client(timeout=5.0) as c:
        resp = c.get(
            f"{RUNTIME_BASE}/agents/gateway_agent/sessions/e2e-unknown",
            params={"tenant_id": "flywheel_org:production"},
        )
    assert resp.status_code == 404
    assert resp.json()["detail"] == "session 'e2e-unknown' not active"


# --------------------------------------------------------------------- #
# Past deadline → 400 at intake (no quiet drop)                          #
# --------------------------------------------------------------------- #


def test_post_message_past_deadline_returns_400_with_field_and_value():
    past_ms = int(time.time() * 1000) - 5_000
    with httpx.Client(timeout=5.0) as c:
        resp = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "session_id": "e2e-any",
                "tenant_id": "flywheel_org:production",
                "role": "user",
                "content": "stale",
                "tags": [],
                "deadline_ms": past_ms,
            },
        )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "deadline_ms" in detail
    assert str(past_ms) in detail


# --------------------------------------------------------------------- #
# Invalid role → 422 with field locator                                  #
# --------------------------------------------------------------------- #


def test_post_message_invalid_role_returns_422():
    with httpx.Client(timeout=5.0) as c:
        resp = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "session_id": "e2e-any",
                "role": "wizard",  # not in {user, system, agent}
                "content": "hi",
                "tags": [],
            },
        )
    assert resp.status_code == 422
    locs = [tuple(item["loc"]) for item in resp.json()["detail"]]
    assert ("body", "role") in locs


# --------------------------------------------------------------------- #
# Empty session_id → 422                                                  #
# --------------------------------------------------------------------- #


def test_post_message_empty_session_id_returns_422():
    with httpx.Client(timeout=5.0) as c:
        resp = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "session_id": "",
                "role": "user",
                "content": "hi",
                "tags": [],
            },
        )
    assert resp.status_code == 422
    locs = [tuple(item["loc"]) for item in resp.json()["detail"]]
    assert ("body", "session_id") in locs


# --------------------------------------------------------------------- #
# Missing session_id field → 422                                          #
# --------------------------------------------------------------------- #


def test_post_message_missing_session_id_returns_422():
    with httpx.Client(timeout=5.0) as c:
        resp = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "tenant_id": "flywheel_org:production",
                "role": "user",
                "content": "hi",
                "tags": [],
            },
        )
    assert resp.status_code == 422
    locs = [tuple(item["loc"]) for item in resp.json()["detail"]]
    assert ("body", "session_id") in locs


# --------------------------------------------------------------------- #
# A request the gateway plans, steered while it runs                     #
# --------------------------------------------------------------------- #

TENANT = "flywheel_org:production"
PLANNED_QUERY = "find me detailed analysis of deep learning architectures"
NOT_ACTIVE = "session {!r} not active"


def _gateway_process(*, query: str, session_id: str, tenant_id: str) -> dict:
    """The gateway's reply to ``query`` asked in ``session_id``, with an
    answer always written so the request runs in steps."""
    with httpx.Client(timeout=PLANNED_PROCESS_TIMEOUT_S) as c:
        resp = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/process",
            json={
                "agent_name": "gateway_agent",
                "query": query,
                "context": {"tenant_id": tenant_id, "answer": "always"},
                "top_k": 5,
                "session_id": session_id,
            },
        )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _post_message(
    *, session_id: str, tenant_id: str, content: str, tags: list[str]
) -> httpx.Response:
    with httpx.Client(timeout=10.0) as c:
        return c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "session_id": session_id,
                "tenant_id": tenant_id,
                "role": "user",
                "content": content,
                "tags": tags,
            },
        )


def _session(session_id: str, tenant_id: str) -> httpx.Response:
    with httpx.Client(timeout=5.0) as c:
        return c.get(
            f"{RUNTIME_BASE}/agents/gateway_agent/sessions/{session_id}",
            params={"tenant_id": tenant_id},
        )


class _Asked:
    """One gateway request running beside the test."""

    def __init__(self, query: str, session_id: str, tenant_id: str) -> None:
        self.session_id, self.tenant_id = session_id, tenant_id
        self.reply: dict = {}
        self.error: list[BaseException] = []
        self._thread = threading.Thread(target=self._run, args=(query,), daemon=True)
        self._thread.start()

    def _run(self, query: str) -> None:
        try:
            self.reply = _gateway_process(
                query=query, session_id=self.session_id, tenant_id=self.tenant_id
            )
        except BaseException as exc:
            self.error.append(exc)

    def wait_active(self) -> dict:
        """The session's metadata once the request has opened it."""
        deadline = time.time() + 120
        while time.time() < deadline:
            assert self.error == [], self.error
            resp = _session(self.session_id, self.tenant_id)
            if resp.status_code == 200:
                return resp.json()
            assert self._thread.is_alive(), (
                f"the request ended without opening session {self.session_id}: "
                f"{self.reply}"
            )
            time.sleep(0.05)
        raise AssertionError(f"session {self.session_id} was not opened in 120 s")

    def finished(self) -> dict:
        self._thread.join(timeout=PLANNED_PROCESS_TIMEOUT_S + 30)
        assert not self._thread.is_alive(), "the request did not finish"
        assert self.error == [], self.error
        return self.reply


def test_a_request_nothing_was_sent_to_reports_no_steering():
    session_id = f"e2e-unsteered-{uuid.uuid4().hex[:8]}"
    asked = _Asked(PLANNED_QUERY, session_id, TENANT)

    active = asked.wait_active()
    reply = asked.finished()

    assert set(active) == {"session_id", "tenant_id", "created_at"}, active
    assert (active["session_id"], active["tenant_id"]) == (session_id, TENANT)
    assert reply["status"] == "success", reply
    assert "steering" not in reply, reply["steering"]
    ended = _session(session_id, TENANT)
    assert (ended.status_code, ended.json()["detail"]) == (
        404,
        NOT_ACTIVE.format(session_id),
    )


def test_a_stop_sent_while_a_request_plans_ends_it_before_its_next_step():
    """The stop is read before the step that follows the plan: the report
    for a report request, else the written answer. A stop that arrives
    before the plan is asked for ends the request there."""
    session_id = f"e2e-stopped-{uuid.uuid4().hex[:8]}"
    asked = _Asked(PLANNED_QUERY, session_id, TENANT)

    asked.wait_active()
    told = _post_message(
        session_id=session_id, tenant_id=TENANT, content="", tags=["stop"]
    )
    reply = asked.finished()

    assert told.status_code == 202, told.text
    assert set(told.json()) == {"message_id", "queued_at"}, told.json()
    gw = reply["gateway"]
    assert gw["complexity"] == "complex", gw
    if "plan" not in reply:
        stopped_before = "search_plan"
    elif gw["generation_type"] == "detailed_report":
        stopped_before = "detailed_report"
    else:
        stopped_before = "written_answer"
    assert reply["steering"] == {
        "exit_reason": "user_stop",
        "stopped_before": stopped_before,
        "applied": [],
    }, reply
    assert "written" not in reply, reply["written"]
    assert reply["results_count"] == len(reply["results"]), reply
    ended = _session(session_id, TENANT)
    assert (ended.status_code, ended.json()["detail"]) == (
        404,
        NOT_ACTIVE.format(session_id),
    )


def test_another_tenant_cannot_reach_an_active_session():
    session_id = f"e2e-xtenant-{uuid.uuid4().hex[:8]}"
    asked = _Asked(PLANNED_QUERY, session_id, TENANT)

    asked.wait_active()
    told = _post_message(
        session_id=session_id, tenant_id="wrong-tenant", content="probe", tags=[]
    )
    peeked = _session(session_id, "wrong-tenant")
    still_active = _session(session_id, TENANT)
    reply = asked.finished()

    assert still_active.status_code == 200, still_active.text
    assert (told.status_code, told.json()["detail"]) == (
        404,
        NOT_ACTIVE.format(session_id),
    )
    assert (peeked.status_code, peeked.json()["detail"]) == (
        404,
        NOT_ACTIVE.format(session_id),
    )
    assert "steering" not in reply, reply["steering"]
