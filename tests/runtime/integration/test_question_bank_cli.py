"""The question bank: uploaded through the admin route into real Phoenix, read
back by the daily run, and sent one day's slice at a time to the gateway.

The gateway is a recording HTTP server on a real socket. Running the real
gateway would need every model the router and the answer writer serve, and
this run only depends on the route's request and reply.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import subprocess
import sys
import threading
import uuid
from datetime import date

import httpx
import pytest
from fastapi import FastAPI

from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
from cogniverse_agents.optimizer.question_bank import (
    QuestionBankMissingError,
    load_question_bank_rows,
)
from cogniverse_runtime.question_bank_cli import run_question_bank
from cogniverse_runtime.routers import admin
from cogniverse_telemetry_phoenix.provider import PhoenixProvider

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_vespa]

DAY = date(2026, 12, 8)
BANK = [
    {"question": f"question {index}", "set": "pages" if index % 2 else "videos"}
    for index in range(6)
]


def _slice(rows, day, count):
    """Day ``day``'s rows, worked out here rather than by the code under test."""
    start = (day.toordinal() * count) % len(rows)
    return [rows[(start + offset) % len(rows)] for offset in range(count)]


class _Gateway(http.server.BaseHTTPRequestHandler):
    received: list = []
    in_flight = 0
    most_in_flight = 0
    lock = threading.Lock()

    def _answer(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        with cls.lock:
            cls.received.append((self.path, body))
            cls.in_flight += 1
            cls.most_in_flight = max(cls.most_in_flight, cls.in_flight)
        threading.Event().wait(0.05)
        with cls.lock:
            cls.in_flight -= 1
        if "fails" in body["query"]:
            status, payload = 500, b'{"detail":"writer down"}'
        else:
            status = 200
            payload = json.dumps(
                {"gateway": {"routed_to": "search_agent"}, "answer": "ok"}
            ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_POST = _answer

    def log_message(self, *args):
        return


@pytest.fixture
def gateway():
    _Gateway.received = []
    _Gateway.in_flight = _Gateway.most_in_flight = 0
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.fixture
def admin_app(phoenix_container, monkeypatch):
    monkeypatch.setattr(admin, "_phoenix_endpoints", {})
    admin.set_phoenix_endpoints(
        phoenix_container["http_endpoint"], phoenix_container["grpc_endpoint"]
    )
    app = FastAPI()
    app.include_router(admin.router, prefix="/admin")
    return app


def _provider(phoenix_container, tenant_id):
    provider = PhoenixProvider()
    provider.initialize(
        {
            "tenant_id": tenant_id,
            "http_endpoint": phoenix_container["http_endpoint"],
            "grpc_endpoint": phoenix_container["grpc_endpoint"],
        }
    )
    return provider


async def _upload(app, tenant_id, rows):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runtime"
    ) as client:
        return await client.put(f"/admin/tenants/{tenant_id}/question_bank", json=rows)


def _tenant():
    return f"bank{uuid.uuid4().hex[:8]}:bench"


def _sent_rows(result):
    return [
        {key: q[key] for key in ("question", "set", "status", "routed_to", "error")}
        for q in result["questions"]
    ]


class TestQuestionBank:
    @pytest.mark.asyncio
    async def test_an_uploaded_bank_is_the_bank_the_daily_run_reads(
        self, admin_app, phoenix_container
    ):
        tenant_id = _tenant()
        uploaded = [
            {
                "question": " What does a compiler do? ",
                "set": "pages",
                "expected": ["p1"],
            },
            {"question": "Who lifts the barbell?", "set": " videos "},
        ]

        response = await _upload(admin_app, tenant_id, uploaded)

        assert response.status_code == 200, response.text
        assert {k: v for k, v in response.json().items() if k != "active"} == {
            "tenant_id": tenant_id,
            "row_count": 2,
            "version": 1,
        }
        loaded = await load_question_bank_rows(
            ArtifactManager(_provider(phoenix_container, tenant_id), tenant_id)
        )
        assert loaded == [
            {
                "question": "What does a compiler do?",
                "set": "pages",
                "expected": ["p1"],
            },
            {"question": "Who lifts the barbell?", "set": "videos"},
        ]

    @pytest.mark.asyncio
    async def test_a_bank_that_repeats_a_question_is_refused_and_not_stored(
        self, admin_app, phoenix_container
    ):
        tenant_id = _tenant()
        response = await _upload(
            admin_app,
            tenant_id,
            [{"question": "Where?", "set": "a"}, {"question": "where?", "set": "b"}],
        )

        assert (response.status_code, response.json()) == (
            400,
            {"detail": "question_bank row 2 repeats the question of row 1: 'where?'"},
        )
        with pytest.raises(QuestionBankMissingError):
            await load_question_bank_rows(
                ArtifactManager(_provider(phoenix_container, tenant_id), tenant_id)
            )

    @pytest.mark.asyncio
    async def test_a_day_sends_its_slice_through_the_gateway_one_at_a_time(
        self, admin_app, phoenix_container, gateway
    ):
        tenant_id = _tenant()
        assert (await _upload(admin_app, tenant_id, BANK)).status_code == 200

        result = await run_question_bank(
            tenant_id=tenant_id,
            runtime_url=gateway,
            count=4,
            day=DAY,
            timeout_s=30,
            telemetry_provider=_provider(phoenix_container, tenant_id),
        )

        expected = _slice(BANK, DAY, 4)
        assert _Gateway.received == [
            (
                "/agents/gateway_agent/process",
                {
                    "agent_name": "gateway_agent",
                    "query": row["question"],
                    "context": {"tenant_id": tenant_id},
                },
            )
            for row in expected
        ]
        assert _Gateway.most_in_flight == 1
        assert {k: v for k, v in result.items() if k != "questions"} == {
            "tenant_id": tenant_id,
            "day": "2026-12-08",
            "bank_size": 6,
            "sent": 4,
            "answered": 4,
            "failed": [],
        }
        assert _sent_rows(result) == [
            {
                "question": row["question"],
                "set": row["set"],
                "status": 200,
                "routed_to": "search_agent",
                "error": None,
            }
            for row in expected
        ]

    @pytest.mark.asyncio
    async def test_a_failing_question_is_named_and_the_rest_still_go(
        self, admin_app, phoenix_container, gateway
    ):
        tenant_id = _tenant()
        bank = [
            {"question": "first", "set": "a"},
            {"question": "this one fails", "set": "a"},
            {"question": "third", "set": "b"},
        ]
        assert (await _upload(admin_app, tenant_id, bank)).status_code == 200

        result = await run_question_bank(
            tenant_id=tenant_id,
            runtime_url=gateway,
            count=3,
            day=DAY,
            timeout_s=30,
            telemetry_provider=_provider(phoenix_container, tenant_id),
        )

        assert sorted(body["query"] for _, body in _Gateway.received) == [
            "first",
            "third",
            "this one fails",
        ]
        assert (result["sent"], result["answered"], result["failed"]) == (
            3,
            2,
            [
                {
                    "question": "this one fails",
                    "error": 'HTTP 500: {"detail":"writer down"}',
                }
            ],
        )

    @pytest.mark.asyncio
    async def test_a_gateway_that_is_down_fails_every_question_with_its_error(
        self, admin_app, phoenix_container
    ):
        tenant_id = _tenant()
        assert (await _upload(admin_app, tenant_id, BANK[:2])).status_code == 200
        dead = "http://127.0.0.1:1"
        async with httpx.AsyncClient() as client:
            try:
                await client.post(f"{dead}/agents/gateway_agent/process", json={})
            except httpx.ConnectError as exc:
                refused = f"ConnectError: {exc}"

        result = await run_question_bank(
            tenant_id=tenant_id,
            runtime_url=dead,
            count=2,
            day=DAY,
            timeout_s=5,
            telemetry_provider=_provider(phoenix_container, tenant_id),
        )

        assert (result["sent"], result["answered"]) == (2, 0)
        assert [(q["status"], q["error"]) for q in result["questions"]] == [
            (None, refused),
            (None, refused),
        ]

    @pytest.mark.asyncio
    async def test_two_tenants_running_at_once_send_only_their_own_questions(
        self, admin_app, phoenix_container, gateway
    ):
        tenants = [_tenant(), _tenant()]
        banks = {
            tenant_id: [
                {"question": f"{tenant_id} asks {index}", "set": "s"}
                for index in range(5)
            ]
            for tenant_id in tenants
        }
        for tenant_id in tenants:
            assert (
                await _upload(admin_app, tenant_id, banks[tenant_id])
            ).status_code == 200

        results = await asyncio.gather(
            *(
                run_question_bank(
                    tenant_id=tenant_id,
                    runtime_url=gateway,
                    count=3,
                    day=DAY,
                    timeout_s=30,
                    telemetry_provider=_provider(phoenix_container, tenant_id),
                )
                for tenant_id in tenants
            )
        )

        for tenant_id, result in zip(tenants, results):
            expected = [row["question"] for row in _slice(banks[tenant_id], DAY, 3)]
            assert [
                body["query"]
                for _, body in _Gateway.received
                if body["context"]["tenant_id"] == tenant_id
            ] == expected
            assert [q["question"] for q in result["questions"]] == expected
        assert len(_Gateway.received) == 6

    @pytest.mark.asyncio
    async def test_a_tenant_without_a_bank_is_told_to_upload_one(
        self, phoenix_container, gateway
    ):
        tenant_id = _tenant()
        with pytest.raises(QuestionBankMissingError) as caught:
            await run_question_bank(
                tenant_id=tenant_id,
                runtime_url=gateway,
                count=3,
                day=DAY,
                timeout_s=30,
                telemetry_provider=_provider(phoenix_container, tenant_id),
            )

        assert caught.value.to_result() == {
            "status": "skipped",
            "reason": "question_bank_missing",
            "retryable": False,
            "error": f"question_bank is not configured for tenant {tenant_id}",
        }
        assert _Gateway.received == []


class TestStoreDown:
    """Phoenix refusing connections: the upload answers 503 naming the store,
    and the daily run fails as retryable instead of reading as no bank."""

    DEAD_HTTP, DEAD_GRPC = "http://127.0.0.1:1", "127.0.0.1:1"

    @pytest.mark.asyncio
    async def test_an_upload_to_a_store_that_is_down_answers_503(self, monkeypatch):
        monkeypatch.setattr(admin, "_phoenix_endpoints", {})
        admin.set_phoenix_endpoints(self.DEAD_HTTP, self.DEAD_GRPC)
        app = FastAPI()
        app.include_router(admin.router, prefix="/admin")
        tenant_id = _tenant()

        response = await _upload(app, tenant_id, BANK)

        detail = response.json()["detail"]
        assert (response.status_code, detail["error"], detail["message"]) == (
            503,
            "store_unavailable",
            "The question_bank store did not answer; retry.",
        )
        assert (detail["store"], detail["tenant_id"]) == ("question_bank", tenant_id)

    @pytest.mark.asyncio
    async def test_the_daily_run_against_a_store_that_is_down_fails_retryable(
        self, gateway
    ):
        from cogniverse_agents.optimizer.question_bank import (
            QuestionBankStoreUnavailableError,
        )

        tenant_id = _tenant()
        provider = PhoenixProvider()
        provider.initialize(
            {
                "tenant_id": tenant_id,
                "http_endpoint": self.DEAD_HTTP,
                "grpc_endpoint": self.DEAD_GRPC,
            }
        )

        with pytest.raises(QuestionBankStoreUnavailableError) as caught:
            await run_question_bank(
                tenant_id=tenant_id,
                runtime_url=gateway,
                count=3,
                day=DAY,
                timeout_s=30,
                telemetry_provider=provider,
            )

        assert caught.value.to_result() == {
            "status": "failed",
            "reason": "question_bank_store_unavailable",
            "retryable": True,
            "error": "question_bank store unavailable",
            "cause": {
                "type": "DatasetStoreUnavailableError",
                "message": f"dataset store at {self.DEAD_HTTP} could not answer for "
                f"blob 'dspy-config-{tenant_id}-question_bank': ConnectError: "
                "[Errno 111] Connection refused",
            },
        }
        assert _Gateway.received == []


class TestEntrypoint:
    def _run(self, phoenix_container, gateway, tenant_id):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "cogniverse_runtime.question_bank_cli",
                "--tenant-id",
                tenant_id,
                "--runtime-url",
                gateway,
                "--phoenix-url",
                phoenix_container["http_endpoint"],
                "--phoenix-grpc",
                phoenix_container["grpc_endpoint"],
                "--count",
                "2",
                "--day",
                "2026-12-08",
            ],
            capture_output=True,
            text=True,
            env=dict(os.environ),
            timeout=300,
        )

    @pytest.mark.asyncio
    async def test_the_daily_run_exits_by_whether_every_question_was_answered(
        self, admin_app, phoenix_container, gateway
    ):
        answered, failing, missing = _tenant(), _tenant(), _tenant()
        assert (
            await _upload(
                admin_app,
                answered,
                [{"question": "a", "set": "s"}, {"question": "b", "set": "s"}],
            )
        ).status_code == 200
        assert (
            await _upload(
                admin_app,
                failing,
                [{"question": "this fails", "set": "s"}, {"question": "b", "set": "s"}],
            )
        ).status_code == 200

        ok = self._run(phoenix_container, gateway, answered)
        bad = self._run(phoenix_container, gateway, failing)
        none = self._run(phoenix_container, gateway, missing)

        assert ok.returncode == 0, ok.stderr
        summary = json.loads(ok.stdout)
        assert (summary["tenant_id"], summary["sent"], summary["answered"]) == (
            answered,
            2,
            2,
        )
        assert [
            line.split(" - ", 1)[1]
            for line in ok.stderr.splitlines()
            if " - cogniverse_runtime.question_bank_cli - INFO - Sent " in line
        ] == [
            "cogniverse_runtime.question_bank_cli - INFO - Sent 2 questions for "
            "2026-12-08: 2 answered, 0 failed"
        ]
        assert bad.returncode == 1, bad.stderr
        assert json.loads(bad.stdout)["failed"] == [
            {"question": "this fails", "error": 'HTTP 500: {"detail":"writer down"}'}
        ]
        assert none.returncode == 1, none.stderr
        assert json.loads(none.stdout) == {
            "status": "skipped",
            "reason": "question_bank_missing",
            "retryable": False,
            "error": f"question_bank is not configured for tenant {missing}",
        }
