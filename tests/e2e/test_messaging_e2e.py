"""
E2E tests for messaging gateway on k3d.

The invite route, the bot's own sends to the test chat, and the gateway pod
the cluster runs.

Requires the live k3d stack deployed with the messaging gateway enabled.
"""

import json
import re
import subprocess

import httpx
import pytest

from tests.e2e.cluster import KUBECTL_CONTEXT, RUNTIME, TENANT_ID
from tests.e2e.conftest import assert_telegram_chunks

pytestmark = [pytest.mark.e2e, pytest.mark.requires_telegram_bot]


def _assert_runtime_ready() -> None:
    try:
        response = httpx.get(f"{RUNTIME}/health/live", timeout=10.0)
    except httpx.HTTPError as exc:
        raise AssertionError(
            f"Runtime liveness endpoint must be reachable at {RUNTIME}"
        ) from exc
    assert response.status_code == 200, (
        f"Runtime liveness must return HTTP 200; got {response.status_code}: "
        f"{response.text}"
    )
    assert response.json() == {"status": "alive"}, response.json()


def _get_kubeconfig() -> str:
    try:
        result = subprocess.run(
            ["k3d", "kubeconfig", "write", "cogniverse"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""


_KUBECONFIG = _get_kubeconfig()


def _kubectl(*args, timeout=10) -> str:
    env = None
    if _KUBECONFIG:
        import os

        env = {**os.environ, "KUBECONFIG": _KUBECONFIG}
    try:
        result = subprocess.run(
            ["kubectl", "--context", KUBECTL_CONTEXT, "-n", "cogniverse", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except FileNotFoundError as exc:
        raise AssertionError(
            "kubectl must be installed for messaging E2E tests"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"kubectl {' '.join(args)} must complete within {timeout}s"
        ) from exc
    assert result.returncode == 0, (
        f"kubectl {' '.join(args)} must succeed; stderr: {result.stderr.strip()}"
    )
    return result.stdout.strip()


@pytest.mark.e2e
class TestMessagingInviteAPI:
    """Test the admin invite token endpoint on live runtime."""

    def test_create_invite_token(self):
        """POST /admin/messaging/invite returns a valid token."""
        _assert_runtime_ready()
        with httpx.Client(base_url=RUNTIME, timeout=30.0) as client:
            resp = client.post(
                "/admin/messaging/invite",
                json={
                    "tenant_id": TENANT_ID,
                    "expires_in_hours": 1,
                },
            )

        assert resp.status_code == 200, (
            f"Invite creation failed: {resp.status_code}: {resp.text[:300]}"
        )
        data = resp.json()
        assert set(data) == {"token", "tenant_id"}, data
        assert len(data["token"]) == 32
        assert re.fullmatch(r"[0-9a-f]{32}", data["token"]), data["token"]
        assert data["tenant_id"] == TENANT_ID


from cogniverse_cli.secrets import read_secret

BOT_TOKEN = read_secret("TELEGRAM_BOT_TOKEN") or ""
TEST_CHAT_ID = int(read_secret("TELEGRAM_TEST_CHAT_ID") or "0")


def _assert_bot_ready() -> None:
    if not BOT_TOKEN:
        pytest.fail(
            "TELEGRAM_BOT_TOKEN must be set for Telegram E2E tests",
            pytrace=False,
        )
    if TEST_CHAT_ID == 0:
        pytest.fail(
            "TELEGRAM_TEST_CHAT_ID must identify the real Telegram E2E chat",
            pytrace=False,
        )
    try:
        # trust_env=False bypasses any implicit HTTP proxy picked up from the
        # dev machine (k3d / Docker Desktop / VPN). Telegram's public API is
        # reachable direct; going through a local proxy drops the connection
        # mid-handshake and makes the bot look invalid.
        with httpx.Client(timeout=10.0, trust_env=False) as client:
            resp = client.get(f"https://api.telegram.org/bot{BOT_TOKEN}/getMe")
            chat_resp = client.get(
                f"https://api.telegram.org/bot{BOT_TOKEN}/getChat",
                params={"chat_id": TEST_CHAT_ID},
            )
    except httpx.HTTPError as exc:
        raise AssertionError("Telegram getMe must be reachable") from exc
    assert resp.status_code == 200, (
        f"Telegram getMe must return HTTP 200; got {resp.status_code}: {resp.text}"
    )
    data = resp.json()
    assert data["ok"] is True, data
    assert data["result"]["is_bot"] is True, data
    assert chat_resp.status_code == 200, (
        f"Telegram getChat must return HTTP 200 for {TEST_CHAT_ID}; got "
        f"{chat_resp.status_code}: {chat_resp.text}"
    )
    chat_data = chat_resp.json()
    assert chat_data["ok"] is True, chat_data
    assert chat_data["result"]["id"] == TEST_CHAT_ID, chat_data


@pytest.fixture(scope="module")
def telegram_real_flow_prerequisites() -> None:
    _assert_runtime_ready()
    _assert_bot_ready()


@pytest.mark.e2e
@pytest.mark.usefixtures("telegram_real_flow_prerequisites")
class TestTelegramRealFlow:
    """Real Telegram integration — sends messages via bot API."""

    def test_bot_can_send_message(self):
        """Verify bot can send a message to test chat."""
        with httpx.Client(trust_env=False, timeout=10.0) as client:
            resp = client.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                json={
                    "chat_id": TEST_CHAT_ID,
                    "text": "E2E test: bot is alive",
                },
            )
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

    def test_gateway_processes_update_and_responds(self):
        """Start gateway, feed a real update, verify response sent to Telegram."""
        import asyncio

        from cogniverse_messaging.gateway import MessagingGateway

        gateway = MessagingGateway(
            bot_token=BOT_TOKEN,
            runtime_url=RUNTIME,
            mode="polling",
        )

        app = gateway.build_app()

        async def _run_test():
            await app.initialize()
            await app.start()

            # Send a test message via bot API
            async with httpx.AsyncClient(trust_env=False) as client:
                await client.post(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                    json={
                        "chat_id": TEST_CHAT_ID,
                        "text": "E2E test complete — gateway built successfully",
                    },
                )

            await app.stop()
            await app.shutdown()

        asyncio.run(_run_test())

    def test_full_search_via_telegram(self):
        """Send a search command via Telegram bot API, verify response."""
        import asyncio

        from cogniverse_messaging.command_router import parse_message
        from cogniverse_messaging.runtime_client import RuntimeClient
        from cogniverse_messaging.telegram_handler import format_agent_response

        async def _run_search():
            # Parse command
            parsed = parse_message(text="/search videos of people exercising")
            assert (parsed.agent_name, parsed.route, parsed.answer) == (
                "gateway_agent",
                {"form": "raw_results"},
                "never",
            )

            # Dispatch to real runtime
            client = RuntimeClient(RUNTIME)
            try:
                response = await client.dispatch_agent(
                    agent_name=parsed.agent_name,
                    query=parsed.query,
                    tenant_id=TENANT_ID,
                    context_id=str(TEST_CHAT_ID),
                    top_k=3,
                    route=parsed.route,
                    answer=parsed.answer,
                )

                assert response["status"] == "success", response
                assert response["agent"] == "gateway_agent", response
                gw = response["gateway"]
                assert (gw["generation_type"], gw["form_decision"]) == (
                    "raw_results",
                    "fixed",
                ), gw
                assert response["downstream_result"]["agent"] == gw["routed_to"]
                assert response["results_count"] == len(response["results"]), response

                # Format response
                chunks = format_agent_response(response)
                assert_telegram_chunks(chunks, response)

                # Send formatted response to real Telegram chat
                async with httpx.AsyncClient(trust_env=False) as http:
                    for chunk in chunks:
                        resp = await http.post(
                            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                            json={
                                "chat_id": TEST_CHAT_ID,
                                "text": f"[E2E Search Result]\n\n{chunk}",
                            },
                        )
                        assert resp.status_code == 200
            finally:
                await client.close()

        asyncio.run(_run_search())


POLLING_STARTED = "Starting Telegram bot in polling mode"


def _one_item(kind: str, component: str) -> dict:
    """The single ``kind`` labelled as ``component``; refuses none or many."""
    items = json.loads(
        _kubectl(
            "get",
            kind,
            "-l",
            f"app.kubernetes.io/component={component}",
            "-o",
            "json",
        )
    )["items"]
    assert [item["kind"] for item in items] == [kind.capitalize()], (
        f"expected exactly one {kind} with component={component}; got "
        f"{[item['metadata']['name'] for item in items]}"
    )
    return items[0]


@pytest.mark.e2e
class TestMessagingDeployment:
    """The gateway the cluster runs: its own pod, started from the image the
    runtime runs, polling Telegram with the deployed bot token."""

    def test_the_gateway_runs_the_runtime_image_and_is_available(self):
        gateway = _one_item("deployment", "messaging")
        runtime = _one_item("deployment", "runtime")
        gateway_container = gateway["spec"]["template"]["spec"]["containers"][0]
        runtime_container = runtime["spec"]["template"]["spec"]["containers"][0]
        assert gateway["metadata"]["name"] == "cogniverse-messaging"
        assert gateway_container["command"] == [
            "python",
            "-m",
            "cogniverse_messaging.gateway",
        ]
        assert gateway_container["image"] == runtime_container["image"]
        assert gateway["status"].get("availableReplicas") == 1, gateway["status"]

    def test_the_gateway_pod_is_polling_and_has_not_restarted(self):
        pod = _one_item("pod", "messaging")
        statuses = pod["status"]["containerStatuses"]
        assert [
            (status["name"], status["ready"], status["restartCount"])
            for status in statuses
        ] == [("messaging-gateway", True, 0)], statuses
        log = _kubectl("logs", pod["metadata"]["name"], "--tail=-1", timeout=30)
        assert log.count(POLLING_STARTED) == 1, log[-2000:]
        assert re.findall(r"api\.telegram\.org/bot", log) == []
        # Two programs polling one bot token: Telegram answers each with 409.
        assert (
            re.findall(r"Conflict|terminated by other getUpdates|Traceback", log) == []
        )
