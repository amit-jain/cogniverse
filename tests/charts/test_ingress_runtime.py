"""Exercise rendered ingress paths through nginx and Traefik to the runtime."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import yaml

from tests.utils.web_image import build_web_image, run_web_container

REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "charts/cogniverse"
TENANT = "prodfixclients:ingress"


def _documents(profile, *settings):
    command = ["helm", "template", "cogniverse", str(CHART), "-f", str(CHART / profile)]
    for setting in (
        "runtime.qualityMonitor.tenantId=ingress-test",
        "minio.rootPassword=ingress-test-password",
        "phoenix.postgres.auth.password=ingress-test-password",
        "redis.auth.password=ingress-test-password",
        "openshell.server.sshHandshakeSecret=ingress-test-secret",
        *settings,
    ):
        command.extend(["--set", setting])
    rendered = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert rendered.returncode == 0, rendered.stderr
    return list(yaml.safe_load_all(rendered.stdout))


def _render(profile, *settings):
    documents = _documents(profile, *settings)
    ingress = next(doc for doc in documents if doc and doc["kind"] == "Ingress")
    return ingress, _container_env(documents, "runtime")


def _container_env(documents, name):
    deployment = next(
        doc
        for doc in documents
        if doc
        and doc["kind"] == "Deployment"
        and doc["metadata"]["name"] == f"cogniverse-{name}"
    )
    container = next(
        item
        for item in deployment["spec"]["template"]["spec"]["containers"]
        if item["name"] == name
    )
    return {item["name"]: item.get("value") for item in container["env"]}


@pytest.mark.parametrize("profile", ["values.prod.yaml", "values.k3s.yaml"])
def test_runtime_mount_matches_ingress_prefix(profile):
    ingress, env = _render(profile)
    paths = ingress["spec"]["rules"][0]["http"]["paths"]
    assert [(item["path"], item["pathType"]) for item in paths] == [
        ("/api", "Prefix"),
        ("/", "Prefix"),
    ]
    assert env.get("COGNIVERSE_ROOT_PATH") == "/api"


def test_runtime_mount_follows_configured_ingress_prefix():
    _, env = _render("values.k3s.yaml", "ingress.hosts[0].paths[0].path=/service")
    assert env.get("COGNIVERSE_ROOT_PATH") == "/service"


def test_runtime_mount_rejects_multiple_public_prefixes():
    with pytest.raises(
        AssertionError, match="runtime ingress paths must share one prefix"
    ):
        _render(
            "values.k3s.yaml",
            "ingress.hosts[1].host=another.local",
            "ingress.hosts[1].paths[0].path=/different",
            "ingress.hosts[1].paths[0].pathType=Prefix",
            "ingress.hosts[1].paths[0].service=runtime",
            "ingress.hosts[1].paths[0].port=8000",
        )


def test_runtime_mount_rejects_environment_override():
    with pytest.raises(
        AssertionError, match="COGNIVERSE_ROOT_PATH is derived from ingress paths"
    ):
        _render("values.k3s.yaml", "runtime.env.COGNIVERSE_ROOT_PATH=/different")


@pytest.mark.parametrize("root_path", ["/api", ""])
def test_runtime_mount_routes_with_asgi_transport(root_path):
    env = dict(os.environ, COGNIVERSE_ROOT_PATH=root_path)
    result = subprocess.run(
        [sys.executable, "-m", "tests.charts.test_ingress_runtime", "asgi"],
        env=env,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("profile", ["values.prod.yaml", "values.k3s.yaml"])
def test_in_cluster_callers_address_the_runtime_without_the_public_prefix(profile):
    documents = _documents(profile)
    assert _container_env(documents, "runtime")["COGNIVERSE_ROOT_PATH"] == "/api"
    assert (
        _container_env(documents, "web")["COGNIVERSE_RUNTIME_URL"]
        == "http://cogniverse-runtime:8000"
    )


@pytest.fixture(scope="module")
def a2a_redis_url():
    """Owned Redis for the shared A2A task store the runtime serves ``/a2a`` on."""
    port = _free_port()
    name = f"cogniverse-ingress-a2a-redis-{os.getpid()}-{uuid.uuid4().hex}"
    started = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            f"127.0.0.1:{port}:6379",
            "redis:7.4-alpine",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert started.returncode == 0, started.stderr
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            ping = subprocess.run(
                ["docker", "exec", name, "redis-cli", "ping"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if ping.stdout.strip() == "PONG":
                break
            time.sleep(0.25)
        else:
            raise AssertionError("A2A Redis did not become ready within 30s")
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)


async def _seed_a2a_task(redis_url, task):
    from cogniverse_runtime.a2a_task_store import RedisTaskStore

    store = await RedisTaskStore.from_url(redis_url, enforce_leases=False)
    try:
        await store.save(task)
    finally:
        await store.close()


def test_one_runtime_process_serves_the_public_prefix_and_the_bare_path(
    tmp_path, a2a_redis_url
):
    """Both entry points resolve every router and every mounted sub-app.

    The ingress forwards ``/api/...`` unrewritten while the web client, the CLI
    and the e2e suite reach the Service on the bare path, so the same process
    answers both shapes of every route.
    """
    from a2a.types import Task, TaskState, TaskStatus

    seeded = Task(
        id=f"ingress-task-{uuid.uuid4().hex}",
        context_id="ingress-context",
        status=TaskStatus(state=TaskState.input_required),
    )
    asyncio.run(_seed_a2a_task(a2a_redis_url, seeded))
    port = _free_port()
    env = dict(os.environ, COGNIVERSE_ROOT_PATH="/api")
    env.pop("REDIS_URL", None)
    with _process(
        [
            sys.executable,
            "-m",
            "tests.charts.test_ingress_runtime",
            str(port),
            a2a_redis_url,
        ],
        tmp_path / "runtime.log",
        env,
    ) as runtime:
        _wait_http(f"http://127.0.0.1:{port}/api/health/live", runtime)
        base = f"http://127.0.0.1:{port}"
        headers = {"Authorization": "Bearer ingress-test-key"}
        for prefix in ("/api", ""):
            live = httpx.get(f"{base}{prefix}/health/live", timeout=10)
            assert (prefix, live.status_code) == (prefix, 200)
            assert live.json() == {"status": "alive"}

            models = httpx.get(f"{base}{prefix}/v1/models", headers=headers, timeout=10)
            assert (prefix, models.status_code) == (prefix, 200)
            assert [item["id"] for item in models.json()["data"]] == [
                "cogniverse/search"
            ]

            card = httpx.get(
                f"{base}{prefix}/a2a/.well-known/agent-card.json", timeout=10
            )
            assert (prefix, card.status_code) == (prefix, 200)
            assert card.json()["name"] == "Cogniverse Runtime"
            assert [skill["id"] for skill in card.json()["skills"]] == ["search_agent"]

            rpc = httpx.post(
                f"{base}{prefix}/a2a/",
                json={
                    "jsonrpc": "2.0",
                    "id": "1",
                    "method": "nosuch/method",
                    "params": {},
                },
                timeout=10,
            )
            assert (prefix, rpc.status_code) == (prefix, 200)
            assert rpc.json() == {
                "jsonrpc": "2.0",
                "id": "1",
                "error": {"code": -32601, "message": "Method not found"},
            }

            # /a2a answers from the shared Redis task store production serves.
            stored = httpx.post(
                f"{base}{prefix}/a2a/",
                json={
                    "jsonrpc": "2.0",
                    "id": "2",
                    "method": "tasks/get",
                    "params": {"id": seeded.id},
                },
                timeout=10,
            )
            assert (prefix, stored.status_code) == (prefix, 200)
            assert stored.json() == {
                "jsonrpc": "2.0",
                "id": "2",
                "result": {
                    "id": seeded.id,
                    "contextId": "ingress-context",
                    "kind": "task",
                    "status": {"state": "input-required"},
                },
            }

            index = httpx.get(f"{base}{prefix}/", timeout=10)
            assert index.json()["docs"] == f"{prefix}/docs"
            docs = httpx.get(f"{base}{prefix}/docs", timeout=10)
            assert (prefix, docs.status_code) == (prefix, 200)
            assert f"url: '{prefix}/openapi.json'," in docs.text


def _free_port():
    return _free_ports(1)[0]


def _free_ports(count):
    with ExitStack() as held:
        sockets = [held.enter_context(socket.socket()) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


@contextmanager
def _process(command, log_path, env=None):
    with log_path.open("w") as output:
        process = subprocess.Popen(
            command, cwd=REPO, env=env, stdout=output, stderr=subprocess.STDOUT
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            print(f"\n{log_path.name}:\n{log_path.read_text()}")


class _ServerExited(AssertionError):
    pass


def _wait_http(url, process, headers=None, answer=None):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise _ServerExited(f"Server exited with {process.returncode}: {url}")
        try:
            response = httpx.get(url, headers=headers, timeout=1)
            if response.status_code == 200 and (
                answer is None or _json(response) == answer
            ):
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise AssertionError(f"Server did not become ready: {url}")


def _json(response):
    try:
        return response.json()
    except ValueError:
        return None


PROXY_STARTS = 3


@contextmanager
def _proxy(ingress, upstreams, directory, headers, pick_port=None):
    """Run the ingress's proxy on a port of its own and yield its URL.

    The port is free when it is picked and the proxy binds it a moment
    later, so another program can take it in between. The proxy counts as
    up only when the runtime answers through it, and a proxy that exits
    is started again on another port.
    """
    pick_port = pick_port or _free_port
    controller = ingress["spec"]["ingressClassName"]
    config = directory / ("nginx.conf" if controller == "nginx" else "traefik.yaml")
    for _ in range(PROXY_STARTS):
        port = pick_port()
        config.write_text(_proxy_config(ingress, upstreams, port))
        name = f"cogniverse-ingress-test-{os.getpid()}-{port}"
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "--network=host",
            "--memory=128m",
        ]
        if controller == "nginx":
            command.extend(
                ["-v", f"{config}:/etc/nginx/nginx.conf:ro", "nginx:1.27-alpine"]
            )
        else:
            command.extend(
                [
                    "-v",
                    f"{config}:/etc/traefik/dynamic.yaml:ro",
                    "traefik:v3.5",
                    f"--entrypoints.web.address=127.0.0.1:{port}",
                    "--providers.file.filename=/etc/traefik/dynamic.yaml",
                ]
            )
        url = f"http://127.0.0.1:{port}"
        with ExitStack() as stack:
            process = stack.enter_context(_process(command, directory / "proxy.log"))
            try:
                _wait_http(
                    url + "/api/health/live", process, headers, {"status": "alive"}
                )
            except _ServerExited:
                continue
            running = stack.pop_all()
        break
    else:
        raise AssertionError(
            f"The proxy exited on each of {PROXY_STARTS} ports:\n"
            + (directory / "proxy.log").read_text()
        )
    with running:
        try:
            _wait_http(url + "/", process, headers)
            yield url
        finally:
            removed = subprocess.run(
                ["docker", "rm", "-f", name], capture_output=True, text=True, timeout=30
            )
            assert removed.returncode == 0, removed.stderr


def _proxy_config(ingress, ports, listen_port):
    rule = ingress["spec"]["rules"][0]
    paths = rule["http"]["paths"]
    if ingress["spec"]["ingressClassName"] == "nginx":
        locations = []
        for path in paths:
            service = path["backend"]["service"]["name"]
            # Kubernetes Prefix matches a complete path element.
            prefix = path["path"].rstrip("/")
            match = f"~ ^{re.escape(prefix)}(?:/|$)" if prefix else "/"
            locations.append(
                f"location {match} {{ proxy_pass http://127.0.0.1:{ports[service]}; "
                "proxy_http_version 1.1; proxy_set_header Host $host; "
                "proxy_set_header Upgrade $http_upgrade; "
                'proxy_set_header Connection "upgrade"; }'
            )
        return (
            "events {}\nhttp { server { "
            f"listen {listen_port}; server_name {rule['host']}; "
            + "\n".join(locations)
            + " } }\n"
        )
    routers = {}
    services = {}
    for index, path in enumerate(paths):
        name = path["backend"]["service"]["name"]
        prefix = path["path"].rstrip("/")
        path_rule = (
            f"(Path(`{prefix}`) || PathPrefix(`{prefix}/`))"
            if prefix
            else "PathPrefix(`/`)"
        )
        routers[str(index)] = {
            "rule": f"Host(`{rule['host']}`) && {path_rule}",
            "service": name,
            "entryPoints": ["web"],
            "priority": len(prefix) + 1,
        }
        services[name] = {
            "loadBalancer": {"servers": [{"url": f"http://127.0.0.1:{ports[name]}"}]}
        }
    return yaml.safe_dump({"http": {"routers": routers, "services": services}})


@pytest.fixture(scope="module")
def web_image():
    return build_web_image()


@contextmanager
def _answering(port, body, content_type):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.mark.parametrize("profile", ["values.prod.yaml", "values.k3s.yaml"])
def test_a_proxy_whose_port_another_server_holds_starts_on_the_next(profile, tmp_path):
    ingress, _ = _render(profile)
    headers = {"Host": ingress["spec"]["rules"][0]["host"]}
    taken, upstream, free = _free_ports(3)
    picks = iter([taken, free])
    with (
        _answering(taken, b"<title>another server</title>", "text/html"),
        _answering(upstream, b'{"status": "alive"}', "application/json"),
    ):
        with _proxy(
            ingress,
            {"cogniverse-runtime": upstream, "cogniverse-web": upstream},
            tmp_path,
            headers,
            pick_port=lambda: next(picks),
        ) as url:
            assert url == f"http://127.0.0.1:{free}"
            answer = httpx.get(url + "/api/health/live", headers=headers)
            assert (answer.status_code, answer.json()) == (200, {"status": "alive"})
        held = httpx.get(f"http://127.0.0.1:{taken}/", headers=headers)
        assert held.text == "<title>another server</title>"


@pytest.fixture(params=["values.prod.yaml", "values.k3s.yaml"])
def ingress_stack(request, tmp_path, a2a_redis_url, web_image):
    ingress, env = _render(request.param)
    runtime_port, web_port = _free_ports(2)
    rule = ingress["spec"]["rules"][0]
    with ExitStack() as stack:
        runtime_env = dict(os.environ)
        runtime_env["COGNIVERSE_ROOT_PATH"] = env.get("COGNIVERSE_ROOT_PATH", "")
        runtime_env.pop("REDIS_URL", None)
        runtime = stack.enter_context(
            _process(
                [
                    sys.executable,
                    "-m",
                    "tests.charts.test_ingress_runtime",
                    str(runtime_port),
                    a2a_redis_url,
                ],
                tmp_path / "runtime.log",
                runtime_env,
            )
        )
        _wait_http(f"http://127.0.0.1:{runtime_port}/health/live", runtime)
        stack.enter_context(
            run_web_container(
                f"http://127.0.0.1:{runtime_port}",
                web_port,
                tag=web_image,
            )
        )
        headers = {"Host": rule["host"], "Authorization": "Bearer ingress-test-key"}
        url = stack.enter_context(
            _proxy(
                ingress,
                {"cogniverse-runtime": runtime_port, "cogniverse-web": web_port},
                tmp_path,
                headers,
            )
        )
        yield (
            url,
            headers,
            runtime,
            f"http://127.0.0.1:{runtime_port}",
            f"http://127.0.0.1:{web_port}",
        )


@pytest.mark.asyncio
async def test_ingress_serves_runtime_models_docs_and_the_web_client(ingress_stack):
    url, headers, _, _, web_url = ingress_stack
    async with httpx.AsyncClient(base_url=url, headers=headers) as client:
        response = await client.get("/api/health/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}
        before = int(time.time())
        models = await client.get("/api/v1/models")
        after = int(time.time())
        assert models.status_code == 200
        created = models.json()["data"][0]["created"]
        assert before <= created <= after
        assert models.json() == {
            "object": "list",
            "data": [
                {
                    "id": "cogniverse/search",
                    "object": "model",
                    "created": created,
                    "owned_by": "cogniverse",
                }
            ],
        }
        cancelled = await client.post(
            "/api/events/workflows/roundtrip/cancel",
            json={"reason": "operator request"},
        )
        assert cancelled.status_code == 200
        assert cancelled.json() == {
            "task_id": "roundtrip",
            "cancelled": True,
            "message": "Workflow roundtrip cancellation requested",
        }
        queue = await client.get("/api/events/queues/roundtrip")
        assert queue.json()["is_cancelled"] is True
        docs = await client.get("/api/docs")
        assert docs.status_code == 200
        assert "url: '/api/openapi.json'," in docs.text
        openapi = await client.get("/api/openapi.json")
        assert openapi.status_code == 200
        assert openapi.json()["servers"] == [{"url": "/api"}]
        page = await client.get("/")
        assert page.status_code == 200
        assert "<title>Cogniverse</title>" in page.text
        assert '<div id="root"></div>' in page.text
        health = await client.get("/healthz")
        assert health.json() == {"status": "ok"}
        # The web server's own API is outside the runtime's prefix, so the
        # ingress hands it to the web server, which relays the runtime's agent
        # list, where the runtime itself would answer 404.
        agents = await client.get("/ui-api/agents")
        direct = httpx.get(f"{web_url}/ui-api/agents", timeout=10)
        assert (agents.status_code, agents.json()) == (
            direct.status_code,
            direct.json(),
        )
        assert agents.status_code == 200
        assert agents.json() == {"agents": ["search_agent"]}


async def _subscriber_count(client, task, expected):
    deadline = time.monotonic() + 10
    count = None
    while time.monotonic() < deadline:
        response = await client.get(f"/api/events/queues/{task}")
        assert response.status_code == 200
        count = response.json()["subscriber_count"]
        if count == expected:
            break
        await asyncio.sleep(0.02)
    assert count == expected


@pytest.mark.asyncio
async def test_ingress_disconnect_cancels_only_its_concurrent_subscription(
    ingress_stack,
):
    url, headers, *_ = ingress_stack
    ready = asyncio.Barrier(3)
    close_left, close_right = asyncio.Event(), asyncio.Event()

    async def subscribe(task, close):
        async with httpx.AsyncClient(
            base_url=url, headers=headers, timeout=10
        ) as client:
            async with client.stream(
                "GET", f"/api/events/workflows/{task}"
            ) as response:
                assert response.status_code == 200
                lines = response.aiter_lines()
                line = await anext(lines)
                connected = json.loads(line.removeprefix("data: "))
                assert {
                    key: connected[key] for key in ("type", "task_id", "offset")
                } == {
                    "type": "connected",
                    "task_id": task,
                    "offset": 0,
                }
                await ready.wait()
                await close.wait()

    left = asyncio.create_task(subscribe("left", close_left))
    right = asyncio.create_task(subscribe("right", close_right))
    try:
        await asyncio.wait_for(ready.wait(), timeout=15)
        async with httpx.AsyncClient(base_url=url, headers=headers) as client:
            await _subscriber_count(client, "left", 1)
            await _subscriber_count(client, "right", 1)
            close_left.set()
            await left
            await _subscriber_count(client, "left", 0)
            await _subscriber_count(client, "right", 1)
            response = await client.get("/api/health/live")
            assert response.json() == {"status": "alive"}
            close_right.set()
            await right
            await _subscriber_count(client, "right", 0)
    finally:
        close_left.set()
        close_right.set()
        await asyncio.gather(left, right, return_exceptions=True)


@pytest.mark.asyncio
async def test_ingress_runtime_failure_breaks_stream_and_returns_gateway_error(
    ingress_stack,
):
    url, headers, runtime, runtime_url, _ = ingress_stack
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=10) as client:
        async with client.stream("GET", "/api/events/workflows/fault") as response:
            assert response.status_code == 200
            lines = response.aiter_lines()
            connected = json.loads((await anext(lines)).removeprefix("data: "))
            assert connected["task_id"] == "fault"
            runtime.kill()
            runtime.wait(timeout=10)
            with pytest.raises(
                httpx.RemoteProtocolError, match="incomplete chunked read"
            ):
                async for _ in lines:
                    pass
        health = await client.get("/api/health/live")
        assert health.status_code == 502
        page = await client.get("/")
        assert page.status_code == 200
        assert "<title>Cogniverse</title>" in page.text
        agents = await client.get("/ui-api/agents")
        assert agents.status_code == 502
        assert agents.json() == {
            "error": f"The Cogniverse runtime at {runtime_url} did not answer (TypeError)."
        }


async def _serve_runtime(port, a2a_redis_url):
    from types import SimpleNamespace

    import uvicorn

    from cogniverse_runtime.main import (
        _a2a_settings_from_env,
        _build_shared_a2a_protocol,
        app,
    )
    from cogniverse_runtime.routers import agents as agents_router
    from cogniverse_runtime.routers import events as events_router
    from cogniverse_runtime.routers.openai_compat import set_api_keys, set_model_map
    from cogniverse_runtime.shared_state import connect_shared_state_redis
    from cogniverse_runtime.task_events import WORKFLOW, TaskEventStore

    class _Registry:
        async def refresh(self):
            pass

        def list_agents(self):
            return ["search_agent"]

        def get_agent(self, name):
            return (
                SimpleNamespace(capabilities=["search"])
                if name == "search_agent"
                else None
            )

    set_api_keys({"ingress-test-key": TENANT})
    set_model_map({"cogniverse/search": "search_agent"})
    registry = _Registry()
    agents_router.set_agent_registry(registry)
    protocol = await _build_shared_a2a_protocol(
        agent_registry=registry,
        dispatcher=None,
        redis_url=a2a_redis_url,
        replica_id=f"ingress-test:{port}",
        **_a2a_settings_from_env({}),
    )
    app.mount("/a2a", protocol.app)
    state = await connect_shared_state_redis(a2a_redis_url)
    store = TaskEventStore(state, key_prefix=f"test:task-events:{port}")
    store.start()
    events_router.set_task_event_store(store)
    for task in ("roundtrip", "left", "right", "fault"):
        await store.open_task(WORKFLOW, task, TENANT)
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, lifespan="off", log_level="info"
        )
    )
    try:
        await server.serve()
    finally:
        await store.close()
        await state.aclose()
        await protocol.close()


async def _asgi_probe():
    from cogniverse_runtime.main import app

    prefix = os.environ["COGNIVERSE_ROOT_PATH"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://ingress"
    ) as client:
        response = await client.get(f"{prefix}/health/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}
        root = await client.get(f"{prefix}/")
        assert root.status_code == 200
        assert root.json() == {
            "service": "Cogniverse Runtime",
            "version": "1.0.0",
            "description": "Multi-agent AI platform for content intelligence",
            "docs": f"{prefix}/docs",
            "health": f"{prefix}/health",
        }


if __name__ == "__main__":
    asyncio.run(
        _asgi_probe()
        if sys.argv[1] == "asgi"
        else _serve_runtime(int(sys.argv[1]), sys.argv[2])
    )
