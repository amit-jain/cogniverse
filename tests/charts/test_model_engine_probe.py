"""A vLLM model pod whose engine stops working is restarted.

The chart half is pinned on the rendered manifests. The script half runs the
rendered liveness command against a local HTTP server standing in for the
vLLM API process, which no test may start on this host. The server answers
with /metrics pages recorded from the three vLLM 0.35.0 servers of the dev
cluster, so the script reads the series the real server emits.
"""

from __future__ import annotations

import functools
import http.server
import importlib.util
import io
import json
import math
import re
import socket
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"
SCRIPT = CHART_PATH / "files" / "engine-probe" / "engine_probe.py"
RECORDINGS = Path(__file__).parent / "recordings"
MOUNTED_SCRIPT = "/opt/engine-probe/engine_probe.py"

VLLM_SERVICES = (
    "denseon",
    "pplx_embed",
    "vllm_asr",
    "vllm_colpali",
    "vllm_llm_pro",
    "vllm_llm_student",
    "vllm_llm_teacher",
    "vllm_omni_embed",
)
ALL_VLLM_ON = tuple(f"inference.{name}.enabled=true" for name in VLLM_SERVICES)


def _engine_probe():
    spec = importlib.util.spec_from_file_location("engine_probe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=None)
def _render(*args: str) -> tuple[dict, ...]:
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return tuple(d for d in yaml.safe_load_all(result.stdout) if d)


def _rocm(*sets: str) -> tuple[dict, ...]:
    args = ["-f", str(CHART_PATH / "values.k3s.yaml")]
    args += ["-f", str(CHART_PATH / "values.rocm.yaml")]
    for item in sets:
        args += ["--set", item]
    return _render(*args)


def _base(*sets: str) -> tuple[dict, ...]:
    args: list[str] = []
    for item in sets:
        args += ["--set", item]
    return _render(*args)


def _model_pods(docs: tuple[dict, ...]) -> dict[str, dict]:
    pods = {}
    for doc in docs:
        component = (
            doc["metadata"].get("labels", {}).get("app.kubernetes.io/component", "")
        )
        if doc["kind"] == "Deployment" and component.startswith("inference-"):
            pods[component.removeprefix("inference-")] = doc["spec"]["template"]["spec"]
    return pods


def _liveness(check: str) -> dict:
    return {
        "exec": {
            "command": [
                "python3",
                "-S",
                MOUNTED_SCRIPT,
                "liveness",
                "--check",
                check,
                "--stall-seconds",
                "180",
                "--check-timeout-seconds",
                "30",
            ]
        },
        "periodSeconds": 30,
        "timeoutSeconds": 55,
        "failureThreshold": 3,
    }


READINESS = {
    "exec": {"command": ["python3", "-S", MOUNTED_SCRIPT, "readiness"]},
    "periodSeconds": 10,
    "timeoutSeconds": 10,
    "failureThreshold": 3,
}


def _startup(seconds: int) -> dict:
    return {
        "httpGet": {"path": "/health", "port": "http"},
        "periodSeconds": 10,
        "timeoutSeconds": 5,
        "failureThreshold": seconds // 10,
    }


def test_dev_cluster_model_pods_carry_the_engine_probes():
    pods = _model_pods(_rocm())

    probes = {
        name: (
            spec["containers"][0].get("startupProbe"),
            spec["containers"][0]["livenessProbe"],
        )
        for name, spec in pods.items()
    }

    assert probes == {
        "vllm_llm_student": (_startup(600), _liveness("completion")),
        "vllm_llm_teacher": (_startup(1620), _liveness("completion")),
        "vllm_omni_embed": (_startup(420), _liveness("pooling")),
        "vllm_asr": (_startup(600), _liveness("transcription")),
        "clap_embed": (
            None,
            {
                "tcpSocket": {"port": 8000},
                "initialDelaySeconds": 30,
                "periodSeconds": 30,
                "timeoutSeconds": 5,
                "failureThreshold": 5,
            },
        ),
        "gliclass": (
            None,
            {
                "tcpSocket": {"port": 8080},
                "initialDelaySeconds": 60,
                "periodSeconds": 30,
                "timeoutSeconds": 5,
                "failureThreshold": 10,
            },
        ),
        "gliner": (
            None,
            {
                "tcpSocket": {"port": 8080},
                "initialDelaySeconds": 60,
                "periodSeconds": 30,
                "timeoutSeconds": 5,
                "failureThreshold": 10,
            },
        ),
        "pplx_page_embed": (
            None,
            {
                "tcpSocket": {"port": 8080},
                "initialDelaySeconds": 60,
                "periodSeconds": 30,
                "timeoutSeconds": 5,
                "failureThreshold": 10,
            },
        ),
    }


def test_every_vllm_engine_gets_the_probes_and_its_own_startup_bound():
    pods = _model_pods(_base(*ALL_VLLM_ON))

    vllm = {
        name: spec
        for name, spec in pods.items()
        if spec["containers"][0]["name"].startswith("vllm")
    }
    probes = {
        name: (
            spec["containers"][0]["name"],
            spec["containers"][0]["startupProbe"],
            spec["containers"][0]["livenessProbe"],
        )
        for name, spec in vllm.items()
    }

    assert probes == {
        "denseon": ("vllm-embed", _startup(240), _liveness("pooling")),
        "pplx_embed": ("vllm-embed", _startup(420), _liveness("pooling")),
        "vllm_omni_embed": ("vllm-embed", _startup(420), _liveness("pooling")),
        "vllm_colpali": ("vllm-token-embed", _startup(1320), _liveness("pooling")),
        "vllm_asr": (
            "vllm-transcription",
            _startup(1320),
            _liveness("transcription"),
        ),
        "vllm_llm_student": ("vllm-chat", _startup(1320), _liveness("completion")),
        "vllm_llm_teacher": ("vllm-chat", _startup(1620), _liveness("completion")),
        "vllm_llm_pro": ("vllm-chat", _startup(1620), _liveness("completion")),
    }
    assert sorted(vllm) == sorted(VLLM_SERVICES)


def test_vllm_pods_mount_the_script_and_count_requests_in_flight():
    docs = _base(*ALL_VLLM_ON)
    pods = _model_pods(docs)

    wiring = {}
    for name, spec in pods.items():
        container = spec["containers"][0]
        wiring[name] = (
            [v for v in spec["volumes"] if v["name"] == "engine-probe"],
            [m for m in container["volumeMounts"] if m["name"] == "engine-probe"],
            (container.get("args") or []).count("--enable-server-load-tracking"),
        )

    mounted = (
        [{"name": "engine-probe", "configMap": {"name": "cogniverse-engine-probe"}}],
        [{"name": "engine-probe", "mountPath": "/opt/engine-probe", "readOnly": True}],
        1,
    )
    assert wiring == {
        **{name: mounted for name in VLLM_SERVICES},
        "gliner": ([], [], 0),
    }
    (script,) = [
        d["data"]
        for d in docs
        if d["kind"] == "ConfigMap"
        and d["metadata"]["name"] == "cogniverse-engine-probe"
    ]
    assert script == {"engine_probe.py": SCRIPT.read_text().rstrip("\n")}


def test_readiness_runs_the_script_on_vllm_pods_only():
    pods = _model_pods(_base(*ALL_VLLM_ON))

    assert {
        name: spec["containers"][0]["readinessProbe"] for name, spec in pods.items()
    } == {
        **dict.fromkeys(VLLM_SERVICES, READINESS),
        "gliner": {
            "httpGet": {"path": "/health", "port": 8080},
            "initialDelaySeconds": 0,
            "periodSeconds": 15,
            "timeoutSeconds": 5,
            "failureThreshold": 30,
        },
    }


def test_readiness_tolerance_is_the_measured_one():
    """The slowest /health answer measured on a working pod was 0.08 s and
    the slowest whole probe run 0.40 s; neither probe overrides the read
    timeout the script ships."""
    container = _model_pods(_rocm())["vllm_llm_student"]["containers"][0]
    commands = (
        container["livenessProbe"]["exec"]["command"]
        + container["readinessProbe"]["exec"]["command"]
    )

    assert _engine_probe().READ_TIMEOUT_SECONDS == 5.0
    assert [arg for arg in commands if arg == "--read-timeout-seconds"] == []
    assert (
        container["readinessProbe"]["periodSeconds"],
        container["readinessProbe"]["timeoutSeconds"],
        container["readinessProbe"]["failureThreshold"],
    ) == (10, 10, 3)


def test_readiness_pace_comes_from_the_probe_settings():
    pods = _model_pods(
        _rocm(
            "inferenceEngineProbe.readinessPeriodSeconds=7",
            "inferenceEngineProbe.readinessFailureThreshold=5",
        )
    )

    assert pods["vllm_asr"]["containers"][0]["readinessProbe"] == {
        **READINESS,
        "periodSeconds": 7,
        "failureThreshold": 5,
    }


@pytest.mark.parametrize("probe", ["startupProbe", "livenessProbe", "readinessProbe"])
@pytest.mark.parametrize(
    ("service", "engine"),
    [
        ("vllm_llm_student", "vllm_chat"),
        ("vllm_omni_embed", "vllm_embed"),
        ("vllm_asr", "vllm_transcription"),
        ("vllm_colpali", "vllm_token_embed"),
    ],
)
def test_a_probe_key_on_a_vllm_service_fails_the_render(service, engine, probe):
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            "--set",
            f"inference.{service}.enabled=true",
            "--set",
            f"inference.{service}.{probe}.failureThreshold=60",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert (
        f"inference.{service}.{probe} is not read for engine {engine}: a vLLM "
        f"pod takes its probes from inferenceEngineProbe and "
        f"inference.{service}.startupSeconds"
    ) in result.stderr


def test_the_e2e_cluster_overrides_render_with_their_startup_grace():
    from tests.e2e.inference import (
        _E2E_MODEL_STARTUP_SECONDS,
        _E2E_SLOW_STARTING_SERVICES,
    )

    pods = _model_pods(
        _rocm(
            "inference.vllm_llm_teacher.enabled=true",
            *(
                f"inference.{service}.startupSeconds={_E2E_MODEL_STARTUP_SECONDS}"
                for service in _E2E_SLOW_STARTING_SERVICES
            ),
        )
    )

    assert {
        name: pods[name]["containers"][0]["startupProbe"]["failureThreshold"]
        for name in sorted(_E2E_SLOW_STARTING_SERVICES)
    } == {
        "vllm_asr": 300,
        "vllm_llm_student": 300,
        "vllm_llm_teacher": 300,
        "vllm_omni_embed": 300,
    }


def test_startup_gates_wait_on_the_predecessors_service():
    """A gate reaches its predecessor through the Service, which routes only
    to a ready pod: a healthy busy predecessor passes the gate, a stuck one
    holds it until the pacing deadline."""
    gates = {}
    for name, spec in _model_pods(_rocm()).items():
        for init in spec.get("initContainers", []):
            if init["name"] == "startup-gate":
                (gates[name],) = [
                    e["value"] for e in init["env"] if e["name"] == "GATE_URL"
                ]

    assert gates == {
        "vllm_omni_embed": "http://cogniverse-vllm-llm-student:8000/health",
        "vllm_asr": "http://cogniverse-vllm-omni-embed:8000/health",
        "pplx_page_embed": "http://cogniverse-vllm-asr:8000/health",
    }


def test_a_release_without_vllm_pods_ships_no_probe_script():
    docs = _base(
        "inference.vllm_omni_embed.externalUrl=https://models.example/embed",
        "inference.vllm_asr.externalUrl=https://models.example/asr",
        "inference.vllm_llm_teacher.externalUrl=https://models.example/teacher",
        "inference.vllm_llm_student.enabled=false",
        "runtime.primaryLLM.apiBase=https://llm.example/v1",
    )

    assert sorted(_model_pods(docs)) == ["gliner"]
    assert [
        d["metadata"]["name"]
        for d in docs
        if d["kind"] == "ConfigMap" and "engine-probe" in d["metadata"]["name"]
    ] == []


def test_a_vllm_service_without_a_startup_bound_fails_the_render():
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            "--set",
            "inference.vllm_asr.startupSeconds=null",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert (
        "inference.vllm_asr.startupSeconds is required for engine vllm_transcription"
        in result.stderr
    )


def test_the_startup_bound_rounds_up_to_whole_probe_periods():
    pods = _model_pods(_base("inference.vllm_asr.startupSeconds=601"))

    assert pods["vllm_asr"]["containers"][0]["startupProbe"] == {
        "httpGet": {"path": "/health", "port": "http"},
        "periodSeconds": 10,
        "timeoutSeconds": 5,
        "failureThreshold": 61,
    }


# --- the script, run as the pod runs it ------------------------------------

SERVED_MODEL = "served-model"
SERIES = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "generated": "vllm:generation_tokens_total",
}


def _recording(name: str) -> str:
    return (RECORDINGS / f"vllm_0_35_0_metrics_{name}.txt").read_text()


def _with_values(page: str, values: dict[str, float]) -> str:
    """The recorded page with the named single-sample series set to a value."""
    lines = []
    seen = set()
    for line in page.splitlines():
        series = line.rpartition(" ")[0]
        name = series.split("{", 1)[0]
        if name in values and not line.startswith("#"):
            line = f"{series} {values[name]}"
            seen.add(name)
        lines.append(line)
    assert seen == set(values), f"recording lacks {set(values) - seen}"
    return "\n".join(lines) + "\n"


class Engine:
    """Stand-in for the vLLM API process on 127.0.0.1."""

    def __init__(self, recording: str = "chat"):
        self.page = _recording(recording)
        self.running = 0
        self.waiting = 0
        self.generated = 860.0
        self.in_flight = 0
        self.check = "answer"
        self.health_status = 200
        self.metrics_status = 200
        self.load_status = 200
        self.metrics_hang = False
        self.metrics_barrier: threading.Barrier | None = None
        self.first_load_gate: threading.Event | None = None
        self.metrics_pages: list[str] = []
        self.requests: list[tuple[str, str]] = []
        self.bodies: list[tuple[str, bytes]] = []
        self.release = threading.Event()
        self._lock = threading.Lock()
        self._loads = 0
        engine = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, body: bytes):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                with engine._lock:
                    engine.requests.append(("GET", self.path))
                if self.path == "/health":
                    self._send(engine.health_status, b"")
                elif self.path == "/metrics":
                    if engine.metrics_hang:
                        engine.release.wait(30)
                        return
                    with engine._lock:
                        page = (
                            engine.metrics_pages.pop(0)
                            if engine.metrics_pages
                            else engine.metrics_page()
                        )
                    if engine.metrics_barrier is not None:
                        engine.metrics_barrier.wait(30)
                    self._send(engine.metrics_status, page.encode())
                elif self.path == "/load":
                    with engine._lock:
                        engine._loads += 1
                        first = engine._loads == 1
                        in_flight = engine.in_flight
                    if first and engine.first_load_gate is not None:
                        engine.first_load_gate.wait(30)
                    self._send(
                        engine.load_status,
                        json.dumps({"server_load": in_flight}).encode(),
                    )
                elif self.path == "/v1/models":
                    self._send(
                        200, json.dumps({"data": [{"id": SERVED_MODEL}]}).encode()
                    )
                else:
                    self._send(404, b"")

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                with engine._lock:
                    engine.requests.append(("POST", self.path))
                    engine.bodies.append((self.headers["Content-Type"], body))
                if engine.check == "hang":
                    engine.release.wait(30)
                    return
                if engine.check == "refuse":
                    self._send(500, b"{}")
                    return
                with engine._lock:
                    engine.generated += 1
                self._send(200, b"{}")

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def metrics_page(self) -> str:
        return _with_values(
            self.page,
            {
                SERIES["running"]: float(self.running),
                SERIES["waiting"]: float(self.waiting),
                SERIES["generated"]: self.generated,
            },
        )

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def engine():
    stand_in = Engine()
    yield stand_in
    stand_in.close()


CHAT_STARTED = 1798390976.87
# prompt + generation tokens, finished requests and engine iterations.
CHAT_PROGRESS = 36081.0 + 860.0 + 20.0 + 264.0


def _command(service: str, url: str, state_file: Path, *extra: str) -> list[str]:
    """The liveness command the chart renders for a pod, pointed at a stand-in."""
    rendered = _model_pods(_rocm())[service]["containers"][0]["livenessProbe"]["exec"][
        "command"
    ]
    assert rendered[:3] == ["python3", "-S", MOUNTED_SCRIPT]
    return [
        sys.executable,
        "-S",
        str(SCRIPT),
        *rendered[3:],
        "--check-timeout-seconds",
        "1",
        "--read-timeout-seconds",
        "1",
        "--url",
        url,
        "--state-file",
        str(state_file),
        *extra,
    ]


def _ready_command(url: str, state_file: Path) -> list[str]:
    """The readiness command the chart renders, pointed at a stand-in."""
    rendered = _model_pods(_rocm())["vllm_llm_student"]["containers"][0][
        "readinessProbe"
    ]["exec"]["command"]
    assert rendered[:3] == ["python3", "-S", MOUNTED_SCRIPT]
    return [
        sys.executable,
        "-S",
        str(SCRIPT),
        *rendered[3:],
        "--read-timeout-seconds",
        "1",
        "--url",
        url,
        "--state-file",
        str(state_file),
    ]


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, timeout=60)


def _state(state_file: Path) -> dict:
    return json.loads(state_file.read_text())


def _seed(state_file: Path, progress: float, stalled_for: float | None) -> float | None:
    stalled_since = None if stalled_for is None else time.monotonic() - stalled_for
    state_file.write_text(
        json.dumps(
            {
                "started": CHAT_STARTED,
                "progress": progress,
                "stalled_since": stalled_since,
                "check_failed": False,
            }
        )
    )
    return stalled_since


def _stalled_seconds(output: str, pattern: str) -> int:
    match = re.fullmatch(pattern, output)
    assert match, output
    return int(match.group(1))


def test_an_idle_engine_passes_and_is_sent_no_request(engine, tmp_path):
    state_file = tmp_path / "state.json"

    result = _run(_command("vllm_llm_student", engine.url, state_file))

    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "engine idle\n",
        "",
    )
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": None,
        "check_failed": False,
    }
    assert engine.requests == [
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("GET", "/load"),
    ]


def test_a_busy_engine_whose_counters_move_passes(engine, tmp_path):
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.running = 1
    command = _command("vllm_llm_student", engine.url, state_file)

    first = _run(command)
    engine.generated += 40
    before = time.monotonic()
    second = _run(command)
    after = time.monotonic()
    kept = _state(state_file)

    assert (first.returncode, first.stdout) == (0, "engine working\n")
    assert (second.returncode, second.stdout) == (0, "engine working\n")
    assert before <= kept.pop("stalled_since") <= after
    assert kept == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS + 40,
        "check_failed": False,
    }
    assert (
        engine.requests
        == [("GET", "/health"), ("GET", "/metrics"), ("GET", "/load")] * 2
    )


def test_counters_frozen_for_less_than_the_stall_time_pass(engine, tmp_path):
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.running = 1
    stalled_since = _seed(state_file, CHAT_PROGRESS, stalled_for=100)

    result = _run(_command("vllm_llm_student", engine.url, state_file))
    elapsed = time.monotonic() - stalled_since

    assert result.returncode == 0
    seconds = _stalled_seconds(
        result.stdout,
        r"work seen, no progress counter has moved for (\d+)s; "
        r"the engine is checked at 180s\n",
    )
    assert 100 <= seconds <= math.ceil(elapsed)
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": stalled_since,
        "check_failed": False,
    }
    assert engine.requests == [
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("GET", "/load"),
    ]


def test_a_stuck_chat_engine_fails_with_what_was_seen(engine, tmp_path):
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.running = 1
    engine.check = "hang"
    stalled_since = _seed(state_file, CHAT_PROGRESS, stalled_for=200)

    result = _run(_command("vllm_llm_student", engine.url, state_file))
    elapsed = time.monotonic() - stalled_since

    assert result.returncode == 1
    seconds = _stalled_seconds(
        result.stdout,
        r"engine stuck: work seen, no progress counter has moved for (\d+)s "
        r"\(in flight 1, running 1, waiting 0\); a check request to "
        r"/v1/completions got no answer: timed out\n",
    )
    assert 200 <= seconds <= math.ceil(elapsed)
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": stalled_since,
        "check_failed": True,
    }
    assert engine.requests == [
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("GET", "/load"),
        ("GET", "/v1/models"),
        ("POST", "/v1/completions"),
    ]
    ((content_type, body),) = engine.bodies
    assert content_type == "application/json"
    assert json.loads(body) == {"model": SERVED_MODEL, "prompt": "ok", "max_tokens": 1}


def test_a_stuck_embedder_is_caught_though_its_gauges_read_zero(tmp_path):
    """A pooling engine that hangs in the step that would report the request
    still shows 0 running and 0 waiting; only the API process's count of
    requests in flight shows the work."""
    embedder = Engine("embed")
    try:
        embedder.generated = 0.0
        embedder.in_flight = 1
        embedder.check = "hang"
        state_file = tmp_path / "state.json"
        state_file.write_text(
            json.dumps(
                {
                    "started": 1798391125.87,
                    "progress": 18714.0 + 783.0 + 663.0,
                    "stalled_since": time.monotonic() - 200,
                    "check_failed": False,
                }
            )
        )

        result = _run(_command("vllm_omni_embed", embedder.url, state_file))

        assert result.returncode == 1
        _stalled_seconds(
            result.stdout,
            r"engine stuck: work seen, no progress counter has moved for (2\d\d)s "
            r"\(in flight 1, running 0, waiting 0\); a check request to "
            r"/pooling got no answer: timed out\n",
        )
        ((content_type, body),) = embedder.bodies
        assert content_type == "application/json"
        assert json.loads(body) == {"model": SERVED_MODEL, "input": "ok"}
    finally:
        embedder.close()


def test_a_client_that_gave_up_does_not_reset_the_stall_clock(engine, tmp_path):
    """The caller of a stuck engine times out and disconnects, so the count of
    requests in flight drops back to 0 while the engine is still stuck."""
    state_file = tmp_path / "state.json"
    engine.check = "hang"
    stalled_since = _seed(state_file, CHAT_PROGRESS, stalled_for=200)

    result = _run(_command("vllm_llm_student", engine.url, state_file))

    assert result.returncode == 1
    _stalled_seconds(
        result.stdout,
        r"engine stuck: work seen, no progress counter has moved for (2\d\d)s "
        r"\(in flight 0, running 0, waiting 0\); a check request to "
        r"/v1/completions got no answer: timed out\n",
    )
    assert _state(state_file)["stalled_since"] == stalled_since


def test_an_engine_that_answers_the_check_request_is_not_restarted(engine, tmp_path):
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    stalled_since = _seed(state_file, CHAT_PROGRESS, stalled_for=200)

    result = _run(_command("vllm_llm_student", engine.url, state_file))
    elapsed = time.monotonic() - stalled_since

    assert result.returncode == 0
    seconds = _stalled_seconds(
        result.stdout,
        r"engine answered a check request after (\d+)s without progress\n",
    )
    assert 200 <= seconds <= math.ceil(elapsed)
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": None,
        "check_failed": False,
    }
    assert engine.requests[3:] == [("GET", "/v1/models"), ("POST", "/v1/completions")]


def test_an_engine_that_refuses_the_check_request_fails(engine, tmp_path):
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.check = "refuse"
    _seed(state_file, CHAT_PROGRESS, stalled_for=200)

    result = _run(_command("vllm_llm_student", engine.url, state_file))

    assert result.returncode == 1
    _stalled_seconds(
        result.stdout,
        r"engine stuck: work seen, no progress counter has moved for (2\d\d)s "
        r"\(in flight 1, running 0, waiting 0\); a check request to "
        r"/v1/completions got no answer: HTTP 500\n",
    )


def test_the_speech_check_request_uploads_one_second_of_silence(tmp_path):
    speech = Engine("asr")
    try:
        speech.generated = 0.0
        speech.in_flight = 1
        state_file = tmp_path / "state.json"
        state_file.write_text(
            json.dumps(
                {
                    "started": 1798391202.28,
                    "progress": 0.0,
                    "stalled_since": time.monotonic() - 200,
                    "check_failed": False,
                }
            )
        )

        result = _run(_command("vllm_asr", speech.url, state_file))

        assert result.returncode == 0, result.stdout
        assert speech.requests[3:] == [
            ("GET", "/v1/models"),
            ("POST", "/v1/audio/transcriptions"),
        ]
        ((content_type, body),) = speech.bodies
        boundary = content_type.removeprefix("multipart/form-data; boundary=")
        silence = io.BytesIO()
        with wave.open(silence, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x00\x00" * 16000)
        assert (
            body
            == (
                f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
                f"{SERVED_MODEL}\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; "
                'name="file"; filename="check.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode()
            + silence.getvalue()
            + f"\r\n--{boundary}--\r\n".encode()
        )
    finally:
        speech.close()


def test_a_restarted_server_starts_a_fresh_stall_clock(engine, tmp_path):
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "started": CHAT_STARTED - 3600,
                "progress": 9_000_000.0,
                "stalled_since": time.monotonic() - 900,
                "check_failed": False,
            }
        )
    )

    result = _run(_command("vllm_llm_student", engine.url, state_file))

    assert (result.returncode, result.stdout) == (0, "engine idle\n")
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": None,
        "check_failed": False,
    }


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_a_dead_api_process_fails_with_the_address_and_reason(tmp_path):
    url = f"http://127.0.0.1:{_free_port()}"

    result = _run(_command("vllm_llm_student", url, tmp_path / "state.json"))

    assert (result.returncode, result.stdout) == (
        1,
        f"cannot read {url}/health: [Errno 111] Connection refused\n",
    )
    assert not (tmp_path / "state.json").exists()


def test_a_hung_metrics_page_fails_within_the_read_timeout(engine, tmp_path):
    engine.metrics_hang = True

    started = time.monotonic()
    result = _run(_command("vllm_llm_student", engine.url, tmp_path / "state.json"))
    took = time.monotonic() - started

    assert (result.returncode, result.stdout) == (
        1,
        f"cannot read {engine.url}/metrics: timed out\n",
    )
    assert took < 5


@pytest.mark.parametrize(
    ("field", "path"),
    [
        ("health_status", "/health"),
        ("metrics_status", "/metrics"),
        ("load_status", "/load"),
    ],
)
def test_an_error_status_from_the_api_process_fails(engine, tmp_path, field, path):
    setattr(engine, field, 503)

    result = _run(_command("vllm_llm_student", engine.url, tmp_path / "state.json"))

    assert (result.returncode, result.stdout) == (
        1,
        f"cannot read {engine.url}{path}: HTTP 503\n",
    )


def test_an_unreadable_state_file_fails_and_is_left_as_found(engine, tmp_path):
    state_file = tmp_path / "state.json"
    state_file.write_text('{"started": 1')

    result = _run(_command("vllm_llm_student", engine.url, state_file))

    assert (result.returncode, result.stdout) == (
        1,
        f"state file {state_file} is unreadable: '{{\"started\": 1'\n",
    )
    assert state_file.read_text() == '{"started": 1'


def test_a_state_file_that_cannot_be_written_fails_naming_it(engine, tmp_path):
    state_file = tmp_path / "missing" / "state.json"

    result = _run(_command("vllm_llm_student", engine.url, state_file))

    assert (result.returncode, result.stdout, result.stderr) == (
        1,
        f"cannot keep state in {state_file}: [Errno 2] No such file or directory: "
        f"'{state_file}.lock'\n",
        "",
    )


def test_overlapping_runs_keep_one_stall_clock(engine, tmp_path):
    """Eight runs hold their readings at once, then fold them into the state."""
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.running = 1
    engine.metrics_barrier = threading.Barrier(8)
    stalled_since = _seed(state_file, CHAT_PROGRESS, stalled_for=50)
    command = _command("vllm_llm_student", engine.url, state_file)

    runs = [
        subprocess.Popen(command, stdout=subprocess.PIPE, text=True) for _ in range(8)
    ]
    outputs = [run.communicate(timeout=60)[0] for run in runs]

    assert [run.returncode for run in runs] == [0] * 8
    assert [
        bool(
            re.fullmatch(
                r"work seen, no progress counter has moved for 5\ds; "
                r"the engine is checked at 180s\n",
                output,
            )
        )
        for output in outputs
    ] == [True] * 8
    assert not engine.metrics_barrier.broken
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": stalled_since,
        "check_failed": False,
    }
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "state.json",
        "state.json.lock",
    ]


def test_a_reading_older_than_the_kept_one_changes_nothing(engine, tmp_path):
    """A run that read the counters, then waited while a later run recorded
    progress, must not start a stall clock from its stale reading."""
    state_file = tmp_path / "state.json"
    _seed(state_file, CHAT_PROGRESS, stalled_for=None)
    engine.first_load_gate = threading.Event()
    engine.in_flight = 1
    engine.metrics_pages = [engine.metrics_page()]
    command = _command("vllm_llm_student", engine.url, state_file)

    slow = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 30
    while ("GET", "/load") not in engine.requests:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    engine.in_flight = 0
    engine.generated += 25
    fast = _run(command)
    engine.first_load_gate.set()
    slow_output = slow.communicate(timeout=60)[0]

    assert (fast.returncode, fast.stdout) == (0, "engine idle\n")
    assert (slow.returncode, slow_output) == (0, "engine working\n")
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS + 25,
        "stalled_since": None,
        "check_failed": False,
    }


# --- readiness ---------------------------------------------------------------

STUCK = "engine stuck: the last liveness check request got no answer\n"


def test_a_serving_pod_is_ready_before_liveness_has_run(engine, tmp_path):
    state_file = tmp_path / "state.json"

    result = _run(_ready_command(engine.url, state_file))

    assert (result.returncode, result.stdout, result.stderr) == (0, "ready\n", "")
    assert engine.requests == [("GET", "/health")]
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_pod_that_is_still_starting_is_not_ready(tmp_path):
    url = f"http://127.0.0.1:{_free_port()}"

    result = _run(_ready_command(url, tmp_path / "state.json"))

    assert (result.returncode, result.stdout) == (
        1,
        f"cannot read {url}/health: [Errno 111] Connection refused\n",
    )


def test_a_busy_pod_past_the_stall_time_stays_ready_until_a_check_fails(
    engine, tmp_path
):
    """Readiness never judges the engine itself: a stall clock past the stall
    time with no failed check request leaves the pod in its Service."""
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.running = 1
    stalled_since = _seed(state_file, CHAT_PROGRESS, stalled_for=500)

    result = _run(_ready_command(engine.url, state_file))

    assert (result.returncode, result.stdout) == (0, "ready\n")
    assert engine.requests == [("GET", "/health")]
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": stalled_since,
        "check_failed": False,
    }


def test_a_failed_check_takes_the_pod_out_until_the_engine_works_again(
    engine, tmp_path
):
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.check = "hang"
    _seed(state_file, CHAT_PROGRESS, stalled_for=200)
    live = _command("vllm_llm_student", engine.url, state_file)
    ready = _ready_command(engine.url, state_file)

    stuck = _run(live)
    out = _run(ready)
    engine.generated += 12
    recovered = _run(live)
    back = _run(ready)

    assert stuck.returncode == 1
    assert (out.returncode, out.stdout) == (1, STUCK)
    assert (recovered.returncode, recovered.stdout) == (0, "engine working\n")
    assert (back.returncode, back.stdout) == (0, "ready\n")
    assert [request for request in engine.requests if request[0] == "POST"] == [
        ("POST", "/v1/completions")
    ]


def test_readiness_overlapping_liveness_sends_no_check_and_keeps_the_state(
    engine, tmp_path
):
    """Four liveness runs hold a hung check request while four readiness runs
    read the state; four more read it once the checks have failed."""
    state_file = tmp_path / "state.json"
    engine.in_flight = 1
    engine.running = 1
    engine.check = "hang"
    engine.metrics_barrier = threading.Barrier(4)
    stalled_since = _seed(state_file, CHAT_PROGRESS, stalled_for=200)
    live = _command(
        "vllm_llm_student", engine.url, state_file, "--check-timeout-seconds", "4"
    )
    ready = _ready_command(engine.url, state_file)

    def start(command):
        return subprocess.Popen(command, stdout=subprocess.PIPE, text=True)

    def posts():
        return [request for request in engine.requests if request[0] == "POST"]

    checking = [start(live) for _ in range(4)]
    deadline = time.monotonic() + 30
    while len(posts()) < 4:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    during = [start(ready) for _ in range(4)]
    during_out = [(run.communicate(timeout=60)[0], run.returncode) for run in during]
    checks_pending = [run.poll() for run in checking]
    checking_codes = [
        (run.communicate(timeout=60)[0][:13], run.returncode) for run in checking
    ]
    after = [start(ready) for _ in range(4)]
    after_out = [(run.communicate(timeout=60)[0], run.returncode) for run in after]

    assert checks_pending == [None] * 4
    assert during_out == [("ready\n", 0)] * 4
    assert checking_codes == [("engine stuck:", 1)] * 4
    assert after_out == [(STUCK, 1)] * 4
    assert posts() == [("POST", "/v1/completions")] * 4
    assert engine.requests.count(("GET", "/health")) == 12
    assert _state(state_file) == {
        "started": CHAT_STARTED,
        "progress": CHAT_PROGRESS,
        "stalled_since": stalled_since,
        "check_failed": True,
    }
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "state.json",
        "state.json.lock",
    ]


# --- the recordings ----------------------------------------------------------

RECORDED = {
    "chat": (726, 1798390976.87, 36081.0 + 860.0 + 20.0 + 264.0),
    "embed": (634, 1798391125.87, 18714.0 + 0.0 + 783.0 + 663.0),
    "asr": (576, 1798391202.28, 0.0),
}


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_recorded_pages_carry_every_series_the_script_reads(name, tmp_path):
    lines, started, progress = RECORDED[name]
    page = _recording(name)
    names = {
        line.rpartition(" ")[0].split("{", 1)[0]
        for line in page.splitlines()
        if not line.startswith("#")
    }
    server = Engine(name)
    try:
        server.metrics_pages = [page]
        state_file = tmp_path / "state.json"

        result = _run(_command("vllm_llm_student", server.url, state_file))
    finally:
        server.close()

    assert len(page.splitlines()) == lines
    assert sorted(set(_engine_probe().REQUIRED_SERIES) - names) == []
    assert (result.returncode, result.stdout) == (0, "engine idle\n")
    assert _state(state_file) == {
        "started": started,
        "progress": progress,
        "stalled_since": None,
        "check_failed": False,
    }


def test_a_page_missing_a_series_fails_naming_it(engine, tmp_path):
    required = _engine_probe().REQUIRED_SERIES
    failures = {}
    for missing in required:
        engine.metrics_pages = [
            "\n".join(
                line
                for line in engine.metrics_page().splitlines()
                if line.rpartition(" ")[0].split("{", 1)[0] != missing
            )
        ]
        result = _run(
            _command("vllm_llm_student", engine.url, tmp_path / f"{missing}.json")
        )
        failures[missing] = (result.returncode, result.stdout)

    assert failures == {
        name: (1, f"{engine.url}/metrics has no {name}\n") for name in required
    }
    assert len(required) == 7
