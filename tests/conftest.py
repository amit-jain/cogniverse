"""Global pytest configuration for test isolation"""

pytest_plugins = [
    "tests.fixtures.colpali_opt_in",
    "tests.fixtures.text_models_opt_in",
    "tests.fixtures.inference",
    "tests.fixtures.instafail",
    "tests.fixtures.llm",
    "tests.fixtures.no_local_models",
    "tests.fixtures.node_id_length",
    "tests.fixtures.sidecars",
    "tests.fixtures.telemetry_loss_guard",
]

import gc
import importlib.util
import json
import os
import shutil
import socket
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
import pytest_asyncio
import requests

from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
    embedding_service_spec,
)
from tests.utils.async_polling import simulate_processing_delay

# Every test stand-in server (http.server's servers are socketserver's) takes
# bursts of concurrent clients; socketserver's listen backlog of 5 resets
# connections in a burst on a busy host. No product code serves through
# socketserver (tests/common/unit/test_stand_in_server_backlog.py).
socketserver.TCPServer.request_queue_size = 128


@pytest.fixture(scope="session")
def face_embed_container(remote_inference):
    """Base URL of the cluster's face-embed service."""
    return remote_inference.resolve("face_embed").base_url


@pytest.fixture(scope="session")
def text_embedder_url(remote_inference):
    """The cluster's text embedder, EmbeddingGemma 2: the OpenAI-compatible
    ``/v1/embeddings`` route memories, wiki pages and job actions are embedded
    through."""
    return remote_inference.resolve(
        embedding_service_spec(DEFAULT_TEXT_EMBEDDING_MODEL).name
    ).base_url


@pytest.fixture(scope="session")
def semantic_embedder_env(remote_inference):
    """The environment a runtime subprocess needs to embed text: the
    cluster's text embedder, which every entrypoint makes its default.
    The embedder has no in-process fallback, so a runtime started without
    it fails on its first embedding."""
    served = remote_inference.resolve(
        embedding_service_spec(DEFAULT_TEXT_EMBEDDING_MODEL).name
    )
    return {
        "COGNIVERSE_SEMANTIC_EMBED_URL": served.base_url,
        "COGNIVERSE_SEMANTIC_EMBED_MODEL": served.model_id,
    }


# Credentials for the remote inference endpoints every model test resolves.
from tests.env_secrets import load_env_secrets  # noqa: E402

load_env_secrets()

# Configure torch and tokenizers to avoid threading issues in pytest
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# The value the runtime and finetuning images set: the first LM call reads
# the bundled model metadata, not a download from GitHub.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

# Import torch and configure threading before any tests run
try:
    import torch

    torch.set_num_threads(1)
except ImportError:
    pass


def _whisper_local_installed() -> bool:
    """True when both packages from the
    ``cogniverse-runtime[whisper-local]`` extra are importable. The
    extra is opt-in so production runtime images don't ship them —
    tests that exercise the in-process Whisper loader (or patch
    ``whisper`` / ``faster_whisper`` import targets) must skip without
    it. The vLLM ASR sidecar handles transcription in production."""
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("whisper", "faster_whisper")
    )


_STALE_LM_SKIP_REASON = "Configured LM endpoint not reachable"
_BRIGHT_STACK_SKIP_PREFIXES = (
    "bright_video_probes.csv missing at ",
    "cannot import is_llm_available helper:",
    "OrchestratorAgent import failed:",
    "Live Vespa at ",
)
_UNPROVISIONED_TEACHER_MODEL = "openai/__teacher_role_not_provisioned__"


def _mark_stale_stack_for_runtime(item) -> list[tuple[object, object]]:
    """Mark stale import-time skips for replacement after all items are scanned."""
    iter_markers = getattr(item, "iter_markers_with_node", None)
    if iter_markers is None:
        return []
    matched = []
    for node, marker in list(iter_markers(name="skipif")):
        reason = marker.kwargs.get("reason", "")
        is_bright_stack_skip = str(getattr(item, "path", "")).endswith(
            "test_bright_video_probes.py"
        ) and reason.startswith(_BRIGHT_STACK_SKIP_PREFIXES)
        is_stale_stack_skip = reason == _STALE_LM_SKIP_REASON or is_bright_stack_skip
        if not is_stale_stack_skip or not marker.args or marker.args[0] is not True:
            continue
        item.add_marker(pytest.mark.requires_lm)
        matched.append((node, marker))
    return matched


def _requests_teacher_lm(item) -> bool:
    """Return whether the item's fixture closure reads a teacher LM.

    Only fixture code counts: a fixture is how a test consumes a provisioned
    endpoint. A test body that merely reads a ``teacher_lm`` attribute on an
    object it builds itself (wiring assertions against fake endpoints) needs
    no live teacher; ``requires_teacher_model`` is the explicit opt-in for
    body-level consumers, and an unprovisioned teacher fails loudly via the
    ``_UNPROVISIONED_TEACHER_MODEL`` sentinel.
    """
    fixture_defs = getattr(
        getattr(item, "_fixtureinfo", None),
        "name2fixturedefs",
        {},
    )
    callables = [
        getattr(fixture_def, "func", None)
        for definitions in fixture_defs.values()
        for fixture_def in (definitions or ())
    ]
    return "teacher_lm" in item.fixturenames or any(
        "teacher_lm" in getattr(getattr(callable_obj, "__code__", None), "co_names", ())
        for callable_obj in callables
        if callable_obj is not None
    )


def pytest_collection_modifyitems(items):
    """Location-derived markers, selective LM setup, and whisper auto-skip.

    Tests under a ``unit/`` (``integration/``) directory get the ``unit``
    (``integration``) marker from their location — the directory IS the
    taxonomy, so a file or test that forgets the marker cannot silently fall
    out of its directory's CI ``-m`` selection. ``local_only`` opts out: it
    declares a deliberate exclusion from CI selections, so no location marker
    is added (tests/runtime/unit/test_marker_coverage.py mirrors this rule).
    """
    from tests.fixtures.markers import apply_location_markers

    apply_location_markers(items)

    stale_stack_markers = []
    for item in items:
        stale_stack_markers.extend(_mark_stale_stack_for_runtime(item))

    for item in items:
        roles: set[str] = set()
        fixture_requested = "ensure_served_llms" in item.fixturenames
        directly_requested = "ensure_served_llms" in item._fixtureinfo.initialnames
        if fixture_requested:
            roles.add("primary")
        if item.get_closest_marker("requires_lm") is not None:
            roles.add("primary")
        teacher_marker = item.get_closest_marker("requires_teacher_model")
        if teacher_marker is not None and not teacher_marker.kwargs.get("owns_lease"):
            roles.update(("primary", "teacher"))
        if _requests_teacher_lm(item):
            roles.update(("primary", "teacher"))
        if directly_requested:
            # A direct request only pins the primary role; teacher-consuming
            # tests declare that via requires_teacher_model or a teacher_lm
            # fixture, and primary-only sessions park the teacher on a dead
            # port (see teacher_role_on_test_lm).
            roles.add("primary")
        if not roles:
            continue
        item._cogniverse_lm_roles = frozenset(roles)
        if not fixture_requested:
            item.fixturenames.insert(0, "ensure_served_llms")

    for node, marker in stale_stack_markers:
        if marker in node.own_markers:
            node.own_markers.remove(marker)

    # A test that scales the teacher itself runs before any LM test can set up
    # the session's teacher lease.
    owns_lease = [
        item
        for item in items
        if (marker := item.get_closest_marker("requires_teacher_model")) is not None
        and marker.kwargs.get("owns_lease")
    ]
    if owns_lease:
        items[:] = owns_lease + [item for item in items if item not in owns_lease]

    # Auto-skip ``requires_whisper`` tests when the whisper-local extra isn't
    # installed, mirroring the runtime image's opt-in boundary.
    if _whisper_local_installed():
        return
    skip = pytest.mark.skip(
        reason=(
            "whisper-local extra not installed; install with "
            "`uv sync --package cogniverse-runtime --extra whisper-local` "
            "or run the e2e ASR tests against the cluster sidecar"
        )
    )
    for item in items:
        if "requires_whisper" in item.keywords:
            item.add_marker(skip)


@pytest.hookimpl(trylast=True)
def pytest_runtest_setup(item):
    """Runtime LM gate for ``requires_lm``-marked tests.

    Collection injects ``ensure_served_llms`` only for LM-marked tests.
    ``trylast=True`` lets pytest provision the selected exact endpoints before
    this hook verifies that the primary endpoint remains reachable.
    """
    from tests.fixtures.markers import enforce_lm_gate

    enforce_lm_gate(item)


def pytest_sessionfinish(session):
    """Restore serving if this session leased the on-demand teacher."""
    from tests.utils.teacher_lease import release_session_teacher

    release_session_teacher()


def pytest_collection_finish(session):
    """Keep the collected session heap out of each test's ``gc.collect``."""
    gc.collect()
    gc.freeze()


def cleanup_background_threads():
    """
    Clean up background threads from tqdm (transformers) and posthog (mem0ai).

    These libraries create daemon threads that can cause segfaults during pytest
    cleanup in async tests. We need to give them time to finish and exit cleanly.
    """
    max_wait = 2.0  # seconds
    start_time = time.time()

    while time.time() - start_time < max_wait:
        background_threads = [
            t
            for t in threading.enumerate()
            if t != threading.current_thread()
            and t.daemon
            and any(name in t.name.lower() for name in ["tqdm", "posthog", "monitor"])
        ]

        if not background_threads:
            break

        # Give threads time to finish their work
        simulate_processing_delay(delay=0.1, description="test processing")

    # Force garbage collection to clean up any remaining references
    gc.collect()


@pytest.fixture(autouse=True, scope="function")
def _reset_circuit_breakers():
    """Circuit breakers are process-wide singletons keyed by dependency name;
    reset them between tests so an opened breaker in one test can't reject
    calls in the next."""
    try:
        from cogniverse_core.common.utils.circuit_breaker import CircuitBreaker

        CircuitBreaker.reset_registry()
    except Exception:
        pass
    yield


@pytest.fixture(autouse=True, scope="function")
def _backend_tables_stay_on_the_class():
    """Fail the test that leaves a BackendRegistry backend table shadowed by an
    instance attribute on the singleton: every later test would read tables
    no fixture restores (tests/utils/backend_registry_state.py)."""
    from tests.utils.backend_registry_state import shadowed_backend_tables

    yield
    shadowed = shadowed_backend_tables()
    assert shadowed == [], (
        f"this test left BackendRegistry tables {shadowed} as instance "
        "attributes; restore them with restore_backend_tables"
    )


@pytest.fixture(autouse=True, scope="function")
def _forget_lm_endpoint_outcomes():
    """What this process observed of each LM endpoint is process-wide; forget
    it between tests so a 404 in one test can't refuse calls in the next or
    turn the next test's /health degraded."""
    from cogniverse_foundation.config.lm_endpoint_availability import (
        lm_endpoint_availability,
    )

    lm_endpoint_availability().clear()
    yield
    lm_endpoint_availability().clear()


@pytest.fixture(autouse=True, scope="function")
def cleanup_dspy_state():
    """Clean up DSPy state between tests to prevent isolation issues"""
    yield

    # Clean up any DSPy state after each test
    try:
        import dspy

        # Reset ALL DSPy settings attributes to prevent any state pollution
        if hasattr(dspy, "settings"):
            # Clear the LM
            if hasattr(dspy.settings, "lm"):
                dspy.settings.lm = None
                runtime_main = sys.modules.get("cogniverse_runtime.main")
                if runtime_main is not None:
                    runtime_main._DSPY_AMBIENT_CONFIGURED = False

            # Clear adapters if they exist
            if hasattr(dspy.settings, "adapter"):
                dspy.settings.adapter = None

            # Clear any other cached settings
            if hasattr(dspy.settings, "rm"):
                dspy.settings.rm = None

            # Clear experimental settings
            if hasattr(dspy.settings, "experimental"):
                dspy.settings.experimental = False

        # Clear any context stack from async tests
        if hasattr(dspy, "_context_stack"):
            if hasattr(dspy._context_stack, "clear"):
                dspy._context_stack.clear()
            elif isinstance(dspy._context_stack, list):
                dspy._context_stack.clear()

    except (ImportError, AttributeError, RuntimeError):
        # RuntimeError can occur if called from different async context
        pass

    # Clean up background threads from tqdm and posthog
    cleanup_background_threads()


@pytest.fixture(autouse=True, scope="function")
def cleanup_vlm_state():
    """Clean up VLM interface state between tests"""
    yield
    # Clean up any cached VLM instances
    try:
        from cogniverse_core.common.vlm_interface import VLMInterface

        # Clear any class-level state if it exists
        if hasattr(VLMInterface, "_instance"):
            VLMInterface._instance = None
    except (ImportError, AttributeError):
        pass


@pytest.fixture(autouse=True, scope="session")
def test_output_dir():
    """
    Configure output directory for test artifacts (logs, databases, etc.).

    Overrides config's output_base_dir to use temporary directory.
    Automatically cleans up after test session completes.
    """
    # Create temp directory for all test artifacts
    temp_dir = tempfile.mkdtemp(prefix="cogniverse_test_")
    artifacts_dir = Path(temp_dir)

    # Override config's output_base_dir for tests
    # OutputManager reads from config.get("output_base_dir", "outputs")
    os.environ["TEST_OUTPUT_BASE_DIR"] = str(artifacts_dir)

    print(f"\n🗂️  Test output directory: {artifacts_dir}")

    yield artifacts_dir

    # Cleanup: Remove entire test output directory
    try:
        shutil.rmtree(artifacts_dir, ignore_errors=True)
        print(f"\n🧹 Cleaned up test artifacts: {artifacts_dir}")
    except Exception as e:
        print(f"\n⚠️  Failed to cleanup {artifacts_dir}: {e}")
    finally:
        os.environ.pop("TEST_OUTPUT_BASE_DIR", None)


@pytest.fixture(autouse=True, scope="function")
def cleanup_environment():
    """Clean up environment variables that might pollute tests"""
    # Save current environment
    saved_env = {}
    env_vars_to_track = [
        "VESPA_SCHEMA",
        "MLFLOW_TRACKING_URI",
        "TELEMETRY_OTLP_ENDPOINT",
    ]
    for var in env_vars_to_track:
        if var in os.environ:
            saved_env[var] = os.environ[var]

    yield

    # Restore saved environment variables
    for var in env_vars_to_track:
        if var in saved_env:
            os.environ[var] = saved_env[var]
        elif var in os.environ:
            del os.environ[var]


@pytest.fixture
def telemetry_manager_without_phoenix():
    """
    Standard telemetry manager fixture for tests that don't need real Phoenix.

    Sets up telemetry with mock endpoints - tests can use real telemetry components
    without connecting to Phoenix. Use this for unit and integration tests that
    just need telemetry configured but don't export/query real spans.
    """
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    # Reset TelemetryManager singleton AND clear provider cache
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()

    # Create config with mock endpoints (tests don't actually connect)
    config = TelemetryConfig(
        otlp_endpoint="http://localhost:24317",  # gRPC endpoint for span export
        provider_config={
            "http_endpoint": "http://localhost:26006",  # HTTP endpoint for queries
            "grpc_endpoint": "http://localhost:24317",  # gRPC endpoint (same as OTLP)
        },
        batch_config=BatchExportConfig(
            use_sync_export=True
        ),  # Synchronous export for tests
    )

    # Set as the global singleton
    manager = TelemetryManager(config=config)
    telemetry_manager_module._telemetry_manager = manager

    yield manager

    # Cleanup
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()


@pytest.fixture(scope="module")
def phoenix_container():
    """
    Start Phoenix Docker container with gRPC support for integration tests.

    Allocates per-process unique ports so concurrent pytest sweeps don't
    fight over the same Docker port bindings or rm -f each other's
    containers. ``port_offset = (os.getpid() % 1000) * 10`` gives a
    1000-process range with 10-port spacing (room for HTTP + gRPC + future).

    - HTTP port: 16006 + port_offset (range ~16006-25996)
    - gRPC port: 14317 + port_offset (range ~14317-24307)

    Yields a dict with both the resolved endpoints and the container name so
    downstream fixtures and tests can wire themselves to the actual ports
    without hardcoding 16006/14317.

    Sets TELEMETRY_OTLP_ENDPOINT/TELEMETRY_SYNC_EXPORT env vars for tests and
    resets TelemetryManager. Cleans up only this process's container on
    teardown (never rm -f's other processes' containers).
    """
    import subprocess

    import requests

    from cogniverse_foundation.telemetry.manager import TelemetryManager

    original_endpoint = os.environ.get("TELEMETRY_OTLP_ENDPOINT")
    original_sync_export = os.environ.get("TELEMETRY_SYNC_EXPORT")

    # Per-process port allocation: keeps parallel pytest sweeps from colliding.
    port_offset = (os.getpid() % 1000) * 10
    http_port = 16006 + port_offset
    grpc_port = 14317 + port_offset
    http_endpoint = f"http://localhost:{http_port}"
    grpc_endpoint = f"http://localhost:{grpc_port}"

    # Tag containers with the owning pid so we only ever clean up our own
    # leftovers — never another concurrent pytest process's container.
    container_name = f"phoenix_test_pid{os.getpid()}_{int(time.time() * 1000)}"

    # Kill leftover phoenix_test_pid<our-pid>_* containers from PRIOR runs of
    # this same pid (rare but possible if a previous run crashed). Scoping to
    # our own pid prevents stomping on parallel sweeps.
    leftover = subprocess.run(
        ["docker", "ps", "-q", "--filter", f"name=phoenix_test_pid{os.getpid()}_"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    for cid in leftover.stdout.strip().splitlines():
        subprocess.run(
            ["docker", "rm", "-f", cid],
            check=False,
            capture_output=True,
            timeout=10,
        )

    # Set environment for tests
    os.environ["TELEMETRY_OTLP_ENDPOINT"] = grpc_endpoint
    os.environ["TELEMETRY_SYNC_EXPORT"] = "true"

    # Reset TelemetryManager to pick up new env vars
    TelemetryManager.reset()

    try:
        # Start Phoenix container
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                container_name,
                "--label",
                f"cogniverse-test-owner-pid={os.getpid()}",
                "-p",
                f"{http_port}:6006",  # HTTP port
                "-p",
                f"{grpc_port}:4317",  # gRPC port
                "-e",
                "PHOENIX_WORKING_DIR=/phoenix",
                "-e",
                "PHOENIX_ALLOW_EXTERNAL_RESOURCES=false",
                "arizephoenix/phoenix:20.16.0@sha256:d55a4ffac8c670e2d0bf72e44e81e32a73e832b7ce449e6e4567487adfa9d8d6",
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )

        # Wait for Phoenix to be ready
        max_wait_time = 60
        poll_interval = 2
        start_time = time.time()
        phoenix_ready = False

        while time.time() - start_time < max_wait_time:
            try:
                response = requests.get(http_endpoint, timeout=2)
                if response.status_code == 200:
                    phoenix_ready = True
                    break
            except Exception:
                pass
            time.sleep(poll_interval)

        if not phoenix_ready:
            logs_result = subprocess.run(
                ["docker", "logs", container_name],
                capture_output=True,
                text=True,
                timeout=5,
            )
            raise RuntimeError(
                f"Phoenix failed to start after {max_wait_time} seconds. Logs:\n{logs_result.stdout}\n{logs_result.stderr}"
            )

        yield {
            "container_name": container_name,
            "http_endpoint": http_endpoint,
            "grpc_endpoint": grpc_endpoint,
            # Bare host:port form (no scheme) for OTLP gRPC exporter consumers
            # like ConnectionConfig.otlp_endpoint, which expects "host:port".
            "otlp_endpoint": f"localhost:{grpc_port}",
            "http_port": http_port,
            "grpc_port": grpc_port,
        }

    finally:
        # Cleanup
        try:
            subprocess.run(
                ["docker", "stop", container_name],
                check=False,
                capture_output=True,
                timeout=30,
            )
            subprocess.run(
                ["docker", "rm", container_name],
                check=False,
                capture_output=True,
                timeout=10,
            )
        except Exception:
            try:
                subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    check=False,
                    capture_output=True,
                    timeout=10,
                )
            except Exception:
                pass

        # Restore environment
        if original_endpoint:
            os.environ["TELEMETRY_OTLP_ENDPOINT"] = original_endpoint
        else:
            os.environ.pop("TELEMETRY_OTLP_ENDPOINT", None)

        if original_sync_export:
            os.environ["TELEMETRY_SYNC_EXPORT"] = original_sync_export
        else:
            os.environ.pop("TELEMETRY_SYNC_EXPORT", None)


@pytest.fixture
def phoenix_client(phoenix_container):
    """Phoenix client for querying spans from Docker container"""
    from phoenix.client import Client

    return Client(base_url=phoenix_container["http_endpoint"])


@pytest.fixture
def telemetry_config_with_phoenix(phoenix_container):
    """
    Telemetry config for tests using real Phoenix Docker container.

    Depends on phoenix_container to ensure env vars are set.
    """
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )

    otlp_endpoint = os.getenv(
        "TELEMETRY_OTLP_ENDPOINT", phoenix_container["grpc_endpoint"]
    )
    config = TelemetryConfig(
        otlp_endpoint=otlp_endpoint,
        provider_config={
            "http_endpoint": phoenix_container["http_endpoint"],
            "grpc_endpoint": phoenix_container["grpc_endpoint"],
        },
        batch_config=BatchExportConfig(use_sync_export=True),
    )
    return config


@pytest.fixture
def telemetry_manager_with_phoenix(telemetry_config_with_phoenix):
    """
    Telemetry manager for tests using real Phoenix Docker container.

    Sets up telemetry manager as global singleton for the test.
    """
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()

    # Also clear evaluation registry cache to ensure evaluation providers
    # pick up the test's endpoint configuration
    from cogniverse_evaluation.providers.registry import get_evaluation_registry

    get_evaluation_registry().clear_cache()

    manager = TelemetryManager(config=telemetry_config_with_phoenix)
    telemetry_manager_module._telemetry_manager = manager

    yield manager

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()
    get_evaluation_registry().clear_cache()


# ==================== Backend Configuration Fixtures ====================


@pytest.fixture(scope="session", autouse=True)
def backend_config_env():
    """
    Set environment variables for backend configuration.

    Sets BACKEND_URL and BACKEND_PORT environment variables
    required by create_default_config_manager().

    Uses TEST_BACKEND_URL and TEST_BACKEND_PORT if available, otherwise
    defaults BACKEND_PORT to a deliberate dead sentinel (see below).

    This fixture is autouse=True so it applies to all tests automatically.
    """
    original_url = os.environ.get("BACKEND_URL")
    original_port = os.environ.get("BACKEND_PORT")

    # Dead sentinel: nothing listens here, and it is below the 40000-54544
    # test-Vespa allocation range so no test container ever binds it. A test
    # that resolves config without binding ``shared_vespa`` fails loudly here
    # — identically local and CI — instead of silently masking against an
    # ambient Vespa (a developer's k3d on :8080). Tests that need the real
    # store depend on ``shared_vespa``, which overrides this fixture (see
    # tests/backends/conftest.py).
    os.environ["BACKEND_URL"] = os.environ.get("TEST_BACKEND_URL", "http://localhost")
    os.environ["BACKEND_PORT"] = os.environ.get("TEST_BACKEND_PORT", "29071")

    yield

    # Restore original values
    if original_url is not None:
        os.environ["BACKEND_URL"] = original_url
    elif "BACKEND_URL" in os.environ:
        del os.environ["BACKEND_URL"]

    if original_port is not None:
        os.environ["BACKEND_PORT"] = original_port
    elif "BACKEND_PORT" in os.environ:
        del os.environ["BACKEND_PORT"]


@pytest.fixture(autouse=True)
def _fresh_adapter_resolver():
    """Each test starts with an empty active-adapter resolver.

    The process resolver keeps answers for a TTL and builds its registry from
    the backend environment once; without this, a registry built against the
    dead sentinel by one test would answer for a later test bound to
    ``shared_vespa``. It does not request ``monkeypatch``: an autouse request
    would move that fixture's teardown after other fixtures' teardowns.
    """
    import sys

    adapter_loader = sys.modules.get("cogniverse_agents.adapter_loader")
    if adapter_loader is not None:
        adapter_loader._RESOLVER = adapter_loader.ActiveAdapterResolver()
    yield


@pytest.fixture
def adapter_registry_without_adapters(monkeypatch):
    """Answer every active-adapter lookup from an empty in-memory store, so the
    agent under test runs on its base model."""
    from cogniverse_agents import adapter_loader
    from cogniverse_core.adapters import AdapterRegistry
    from tests.utils.memory_store import InMemoryAdapterStore

    registry = AdapterRegistry(store=InMemoryAdapterStore())
    monkeypatch.setattr(
        adapter_loader,
        "_RESOLVER",
        adapter_loader.ActiveAdapterResolver(registry_factory=lambda: registry),
    )
    return registry


@pytest.fixture
def vespa_adapter_registry(shared_vespa, monkeypatch):
    """Answer active-adapter lookups from ``shared_vespa``'s adapter_registry
    schema, which holds no adapter for a tenant the test did not register."""
    from cogniverse_agents import adapter_loader
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    registry = AdapterRegistry(
        store=VespaAdapterStore(
            backend_url="http://localhost", backend_port=shared_vespa["http_port"]
        )
    )
    monkeypatch.setattr(
        adapter_loader,
        "_RESOLVER",
        adapter_loader.ActiveAdapterResolver(registry_factory=lambda: registry),
    )
    return registry


@pytest.fixture(scope="session", autouse=True)
def cogniverse_test_config(backend_config_env, tmp_path_factory):
    """Point ``COGNIVERSE_CONFIG`` at an isolated production-config clone.

    The exact-model LM fixture validates the distinct configured Gemma
    endpoints and uses identical local sidecars only when necessary.
    """
    if os.environ.get("COGNIVERSE_CONFIG"):
        yield None
        return

    src_path = Path(__file__).resolve().parent.parent / "configs" / "config.json"
    if not src_path.exists():
        yield None
        return

    blob = json.loads(src_path.read_text())

    test_dir = tmp_path_factory.mktemp("cogniverse_test_config")
    schemas_link = test_dir / "schemas"
    schemas_src = (src_path.parent / "schemas").resolve()
    if schemas_src.exists() and not schemas_link.exists():
        schemas_link.symlink_to(schemas_src, target_is_directory=True)
    test_path = test_dir / "config.json"
    test_path.write_text(json.dumps(blob))

    original = os.environ.get("COGNIVERSE_CONFIG")
    os.environ["COGNIVERSE_CONFIG"] = str(test_path)

    yield str(test_path)

    if original is not None:
        os.environ["COGNIVERSE_CONFIG"] = original
    elif "COGNIVERSE_CONFIG" in os.environ:
        del os.environ["COGNIVERSE_CONFIG"]


def _complete_primary_only_lm_config(config_path: Path) -> None:
    """Keep the required LMConfig shape while provisioning only the primary."""
    try:
        config = json.loads(config_path.read_text())
    except (OSError, ValueError) as exc:
        pytest.fail(
            f"primary-only LM activation produced unreadable config "
            f"{config_path}: {exc}",
            pytrace=False,
        )
    llm_config = config.get("llm_config")
    primary = llm_config.get("primary") if isinstance(llm_config, dict) else None
    if not isinstance(primary, dict) or not primary:
        pytest.fail(
            "primary-only LM activation produced no llm_config.primary",
            pytrace=False,
        )
    teacher = dict(primary)
    teacher["model"] = _UNPROVISIONED_TEACHER_MODEL
    llm_config["teacher"] = teacher
    pending = config_path.with_name(
        f".{config_path.name}.{threading.get_ident()}.complete.tmp"
    )
    try:
        pending.write_text(json.dumps(config, indent=2))
        os.replace(pending, config_path)
    finally:
        pending.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def ensure_served_llms(request, cogniverse_test_config):
    """Point the session at the served chat LMs the collected tests need.

    Resolves each selected role (primary, and the leased teacher when a test
    needs it) to the remote endpoint serving its exact model, writes them into
    a session config, and restores the environment on teardown.
    """
    from tests.utils.hermetic_llm import (
        MODEL,
        TEACHER_MODEL,
        LlmUnavailableError,
        activate_llms,
        ensure_llm,
    )
    from tests.utils.teacher_lease import (
        TeacherLeaseError,
        lease_teacher_for_session,
        release_session_teacher,
    )

    original_config = os.environ.get("COGNIVERSE_CONFIG")
    original_api_base = os.environ.get("TEST_LLM_API_BASE")
    original_model = os.environ.get("TEST_LLM_MODEL")
    original_openai_key = os.environ.get("OPENAI_API_KEY")
    source_config = Path(
        cogniverse_test_config
        or original_config
        or Path(__file__).resolve().parent.parent / "configs" / "config.json"
    )
    required_roles = {
        role
        for item in request.session.items
        for role in getattr(item, "_cogniverse_lm_roles", ())
    }
    teacher_tests = "teacher" in required_roles
    if not required_roles:
        required_roles = {"primary", "teacher"}
    primary_api_base = ensure_llm(model=MODEL)
    teacher_api_base = None
    if "teacher" in required_roles:
        try:
            if teacher_tests:
                request.addfinalizer(release_session_teacher)
                lease_teacher_for_session()
            teacher_api_base = ensure_llm(model=TEACHER_MODEL)
        except (LlmUnavailableError, TeacherLeaseError):
            # The lease and the resolver keep their failure;
            # tests/fixtures/llm.py raises it for each test that needs the
            # teacher, and only those.
            teacher_api_base = None
    session_config = activate_llms(
        primary_api_base,
        teacher_api_base,
        source_config=source_config,
    )
    try:
        if teacher_api_base is None:
            _complete_primary_only_lm_config(session_config)
        yield
    finally:
        if original_config is None:
            os.environ.pop("COGNIVERSE_CONFIG", None)
        else:
            os.environ["COGNIVERSE_CONFIG"] = original_config
        if original_api_base is None:
            os.environ.pop("TEST_LLM_API_BASE", None)
        else:
            os.environ["TEST_LLM_API_BASE"] = original_api_base
        if original_model is None:
            os.environ.pop("TEST_LLM_MODEL", None)
        else:
            os.environ["TEST_LLM_MODEL"] = original_model
        if original_openai_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = original_openai_key
        session_config.unlink(missing_ok=True)


@pytest.fixture
def config_manager(backend_config_env):
    """
    Create ConfigManager with backend store for testing.

    Requires backend_config_env fixture to set environment variables.
    """
    from cogniverse_foundation.config.utils import create_default_config_manager

    return create_default_config_manager()


@pytest.fixture
def config_manager_memory():
    """
    Create ConfigManager with in-memory store for unit testing.

    Does not require any backend infrastructure (Vespa, etc.).
    Use this for unit tests that test business logic without
    needing real backend connectivity.
    """
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


@pytest.fixture(scope="session")
def workflow_state_redis_url():
    """Test-owned Redis for cross-process workflow-state coordination.

    tests/ingestion/conftest.py re-exports this fixture for runs rooted
    there, so a whole-tree session can set it up once per conftest; each
    container is named by its port as well as the session's pid.
    """
    import subprocess

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    container_name = f"cogniverse-workflow-state-{os.getpid()}-{port}"
    result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            f"{port}:6379",
            "redis:7.4-alpine",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"Failed to start workflow-state Redis: {result.stderr}")

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ping = subprocess.run(
            ["docker", "exec", container_name, "redis-cli", "ping"],
            capture_output=True,
            text=True,
        )
        if ping.stdout.strip() == "PONG":
            break
        time.sleep(0.25)
    else:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)
        pytest.fail("Workflow-state Redis did not become ready within 30 seconds")

    try:
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)


@pytest.fixture
def shared_state_redis_url(request):
    """Redis for the state every runtime process shares.

    ``COGNIVERSE_TEST_REDIS_URL`` names an already-running Redis; otherwise
    the session's test-owned container serves it.
    """
    import os

    return os.environ.get("COGNIVERSE_TEST_REDIS_URL") or request.getfixturevalue(
        "workflow_state_redis_url"
    )


@pytest_asyncio.fixture
async def shared_state_redis(shared_state_redis_url):
    """A client built as the runtime builds its own, closed after the test."""
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    client = await connect_shared_state_redis(shared_state_redis_url)
    yield client
    await client.aclose()


@pytest.fixture
def own_redis():
    """A Redis container this test alone uses, and callables that pause and
    unpause it.

    Yields ``(url, pause, resume)``; the container is unpaused and removed
    on teardown whatever the test did to it.
    """
    import socket
    import subprocess
    import time
    import uuid

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    name = f"cogniverse-paused-redis-{uuid.uuid4().hex[:8]}"
    started = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"127.0.0.1:{port}:6379",
            "redis:7.4-alpine",
        ],
        capture_output=True,
        text=True,
    )
    if started.returncode != 0:
        pytest.fail(f"Failed to start Redis: {started.stderr}")
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            ping = subprocess.run(
                ["docker", "exec", name, "redis-cli", "ping"],
                capture_output=True,
                text=True,
            )
            if ping.stdout.strip() == "PONG":
                break
            time.sleep(0.25)
        else:
            pytest.fail("Redis did not become ready within 30 seconds")

        def pause():
            subprocess.run(["docker", "pause", name], check=True, capture_output=True)

        def resume():
            subprocess.run(["docker", "unpause", name], check=True, capture_output=True)

        yield f"redis://127.0.0.1:{port}/0", pause, resume
    finally:
        subprocess.run(["docker", "unpause", name], capture_output=True)
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


class ClusterEventsOnOwnLoop:
    """A real cluster-events worker on the test Redis, running on an event
    loop of its own, so a route served by any loop (a sync ``TestClient``'s
    portal, the test's own) publishes through it."""

    def __init__(self, redis_url: str, handlers: dict):
        import asyncio
        import uuid

        from cogniverse_runtime.cluster_events import ClusterEvents

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="test-cluster-events", daemon=True
        )
        self._thread.start()
        self.events = ClusterEvents(
            redis_url,
            f"test-worker-{uuid.uuid4().hex[:8]}",
            handlers,
            channel=f"cogniverse:test-events:{uuid.uuid4().hex[:8]}",
        )
        self._run(self.events.start())

    def _run(self, coroutine):
        import asyncio

        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(60)

    async def publish(self, kind, payload, *, timeout_s):
        import asyncio

        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(
                self.events.publish(kind, payload, timeout_s=timeout_s), self._loop
            )
        )

    def close(self) -> None:
        try:
            self._run(self.events.close())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=10)
            self._loop.close()


@pytest.fixture(scope="module")
def profile_change_events(request):
    """Wire the admin routes' config events channel, as the runtime's
    lifespan does, with this process as its one worker: a profile write
    publishes ``backend_profiles_changed`` and this process drops the
    tenant's held profiles before the write answers. Module-scoped, so a
    module's own setup can write profiles through the routes."""
    from cogniverse_runtime.cluster_events import CONFIG_EVENT_HANDLERS
    from cogniverse_runtime.routers import admin

    redis_url = os.environ.get("COGNIVERSE_TEST_REDIS_URL") or request.getfixturevalue(
        "workflow_state_redis_url"
    )
    channel = ClusterEventsOnOwnLoop(redis_url, CONFIG_EVENT_HANDLERS)
    previous = admin._config_events
    admin.set_config_events(channel)
    try:
        yield channel
    finally:
        admin.set_config_events(previous)
        channel.close()


@pytest.fixture(scope="module")
def config_change_events(request):
    """Wire the config routes' events channel, as the runtime's lifespan
    does, with this process as its one worker: a config save, restore or
    import publishes ``configs_changed`` and this process drops what its
    config managers hold for the tenant before the write answers."""
    from cogniverse_runtime.cluster_events import (
        CONFIGS_CHANGED,
        release_held_configs,
    )
    from cogniverse_runtime.routers import config_entries

    redis_url = os.environ.get("COGNIVERSE_TEST_REDIS_URL") or request.getfixturevalue(
        "workflow_state_redis_url"
    )
    channel = ClusterEventsOnOwnLoop(redis_url, {CONFIGS_CHANGED: release_held_configs})
    previous = config_entries._config_events
    config_entries.set_config_events(channel)
    try:
        yield channel
    finally:
        config_entries.set_config_events(previous)
        channel.close()


@pytest.fixture
def dead_redis_url():
    """A Redis URL on a port nothing listens on."""
    import socket

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    return f"redis://127.0.0.1:{port}/0"


@pytest.fixture
def workflow_store(telemetry_manager_with_phoenix, workflow_state_redis_url):
    """Resolve a workflow store via the registry — same path production uses.

    Going through ``WorkflowStoreRegistry`` (entry-point discovery + cache)
    rather than constructing ``TelemetryWorkflowStore(...)`` directly means a
    new backend lights up here automatically once it registers against the
    ``cogniverse.workflow.stores`` entry-point group.

    Backed by a real Phoenix provider so the store exercises the true
    ``ArtifactManager`` → Phoenix round-trip rather than an in-memory double.
    """
    from cogniverse_core.registries import WorkflowStoreRegistry

    provider = telemetry_manager_with_phoenix.get_provider(
        tenant_id="workflow-store-test"
    )
    # Telemetry store is process-wide (multi-tenant internally); evict any
    # instance cached under a stale provider so each test gets a clean resolve.
    WorkflowStoreRegistry.clear_cache()
    store = WorkflowStoreRegistry.get(
        name="telemetry",
        config={
            "telemetry_provider": provider,
            "redis_url": workflow_state_redis_url,
        },
    )
    store.initialize()
    return store


@pytest.fixture
async def session_redis(workflow_state_redis_url):
    """A client on the test Redis, opened the way the runtime opens its own."""
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    client = await connect_shared_state_redis(workflow_state_redis_url)
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
def conversation_ledger(session_redis):
    """The runtime's ConversationLedger, sized as the runtime sizes it, in a key
    namespace no other test shares."""
    import uuid

    from cogniverse_runtime.agent_dispatcher import (
        CONVERSATION_PERSIST_FAILURE_CAPACITY,
        CONVERSATION_SAVE_LEASE_S,
    )
    from cogniverse_runtime.session_state import ConversationLedger

    return ConversationLedger(
        session_redis,
        save_lease_s=CONVERSATION_SAVE_LEASE_S,
        failure_capacity=CONVERSATION_PERSIST_FAILURE_CAPACITY,
        key_prefix=f"test:conversation:{uuid.uuid4().hex}",
    )


@pytest.fixture
def continuation_store(session_redis):
    """The runtime's ContinuationStore in a key namespace no other test shares."""
    import uuid

    from cogniverse_runtime.session_state import ContinuationStore

    return ContinuationStore(
        session_redis, key_prefix=f"test:continuation:{uuid.uuid4().hex}"
    )


# shared_vespa — the single canonical Vespa container for the whole sweep.
#
# Every per-package conftest that used to spawn its own Vespa Docker container
# (vespa_instance, ingestion_vespa_backend, shared_system_vespa, vespa_with_schema,
# eval_vespa_instance, shared_memory_vespa) now re-exports this fixture and uses
# tenant-scoped schemas for isolation. Vespa is multi-tenant by design — a
# unique tenant_id per test gives the same isolation as a fresh container, at a
# fraction of the RAM cost. The kernel OOM-killer was picking individual Vespa
# containers under host RAM pressure, breaking unrelated tests; one container
# pinned with --oom-score-adj=-1000 ends that class of cascade.


def _vespa_wait_for_config_ready(config_port: int, timeout: int = 120) -> bool:
    """Poll the Vespa config server until it serves /state/v1/health."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            resp = requests.get(
                f"http://localhost:{config_port}/state/v1/health", timeout=2
            )
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def _vespa_wait_for_data_port_ready(data_port: int, timeout: int = 120) -> bool:
    """Poll the Vespa data port until it serves /state/v1/health."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            resp = requests.get(
                f"http://localhost:{data_port}/state/v1/health", timeout=2
            )
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def _vespa_wait_for_query_ready(data_port: int, timeout: int = 120) -> bool:
    """Poll until the content cluster can actually serve a query.

    ``/state/v1/health`` flips to 200 as soon as the container process is up,
    but the content node can still report zero ready nodes — a query then comes
    back 503 with "Connection failure on nodes with distribution-keys". Config
    seeding queries the store immediately, so gate the yield on a real query
    returning 200 with no ``root.errors`` to keep it from racing convergence.
    """
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            resp = requests.get(
                f"http://localhost:{data_port}/search/",
                params={
                    "yql": "select * from sources * where true limit 0",
                    "timeout": "1s",
                },
                timeout=5,
            )
            if resp.status_code == 200:
                errors = resp.json().get("root", {}).get("errors", [])
                if not errors:
                    return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def _shared_vespa_application_package(metadata_schemas):
    """Build the shared test package with room above the host disk watermark."""
    from vespa.configuration.services import (
        container,
        content,
        disk,
        document,
        document_api,
        document_processing,
        documents,
        memory,
        node,
        nodes,
        redundancy,
        resource_limits,
        search,
        services,
        tuning,
    )
    from vespa.package import ApplicationPackage, ServicesConfiguration

    from cogniverse_vespa.vespa_schema_manager import (
        FEED_BLOCK_DISK_LIMIT,
        FEED_BLOCK_MEMORY_LIMIT,
    )

    services_vt = services(
        container(id="cogniverse_container", version="1.0")(
            search(),
            document_api(),
            document_processing(),
        ),
        content(id="cogniverse_content", version="1.0")(
            redundancy("1"),
            documents(
                *[
                    document(type=schema.name, mode=schema.mode)
                    for schema in metadata_schemas
                ]
            ),
            nodes(node(distribution_key="0", hostalias="node1")),
            tuning(
                resource_limits(
                    disk(f"{FEED_BLOCK_DISK_LIMIT:.2f}"),
                    memory(f"{FEED_BLOCK_MEMORY_LIMIT:.2f}"),
                )
            ),
        ),
        version="1.0",
    )
    return ApplicationPackage(
        name="cogniverse",
        schema=metadata_schemas,
        services_config=ServicesConfiguration(
            application_name="cogniverse",
            services_config=services_vt,
        ),
    )


def _shared_vespa_run_args(*, owner_pid: int, docker_platform: str) -> list[str]:
    """Return the isolated runtime contract for the shared Vespa container."""
    return [
        # The owner label lets the next session reap this container
        # when SIGKILL prevents the fixture's finally block.
        "--label",
        f"cogniverse-test-owner-pid={owner_pid}",
        "--platform",
        docker_platform,
        # Losing the shared Vespa mid-session breaks every downstream
        # test; transient inference sidecars are cheaper to restart.
        "--oom-score-adj=-1000",
        "--tmpfs",
        "/opt/vespa/var/db/vespa/search:rw,size=8g,uid=1000,gid=1000,mode=0755",
    ]


@pytest.fixture(scope="session")
def shared_vespa():
    """One Vespa container per pytest session, pinned against OOM-kill.

    Deploys ONLY the four metadata schemas (organization, tenant, config,
    adapter_registry) at startup. Per-test data schemas (agent_memories,
    wiki_pages, provenance, video_*, code_*, etc.) are deployed at test
    time via SchemaRegistry.deploy_schema(tenant_id, base_schema_name)
    using a unique tenant_id derived from the test's module + function
    name. Per-test teardown wipes only that tenant's schemas, leaving the
    shared Vespa otherwise untouched.

    Yields a dict::

        {
            "http_port": <int>,         # Vespa data port
            "config_port": <int>,       # Vespa config-server port
            "container_name": <str>,
            "base_url": "http://localhost:<http_port>",
        }

    Per-package conftests should re-export this fixture via::

        from tests.conftest import shared_vespa  # noqa: F401

    Tests acquire their own tenant via the per-package ``vespa_tenant``
    fixture (see ``tests/utils/vespa_test_helpers.py``).
    """
    import platform
    import subprocess

    from tests.utils.docker_utils import start_docker_container_with_port_retry

    # Reap labelled containers whose owning pytest died without teardown
    # (SIGKILL skips the finally) — a dead session's Vespa JVM holds GBs.
    from tests.utils.vllm_sidecar import reap_dead_owner_containers

    reap_dead_owner_containers()

    machine = platform.machine().lower()
    docker_platform = (
        "linux/arm64" if machine in ("arm64", "aarch64") else "linux/amd64"
    )

    container_name, http_port, config_port = start_docker_container_with_port_retry(
        "tests.conftest",
        name_prefix="backend-tests",
        image="vespaengine/vespa:8.668.5",
        container_ports=(8080, 19071),
        extra_run_args=_shared_vespa_run_args(
            owner_pid=os.getpid(), docker_platform=docker_platform
        ),
        max_attempts=5,
    )

    try:
        if not _vespa_wait_for_config_ready(config_port, timeout=120):
            pytest.fail(
                f"shared_vespa config-server (port {config_port}) not ready in 120s"
            )

        # Config-server ready != data port ready. Vespa's internal services
        # need a few seconds to wire up after the container reports config
        # readiness; without this the first deploy can race them.
        time.sleep(10)

        # Clear singleton state in case a prior session left stale references.
        from cogniverse_core.memory.manager import Mem0MemoryManager
        from cogniverse_core.registries.backend_registry import BackendRegistry

        Mem0MemoryManager._instances.clear()
        BackendRegistry._backend_instances.clear()
        BackendRegistry._shared_schema_registry = None

        # Deploy ONLY the four metadata schemas. Data schemas are per-test.
        from cogniverse_vespa.metadata_schemas import (
            create_adapter_registry_schema,
            create_config_metadata_schema,
            create_organization_metadata_schema,
            create_tenant_metadata_schema,
        )
        from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

        metadata_schemas = [
            create_organization_metadata_schema(),
            create_tenant_metadata_schema(),
            create_config_metadata_schema(),
            create_adapter_registry_schema(),
        ]
        app_package = _shared_vespa_application_package(metadata_schemas)
        schema_mgr = VespaSchemaManager(
            backend_endpoint="http://localhost",
            backend_port=config_port,
        )
        schema_mgr._deploy_package(lambda: app_package)

        if not _vespa_wait_for_data_port_ready(http_port, timeout=120):
            pytest.fail(
                f"shared_vespa data port {http_port} not ready 120s after metadata deploy"
            )

        # Health-200 != query-ready: the content node may still have zero ready
        # nodes. Gate on a real query so config seeding never races convergence.
        if not _vespa_wait_for_query_ready(http_port, timeout=120):
            pytest.fail(
                f"shared_vespa content cluster (port {http_port}) not query-ready "
                f"120s after metadata deploy"
            )

        yield {
            "http_port": http_port,
            "config_port": config_port,
            "container_name": container_name,
            "base_url": f"http://localhost:{http_port}",
        }

    finally:
        try:
            from cogniverse_core.memory.manager import Mem0MemoryManager
            from cogniverse_core.registries.backend_registry import BackendRegistry

            Mem0MemoryManager._instances.clear()
            BackendRegistry.clear_instances()
        finally:
            subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)


@pytest.fixture(scope="session")
def seeded_config_vespa(shared_vespa):
    """``shared_vespa`` with baseline system + telemetry config seeded, and
    ``BACKEND_URL``/``BACKEND_PORT`` pointed at it.

    Tests that read config depend on this so they read real, *present* config
    from the store — never a phantom default (``get_system_config`` /
    ``get_telemetry_config`` fall back to defaults on an absent key, which
    silently hides a test that never provisioned its config) and never an
    ambient Vespa. Pure-unit tests that don't read config skip it.
    """
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import SystemConfig
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_vespa.config.config_store import VespaConfigStore

    port = shared_vespa["http_port"]
    cm = ConfigManager(
        store=VespaConfigStore(backend_url="http://localhost", backend_port=port)
    )
    cm.set_system_config(
        SystemConfig(backend_url="http://localhost", backend_port=port)
    )
    cm.set_telemetry_config(TelemetryConfig(), tenant_id=SYSTEM_TENANT_ID)

    prev = (os.environ.get("BACKEND_URL"), os.environ.get("BACKEND_PORT"))
    os.environ["BACKEND_URL"] = "http://localhost"
    os.environ["BACKEND_PORT"] = str(port)
    yield shared_vespa
    for key, value in zip(("BACKEND_URL", "BACKEND_PORT"), prev):
        if value is not None:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)


@pytest.fixture(scope="session")
def ephemeral_k8s_cluster(tmp_path_factory):
    """Test-owned Kubernetes API server (agentless k3s in Docker).

    Yields ``{"container", "kubeconfig", "port"}`` with the ``cogniverse``
    namespace and the minimal Argo CronWorkflow CRD already installed.
    Consuming modules point ``kubectl`` at it by monkeypatching the
    ``KUBECONFIG`` env var per test, so production code that shells out to
    kubectl hits a cluster this session owns — never a developer's k3d
    cluster or its live Secrets/CronWorkflows.
    """
    from tests.utils.k8s_api_server import start_k8s_api_server, stop_k8s_api_server

    info = start_k8s_api_server(tmp_path_factory.mktemp("k8s-api-server"))
    yield info
    stop_k8s_api_server(info["container"])


@pytest.fixture(autouse=True)
def _reset_request_contextvars():
    """Reset MemoryAwareMixin's per-request ContextVars around every test.

    The artefact overlay, session id, and memory tenant id live in
    module-level ContextVars (so a dispatcher-shared agent doesn't bleed
    state across concurrent requests). In sync tests that share the
    main-thread context, one test's set() would otherwise leak into the
    next — a leaked tenant id makes every ``_current_memory_tenant_id``
    read resolve a foreign tenant instead of the instance attribute; this
    guarantees a clean baseline per test.
    """
    from cogniverse_agents import memory_aware_mixin as _m

    _m._DISPATCHED_ARTEFACT.set(None)
    _m._MEMORY_SESSION_ID.set(None)
    _m._MEMORY_TENANT_ID.set(None)
    yield
    _m._DISPATCHED_ARTEFACT.set(None)
    _m._MEMORY_SESSION_ID.set(None)
    _m._MEMORY_TENANT_ID.set(None)


@pytest.fixture(autouse=True)
def _restore_telemetry_endpoint_overrides():
    """Keep the process's telemetry endpoint overrides to the test that set
    them.

    ``configure_telemetry_endpoints`` records process-wide endpoints that every
    later ``get_telemetry_manager`` build applies over its own config. An
    entrypoint a test runs sets them, so without this a manager a later test
    builds from its own config exports to that entrypoint's endpoints instead.
    """
    import sys

    manager = sys.modules.get("cogniverse_foundation.telemetry.manager")
    saved = dict(manager._endpoint_overrides) if manager is not None else None
    yield
    manager = sys.modules.get("cogniverse_foundation.telemetry.manager")
    if manager is not None:
        with manager._telemetry_manager_lock:
            manager._endpoint_overrides.clear()
            manager._endpoint_overrides.update(
                saved or {"otlp_endpoint": None, "http_endpoint": None}
            )


@pytest.fixture(autouse=True)
def _reset_dataset_frame_cache():
    """Give every test its own ``evaluation_task`` dataset-frame memo.

    ``evaluation_task`` memoises the fetched Phoenix DataFrame in a
    module-level dict keyed by ``(provider.http_endpoint, dataset_name)`` so
    one experiment sweep fetches a dataset once across its profile x strategy
    tasks. The test Phoenix endpoint is derived from the pid, so it is
    byte-identical for the whole session while ``phoenix_container`` is
    module-scoped — a later module's task for the same dataset name hits the
    memo and returns the previous module's rows without ever contacting the
    live container. Scoping the memo to a test keeps the within-sweep reuse
    and drops the cross-test reuse.

    Goes through ``sys.modules`` rather than importing: a memo can only exist
    once something loaded the module, and importing it eagerly would put
    inspect_ai's ~0.7s import on the front of every session, including ones
    that never evaluate anything.
    """
    import sys

    def _clear():
        task_mod = sys.modules.get("cogniverse_evaluation.core.task")
        if task_mod is not None:
            task_mod._DATASET_FRAMES.clear()

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def _release_dspy_config_ownership():
    """Give every test a free dspy ambient-config ownership slot.

    ``dspy.configure`` records the thread and async task that first called
    it in module globals, and rejects later calls from anywhere else. Those
    globals are never cleared when the owning task finishes, so one async
    test that configures dspy makes every subsequent ``dspy.configure`` in
    the session raise — for code paths that legitimately configure once per
    process (the runtime lifespan, the ingestion worker) that turns into a
    failure with no relation to the test that caused it. Releasing the slot
    per test keeps the ownership rule meaningful within a test while
    preventing it from leaking across the session. The bound LM itself is
    left alone; only the ownership markers are cleared.
    """
    import importlib

    # Import the MODULE: ``from dspy.dsp.utils import settings`` binds the
    # Settings singleton, and assigning the ownership names onto it would
    # silently create dead instance attributes instead of clearing the
    # module globals dspy.configure actually reads.
    dspy_settings = importlib.import_module("dspy.dsp.utils.settings")

    dspy_settings.config_owner_thread_id = None
    dspy_settings.config_owner_async_task = None
    yield
    dspy_settings.config_owner_thread_id = None
    dspy_settings.config_owner_async_task = None
