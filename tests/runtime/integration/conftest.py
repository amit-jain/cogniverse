"""
Integration test configuration for runtime integration tests.

Provides shared Vespa Docker instance with metadata schemas deployed,
plus ConfigManager, SchemaLoader, and FastAPI TestClient fixtures
wired with real dependencies including the served query encoder.
"""

import dataclasses
import json
import logging
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import dspy
import pytest
import redis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.testclient import TestClient as StarletteTestClient

# Import vespa backend to trigger self-registration
import cogniverse_vespa  # noqa: F401
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    LLMEndpointConfig,
    SystemConfig,
)
from cogniverse_foundation.config.utils import get_config
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.cluster_events import CONFIG_EVENT_CHANNEL
from cogniverse_runtime.routers import health, search
from cogniverse_vespa.config.config_store import VespaConfigStore

# Re-export the canonical session-scoped Vespa from the project root.
from tests.conftest import shared_vespa  # noqa: F401, E402
from tests.utils.a2a_protocol import a2a_app
from tests.utils.llm_config import get_llm_base_url, get_llm_model
from tests.utils.vespa_test_helpers import deploy_tenant_schema, shipped_profile
from tests.utils.web_client import build_web_client, install_web_client

logger = logging.getLogger(__name__)

SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"

VIDEO_SCHEMA = "video_embeddinggemma2_sv_chunk_30s"
EMBEDDING_MODEL = "google/embeddinggemma-2"

# The peer tenant seeded with one profile of its own. Named here so a
# tenant-scoping test pins the whole advertised set from what was seeded
# rather than restating it.
TENANT_B = "tenant_b"
TENANT_B_PROFILE = BackendProfileConfig(
    profile_name="tenant_b_profile",
    type="video",
    schema_name=VIDEO_SCHEMA,
    embedding_model=EMBEDDING_MODEL,
    extra_config={"default_ranking": "default"},
)


@pytest.fixture(scope="module")
def vespa_instance(shared_vespa):  # noqa: F811
    """Compatibility shim: yields the dict shape runtime/integration tests
    expect (``http_port``, ``config_port``, ``base_url``, ``container_name``)
    backed by the project-wide ``shared_vespa``.

    Deploys two baseline schemas under tenant ``test:unit`` (which
    canonicalizes to itself, sanitising to the ``test_unit`` schema
    suffix runtime tests query): ``{VIDEO_SCHEMA}_test_unit``
    and ``agent_memories_test_unit``. Goes through SchemaRegistry so the
    deploy merges with any other tenants' schemas already on
    shared_vespa instead of full-replacing them.

    Singleton state is cleared at fixture entry so tests don't inherit
    a backend pointing at a torn-down container from a prior module.
    """
    # Clear stale singleton state inherited from other modules.
    BackendRegistry._instance = None
    BackendRegistry._backend_instances.clear()
    BackendRegistry._shared_schema_registry = None

    # Pre-deploy the two baseline schemas via SchemaRegistry (merge-safe).
    deploy_tenant_schema(
        shared_vespa,
        tenant_id="test:unit",
        base_schema_name=VIDEO_SCHEMA,
    )
    deploy_tenant_schema(
        shared_vespa,
        tenant_id="test:unit",
        base_schema_name="agent_memories",
    )

    # Reset singletons so tests start with a clean slate (the deploy
    # above populated registry caches that may collide with what tests
    # construct themselves).
    BackendRegistry._backend_instances.clear()

    yield {
        "http_port": shared_vespa["http_port"],
        "config_port": shared_vespa["config_port"],
        "base_url": shared_vespa["base_url"],
        "container_name": shared_vespa["container_name"],
    }
    # No teardown — shared_vespa owns the container. Clear singletons
    # so the next module gets a fresh registry.
    try:
        BackendRegistry._instance = None
        BackendRegistry._backend_instances.clear()
        BackendRegistry._shared_schema_registry = None
    except Exception as cleanup_err:
        logger.warning(f"BackendRegistry cleanup failed: {cleanup_err}")


@pytest.fixture(scope="module")
def video_search_url(config_manager, remote_inference):
    """Resolve the cluster's EmbeddingGemma 2 service and register its URL under
    the embedding service names the video profiles reference: the shipped ones
    name ``vllm_omni_embed`` and the ``test_chunks`` profile names
    ``test_embedding``. The model is served only remotely, so the SearchAgent's
    eager encoder build needs this URL. Tests that dispatch the search agent
    depend on this."""
    url = remote_inference.resolve("vllm_omni_embed").base_url
    sys_cfg = config_manager.get_system_config()
    sys_cfg.inference_service_urls = dict(sys_cfg.inference_service_urls)
    sys_cfg.inference_service_urls["vllm_omni_embed"] = url
    sys_cfg.inference_service_urls["test_embedding"] = url
    config_manager.set_system_config(sys_cfg)
    QueryEncoderFactory._encoder_cache.clear()
    yield url
    QueryEncoderFactory._encoder_cache.clear()


@pytest.fixture(scope="module")
def config_manager(vespa_instance):
    """
    ConfigManager backed by real VespaConfigStore.

    Seeds SystemConfig with backend_url/port pointing at the test Vespa container,
    and adds two test profiles for the default tenant.
    """
    store = VespaConfigStore(
        backend_url="http://localhost",
        backend_port=vespa_instance["http_port"],
    )

    cm = ConfigManager(store=store)

    system_config = SystemConfig(
        backend_url="http://localhost",
        backend_port=vespa_instance["http_port"],
    )
    cm.set_system_config(system_config)

    cm.add_backend_profile(
        BackendProfileConfig(
            profile_name="test_chunks",
            type="video",
            schema_name=VIDEO_SCHEMA,
            embedding_model=EMBEDDING_MODEL,
            embedding_type="single_vector",
            model_loader="embeddinggemma2",
            # The URL for this service name is injected into
            # SystemConfig.inference_service_urls by the search test once the
            # service is resolved (video_search_url).
            extra_config={
                "inference_services": {"embedding": "test_embedding"},
                "default_ranking": "default",
            },
        ),
        tenant_id="test:unit",
    )
    single_vector_video = shipped_profile(
        profile_type="video",
        embedding_type="single_vector",
        model_loader="embeddinggemma2",
        modalities=("video", "audio"),
    )
    cm.add_backend_profile(
        dataclasses.replace(single_vector_video, profile_name="test_embeddinggemma2"),
        tenant_id="test:unit",
    )

    # Tests under this module use per-test tenant_ids to isolate Mem0 /
    # Phoenix / config state between cases. Each needs the production default
    # video profile registered under its own
    # tenant so the search router can resolve the profile. The list is
    # test-ergonomics only — it has nothing to do with schema deployment,
    # which VespaBackend.deploy_schemas now discovers from Vespa directly.
    _per_test_tenants = [
        "test:unit",
        "qm_real_test",
        "force_cycle_test",
        "force_cycle_live_test",
        "xgboost_gate_test",
        "xgboost_skip_test",
    ]
    for _tenant in _per_test_tenants:
        cm.add_backend_profile(
            BackendProfileConfig(
                profile_name=VIDEO_SCHEMA,
                type="video",
                schema_name=VIDEO_SCHEMA,
                embedding_model=EMBEDDING_MODEL,
                extra_config={"default_ranking": "default"},
            ),
            tenant_id=_tenant,
        )

    cm.add_backend_profile(TENANT_B_PROFILE, tenant_id=TENANT_B)
    # A profile is servable, and so advertised, only while this tenant's schema
    # for it is deployed. Deploying through the registry writes the row under
    # the canonical tenant id the servability read looks up, which a row
    # written straight to the store under the bare id never matches.
    deploy_tenant_schema(
        vespa_instance,
        tenant_id=TENANT_B,
        base_schema_name=TENANT_B_PROFILE.schema_name,
        config_manager=cm,
    )

    # Seed SchemaRegistry with the baseline schemas the vespa_instance
    # fixture pre-deployed directly to Vespa. Without these entries, the
    # SchemaRegistry cache has no record of "agent_memories_test_unit" /
    # "{VIDEO_SCHEMA}_test_unit", so when a test-time
    # deploy_schemas() call discovers them in the live cluster, the backend
    # has no schema definition to reconstruct and (correctly) refuses to
    # silently drop them. We register each (tenant_id, base_schema) pair
    # whose physical name was materialised in Vespa.
    from datetime import datetime, timezone

    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    # Register under the canonical tenant id so the ConfigStore key matches
    # what deploy_schema/register_schema write (both canonicalize their
    # tenant_id). The physical Vespa schema suffix is the sanitised canonical
    # form ("test:unit" -> "test_unit").
    # Every tenant above also needs the registry row for its profile's schema:
    # a profile whose tenant schema is not deployed is not servable and the
    # search router never advertises or searches it.
    video_schema = VIDEO_SCHEMA
    baseline_schemas = [
        (seed_tenant, base_name, f"{base_name}_schema.json")
        for seed_tenant, base_name in (
            [("test:unit", video_schema), ("test:unit", "agent_memories")]
            + [("test:unit", "video_embeddinggemma2_sv_chunk_6s")]
            + [(tenant, video_schema) for tenant in _per_test_tenants[1:]]
        )
    ]
    for seed_tenant_id, base_name, schema_filename in baseline_schemas:
        seed_suffix = canonical_tenant_id(seed_tenant_id).replace(":", "_")
        schema_path = SCHEMAS_DIR / schema_filename
        with open(schema_path) as f:
            reg_schema_json = json.load(f)
        full_name = f"{base_name}_{seed_suffix}"
        reg_schema_json["name"] = full_name
        reg_schema_json["document"]["name"] = full_name

        cm.store.set_config(
            tenant_id=seed_tenant_id,
            scope=ConfigScope.SCHEMA,
            service="schema_registry",
            config_key=f"schema_{base_name}",
            config_value={
                "tenant_id": seed_tenant_id,
                "base_schema_name": base_name,
                "full_schema_name": full_name,
                "schema_definition": json.dumps(reg_schema_json),
                "config": {},
                "deployment_time": datetime.now(timezone.utc).isoformat(),
            },
        )

    return cm


@pytest.fixture(scope="module")
def schema_loader():
    """FilesystemSchemaLoader from configs/schemas/."""
    return FilesystemSchemaLoader(SCHEMAS_DIR)


@pytest.fixture(scope="session")
def built_client(tmp_path_factory):
    """``clients/web`` installed from its lockfile and built once for the
    session; the browser suites serve its ``dist`` and never write to it."""
    return build_web_client(install_web_client(tmp_path_factory.mktemp("web_ops")))


@pytest.fixture(autouse=True, scope="module")
def _set_test_backend_env(request):
    """Set BACKEND_URL/BACKEND_PORT env vars so create_default_config_manager()
    naturally resolves to the test Vespa container. No mocks needed.

    Modules marked ``no_shared_vespa`` own a different real boundary and run
    against the root fixture's dead backend sentinel instead of starting Vespa,
    whatever an earlier session-scoped fixture left in the environment.

    Also resets config singletons so they pick up the new env vars
    when a new module starts with a different Vespa container.
    """
    import os

    from cogniverse_foundation.config import utils as config_utils

    selected_module_items = [
        item
        for item in request.session.items
        if item.getparent(pytest.Module) is request.node
    ]
    owns_other_boundaries = request.node.get_closest_marker(
        "no_shared_vespa"
    ) is not None or (
        selected_module_items
        and all(
            item.get_closest_marker("no_shared_vespa") is not None
            for item in selected_module_items
        )
    )
    if owns_other_boundaries:
        original_url = os.environ.get("BACKEND_URL")
        original_port = os.environ.get("BACKEND_PORT")
        os.environ["BACKEND_URL"] = os.environ.get(
            "TEST_BACKEND_URL", "http://localhost"
        )
        os.environ["BACKEND_PORT"] = os.environ.get("TEST_BACKEND_PORT", "29071")
        config_utils._config_manager_singleton = None
        yield
        config_utils._config_manager_singleton = None
        for key, value in (
            ("BACKEND_URL", original_url),
            ("BACKEND_PORT", original_port),
        ):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return

    vespa_instance = request.getfixturevalue("vespa_instance")
    original_url = os.environ.get("BACKEND_URL")
    original_port = os.environ.get("BACKEND_PORT")

    os.environ["BACKEND_URL"] = "http://localhost"
    os.environ["BACKEND_PORT"] = str(vespa_instance["http_port"])

    # Reset config singleton so it re-creates with the new env vars
    config_utils._config_manager_singleton = None

    yield

    config_utils._config_manager_singleton = None
    if original_url is not None:
        os.environ["BACKEND_URL"] = original_url
    else:
        os.environ.pop("BACKEND_URL", None)
    if original_port is not None:
        os.environ["BACKEND_PORT"] = original_port
    else:
        os.environ.pop("BACKEND_PORT", None)


def _build_memory_manager(
    vespa_instance,
    config_manager,
    schema_loader,
    text_embedder_url,
    *,
    llm_model: str,
    llm_base_url: str,
):
    """Real Mem0MemoryManager for tenant ``test:unit`` on the test Vespa,
    embedding through ``text_embedder_url`` and extracting through the given LM."""
    from cogniverse_core.memory.manager import Mem0MemoryManager, affirm_memory_profile

    Mem0MemoryManager._instances.clear()
    BackendRegistry._backend_instances.clear()

    # The runtime affirms the memory profile at startup; no runtime starts
    # here, so the fixture does it. A memory init never registers its own.
    affirm_memory_profile(config_manager)

    # Refresh SystemConfig with the text embedder URL so AgentDispatcher's
    # memory auto-init (which reads ``system_config.inference_service_urls
    # ["vllm_omni_embed"]``) finds the embedder. The base ``config_manager``
    # fixture seeds SystemConfig before text_embedder_url is up, so the URL
    # would otherwise be missing and ``_init_agent_memory`` silently
    # skips with a warning.
    sys_cfg = config_manager.get_system_config()
    sys_cfg.inference_service_urls = dict(sys_cfg.inference_service_urls)
    sys_cfg.inference_service_urls["vllm_omni_embed"] = text_embedder_url
    config_manager.set_system_config(sys_cfg)

    mm = Mem0MemoryManager(tenant_id="test:unit")
    mm.initialize(
        backend_host="http://localhost",
        backend_port=vespa_instance["http_port"],
        backend_config_port=vespa_instance["config_port"],
        llm_model=llm_model,
        embedding_model="google/embeddinggemma-2",
        llm_base_url=llm_base_url,
        embedder_base_url=text_embedder_url,
        config_manager=config_manager,
        schema_loader=schema_loader,
        auto_create_schema=True,
    )

    # Vespa's prepareandactivate returns before content nodes finish
    # activating new schemas. The deploy_schema calls above return True
    # but feed_data_point against the just-deployed agent_memories_test_unit
    # / provenance_test_unit schemas can fail with "Document type ... does
    # not exist" for several seconds afterwards. Probe both schemas with
    # a Document v1 GET (404 means schema-known-but-doc-absent → ready;
    # connection-error or 400 means schema not yet activated).
    import time as _t

    import requests as _req

    http_port = vespa_instance["http_port"]
    for schema in ("agent_memories_test_unit", "provenance_test_unit"):
        deadline = _t.monotonic() + 60
        while _t.monotonic() < deadline:
            try:
                resp = _req.get(
                    f"http://localhost:{http_port}/document/v1/{schema}/{schema}/docid/__readiness__",
                    timeout=5,
                )
                if resp.status_code in (200, 404):
                    break
            except _req.RequestException:
                pass
            _t.sleep(1)
        else:
            raise RuntimeError(
                f"schema {schema!r} did not become feedable on Vespa within 60s "
                f"of memory_manager.initialize() — every test that writes to "
                f"this schema will race the activation"
            )

    return mm


@pytest.fixture(scope="module")
def memory_manager(
    vespa_instance,
    config_manager,
    schema_loader,
    text_embedder_url,
    ensure_served_llms,
):
    """Real Mem0MemoryManager backed by test Vespa Docker + the served text embedder.

    Follows the same pattern as tests/memory/conftest.py shared_memory_vespa.
    Uses the same Vespa instance as search tests. Requires the configured LM endpoint
    for Mem0's LLM-based memory extraction; embeddings go through the
    text embedder (768-dim) at text_embedder_url.

    ``ensure_served_llms`` is requested here, not left to the ``requires_lm``
    marker: the marker's provisioner is appended to the item's fixture closure
    after it has been scope-sorted, so it would run *after* this fixture reads
    ``get_llm_base_url()`` and Mem0 would be built against whatever endpoint
    the unactivated config names.
    """
    from cogniverse_core.memory.manager import Mem0MemoryManager

    mm = _build_memory_manager(
        vespa_instance,
        config_manager,
        schema_loader,
        text_embedder_url,
        llm_model=get_llm_model(),
        llm_base_url=get_llm_base_url(),
    )
    yield mm

    Mem0MemoryManager._instances.clear()
    BackendRegistry._backend_instances.clear()


@pytest.fixture(scope="module")
def memory_manager_without_lm(
    vespa_instance, config_manager, schema_loader, text_embedder_url
):
    """Real Mem0MemoryManager for writes with ``infer=False`` and searches,
    neither of which calls the LM. Its LM endpoint is a closed port, so any
    LM call fails instead of reaching a model."""
    import socket

    from cogniverse_core.memory.manager import Mem0MemoryManager

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    mm = _build_memory_manager(
        vespa_instance,
        config_manager,
        schema_loader,
        text_embedder_url,
        llm_model="openai/no-llm",
        llm_base_url=f"http://127.0.0.1:{dead_port}/v1",
    )
    yield mm

    Mem0MemoryManager._instances.clear()
    BackendRegistry._backend_instances.clear()


@pytest.fixture(scope="module")
def real_telemetry(phoenix_container):
    """Module-scoped real TelemetryManager backed by Phoenix Docker.

    Sets up the global TelemetryManager singleton so that
    get_telemetry_manager() returns a real manager throughout search tests.
    """
    import os

    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()

    config = TelemetryConfig(
        otlp_endpoint=os.getenv(
            "TELEMETRY_OTLP_ENDPOINT", phoenix_container["otlp_endpoint"]
        ),
        provider_config={
            "http_endpoint": phoenix_container["http_endpoint"],
            "grpc_endpoint": phoenix_container["grpc_endpoint"],
        },
        batch_config=BatchExportConfig(use_sync_export=True),
    )
    manager = TelemetryManager(config=config)
    telemetry_manager_module._telemetry_manager = manager

    yield manager

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()


@pytest.fixture(scope="module")
def search_client(vespa_instance, config_manager, schema_loader, real_telemetry):
    """
    FastAPI TestClient with search router wired to real ConfigManager and SchemaLoader.

    Only the search router is mounted (no lifespan needed).
    Dependency overrides point at the real Vespa-backed ConfigManager.
    Real TelemetryManager singleton is set up via real_telemetry fixture.
    assert_tenant_exists is patched to a no-op: these tests exercise search
    plumbing, not tenant lifecycle, and the local Vespa instance isn't
    seeded with tenant_metadata entries.
    """
    from unittest.mock import patch as _patch

    test_app = FastAPI()
    test_app.include_router(search.router, prefix="/search")

    test_app.dependency_overrides[search.get_config_manager_dependency] = lambda: (
        config_manager
    )
    test_app.dependency_overrides[search.get_schema_loader_dependency] = lambda: (
        schema_loader
    )

    async def _noop_tenant_check(tenant_id: str) -> None:
        return None

    with _patch(
        "cogniverse_runtime.routers.search.assert_tenant_exists",
        new=_noop_tenant_check,
    ):
        with TestClient(test_app) as client:
            yield client


@pytest.fixture(scope="module")
def health_client(vespa_instance, config_manager):
    """
    FastAPI TestClient with health router.

    Mounts the health router for integration testing against real registries.
    Sets ``app.state.backend_base_url`` the way ``main.py``'s lifespan does —
    the health/readiness reachability probe (``_backend_reachable``) reads it
    from ``request.app.state`` and treats a missing value as "startup
    incomplete", so without this the probe 503s even with a real, reachable
    Vespa registered.
    """
    test_app = FastAPI()
    test_app.include_router(health.router)
    test_app.state.backend_base_url = vespa_instance["base_url"]

    with TestClient(test_app) as client:
        yield client


def _is_llm_available() -> bool:
    """Cheap reachability probe for the test LM provisioned by the
    session-scoped ``ensure_served_llms`` fixture (tests/conftest.py).

    MUST NOT spawn: the ``skip_if_no_lm`` marker below calls it at module
    import (collection) time, so a model-loading call here would block
    collection of the whole suite."""
    from tests.fixtures.llm import is_test_lm_available

    return is_test_lm_available()


# Runtime LM gate: the requires_lm marker is enforced per test by
# ``pytest_runtest_setup`` in tests/conftest.py (an import-time skipif
# latches the pre-session-fixture endpoint state).
skip_if_no_lm = pytest.mark.requires_lm


@pytest.fixture
def teacher_role_on_test_lm(ensure_served_llms, tmp_path, monkeypatch):
    """Serve the teacher role from the provisioned test LM.

    ``BootstrapFewShot`` generates its demos on ``llm_config.teacher``, so a
    test that drives a real compile needs that role answered. The session
    provisions the primary role only and parks an unprovisioned teacher on a
    dead port, which fails every bootstrap trace with a connection error — so
    a compile-driving test names the endpoint its teacher runs on. Here that
    is the single test LM, which serves both roles.

    Yields the published config path; ``COGNIVERSE_CONFIG`` points at it for
    the duration of the test.
    """
    from tests.utils.llm_config import _load_config

    config = _load_config()
    llm_config = config["llm_config"]
    llm_config["teacher"] = {
        **llm_config["teacher"],
        "model": llm_config["primary"]["model"],
        "api_base": llm_config["primary"]["api_base"],
    }

    path = tmp_path / "config-teacher-on-test-lm.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))
    return path


def _build_dspy_lm(max_tokens: int):
    """Build a DSPy LM from configs/config.json's primary endpoint.

    ``max_tokens`` is per-test: the small default (200) keeps the
    single-output agent tests fast, while planning agents (orchestrator
    ChainOfThought) need a larger budget or the structured output is
    truncated and fails to parse.
    """
    from cogniverse_foundation.config.utils import (
        create_default_config_manager as _cdcm,
    )

    cm = _cdcm()
    config = get_config(tenant_id="test:unit", config_manager=cm)
    llm_cfg = config.get("llm_config", {}).get("primary", {})

    # Disable qwen3 thinking mode — it puts output in a 'thinking' field
    # that DSPy can't read, leaving content empty.
    extra_body = None
    model = llm_cfg["model"]
    if "qwen3" in model or "qwen-3" in model:
        extra_body = {"think": False}

    endpoint = LLMEndpointConfig(
        model=model,
        api_base=llm_cfg.get("api_base"),
        temperature=0.1,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )
    return create_dspy_lm(endpoint)


@pytest.fixture(scope="module")
def _dspy_lm_instance():
    """Module-scoped: create the LM once per module (expensive)."""
    return _build_dspy_lm(max_tokens=200)


@pytest.fixture(scope="module")
def _dspy_lm_planning_instance():
    """Module-scoped LM with a planning-sized token budget.

    The orchestrator's ChainOfThought planner emits reasoning plus the
    agent_sequence / parallel_steps structured fields; 200 tokens truncates
    that mid-output, so streamify can't parse it and the workflow aborts
    before the execution phase. 1024 tokens fits a real plan.
    """
    return _build_dspy_lm(max_tokens=1024)


@pytest.fixture
def dspy_lm(_dspy_lm_instance):
    """Function-scoped: re-apply dspy.configure before each test.

    The root conftest cleanup_dspy_state clears dspy.settings.lm after
    each test, so we must re-configure before every test that needs an LLM.
    """
    dspy.configure(lm=_dspy_lm_instance)
    return _dspy_lm_instance


@pytest.fixture
def dspy_lm_planning(_dspy_lm_planning_instance):
    """Function-scoped planning LM (1024 tokens) for orchestrator planning.

    Same re-configure-per-test contract as ``dspy_lm``.
    """
    dspy.configure(lm=_dspy_lm_planning_instance)
    return _dspy_lm_planning_instance


@pytest.fixture(scope="module")
def agent_registry(config_manager):
    """AgentRegistry with a search_agent registered."""
    registry = AgentRegistry(tenant_id="test:unit", config_manager=config_manager)
    registry.register_agent(
        AgentEndpoint(
            name="search_agent",
            modalities=["video"],
            url="http://localhost:8000",
            capabilities=["search", "video_search"],
        )
    )
    return registry


@pytest.fixture(scope="module")
def dispatcher(agent_registry, config_manager, schema_loader):
    """Real AgentDispatcher wired to real registry, config, and schema loader."""
    return AgentDispatcher(
        agent_registry=agent_registry,
        config_manager=config_manager,
        schema_loader=schema_loader,
    )


@pytest.fixture
def a2a_key_prefix():
    """The shared A2A store namespace the production protocol serves from."""
    return "cogniverse:a2a"


@contextmanager
def serve_a2a_on_redis(agent_registry, dispatcher, redis_url: str):
    """A TestClient over the ``/a2a`` protocol the runtime lifespan builds."""
    with StarletteTestClient(
        a2a_app(agent_registry, dispatcher, redis_url, path="/")
    ) as client:
        yield client


@pytest.fixture
def a2a_client(agent_registry, dispatcher, workflow_state_redis_url):
    """Starlette TestClient wrapping the production A2A stack.

    The runtime's protocol factory over an owned Redis: real executor,
    ``RedisRequestHandler`` over ``RedisTaskStore``. Only the transport is
    in-process.
    """
    with serve_a2a_on_redis(
        agent_registry, dispatcher, workflow_state_redis_url
    ) as client:
        yield client


@pytest.fixture(autouse=True)
def _test_owned_telemetry():
    """Keep worker span export off the default localhost:4317.

    The ingestion-worker paths call ``get_telemetry_manager()``; without a
    collector the batch exporter sprays connection failures after every
    successful run. When no test-owned collector is configured
    (``TELEMETRY_OTLP_ENDPOINT``, set by ``phoenix_container``), pre-build
    the singleton disabled so spans no-op instead of exporting into the
    void. Tests that assert real span export depend on
    ``phoenix_container``, which sets the env var and resets the manager.
    """
    import os

    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    if os.environ.get("TELEMETRY_OTLP_ENDPOINT"):
        yield
        return
    installed = None
    if telemetry_manager_module._telemetry_manager is None:
        TelemetryManager.reset()
        installed = TelemetryManager(TelemetryConfig(enabled=False))
        telemetry_manager_module._telemetry_manager = installed
    yield
    if (
        installed is not None
        and telemetry_manager_module._telemetry_manager is installed
    ):
        telemetry_manager_module._telemetry_manager = None


@pytest.fixture
def admin_phoenix_endpoints(phoenix_container):
    """Point the admin router's artifact-manager wiring at the docker-managed
    Phoenix for the test, restoring the prior endpoints afterwards. The pin,
    promote and endorse routes load their quota / gating blobs through it."""
    from cogniverse_runtime.routers import admin

    previous = admin._phoenix_endpoints
    admin.set_phoenix_endpoints(
        phoenix_container["http_endpoint"], phoenix_container["grpc_endpoint"]
    )
    yield phoenix_container
    admin._phoenix_endpoints = previous


@pytest.fixture
def owned_redis():
    """A Redis container this test owns, so it may be paused."""
    import os
    import socket
    import subprocess
    import time
    import uuid

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    name = f"cluster-events-redis-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            f"{port}:6379",
            "redis:7.4-alpine",
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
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
        yield {"url": f"redis://127.0.0.1:{port}/0", "name": name}
    finally:
        subprocess.run(["docker", "unpause", name], capture_output=True, timeout=30)
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)


def config_event_subscribers(redis_url: str) -> int:
    client = redis.Redis.from_url(redis_url)
    try:
        return dict(client.pubsub_numsub(CONFIG_EVENT_CHANNEL))[
            CONFIG_EVENT_CHANNEL.encode()
        ]
    finally:
        client.close()


@pytest.fixture
def ingestion_worker(own_redis, vespa_instance, tmp_path):
    """The ingestion worker process, as its pod runs it, subscribed to the
    config events channel of a Redis this test alone uses."""
    redis_url, _pause, _resume = own_redis
    consumer_id = f"config-events-{uuid.uuid4().hex[:6]}"
    log = tmp_path / "ingestion_worker.log"
    env = dict(
        os.environ,
        REDIS_URL=redis_url,
        BACKEND_URL="http://localhost",
        BACKEND_PORT=str(vespa_instance["http_port"]),
        INGEST_CONSUMER_ID=consumer_id,
        INGEST_REAPER_ENABLED="false",
        INGEST_CLAIM_BLOCK_MS="200",
        LOG_LEVEL="INFO",
        PYTHONUNBUFFERED="1",
    )
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "cogniverse_runtime.ingestion_worker.worker"],
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 180
        while config_event_subscribers(redis_url) != 1:
            if process.poll() is not None or time.monotonic() > deadline:
                raise AssertionError(
                    f"ingestion worker did not subscribe:\n{log.read_text()}"
                )
            time.sleep(0.5)
        yield redis_url, process, consumer_id
    finally:
        os.kill(process.pid, signal.SIGCONT)
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.fixture
async def registrations(shared_state_redis_url):
    """Builds a store of the registrations every process shares."""
    from cogniverse_runtime.agent_registry_store import RedisAgentRegistryStore
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    prefix = f"test:routes:{uuid.uuid4().hex}"
    clients: list = []

    async def build():
        client = await connect_shared_state_redis(shared_state_redis_url)
        clients.append(client)
        return RedisAgentRegistryStore(client, key_prefix=prefix)

    yield build
    for client in clients:
        await client.aclose()
