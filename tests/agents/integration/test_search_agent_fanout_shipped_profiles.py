"""The search agent's profile fan-out encodes each query as ``POST /search`` does.

Real Vespa holds every shipped profile's schema for one tenant. Each inference
service the shipped profiles name is a recording HTTP server answering in the
service's production response shape, so a search shows which service was asked
to encode the query and with which model. Every shipped profile is searched
through ``SearchAgent._search_ensemble`` and through the runtime search route,
once per ranking strategy that reads query embeddings; both must put the same
encode requests on the wire.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import socket
import threading
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

from cogniverse_agents.search_agent import SearchAgent, SearchAgentDeps
from cogniverse_core.common.models import semantic_embedder
from cogniverse_core.common.models.model_loaders import PPLX_PAGE_SERVICE
from cogniverse_core.query.encoders import SERVICE_TEXT_ENCODERS, QueryEncoderFactory
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.text_embedding import embedding_service_spec
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_vespa.query_inputs import query_input_encodings
from cogniverse_vespa.ranking_strategy_extractor import RankingStrategyExtractor
from tests.utils.vespa_test_helpers import make_config_manager, serve_search_route

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]

_CONFIG = json.loads(Path("configs/config.json").read_text())
SHIPPED = _CONFIG["backend"]
SHIPPED_PROFILES: dict[str, dict] = SHIPPED["profiles"]
# The shipped audio profile searched as a transcript leg and a sound leg, the
# several-leg arrangement ``search_strategies`` configures.
ENSEMBLE_PROFILE = "audio_clap_semantic"
# Services that answer in their model's 8-bit form: whole numbers in
# [-128, 127], which the client rejects otherwise.
EIGHT_BIT_SERVICES = frozenset({PPLX_PAGE_SERVICE})
ENSEMBLE_LEGS = ["phased_semantic", "acoustic_similarity"]
SHIPPED_PROFILES[ENSEMBLE_PROFILE]["search_strategies"] = ENSEMBLE_LEGS
ACTIVE_PROFILE = SHIPPED["default_profiles"]["video"]["profile"]
DENSE_SERVICE = embedding_service_spec(_CONFIG["embedding_model"]).name
TENANT = f"fanout{uuid.uuid4().hex[:8]}:unit"
QUERY = "red kayak river"


def _is_dense(profile: dict) -> bool:
    return profile.get("embedding_type") == "dense" or profile.get("encoder") == (
        "semantic"
    )


def _encode_service(profile: dict) -> str:
    """The inference service that embeds the profile's own embedding field."""
    if _is_dense(profile):
        return DENSE_SERVICE
    return profile["inference_services"]["embedding"]


def _query_model(profile: dict) -> str:
    return profile.get("semantic_model") or profile["embedding_model"]


SERVICES = sorted(
    {_encode_service(profile) for profile in SHIPPED_PROFILES.values()}
    | set(SERVICE_TEXT_ENCODERS)
)


def _embedding_strategies(profile: dict) -> dict:
    """The profile's ranking strategies that read query embeddings."""
    strategies = RankingStrategyExtractor().extract_from_schema(
        Path("configs/schemas") / f"{profile['schema_name']}_schema.json"
    )
    return {name: info for name, info in strategies.items() if info.inputs}


def _expected_encodes(profile: dict, info) -> set[tuple[str, str | None]]:
    """The (service, model) encode requests one search with the strategy
    sends. A service that answers one vector per text takes no model in the
    request: the field text encoders."""
    encodings = query_input_encodings(
        profile, {"inputs": info.inputs, "input_fields": info.input_fields}
    )
    expected = set()
    for encoding in encodings.values():
        if encoding.service is not None:
            expected.add((encoding.service, None))
        else:
            expected.add((_encode_service(profile), _query_model(profile)))
    return expected


CASES = sorted(
    (name, strategy)
    for name, profile in SHIPPED_PROFILES.items()
    for strategy in _embedding_strategies(profile)
)


class _Sidecar(BaseHTTPRequestHandler):
    """One inference service: records each encode request and answers in the
    production shape of whichever route was called."""

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        dim = self.server.dim
        with self.server.lock:
            self.server.calls.append(
                (self.server.service, self.path, body.get("model"))
            )
        if self.path == "/pooling":
            out = {"data": [{"data": [[0.01] * dim] * 3}]}
        elif self.path == "/embed/text":
            out = {"vec": [0.01] * dim}
        elif self.path == "/v1/embeddings":
            # A chat-messages request embeds one conversation into one vector.
            count = 1 if "messages" in body else len(body["input"])
            value = 1 if self.server.service in EIGHT_BIT_SERVICES else 0.01
            out = {
                "data": [{"index": i, "embedding": [value] * dim} for i in range(count)]
            }
        else:
            self.send_response(404)
            self.end_headers()
            return
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def _service_dim(service: str) -> int:
    """The width the service's vectors must have for the schemas it feeds."""
    dims = {
        profile["schema_config"]["embedding_dim"]
        for profile in SHIPPED_PROFILES.values()
        if not _is_dense(profile) and _encode_service(profile) == service
    }
    if len(dims) == 1:
        return dims.pop()
    return get_inference_service_spec(service).output_dimension


class _Sidecars:
    def __init__(self):
        self.calls: list[tuple[str, str, str | None]] = []
        self.lock = threading.Lock()
        self.servers: dict[str, ThreadingHTTPServer] = {}
        for service in SERVICES:
            server = ThreadingHTTPServer(("127.0.0.1", 0), _Sidecar)
            server.service = service
            server.dim = _service_dim(service)
            server.calls = self.calls
            server.lock = self.lock
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.servers[service] = server

    @property
    def urls(self) -> dict[str, str]:
        return {
            service: f"http://127.0.0.1:{server.server_address[1]}"
            for service, server in self.servers.items()
        }

    def drain(self) -> list[tuple[str, str, str | None]]:
        with self.lock:
            calls = list(self.calls)
            self.calls.clear()
        return calls

    def close(self) -> None:
        for server in self.servers.values():
            server.shutdown()
            server.server_close()


@pytest.fixture(scope="module")
def deployment(shared_vespa):
    """Every shipped profile's schema deployed for one tenant, and every
    inference service the profiles name served by a recording sidecar."""
    BackendRegistry.clear_instances()
    QueryEncoderFactory._encoder_cache.clear()
    sidecars = _Sidecars()
    urls = sidecars.urls
    config_manager = make_config_manager(shared_vespa, inference_service_urls=urls)
    for name, profile in SHIPPED_PROFILES.items():
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict(name, profile), tenant_id=TENANT
        )
    previous_dense = (
        semantic_embedder._CONFIGURED_REMOTE_URL,
        semantic_embedder._CONFIGURED_MODEL_NAME,
    )
    semantic_embedder.configure_semantic_embedder_defaults(
        remote_url=urls[DENSE_SERVICE], model_name=None
    )
    registry = BackendRegistry.get_instance()
    backend = registry.get_ingestion_backend(
        name="vespa",
        config={
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        tenant_id=TENANT,
    )
    backend.schema_registry.deploy_schemas(
        tenant_id=TENANT,
        base_schema_names=sorted(
            {profile["schema_name"] for profile in SHIPPED_PROFILES.values()}
        ),
    )
    BackendRegistry.clear_instances()
    with serve_search_route(config_manager, tenants=[TENANT]) as route_url:
        yield {
            "vespa": shared_vespa,
            "config_manager": config_manager,
            "sidecars": sidecars,
            "route_url": route_url,
        }
    semantic_embedder.configure_semantic_embedder_defaults(
        remote_url=previous_dense[0], model_name=previous_dense[1]
    )
    sidecars.close()
    BackendRegistry.clear_instances()
    QueryEncoderFactory._encoder_cache.clear()


@pytest.fixture(autouse=True)
def _telemetry_disabled():
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    installed = None
    if telemetry_manager_module._telemetry_manager is None:
        installed = TelemetryManager(TelemetryConfig(enabled=False))
        telemetry_manager_module._telemetry_manager = installed
    yield
    if telemetry_manager_module._telemetry_manager is installed:
        telemetry_manager_module._telemetry_manager = None


@pytest.fixture
def agent(deployment):
    vespa = deployment["vespa"]
    deployment["sidecars"].drain()
    return SearchAgent(
        deps=SearchAgentDeps(
            profile=ACTIVE_PROFILE,
            tenant_id=TENANT,
            backend_url="http://localhost",
            backend_port=vespa["http_port"],
            backend_config_port=vespa["config_port"],
            auto_create_memory_schema=False,
        ),
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        config_manager=deployment["config_manager"],
        port=8062,
    )


def _fan_out(agent, profiles, modality="video", ranking=None):
    return asyncio.run(
        agent._search_ensemble(
            QUERY,
            tenant_id=TENANT,
            profiles=list(profiles),
            modality=modality,
            ranking=ranking,
        )
    )


def _route_search(deployment, profile: str, strategy: str) -> requests.Response:
    return requests.post(
        f"{deployment['route_url']}/search/",
        json={
            "query": QUERY,
            "profile": profile,
            "strategy": strategy,
            "tenant_id": TENANT,
            "top_k": 10,
        },
        timeout=60,
    )


def _encodes(calls) -> Counter:
    return Counter((service, model) for service, _path, model in calls)


def test_every_shipped_profile_has_an_embedding_strategy():
    assert sorted({profile for profile, _strategy in CASES}) == sorted(SHIPPED_PROFILES)


@pytest.mark.parametrize(("profile", "strategy"), CASES)
def test_a_fan_out_leg_encodes_as_the_search_route_does(
    deployment, agent, profile, strategy
):
    shipped = SHIPPED_PROFILES[profile]
    expected = _expected_encodes(shipped, _embedding_strategies(shipped)[strategy])
    sidecars = deployment["sidecars"]

    response = _route_search(deployment, profile, strategy)
    route_calls = sidecars.drain()
    assert response.status_code == 200, response.text
    assert response.json()["results"] == []
    assert _encodes(route_calls) == Counter(expected)

    outcome = _fan_out(agent, [profile], modality=shipped["type"], ranking=strategy)
    agent_calls = sidecars.drain()

    assert (outcome.results, outcome.searched, outcome.degraded) == (
        [],
        (profile,),
        (),
    )
    assert Counter(agent_calls) == Counter(route_calls)


def _default_strategy(profile: dict) -> str:
    """The strategy the backend runs when a search names none: the
    profile's ``default_ranking``."""
    assert profile["default_ranking"] in _embedding_strategies(profile)
    return profile["default_ranking"]


def _leg_strategies(profile: dict) -> list[str]:
    """The rank profiles a fan-out searches the profile under: its
    ``search_strategies``, else its default."""
    return profile.get("search_strategies") or [_default_strategy(profile)]


def _leg_keys(profiles) -> tuple[str, ...]:
    """The legs a fan-out over ``profiles`` names: the profile alone for one
    leg, ``profile:strategy`` for each of several."""
    keys = []
    for name in profiles:
        strategies = SHIPPED_PROFILES[name].get("search_strategies")
        keys.extend([f"{name}:{s}" for s in strategies] if strategies else [name])
    return tuple(keys)


def _default_encodes(profile: dict) -> set[tuple[str, str | None]]:
    strategies = _embedding_strategies(profile)
    return set().union(
        *(
            _expected_encodes(profile, strategies[strategy])
            for strategy in _leg_strategies(profile)
        )
    )


def test_the_only_several_leg_profile_is_the_audio_ensemble():
    assert SHIPPED_PROFILES[ENSEMBLE_PROFILE]["default_ranking"] == ENSEMBLE_LEGS[1]
    assert {
        name: _leg_keys([name])
        for name in SHIPPED_PROFILES
        if len(_leg_keys([name])) > 1
    } == {
        "audio_clap_semantic": (
            "audio_clap_semantic:phased_semantic",
            "audio_clap_semantic:acoustic_similarity",
        )
    }


def test_one_fan_out_over_every_shipped_profile_degrades_no_leg(deployment, agent):
    profiles = sorted(SHIPPED_PROFILES)

    outcome = _fan_out(agent, profiles)
    calls = deployment["sidecars"].drain()

    assert outcome.degraded == ()
    assert outcome.searched == _leg_keys(profiles)
    assert set(_encodes(calls)) == set().union(
        *(_default_encodes(SHIPPED_PROFILES[p]) for p in profiles)
    )


def _encodes_per_fan_out(profiles) -> Counter:
    """One encode per distinct encoder among the non-active profiles, plus
    the active profile's own; a leg reading another service's input (the
    CLAP sound leg) encodes through that service for its own profile."""
    per_request: Counter = Counter()
    units = set()
    for name in profiles:
        body = SHIPPED_PROFILES[name]
        encodes = _default_encodes(body)
        own = {e for e in encodes if e[0] == _encode_service(body)}
        per_request.update(e for e in encodes if e[0] != _encode_service(body))
        unit = (
            _is_dense(body),
            _query_model(body),
            body.get("schema_config", {}).get("embedding_dim"),
            *sorted(own, key=str),
        )
        if name == ACTIVE_PROFILE or unit not in units:
            per_request.update(own)
        if name != ACTIVE_PROFILE:
            units.add(unit)
    return per_request


def test_concurrent_fan_outs_encode_once_per_encoder_per_request(deployment, agent):
    profiles = sorted(SHIPPED_PROFILES)
    requests_count = 6
    barrier = threading.Barrier(requests_count)
    outcomes = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        outcome = _fan_out(agent, profiles)
        with lock:
            outcomes.append((outcome.searched, outcome.degraded))

    threads = [threading.Thread(target=worker) for _ in range(requests_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=180)
    calls = deployment["sidecars"].drain()

    assert outcomes == [(_leg_keys(profiles), ())] * requests_count
    assert _encodes(calls) == Counter(
        {
            encode: count * requests_count
            for encode, count in _encodes_per_fan_out(profiles).items()
        }
    )


def test_a_dense_encoder_outage_degrades_only_the_dense_legs(deployment, agent):
    config_manager = deployment["config_manager"]
    dense = sorted(p for p, body in SHIPPED_PROFILES.items() if _is_dense(body))
    others = sorted(set(SHIPPED_PROFILES) - set(dense))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{probe.getsockname()[1]}"
    healthy = semantic_embedder._CONFIGURED_REMOTE_URL
    system = config_manager.get_system_config()
    semantic_embedder.configure_semantic_embedder_defaults(
        remote_url=closed, model_name=None
    )
    config_manager.set_system_config(
        dataclasses.replace(
            system,
            inference_service_urls={
                **system.inference_service_urls,
                DENSE_SERVICE: closed,
            },
        )
    )
    try:
        outcome = _fan_out(agent, sorted(SHIPPED_PROFILES))
    finally:
        semantic_embedder.configure_semantic_embedder_defaults(
            remote_url=healthy, model_name=None
        )
        config_manager.set_system_config(system)

    recovered = _fan_out(agent, sorted(SHIPPED_PROFILES))

    assert len(dense) == 1
    assert outcome.searched == _leg_keys(others)
    assert outcome.degraded == tuple((leg, "encode_failed") for leg in _leg_keys(dense))
    assert (recovered.searched, recovered.degraded) == (
        _leg_keys(sorted(SHIPPED_PROFILES)),
        (),
    )


PAUSED_SERVICE = "vllm_omni_embed"
# The profiles whose default search asks the paused service. The shipped audio
# profile is not one: it searches by sound unless a strategy says otherwise.
PAUSED_PROFILES = sorted(
    p
    for p, body in SHIPPED_PROFILES.items()
    if PAUSED_SERVICE in {service for service, _ in _default_encodes(body)}
)


def _closed_url() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


def _serving_cli(deployment, *args: str) -> dict:
    """Run ``optimization_cli`` as the workflow's serving-pause step does,
    against this module's config store; its final document."""
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "BACKEND_URL": "http://localhost",
        "BACKEND_PORT": str(deployment["vespa"]["http_port"]),
    }
    done = subprocess.run(
        [sys.executable, "-m", "cogniverse_runtime.optimization_cli", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


@pytest.fixture
def paused_encoder(deployment):
    """The paused service's sidecar closed, as a run that scaled it to zero
    leaves it; it is served again on the same port, and the pause record
    cleared, after."""
    from cogniverse_core.query.serving_pause import clear_serving_pause

    sidecars = deployment["sidecars"]
    server = sidecars.servers[PAUSED_SERVICE]
    address = server.server_address
    server.shutdown()
    server.server_close()
    run = f"cogniverse-optimize-{uuid.uuid4().hex[:6]}"
    try:
        yield run
    finally:
        clear_serving_pause(deployment["config_manager"].store)
        served = ThreadingHTTPServer(address, _Sidecar)
        for name in ("service", "dim", "calls", "lock"):
            setattr(served, name, getattr(server, name))
        threading.Thread(target=served.serve_forever, daemon=True).start()
        sidecars.servers[PAUSED_SERVICE] = served


def test_a_paused_encoder_degrades_its_legs_as_paused_until_the_resume(
    deployment, agent, paused_encoder, monkeypatch
):
    from cogniverse_core.query.serving_pause import (
        PAUSE_KEY,
        PAUSE_SERVICE,
        ServingPause,
        current_serving_pause,
    )

    store = deployment["config_manager"].store
    run = paused_encoder
    others = _leg_keys(sorted(set(SHIPPED_PROFILES) - set(PAUSED_PROFILES)))
    pause_reads = []
    read_config = store.get_config

    def counted(tenant_id, scope, service, key, *args, **kwargs):
        if (service, key) == (PAUSE_SERVICE, PAUSE_KEY):
            pause_reads.append(key)
        return read_config(tenant_id, scope, service, key, *args, **kwargs)

    monkeypatch.setattr(store, "get_config", counted)

    recorded = _serving_cli(
        deployment,
        "--mode",
        "pause-serving",
        "--run",
        run,
        "--services",
        f"{PAUSED_SERVICE},vllm_asr",
    )
    read_back = current_serving_pause(store)
    pause_reads.clear()
    paused = _fan_out(agent, sorted(SHIPPED_PROFILES))
    reads_by_the_paused_fan_out = len(pause_reads)
    resumed = _serving_cli(deployment, "--mode", "resume-serving")
    cleared = current_serving_pause(store)
    outage = _fan_out(agent, sorted(SHIPPED_PROFILES))

    assert recorded == {
        "status": "success",
        "run": run,
        "paused": ["vllm_asr", PAUSED_SERVICE],
    }
    assert read_back == ServingPause(run=run, services=("vllm_asr", PAUSED_SERVICE))
    assert PAUSED_PROFILES == [
        "audio_embeddinggemma2",
        "code_embeddinggemma2_sv",
        "document_embeddinggemma2_sv",
        "document_text_embeddinggemma2_sv",
        "image_embeddinggemma2_sv",
        "video_embeddinggemma2_sv_chunk_30s",
        "video_embeddinggemma2_sv_chunk_6s",
        "wiki_semantic",
    ]
    assert (paused.searched, paused.degraded) == (
        others,
        tuple((leg, "paused_for_optimization") for leg in _leg_keys(PAUSED_PROFILES)),
    )
    # Every failed leg is judged against one read of the pause record.
    assert (len(_leg_keys(PAUSED_PROFILES)), reads_by_the_paused_fan_out) == (8, 1)
    assert (resumed, cleared) == ({"status": "success", "paused": []}, None)
    assert (outage.searched, outage.degraded) == (
        others,
        tuple((leg, "encode_failed") for leg in _leg_keys(PAUSED_PROFILES)),
    )


def test_a_text_search_on_a_paused_profile_answers_why(deployment, paused_encoder):
    """The dispatcher serves a profile from a search agent built for it; on a
    paused profile that agent's text search raises the pause, naming it."""
    from cogniverse_agents.search_agent import SearchInput
    from cogniverse_core.query.encoders import EncoderUnavailableError
    from cogniverse_core.query.serving_pause import (
        ServingPausedError,
        record_serving_pause,
    )

    vespa = deployment["vespa"]
    profile = next(
        p for p in PAUSED_PROFILES if SHIPPED_PROFILES[p]["type"].startswith("video")
    )
    agent = SearchAgent(
        deps=SearchAgentDeps(
            profile=profile,
            tenant_id=TENANT,
            backend_url="http://localhost",
            backend_port=vespa["http_port"],
            backend_config_port=vespa["config_port"],
            auto_create_memory_schema=False,
        ),
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        config_manager=deployment["config_manager"],
        port=8064,
    )
    record_serving_pause(
        deployment["config_manager"].store, paused_encoder, [PAUSED_SERVICE]
    )
    with pytest.raises(ServingPausedError) as raised:
        asyncio.run(
            agent._process_impl(
                SearchInput(query=QUERY, tenant_id=TENANT, enhanced_query=QUERY)
            )
        )
    assert str(raised.value) == (
        f"Search on profile {profile!r} is paused: optimization run "
        f"{paused_encoder} has stopped its encoder ({PAUSED_SERVICE}) to make "
        "room for the teacher. It resumes when the run ends."
    )
    assert isinstance(raised.value.__cause__, EncoderUnavailableError)


def test_a_query_variant_search_on_a_paused_profile_answers_why(
    deployment, paused_encoder
):
    """The orchestrator forwards the query enhancement's variants; on a paused
    profile the multi-query fusion over them raises the pause, naming it, as
    a single text search does."""
    from cogniverse_agents.search_agent import SearchInput
    from cogniverse_core.query.encoders import EncoderUnavailableError
    from cogniverse_core.query.serving_pause import (
        ServingPausedError,
        record_serving_pause,
    )

    vespa = deployment["vespa"]
    profile = next(
        p for p in PAUSED_PROFILES if SHIPPED_PROFILES[p]["type"].startswith("video")
    )
    agent = SearchAgent(
        deps=SearchAgentDeps(
            profile=profile,
            tenant_id=TENANT,
            backend_url="http://localhost",
            backend_port=vespa["http_port"],
            backend_config_port=vespa["config_port"],
            auto_create_memory_schema=False,
        ),
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        config_manager=deployment["config_manager"],
        port=8065,
    )
    record_serving_pause(
        deployment["config_manager"].store, paused_encoder, [PAUSED_SERVICE]
    )
    with pytest.raises(ServingPausedError) as raised:
        asyncio.run(
            agent._process_impl(
                SearchInput(
                    query=QUERY,
                    tenant_id=TENANT,
                    enhanced_query=QUERY,
                    query_variants=[
                        {"name": "original", "query": QUERY},
                        {"name": "variant_1", "query": f"{QUERY} outdoors"},
                    ],
                )
            )
        )
    assert str(raised.value) == (
        f"Search on profile {profile!r} is paused: optimization run "
        f"{paused_encoder} has stopped its encoder ({PAUSED_SERVICE}) to make "
        "room for the teacher. It resumes when the run ends."
    )
    assert isinstance(raised.value.__cause__, EncoderUnavailableError)


def test_concurrent_fan_outs_during_a_pause_each_name_the_paused_legs(
    deployment, agent, paused_encoder
):
    from cogniverse_core.query.serving_pause import record_serving_pause

    record_serving_pause(
        deployment["config_manager"].store, paused_encoder, [PAUSED_SERVICE]
    )
    fan_outs = 6

    async def together():
        barrier = asyncio.Barrier(fan_outs)

        async def one():
            await barrier.wait()
            return await agent._search_ensemble(
                QUERY, tenant_id=TENANT, profiles=sorted(SHIPPED_PROFILES)
            )

        return await asyncio.gather(*(one() for _ in range(fan_outs)))

    outcomes = asyncio.run(together())

    expected = tuple((p, "paused_for_optimization") for p in PAUSED_PROFILES)
    assert [o.degraded for o in outcomes] == [expected] * fan_outs


def test_an_unreadable_pause_record_fails_the_search_naming_the_store(
    deployment, paused_encoder
):
    import re

    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
    from cogniverse_vespa.config.config_store import VespaConfigStore
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    vespa = deployment["vespa"]

    def refuse(_method, path, _body):
        if "serving_pause" in path:
            return 503, {"message": "injected config store outage"}
        return None

    with InterceptFaultProxy(f"http://localhost:{vespa['http_port']}", refuse) as proxy:
        port = int(proxy.url.rsplit(":", 1)[1])
        broken = ConfigManager(
            store=VespaConfigStore(backend_url="http://localhost", backend_port=port)
        )
        agent = SearchAgent(
            deps=SearchAgentDeps(
                profile=ACTIVE_PROFILE,
                tenant_id=TENANT,
                backend_url="http://localhost",
                backend_port=vespa["http_port"],
                backend_config_port=vespa["config_port"],
                auto_create_memory_schema=False,
            ),
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            config_manager=broken,
            port=8063,
        )
        with pytest.raises(ConfigStoreUnavailableError) as raised:
            _fan_out(agent, PAUSED_PROFILES)
    selection = (
        "config_metadata.tenant_id+%3D%3D+%22__system__%22+and+"
        "config_metadata.scope+%3D%3D+%22system%22+and+"
        "config_metadata.service+%3D%3D+%22serving_pause%22+and+"
        "config_metadata.config_key+%3D%3D+%22optimization%22"
    )
    assert re.fullmatch(
        r"Failed to read Vespa config visit after 5 attempts over [0-9.]+s: "
        r"HTTPError: 503 Server Error: Service Unavailable for url: "
        + re.escape(
            f"http://localhost:{port}/document/v1/config_metadata/"
            f"config_metadata/docid/?wantedDocumentCount=1000&selection={selection}"
        ),
        str(raised.value),
    ), str(raised.value)
