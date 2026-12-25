from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Lock, Thread
from types import MappingProxyType

import httpx
import pytest
from cogniverse_cli.inference_endpoints import (
    CandidateEndpoint,
    EndpointAuthenticationError,
    EndpointContractError,
    EndpointCredentials,
    EndpointIdentityEvidence,
    ModelIdentityError,
    ResolvedInferenceEndpoint,
)

from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.ingestion.processor_manager import ProcessorManager
from cogniverse_runtime.ingestion.strategy_factory import StrategyFactory
from tests.fixtures.inference import (
    DiscoveredEndpointProvider,
    EndpointValidator,
    InferenceEndpointEnvironment,
    InferenceSessionResolver,
    ModalEndpointProvider,
    ProviderUnavailable,
    RemoteServiceUnavailable,
    SessionInferenceEndpoints,
    collect_required_inference_services,
    derive_service_dependencies,
    explicit_endpoints_from_environment,
    publish_inference_endpoints,
)
from tests.utils.hermetic_llm import TEST_INFERENCE_API_KEY

pytest_plugins = ["pytester"]

COLPALI = get_inference_service_spec("vllm_colpali")
DENSEON = get_inference_service_spec("denseon")
CLAP = get_inference_service_spec("clap_embed")
OMNI_EMBED = get_inference_service_spec("vllm_omni_embed")
ASR = get_inference_service_spec("vllm_asr")
FACE = get_inference_service_spec("face_embed")
API_KEY = "shared-inference-secret"
REPO_ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def _model_server(*, model: str, revision: str | None, token: str | None = None):
    requests: list[tuple[str, str | None]] = []
    request_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with request_lock:
                requests.append((self.path, self.headers.get("Authorization")))
            record = {
                "id": model,
                "object": "model",
            }
            if revision is not None:
                record["revision"] = revision
            payload = {
                "object": "list",
                "data": [record],
            }
            status = 200
            if token is not None and self.headers.get("Authorization") != (
                f"Bearer {token}"
            ):
                status = 401
                payload = {"detail": "unauthorized"}
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextmanager
def _vllm_model_server(*, model: str, revision: str | None, token: str | None = None):
    requests: list[tuple[str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append((self.path, self.headers.get("Authorization")))
            if token is not None and self.headers.get("Authorization") != (
                f"Bearer {token}"
            ):
                payload = json.dumps({"detail": "unauthorized"}).encode()
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            record = {
                "id": model,
                "root": model,
                "parent": None,
                "max_model_len": 4096,
            }
            if revision is not None:
                record["revision"] = revision
            payload = json.dumps({"object": "list", "data": [record]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextmanager
def _health_server(*, status: str, include_model: bool = True):
    requests: list[tuple[str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append((self.path, self.headers.get("Authorization")))
            payload = {"status": status, "model_revision": CLAP.model_revision}
            if include_model:
                payload["model"] = CLAP.model_id
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _Provider:
    def __init__(
        self,
        name: str,
        result: ResolvedInferenceEndpoint | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.result = result
        self.error = error
        self.calls: list[str] = []
        self.close_calls = 0

    def resolve(self, spec):
        self.calls.append(spec.name)
        if self.error is not None:
            raise self.error
        return self.result

    def close(self) -> None:
        self.close_calls += 1


def _resolved(service: str, provider: str, url: str, token: str | None = None):
    spec = get_inference_service_spec(service)
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    return ResolvedInferenceEndpoint(
        service=service,
        provider=provider,
        base_url=url,
        headers=MappingProxyType(headers),
        model_id=spec.model_id,
        model_revision=spec.model_revision,
    )


def _candidate(
    base_url: str,
    provider: str = "e2e",
    identity_evidence: EndpointIdentityEvidence = EndpointIdentityEvidence.ENDPOINT,
    model_revision: str | None = None,
) -> CandidateEndpoint:
    return CandidateEndpoint(
        provider=provider,
        base_url=base_url,
        credentials=EndpointCredentials(bearer_token=TEST_INFERENCE_API_KEY),
        identity_evidence=identity_evidence,
        model_revision=model_revision,
    )


def _discovered(base_url: str, model_revision: str | None):
    from tests.utils.vllm_sidecar import _DiscoveredClusterEndpoint

    return _DiscoveredClusterEndpoint(
        base_url=base_url,
        model_revision=model_revision,
    )


@contextmanager
def _blocking_model_server():
    request_started = Event()
    allow_response = Event()
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            request_started.set()
            assert allow_response.wait(timeout=3)
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": COLPALI.model_id,
                            "revision": COLPALI.model_revision,
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield (
            f"http://{host}:{port}",
            request_started,
            allow_response,
            requests,
        )
    finally:
        allow_response.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.unit
def test_validator_close_waits_for_real_request_then_rejects_new_validation():
    validator = EndpointValidator()
    owned_client = validator._client

    with _blocking_model_server() as (
        base_url,
        request_started,
        allow_response,
        requests,
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            validation = pool.submit(validator.validate, COLPALI, _candidate(base_url))
            assert request_started.wait(timeout=3)
            closing = pool.submit(validator.close)
            deadline = time.monotonic() + 3
            while not validator._closed and time.monotonic() < deadline:
                time.sleep(0.001)
            assert validator._closed
            assert not closing.done()
            allow_response.set()
            endpoint = validation.result(timeout=3)
            closing.result(timeout=3)

        with pytest.raises(RuntimeError, match="endpoint validator is closed"):
            validator.validate(COLPALI, _candidate(base_url))

    validator.close()
    assert endpoint.model_id == COLPALI.model_id
    assert endpoint.model_revision == COLPALI.model_revision
    assert requests == ["/v1/models"]
    assert owned_client.is_closed


@pytest.mark.unit
def test_validator_never_closes_injected_client():
    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
    ) as (base_url, requests):
        with httpx.Client(timeout=3) as injected_client:
            validator = EndpointValidator(injected_client)
            endpoint = validator.validate(COLPALI, _candidate(base_url))

            validator.close()
            validator.close()

            assert not injected_client.is_closed
            assert injected_client.get(f"{base_url}/v1/models").json() == {
                "object": "list",
                "data": [
                    {
                        "id": COLPALI.model_id,
                        "object": "model",
                        "revision": COLPALI.model_revision,
                    }
                ],
            }
            with pytest.raises(RuntimeError, match="endpoint validator is closed"):
                validator.validate(COLPALI, _candidate(base_url))

    assert endpoint.model_id == COLPALI.model_id
    assert requests == [
        ("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}"),
        ("/v1/models", None),
    ]


@pytest.mark.unit
def test_discovered_provider_closes_only_its_owned_validator():
    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
    ) as (base_url, requests):
        provider = DiscoveredEndpointProvider(
            "e2e",
            lambda spec: (_discovered(base_url, None),),
        )
        owned_client = provider._validator._client
        endpoint = provider.resolve(COLPALI)

        provider.close()
        provider.close()

    assert endpoint.base_url == base_url
    assert owned_client.is_closed
    assert requests == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
def test_discovered_provider_uses_pinned_revision_as_deployment_evidence():
    class RecordingValidator:
        def __init__(self) -> None:
            self.calls: list[tuple[object, object]] = []

        def validate(self, spec, candidate):
            self.calls.append((spec, candidate))
            return _resolved(
                spec.name,
                candidate.provider,
                candidate.base_url,
                token=TEST_INFERENCE_API_KEY,
            )

    validator = RecordingValidator()
    provider = DiscoveredEndpointProvider(
        "e2e",
        lambda spec: (_discovered("http://127.0.0.1:34124", COLPALI.model_revision),),
        validator=validator,
    )

    endpoint = provider.resolve(COLPALI)

    assert endpoint == _resolved(
        "vllm_colpali", "e2e", "http://127.0.0.1:34124", TEST_INFERENCE_API_KEY
    )
    assert validator.calls == [
        (
            COLPALI,
            CandidateEndpoint(
                provider="e2e",
                base_url="http://127.0.0.1:34124",
                credentials=EndpointCredentials(bearer_token=TEST_INFERENCE_API_KEY),
                identity_evidence=EndpointIdentityEvidence.DEPLOYMENT,
                model_revision=COLPALI.model_revision,
            ),
        )
    ]


@pytest.mark.unit
def test_discovered_provider_rejects_pinned_revision_mismatch():
    wrong_revision = "1" * 40
    provider = DiscoveredEndpointProvider(
        "e2e",
        lambda spec: (_discovered("http://127.0.0.1:34125", wrong_revision),),
    )

    with pytest.raises(ModelIdentityError) as caught:
        provider.resolve(COLPALI)

    assert str(caught.value) == (
        f"vllm_colpali: deployment revision {wrong_revision!r} does not match expected "
        f"{COLPALI.model_revision!r}"
    )


@pytest.mark.unit
def test_discovered_provider_requires_reported_revision_when_discovery_finds_none():
    with _vllm_model_server(
        model=COLPALI.model_id,
        revision=None,
        token=TEST_INFERENCE_API_KEY,
    ) as (base_url, requests):
        provider = DiscoveredEndpointProvider(
            "e2e",
            lambda spec: (_discovered(base_url, None),),
        )

        with pytest.raises(ModelIdentityError) as caught:
            provider.resolve(COLPALI)

    assert str(caught.value) == (
        f"vllm_colpali: expected revision {COLPALI.model_revision!r}, got None"
    )
    assert requests == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
def test_discovered_provider_accepts_pinned_revision_against_vllm_models_server():
    with _vllm_model_server(
        model=COLPALI.model_id,
        revision=None,
        token=TEST_INFERENCE_API_KEY,
    ) as (base_url, requests):
        provider = DiscoveredEndpointProvider(
            "e2e",
            lambda spec: (_discovered(base_url, COLPALI.model_revision),),
        )

        endpoint = provider.resolve(COLPALI)

    assert endpoint == _resolved(
        "vllm_colpali",
        "e2e",
        base_url,
        TEST_INFERENCE_API_KEY,
    )
    assert requests == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
@pytest.mark.parametrize("service", ["vllm_llm_pro", "pplx_embed"])
def test_a_vllm_service_is_identified_by_its_model_list(service):
    pro = get_inference_service_spec(service)
    with _vllm_model_server(
        model=pro.model_id,
        revision=None,
        token=TEST_INFERENCE_API_KEY,
    ) as (base_url, requests):
        provider = DiscoveredEndpointProvider(
            "e2e",
            lambda spec: (_discovered(base_url, pro.model_revision),),
        )

        endpoint = provider.resolve(pro)

    assert endpoint == _resolved(
        service,
        "e2e",
        base_url,
        TEST_INFERENCE_API_KEY,
    )
    assert requests == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
def test_discovered_custom_server_requires_canonical_ready_health_status():
    with _health_server(status="ready") as (base_url, requests):
        validator = EndpointValidator()
        try:
            endpoint = validator.validate(CLAP, _candidate(base_url))
        finally:
            validator.close()

    assert endpoint == _resolved(
        "clap_embed", "e2e", base_url, token=TEST_INFERENCE_API_KEY
    )
    assert requests == [("/health", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
def test_discovered_custom_server_rejects_obsolete_ok_health_status():
    with _health_server(status="ok") as (base_url, requests):
        validator = EndpointValidator()
        try:
            with pytest.raises(
                EndpointContractError,
                match="^clap_embed: e2e health must report status=ready$",
            ):
                validator.validate(CLAP, _candidate(base_url))
        finally:
            validator.close()

    assert requests == [("/health", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
def test_deployment_evidenced_health_must_carry_the_model_key():
    """A ``/health`` body without ``model`` is rejected for an endpoint whose
    revision came from its deployment, the way the runtime's boot probe
    rejects it.

    Cluster discovery stamps a workload's rendered revision as ``DEPLOYMENT``
    evidence, and every non-modal non-vLLM service is probed at ``/health``. The runtime's ``_extract_model_from_health`` reads
    ``body["model"]`` and nothing else, so a sidecar that omits the key can
    never be identified and the runtime refuses to boot for every profile
    bound to it.
    """
    with _health_server(status="ready", include_model=False) as (base_url, requests):
        validator = EndpointValidator()
        try:
            with pytest.raises(
                ModelIdentityError,
                match=re.escape(
                    f"clap_embed: expected model {CLAP.model_id!r}, got None"
                ),
            ):
                validator.validate(
                    CLAP,
                    _candidate(
                        base_url,
                        identity_evidence=EndpointIdentityEvidence.DEPLOYMENT,
                        model_revision=CLAP.model_revision,
                    ),
                )
        finally:
            validator.close()

    assert requests == [("/health", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
def test_provider_does_not_close_injected_validator():
    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
    ) as (base_url, requests):
        with httpx.Client(timeout=3) as injected_client:
            validator = EndpointValidator(injected_client)
            provider = DiscoveredEndpointProvider(
                "e2e",
                lambda spec: (_discovered(base_url, None),),
                validator=validator,
            )

            first = provider.resolve(COLPALI)
            provider.close()
            second = validator.validate(COLPALI, _candidate(base_url))

            assert not injected_client.is_closed
            validator.close()

    assert first == second
    assert requests == [
        ("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}"),
        ("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}"),
    ]


@pytest.mark.unit
def test_resolver_closes_explicit_validator_when_another_provider_close_fails(
    monkeypatch,
):
    class FailingCloseProvider(_Provider):
        fail = True

        def close(self) -> None:
            self.close_calls += 1
            if self.fail:
                raise TimeoutError("provider release timed out")

    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
        token=API_KEY,
    ) as (base_url, requests):
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS",
            json.dumps({"vllm_colpali": base_url}),
        )
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        failing = FailingCloseProvider("e2e")
        resolver = InferenceSessionResolver(
            explicit_endpoints=explicit_endpoints_from_environment({"vllm_colpali"}),
            providers=(failing,),
        )
        explicit_client = resolver._explicit._validator._client

        endpoint = resolver.resolve("vllm_colpali")
        with pytest.raises(
            RuntimeError,
            match="e2e: provider release timed out",
        ):
            resolver.close()

        assert explicit_client.is_closed
        failing.fail = False
        resolver.close()

    assert endpoint.base_url == base_url
    assert failing.close_calls == 2
    assert requests == [("/v1/models", f"Bearer {API_KEY}")]


@pytest.mark.unit
def test_explicit_endpoint_publishes_exact_url_and_immutable_headers(monkeypatch):
    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
        token=API_KEY,
    ) as (base_url, requests):
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS",
            json.dumps({"vllm_colpali": base_url}),
        )
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        explicit = explicit_endpoints_from_environment({"vllm_colpali"})
        lower = _Provider(
            "local",
            error=AssertionError(
                "explicit endpoints must not probe fallback providers"
            ),
        )
        resolver = InferenceSessionResolver(
            explicit_endpoints=explicit,
            providers=(lower,),
        )

        endpoints = resolver.resolve_required({"vllm_colpali"})
        with publish_inference_endpoints(endpoints):
            assert json.loads(os.environ["INFERENCE_SERVICE_URLS"]) == {
                "vllm_colpali": base_url
            }
            assert endpoints["vllm_colpali"].base_url == base_url
            assert dict(endpoints["vllm_colpali"].headers) == {
                "Authorization": f"Bearer {API_KEY}"
            }
            assert API_KEY not in repr(endpoints["vllm_colpali"])
            with pytest.raises(TypeError):
                endpoints["vllm_colpali"].headers["Authorization"] = "changed"

    assert requests == [("/v1/models", f"Bearer {API_KEY}")]
    assert lower.calls == []


@pytest.mark.unit
def test_generic_resolution_uses_e2e_then_dev_without_modal():
    calls: list[str] = []

    class Provider(_Provider):
        def resolve(self, spec):
            calls.append(self.name)
            return super().resolve(spec)

    providers = (
        Provider("e2e"),
        Provider(
            "dev",
            _resolved("vllm_colpali", "dev", "http://127.0.0.1:34120"),
        ),
        Provider(
            "modal",
            error=AssertionError("generic inference must not warm Modal"),
        ),
    )
    resolver = InferenceSessionResolver(providers=providers)

    endpoint = resolver.resolve("vllm_colpali")

    assert calls == ["e2e", "dev"]
    assert endpoint.provider == "dev"
    assert endpoint.base_url == "http://127.0.0.1:34120"


@pytest.mark.unit
def test_no_remote_endpoint_raises_typed_error_naming_service_and_remedy():
    """With no cluster endpoint the resolver raises; nothing is started."""
    providers = (
        _Provider("e2e"),
        _Provider("dev", error=ProviderUnavailable("dev: refused a connection")),
    )
    resolver = InferenceSessionResolver(providers=providers)

    with pytest.raises(RemoteServiceUnavailable) as caught:
        resolver.resolve("colbert_pylate")

    assert caught.value.service == "colbert_pylate"
    assert caught.value.providers == ("e2e", "dev")
    assert caught.value.failures == ("dev: refused a connection",)
    assert str(caught.value) == (
        "colbert_pylate: no remote endpoint serves lightonai/LateOn in provider "
        "order e2e -> dev: dev: refused a connection. Tests never start a model "
        "on this host; deploy the cogniverse-e2e cluster with this service "
        "enabled (see docs/testing/TESTING_GUIDE.md)."
    )
    assert [provider.calls for provider in providers] == [
        ["colbert_pylate"],
        ["colbert_pylate"],
    ]


@pytest.mark.unit
def test_modal_marked_service_names_the_modal_deploy_command():
    resolver = InferenceSessionResolver(
        providers=(_Provider("modal"),), modal_services={"vllm_asr"}
    )

    with pytest.raises(RemoteServiceUnavailable) as caught:
        resolver.resolve("vllm_asr")

    assert str(caught.value) == (
        "vllm_asr: no remote endpoint serves openai/whisper-large-v3-turbo in "
        "provider order modal. Tests never start a model on this host; deploy "
        "it with `uv run cogniverse inference modal deploy vllm_asr`."
    )


@pytest.mark.unit
def test_build_resolver_has_no_local_provider():
    from tests.fixtures import inference as inference_fixture

    resolver = inference_fixture._build_resolver({"vllm_colpali"})
    try:
        assert [provider.name for provider in resolver._providers] == [
            "llm",
            "e2e",
            "dev",
            "modal",
        ]
    finally:
        resolver.close()


@pytest.mark.unit
def test_api_key_does_not_warm_modal_for_generic_cluster_resolution(monkeypatch):
    from cogniverse_cli import modal_inference_lifecycle

    from tests.fixtures import inference as inference_fixture
    from tests.utils import vllm_sidecar

    events: list[str] = []

    class Lifecycle:
        def __init__(self, *, credentials):
            self.credentials = credentials

        def warm(self, services):
            events.append("modal")
            raise AssertionError("generic inference must not warm Modal")

        def release(self, services):
            raise AssertionError("an unwarmed Modal lifecycle must not be released")

    def unexpected_subprocess(*args, **kwargs):
        raise AssertionError("borrowed cluster teardown must not invoke subprocess")

    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
        token=API_KEY,
    ) as (base_url, requests):
        # The session fixture publishes INFERENCE_SERVICE_URLS for marked
        # tests; this test exercises the DISCOVERY chain, so ambient
        # published endpoints must not hijack resolution via the explicit
        # provider.
        monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        monkeypatch.setattr(
            modal_inference_lifecycle,
            "ModalInferenceLifecycle",
            Lifecycle,
        )
        monkeypatch.setattr(
            vllm_sidecar,
            "_discover_e2e_model_urls",
            lambda model: events.append("e2e") or (_discovered(base_url, None),),
        )
        monkeypatch.setattr(
            vllm_sidecar,
            "_discover_dev_model_urls",
            lambda model: events.append("dev") or (),
        )
        resolver = inference_fixture._build_resolver({"vllm_colpali"})
        endpoint = resolver.resolve("vllm_colpali")
        monkeypatch.setattr(subprocess, "run", unexpected_subprocess)

        resolver.close()

    assert events == ["e2e"]
    assert endpoint.provider == "e2e"
    assert requests == [("/v1/models", f"Bearer {API_KEY}")]


@pytest.mark.unit
def test_explicit_modal_selection_warms_only_modal(monkeypatch):
    from cogniverse_cli import modal_inference_lifecycle

    from tests.fixtures import inference as inference_fixture
    from tests.utils import vllm_sidecar

    events: list[tuple[str, tuple[str, ...]]] = []

    class Lifecycle:
        def __init__(self, *, credentials):
            self.credentials = credentials

        def warm(self, services):
            selected = tuple(services)
            events.append(("warm", selected))
            return (
                _resolved(
                    "vllm_llm_student",
                    "modal",
                    "https://gemma.modal.run",
                    API_KEY,
                ),
            )

        def release(self, services):
            events.append(("release", tuple(services)))

    def unexpected_discovery(model):
        raise AssertionError("explicit Modal selection must not inspect k3d")

    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
    monkeypatch.setattr(
        modal_inference_lifecycle,
        "ModalInferenceLifecycle",
        Lifecycle,
    )
    monkeypatch.setattr(
        vllm_sidecar,
        "_discover_e2e_model_urls",
        unexpected_discovery,
    )
    monkeypatch.setattr(
        vllm_sidecar,
        "_discover_dev_model_urls",
        unexpected_discovery,
    )
    resolver = inference_fixture._build_resolver(
        {"vllm_llm_student"},
        modal_services={"vllm_llm_student"},
    )

    endpoint = resolver.resolve("vllm_llm_student")
    resolver.close()

    assert endpoint.provider == "modal"
    assert events == [
        ("warm", ("vllm_llm_student",)),
        ("release", ("vllm_llm_student",)),
    ]


@pytest.mark.unit
def test_bad_explicit_endpoint_raises_without_probing_lower_provider(monkeypatch):
    with _model_server(
        model="wrong/model",
        revision=COLPALI.model_revision,
        token=API_KEY,
    ) as (base_url, requests):
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS",
            json.dumps({"vllm_colpali": base_url}),
        )
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        lower = _Provider(
            "local",
            _resolved("vllm_colpali", "local", "http://127.0.0.1:34121"),
        )
        resolver = InferenceSessionResolver(
            explicit_endpoints=explicit_endpoints_from_environment({"vllm_colpali"}),
            providers=(lower,),
        )

        with pytest.raises(ModelIdentityError, match="expected model"):
            resolver.resolve("vllm_colpali")

    assert requests == [("/v1/models", f"Bearer {API_KEY}")]
    assert lower.calls == []


@pytest.mark.unit
def test_explicit_modal_endpoint_requires_authentication(monkeypatch):
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        '{"vllm_colpali":"https://cogniverse-vllm-colpali.modal.run"}',
    )
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)

    with pytest.raises(
        EndpointAuthenticationError,
        match="vllm_colpali.*configured API key",
    ):
        explicit_endpoints_from_environment({"vllm_colpali"})


@pytest.mark.unit
def test_explicit_non_modal_endpoint_requires_reported_exact_revision(monkeypatch):
    with _model_server(model=COLPALI.model_id, revision=None) as (base_url, requests):
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS",
            json.dumps({"vllm_colpali": base_url}),
        )
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        resolver = InferenceSessionResolver(
            explicit_endpoints=explicit_endpoints_from_environment({"vllm_colpali"}),
            providers=(),
        )

        with pytest.raises(
            ModelIdentityError,
            match="expected revision.*got None",
        ):
            resolver.resolve("vllm_colpali")

    assert requests == [("/v1/models", f"Bearer {API_KEY}")]


@pytest.mark.unit
def test_explicit_modal_endpoint_rejects_http_before_requesting_with_bearer(
    monkeypatch,
):
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        '{"vllm_colpali":"http://cogniverse-vllm-colpali.modal.run"}',
    )
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)

    with pytest.raises(
        EndpointAuthenticationError,
        match="vllm_colpali.*Modal endpoint requires HTTPS",
    ):
        explicit_endpoints_from_environment({"vllm_colpali"})


@pytest.mark.unit
def test_concurrent_resolution_selects_and_validates_once(monkeypatch):
    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
    ) as (base_url, requests):
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
        discovery_calls: list[str] = []

        def discover(spec):
            discovery_calls.append(spec.name)
            return (_discovered(base_url, None),)

        endpoint_provider = DiscoveredEndpointProvider(
            "e2e",
            discover,
        )
        resolver = InferenceSessionResolver(providers=(endpoint_provider,))
        simultaneous = Barrier(12)

        def resolve():
            simultaneous.wait(timeout=3)
            return resolver.resolve("vllm_colpali")

        with ThreadPoolExecutor(max_workers=12) as pool:
            endpoints = tuple(pool.map(lambda _: resolve(), range(12)))
        resolver.close()
        resolver.close()

    assert not simultaneous.broken
    assert discovery_calls == ["vllm_colpali"]
    assert requests == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]
    assert dict(endpoints[0].headers) == {
        "Authorization": f"Bearer {TEST_INFERENCE_API_KEY}"
    }
    assert TEST_INFERENCE_API_KEY not in repr(endpoints[0])
    assert len({id(endpoint) for endpoint in endpoints}) == 1


@pytest.mark.parametrize(
    "failure",
    [
        "authentication rejected",
        "model identity mismatch",
        "authenticated health probe timed out",
        "autoscaler update failed",
    ],
)
@pytest.mark.unit
def test_modal_lifecycle_failure_propagates_without_provider_fallback(failure):
    from cogniverse_cli.modal_inference_lifecycle import ModalLifecycleError

    class FailingLifecycle:
        def warm(self, services):
            raise ModalLifecycleError(failure)

    lower = _Provider(
        "e2e",
        _resolved("vllm_colpali", "e2e", "http://127.0.0.1:34122"),
    )
    resolver = InferenceSessionResolver(
        providers=(ModalEndpointProvider(FailingLifecycle()), lower),
        modal_services={"vllm_colpali"},
    )

    with pytest.raises(ModalLifecycleError, match=failure):
        resolver.resolve("vllm_colpali")

    assert lower.calls == []


@pytest.mark.unit
def test_absent_modal_lifecycle_continues_to_the_next_provider():
    lower = _Provider(
        "e2e",
        _resolved("vllm_colpali", "e2e", "http://127.0.0.1:34123"),
    )
    resolver = InferenceSessionResolver(
        providers=(ModalEndpointProvider(), lower),
    )

    endpoint = resolver.resolve("vllm_colpali")

    assert endpoint.provider == "e2e"
    assert lower.calls == ["vllm_colpali"]


@pytest.mark.unit
def test_successful_session_releases_each_provider_once():
    modal = _Provider(
        "modal",
        _resolved("vllm_colpali", "modal", "https://colpali.modal.run", API_KEY),
    )
    resolver = InferenceSessionResolver(
        providers=(modal,),
        modal_services={"vllm_colpali"},
    )

    assert resolver.resolve_required({"vllm_colpali"})["vllm_colpali"].provider == (
        "modal"
    )
    resolver.close()
    resolver.close()

    assert modal.close_calls == 1


@pytest.mark.unit
def test_modal_endpoint_provider_releases_only_the_services_it_warmed():
    class RecordingLifecycle:
        def __init__(self) -> None:
            self.warm_calls: list[tuple[str, ...]] = []
            self.release_calls: list[tuple[str, ...]] = []

        def warm(self, services):
            services = tuple(services)
            self.warm_calls.append(services)
            return tuple(
                _resolved(service, "modal", f"https://{service}.modal.run")
                for service in services
            )

        def release(self, services):
            self.release_calls.append(tuple(services))

    lifecycle = RecordingLifecycle()
    provider = ModalEndpointProvider(lifecycle)
    provider.resolve(get_inference_service_spec("vllm_colpali"))
    provider.close()
    provider.close()

    assert lifecycle.warm_calls == [("vllm_colpali",)]
    assert lifecycle.release_calls == [("vllm_colpali",)]


@pytest.mark.unit
def test_modal_endpoint_provider_close_without_warm_does_not_release():
    class RecordingLifecycle:
        def __init__(self) -> None:
            self.release_calls: list[tuple[str, ...]] = []

        def warm(self, services):
            raise AssertionError("warm should not be called")

        def release(self, services):
            self.release_calls.append(tuple(services))

    lifecycle = RecordingLifecycle()
    provider = ModalEndpointProvider(lifecycle)
    provider.close()

    assert lifecycle.release_calls == []


@pytest.mark.unit
def test_closed_resolver_rejects_resolve_and_resolve_required_without_provider_calls():
    provider = _Provider(
        "local",
        _resolved("vllm_colpali", "local", "http://127.0.0.1:34124"),
    )
    resolver = InferenceSessionResolver(providers=(provider,))
    resolver.close()

    with pytest.raises(RuntimeError, match="inference resolver is closed"):
        resolver.resolve("vllm_colpali")
    with pytest.raises(RuntimeError, match="inference resolver is closed"):
        resolver.resolve_required(("vllm_colpali",))

    assert provider.calls == []


@pytest.mark.unit
def test_close_waits_for_inflight_resolution_and_that_resolution_fails():
    resolve_started = Event()
    allow_resolution = Event()
    events: list[str] = []

    class BlockingProvider(_Provider):
        def resolve(self, spec):
            events.append("resolve-started")
            resolve_started.set()
            assert allow_resolution.wait(timeout=3)
            events.append("resolve-finished")
            return _resolved(spec.name, "local", "http://127.0.0.1:34125")

        def close(self):
            events.append("provider-closed")

    resolver = InferenceSessionResolver(providers=(BlockingProvider("local"),))
    with ThreadPoolExecutor(max_workers=2) as pool:
        resolution = pool.submit(resolver.resolve, "vllm_colpali")
        assert resolve_started.wait(timeout=3)
        teardown = pool.submit(resolver.close)
        deadline = time.monotonic() + 3
        while not resolver._closed and time.monotonic() < deadline:
            time.sleep(0.001)
        assert resolver._closed
        allow_resolution.set()
        with pytest.raises(RuntimeError, match="inference resolver is closed"):
            resolution.result(timeout=3)
        teardown.result(timeout=3)

    assert events == ["resolve-started", "resolve-finished", "provider-closed"]


@pytest.mark.unit
def test_partial_setup_failure_releases_warmed_provider_once():
    class Modal(_Provider):
        def resolve(self, spec):
            self.calls.append(spec.name)
            if spec.name == "vllm_colpali":
                return _resolved(
                    "vllm_colpali",
                    "modal",
                    "https://colpali.modal.run",
                    API_KEY,
                )
            return None

    modal = Modal("modal")
    unavailable = _Provider("e2e")
    resolver = InferenceSessionResolver(
        providers=(modal, unavailable),
        modal_services={"vllm_colpali"},
    )

    with pytest.raises(
        ProviderUnavailable,
        match="denseon.*e2e",
    ):
        resolver.resolve_required({"vllm_colpali", "denseon"})

    resolver.close()
    assert modal.close_calls == 1
    assert unavailable.close_calls == 1


class _Marker:
    def __init__(self, name: str, *args: str, **kwargs: str) -> None:
        self.name = name
        self.args = args
        self.kwargs = kwargs


class _Item:
    def __init__(
        self,
        *,
        markers: tuple[_Marker, ...] = (),
        keywords: tuple[str, ...] = (),
        fixturenames: tuple[str, ...] = (),
    ) -> None:
        self.own_markers = list(markers)
        self.keywords = {keyword: True for keyword in keywords}
        self.fixturenames = list(fixturenames)

    def iter_markers_with_node(self, name=None):
        return [
            (self, marker)
            for marker in self.own_markers
            if name is None or marker.name == name
        ]


@pytest.mark.unit
def test_unrelated_collection_requires_no_inference_service():
    assert collect_required_inference_services([_Item()]) == frozenset()


@pytest.mark.unit
def test_collection_uses_only_exact_markers_without_mutating_other_markers():
    class ExactMarkerItem(_Item):
        def iter_markers_with_node(self, name=None):
            if name == "skipif":
                raise AssertionError("collection must not inspect skip markers")
            return super().iter_markers_with_node(name)

    class UnreadableKeywords:
        def __contains__(self, keyword):
            raise AssertionError("collection must not inspect marker keywords")

    unrelated_skip = _Marker("skipif", True, reason="unrelated capability")
    exact_marker = _Marker("requires_inference", "vllm_colpali")
    item = ExactMarkerItem(markers=(unrelated_skip, exact_marker))
    item.keywords = UnreadableKeywords()

    required = collect_required_inference_services([item])

    assert required == frozenset({"vllm_colpali", "vllm_asr", "clap_embed"})
    assert item.own_markers == [unrelated_skip, exact_marker]


@pytest.mark.unit
def test_collection_records_explicit_modal_service_as_required():
    item = _Item(markers=(_Marker("requires_modal_inference", "vllm_llm_student"),))

    required = collect_required_inference_services([item])

    assert required == frozenset({"vllm_llm_student"})
    assert item._cogniverse_modal_inference_services == frozenset({"vllm_llm_student"})


@pytest.mark.unit
def test_unknown_named_service_fails_collection_instead_of_skipping():
    with pytest.raises(pytest.UsageError, match="unknown inference service 'missing'"):
        collect_required_inference_services(
            [_Item(markers=(_Marker("requires_inference", "missing"),))]
        )


_SHIPPED_PROFILES = json.loads(
    (REPO_ROOT / "configs" / "config.json").read_text(encoding="utf-8")
)["backend"]["profiles"]


def _declared_dependencies(profiles) -> dict[str, frozenset[str]]:
    """Read each profile's raw declarations: an embedding service depends on
    the transcription service and its voice detector when the profile enables
    transcription, and on the description service when it writes descriptions."""
    expected: dict[str, set[str]] = {}
    for profile in profiles.values():
        services = profile.get("inference_services") or {}
        if "embedding" not in services:
            continue
        pipeline = profile["pipeline_config"]
        others = set()
        if "transcription" in services and pipeline["transcribe_audio"] is True:
            others |= {services["transcription"], services["voice_detection"]}
        if "description" in services and pipeline["generate_descriptions"] is True:
            others.add(services["description"])
        if others:
            expected.setdefault(services["embedding"], set()).update(others)
    return {service: frozenset(deps) for service, deps in expected.items()}


@pytest.mark.unit
def test_service_dependencies_are_derived_from_shipped_profiles():
    expected = _declared_dependencies(_SHIPPED_PROFILES)

    assert expected == {
        COLPALI.name: frozenset({ASR.name, CLAP.name}),
        "colbert_pylate": frozenset({ASR.name, CLAP.name}),
        OMNI_EMBED.name: frozenset({ASR.name, CLAP.name, "vllm_llm_student"}),
    }
    assert dict(derive_service_dependencies(_SHIPPED_PROFILES)) == expected
    for service, dependencies in expected.items():
        item = _Item(markers=(_Marker("requires_inference", service),))
        assert collect_required_inference_services([item]) == frozenset(
            {service, *dependencies}
        )


def _profile(
    *,
    embedding: str,
    transcription: str | None,
    transcription_class: str,
    transcribe_audio: bool,
) -> dict:
    services = {"embedding": embedding}
    if transcription is not None:
        services["transcription"] = transcription
        services["voice_detection"] = CLAP.name
    return {
        "inference_services": services,
        "pipeline_config": {"transcribe_audio": transcribe_audio},
        "strategies": {
            "transcription": {"class": transcription_class, "params": {}},
        },
    }


@pytest.mark.unit
def test_profile_enabling_transcription_adds_dependency_to_its_embedding_service():
    enabled = _profile(
        embedding=OMNI_EMBED.name,
        transcription=ASR.name,
        transcription_class="AudioTranscriptionStrategy",
        transcribe_audio=True,
    )

    assert dict(derive_service_dependencies({"enabled": enabled})) == {
        OMNI_EMBED.name: frozenset({ASR.name, CLAP.name})
    }


@pytest.mark.unit
def test_profile_describing_chunks_depends_on_the_describer_while_descriptions_are_on():
    def describing(generate_descriptions: bool) -> dict:
        return {
            "inference_services": {
                "embedding": OMNI_EMBED.name,
                "description": "vllm_llm_pro",
            },
            "pipeline_config": {"generate_descriptions": generate_descriptions},
            "strategies": {
                "description": {"class": "ChunkDescriptionStrategy", "params": {}},
            },
        }

    assert dict(derive_service_dependencies({"on": describing(True)})) == {
        OMNI_EMBED.name: frozenset({"vllm_llm_pro"})
    }
    assert dict(derive_service_dependencies({"off": describing(False)})) == {}

    manager = ProcessorManager(
        logging.getLogger("test_describer_dependency"),
        plugin_dir=Path("/does/not/exist"),
    )
    with pytest.raises(ValueError) as excinfo:
        manager.initialize_from_strategies(
            StrategyFactory.create_from_profile_config(describing(True)),
            service_urls={},
        )
    assert str(excinfo.value) == (
        "Processor 'chunk_description' requests inference_service='vllm_llm_pro' "
        "but no URL is configured. Deployed services: []."
    )
    manager.initialize_from_strategies(
        StrategyFactory.create_from_profile_config(describing(False)),
        service_urls={},
        generate_descriptions=False,
    )
    assert manager.get_processor("chunk_description") is None


@pytest.mark.unit
def test_profile_disabling_transcription_adds_no_dependency():
    disabled = _profile(
        embedding=OMNI_EMBED.name,
        transcription=None,
        transcription_class="NoTranscriptionStrategy",
        transcribe_audio=False,
    )

    assert dict(derive_service_dependencies({"disabled": disabled})) == {}


@pytest.mark.unit
def test_declared_transcription_service_without_a_strategy_that_uses_it_is_not_a_dependency():
    """Only services the strategy set resolves at init count; a binding left
    in inference_services that no strategy consumes is never provisioned."""
    unused_binding = _profile(
        embedding=OMNI_EMBED.name,
        transcription=ASR.name,
        transcription_class="NoTranscriptionStrategy",
        transcribe_audio=False,
    )

    assert dict(derive_service_dependencies({"unused": unused_binding})) == {}


@pytest.mark.unit
def test_dependency_follows_pipeline_init_not_the_runtime_toggle():
    """ProcessorManager resolves every service a strategy declares before
    any video is processed, so the dependency holds with transcribe_audio
    off."""
    profile = _profile(
        embedding=OMNI_EMBED.name,
        transcription=ASR.name,
        transcription_class="AudioTranscriptionStrategy",
        transcribe_audio=False,
    )

    assert dict(derive_service_dependencies({"toggled_off": profile})) == {
        OMNI_EMBED.name: frozenset({ASR.name, CLAP.name})
    }

    manager = ProcessorManager(
        logging.getLogger("test_dependency_follows_pipeline_init"),
        plugin_dir=Path("/does/not/exist"),
    )
    with pytest.raises(ValueError) as excinfo:
        manager.initialize_from_strategies(
            StrategyFactory.create_from_profile_config(profile), service_urls={}
        )
    assert str(excinfo.value) == (
        f"Processor 'audio' requests inference_service={ASR.name!r} but no URL "
        "is configured. Deployed services: []."
    )


@pytest.mark.unit
def test_borrowed_cluster_endpoint_is_not_mutated_during_teardown(monkeypatch):
    from tests.fixtures import inference as inference_fixture
    from tests.utils import vllm_sidecar

    def unexpected_subprocess(*args, **kwargs):
        raise AssertionError("borrowed cluster teardown must not invoke subprocess")

    with _model_server(
        model=COLPALI.model_id,
        revision=COLPALI.model_revision,
    ) as (base_url, requests):
        # The session fixture publishes INFERENCE_SERVICE_URLS for marked
        # tests; this test exercises the DISCOVERY chain, so ambient
        # published endpoints must not hijack resolution via the explicit
        # provider.
        monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
        monkeypatch.setattr(
            vllm_sidecar,
            "_discover_e2e_model_urls",
            lambda model: (_discovered(base_url, None),),
        )
        monkeypatch.setattr(
            vllm_sidecar,
            "_discover_dev_model_urls",
            lambda model: (),
        )
        resolver = inference_fixture._build_resolver({"vllm_colpali"})
        endpoint = resolver.resolve("vllm_colpali")
        monkeypatch.setattr(subprocess, "run", unexpected_subprocess)

        resolver.close()

    assert endpoint.provider == "e2e"
    assert requests == [
        ("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}"),
    ]


@pytest.mark.integration
def test_shared_vespa_uses_tmpfs_for_search_db_and_round_trips(
    shared_vespa,
):
    """The shared Vespa keeps its search DB on a container tmpfs so feeds
    keep working regardless of host root-disk fill (Vespa blocks feeds when
    its data filesystem crosses its disk-usage limit). Pins the exact tmpfs
    mount and proves a config write→read round-trip lands on it."""
    from cogniverse_sdk.interfaces.config_store import ConfigScope
    from cogniverse_vespa.config.config_store import VespaConfigStore

    inspect = subprocess.run(
        [
            "docker",
            "inspect",
            shared_vespa["container_name"],
            "--format",
            "{{json .HostConfig.Tmpfs}}",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(inspect.stdout) == {
        "/opt/vespa/var/db/vespa/search": "rw,size=8g,uid=1000,gid=1000,mode=0755"
    }

    store = VespaConfigStore(
        backend_url="http://localhost",
        backend_port=shared_vespa["http_port"],
    )
    try:
        written = store.set_config(
            tenant_id="tmpfs:roundtrip",
            scope=ConfigScope.SYSTEM,
            service="inference-fixture",
            config_key="disk-boundary",
            config_value={"location": "tmpfs", "host_used_percent": 82},
        )
        loaded = store.get_config(
            tenant_id="tmpfs:roundtrip",
            scope=ConfigScope.SYSTEM,
            service="inference-fixture",
            config_key="disk-boundary",
        )
    finally:
        store.close()

    assert written.version == 1
    assert written.tenant_id == "tmpfs:roundtrip"
    assert written.scope is ConfigScope.SYSTEM
    assert written.service == "inference-fixture"
    assert written.config_key == "disk-boundary"
    assert written.config_value == {"location": "tmpfs", "host_used_percent": 82}
    assert loaded is not None
    assert loaded.scope is ConfigScope.SYSTEM
    assert loaded.version == 1
    assert loaded.config_value == {"location": "tmpfs", "host_used_percent": 82}


@pytest.mark.unit
def test_telemetry_guard_disables_export_without_collector(monkeypatch):
    """Without a test-owned collector, the ingestion conftest guard installs
    a disabled telemetry singleton so pipeline/worker spans no-op instead of
    exporting to the unreachable default localhost:4317, and it uninstalls
    only its own instance on teardown."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.manager import (
        NoOpSpan,
        get_telemetry_manager,
    )
    from tests.ingestion.integration import conftest as ingestion_conftest

    monkeypatch.delenv("TELEMETRY_OTLP_ENDPOINT", raising=False)
    monkeypatch.setattr(telemetry_manager_module, "_telemetry_manager", None)

    guard = ingestion_conftest._test_owned_telemetry.__wrapped__()
    next(guard)
    try:
        manager = telemetry_manager_module._telemetry_manager
        assert manager is not None
        assert manager.config.enabled is False
        assert get_telemetry_manager() is manager
        with manager.span(
            "pipeline.worker.process_job",
            tenant_id="guard:tenant",
            component="pipeline",
        ) as span:
            assert isinstance(span, NoOpSpan)
    finally:
        with pytest.raises(StopIteration):
            next(guard)
    assert telemetry_manager_module._telemetry_manager is None


@pytest.mark.unit
def test_telemetry_guard_defers_to_configured_collector(monkeypatch):
    """With TELEMETRY_OTLP_ENDPOINT set (a collector was provided, e.g. by
    phoenix_container), the guard must not install anything — the next
    telemetry build picks up the configured endpoint."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from tests.ingestion.integration import conftest as ingestion_conftest

    monkeypatch.setenv("TELEMETRY_OTLP_ENDPOINT", "http://localhost:24317")
    monkeypatch.setattr(telemetry_manager_module, "_telemetry_manager", None)

    guard = ingestion_conftest._test_owned_telemetry.__wrapped__()
    next(guard)
    try:
        assert telemetry_manager_module._telemetry_manager is None
    finally:
        with pytest.raises(StopIteration):
            next(guard)


@pytest.mark.unit
def test_ingestion_config_keeps_the_existing_inference_plugin_registration():
    from tests.ingestion.integration import conftest as ingestion_conftest

    class PluginManager:
        def __init__(self):
            self.registrations = []

        def hasplugin(self, name):
            return name == "tests.fixtures.inference"

        def register(self, plugin, name):
            self.registrations.append((plugin, name))

    plugin_manager = PluginManager()

    ingestion_conftest._register_inference_plugin(plugin_manager)

    assert plugin_manager.registrations == []


@pytest.mark.unit
def test_ingestion_config_registers_inference_when_it_is_the_test_root():
    from tests.fixtures import inference
    from tests.ingestion.integration import conftest as ingestion_conftest

    class PluginManager:
        def __init__(self):
            self.registrations = []

        def hasplugin(self, name):
            return False

        def register(self, plugin, name):
            self.registrations.append((plugin, name))

    plugin_manager = PluginManager()

    ingestion_conftest._register_inference_plugin(plugin_manager)

    assert plugin_manager.registrations == [(inference, "tests.fixtures.inference")]


def _validator_with_transport(handler) -> EndpointValidator:
    return EndpointValidator(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_validate_maps_a_closed_connection_to_provider_unavailable():
    """A k3d NodePort whose Service has no endpoints accepts the TCP connection
    and closes it: httpx raises RemoteProtocolError, not ConnectError. The
    validator must report it as the provider being unavailable, naming the
    service, exactly as it does for a refused connection."""

    def handler(request):
        raise httpx.RemoteProtocolError(
            "Server disconnected without sending a response.", request=request
        )

    validator = _validator_with_transport(handler)
    with pytest.raises(ProviderUnavailable) as caught:
        validator.validate(COLPALI, _candidate("http://127.0.0.1:33905"))
    assert str(caught.value) == "vllm_colpali: e2e closed the connection"
    assert isinstance(caught.value.__cause__, httpx.RemoteProtocolError)
    validator.close()


def test_validate_maps_a_refused_connection_to_provider_unavailable():
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    validator = _validator_with_transport(handler)
    with pytest.raises(ProviderUnavailable) as caught:
        validator.validate(COLPALI, _candidate("http://127.0.0.1:1"))
    assert str(caught.value) == "vllm_colpali: e2e refused a connection"
    assert isinstance(caught.value.__cause__, httpx.ConnectError)
    validator.close()


FACE_REASON = (
    "face_embed: no remote endpoint serves buffalo_l in provider order "
    "e2e -> dev. Tests never start a model on this host; deploy the "
    "cogniverse-e2e cluster with this service enabled "
    "(see docs/testing/TESTING_GUIDE.md)."
)

_SCOPED_SESSION_CONFTEST = """
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from cogniverse_foundation.inference_specs import get_inference_service_spec
from tests.utils import vllm_sidecar

CLAP = get_inference_service_spec("clap_embed")
DISCOVERY_LOG = Path(__file__).with_name("discovery.log")


def _no_cluster(provider):
    def discover(model):
        with DISCOVERY_LOG.open("a") as log:
            log.write(f"{provider} {model}\\n")
        return ()

    return discover


vllm_sidecar._discover_e2e_model_urls = _no_cluster("e2e")
vllm_sidecar._discover_dev_model_urls = _no_cluster("dev")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(
            {
                "status": "ready",
                "model": CLAP.model_id,
                "model_revision": CLAP.model_revision,
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
Thread(target=_server.serve_forever, daemon=True).start()
CLAP_URL = f"http://127.0.0.1:{_server.server_address[1]}"
os.environ["INFERENCE_SERVICE_URLS"] = json.dumps({"clap_embed": CLAP_URL})


@pytest.fixture
def clap_url():
    return CLAP_URL
"""

_SCOPED_SESSION_TESTS = """
import json
import os
from pathlib import Path

import pytest

MODULE_FIXTURE_LOG = Path(__file__).with_name("module_fixture.log")


@pytest.fixture(scope="module")
def module_setup_without_face_embed():
    MODULE_FIXTURE_LOG.write_text("ran")


@pytest.fixture(scope="module")
def environment_at_module_setup():
    return (
        json.loads(os.environ["INFERENCE_SERVICE_URLS"]),
        os.environ["COGNIVERSE_INFERENCE_API_KEY"],
    )


@pytest.mark.requires_inference("face_embed")
def test_missing_first(module_setup_without_face_embed):
    raise AssertionError("must not run without face_embed")


def test_no_requirement(inference_endpoints):
    assert dict(inference_endpoints) == {}
    assert "COGNIVERSE_INFERENCE_API_KEY" not in os.environ


@pytest.mark.requires_inference("clap_embed")
def test_available(
    environment_at_module_setup,
    resolved_inference_endpoints,
    inference_endpoints,
    clap_url,
):
    endpoint = resolved_inference_endpoints["clap_embed"]
    assert endpoint.base_url == clap_url
    assert endpoint.provider == "local"
    assert list(inference_endpoints) == ["clap_embed"]
    assert inference_endpoints["clap_embed"] is endpoint
    assert environment_at_module_setup == (
        {"clap_embed": clap_url},
        "cogniverse-test-inference",
    )
    assert json.loads(os.environ["INFERENCE_SERVICE_URLS"]) == {"clap_embed": clap_url}
    assert os.environ["COGNIVERSE_INFERENCE_API_KEY"] == "cogniverse-test-inference"


@pytest.mark.requires_inference("face_embed")
def test_missing_again(module_setup_without_face_embed):
    raise AssertionError("must not run without face_embed")
"""


@pytest.mark.unit
def test_unresolvable_service_errors_only_the_tests_that_declared_it(
    pytester, monkeypatch
):
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
    pytester.makeconftest(_SCOPED_SESSION_CONFTEST)
    pytester.makepyfile(test_scope=_SCOPED_SESSION_TESTS)

    result = pytester.runpytest_subprocess(
        "-p",
        "tests.fixtures.inference",
        "-p",
        "no:cacheprovider",
        "-rA",
        "-vv",
        "--tb=long",
        timeout=240,
    )

    result.assert_outcomes(passed=2, errors=2)
    assert [line for line in result.outlines if line.startswith("PASSED ")] == [
        "PASSED test_scope.py::test_no_requirement",
        "PASSED test_scope.py::test_available",
    ]
    error_prefix = "tests.fixtures.inference.RemoteServiceUnavailable: "
    assert [line for line in result.outlines if line.startswith("ERROR ")] == [
        f"ERROR test_scope.py::test_missing_first - {error_prefix}{FACE_REASON}",
        f"ERROR test_scope.py::test_missing_again - {error_prefix}{FACE_REASON}",
    ]
    assert result.outlines.count(f"E       {error_prefix}{FACE_REASON}") == 2
    assert (pytester.path / "discovery.log").read_text().splitlines() == [
        f"e2e {FACE.model_id}",
        f"dev {FACE.model_id}",
        # The explicit clap URL is matched against the workloads that may
        # publish it, for their rendered revision.
        f"e2e {CLAP.model_id}",
        f"dev {CLAP.model_id}",
    ]
    assert not (pytester.path / "module_fixture.log").exists()


E2E_FACE_EMBED_REASON = (
    "face_embed: no remote endpoint serves buffalo_l in "
    "provider order e2e: face_embed: e2e publishes no endpoint for it. Tests "
    "never start a model on this host; deploy the cogniverse-e2e cluster with "
    "this service enabled (see docs/testing/TESTING_GUIDE.md)."
)


class _ServiceProvider(_Provider):
    """Resolves the services in ``endpoints``; every other service is
    unavailable with the e2e provider's reason."""

    def __init__(self, name: str, endpoints: dict[str, ResolvedInferenceEndpoint]):
        super().__init__(name)
        self.endpoints = endpoints
        self.release = Event()
        self.started = Event()

    def resolve(self, spec):
        self.calls.append(spec.name)
        self.started.set()
        assert self.release.wait(timeout=3)
        try:
            return self.endpoints[spec.name]
        except KeyError:
            raise ProviderUnavailable(
                f"{spec.name}: e2e publishes no endpoint for it"
            ) from None


@pytest.mark.unit
def test_concurrent_failed_resolution_consults_the_provider_once():
    provider = _ServiceProvider("e2e", {})
    resolver = InferenceSessionResolver(providers=(provider,))
    simultaneous = Barrier(12)

    def attempt() -> str:
        simultaneous.wait(timeout=3)
        with pytest.raises(ProviderUnavailable) as caught:
            resolver.resolve("face_embed")
        return str(caught.value)

    with ThreadPoolExecutor(max_workers=12) as pool:
        attempts = [pool.submit(attempt) for _ in range(12)]
        assert provider.started.wait(timeout=3)
        deadline = time.monotonic() + 3
        while not all(attempt.running() for attempt in attempts):
            assert time.monotonic() < deadline
            time.sleep(0.001)
        provider.release.set()
        messages = [attempt.result(timeout=3) for attempt in attempts]

    assert not simultaneous.broken
    assert messages == [E2E_FACE_EMBED_REASON] * 12
    assert provider.calls == ["face_embed"]

    with pytest.raises(ProviderUnavailable) as later:
        resolver.resolve("face_embed")
    assert str(later.value) == E2E_FACE_EMBED_REASON
    assert provider.calls == ["face_embed"]
    resolver.close()
    assert provider.close_calls == 1


@pytest.mark.unit
def test_cached_failure_is_reraised_without_growing_its_traceback():
    provider = _ServiceProvider("e2e", {})
    provider.release.set()
    resolver = InferenceSessionResolver(providers=(provider,))
    depths: list[int] = []
    for _ in range(3):
        with pytest.raises(ProviderUnavailable) as caught:
            resolver.resolve("face_embed")
        depths.append(len(traceback.extract_tb(caught.value.__traceback__)))

    assert provider.calls == ["face_embed"]
    assert depths[1] == depths[2]


def _session_endpoints(
    provider: _Provider,
    required: set[str],
    builds: list[int],
) -> SessionInferenceEndpoints:
    def build(required_services, *, modal_services=()):
        builds.append(len(builds) + 1)
        assert frozenset(required_services) == frozenset(required)
        assert frozenset(modal_services) == frozenset()
        return InferenceSessionResolver(providers=(provider,))

    return SessionInferenceEndpoints(
        required,
        environment=InferenceEndpointEnvironment(),
        build_resolver=build,
    )


@pytest.mark.unit
def test_session_endpoints_build_and_resolve_once_under_concurrent_first_touch(
    monkeypatch,
):
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
    colpali = _resolved("vllm_colpali", "local", "http://127.0.0.1:34140", API_KEY)
    provider = _ServiceProvider("e2e", {"vllm_colpali": colpali})
    builds: list[int] = []
    endpoints = _session_endpoints(provider, {"vllm_colpali"}, builds)
    simultaneous = Barrier(12)

    def first_touch():
        simultaneous.wait(timeout=3)
        return endpoints["vllm_colpali"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        touches = [pool.submit(first_touch) for _ in range(12)]
        assert provider.started.wait(timeout=3)
        deadline = time.monotonic() + 3
        while not all(touch.running() for touch in touches):
            assert time.monotonic() < deadline
            time.sleep(0.001)
        provider.release.set()
        resolved = [touch.result(timeout=3) for touch in touches]

    assert not simultaneous.broken
    assert builds == [1]
    assert provider.calls == ["vllm_colpali"]
    assert [endpoint is colpali for endpoint in resolved] == [True] * 12
    assert json.loads(os.environ["INFERENCE_SERVICE_URLS"]) == {
        "vllm_colpali": "http://127.0.0.1:34140"
    }
    assert os.environ["COGNIVERSE_INFERENCE_API_KEY"] == API_KEY

    endpoints.close()
    endpoints.close()
    assert provider.close_calls == 1
    assert "INFERENCE_SERVICE_URLS" not in os.environ
    assert "COGNIVERSE_INFERENCE_API_KEY" not in os.environ


@pytest.mark.unit
def test_session_endpoints_scope_each_outcome_to_the_service_that_asked(
    monkeypatch,
):
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
    clap = _resolved("clap_embed", "local", "http://127.0.0.1:34141", API_KEY)
    provider = _ServiceProvider("e2e", {"clap_embed": clap})
    provider.release.set()
    builds: list[int] = []
    endpoints = _session_endpoints(provider, {"clap_embed", "face_embed"}, builds)
    assert endpoints.required == frozenset({"clap_embed", "face_embed"})
    assert builds == []

    assert dict(endpoints.require(())) == {}
    assert builds == []
    assert dict(endpoints.require({"clap_embed"})) == {"clap_embed": clap}
    with pytest.raises(ProviderUnavailable) as first:
        endpoints.require({"face_embed"})
    assert str(first.value) == E2E_FACE_EMBED_REASON
    with pytest.raises(ProviderUnavailable) as both:
        endpoints.require({"face_embed", "clap_embed"})
    assert str(both.value) == E2E_FACE_EMBED_REASON
    assert endpoints.get("clap_embed") is clap
    with pytest.raises(ProviderUnavailable) as via_get:
        endpoints.get("face_embed")
    assert str(via_get.value) == E2E_FACE_EMBED_REASON
    with pytest.raises(KeyError, match="'gliner'"):
        endpoints["gliner"]
    assert endpoints.get("gliner") is None
    assert endpoints.get("gliner", clap) is clap

    assert builds == [1]
    assert provider.calls == ["clap_embed", "face_embed"]
    assert json.loads(os.environ["INFERENCE_SERVICE_URLS"]) == {
        "clap_embed": "http://127.0.0.1:34141"
    }

    endpoints.close()
    with pytest.raises(RuntimeError, match="session inference endpoints are closed"):
        endpoints["clap_embed"]
    assert provider.close_calls == 1
    assert "INFERENCE_SERVICE_URLS" not in os.environ


@pytest.mark.unit
def test_session_endpoints_never_build_a_resolver_nobody_asked_for():
    builds: list[int] = []
    endpoints = _session_endpoints(_Provider("local"), {"vllm_colpali"}, builds)
    endpoints.close()
    assert builds == []


@pytest.mark.unit
def test_session_endpoints_reject_a_second_credential_without_recording_it(
    monkeypatch,
):
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
    colpali = _resolved("vllm_colpali", "local", "http://127.0.0.1:34142", API_KEY)
    denseon = _resolved("denseon", "local", "http://127.0.0.1:34143", "other-secret")
    provider = _ServiceProvider("e2e", {"vllm_colpali": colpali, "denseon": denseon})
    provider.release.set()
    builds: list[int] = []
    endpoints = _session_endpoints(provider, {"vllm_colpali", "denseon"}, builds)

    assert endpoints["vllm_colpali"] is colpali
    for _ in range(2):
        with pytest.raises(
            RuntimeError,
            match="resolved inference endpoints must share one bearer credential",
        ):
            endpoints["denseon"]
        assert json.loads(os.environ["INFERENCE_SERVICE_URLS"]) == {
            "vllm_colpali": "http://127.0.0.1:34142"
        }
        assert os.environ["COGNIVERSE_INFERENCE_API_KEY"] == API_KEY

    assert provider.calls == ["vllm_colpali", "denseon"]
    endpoints.close()
    assert "INFERENCE_SERVICE_URLS" not in os.environ


@pytest.mark.unit
def test_concurrent_fixtures_resolve_each_cluster_service_once(monkeypatch):
    """Many fixtures asking for several services at once: each service is
    discovered and validated once, every caller gets that one endpoint, and a
    service the cluster does not serve fails every caller with one typed error
    without ever being started."""
    from tests.fixtures import inference as inference_fixture
    from tests.utils import vllm_sidecar

    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
    discoveries: list[str] = []
    discovery_lock = Lock()
    with (
        _model_server(
            model=COLPALI.model_id, revision=COLPALI.model_revision, token=API_KEY
        ) as (colpali_url, colpali_requests),
        _model_server(
            model=DENSEON.model_id, revision=DENSEON.model_revision, token=API_KEY
        ) as (denseon_url, denseon_requests),
    ):
        served = {COLPALI.model_id: colpali_url, DENSEON.model_id: denseon_url}

        def discover_e2e(model):
            with discovery_lock:
                discoveries.append(f"e2e {model}")
            url = served.get(model)
            return () if url is None else (_discovered(url, None),)

        def discover_dev(model):
            with discovery_lock:
                discoveries.append(f"dev {model}")
            return ()

        def no_local_process(*args, **kwargs):
            raise AssertionError("cluster resolution must not start anything")

        monkeypatch.setattr(vllm_sidecar, "_discover_e2e_model_urls", discover_e2e)
        monkeypatch.setattr(vllm_sidecar, "_discover_dev_model_urls", discover_dev)
        monkeypatch.setattr(subprocess, "run", no_local_process)
        monkeypatch.setattr(subprocess, "Popen", no_local_process)
        resolver = inference_fixture._build_resolver(
            {"vllm_colpali", "denseon", "face_embed"}
        )
        services = ["vllm_colpali", "denseon", "face_embed"] * 8
        barrier = Barrier(len(services))

        def resolve(service):
            barrier.wait(timeout=10)
            try:
                return resolver.resolve(service)
            except RemoteServiceUnavailable as exc:
                return exc

        try:
            with ThreadPoolExecutor(max_workers=len(services)) as pool:
                outcomes = list(pool.map(resolve, services))
        finally:
            resolver.close()

    by_service: dict[str, set[int]] = {}
    for service, outcome in zip(services, outcomes):
        by_service.setdefault(service, set()).add(id(outcome))
    assert {service: len(ids) for service, ids in by_service.items()} == {
        "vllm_colpali": 1,
        "denseon": 1,
        "face_embed": 1,
    }
    colpali, denseon, face = outcomes[:3]
    assert (colpali.provider, colpali.base_url) == ("e2e", colpali_url)
    assert (denseon.provider, denseon.base_url) == ("e2e", denseon_url)
    assert isinstance(face, RemoteServiceUnavailable)
    assert face.service == "face_embed"
    assert sorted(discoveries) == sorted(
        [
            f"e2e {COLPALI.model_id}",
            f"e2e {DENSEON.model_id}",
            f"e2e {FACE.model_id}",
            f"dev {FACE.model_id}",
        ]
    )
    assert colpali_requests == [("/v1/models", f"Bearer {API_KEY}")]
    assert denseon_requests == [("/v1/models", f"Bearer {API_KEY}")]


def _explicit_candidate(url: str) -> CandidateEndpoint:
    return CandidateEndpoint(
        provider="local",
        base_url=url,
        credentials=EndpointCredentials(bearer_token=TEST_INFERENCE_API_KEY),
        identity_evidence=EndpointIdentityEvidence.ENDPOINT,
    )


@pytest.mark.unit
def test_explicit_cluster_url_takes_its_revision_from_the_workload():
    """vLLM's /v1/models carries no revision: an explicit URL a cluster
    workload publishes is verified against that workload's --revision."""
    from tests.fixtures.inference import ExplicitEndpointProvider

    with _model_server(model=COLPALI.model_id, revision=None) as (url, requests):
        discovered: list[str] = []

        def discover(spec):
            discovered.append(spec.name)
            return (
                _discovered("http://127.0.0.1:1", COLPALI.model_revision),
                _discovered(url, COLPALI.model_revision),
            )

        provider = ExplicitEndpointProvider(
            {"vllm_colpali": _explicit_candidate(url)}, discover=discover
        )
        try:
            endpoint = provider.resolve(COLPALI)
        finally:
            provider.close()

    assert (endpoint.provider, endpoint.base_url, endpoint.model_revision) == (
        "local",
        url,
        COLPALI.model_revision,
    )
    assert discovered == ["vllm_colpali"]
    assert requests == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]


@pytest.mark.unit
def test_explicit_cluster_url_with_another_workload_revision_is_refused():
    from tests.fixtures.inference import ExplicitEndpointProvider

    with _model_server(model=COLPALI.model_id, revision=None) as (url, requests):
        provider = ExplicitEndpointProvider(
            {"vllm_colpali": _explicit_candidate(url)},
            discover=lambda spec: (_discovered(url, "0" * 40),),
        )
        try:
            with pytest.raises(ModelIdentityError) as caught:
                provider.resolve(COLPALI)
        finally:
            provider.close()

    assert str(caught.value) == (
        f"vllm_colpali: deployment revision {'0' * 40!r} does not match "
        f"expected {COLPALI.model_revision!r}"
    )
    assert requests == []


@pytest.mark.unit
def test_explicit_url_no_workload_publishes_must_report_its_revision():
    from tests.fixtures.inference import ExplicitEndpointProvider

    with _model_server(model=COLPALI.model_id, revision=None) as (url, _):
        provider = ExplicitEndpointProvider(
            {"vllm_colpali": _explicit_candidate(url)},
            discover=lambda spec: (
                _discovered("http://127.0.0.1:1", COLPALI.model_revision),
            ),
        )
        try:
            with pytest.raises(ModelIdentityError) as caught:
                provider.resolve(COLPALI)
        finally:
            provider.close()

    assert str(caught.value) == (
        f"vllm_colpali: expected revision {COLPALI.model_revision!r}, got None"
    )


@pytest.mark.unit
def test_an_explicit_resolution_is_reported_in_the_session_summary():
    from tests.utils.model_resolution import ModelResolution, resolution_counts

    with _model_server(model=COLPALI.model_id, revision=COLPALI.model_revision) as (
        url,
        _,
    ):
        resolver = InferenceSessionResolver(
            providers=(),
            explicit_endpoints={"vllm_colpali": _explicit_candidate(url)},
        )
        try:
            resolver.resolve("vllm_colpali")
        finally:
            resolver.close()

    assert (
        ModelResolution(
            "inference vllm_colpali",
            "resolved-remote",
            url,
            ("explicit",),
            "INFERENCE_SERVICE_URLS",
        ).summary_line()
        == f"inference vllm_colpali: resolved-remote {url} (INFERENCE_SERVICE_URLS) "
        "[candidates: explicit]"
    )
    assert [
        resolution
        for resolution, _ in resolution_counts()
        if resolution.endpoint == url
    ] == [
        ModelResolution(
            "inference vllm_colpali",
            "resolved-remote",
            url,
            ("explicit",),
            "INFERENCE_SERVICE_URLS",
        )
    ]


_ITEM_SCOPED_CONFTEST = """
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from cogniverse_foundation.inference_specs import get_inference_service_spec
from tests.utils import vllm_sidecar

CLAP = get_inference_service_spec("clap_embed")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(
            {
                "status": "ready",
                "model": CLAP.model_id,
                "model_revision": CLAP.model_revision,
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
Thread(target=_server.serve_forever, daemon=True).start()
CLAP_URL = f"http://127.0.0.1:{_server.server_address[1]}"


def _discover(model):
    if model == CLAP.model_id:
        return (vllm_sidecar._DiscoveredClusterEndpoint(CLAP_URL, None),)
    return ()


vllm_sidecar._discover_e2e_model_urls = _discover
vllm_sidecar._discover_dev_model_urls = lambda model: ()


@pytest.fixture
def clap_url():
    return CLAP_URL
"""

_ITEM_SCOPED_TESTS = """
import json
import os

import pytest


def test_before_any_resolution():
    assert "INFERENCE_SERVICE_URLS" not in os.environ
    assert "COGNIVERSE_INFERENCE_API_KEY" not in os.environ


@pytest.mark.requires_inference("clap_embed")
def test_publishes_its_own_endpoints(clap_url):
    assert json.loads(os.environ["INFERENCE_SERVICE_URLS"]) == {"clap_embed": clap_url}
    assert os.environ["COGNIVERSE_INFERENCE_API_KEY"] == "cogniverse-test-inference"


def test_after_a_publishing_test():
    assert "INFERENCE_SERVICE_URLS" not in os.environ
    assert "COGNIVERSE_INFERENCE_API_KEY" not in os.environ


@pytest.mark.requires_inference("clap_embed")
def test_a_later_test_gets_the_cached_endpoint_published_again(clap_url):
    assert json.loads(os.environ["INFERENCE_SERVICE_URLS"]) == {"clap_embed": clap_url}


def test_after_the_second_publishing_test():
    assert "INFERENCE_SERVICE_URLS" not in os.environ
"""


@pytest.mark.unit
def test_published_endpoints_never_outlive_the_test_that_declared_them(
    pytester, monkeypatch
):
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
    pytester.makeconftest(_ITEM_SCOPED_CONFTEST)
    pytester.makepyfile(test_scope=_ITEM_SCOPED_TESTS)

    result = pytester.runpytest_subprocess(
        "-p", "tests.fixtures.inference", "-p", "no:cacheprovider", "-rA"
    )

    result.assert_outcomes(passed=5)
    assert [line for line in result.outlines if line.startswith("PASSED ")] == [
        "PASSED test_scope.py::test_before_any_resolution",
        "PASSED test_scope.py::test_publishes_its_own_endpoints",
        "PASSED test_scope.py::test_after_a_publishing_test",
        "PASSED test_scope.py::test_a_later_test_gets_the_cached_endpoint_published_again",
        "PASSED test_scope.py::test_after_the_second_publishing_test",
    ]


def test_a_runs_own_urls_outlive_what_a_test_publishes(monkeypatch):
    """While a test runs, INFERENCE_SERVICE_URLS names that test's services;
    the session's resolver keeps the ones the run was started with."""
    monkeypatch.setenv("INFERENCE_SERVICE_URLS", '{"denseon": "http://published:1"}')

    started = explicit_endpoints_from_environment(
        {"denseon", "pplx_page_embed"}, '{"pplx_page_embed": "http://started:2"}'
    )

    assert {name: e.base_url for name, e in started.items()} == {
        "pplx_page_embed": "http://started:2"
    }
