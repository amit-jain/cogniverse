"""Collection-driven exact inference services for integration tests."""

from __future__ import annotations

import json
import os
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Condition, Lock
from types import MappingProxyType, TracebackType
from typing import Any, Callable, Iterable, Mapping, Sequence

import httpx
import pytest
from cogniverse_cli.inference_endpoints import (
    CandidateEndpoint,
    EndpointAuthenticationError,
    EndpointContractError,
    EndpointCredentials,
    EndpointIdentityEvidence,
    EndpointServerError,
    EndpointTimeoutError,
    ModelIdentityError,
    ResolvedInferenceEndpoint,
)

from cogniverse_foundation.config.unified_config import profile_embedding_service
from cogniverse_foundation.inference_specs import (
    INFERENCE_SERVICE_SPECS,
    InferenceServiceSpec,
    get_inference_service_spec,
)
from cogniverse_runtime.ingestion.processor_manager import ProcessorManager
from cogniverse_runtime.ingestion.strategy_factory import StrategyFactory
from tests.utils.hermetic_llm import (
    CHAT_SERVICES,
    TEST_INFERENCE_API_KEY,
    ensure_llm_endpoint,
)
from tests.utils.model_resolution import ModelResolution, record
from tests.utils.vllm_sidecar import _DiscoveredClusterEndpoint

_PROVIDER_ORDER = ("e2e", "dev", "modal")
_REQUIRED_SERVICES_ATTR = "_cogniverse_required_inference_services"
_MODAL_SERVICES_ATTR = "_cogniverse_modal_inference_services"
_SHIPPED_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "config.json"


def profile_inference_services(profile: Mapping[str, Any]) -> frozenset[str]:
    """Every inference service the profile's pipeline resolves at init."""
    pipeline_config = profile.get("pipeline_config") or {}
    return ProcessorManager.required_services(
        StrategyFactory.create_from_profile_config(dict(profile)),
        generate_descriptions=pipeline_config.get("generate_descriptions", True),
    )


def derive_service_dependencies(
    profiles: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, frozenset[str]]:
    """Map each profile's embedding service to the other services its pipeline
    resolves at init, unioned across every profile that names that service."""
    dependencies: dict[str, set[str]] = {}
    for profile in profiles.values():
        embedding = profile_embedding_service(profile)
        if not embedding:
            continue
        others = profile_inference_services(profile) - {embedding}
        if others:
            dependencies.setdefault(embedding, set()).update(others)
    return MappingProxyType(
        {service: frozenset(deps) for service, deps in dependencies.items()}
    )


_SERVICE_DEPENDENCIES = derive_service_dependencies(
    json.loads(_SHIPPED_CONFIG.read_text(encoding="utf-8"))["backend"]["profiles"]
)
# Services whose engine is vLLM: they identify themselves through the OpenAI
# model list rather than the custom servers' ``/health`` payload.
_MODEL_LIST_SERVICES = frozenset(
    {
        "vllm_colpali",
        "denseon",
        "vllm_llm_student",
        "vllm_llm_teacher",
        "vllm_llm_pro",
        "vllm_asr",
        "vllm_omni_embed",
        "pplx_embed",
    }
)


class ProviderUnavailable(RuntimeError):
    """A named provider has no reachable exact endpoint for the service."""


class RemoteServiceUnavailable(ProviderUnavailable):
    """No remote provider serves the service; nothing is started on this host."""

    def __init__(
        self,
        spec: InferenceServiceSpec,
        providers: tuple[str, ...],
        failures: tuple[str, ...],
        *,
        modal: bool = False,
    ) -> None:
        self.service = spec.name
        self.providers = providers
        self.failures = failures
        remedy = (
            f"deploy it with `uv run cogniverse inference modal deploy {spec.name}`"
            if modal
            else "deploy the cogniverse-e2e cluster with this service enabled "
            "(see docs/testing/TESTING_GUIDE.md)"
        )
        detail = f": {'; '.join(failures)}" if failures else ""
        super().__init__(
            f"{spec.name}: no remote endpoint serves {spec.model_id} in provider "
            f"order {' -> '.join(providers) or 'none'}{detail}. Tests never start "
            f"a model on this host; {remedy}."
        )


def _immutable_headers(candidate: CandidateEndpoint, spec: InferenceServiceSpec):
    return candidate.credentials.headers(spec.auth)


def _discovered_endpoint(candidate: object) -> tuple[str, str | None]:
    if not isinstance(candidate, _DiscoveredClusterEndpoint):
        raise TypeError(
            "cluster discovery must yield _DiscoveredClusterEndpoint, "
            f"got {type(candidate).__name__}: {candidate!r}"
        )
    return candidate.base_url, candidate.model_revision


class EndpointValidator:
    """Validate one test endpoint against the canonical model contract."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=10)
        self._condition = Condition(Lock())
        self._inflight = 0
        self._closed = False
        self._closing = False
        self._client_released = False

    def validate(
        self,
        spec: InferenceServiceSpec,
        candidate: CandidateEndpoint,
    ) -> ResolvedInferenceEndpoint:
        with self._condition:
            if self._closed:
                raise RuntimeError("endpoint validator is closed")
            self._inflight += 1
        try:
            return self._validate_open(spec, candidate)
        finally:
            with self._condition:
                self._inflight -= 1
                self._condition.notify_all()

    def _validate_open(
        self,
        spec: InferenceServiceSpec,
        candidate: CandidateEndpoint,
    ) -> ResolvedInferenceEndpoint:
        if (
            candidate.provider == "modal"
            and httpx.URL(candidate.base_url).scheme != "https"
        ):
            raise EndpointAuthenticationError(
                f"{spec.name}: Modal endpoint requires HTTPS"
            )
        if (
            candidate.identity_evidence is EndpointIdentityEvidence.DEPLOYMENT
            and candidate.model_revision != spec.model_revision
        ):
            raise ModelIdentityError(
                f"{spec.name}: deployment revision {candidate.model_revision!r} "
                f"does not match expected {spec.model_revision!r}"
            )
        headers = _immutable_headers(candidate, spec)
        path = spec.models_path
        if candidate.provider != "modal" and spec.name not in _MODEL_LIST_SERVICES:
            path = spec.health_path
        try:
            response = self._client.get(
                f"{candidate.base_url}{path}",
                headers=headers,
            )
        except httpx.ConnectError as exc:
            raise ProviderUnavailable(
                f"{spec.name}: {candidate.provider} refused a connection"
            ) from exc
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            raise ProviderUnavailable(
                f"{spec.name}: {candidate.provider} closed the connection"
            ) from exc
        except httpx.TimeoutException as exc:
            raise EndpointTimeoutError(
                f"{spec.name}: {candidate.provider} validation timed out"
            ) from exc
        if response.status_code in {401, 403}:
            raise EndpointAuthenticationError(
                f"{spec.name}: {candidate.provider} authentication failed with "
                f"HTTP {response.status_code}"
            )
        if response.status_code >= 500:
            raise EndpointServerError(
                f"{spec.name}: {candidate.provider} validation failed with "
                f"HTTP {response.status_code}"
            )
        if response.status_code != 200:
            raise EndpointContractError(
                f"{spec.name}: {candidate.provider} validation returned "
                f"HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise EndpointContractError(
                f"{spec.name}: {candidate.provider} returned non-JSON identity"
            ) from exc

        if path == spec.models_path:
            self._validate_models(spec, candidate, payload)
        else:
            self._validate_health(spec, candidate, payload)
        return ResolvedInferenceEndpoint(
            service=spec.name,
            provider=candidate.provider,
            base_url=candidate.base_url,
            headers=headers,
            model_id=spec.model_id,
            model_revision=spec.model_revision,
        )

    def close(self) -> None:
        with self._condition:
            self._closed = True
            while self._inflight:
                self._condition.wait()
            while self._closing:
                self._condition.wait()
            if self._client_released:
                return
            if not self._owns_client:
                self._client_released = True
                return
            self._closing = True
        try:
            self._client.close()
        except Exception as exc:
            with self._condition:
                self._closing = False
                self._condition.notify_all()
            raise RuntimeError(
                f"endpoint validator client close failed: {exc}"
            ) from exc
        with self._condition:
            self._client_released = True
            self._closing = False
            self._condition.notify_all()

    @staticmethod
    def _validate_models(spec, candidate, payload) -> None:
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or len(rows) != 1:
            raise EndpointContractError(
                f"{spec.name}: {candidate.provider} must report exactly one model"
            )
        record = rows[0]
        actual = record.get("id") if isinstance(record, dict) else None
        if actual != spec.model_id:
            raise ModelIdentityError(
                f"{spec.name}: expected model {spec.model_id!r}, got {actual!r}"
            )
        revision = record.get("revision")
        if (
            candidate.identity_evidence is EndpointIdentityEvidence.ENDPOINT
            and revision != spec.model_revision
        ):
            raise ModelIdentityError(
                f"{spec.name}: expected revision {spec.model_revision!r}, "
                f"got {revision!r}"
            )
        if revision is not None and revision != spec.model_revision:
            raise ModelIdentityError(
                f"{spec.name}: endpoint revision {revision!r} conflicts with "
                f"{spec.model_revision!r}"
            )

    @staticmethod
    def _validate_health(spec, candidate, payload) -> None:
        if not isinstance(payload, dict) or payload.get("status") != "ready":
            raise EndpointContractError(
                f"{spec.name}: {candidate.provider} health must report status=ready"
            )
        # Read the same key the runtime's boot probe reads, and only that key,
        # and demand it unconditionally the way the probe does — an alias, or a
        # payload that simply omits the key, lets a server ship something the
        # runtime cannot identify while every test stays green.
        actual_model = payload.get("model")
        if actual_model != spec.model_id:
            raise ModelIdentityError(
                f"{spec.name}: expected model {spec.model_id!r}, got {actual_model!r}"
            )
        revision = payload.get("model_revision")
        if (
            candidate.identity_evidence is EndpointIdentityEvidence.ENDPOINT
            and revision != spec.model_revision
        ):
            raise ModelIdentityError(
                f"{spec.name}: expected revision {spec.model_revision!r}, "
                f"got {revision!r}"
            )
        if revision is not None and revision != spec.model_revision:
            raise ModelIdentityError(
                f"{spec.name}: expected revision {spec.model_revision!r}, "
                f"got {revision!r}"
            )


class ExplicitEndpointProvider:
    """Validate the endpoint configured for a service.

    vLLM's model list carries no revision, so an explicit URL that a cluster
    workload publishes takes its revision from that workload's rendered
    ``--revision`` (``DEPLOYMENT`` evidence), exactly as discovery does.
    A URL no workload publishes must report the revision itself.
    """

    name = "explicit"

    def __init__(
        self,
        endpoints: Mapping[str, CandidateEndpoint],
        validator: EndpointValidator | None = None,
        discover: Callable[
            [InferenceServiceSpec], Sequence[_DiscoveredClusterEndpoint]
        ] = lambda spec: (),
    ) -> None:
        self._endpoints = MappingProxyType(dict(endpoints))
        self._owns_validator = validator is None
        self._validator = validator if validator is not None else EndpointValidator()
        self._discover = discover

    def has_service(self, service: str) -> bool:
        return service in self._endpoints

    def resolve(self, spec: InferenceServiceSpec):
        candidate = self._endpoints[spec.name]
        if candidate.provider != "modal":
            for discovered in self._discover(spec):
                url, revision = _discovered_endpoint(discovered)
                if revision is not None and url.rstrip("/") == candidate.base_url:
                    candidate = replace(
                        candidate,
                        identity_evidence=EndpointIdentityEvidence.DEPLOYMENT,
                        model_revision=revision,
                    )
                    break
        return self._validator.validate(spec, candidate)

    def close(self) -> None:
        if self._owns_validator:
            self._validator.close()


class DiscoveredEndpointProvider:
    """Validate URLs found for one automatic provider."""

    def __init__(
        self,
        name: str,
        discover: Callable[
            [InferenceServiceSpec], Sequence[_DiscoveredClusterEndpoint]
        ],
        validator: EndpointValidator | None = None,
        credentials: EndpointCredentials | None = None,
    ) -> None:
        if name not in _PROVIDER_ORDER:
            raise ValueError(f"unknown inference provider {name!r}")
        self.name = name
        self._discover = discover
        self._owns_validator = validator is None
        self._validator = validator if validator is not None else EndpointValidator()
        self._credentials = credentials or EndpointCredentials(
            bearer_token=TEST_INFERENCE_API_KEY
        )

    def resolve(self, spec: InferenceServiceSpec):
        failures: list[str] = []
        for discovered in self._discover(spec):
            url, model_revision = _discovered_endpoint(discovered)
            candidate = CandidateEndpoint(
                provider=self.name,
                base_url=url,
                credentials=self._credentials,
                identity_evidence=(
                    EndpointIdentityEvidence.DEPLOYMENT
                    if model_revision is not None
                    else EndpointIdentityEvidence.ENDPOINT
                ),
                model_revision=model_revision,
            )
            try:
                endpoint = self._validator.validate(spec, candidate)
            except ProviderUnavailable as exc:
                failures.append(str(exc))
            else:
                return endpoint
        if failures:
            raise ProviderUnavailable("; ".join(failures))
        return None

    def close(self) -> None:
        errors: list[str] = []
        if self._owns_validator:
            try:
                self._validator.close()
            except Exception as exc:
                errors.append(f"endpoint validator: {exc}")
        if errors:
            raise RuntimeError(
                f"{self.name} inference release failed: {'; '.join(errors)}"
            )


class ChatModelProvider:
    """The only provider for the chat services: an explicit
    ``INFERENCE_SERVICE_URLS`` entry, the e2e cluster, then Modal, through
    ``tests.utils.hermetic_llm``."""

    name = "llm"
    services = frozenset(CHAT_SERVICES)

    def resolve(self, spec: InferenceServiceSpec):
        return ensure_llm_endpoint(spec.model_id)

    def close(self) -> None:
        return None


class ModalEndpointProvider:
    name = "modal"

    def __init__(self, lifecycle=None) -> None:
        self._lifecycle = lifecycle
        self._warmed: set[str] = set()

    def resolve(self, spec: InferenceServiceSpec):
        if self._lifecycle is None:
            return None
        endpoint = self._lifecycle.warm((spec.name,))[0]
        self._warmed.add(spec.name)
        return endpoint

    def release_warmed_services(self) -> None:
        if self._lifecycle is not None and self._warmed:
            self._lifecycle.release(tuple(sorted(self._warmed)))
            self._warmed.clear()

    def close(self) -> None:
        self.release_warmed_services()


class InferenceSessionResolver:
    """Resolve each service once — endpoint or failure — and close every
    provider once."""

    def __init__(
        self,
        *,
        providers: Sequence[object],
        explicit_endpoints: Mapping[str, CandidateEndpoint] | None = None,
        explicit_discovery: Callable[
            [InferenceServiceSpec], Sequence[_DiscoveredClusterEndpoint]
        ] = lambda spec: (),
        modal_services: Iterable[str] = (),
    ) -> None:
        self._providers = tuple(providers)
        self._explicit = ExplicitEndpointProvider(
            explicit_endpoints or {}, discover=explicit_discovery
        )
        self._modal_services = frozenset(modal_services)
        self._lock = Lock()
        self._condition = Condition(self._lock)
        self._resolved: dict[str, ResolvedInferenceEndpoint] = {}
        self._failed: dict[str, tuple[Exception, TracebackType | None]] = {}
        self._inflight: dict[str, Future[ResolvedInferenceEndpoint]] = {}
        self._closed = False
        self._closing = False
        self._pending_close = list(reversed((*self._providers, self._explicit)))

    def resolve(self, service: str) -> ResolvedInferenceEndpoint:
        try:
            spec = get_inference_service_spec(service)
        except KeyError as exc:
            raise ProviderUnavailable(str(exc)) from exc
        with self._condition:
            if self._closed:
                raise RuntimeError("inference resolver is closed")
            cached = self._resolved.get(service)
            if cached is not None:
                return cached
            failure = self._failed.get(service)
            if failure is not None:
                error, traceback = failure
                raise error.with_traceback(traceback)
            future = self._inflight.get(service)
            owner = future is None
            if future is None:
                future = Future()
                self._inflight[service] = future
        if not owner:
            return future.result()
        try:
            endpoint = self._resolve_once(spec)
        except BaseException as exc:
            if isinstance(exc, Exception):
                with self._condition:
                    self._failed[service] = (exc, exc.__traceback__)
            future.set_exception(exc)
            raise
        else:
            with self._condition:
                if self._closed:
                    error = RuntimeError("inference resolver is closed")
                    future.set_exception(error)
                else:
                    error = None
                    self._resolved[service] = endpoint
                    future.set_result(endpoint)
            if error is not None:
                raise error
            return endpoint
        finally:
            with self._condition:
                self._inflight.pop(service, None)
                self._condition.notify_all()

    def _resolve_once(self, spec: InferenceServiceSpec):
        if self._explicit.has_service(spec.name):
            endpoint = self._explicit.resolve(spec)
            record(
                ModelResolution(
                    f"inference {spec.name}",
                    "resolved-remote",
                    endpoint.base_url,
                    ("explicit",),
                    "INFERENCE_SERVICE_URLS",
                )
            )
            return endpoint
        failures: list[str] = []
        # A service marked for Modal goes to the Modal provider alone. Otherwise
        # a provider that names the services it owns is the only one asked for
        # them, and is never asked for any other.
        modal = spec.name in self._modal_services
        owners = tuple(
            provider
            for provider in self._providers
            if not modal and spec.name in getattr(provider, "services", ())
        )
        providers = owners or tuple(
            provider
            for provider in self._providers
            if not hasattr(provider, "services")
            and (getattr(provider, "name", None) == "modal") == modal
        )
        provider_order = tuple(
            getattr(provider, "name", type(provider).__name__) for provider in providers
        )
        for provider in providers:
            try:
                endpoint = provider.resolve(spec)
            except ProviderUnavailable as exc:
                failures.append(str(exc))
                continue
            if endpoint is not None:
                record(
                    ModelResolution(
                        f"inference {spec.name}",
                        "resolved-remote",
                        endpoint.base_url,
                        provider_order,
                        endpoint.provider,
                    )
                )
                return endpoint
        refusal = RemoteServiceUnavailable(
            spec,
            provider_order,
            tuple(failures),
            modal=spec.name in self._modal_services,
        )
        record(
            ModelResolution(
                f"inference {spec.name}",
                "refused",
                None,
                provider_order,
                "; ".join(failures) or "no endpoint discovered",
            )
        )
        raise refusal

    def resolve_required(
        self,
        services: Iterable[str],
    ) -> Mapping[str, ResolvedInferenceEndpoint]:
        try:
            resolved = {service: self.resolve(service) for service in services}
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                exc.add_note(f"inference cleanup failed: {cleanup_error}")
            raise
        return MappingProxyType(resolved)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            while self._inflight:
                self._condition.wait()
            while self._closing:
                self._condition.wait()
            if not self._pending_close:
                return
            self._closing = True
            pending = tuple(self._pending_close)
        errors: list[str] = []
        failed: list[object] = []
        for provider in pending:
            try:
                provider.close()
            except Exception as exc:
                failed.append(provider)
                errors.append(
                    f"{getattr(provider, 'name', type(provider).__name__)}: {exc}"
                )
        with self._condition:
            self._pending_close = failed
            self._closing = False
            self._condition.notify_all()
        if errors:
            raise RuntimeError("; ".join(errors))


def explicit_endpoints_from_environment(
    required: Iterable[str],
    raw: str | None = None,
) -> Mapping[str, CandidateEndpoint]:
    """The endpoints ``INFERENCE_SERVICE_URLS`` names for ``required``; ``raw``
    stands in for the variable's current value."""
    if raw is None:
        raw = os.environ.get("INFERENCE_SERVICE_URLS")
    if raw is None:
        return MappingProxyType({})
    try:
        configured = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "INFERENCE_SERVICE_URLS must be a JSON object of service URLs"
        ) from exc
    if not isinstance(configured, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in configured.items()
    ):
        raise ValueError("INFERENCE_SERVICE_URLS must be a JSON object of service URLs")
    unknown = sorted(set(configured) - set(INFERENCE_SERVICE_SPECS))
    if unknown:
        raise ValueError(
            f"INFERENCE_SERVICE_URLS contains unknown services {unknown!r}"
        )
    token = os.environ.get("COGNIVERSE_INFERENCE_API_KEY")
    endpoints: dict[str, CandidateEndpoint] = {}
    for service in required:
        url = configured.get(service)
        if url is None:
            continue
        parsed = httpx.URL(url)
        provider = (
            "modal" if parsed.host and parsed.host.endswith(".modal.run") else "local"
        )
        if provider == "modal" and parsed.scheme != "https":
            raise EndpointAuthenticationError(
                f"{service}: explicit Modal endpoint requires HTTPS"
            )
        if provider == "modal" and not token:
            raise EndpointAuthenticationError(
                f"{service}: explicit Modal endpoint requires a configured API key"
            )
        endpoints[service] = CandidateEndpoint(
            provider=provider,
            base_url=url,
            credentials=EndpointCredentials(
                bearer_token=token or TEST_INFERENCE_API_KEY
            ),
            identity_evidence=EndpointIdentityEvidence.ENDPOINT,
        )
    return MappingProxyType(endpoints)


def collect_required_inference_services(items) -> frozenset[str]:
    required: set[str] = set()
    for item in items:
        item_required = set(getattr(item, _REQUIRED_SERVICES_ATTR, ()))
        for marker in item.iter_markers_with_node(name="requires_inference"):
            _, requirement = marker
            if len(requirement.args) != 1 or not isinstance(requirement.args[0], str):
                raise pytest.UsageError(
                    "requires_inference must name exactly one inference service"
                )
            item_required.add(requirement.args[0])
        modal_services: set[str] = set()
        for marker in item.iter_markers_with_node(name="requires_modal_inference"):
            _, requirement = marker
            if len(requirement.args) != 1 or not isinstance(requirement.args[0], str):
                raise pytest.UsageError(
                    "requires_modal_inference must name exactly one inference service"
                )
            modal_services.add(requirement.args[0])
            item_required.add(requirement.args[0])
        unknown = sorted(item_required - set(INFERENCE_SERVICE_SPECS))
        if unknown:
            raise pytest.UsageError(f"unknown inference service {unknown[0]!r}")
        for service in tuple(item_required):
            item_required.update(_SERVICE_DEPENDENCIES.get(service, ()))
        setattr(item, _REQUIRED_SERVICES_ATTR, frozenset(item_required))
        setattr(item, _MODAL_SERVICES_ATTR, frozenset(modal_services))
        required.update(item_required)
    return frozenset(required)


# INFERENCE_SERVICE_URLS as the run was started with it. While a test runs the
# variable holds what that test's own services were resolved to.
_STARTED_URLS_KEY = pytest.StashKey[str | None]()


def pytest_configure(config) -> None:
    config.stash[_STARTED_URLS_KEY] = os.environ.get("INFERENCE_SERVICE_URLS")
    config.addinivalue_line(
        "markers",
        "requires_inference(service): require one exact named inference service",
    )
    config.addinivalue_line(
        "markers",
        "requires_modal_inference(service): require one exact named Modal service",
    )


def pytest_collection_modifyitems(config, items) -> None:
    setattr(config, _REQUIRED_SERVICES_ATTR, collect_required_inference_services(items))


def _build_resolver(
    required: Iterable[str],
    *,
    modal_services: Iterable[str] = (),
    service_urls: str | None = None,
) -> InferenceSessionResolver:
    from cogniverse_cli.modal_inference_lifecycle import ModalInferenceLifecycle

    from tests.utils.vllm_sidecar import (
        _discover_dev_model_urls,
        _discover_e2e_model_urls,
    )

    required = frozenset(required)
    modal_services = frozenset(modal_services)
    unexpected_modal_services = sorted(modal_services - required)
    if unexpected_modal_services:
        raise ValueError(
            "Modal services must also be required inference services: "
            f"{unexpected_modal_services!r}"
        )
    token = os.environ.get("COGNIVERSE_INFERENCE_API_KEY")
    shared_credentials = EndpointCredentials(
        bearer_token=token or TEST_INFERENCE_API_KEY
    )
    lifecycle = (
        ModalInferenceLifecycle(credentials=EndpointCredentials(bearer_token=token))
        if token and modal_services
        else None
    )
    return InferenceSessionResolver(
        explicit_endpoints=explicit_endpoints_from_environment(required, service_urls),
        explicit_discovery=lambda spec: (
            *_discover_e2e_model_urls(spec.model_id),
            *_discover_dev_model_urls(spec.model_id),
        ),
        providers=(
            ChatModelProvider(),
            DiscoveredEndpointProvider(
                "e2e",
                lambda spec: _discover_e2e_model_urls(spec.model_id),
                credentials=shared_credentials,
            ),
            DiscoveredEndpointProvider(
                "dev",
                lambda spec: _discover_dev_model_urls(spec.model_id),
                credentials=shared_credentials,
            ),
            ModalEndpointProvider(lifecycle),
        ),
        modal_services=modal_services,
    )


class InferenceEndpointEnvironment:
    """Publish resolved endpoints as INFERENCE_SERVICE_URLS and
    COGNIVERSE_INFERENCE_API_KEY; ``restore`` reinstates the values captured
    at construction."""

    def __init__(self) -> None:
        self._original_urls = os.environ.get("INFERENCE_SERVICE_URLS")
        self._original_key = os.environ.get("COGNIVERSE_INFERENCE_API_KEY")

    def publish(self, endpoints: Mapping[str, ResolvedInferenceEndpoint]) -> None:
        authorizations = {
            endpoint.headers.get("Authorization") for endpoint in endpoints.values()
        }
        if len(authorizations) != 1:
            raise RuntimeError(
                "resolved inference endpoints must share one bearer credential"
            )
        authorization = authorizations.pop()
        if not isinstance(authorization, str) or not authorization.startswith(
            "Bearer "
        ):
            raise RuntimeError(
                "resolved inference endpoints require bearer authentication"
            )
        os.environ["INFERENCE_SERVICE_URLS"] = json.dumps(
            {service: endpoint.base_url for service, endpoint in endpoints.items()},
            separators=(",", ":"),
            sort_keys=True,
        )
        os.environ["COGNIVERSE_INFERENCE_API_KEY"] = authorization.removeprefix(
            "Bearer "
        )

    def restore(self) -> None:
        for name, original in (
            ("INFERENCE_SERVICE_URLS", self._original_urls),
            ("COGNIVERSE_INFERENCE_API_KEY", self._original_key),
        ):
            if original is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = original


@contextmanager
def publish_inference_endpoints(
    endpoints: Mapping[str, ResolvedInferenceEndpoint],
):
    environment = InferenceEndpointEnvironment()
    try:
        environment.publish(endpoints)
        yield endpoints
    finally:
        environment.restore()


class SessionInferenceEndpoints:
    """Endpoints for the services the session's items declared, resolved on
    first request. A service's outcome — endpoint or failure — is fixed for
    the session and reaches only the callers that ask for that service; each
    endpoint is published to the process environment as it resolves, and
    ``close`` releases every provider and restores the environment."""

    def __init__(
        self,
        required: Iterable[str],
        *,
        modal_services: Iterable[str] = (),
        environment: InferenceEndpointEnvironment,
        build_resolver: Callable[..., InferenceSessionResolver],
    ) -> None:
        self._required = frozenset(required)
        self._modal_services = frozenset(modal_services)
        self._environment = environment
        self._build_resolver = build_resolver
        self._lock = Lock()
        self._resolver: InferenceSessionResolver | None = None
        self._endpoints: dict[str, ResolvedInferenceEndpoint] = {}
        self._closed = False

    @property
    def required(self) -> frozenset[str]:
        return self._required

    def __getitem__(self, service: str) -> ResolvedInferenceEndpoint:
        if service not in self._required:
            raise KeyError(service)
        return self._resolve(service)

    def get(
        self,
        service: str,
        default: ResolvedInferenceEndpoint | None = None,
    ) -> ResolvedInferenceEndpoint | None:
        if service not in self._required:
            return default
        return self._resolve(service)

    def require(
        self,
        services: Iterable[str],
    ) -> Mapping[str, ResolvedInferenceEndpoint]:
        return MappingProxyType(
            {service: self[service] for service in sorted(services)}
        )

    def _resolve(self, service: str) -> ResolvedInferenceEndpoint:
        with self._lock:
            if self._closed:
                raise RuntimeError("session inference endpoints are closed")
            if self._resolver is None:
                self._resolver = self._build_resolver(
                    self._required,
                    modal_services=self._modal_services,
                )
            resolver = self._resolver
        endpoint = resolver.resolve(service)
        with self._lock:
            if service not in self._endpoints:
                published = {**self._endpoints, service: endpoint}
                self._environment.publish(published)
                self._endpoints = published
        return endpoint

    def close(self) -> None:
        with self._lock:
            self._closed = True
            resolver = self._resolver
        try:
            if resolver is not None:
                resolver.close()
        finally:
            self._environment.restore()


_SESSION_ENDPOINTS_KEY = pytest.StashKey[SessionInferenceEndpoints]()


def _session_endpoints(session) -> SessionInferenceEndpoints:
    endpoints = session.stash.get(_SESSION_ENDPOINTS_KEY, None)
    if endpoints is None:
        endpoints = SessionInferenceEndpoints(
            frozenset(
                service
                for item in session.items
                for service in getattr(item, _REQUIRED_SERVICES_ATTR, ())
            ),
            modal_services=frozenset(
                service
                for item in session.items
                for service in getattr(item, _MODAL_SERVICES_ATTR, ())
            ),
            environment=InferenceEndpointEnvironment(),
            build_resolver=_build_resolver,
        )
        session.stash[_SESSION_ENDPOINTS_KEY] = endpoints
    return endpoints


_ITEM_ENVIRONMENT_KEY = pytest.StashKey[InferenceEndpointEnvironment]()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item) -> None:
    """Resolve the item's declared services before any of its fixtures run,
    so a module- or class-scoped fixture never builds infrastructure for a
    test whose service is unavailable, and publish exactly those endpoints
    for the item. The environment the item started with is restored after its
    teardown, so one test's endpoints never reach a later test."""
    environment = InferenceEndpointEnvironment()
    item.stash[_ITEM_ENVIRONMENT_KEY] = environment
    endpoints = _session_endpoints(item.session).require(
        getattr(item, _REQUIRED_SERVICES_ATTR, ())
    )
    if endpoints:
        environment.publish(endpoints)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    try:
        return (yield)
    finally:
        environment = item.stash.get(_ITEM_ENVIRONMENT_KEY, None)
        if environment is not None:
            environment.restore()


def pytest_sessionfinish(session) -> None:
    endpoints = session.stash.get(_SESSION_ENDPOINTS_KEY, None)
    if endpoints is not None:
        endpoints.close()


@pytest.fixture(scope="session")
def requested_inference_services(request):
    return _session_endpoints(request.session)


@pytest.fixture
def inference_endpoints(request, requested_inference_services):
    """The endpoints this test declared with ``requires_inference``."""
    return requested_inference_services.require(
        getattr(request.node, _REQUIRED_SERVICES_ATTR, ())
    )


@pytest.fixture(scope="session")
def resolved_inference_endpoints(requested_inference_services):
    return requested_inference_services


@pytest.fixture(scope="session")
def remote_inference(pytestconfig):
    """Resolve any named inference service to its remote endpoint, once per
    session: an explicit ``INFERENCE_SERVICE_URLS`` entry, else the
    ``cogniverse-e2e`` cluster, else the development cluster. A service no
    remote provider serves raises ``RemoteServiceUnavailable``."""
    resolver = _build_resolver(
        frozenset(INFERENCE_SERVICE_SPECS),
        service_urls=pytestconfig.stash[_STARTED_URLS_KEY] or "{}",
    )
    try:
        yield resolver
    finally:
        resolver.close()
