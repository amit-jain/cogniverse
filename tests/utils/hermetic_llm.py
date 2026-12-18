"""Exact chat LLMs for integration tests, served by the e2e cluster.

``ensure_llm()`` resolves a role's model (``MODEL``, the primary student, or
``TEACHER_MODEL``) to the service that serves it, in order: an explicit
``INFERENCE_SERVICE_URLS`` entry for that service; the ``cogniverse-e2e``
cluster's host port for the service (the chart's nodePort through
``E2E_HOST_PORTS``); the service's Modal deployment, read through the repo's
Modal lifecycle, only when the cluster answers nothing at that port. An
endpoint is accepted only when its model list names the exact model and its
revision is the pinned one, reported by the endpoint or by the cluster
workload that publishes it. No model is ever started on this host: no source,
or a wrong model, raises a typed ``LlmUnavailableError`` naming the endpoint
and the remedy. Each model resolves once per process; every decision is
recorded for the terminal summary. ``activate_llms()`` then writes the
selected roles into the session config.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from typing import Callable

import httpx
import yaml
from cogniverse_cli.inference_endpoints import (
    CandidateEndpoint,
    EndpointCredentials,
    EndpointIdentityEvidence,
    EndpointResolutionError,
    EndpointUnavailableError,
    ResolvedInferenceEndpoint,
    resolve_endpoint,
)

from cogniverse_foundation.config.inference_auth import is_modal_inference_url
from cogniverse_foundation.config.inference_service import parse_inference_service_urls
from cogniverse_foundation.inference_specs import (
    INFERENCE_SERVICE_SPECS,
    InferenceServiceSpec,
)
from tests.e2e.cluster import E2E_CLUSTER_NAME, E2E_HOST_PORTS
from tests.utils.model_resolution import ModelResolution, record
from tests.utils.vllm_sidecar import (
    ModelEndpointDiscoveryError,
    _discover_e2e_model_urls,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = REPO_ROOT / "configs" / "config.json"
CHART_VALUES = REPO_ROOT / "charts" / "cogniverse" / "values.yaml"
CHAT_SERVICES = ("vllm_llm_student", "vllm_llm_teacher")
CLUSTER_VALUES = REPO_ROOT / "charts" / "cogniverse" / "values.rocm.yaml"
CLUSTER_SOURCE = f"{E2E_CLUSTER_NAME} cluster"
# Bearer sent to endpoints that do not authenticate (the clusters' services).
TEST_INFERENCE_API_KEY = "cogniverse-test-inference"
LOCAL_IDENTITY_TIMEOUT_S = 30.0


def served_context_window(service: str) -> int:
    """The ``--max-model-len`` the e2e cluster serves a chat service with."""
    args = yaml.safe_load(CLUSTER_VALUES.read_text())["inference"][service]["extraArgs"]
    return int(args[args.index("--max-model-len") + 1])


def _role_model(role: str) -> str:
    """Return the exact model the shipped config serves for ``role``."""
    model = json.loads(SOURCE_CONFIG.read_text())["llm_config"][role]["model"]
    return model[len("openai/") :] if model.startswith("openai/") else model


MODEL = _role_model("primary")
TEACHER_MODEL = _role_model("teacher")
HERMETIC_CONFIG_DIR = REPO_ROOT / "outputs" / ".hermetic"


class LlmUnavailableError(RuntimeError):
    """No remote endpoint serves the requested chat model exactly."""

    def __init__(self, service: str, model: str, detail: str, remedy: str) -> None:
        self.service = service
        self.model = model
        self.detail = detail
        super().__init__(
            f"{service} ({model}): {detail}. Tests never start a model on this "
            f"host; {remedy}."
        )


class LlmNotServedError(LlmUnavailableError):
    """Neither the e2e cluster nor Modal serves the service."""


class LlmEndpointMismatchError(LlmUnavailableError):
    """An endpoint answered but did not serve the exact model and revision."""


def service_for_model(model: str) -> InferenceServiceSpec:
    """The chat service whose spec serves ``model`` exactly."""
    for service in CHAT_SERVICES:
        spec = INFERENCE_SERVICE_SPECS[service]
        if spec.model_id == model:
            return spec
    raise ValueError(
        f"No chat inference service serves {model!r}; served models: "
        f"{sorted(INFERENCE_SERVICE_SPECS[s].model_id for s in CHAT_SERVICES)}"
    )


def _deploy_remedy(service: str) -> str:
    return (
        f"deploy it with `uv run cogniverse inference modal deploy {service}` "
        f"(check with `uv run cogniverse inference modal status {service}`)"
    )


def _cluster_remedy(service: str, *, values_path: Path = CHART_VALUES) -> str:
    chart = yaml.safe_load(values_path.read_text())["inference"][service]
    if chart.get("enabled") and chart.get("replicaCount") == 0:
        return (
            f"inference.{service} runs on demand at replicaCount 0 on the "
            f"{E2E_CLUSTER_NAME} cluster: mark the test requires_teacher_model "
            "(or consume a teacher_lm fixture) and the session brings it up "
            "through tests/utils/teacher_lease.py, which runs the deployed "
            "cogniverse-optimization-runner WorkflowTemplate's "
            "make-room-for-teacher steps and restores serving when the session "
            "ends"
        )
    return (
        f"enable inference.{service}.enabled with replicaCount >= 1 on the "
        f"{E2E_CLUSTER_NAME} cluster"
    )


def _cluster_mismatch_remedy(service: str) -> str:
    return (
        f"redeploy inference.{service} on the {E2E_CLUSTER_NAME} cluster with "
        "the model and revision charts/cogniverse/values.yaml pins"
    )


def cluster_base_url(
    spec: InferenceServiceSpec, *, values_path: Path = CHART_VALUES
) -> str:
    """The host URL the e2e cluster publishes the service's chart nodePort at."""
    values = yaml.safe_load(values_path.read_text())
    node_port = values["inference"][spec.name]["service"]["nodePort"]
    hosts = [host for host, node in E2E_HOST_PORTS.items() if node == node_port]
    if len(hosts) != 1:
        raise LookupError(
            f"{spec.name}: chart nodePort {node_port} has no host port in "
            "tests/e2e/cluster.py E2E_HOST_PORTS"
        )
    return f"http://127.0.0.1:{hosts[0]}"


def _deployed_revision(spec: InferenceServiceSpec, base_url: str) -> str | None:
    """The ``--revision`` of the e2e cluster workload publishing ``base_url``.

    vLLM's model list carries no revision, so a cluster endpoint's revision is
    the one its workload was rendered with.
    """
    for discovered in _discover_e2e_model_urls(spec.model_id):
        if discovered.base_url == base_url and discovered.model_revision:
            return discovered.model_revision
    return None


def _modal_web_url(spec: InferenceServiceSpec, credentials: EndpointCredentials):
    from cogniverse_cli.modal_inference_lifecycle import ModalInferenceLifecycle

    with ModalInferenceLifecycle(credentials=credentials) as lifecycle:
        return lifecycle.status((spec.name,))[0].web_url


def _modal_http_client(spec: InferenceServiceSpec) -> httpx.Client:
    # A scaled-to-zero Modal app answers its first request after booting, so
    # the identity request gets the deployment's own cold-start budget.
    return httpx.Client(timeout=spec.boot_deadline_seconds)


def _local_http_client(spec: InferenceServiceSpec) -> httpx.Client:
    return httpx.Client(timeout=LOCAL_IDENTITY_TIMEOUT_S)


class _NothingListening(Exception):
    """The endpoint accepted no request: nothing serves at that address."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class LlmResolver:
    """Resolve each chat model once per process; concurrent callers share it."""

    def __init__(
        self,
        *,
        modal_web_url: Callable[
            [InferenceServiceSpec, EndpointCredentials], str
        ] = _modal_web_url,
        modal_http_client: Callable[
            [InferenceServiceSpec], httpx.Client
        ] = _modal_http_client,
        local_http_client: Callable[
            [InferenceServiceSpec], httpx.Client
        ] = _local_http_client,
        cluster_base_url: Callable[[InferenceServiceSpec], str] = cluster_base_url,
        deployed_revision: Callable[
            [InferenceServiceSpec, str], str | None
        ] = _deployed_revision,
    ) -> None:
        self._modal_web_url = modal_web_url
        self._modal_http_client = modal_http_client
        self._local_http_client = local_http_client
        self._cluster_base_url = cluster_base_url
        self._deployed_revision = deployed_revision
        self._lock = threading.Lock()
        self._outcomes: dict[str, Future[ResolvedInferenceEndpoint]] = {}

    def resolve(self, model: str) -> ResolvedInferenceEndpoint:
        spec = service_for_model(model)
        with self._lock:
            future = self._outcomes.get(model)
            owner = future is None
            if owner:
                future = Future()
                self._outcomes[model] = future
        if owner:
            try:
                future.set_result(self._resolve_once(spec))
            except BaseException as exc:
                future.set_exception(exc)
        return future.result()

    def _resolve_once(self, spec: InferenceServiceSpec) -> ResolvedInferenceEndpoint:
        subject = f"LM {spec.model_id}"
        # Credentials redact their key in repr, so a traceback that prints
        # frame arguments and locals never shows it.
        key = EndpointCredentials(
            bearer_token=os.environ.get("COGNIVERSE_INFERENCE_API_KEY")
        )
        explicit = (
            parse_inference_service_urls(os.environ.get("INFERENCE_SERVICE_URLS")) or {}
        ).get(spec.name)
        sources: list[str] = []
        try:
            if explicit is not None:
                sources.append("INFERENCE_SERVICE_URLS")
                endpoint = self._verify(
                    spec,
                    "INFERENCE_SERVICE_URLS",
                    explicit,
                    key,
                    _deploy_remedy(spec.name)
                    if is_modal_inference_url(explicit)
                    else _cluster_mismatch_remedy(spec.name),
                )
            else:
                endpoint = self._resolve_served(spec, key, sources)
        except LlmUnavailableError as exc:
            record(
                ModelResolution(subject, "refused", None, tuple(sources), exc.detail)
            )
            raise
        record(
            ModelResolution(
                subject, "resolved-remote", endpoint.base_url, tuple(sources)
            )
        )
        return endpoint

    def _resolve_served(
        self,
        spec: InferenceServiceSpec,
        key: EndpointCredentials,
        sources: list[str],
    ) -> ResolvedInferenceEndpoint:
        """The cluster's endpoint, else Modal's; ``sources`` records each tried."""
        cluster_url = self._cluster_base_url(spec)
        sources.append(CLUSTER_SOURCE)
        try:
            endpoint = self._verify(
                spec,
                CLUSTER_SOURCE,
                cluster_url,
                key,
                _cluster_mismatch_remedy(spec.name),
                absent_ok=True,
            )
        except _NothingListening as absent:
            cluster_detail = (
                f"{CLUSTER_SOURCE} serves nothing at {cluster_url} ({absent.reason})"
            )
        else:
            return endpoint

        modal_source = f"modal {spec.modal_app}"
        sources.append(modal_source)
        if not key.bearer_token:
            raise LlmNotServedError(
                spec.name,
                spec.model_id,
                f"{cluster_detail}; COGNIVERSE_INFERENCE_API_KEY is not set, so "
                "no Modal endpoint can be authenticated",
                _cluster_remedy(spec.name),
            )
        try:
            modal_url = self._modal_web_url(spec, key)
        except Exception as exc:
            raise LlmNotServedError(
                spec.name,
                spec.model_id,
                f"{cluster_detail}; Modal names no endpoint for {spec.modal_app}: "
                f"{exc}",
                _cluster_remedy(spec.name),
            ) from exc
        return self._verify(
            spec, modal_source, modal_url, key, _deploy_remedy(spec.name)
        )

    def _verify(
        self,
        spec: InferenceServiceSpec,
        source: str,
        base_url: str,
        key: EndpointCredentials,
        remedy: str,
        *,
        absent_ok: bool = False,
    ) -> ResolvedInferenceEndpoint:
        """Verify one endpoint serves ``spec`` exactly, or raise naming it.

        With ``absent_ok`` an address nothing answers at raises
        ``_NothingListening`` so the caller can try the next source.
        """
        try:
            modal = is_modal_inference_url(base_url)
            candidate = CandidateEndpoint(
                provider="modal" if modal else "local",
                base_url=base_url,
                credentials=key
                if modal or key.bearer_token
                else EndpointCredentials(bearer_token=TEST_INFERENCE_API_KEY),
                identity_evidence=EndpointIdentityEvidence.ENDPOINT,
            )
            if not modal:
                revision = self._deployed_revision(spec, candidate.base_url)
                if revision is not None:
                    candidate = replace(
                        candidate,
                        identity_evidence=EndpointIdentityEvidence.DEPLOYMENT,
                        model_revision=revision,
                    )
            http_client = self._modal_http_client if modal else self._local_http_client
            with http_client(spec) as client:
                return resolve_endpoint(spec, explicit=candidate, client=client)
        except EndpointUnavailableError as exc:
            if absent_ok:
                raise _NothingListening("refused a connection") from exc
            failure = exc
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            if absent_ok:
                raise _NothingListening(
                    "closed the connection without a response"
                ) from exc
            failure = exc
        except (
            EndpointResolutionError,
            ModelEndpointDiscoveryError,
            ValueError,
            httpx.HTTPError,
        ) as exc:
            failure = exc
        raise LlmEndpointMismatchError(
            spec.name,
            spec.model_id,
            f"{source} endpoint {base_url} does not serve it exactly: "
            f"{type(failure).__name__}: {failure}",
            remedy,
        ) from failure


_RESOLVER = LlmResolver()


def ensure_llm_endpoint(model: str = MODEL) -> ResolvedInferenceEndpoint:
    """The verified remote endpoint serving ``model`` exactly."""
    return _RESOLVER.resolve(model)


def ensure_llm(model: str = MODEL) -> str:
    """The OpenAI base URL (``…/v1``) of the endpoint serving ``model``."""
    return f"{ensure_llm_endpoint(model).base_url}/v1"


def _write_session_config(
    primary_api_base: str,
    teacher_api_base: str | None,
    *,
    source_config: Path = SOURCE_CONFIG,
) -> Path:
    config = json.loads(source_config.read_text())
    llm = config.setdefault("llm_config", {})
    primary = llm.setdefault("primary", {})
    primary["model"] = f"openai/{MODEL}"
    primary["api_base"] = primary_api_base
    # LLMConfig.from_dict requires a teacher entry, so config load must
    # succeed even in primary-only sessions. Point an unprovisioned teacher
    # at the dead sentinel port (nothing ever listens there — see the
    # BACKEND_PORT fixture in tests/conftest.py) so any teacher call outside
    # a requires_teacher_model test fails at connect.
    teacher = llm.setdefault("teacher", {})
    teacher["model"] = f"openai/{TEACHER_MODEL}"
    teacher["api_base"] = teacher_api_base or "http://127.0.0.1:29071/v1"
    HERMETIC_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = HERMETIC_CONFIG_DIR / f"config-{os.getpid()}.json"
    pending = config_path.with_name(f".{config_path.name}.{threading.get_ident()}.tmp")
    try:
        pending.write_text(json.dumps(config, indent=2))
        os.replace(pending, config_path)
    finally:
        pending.unlink(missing_ok=True)
    return config_path


def _server_base(url: str) -> str:
    base = url.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def activate_llms(
    primary_api_base: str,
    teacher_api_base: str | None = None,
    *,
    source_config: Path = SOURCE_CONFIG,
) -> Path:
    """Publish the verified exact LM roles selected for this process."""
    primary_api_base = f"{_server_base(primary_api_base)}/v1"
    if teacher_api_base is not None:
        teacher_api_base = f"{_server_base(teacher_api_base)}/v1"
    config_path = _write_session_config(
        primary_api_base,
        teacher_api_base,
        source_config=source_config,
    )
    os.environ["COGNIVERSE_CONFIG"] = str(config_path)
    os.environ["TEST_LLM_API_BASE"] = primary_api_base
    os.environ["TEST_LLM_MODEL"] = MODEL
    os.environ.setdefault("OPENAI_API_KEY", "not-required")
    return config_path
