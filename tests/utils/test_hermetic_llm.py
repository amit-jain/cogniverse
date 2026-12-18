"""How ``ensure_llm`` resolves a chat model: an explicit URL, the e2e cluster,
then Modal; never a model started on this host."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import yaml
from cogniverse_cli.modal_inference_lifecycle import ModalLifecycleError

from cogniverse_foundation.inference_specs import get_inference_service_spec
from tests.e2e.cluster import E2E_HOST_PORTS
from tests.utils import hermetic_llm
from tests.utils.hermetic_llm import (
    CLUSTER_SOURCE,
    MODEL,
    TEACHER_MODEL,
    TEST_INFERENCE_API_KEY,
    LlmEndpointMismatchError,
    LlmNotServedError,
    LlmResolver,
)
from tests.utils.model_resolution import ModelResolution, resolution_counts

STUDENT = get_inference_service_spec("vllm_llm_student")
TEACHER = get_inference_service_spec("vllm_llm_teacher")
API_KEY = "modal-inference-secret"
MODAL_URL = "https://amit--cogniverse-vllm-llm-student-inference.modal.run"
REMEDY = (
    "Tests never start a model on this host; deploy it with "
    "`uv run cogniverse inference modal deploy vllm_llm_student` (check with "
    "`uv run cogniverse inference modal status vllm_llm_student`)."
)
CLUSTER_REMEDY = (
    "Tests never start a model on this host; enable "
    "inference.vllm_llm_student.enabled with replicaCount >= 1 on the "
    "cogniverse-e2e cluster."
)


def _model_list(model_id: str, revision: str | None) -> dict:
    row = {"id": model_id, "object": "model", "owned_by": "cogniverse"}
    if revision is not None:
        row["revision"] = revision
    return {"object": "list", "data": [row]}


class _ModalServing:
    """The Modal deployment boundary: the web URL lookup and the HTTP app."""

    def __init__(
        self,
        model_id: str = STUDENT.model_id,
        revision: str | None = STUDENT.model_revision,
        *,
        lookup_error: Exception | None = None,
    ) -> None:
        self.payload = _model_list(model_id, revision)
        self.lookup_error = lookup_error
        self.lookups: list[str] = []
        self.requests: list[tuple[str, str | None]] = []
        self.clients: list[float | None] = []
        self._lock = threading.Lock()

    def web_url(self, spec, credentials) -> str:
        with self._lock:
            self.lookups.append(spec.modal_app)
        if self.lookup_error is not None:
            raise self.lookup_error
        return MODAL_URL

    def client(self, spec) -> httpx.Client:
        def answer(request: httpx.Request) -> httpx.Response:
            with self._lock:
                self.requests.append(
                    (str(request.url), request.headers.get("Authorization"))
                )
            return httpx.Response(200, json=self.payload)

        self.clients.append(spec.boot_deadline_seconds)
        return httpx.Client(
            transport=httpx.MockTransport(answer),
            timeout=spec.boot_deadline_seconds,
        )

    def resolver(self, cluster_url: str | None = None, **kwargs) -> LlmResolver:
        """Modal behind a cluster that serves nothing, unless ``cluster_url``."""
        dead = cluster_url or _dead_url()
        return LlmResolver(
            modal_web_url=self.web_url,
            modal_http_client=self.client,
            cluster_base_url=lambda spec: dead,
            deployed_revision=kwargs.pop("deployed_revision", _no_workload),
            **kwargs,
        )


def _no_workload(spec, base_url) -> None:
    return None


def _decisions_for(model: str) -> list[ModelResolution]:
    """This process's recorded decisions for ``model``, latest last."""
    return [
        decision
        for decision, _ in resolution_counts()
        if decision.subject == f"LM {model}"
    ]


def _deployed_at(url: str, revision: str):
    """The cluster workload publishing ``url`` was rendered with ``revision``."""

    def deployed(spec, base_url):
        return revision if base_url == url else None

    return deployed


def _dead_url() -> str:
    """A loopback port nothing listens on: connections are refused."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@contextmanager
def _identity_server(model_id: str, revision: str | None, *, behaviour="serve"):
    """A real local OpenAI model-list endpoint.

    ``serve`` answers the model list (vLLM's carries no revision when
    ``revision`` is None), ``close`` accepts and drops the connection without
    a response (the k3d load balancer in front of a Service with no ready
    pod), and ``hang`` never answers.
    """
    body = json.dumps(_model_list(model_id, revision)).encode()
    seen: list[tuple[str, str | None]] = []
    seen_lock = threading.Lock()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            with seen_lock:
                seen.append((self.path, self.headers.get("Authorization")))
            if behaviour == "close":
                self.close_connection = True
                return
            if behaviour == "hang":
                release.wait(timeout=30)
                return
            self.send_response(200 if self.path == "/v1/models" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def modal_env(monkeypatch):
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)


class TestRoleModelsDeriveFromShippedConfig:
    """The LM roles the tests resolve are whatever configs/config.json serves."""

    @staticmethod
    def _shipped(role: str) -> str:
        model = json.loads(hermetic_llm.SOURCE_CONFIG.read_text())["llm_config"][role][
            "model"
        ]
        return model[len("openai/") :] if model.startswith("openai/") else model

    def test_primary_role_model_is_not_restated(self) -> None:
        assert MODEL == self._shipped("primary")

    def test_teacher_role_model_is_not_restated(self) -> None:
        assert TEACHER_MODEL == self._shipped("teacher")

    def test_each_role_maps_to_its_chat_service(self) -> None:
        assert hermetic_llm.service_for_model(MODEL) == STUDENT
        assert hermetic_llm.service_for_model(TEACHER_MODEL) == TEACHER

    def test_a_model_no_chat_service_serves_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"No chat inference service serves 'x/y'"):
            hermetic_llm.service_for_model("x/y")


class TestModalResolution:
    def test_the_modal_deployment_serving_the_exact_model_is_returned(
        self, modal_env
    ) -> None:
        modal = _ModalServing()

        endpoint = modal.resolver().resolve(MODEL)

        assert (
            endpoint.service,
            endpoint.provider,
            endpoint.base_url,
            dict(endpoint.headers),
            endpoint.model_id,
            endpoint.model_revision,
        ) == (
            "vllm_llm_student",
            "modal",
            MODAL_URL,
            {"Authorization": f"Bearer {API_KEY}"},
            STUDENT.model_id,
            STUDENT.model_revision,
        )
        assert modal.lookups == ["cogniverse-vllm-llm-student"]
        assert modal.requests == [(f"{MODAL_URL}/v1/models", f"Bearer {API_KEY}")]
        # The identity request gets the deployment's cold-start budget.
        assert modal.clients == [STUDENT.boot_deadline_seconds]

    def test_the_teacher_role_resolves_its_own_deployment(self, modal_env) -> None:
        modal = _ModalServing(TEACHER.model_id, TEACHER.model_revision)

        endpoint = modal.resolver().resolve(TEACHER_MODEL)

        assert (endpoint.service, endpoint.model_id) == (
            "vllm_llm_teacher",
            TEACHER.model_id,
        )
        assert modal.lookups == ["cogniverse-vllm-llm-teacher"]

    def test_a_deployment_serving_another_model_is_refused(self, modal_env) -> None:
        modal = _ModalServing(TEACHER.model_id, TEACHER.model_revision)

        with pytest.raises(LlmEndpointMismatchError) as caught:
            modal.resolver().resolve(MODEL)

        assert str(caught.value) == (
            f"vllm_llm_student ({MODEL}): modal cogniverse-vllm-llm-student "
            f"endpoint {MODAL_URL} does not serve it exactly: ModelIdentityError: "
            f"vllm_llm_student: expected model {MODEL!r}, got {TEACHER.model_id!r}. "
            + REMEDY
        )

    def test_a_deployment_serving_another_revision_is_refused(self, modal_env) -> None:
        modal = _ModalServing(STUDENT.model_id, "0" * 40)

        with pytest.raises(LlmEndpointMismatchError) as caught:
            modal.resolver().resolve(MODEL)

        assert caught.value.detail == (
            f"modal cogniverse-vllm-llm-student endpoint {MODAL_URL} does not "
            "serve it exactly: ModelIdentityError: vllm_llm_student: expected "
            f"revision {STUDENT.model_revision!r}, got {'0' * 40!r}"
        )

    def test_a_model_neither_source_serves_raises_naming_both(self, modal_env) -> None:
        modal = _ModalServing(
            lookup_error=ModalLifecycleError(
                "vllm_llm_student: failed to read Modal endpoint: App "
                "'cogniverse-vllm-llm-student' not found in environment 'main'."
            )
        )
        dead = _dead_url()

        with pytest.raises(LlmNotServedError) as caught:
            modal.resolver(dead).resolve(MODEL)

        assert str(caught.value) == (
            f"vllm_llm_student ({MODEL}): cogniverse-e2e cluster serves nothing "
            f"at {dead} (refused a connection); Modal names no endpoint for "
            "cogniverse-vllm-llm-student: vllm_llm_student: failed to read Modal "
            "endpoint: App 'cogniverse-vllm-llm-student' not found in environment "
            "'main'.. " + CLUSTER_REMEDY
        )
        assert (caught.value.service, caught.value.model) == (
            "vllm_llm_student",
            MODEL,
        )
        assert modal.clients == []
        assert _decisions_for(MODEL)[-1] == ModelResolution(
            f"LM {MODEL}",
            "refused",
            None,
            (CLUSTER_SOURCE, "modal cogniverse-vllm-llm-student"),
            caught.value.detail,
        )

    def test_a_missing_inference_key_skips_modal_after_the_cluster(
        self, monkeypatch
    ) -> None:
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
        monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
        modal = _ModalServing()
        dead = _dead_url()

        with pytest.raises(LlmNotServedError) as caught:
            modal.resolver(dead).resolve(MODEL)

        assert str(caught.value) == (
            f"vllm_llm_student ({MODEL}): cogniverse-e2e cluster serves nothing "
            f"at {dead} (refused a connection); COGNIVERSE_INFERENCE_API_KEY is "
            "not set, so no Modal endpoint can be authenticated. " + CLUSTER_REMEDY
        )
        assert modal.lookups == []

    def test_an_unserved_on_demand_teacher_names_the_session_lease(
        self, monkeypatch
    ) -> None:
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
        monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
        modal = _ModalServing(TEACHER.model_id, TEACHER.model_revision)
        dead = _dead_url()

        with pytest.raises(LlmNotServedError) as caught:
            modal.resolver(dead).resolve(TEACHER_MODEL)

        assert str(caught.value) == (
            f"vllm_llm_teacher ({TEACHER_MODEL}): cogniverse-e2e cluster serves "
            f"nothing at {dead} (refused a connection); "
            "COGNIVERSE_INFERENCE_API_KEY is not set, so no Modal endpoint can "
            "be authenticated. Tests never start a model on this host; "
            "inference.vllm_llm_teacher runs on demand at replicaCount 0 on the "
            "cogniverse-e2e cluster: mark the test requires_teacher_model (or "
            "consume a teacher_lm fixture) and the session brings it up through "
            "tests/utils/teacher_lease.py, which runs the deployed "
            "cogniverse-optimization-runner WorkflowTemplate's "
            "make-room-for-teacher steps and restores serving when the session "
            "ends."
        )

    def test_the_on_demand_remedy_follows_the_charts_replica_count(
        self, tmp_path
    ) -> None:
        values = yaml.safe_load(hermetic_llm.CHART_VALUES.read_text())
        values["inference"]["vllm_llm_teacher"]["replicaCount"] = 1
        always_on = tmp_path / "values.yaml"
        always_on.write_text(yaml.safe_dump(values))

        assert hermetic_llm._cluster_remedy(
            "vllm_llm_teacher", values_path=always_on
        ) == (
            "enable inference.vllm_llm_teacher.enabled with replicaCount >= 1 on "
            "the cogniverse-e2e cluster"
        )


class TestClusterResolution:
    """The e2e cluster's host port for the service, before Modal."""

    def test_the_cluster_serving_the_exact_model_is_used_before_modal(
        self, modal_env
    ) -> None:
        modal = _ModalServing()
        with _identity_server(STUDENT.model_id, None) as (url, seen):
            endpoint = modal.resolver(
                url, deployed_revision=_deployed_at(url, STUDENT.model_revision)
            ).resolve(MODEL)

        assert (
            endpoint.service,
            endpoint.provider,
            endpoint.base_url,
            dict(endpoint.headers),
            endpoint.model_id,
            endpoint.model_revision,
        ) == (
            "vllm_llm_student",
            "local",
            url,
            {"Authorization": f"Bearer {API_KEY}"},
            STUDENT.model_id,
            STUDENT.model_revision,
        )
        assert seen == [("/v1/models", f"Bearer {API_KEY}")]
        assert modal.lookups == []
        assert modal.clients == []
        assert _decisions_for(MODEL)[-1] == ModelResolution(
            f"LM {MODEL}", "resolved-remote", url, (CLUSTER_SOURCE,)
        )

    def test_the_cluster_needs_no_inference_key(self, monkeypatch) -> None:
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
        monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
        modal = _ModalServing()
        with _identity_server(STUDENT.model_id, None) as (url, seen):
            endpoint = modal.resolver(
                url, deployed_revision=_deployed_at(url, STUDENT.model_revision)
            ).resolve(MODEL)

        assert (endpoint.base_url, dict(endpoint.headers)) == (
            url,
            {"Authorization": f"Bearer {TEST_INFERENCE_API_KEY}"},
        )
        assert seen == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]
        assert modal.lookups == []

    def test_a_cluster_serving_another_model_is_refused_without_modal(
        self, modal_env
    ) -> None:
        modal = _ModalServing()
        with _identity_server(TEACHER.model_id, None) as (url, _):
            with pytest.raises(LlmEndpointMismatchError) as caught:
                modal.resolver(
                    url, deployed_revision=_deployed_at(url, STUDENT.model_revision)
                ).resolve(MODEL)

        assert str(caught.value) == (
            f"vllm_llm_student ({MODEL}): cogniverse-e2e cluster endpoint {url} "
            "does not serve it exactly: ModelIdentityError: vllm_llm_student: "
            f"expected model {MODEL!r}, got {TEACHER.model_id!r}. Tests never "
            "start a model on this host; redeploy inference.vllm_llm_student on "
            "the cogniverse-e2e cluster with the model and revision "
            "charts/cogniverse/values.yaml pins."
        )
        assert modal.lookups == []
        assert _decisions_for(MODEL)[-1] == ModelResolution(
            f"LM {MODEL}", "refused", None, (CLUSTER_SOURCE,), caught.value.detail
        )

    def test_a_cluster_deployment_at_another_revision_is_refused(
        self, modal_env
    ) -> None:
        modal = _ModalServing()
        with _identity_server(STUDENT.model_id, None) as (url, seen):
            with pytest.raises(LlmEndpointMismatchError) as caught:
                modal.resolver(
                    url, deployed_revision=_deployed_at(url, "0" * 40)
                ).resolve(MODEL)

        assert caught.value.detail == (
            f"cogniverse-e2e cluster endpoint {url} does not serve it exactly: "
            "ModelIdentityError: vllm_llm_student: deployment revision "
            f"{'0' * 40!r} does not match expected {STUDENT.model_revision!r}"
        )
        assert seen == []
        assert modal.lookups == []

    def test_a_revisionless_endpoint_no_workload_publishes_is_refused(
        self, modal_env
    ) -> None:
        modal = _ModalServing()
        with _identity_server(STUDENT.model_id, None) as (url, _):
            with pytest.raises(LlmEndpointMismatchError) as caught:
                modal.resolver(url).resolve(MODEL)

        assert caught.value.detail == (
            f"cogniverse-e2e cluster endpoint {url} does not serve it exactly: "
            "ModelIdentityError: vllm_llm_student: expected revision "
            f"{STUDENT.model_revision!r}, got None"
        )
        assert modal.lookups == []

    def test_a_dead_cluster_port_falls_through_to_modal(self, modal_env) -> None:
        modal = _ModalServing()

        endpoint = modal.resolver(_dead_url()).resolve(MODEL)

        assert (endpoint.provider, endpoint.base_url) == ("modal", MODAL_URL)
        assert modal.lookups == ["cogniverse-vllm-llm-student"]
        assert modal.requests == [(f"{MODAL_URL}/v1/models", f"Bearer {API_KEY}")]

    def test_a_service_with_no_ready_pod_falls_through_to_modal(
        self, modal_env
    ) -> None:
        modal = _ModalServing()
        with _identity_server(STUDENT.model_id, None, behaviour="close") as (
            url,
            seen,
        ):
            endpoint = modal.resolver(url).resolve(MODEL)

        assert endpoint.base_url == MODAL_URL
        assert seen == [("/v1/models", f"Bearer {API_KEY}")]
        assert modal.lookups == ["cogniverse-vllm-llm-student"]

    def test_a_hung_cluster_endpoint_raises_instead_of_falling_through(
        self, modal_env
    ) -> None:
        modal = _ModalServing()
        with _identity_server(STUDENT.model_id, None, behaviour="hang") as (url, _):
            with pytest.raises(LlmEndpointMismatchError) as caught:
                modal.resolver(
                    url,
                    local_http_client=lambda spec: httpx.Client(timeout=0.5),
                    deployed_revision=_deployed_at(url, STUDENT.model_revision),
                ).resolve(MODEL)

        assert caught.value.detail == (
            f"cogniverse-e2e cluster endpoint {url} does not serve it exactly: "
            "EndpointTimeoutError: vllm_llm_student: local model identity "
            "request timed out"
        )
        assert modal.lookups == []

    def test_concurrent_callers_share_one_cluster_resolution(self, modal_env) -> None:
        modal = _ModalServing()
        lookups: list[str] = []
        lookup_lock = threading.Lock()

        def deployed(spec, base_url):
            with lookup_lock:
                lookups.append(base_url)
            return STUDENT.model_revision

        callers = 16
        barrier = threading.Barrier(callers)
        with _identity_server(STUDENT.model_id, None) as (url, seen):
            resolver = modal.resolver(url, deployed_revision=deployed)

            def resolve(_):
                barrier.wait(timeout=10)
                return resolver.resolve(MODEL)

            with ThreadPoolExecutor(max_workers=callers) as pool:
                endpoints = list(pool.map(resolve, range(callers)))

        assert len({id(endpoint) for endpoint in endpoints}) == 1
        assert endpoints[0].base_url == url
        assert seen == [("/v1/models", f"Bearer {API_KEY}")]
        assert lookups == [url]
        assert modal.lookups == []


class TestClusterHostPort:
    """The cluster URL comes from the chart's nodePort and E2E_HOST_PORTS."""

    @staticmethod
    def _values(tmp_path, node_port: int):
        values = tmp_path / "values.yaml"
        values.write_text(
            yaml.safe_dump(
                {
                    "inference": {
                        "vllm_llm_student": {
                            "service": {"type": "NodePort", "nodePort": node_port}
                        }
                    }
                }
            )
        )
        return values

    def test_the_host_port_maps_the_charts_node_port(self, tmp_path) -> None:
        (host_port,) = [host for host, node in E2E_HOST_PORTS.items() if node == 29004]

        assert hermetic_llm.cluster_base_url(
            STUDENT, values_path=self._values(tmp_path, 29004)
        ) == (f"http://127.0.0.1:{host_port}")

    def test_a_node_port_the_cluster_does_not_forward_is_refused(
        self, tmp_path
    ) -> None:
        with pytest.raises(LookupError) as caught:
            hermetic_llm.cluster_base_url(
                STUDENT, values_path=self._values(tmp_path, 29999)
            )

        assert str(caught.value) == (
            "vllm_llm_student: chart nodePort 29999 has no host port in "
            "tests/e2e/cluster.py E2E_HOST_PORTS"
        )

    def test_the_shipped_chart_is_read(self) -> None:
        chart = yaml.safe_load(hermetic_llm.CHART_VALUES.read_text())
        node_port = chart["inference"]["vllm_llm_student"]["service"]["nodePort"]
        (host_port,) = [
            host for host, node in E2E_HOST_PORTS.items() if node == node_port
        ]

        assert hermetic_llm.cluster_base_url(STUDENT) == (
            f"http://127.0.0.1:{host_port}"
        )


def _cluster_never_asked(spec):
    raise AssertionError(f"{spec.name}: an explicit URL must not consult the cluster")


class TestExplicitOverride:
    @staticmethod
    def _resolver(modal: _ModalServing, deployed_revision=_no_workload):
        return LlmResolver(
            modal_web_url=modal.web_url,
            cluster_base_url=_cluster_never_asked,
            deployed_revision=deployed_revision,
        )

    def test_an_explicit_url_is_used_instead_of_modal(self, monkeypatch) -> None:
        modal = _ModalServing()
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        with _identity_server(STUDENT.model_id, STUDENT.model_revision) as (
            url,
            seen,
        ):
            monkeypatch.setenv(
                "INFERENCE_SERVICE_URLS", json.dumps({"vllm_llm_student": url})
            )
            endpoint = self._resolver(modal).resolve(MODEL)

        assert (endpoint.provider, endpoint.base_url) == ("local", url)
        assert seen == [("/v1/models", f"Bearer {API_KEY}")]
        assert modal.lookups == []

    def test_an_explicit_local_url_needs_no_inference_key(self, monkeypatch) -> None:
        modal = _ModalServing()
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
        with _identity_server(STUDENT.model_id, STUDENT.model_revision) as (
            url,
            seen,
        ):
            monkeypatch.setenv(
                "INFERENCE_SERVICE_URLS", json.dumps({"vllm_llm_student": url})
            )
            endpoint = self._resolver(modal).resolve(MODEL)

        assert (endpoint.base_url, dict(endpoint.headers)) == (
            url,
            {"Authorization": f"Bearer {TEST_INFERENCE_API_KEY}"},
        )
        assert seen == [("/v1/models", f"Bearer {TEST_INFERENCE_API_KEY}")]
        assert modal.lookups == []

    def test_an_explicit_vllm_url_a_workload_publishes_takes_its_revision(
        self, monkeypatch
    ) -> None:
        modal = _ModalServing()
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        with _identity_server(STUDENT.model_id, None) as (url, seen):
            monkeypatch.setenv(
                "INFERENCE_SERVICE_URLS", json.dumps({"vllm_llm_student": f"{url}/"})
            )
            endpoint = self._resolver(
                modal, _deployed_at(url, STUDENT.model_revision)
            ).resolve(MODEL)

        assert (endpoint.base_url, endpoint.model_revision) == (
            url,
            STUDENT.model_revision,
        )
        assert seen == [("/v1/models", f"Bearer {API_KEY}")]

    def test_a_wrong_explicit_url_fails_without_falling_back_to_modal(
        self, monkeypatch
    ) -> None:
        modal = _ModalServing()
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        with _identity_server(TEACHER.model_id, TEACHER.model_revision) as (url, _):
            monkeypatch.setenv(
                "INFERENCE_SERVICE_URLS", json.dumps({"vllm_llm_student": url})
            )
            with pytest.raises(LlmEndpointMismatchError) as caught:
                self._resolver(modal).resolve(MODEL)

        assert caught.value.detail == (
            f"INFERENCE_SERVICE_URLS endpoint {url} does not serve it exactly: "
            f"ModelIdentityError: vllm_llm_student: expected model {MODEL!r}, "
            f"got {TEACHER.model_id!r}"
        )
        assert modal.lookups == []

    def test_a_dead_explicit_url_fails_without_falling_back(self, monkeypatch) -> None:
        modal = _ModalServing()
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", API_KEY)
        dead = _dead_url()
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS", json.dumps({"vllm_llm_student": dead})
        )

        with pytest.raises(LlmEndpointMismatchError) as caught:
            self._resolver(modal).resolve(MODEL)

        assert caught.value.detail == (
            f"INFERENCE_SERVICE_URLS endpoint {dead} does not serve it exactly: "
            "EndpointUnavailableError: vllm_llm_student: explicit local endpoint "
            "refused a connection"
        )
        assert modal.lookups == []


class TestConcurrentResolution:
    def test_concurrent_callers_share_one_resolution(self, modal_env) -> None:
        modal = _ModalServing()
        resolver = modal.resolver()
        callers = 16
        barrier = threading.Barrier(callers)

        def resolve(_):
            barrier.wait(timeout=10)
            return resolver.resolve(MODEL)

        with ThreadPoolExecutor(max_workers=callers) as pool:
            endpoints = list(pool.map(resolve, range(callers)))

        assert len({id(endpoint) for endpoint in endpoints}) == 1
        assert endpoints[0].base_url == MODAL_URL
        assert modal.lookups == ["cogniverse-vllm-llm-student"]
        assert len(modal.requests) == 1

    def test_concurrent_callers_all_get_the_one_typed_failure(self, modal_env) -> None:
        modal = _ModalServing(lookup_error=ModalLifecycleError("App not found"))
        resolver = modal.resolver()
        callers = 16
        barrier = threading.Barrier(callers)

        def resolve(_):
            barrier.wait(timeout=10)
            try:
                resolver.resolve(MODEL)
            except LlmNotServedError as exc:
                return exc
            raise AssertionError("resolution must fail")

        with ThreadPoolExecutor(max_workers=callers) as pool:
            errors = list(pool.map(resolve, range(callers)))

        assert len({id(error) for error in errors}) == 1
        assert modal.lookups == ["cogniverse-vllm-llm-student"]
        assert modal.clients == []

    def test_each_role_resolves_independently(self, modal_env) -> None:
        student = _ModalServing()
        teacher = _ModalServing(TEACHER.model_id, TEACHER.model_revision)

        def web_url(spec, credentials):
            serving = student if spec.name == "vllm_llm_student" else teacher
            return serving.web_url(spec, credentials)

        def client(spec):
            serving = student if spec.name == "vllm_llm_student" else teacher
            return serving.client(spec)

        dead = _dead_url()
        resolver = LlmResolver(
            modal_web_url=web_url,
            modal_http_client=client,
            cluster_base_url=lambda spec: dead,
            deployed_revision=_no_workload,
        )
        barrier = threading.Barrier(2)

        def resolve(model):
            barrier.wait(timeout=10)
            return resolver.resolve(model)

        with ThreadPoolExecutor(max_workers=2) as pool:
            primary, distilled = pool.map(resolve, (MODEL, TEACHER_MODEL))

        assert (primary.service, distilled.service) == (
            "vllm_llm_student",
            "vllm_llm_teacher",
        )
        assert student.lookups == ["cogniverse-vllm-llm-student"]
        assert teacher.lookups == ["cogniverse-vllm-llm-teacher"]


def test_ensure_llm_returns_the_openai_base_of_the_resolved_endpoint(
    monkeypatch, modal_env
) -> None:
    monkeypatch.setattr(hermetic_llm, "_RESOLVER", _ModalServing().resolver())

    assert hermetic_llm.ensure_llm() == f"{MODAL_URL}/v1"
    assert hermetic_llm.ensure_llm_endpoint(MODEL).base_url == MODAL_URL


class TestNothingIsStartedLocally:
    def test_the_resolver_has_no_container_or_process_path(self) -> None:
        source = hermetic_llm.__loader__.get_source(hermetic_llm.__name__)
        assert re.findall(r"\b(subprocess|docker|Popen|vllm serve)\b", source) == []


class TestTheInferenceKeyNeverReachesATraceback:
    """A failed resolution's long traceback prints frame arguments and locals."""

    def test_a_refusal_traceback_redacts_the_key(self, tmp_path) -> None:
        secret = "sk-resolver-traceback-canary-7f3c"
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        (session_dir / "test_refusal.py").write_text(
            textwrap.dedent(
                f"""
                from tests.utils.hermetic_llm import TEACHER_MODEL, LlmResolver


                def lookup(spec, credentials):
                    raise RuntimeError("App not found")


                def test_refused(monkeypatch):
                    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
                    LlmResolver(
                        modal_web_url=lookup,
                        cluster_base_url=lambda spec: "{_dead_url()}",
                        deployed_revision=lambda spec, url: None,
                    ).resolve(TEACHER_MODEL)
                """
            )
        )
        env = {
            key: value
            for key, value in os.environ.items()
            if key != "INFERENCE_SERVICE_URLS"
        }
        env.update(
            PYTHONPATH=str(hermetic_llm.REPO_ROOT),
            COGNIVERSE_INFERENCE_API_KEY=secret,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "--tb=long",
                "--showlocals",
            ],
            cwd=session_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )

        output = result.stdout + result.stderr
        assert result.returncode == 1, output
        assert re.findall(r"^E +tests\.utils\.hermetic_llm\.\w+", output, re.M) == [
            "E           tests.utils.hermetic_llm.LlmNotServedError"
        ], output
        assert output.count(secret) == 0, output


class TestSessionRolesFailOnlyTheTestsThatNeedThem:
    """An unserved teacher errors the teacher tests, not the primary-only ones."""

    def test_a_primary_only_test_runs_beside_an_unserved_teacher(
        self, tmp_path
    ) -> None:
        dead = _dead_url()
        with _identity_server(STUDENT.model_id, STUDENT.model_revision) as (
            student,
            _,
        ):
            session_dir = tmp_path / "session"
            session_dir.mkdir()
            (session_dir / "conftest.py").write_text(
                'pytest_plugins = ["tests.conftest"]\n'
            )
            (session_dir / "test_roles.py").write_text(
                textwrap.dedent(
                    f"""
                    import json
                    import os

                    import pytest


                    @pytest.mark.requires_teacher_model
                    def test_teacher():
                        raise AssertionError("a teacher test must not run")


                    @pytest.mark.requires_lm
                    def test_primary():
                        config = json.loads(
                            open(os.environ["COGNIVERSE_CONFIG"]).read()
                        )["llm_config"]
                        assert (
                            os.environ["TEST_LLM_API_BASE"],
                            config["primary"]["api_base"],
                            config["teacher"]["model"],
                        ) == (
                            "{student}/v1",
                            "{student}/v1",
                            "openai/__teacher_role_not_provisioned__",
                        )
                    """
                )
            )
            env = {
                key: value
                for key, value in os.environ.items()
                if key not in {"COGNIVERSE_CONFIG", "TEST_LLM_API_BASE"}
            }
            env.update(
                PYTHONPATH=str(hermetic_llm.REPO_ROOT),
                INFERENCE_SERVICE_URLS=json.dumps(
                    {"vllm_llm_student": student, "vllm_llm_teacher": dead}
                ),
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    "-rA",
                    "--tb=long",
                ],
                cwd=session_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )

        output = result.stdout + result.stderr
        outcomes = dict(
            (node, outcome)
            for outcome, node in re.findall(
                r"^(PASSED|FAILED|ERROR) (test_roles\.py::\w+)", output, re.M
            )
        )
        assert outcomes == {
            "test_roles.py::test_teacher": "ERROR",
            "test_roles.py::test_primary": "PASSED",
        }, output
        assert (
            "E   tests.utils.hermetic_llm.LlmEndpointMismatchError: vllm_llm_teacher "
            f"({TEACHER_MODEL}): INFERENCE_SERVICE_URLS endpoint {dead} does not "
            "serve it exactly: EndpointUnavailableError: vllm_llm_teacher: explicit "
            "local endpoint refused a connection. Tests never start a model on "
            "this host; redeploy inference.vllm_llm_teacher on the cogniverse-e2e "
            "cluster with the model and revision charts/cogniverse/values.yaml pins."
        ) in [line.strip().replace("E       ", "E   ") for line in output.splitlines()]


class TestDecisionsReachTheTerminalSummaryOfAPassingRun:
    """A real nested pytest session prints each decision, whatever the capture."""

    def test_resolved_and_refused_lines_are_printed(self, tmp_path) -> None:
        with _identity_server(STUDENT.model_id, STUDENT.model_revision) as (
            serving,
            _,
        ):
            session_dir = tmp_path / "session"
            session_dir.mkdir()
            (session_dir / "conftest.py").write_text(
                'pytest_plugins = ["tests.fixtures.sidecars"]\n'
            )
            (session_dir / "test_resolution.py").write_text(
                textwrap.dedent(
                    f"""
                    import json

                    import pytest

                    from tests.utils import hermetic_llm


                    def test_serving(monkeypatch):
                        monkeypatch.setenv(
                            "INFERENCE_SERVICE_URLS",
                            json.dumps({{"vllm_llm_student": "{serving}"}}),
                        )
                        assert hermetic_llm.ensure_llm() == "{serving}/v1"


                    def test_wrong_model(monkeypatch):
                        monkeypatch.setenv(
                            "INFERENCE_SERVICE_URLS",
                            json.dumps({{"vllm_llm_teacher": "{serving}"}}),
                        )
                        with pytest.raises(hermetic_llm.LlmEndpointMismatchError):
                            hermetic_llm.ensure_llm(hermetic_llm.TEACHER_MODEL)
                    """
                )
            )
            env = {
                key: value
                for key, value in os.environ.items()
                if key != "INFERENCE_SERVICE_URLS"
            }
            env.update(
                PYTHONPATH=str(hermetic_llm.REPO_ROOT),
                COGNIVERSE_INFERENCE_API_KEY=API_KEY,
            )
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"],
                cwd=session_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )

        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        lines = output.splitlines()
        starts = [
            index
            for index, line in enumerate(lines)
            if re.fullmatch(r"=+ test sidecars =+", line)
        ]
        assert len(starts) == 1, output
        section = []
        for line in lines[starts[0] + 1 :]:
            if line.startswith("="):
                break
            section.append(line)
        assert [line for line in section if line] == [
            f"LM {MODEL}: resolved-remote {serving} "
            "[candidates: INFERENCE_SERVICE_URLS]",
            f"LM {TEACHER_MODEL}: refused (INFERENCE_SERVICE_URLS endpoint {serving} "
            "does not serve it exactly: ModelIdentityError: vllm_llm_teacher: "
            f"expected model {TEACHER_MODEL!r}, got {MODEL!r}) "
            "[candidates: INFERENCE_SERVICE_URLS]",
        ]
