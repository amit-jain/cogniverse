"""Chart tests for the semantic-router upstream wiring.

The router is a transparent proxy in front of the SAME LLM the runtime calls,
so its backend endpoint must track ``cogniverse.primaryLLMEndpoint`` for every
engine — not a separate engine switch that can drift from it. A prior bug in
``srUpstreamHost``/``srUpstreamPort`` pointed the router at the non-existent
``-llm`` service for the vllm engine (whose LLM actually lives on the
``-vllm-llm-student`` service), so completions would never reach a backend.
These render-time assertions pin the endpoint per engine so that can't regress.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from cogniverse_foundation.config.routed_lm import ROUTER_CACHE_CONTROL_HEADER
from cogniverse_foundation.inference_specs import get_inference_service_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"

pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None,
    reason="helm CLI not installed — chart tests require helm",
)


# A teacher that answers beside training: the router serves pro-reasoning
# from it. The shipped teacher is training-only and on demand, and the student
# serves every entry.
TEACHER_ANSWERS = "inference.vllm_llm_teacher.trainingOnly=false"
TEACHER_SERVED = (
    "inference.vllm_llm_teacher.enabled=true",
    "inference.vllm_llm_teacher.replicaCount=1",
    TEACHER_ANSWERS,
)

STUDENT_MODEL = "google/gemma-4-12B-it-qat-w4a16-ct"
STUDENT_IN_CLUSTER = "cogniverse-vllm-llm-student:8000"


def _helm_template(*set_args: str) -> subprocess.CompletedProcess:
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
        "--set",
        "semanticRouter.enabled=true",
    ]
    for arg in set_args:
        cmd.extend(["--set", arg])
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _render(*set_args: str) -> list[dict]:
    result = _helm_template(*TEACHER_SERVED, *set_args)
    if result.returncode != 0:
        raise AssertionError(
            f"helm template failed (exit {result.returncode}):\n{result.stderr}"
        )
    return [d for d in yaml.safe_load_all(result.stdout) if d is not None]


def _chart_values(*values_files: str) -> dict:
    merged: dict = {}
    for name in ("values.yaml", *values_files):
        _deep_merge(merged, yaml.safe_load((CHART_PATH / name).read_text()))
    return merged


def _deep_merge(into: dict, overlay: dict) -> None:
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            _deep_merge(into[key], value)
        else:
            into[key] = value


def _render_with_values(
    *values_files: str, set_args: tuple[str, ...] = ()
) -> list[dict]:
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
        "--set",
        "semanticRouter.enabled=true",
    ]
    for values_file in values_files:
        cmd.extend(["-f", str(CHART_PATH / values_file)])
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AssertionError(
            f"helm template failed (exit {result.returncode}):\n{result.stderr}"
        )
    return [d for d in yaml.safe_load_all(result.stdout) if d is not None]


def _sr_config(docs: list[dict]) -> dict:
    for d in docs:
        if (
            d.get("kind") == "ConfigMap"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-config"
        ):
            return yaml.safe_load(d["data"]["config.yaml"])
    raise AssertionError("semantic-router-config ConfigMap not rendered")


# The recipe the ``auto`` alias enters on.
AUTO_RECIPE = "default"


def _recipe(cfg: dict, name: str) -> dict:
    (recipe,) = [r for r in cfg["recipes"] if r["name"] == name]
    return recipe


def _auto_decisions(cfg: dict) -> list[dict]:
    return _recipe(cfg, AUTO_RECIPE)["decisions"]


def _entrypoint_recipes(cfg: dict) -> list[dict]:
    """The recipes a call reaches by naming an entrypoint model, in order."""
    return [r for r in cfg["recipes"] if r["name"] != AUTO_RECIPE]


def _container_env_entries(
    docs: list[dict], deployment_name: str, container_name: str
) -> list[dict]:
    for d in docs:
        if (
            d.get("kind") == "Deployment"
            and d.get("metadata", {}).get("name") == deployment_name
        ):
            containers = d["spec"]["template"]["spec"]["containers"]
            container = next(c for c in containers if c["name"] == container_name)
            return container.get("env", [])
    raise AssertionError(f"{deployment_name}/{container_name} not rendered")


def _backend_endpoints(cfg: dict) -> dict[str, str]:
    """Catalog model name -> the one backend endpoint it is bound to."""
    endpoints: dict[str, str] = {}
    for model in cfg["providers"]["models"]:
        (ref,) = model["backend_refs"]
        endpoints[model["name"]] = ref["endpoint"]
    return endpoints


def _provider_model_ids(cfg: dict) -> dict[str, str]:
    return {m["name"]: m["provider_model_id"] for m in cfg["providers"]["models"]}


TEACHER_IN_CLUSTER = "cogniverse-vllm-llm-teacher:8000"


def _envoy_upstream(docs: list[dict]) -> str:
    """host:port of the ``llm_upstream`` cluster in the rendered Envoy config."""
    for d in docs:
        if (
            d.get("kind") == "ConfigMap"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-envoy"
        ):
            envoy = yaml.safe_load(d["data"]["envoy.yaml"])
            for cluster in envoy["static_resources"]["clusters"]:
                if cluster["name"] == "llm_upstream":
                    sock = cluster["load_assignment"]["endpoints"][0]["lb_endpoints"][
                        0
                    ]["endpoint"]["address"]["socket_address"]
                    return f"{sock['address']}:{sock['port_value']}"
    raise AssertionError("llm_upstream cluster not found in envoy config")


def _envoy_service(docs: list[dict]) -> dict:
    for d in docs:
        if (
            d.get("kind") == "Service"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-envoy"
        ):
            return d
    raise AssertionError("semantic-router envoy Service not rendered")


def test_chat_routes_to_student_service():
    cfg = _sr_config(_render())
    assert _backend_endpoints(cfg) == {
        "basic-chat": "cogniverse-vllm-llm-student:8000",
        "pro-reasoning": TEACHER_IN_CLUSTER,
    }


def test_off_cluster_api_base_parses_configured_url():
    cfg = _sr_config(
        _render(
            "runtime.primaryLLM.apiBase=http://my-llm:9000/v1",
            "inference.vllm_llm_student.enabled=false",
        )
    )
    assert _backend_endpoints(cfg) == {
        "basic-chat": "my-llm:9000",
        "pro-reasoning": TEACHER_IN_CLUSTER,
    }


def test_chart_refuses_a_chat_model_served_nowhere():
    result = _helm_template(*TEACHER_SERVED, "inference.vllm_llm_student.enabled=false")
    assert result.returncode == 1
    assert result.stdout == ""
    assert (
        "inference.vllm_llm_student.enabled=false needs runtime.primaryLLM.apiBase: "
        "the chat model is served by the student pod or off-cluster"
    ) in result.stderr


def test_envoy_upstream_matches_sr_backend_for_vllm():
    docs = _render()
    assert _envoy_upstream(docs) == "cogniverse-vllm-llm-student:8000"
    assert _backend_endpoints(_sr_config(docs))["basic-chat"] == (
        "cogniverse-vllm-llm-student:8000"
    )


def test_each_catalog_model_serves_its_own_shipped_model_id():
    """basic-chat is the student the chart serves and pro-reasoning the
    teacher, both read from the values the pods themselves are rendered
    from, so a model bump in values moves the router with it."""
    cfg = _sr_config(_render())
    inference = _chart_values()["inference"]
    assert _provider_model_ids(cfg) == {
        "basic-chat": inference["vllm_llm_student"]["model"],
        "pro-reasoning": inference["vllm_llm_teacher"]["model"],
    }
    assert (
        inference["vllm_llm_student"]["model"]
        != (inference["vllm_llm_teacher"]["model"])
    )


class TestTheTeacherHasItsOwnEnvoyCluster:
    """Envoy has one static cluster per backend and routes on the model the
    router selected; before this every catalog model reached the student's
    cluster whatever the router config said."""

    def test_the_teacher_route_precedes_the_catch_all(self):
        docs = _render()
        routes = _envoy_routes(docs)
        assert [route["route"]["cluster"] for route in routes] == [
            "llm_teacher",
            "llm_upstream",
        ]
        (header,) = routes[0]["match"]["headers"]
        assert header == {
            "name": "x-vsr-route-model",
            "string_match": {"exact": "pro-reasoning"},
        }
        assert "headers" not in routes[1]["match"]
        assert [route["match"]["prefix"] for route in routes] == ["/", "/"]
        assert [route["route"]["timeout"] for route in routes] == ["300s", "300s"]

    def test_the_matched_value_is_the_model_every_pro_decision_serves(self):
        docs = _render()
        (header,) = _envoy_routes(docs)[0]["match"]["headers"]
        cfg = _sr_config(docs)
        pro_models = [
            (decision["name"], ref["model"])
            for decision in _auto_decisions(cfg)
            if decision["name"].startswith("pro-")
            for ref in decision["modelRefs"]
        ]
        assert pro_models == [("pro-default", header["string_match"]["exact"])]
        (short_pro,) = [
            decision
            for recipe in cfg["recipes"]
            for decision in recipe["decisions"]
            if decision["name"] == "short-reasoning-pro"
        ]
        assert [ref["model"] for ref in short_pro["modelRefs"]] == [
            header["string_match"]["exact"]
        ]
        assert [
            (decision["name"], ref["model"])
            for decision in _recipe(cfg, "answer")["decisions"]
            for ref in decision["modelRefs"]
        ] == [
            ("answer-pro", header["string_match"]["exact"]),
            ("answer-free", header["string_match"]["exact"]),
            ("answer-base", header["string_match"]["exact"]),
        ]
        assert header["string_match"]["exact"] in {
            m["name"] for m in cfg["providers"]["models"]
        }

    def test_in_cluster_teacher_is_plain_http_with_no_host_rewrite(self):
        docs = _render()
        cluster = _envoy_cluster(docs, "llm_teacher")
        assert _cluster_address(cluster) == TEACHER_IN_CLUSTER
        assert "transport_socket" not in cluster
        assert "auto_host_rewrite" not in _envoy_routes(docs)[0]["route"]
        assert _backend_endpoints(_sr_config(docs))["pro-reasoning"] == (
            TEACHER_IN_CLUSTER
        )

    def test_modal_teacher_gets_tls_sni_and_a_host_rewrite(self):
        docs = _render_with_values(
            "values.k3s.yaml", "values.modal-llm.yaml", set_args=(TEACHER_ANSWERS,)
        )
        values = _chart_values("values.k3s.yaml", "values.modal-llm.yaml")
        teacher_host = values["inference"]["vllm_llm_teacher"]["externalUrl"].split(
            "://", 1
        )[1]
        student_host = (
            values["runtime"]["primaryLLM"]["apiBase"]
            .split("://", 1)[1]
            .removesuffix("/v1")
        )
        assert teacher_host != student_host
        cluster = _envoy_cluster(docs, "llm_teacher")
        assert _cluster_address(cluster) == f"{teacher_host}:443"
        assert cluster["transport_socket"]["typed_config"]["sni"] == teacher_host
        assert _cluster_address(_envoy_cluster(docs, "llm_upstream")) == (
            f"{student_host}:443"
        )
        routes = _envoy_routes(docs)
        assert [route["route"]["auto_host_rewrite"] for route in routes] == [
            True,
            True,
        ]
        assert _backend_endpoints(_sr_config(docs)) == {
            "basic-chat": f"{student_host}:443",
            "pro-reasoning": f"{teacher_host}:443",
        }
        assert _backend_protocols(_sr_config(docs)) == {"https"}


def _rendered_config_json(docs: list[dict]) -> dict:
    for d in docs:
        if d.get("kind") == "ConfigMap" and d.get("metadata", {}).get("name") == (
            "cogniverse-config"
        ):
            return json.loads(d["data"]["config.json"])
    raise AssertionError("cogniverse-config ConfigMap not rendered")


class TestTheAgentLmTimeoutCoversATeacherColdStart:
    """The routed LM's per-call timeout deploys from the chart's config.json,
    not the repo's, so the value the pod runs is the one rendered here."""

    def test_the_deployed_timeout_is_the_reference_configs_timeout(self):
        primary = _rendered_config_json(_render())["llm_config"]["primary"]
        reference = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
        assert (
            primary["request_timeout"]
            == (reference["llm_config"]["primary"]["request_timeout"])
        )

    def test_the_shipped_timeout_outlives_the_measured_cold_start(self):
        """Measured one-token completions on 2026-09-13 against the Modal
        backends scaled to zero after 900 s idle: student cold 135.0 s, warm
        0.79 s and 0.85 s; teacher cold 82.6 s (105-120 s on earlier days),
        warm 0.86 s and 0.89 s. The shipped timeout is 1.5x the longest cold
        start (202.5 s, rounded up) and stays under Envoy's 300 s route
        timeout, which must cut the proxy hop after the client."""
        primary = _rendered_config_json(_render())["llm_config"]["primary"]
        assert primary["request_timeout"] == 210.0
        route_timeouts = {
            route["route"]["timeout"] for route in _envoy_routes(_render())
        }
        assert route_timeouts == {"300s"}
        assert primary["request_timeout"] < 300.0


class TestAnUnservedTeacherUsesTheStudentWithAWarning:
    UNSERVED = (
        TEACHER_ANSWERS,
        "inference.vllm_llm_teacher.enabled=false",
        "inference.vllm_llm_teacher.externalUrl=",
    )
    WARNING = (
        "WARNING: pro_model_unavailable: pro-reasoning uses the student because "
        "inference.vllm_llm_pro is not serving, "
        "inference.vllm_llm_teacher.enabled=false and "
        "inference.vllm_llm_teacher.externalUrl is empty."
    )
    ON_DEMAND_WARNING = (
        "WARNING: pro_model_unavailable: pro-reasoning uses the student because "
        "inference.vllm_llm_pro is not serving and "
        "inference.vllm_llm_teacher runs only during optimization (replicaCount=0) "
        "and inference.vllm_llm_teacher.externalUrl is empty."
    )

    def test_an_unserved_teacher_names_the_student_substitution(self):
        result = _helm_template(*self.UNSERVED)
        assert result.returncode == 0, result.stderr
        docs = list(filter(None, yaml.safe_load_all(result.stdout)))
        assert _envoy_routes(docs)[0]["route"]["cluster"] == "llm_upstream"
        assert (
            _backend_endpoints(_sr_config(docs))["pro-reasoning"]
            == (_backend_endpoints(_sr_config(docs))["basic-chat"])
        )
        models = {
            m["name"]: m["provider_model_id"]
            for m in _sr_config(docs)["providers"]["models"]
        }
        assert models["pro-reasoning"] == models["basic-chat"]
        assert [line for line in result.stdout.splitlines() if "WARNING:" in line] == [
            "# " + self.WARNING
        ]
        # The pinned router rejects unknown decision fields, so the
        # substitution is named only in the warning above.
        assert [
            decision["name"]
            for decision in _auto_decisions(_sr_config(docs))
            if "tier_degraded" in decision
        ] == []

    def test_an_unserved_teacher_leaves_recipe_decisions_unmarked(self):
        result = _helm_template(*self.UNSERVED)
        assert result.returncode == 0, result.stderr
        docs = list(filter(None, yaml.safe_load_all(result.stdout)))
        assert [
            decision["name"]
            for recipe in _entrypoint_recipes(_sr_config(docs))
            for decision in recipe["decisions"]
            if "tier_degraded" in decision
        ] == []
        assert [r["name"] for r in _entrypoint_recipes(_sr_config(docs))] == [
            "classification",
            "vision",
            "short-reasoning",
            "answer",
        ]

    def test_an_on_demand_teacher_names_the_student_substitution(self):
        """A teacher meant to answer but enabled at replicaCount 0 runs only
        while an optimization run scales it up, so the router serves pro
        decisions from the student and names why."""
        result = _helm_template(TEACHER_ANSWERS)
        assert result.returncode == 0, result.stderr
        docs = list(filter(None, yaml.safe_load_all(result.stdout)))
        cfg = _sr_config(docs)
        assert [route["route"]["cluster"] for route in _envoy_routes(docs)] == [
            "llm_upstream",
            "llm_upstream",
        ]
        assert _backend_endpoints(cfg) == {
            "basic-chat": "cogniverse-vllm-llm-student:8000",
            "pro-reasoning": "cogniverse-vllm-llm-student:8000",
        }
        assert _provider_model_ids(cfg) == {
            "basic-chat": STUDENT_MODEL,
            "pro-reasoning": STUDENT_MODEL,
        }
        assert [line for line in result.stdout.splitlines() if "WARNING:" in line] == [
            "# " + self.ON_DEMAND_WARNING
        ]

    @pytest.mark.parametrize(
        "teacher",
        [
            TEACHER_SERVED,
            (
                "inference.vllm_llm_teacher.externalUrl=https://teacher.example.modal.run",
                TEACHER_ANSWERS,
            ),
        ],
        ids=["resident", "external"],
    )
    def test_a_served_teacher_has_no_degradation(self, teacher):
        result = _helm_template(*teacher)
        assert result.returncode == 0, result.stderr
        docs = list(filter(None, yaml.safe_load_all(result.stdout)))
        assert _envoy_routes(docs)[0]["route"]["cluster"] == "llm_teacher"
        assert [line for line in result.stdout.splitlines() if "WARNING:" in line] == []
        assert {
            decision["name"]: decision["tier_degraded"]
            for decision in _auto_decisions(_sr_config(docs))
            if "tier_degraded" in decision
        } == {}
        assert [
            decision["name"]
            for recipe in _entrypoint_recipes(_sr_config(docs))
            for decision in recipe["decisions"]
            if "tier_degraded" in decision
        ] == []

    TRAINING_ONLY = (
        "inference.vllm_llm_teacher.externalUrl=http://teacher.example:28450",
        "inference.vllm_llm_teacher.trainingOnly=true",
        "inference.vllm_llm_teacher.model=sonnet",
    )

    def test_a_training_only_teacher_keeps_every_answer_on_the_student(self):
        """An outside teacher marked training-only is what training jobs call;
        the router's pro entry, and the written answers on it, stay on the
        student. That is one serving model by choice, so it warns of
        nothing."""
        result = _helm_template(*self.TRAINING_ONLY)
        assert result.returncode == 0, result.stderr
        docs = list(filter(None, yaml.safe_load_all(result.stdout)))
        cfg = _sr_config(docs)
        assert [route["route"]["cluster"] for route in _envoy_routes(docs)] == [
            "llm_upstream",
            "llm_upstream",
        ]
        assert _backend_endpoints(cfg) == {
            "basic-chat": "cogniverse-vllm-llm-student:8000",
            "pro-reasoning": "cogniverse-vllm-llm-student:8000",
        }
        assert _provider_model_ids(cfg) == {
            "basic-chat": STUDENT_MODEL,
            "pro-reasoning": STUDENT_MODEL,
        }
        assert [line for line in result.stdout.splitlines() if "WARNING:" in line] == []
        teacher = _rendered_config_json(docs)["llm_config"]["teacher"]
        assert (teacher["model"], teacher["api_base"]) == (
            "openai/sonnet",
            "http://teacher.example:28450/v1",
        )
        assert [
            doc["metadata"]["name"]
            for doc in docs
            if doc["kind"] in ("Deployment", "Service")
            and "teacher" in doc["metadata"]["name"]
        ] == []

    def test_router_off_renders_without_a_teacher(self):
        result = _helm_template(*self.UNSERVED, "semanticRouter.enabled=false")
        assert result.returncode == 0, result.stderr
        assert [line for line in result.stdout.splitlines() if "WARNING:" in line] == []


def _served_by(docs: list[dict]) -> dict[str, dict[str, set[str]]]:
    """Router entry -> decision -> the backends its models are served from."""
    cfg = _sr_config(docs)
    endpoints = _backend_endpoints(cfg)
    return {
        recipe["name"]: {
            decision["name"]: {endpoints[ref["model"]] for ref in decision["modelRefs"]}
            for decision in recipe["decisions"]
        }
        for recipe in cfg["recipes"]
    }


def _every_entry_and_tier(backend: str) -> dict[str, dict[str, set[str]]]:
    return {
        "default": {f"{tier}-default": {backend} for tier in ("pro", "free", "base")},
        **{
            entry: {f"{entry}-{tier}": {backend} for tier in ("pro", "free", "base")}
            for entry in ("classification", "vision", "short-reasoning", "answer")
        },
    }


class TestOneModelServesEveryEntry:
    """The shipped release serves one chat model, the student the optimizers
    train: every router entry, for every tier, reaches it."""

    @pytest.mark.parametrize(
        "overlays",
        [
            ("values.k3s.yaml",),
            ("values.k3s.yaml", "values.rocm.yaml"),
            ("values.k3s.yaml", "values.rocm.yaml", "values.rocm-fast-reading.yaml"),
        ],
        ids=["k3s", "rocm", "rocm-fast-reading"],
    )
    def test_every_entry_and_tier_reaches_the_student(self, overlays):
        docs = _render_with_values(*overlays)

        assert _served_by(docs) == _every_entry_and_tier(STUDENT_IN_CLUSTER)
        assert _provider_model_ids(_sr_config(docs)) == {
            "basic-chat": STUDENT_MODEL,
            "pro-reasoning": STUDENT_MODEL,
        }
        assert _envoy_upstream(docs) == STUDENT_IN_CLUSTER
        assert [route["route"]["cluster"] for route in _envoy_routes(docs)] == [
            "llm_upstream",
            "llm_upstream",
        ]
        assert _pro_and_teacher_workloads(docs) == [
            ("Deployment", "cogniverse-vllm-llm-teacher"),
            ("Service", "cogniverse-vllm-llm-teacher"),
        ]
        llm_config = _rendered_config_json(docs)["llm_config"]
        assert (list(llm_config), llm_config["primary"]["model"]) == (
            ["primary", "teacher", "overrides"],
            f"openai/{STUDENT_MODEL}",
        )
        assert _chat_urls(docs) == {"vllm_llm_student": f"http://{STUDENT_IN_CLUSTER}"}

    def test_a_student_served_off_cluster_serves_every_entry(self):
        docs = _render_with_values(
            "values.k3s.yaml", "values.rocm.yaml", "values.modal-llm.yaml"
        )
        values = _chart_values("values.modal-llm.yaml")
        root = values["runtime"]["primaryLLM"]["apiBase"].removesuffix("/v1")
        backend = root.removeprefix("https://") + ":443"

        assert _served_by(docs) == _every_entry_and_tier(backend)
        assert _pro_and_teacher_workloads(docs) == []
        assert _chat_urls(docs) == {"vllm_llm_student": root}


PRO_MODEL = get_inference_service_spec("vllm_llm_pro").model_id
PRO_ENDPOINT_CONFIG = {
    "model": f"openai/{PRO_MODEL}",
    "api_base": "http://cogniverse-vllm-llm-pro:8000/v1",
    "api_key": "placeholder-no-auth-needed",
    "temperature": 0.1,
    "max_tokens": 1000,
    "adapter_path": None,
    "request_timeout": 210.0,
}


def _warnings(result: subprocess.CompletedProcess) -> list[str]:
    return [line for line in result.stdout.splitlines() if "WARNING:" in line]


def _service_urls(docs: list[dict]) -> dict:
    (entry,) = [
        entry
        for entry in _container_env_entries(docs, "cogniverse-runtime", "runtime")
        if entry["name"] == "INFERENCE_SERVICE_URLS"
    ]
    return json.loads(entry["value"])


def _chat_urls(docs: list[dict]) -> dict[str, str]:
    return {
        name: url
        for name, url in _service_urls(docs).items()
        if name.startswith("vllm_llm_")
    }


def _pro_and_teacher_workloads(docs: list[dict]) -> list[tuple[str, str]]:
    return sorted(
        (doc["kind"], doc["metadata"]["name"])
        for doc in docs
        if doc["kind"] in ("Deployment", "Service")
        and doc["metadata"]["name"].endswith(("-llm-pro", "-llm-teacher"))
    )


class TestAProPodServesProReasoning:
    """Two serving models: a small student and the pro pod's larger one."""

    SMALL_STUDENT = "google/gemma-4-e4b-it"
    PRO = (
        "inference.vllm_llm_pro.enabled=true",
        "inference.vllm_llm_student.model=google/gemma-4-e4b-it",
    )
    TRAINING_ONLY = TestAnUnservedTeacherUsesTheStudentWithAWarning.TRAINING_ONLY

    def _docs(self, *set_args: str) -> tuple[subprocess.CompletedProcess, list[dict]]:
        result = _helm_template(*set_args)
        assert result.returncode == 0, result.stderr
        return result, list(filter(None, yaml.safe_load_all(result.stdout)))

    def test_beside_a_training_only_teacher_the_pro_pod_writes_the_answers(self):
        result, docs = self._docs(*self.PRO, *self.TRAINING_ONLY)
        cfg = _sr_config(docs)

        assert [route["route"]["cluster"] for route in _envoy_routes(docs)] == [
            "llm_teacher",
            "llm_upstream",
        ]
        assert _cluster_address(_envoy_cluster(docs, "llm_teacher")) == (
            "cogniverse-vllm-llm-pro:8000"
        )
        assert _cluster_address(_envoy_cluster(docs, "llm_upstream")) == (
            "cogniverse-vllm-llm-student:8000"
        )
        assert _backend_endpoints(cfg) == {
            "basic-chat": "cogniverse-vllm-llm-student:8000",
            "pro-reasoning": "cogniverse-vllm-llm-pro:8000",
        }
        assert _provider_model_ids(cfg) == {
            "basic-chat": self.SMALL_STUDENT,
            "pro-reasoning": PRO_MODEL,
        }
        assert _warnings(result) == []
        llm_config = _rendered_config_json(docs)["llm_config"]
        assert list(llm_config) == ["primary", "teacher", "pro", "overrides"]
        assert llm_config["pro"] == PRO_ENDPOINT_CONFIG
        assert (llm_config["teacher"]["model"], llm_config["teacher"]["api_base"]) == (
            "openai/sonnet",
            "http://teacher.example:28450/v1",
        )
        assert _pro_and_teacher_workloads(docs) == [
            ("Deployment", "cogniverse-vllm-llm-pro"),
            ("Service", "cogniverse-vllm-llm-pro"),
        ]
        urls = _service_urls(docs)
        assert urls["vllm_llm_pro"] == "http://cogniverse-vllm-llm-pro:8000"
        assert sorted(name for name in urls if name.startswith("vllm_llm_")) == [
            "vllm_llm_pro",
            "vllm_llm_student",
        ]

    def test_the_pro_pod_takes_pro_reasoning_from_a_resident_teacher(self):
        result, docs = self._docs(*self.PRO, *TEACHER_SERVED)
        cfg = _sr_config(docs)

        assert _cluster_address(_envoy_cluster(docs, "llm_teacher")) == (
            "cogniverse-vllm-llm-pro:8000"
        )
        assert _backend_endpoints(cfg)["pro-reasoning"] == (
            "cogniverse-vllm-llm-pro:8000"
        )
        assert _provider_model_ids(cfg)["pro-reasoning"] == PRO_MODEL
        assert _warnings(result) == []
        llm_config = _rendered_config_json(docs)["llm_config"]
        assert llm_config["pro"] == PRO_ENDPOINT_CONFIG
        assert (llm_config["teacher"]["model"], llm_config["teacher"]["api_base"]) == (
            "openai/RedHatAI/Qwen3.8-27B-INT4",
            "http://cogniverse-vllm-llm-teacher:8000/v1",
        )
        assert _pro_and_teacher_workloads(docs) == [
            ("Deployment", "cogniverse-vllm-llm-pro"),
            ("Deployment", "cogniverse-vllm-llm-teacher"),
            ("Service", "cogniverse-vllm-llm-pro"),
            ("Service", "cogniverse-vllm-llm-teacher"),
        ]

    def test_a_pro_pod_scaled_to_zero_leaves_the_answers_on_the_student(self):
        result, docs = self._docs(
            *self.PRO, *self.TRAINING_ONLY, "inference.vllm_llm_pro.replicaCount=0"
        )
        cfg = _sr_config(docs)

        assert [route["route"]["cluster"] for route in _envoy_routes(docs)] == [
            "llm_upstream",
            "llm_upstream",
        ]
        assert _backend_endpoints(cfg)["pro-reasoning"] == (
            "cogniverse-vllm-llm-student:8000"
        )
        assert _provider_model_ids(cfg)["pro-reasoning"] == self.SMALL_STUDENT
        assert _warnings(result) == []
        assert list(_rendered_config_json(docs)["llm_config"]) == [
            "primary",
            "teacher",
            "overrides",
        ]
        assert sorted(
            name for name in _service_urls(docs) if name.startswith("vllm_llm_")
        ) == ["vllm_llm_student"]

    def test_a_pro_model_served_off_cluster_is_reached_over_tls(self):
        result, docs = self._docs(
            *self.TRAINING_ONLY,
            "inference.vllm_llm_pro.externalUrl=https://pro.example.modal.run",
        )
        cfg = _sr_config(docs)
        cluster = _envoy_cluster(docs, "llm_teacher")

        assert _cluster_address(cluster) == "pro.example.modal.run:443"
        assert cluster["transport_socket"]["typed_config"]["sni"] == (
            "pro.example.modal.run"
        )
        assert _backend_endpoints(cfg)["pro-reasoning"] == "pro.example.modal.run:443"
        assert _provider_model_ids(cfg)["pro-reasoning"] == PRO_MODEL
        assert _warnings(result) == []
        assert _rendered_config_json(docs)["llm_config"]["pro"] == {
            **PRO_ENDPOINT_CONFIG,
            "api_base": "https://pro.example.modal.run/v1",
        }
        assert _pro_and_teacher_workloads(docs) == []
        assert _service_urls(docs)["vllm_llm_pro"] == "https://pro.example.modal.run"

    @pytest.mark.parametrize(
        ("set_args", "expected"),
        [
            (
                PRO + TRAINING_ONLY,
                (f"openai/{PRO_MODEL}", "http://cogniverse-vllm-llm-pro:8000/v1"),
            ),
            (
                PRO + TEACHER_SERVED,
                (f"openai/{PRO_MODEL}", "http://cogniverse-vllm-llm-pro:8000/v1"),
            ),
            (
                TEACHER_SERVED,
                (
                    "openai/RedHatAI/Qwen3.8-27B-INT4",
                    "http://cogniverse-vllm-llm-teacher:8000/v1",
                ),
            ),
            (
                TRAINING_ONLY,
                (
                    f"openai/{STUDENT_MODEL}",
                    "http://cogniverse-vllm-llm-student:8000/v1",
                ),
            ),
        ],
        ids=["pro-pod", "pro-pod-and-teacher", "teacher", "student"],
    )
    def test_the_runtime_budgets_answers_against_the_backend_the_router_serves(
        self, set_args, expected
    ):
        """The rendered config and service map, read the way the runtime
        reads them, name the endpoint the router's pro-reasoning entry
        reaches."""
        from cogniverse_foundation.config.inference_service import (
            parse_inference_service_urls,
        )
        from cogniverse_foundation.config.semantic_router import pro_tier_endpoint
        from cogniverse_foundation.config.unified_config import LLMConfig

        _, docs = self._docs(*set_args)
        (urls_entry,) = [
            entry
            for entry in _container_env_entries(docs, "cogniverse-runtime", "runtime")
            if entry["name"] == "INFERENCE_SERVICE_URLS"
        ]
        llm_config = LLMConfig.from_dict(_rendered_config_json(docs)["llm_config"])

        endpoint = pro_tier_endpoint(
            llm_config,
            parse_inference_service_urls(urls_entry["value"]),
            llm_config.primary,
        )

        cfg = _sr_config(docs)
        assert (endpoint.model, endpoint.api_base) == expected
        assert endpoint.model == "openai/" + _provider_model_ids(cfg)["pro-reasoning"]
        assert endpoint.api_base == (
            "http://" + _backend_endpoints(cfg)["pro-reasoning"] + "/v1"
        )


def _envoy_config(docs: list[dict]) -> dict:
    for d in docs:
        if (
            d.get("kind") == "ConfigMap"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-envoy"
        ):
            return yaml.safe_load(d["data"]["envoy.yaml"])
    raise AssertionError("semantic-router envoy ConfigMap not rendered")


def _envoy_routes(docs: list[dict]) -> list[dict]:
    listener = _envoy_config(docs)["static_resources"]["listeners"][0]
    hcm = listener["filter_chains"][0]["filters"][0]["typed_config"]
    (vhost,) = hcm["route_config"]["virtual_hosts"]
    return vhost["routes"]


def _envoy_cluster(docs: list[dict], name: str) -> dict:
    (cluster,) = [
        c
        for c in _envoy_config(docs)["static_resources"]["clusters"]
        if c["name"] == name
    ]
    return cluster


def _cluster_address(cluster: dict) -> str:
    (endpoint,) = cluster["load_assignment"]["endpoints"]
    (lb,) = endpoint["lb_endpoints"]
    sock = lb["endpoint"]["address"]["socket_address"]
    return f"{sock['address']}:{sock['port_value']}"


def _router_image(docs: list[dict]) -> str:
    for d in docs:
        if (
            d.get("kind") == "Deployment"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router"
        ):
            for c in d["spec"]["template"]["spec"]["containers"]:
                if c["name"] == "semantic-router":
                    return c["image"]
    raise AssertionError("semantic-router Deployment/container not rendered")


# The policy every decision carries. ``mode: exact`` keys a hit on a SHA-256
# over the whole normalized request, so two prompts differing by one character
# are two entries; ``scope: user`` partitions by the tenant identity the
# runtime sends. ``max-age`` is the only client directive, and it can only
# narrow the entry age a request will accept.
_EXACT_CACHE_PLUGIN = {
    "type": "response_cache",
    "configuration": {
        "enabled": True,
        "mode": "exact",
        "scope": "user",
        "request_controls": {
            "enabled": True,
            "header": ROUTER_CACHE_CONTROL_HEADER,
            "allowed": ["max-age"],
        },
    },
}


def test_response_cache_store_is_memory_backed_with_the_configured_bounds():
    """Bounds come from values.yaml, never restated here."""
    bounds = yaml.safe_load((CHART_PATH / "values.yaml").read_text())["semanticRouter"][
        "router"
    ]["responseCache"]
    stores = _sr_config(_render())["global"]["stores"]
    assert stores == {
        "response_cache": {
            "backend_type": "memory",
            "max_entries": bounds["maxEntries"],
            "ttl_seconds": bounds["ttlSeconds"],
        }
    }
    # Both bounds read 0 as "unlimited" in the router: a ttl of 0 is an entry
    # that outlives the process, a max_entries of 0 is a map that grows until
    # the pod is OOM-killed.
    assert bounds["ttlSeconds"] not in (0, None)
    assert bounds["maxEntries"] not in (0, None)


def test_the_agent_side_cache_reads_the_same_bounds():
    """The LM cache in the agents inherits these, so the two must agree."""
    from cogniverse_foundation.config.unified_config import SemanticRouterConfig

    bounds = yaml.safe_load((CHART_PATH / "values.yaml").read_text())["semanticRouter"][
        "router"
    ]["responseCache"]
    declared = SemanticRouterConfig()

    assert (bounds["ttlSeconds"], bounds["maxEntries"]) == (
        declared.response_cache_ttl_seconds,
        declared.response_cache_max_entries,
    )


def test_the_router_config_declares_no_model_of_its_own():
    """The exact cache keys on a request hash and every decision tests the
    tier, so the config names no model catalog; replay recording is off."""
    cfg = _sr_config(_render())
    assert sorted(cfg) == [
        "entrypoints",
        "global",
        "listeners",
        "providers",
        "recipes",
        "version",
    ]
    assert cfg["version"] == "v0.5"
    assert sorted(cfg["global"]) == ["plugins", "services", "stores"]
    assert cfg["global"]["plugins"] == [
        {"type": "router_replay", "configuration": {"enabled": False}}
    ]


def _content_signal_uses(cfg: dict) -> list[tuple[str, str, str]]:
    """Every place a recipe reads the request content: ``(recipe, where, type)``.

    The tier gate is the ``role_bindings`` signal and the ``authz`` condition;
    any other signal block or condition type has the router evaluate the
    request itself.
    """
    uses: list[tuple[str, str, str]] = []
    for recipe in cfg["recipes"]:
        for signal in recipe["signals"]:
            if signal != "role_bindings":
                uses.append((recipe["name"], "signals", signal))
        for decision in recipe["decisions"]:
            for condition in decision["rules"]["conditions"]:
                if condition["type"] != "authz":
                    uses.append((recipe["name"], decision["name"], condition["type"]))
    return uses


def test_no_recipe_reads_the_request_content():
    """No keyword, domain or complexity signal anywhere: the tenant tier is
    the only input to a routing decision."""
    cfg = _sr_config(_render())
    assert [recipe["name"] for recipe in cfg["recipes"]] == [
        "default",
        "classification",
        "vision",
        "short-reasoning",
        "answer",
    ]
    assert _content_signal_uses(cfg) == []


def test_a_content_signal_in_any_recipe_is_reported():
    """The detector on a mutated copy of the rendered config: a keyword list
    and a domain rule on the auto recipe, a complexity rule on a named one."""
    cfg = _sr_config(_render())
    auto = _recipe(cfg, AUTO_RECIPE)
    auto["signals"]["keywords"] = [
        {"name": "technical", "operator": "OR", "keywords": ["algorithm"]}
    ]
    auto["signals"]["domains"] = [{"name": "technical", "labels": ["math"]}]
    auto["decisions"][0]["rules"]["conditions"] += [
        {"type": "keyword", "name": "technical"},
        {"type": "domain", "name": "technical"},
    ]
    vision = _recipe(cfg, "vision")
    vision["signals"]["complexity"] = [{"name": "hard"}]
    vision["decisions"][2]["rules"]["conditions"].append(
        {"type": "complexity", "name": "hard"}
    )
    assert _content_signal_uses(cfg) == [
        ("default", "signals", "keywords"),
        ("default", "signals", "domains"),
        ("default", "pro-default", "keyword"),
        ("default", "pro-default", "domain"),
        ("vision", "signals", "complexity"),
        ("vision", "vision-base", "complexity"),
    ]


def test_providers_are_declared_in_the_canonical_shape_the_router_loads():
    """The pinned router refuses to start on the legacy provider keys
    (``defaults.default_model``, ``defaults.reasoning_families``,
    ``models[].reasoning_family``, ``backend_refs[].type``)."""
    providers = _sr_config(_render())["providers"]
    assert providers["defaults"] == {"model": "basic-chat", "reasoning_effort": "low"}
    assert [model["name"] for model in providers["models"]] == [
        "basic-chat",
        "pro-reasoning",
    ]
    assert [model["reasoning"] for model in providers["models"]] == [
        {"family": "qwen3"},
        {"family": "qwen3"},
    ]
    assert [
        sorted(ref) for model in providers["models"] for ref in model["backend_refs"]
    ] == [["endpoint", "name", "protocol", "weight"]] * 2


def test_only_the_multimodal_student_declares_image_input():
    """The pinned router refuses a request carrying an image part with 400
    ``unsupported_capability`` unless the model it dispatches to declares
    ``image_input``; the vision recipe serves every tier from basic-chat."""
    models = _sr_config(_render())["providers"]["models"]
    assert {model["name"]: model["capabilities"] for model in models} == {
        "basic-chat": ["chat", "image_input"],
        "pro-reasoning": ["chat", "reasoning"],
    }


def test_every_decision_caches_on_exact_request_identity_only():
    """The cache is gated per-decision: a decision without the plugin never
    caches, and a decision whose plugin omits ``mode`` falls back to similarity
    matching at 0.8 - which answers one query out of another query's entry."""
    decisions = _auto_decisions(_sr_config(_render()))
    assert [decision["name"] for decision in decisions] == [
        "pro-default",
        "free-default",
        "base-default",
    ]
    assert [decision.get("plugins") for decision in decisions] == [
        [_EXACT_CACHE_PLUGIN]
    ] * len(decisions)


def test_decisions_declare_their_model_reasoning_and_admitting_tier_exactly():
    """Which catalog model each decision serves, whether it reasons, and the
    condition that admits it - a tier change is a deliberate edit here."""
    cfg = _sr_config(_render())
    decisions = _auto_decisions(cfg)
    assert [decision["name"] for decision in decisions] == [
        "pro-default",
        "free-default",
        "base-default",
    ]
    assert [decision["priority"] for decision in decisions] == [200, 100, 50]
    assert [
        [ref["model"] for ref in decision["modelRefs"]] for decision in decisions
    ] == [
        ["pro-reasoning"],
        ["basic-chat"],
        ["basic-chat"],
    ]
    assert [
        [ref["use_reasoning"] for ref in decision["modelRefs"]]
        for decision in decisions
    ] == [[True], [False], [False]]
    assert [
        [(cond["type"], cond["name"]) for cond in decision["rules"]["conditions"]]
        for decision in decisions
    ] == [
        [("authz", "pro_tier")],
        [("authz", "free_tier")],
        [("authz", "base_tier")],
    ]
    assert [decision["rules"]["operator"] for decision in decisions] == ["AND"] * 3
    assert sorted(cfg["global"]["stores"]) == ["response_cache"]


def test_the_vision_entrypoint_serves_the_multimodal_student_for_every_tier():
    """A call carrying image parts enters on cogniverse-vision; its recipe
    tests the tier only and serves basic-chat - the multimodal student - for
    every tier, because the teacher is a text-only model."""
    cfg = _sr_config(_render())
    (vision,) = [e for e in cfg["entrypoints"] if e["recipe"] == "vision"]
    assert vision == {"model_names": ["cogniverse-vision"], "recipe": "vision"}
    decisions = _recipe(cfg, "vision")["decisions"]
    assert [decision["name"] for decision in decisions] == [
        "vision-pro",
        "vision-free",
        "vision-base",
    ]
    assert [decision["priority"] for decision in decisions] == [200, 100, 50]
    assert [
        [(cond["type"], cond["name"]) for cond in decision["rules"]["conditions"]]
        for decision in decisions
    ] == [
        [("authz", "pro_tier")],
        [("authz", "free_tier")],
        [("authz", "base_tier")],
    ]
    assert [
        [(ref["model"], ref["use_reasoning"]) for ref in decision["modelRefs"]]
        for decision in decisions
    ] == [[("basic-chat", False)]] * 3
    assert [decision["plugins"] for decision in decisions] == [
        [_EXACT_CACHE_PLUGIN]
    ] * 3
    student = _chart_values()["inference"]["vllm_llm_student"]["model"]
    assert _provider_model_ids(cfg)["basic-chat"] == student


def test_the_classification_entrypoint_selects_the_tier_only_recipe():
    """A bounded-output call names this virtual model; the recipe it selects
    tests the tenant tier and nothing else, and serves basic-chat with
    reasoning off to every tier."""
    cfg = _sr_config(_render())
    assert cfg["entrypoints"] == [
        {
            "model_names": ["vllm-sr/auto", "auto", "MoM"],
            "recipe": "default",
            "default": True,
        },
        {"model_names": ["cogniverse-classification"], "recipe": "classification"},
        {"model_names": ["cogniverse-vision"], "recipe": "vision"},
        {
            "model_names": ["cogniverse-short-reasoning"],
            "recipe": "short-reasoning",
        },
        {"model_names": ["cogniverse-answer"], "recipe": "answer"},
    ]
    assert [recipe["name"] for recipe in cfg["recipes"]] == [
        "default",
        "classification",
        "vision",
        "short-reasoning",
        "answer",
    ]
    decisions = _recipe(cfg, "classification")["decisions"]
    assert [decision["name"] for decision in decisions] == [
        "classification-pro",
        "classification-free",
        "classification-base",
    ]
    assert [decision["priority"] for decision in decisions] == [200, 100, 50]
    assert [
        [(cond["type"], cond["name"]) for cond in decision["rules"]["conditions"]]
        for decision in decisions
    ] == [
        [("authz", "pro_tier")],
        [("authz", "free_tier")],
        [("authz", "base_tier")],
    ]
    assert [
        [(ref["model"], ref["use_reasoning"]) for ref in decision["modelRefs"]]
        for decision in decisions
    ] == [
        [("basic-chat", False)],
        [("basic-chat", False)],
        [("basic-chat", False)],
    ]


def test_the_short_reasoning_entrypoint_serves_each_tiers_auto_choice():
    """A short free-form call enters on cogniverse-short-reasoning. Its recipe
    tests the tier only and serves what the auto alias serves that tier: the
    teacher with reasoning on for pro, the student with reasoning off for
    free and base."""
    cfg = _sr_config(_render())
    (entry,) = [e for e in cfg["entrypoints"] if e["recipe"] == "short-reasoning"]
    assert entry == {
        "model_names": ["cogniverse-short-reasoning"],
        "recipe": "short-reasoning",
    }
    recipe = _recipe(cfg, "short-reasoning")
    decisions = recipe["decisions"]
    assert [decision["name"] for decision in decisions] == [
        "short-reasoning-pro",
        "short-reasoning-free",
        "short-reasoning-base",
    ]
    assert [decision["priority"] for decision in decisions] == [200, 100, 50]
    assert [
        [(cond["type"], cond["name"]) for cond in decision["rules"]["conditions"]]
        for decision in decisions
    ] == [
        [("authz", "pro_tier")],
        [("authz", "free_tier")],
        [("authz", "base_tier")],
    ]
    assert [
        [(ref["model"], ref["use_reasoning"]) for ref in decision["modelRefs"]]
        for decision in decisions
    ] == [
        [("pro-reasoning", True)],
        [("basic-chat", False)],
        [("basic-chat", False)],
    ]
    assert sorted(recipe["signals"]) == ["role_bindings"]
    assert [
        [(ref["model"], ref["use_reasoning"]) for ref in decision["modelRefs"]]
        for decision in _auto_decisions(cfg)
    ] == [
        [("pro-reasoning", True)],
        [("basic-chat", False)],
        [("basic-chat", False)],
    ]


def test_the_answer_entrypoint_serves_every_tier_the_teacher_with_reasoning_off():
    """A written answer enters on cogniverse-answer. Its recipe tests the tier
    only and serves pro-reasoning with reasoning off to each."""
    cfg = _sr_config(_render())
    (entry,) = [e for e in cfg["entrypoints"] if e["recipe"] == "answer"]
    assert entry == {"model_names": ["cogniverse-answer"], "recipe": "answer"}
    recipe = _recipe(cfg, "answer")
    decisions = recipe["decisions"]
    assert [decision["name"] for decision in decisions] == [
        "answer-pro",
        "answer-free",
        "answer-base",
    ]
    assert [decision["priority"] for decision in decisions] == [200, 100, 50]
    assert [
        [(cond["type"], cond["name"]) for cond in decision["rules"]["conditions"]]
        for decision in decisions
    ] == [
        [("authz", "pro_tier")],
        [("authz", "free_tier")],
        [("authz", "base_tier")],
    ]
    assert [
        [(ref["model"], ref["use_reasoning"]) for ref in decision["modelRefs"]]
        for decision in decisions
    ] == [[("pro-reasoning", False)]] * 3
    assert sorted(recipe["signals"]) == ["role_bindings"]
    assert [d["plugins"] for d in decisions] == [[_EXACT_CACHE_PLUGIN]] * 3


def test_the_short_reasoning_recipe_caches_exactly_as_the_auto_alias_does():
    cfg = _sr_config(_render())
    recipe = _recipe(cfg, "short-reasoning")
    auto_plugins = [d["plugins"] for d in _auto_decisions(cfg)]
    assert [d["plugins"] for d in recipe["decisions"]] == [[_EXACT_CACHE_PLUGIN]] * 3
    assert auto_plugins == [[_EXACT_CACHE_PLUGIN]] * 3


def test_the_classification_recipe_caches_on_exact_request_identity_only():
    """The recipe's decisions are named, so their plugins run - which is what
    naming a catalog model directly would have given up."""
    recipe = _recipe(_sr_config(_render()), "classification")
    assert [decision["plugins"] for decision in recipe["decisions"]] == [
        [_EXACT_CACHE_PLUGIN]
    ] * 3


def test_no_decision_in_any_routing_profile_matches_on_similarity():
    """Swept over every recipe: a similarity match answers one request out of
    another request's entry, so no decision may enable it."""
    cfg = _sr_config(_render())
    profiles = cfg["recipes"]
    assert len(profiles) == 5
    modes = {
        plugin["configuration"]["mode"]
        for profile in profiles
        for decision in profile["decisions"]
        for plugin in decision["plugins"]
        if plugin["type"] == "response_cache"
    }
    assert modes == {"exact"}
    thresholds = [
        plugin["configuration"].get("semantic")
        for profile in profiles
        for decision in profile["decisions"]
        for plugin in decision["plugins"]
    ]
    assert thresholds == [None] * 15


def test_the_rewrite_budget_fires_before_the_ext_proc_message_timeout():
    """Whichever deadline fires first owns the failure. The rewrite's own
    budget must be the smaller one, or a slow router surfaces as Envoy
    abandoning the ext_proc stream instead of as a degraded rewrite."""
    from cogniverse_agents.search_agent import QUERY_REWRITE_BUDGET_S

    envoys = [
        yaml.safe_load(d["data"]["envoy.yaml"])
        for d in _render()
        if d.get("kind") == "ConfigMap"
        and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-envoy"
    ]
    assert len(envoys) == 1
    message_timeouts = [
        http_filter["typed_config"]["message_timeout"]
        for listener in envoys[0]["static_resources"]["listeners"]
        for chain in listener["filter_chains"]
        for filt in chain["filters"]
        for http_filter in filt["typed_config"]["http_filters"]
        if "message_timeout" in http_filter.get("typed_config", {})
    ]
    assert message_timeouts == ["30s"]
    assert QUERY_REWRITE_BUDGET_S == 2.8
    assert QUERY_REWRITE_BUDGET_S < float(message_timeouts[0].rstrip("s"))


def test_router_image_pinned_by_digest():
    # A moving `latest` left an older image cached whose embedding runtime never
    # reached ready; the digest pin makes the deployed router reproducible.
    image = _router_image(_render())
    assert "@sha256:" in image, f"router image not digest-pinned: {image}"


def test_router_image_falls_back_to_tag_when_digest_cleared():
    # Derived from values.yaml, never a literal: a tag bump would otherwise
    # have to be restated here, and the copy that drifts is the one nobody
    # reads.
    values = yaml.safe_load((CHART_PATH / "values.yaml").read_text())
    image = values["semanticRouter"]["router"]["image"]
    fallen_back = _router_image(_render("semanticRouter.router.image.digest="))
    assert fallen_back == f"{image['repository']}:{image['tag']}"


def test_router_startup_probe_waits_on_the_metrics_listener():
    docs = _render()
    deployment = next(
        doc
        for doc in docs
        if doc.get("kind") == "Deployment"
        and doc["metadata"]["name"] == "cogniverse-semantic-router"
    )
    container = next(
        item
        for item in deployment["spec"]["template"]["spec"]["containers"]
        if item["name"] == "semantic-router"
    )
    probe = container["startupProbe"]

    assert probe["httpGet"] == {"path": "/metrics", "port": "metrics"}
    assert probe["periodSeconds"] == 10
    assert probe["failureThreshold"] == 180


def test_router_receives_the_optional_hf_token_secret():
    entries = _container_env_entries(
        _render(), "cogniverse-semantic-router", "semantic-router"
    )
    matches = [e for e in entries if e["name"] == "HF_TOKEN"]
    assert matches == [
        {
            "name": "HF_TOKEN",
            "valueFrom": {
                "secretKeyRef": {
                    "name": "hf-token",
                    "key": "HF_TOKEN",
                    "optional": True,
                }
            },
        }
    ]


def test_envoy_does_not_receive_the_hf_token_env():
    entries = _container_env_entries(
        _render(), "cogniverse-semantic-router-envoy", "envoy"
    )
    assert [e for e in entries if e["name"] == "HF_TOKEN"] == []


def test_k3s_overlay_exposes_semantic_router_envoy_on_a_nodeport():
    service = _envoy_service(_render_with_values("values.k3s.yaml"))
    assert service["spec"]["type"] == "NodePort"
    assert service["spec"]["ports"] == [
        {
            "name": "http",
            "nodePort": 28081,
            "port": 8801,
            "protocol": "TCP",
            "targetPort": "http",
        }
    ]


def _router_container(docs: list[dict]) -> dict:
    for doc in docs:
        if doc.get("kind") != "Deployment":
            continue
        name = doc["metadata"]["name"]
        if "semantic-router" in name and "envoy" not in name:
            return doc["spec"]["template"]["spec"]
    raise AssertionError("semantic-router Deployment not rendered")


def test_router_model_directory_is_backed_by_the_persistent_claim():
    """The tokenizer files the router downloads land in the claim.

    The router writes them to models/tokenizers/<model id> relative to its
    workdir, and its Hugging Face cache to HF_HOME; both paths are the claim.
    """
    pod = _router_container(_render("semanticRouter.router.persistence.enabled=true"))
    container = pod["containers"][0]

    assert [
        (mount["name"], mount["mountPath"], mount.get("subPath"))
        for mount in container["volumeMounts"]
    ] == [
        ("router-config", "/app/config.yaml", "config.yaml"),
        ("models-cache", "/models-cache", "hf"),
        ("models-cache", "/app/models", "models"),
    ]

    claims = {
        volume["name"]: volume["persistentVolumeClaim"]["claimName"]
        for volume in pod["volumes"]
        if "persistentVolumeClaim" in volume
    }
    assert claims == {"models-cache": "cogniverse-semantic-router-models"}
    assert container["args"] == ["/app/config.yaml"]
    assert [
        entry["value"] for entry in container["env"] if entry["name"] == "HF_HOME"
    ] == ["/models-cache"]


def test_router_runs_the_pinned_build_in_guaranteed_qos():
    """The image is the values' digest pin, and memory requests equal limits
    at the size a router that loads no model is given."""
    pod = _router_container(_render())
    container = pod["containers"][0]
    image = _chart_values()["semanticRouter"]["router"]["image"]
    assert container["image"] == f"{image['repository']}@{image['digest']}"
    assert (image["tag"], image["digest"]) == (
        "ab00d7a3cbd495219aefc68d6584a6f0e2ed0607",
        "sha256:fb94923d37f7c80326d99c696d90c2a01591b4679bf66615948c5b76801cdfa8",
    )
    assert container["resources"] == {
        "requests": {"cpu": "2", "memory": "512Mi"},
        "limits": {"cpu": "2", "memory": "512Mi"},
    }
    assert "securityContext" not in container
    assert "securityContext" not in pod


def _backend_protocols(cfg: dict) -> set[str]:
    return {
        ref["protocol"]
        for model in cfg["providers"]["models"]
        for ref in model["backend_refs"]
    }


class TestUpstreamScheme:
    """The router dials the upstream itself, so the scheme decides both the
    default port and the protocol it speaks.

    An https endpoint with no explicit port defaulted to :80 and protocol http.
    Envoy answers that with 'no healthy upstream' and the runtime surfaces
    litellm.ServiceUnavailableError on every LLM call.
    """

    HTTPS = "https://amit-jain--cogniverse-vllm-llm-student-inference.modal.run/v1"
    HTTP = "http://cogniverse-vllm-llm-student:8000/v1"

    def test_https_upstream_without_a_port_uses_443_and_https(self):
        cfg = _sr_config(_render(f"runtime.primaryLLM.apiBase={self.HTTPS}"))

        assert _backend_endpoints(cfg)["basic-chat"] == (
            "amit-jain--cogniverse-vllm-llm-student-inference.modal.run:443"
        )
        assert _backend_protocols(cfg) == {"http", "https"}

    def test_http_upstream_keeps_its_explicit_port_and_http(self):
        cfg = _sr_config(_render(f"runtime.primaryLLM.apiBase={self.HTTP}"))

        assert (
            _backend_endpoints(cfg)["basic-chat"] == "cogniverse-vllm-llm-student:8000"
        )
        assert _backend_protocols(cfg) == {"http"}


def _llm_upstream_cluster(docs: list[dict]) -> dict:
    for d in docs:
        if (
            d.get("kind") == "ConfigMap"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-envoy"
        ):
            envoy = yaml.safe_load(d["data"]["envoy.yaml"])
            for cluster in envoy["static_resources"]["clusters"]:
                if cluster["name"] == "llm_upstream":
                    return cluster
    raise AssertionError("llm_upstream cluster not rendered")


class TestEnvoyUpstreamTls:
    """Envoy terminates the runtime's LLM traffic and re-dials the upstream.

    Pointing it at :443 without a TLS transport socket connects in plaintext to
    a TLS listener, which Envoy reports as 'no healthy upstream'.
    """

    HTTPS = "https://amit-jain--cogniverse-vllm-llm-student-inference.modal.run/v1"
    HTTP = "http://cogniverse-vllm-llm-student:8000/v1"

    def test_https_upstream_gets_a_tls_socket_with_sni(self):
        cluster = _llm_upstream_cluster(
            _render(f"runtime.primaryLLM.apiBase={self.HTTPS}")
        )

        socket = cluster["transport_socket"]
        assert socket["name"] == "envoy.transport_sockets.tls"
        assert socket["typed_config"]["@type"] == (
            "type.googleapis.com/envoy.extensions.transport_sockets.tls.v3"
            ".UpstreamTlsContext"
        )
        assert socket["typed_config"]["sni"] == (
            "amit-jain--cogniverse-vllm-llm-student-inference.modal.run"
        )

    def test_http_upstream_has_no_tls_socket(self):
        cluster = _llm_upstream_cluster(
            _render(f"runtime.primaryLLM.apiBase={self.HTTP}")
        )

        assert "transport_socket" not in cluster


class TestModalUpstreamsShareOneConnection:
    """Modal's edge answers on six addresses and closes a connection idle for
    300 s. Round-robin over the six gave every address a sixth of the traffic,
    so a sparse caller found each one closed and paid a fresh TCP+TLS
    handshake (~0.7 s) on most calls. One logical host and HTTP/2 keep the
    traffic on one connection; nothing is sent to Modal between requests."""

    MODAL_AUTO_HTTP = {
        "envoy.extensions.upstreams.http.v3.HttpProtocolOptions": {
            "@type": "type.googleapis.com/envoy.extensions.upstreams.http.v3"
            ".HttpProtocolOptions",
            "auto_config": {"http_protocol_options": {}, "http2_protocol_options": {}},
        }
    }

    def test_a_modal_upstream_is_one_logical_host_negotiating_http2(self):
        docs = _render_with_values(
            "values.k3s.yaml", "values.modal-llm.yaml", set_args=(TEACHER_ANSWERS,)
        )
        for name in ("llm_upstream", "llm_teacher"):
            cluster = _envoy_cluster(docs, name)
            assert cluster["type"] == "LOGICAL_DNS"
            assert cluster["typed_extension_protocol_options"] == self.MODAL_AUTO_HTTP
            assert sorted(cluster) == [
                "lb_policy",
                "load_assignment",
                "name",
                "transport_socket",
                "type",
                "typed_extension_protocol_options",
            ]

    def test_envoy_runs_one_worker_so_every_call_shares_one_pool(self):
        """Envoy keeps a connection pool per worker and starts a worker per host
        core whatever its CPU limit: the cluster's ran 32 workers, so calls on
        different client connections each opened their own upstream one."""
        docs = _render()
        (deployment,) = [
            doc
            for doc in docs
            if doc.get("kind") == "Deployment"
            and doc["metadata"]["name"] == "cogniverse-semantic-router-envoy"
        ]
        (container,) = deployment["spec"]["template"]["spec"]["containers"]
        assert container["args"] == [
            "-c",
            "/etc/envoy/envoy.yaml",
            "--service-cluster",
            "cogniverse-sr",
            "--concurrency",
            "1",
        ]
        assert container["resources"]["limits"]["cpu"] == "1"

    def test_an_in_cluster_upstream_keeps_per_address_balancing_over_http1(self):
        docs = _render()
        for name in ("llm_upstream", "llm_teacher"):
            cluster = _envoy_cluster(docs, name)
            assert cluster["type"] == "STRICT_DNS"
            assert sorted(cluster) == ["lb_policy", "load_assignment", "name", "type"]


def _runtime_config(docs: list[dict]) -> dict:
    for d in docs:
        if (
            d.get("kind") == "ConfigMap"
            and d.get("metadata", {}).get("name") == "cogniverse-config"
        ):
            return json.loads(d["data"]["config.json"])
    raise AssertionError("cogniverse-config ConfigMap not rendered")


class TestStudentEndpointFollowsTheOverride:
    """Every consumer of the student model must reach it where it is served.

    ``llmStudentEndpoint`` built the in-cluster Service URL unconditionally, so
    with the student on Modal the ingestion pipeline's VLM description strategy
    dialled a Service that no longer exists and failed with
    NameResolutionError on cogniverse-vllm-llm-student.
    """

    MODAL = "https://amit-jain--cogniverse-vllm-llm-student-inference.modal.run/v1"

    STUDENT_KEYS = ("vlm_endpoint", "base_url")

    def _student_urls(self, cfg: dict) -> set[str]:
        """Every endpoint any consumer would use to reach the student model.

        Walked recursively rather than by a fixed path, so a new consumer added
        anywhere in the config is covered instead of silently missed.
        """
        found: set[str] = set()

        def walk(node, model_hint=None):
            if isinstance(node, dict):
                hint = node.get("model", model_hint)
                for key, value in node.items():
                    if key in self.STUDENT_KEYS and isinstance(value, str):
                        if "student" in value or value == self.MODAL:
                            found.add(value)
                    else:
                        walk(value, hint)
            elif isinstance(node, list):
                for item in node:
                    walk(item, model_hint)

        walk(cfg)
        return found

    def test_override_reaches_every_student_consumer(self):
        cfg = _runtime_config(_render(f"runtime.primaryLLM.apiBase={self.MODAL}"))

        assert self._student_urls(cfg) == {self.MODAL}

    def test_without_an_override_they_stay_in_cluster(self):
        cfg = _runtime_config(_render())

        assert self._student_urls(cfg) == {"http://cogniverse-vllm-llm-student:8000/v1"}


class TestConfigChangeRollsThePods:
    """Envoy and the router read their ConfigMaps at startup only.

    Their images are pinned, so a pure config change produced an identical pod
    spec, kubectl saw nothing to roll, and the pods kept serving the config they
    booted with. A TLS/port fix sat correct in the ConfigMap for two runs while
    a 19-hour-old Envoy kept answering 'no healthy upstream'.
    """

    ROUTER = "cogniverse-semantic-router"
    ENVOY = "cogniverse-semantic-router-envoy"

    def _annotations(self, docs: list[dict], name: str) -> dict:
        for d in docs:
            if d.get("kind") == "Deployment" and d["metadata"]["name"] == name:
                return d["spec"]["template"]["metadata"].get("annotations") or {}
        raise AssertionError(f"{name} Deployment not rendered")

    def test_both_router_pods_carry_a_config_checksum(self):
        docs = _render()

        for name in (self.ROUTER, self.ENVOY):
            annotations = self._annotations(docs, name)
            assert "cogniverse.io/router-config-checksum" in annotations, name
            assert len(annotations["cogniverse.io/router-config-checksum"]) == 64, name

    def test_a_config_change_changes_the_checksum(self):
        before = _render()
        after = _render(
            "runtime.primaryLLM.apiBase=https://changed.example.modal.run/v1"
        )

        for name in (self.ROUTER, self.ENVOY):
            assert (
                self._annotations(before, name)["cogniverse.io/router-config-checksum"]
                != self._annotations(after, name)[
                    "cogniverse.io/router-config-checksum"
                ]
            ), name

    def test_an_unrelated_change_leaves_the_checksum_alone(self):
        before = _render()
        after = _render("runtime.replicaCount=2")

        for name in (self.ROUTER, self.ENVOY):
            assert (
                self._annotations(before, name)["cogniverse.io/router-config-checksum"]
                == self._annotations(after, name)[
                    "cogniverse.io/router-config-checksum"
                ]
            ), name


def _llm_route(docs: list[dict]) -> dict:
    for d in docs:
        if (
            d.get("kind") == "ConfigMap"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-envoy"
        ):
            envoy = yaml.safe_load(d["data"]["envoy.yaml"])
            for listener in envoy["static_resources"]["listeners"]:
                for chain in listener["filter_chains"]:
                    for filt in chain["filters"]:
                        cfg = filt["typed_config"]
                        for vhost in cfg["route_config"]["virtual_hosts"]:
                            for route in vhost["routes"]:
                                if route["route"].get("cluster") == "llm_upstream":
                                    return route["route"]
    raise AssertionError("llm_upstream route not rendered")


class TestUpstreamHostHeader:
    """Modal routes by Host header, not by path.

    Envoy forwarded the client's authority (the in-cluster envoy Service name),
    which Modal answered with 'modal-http: invalid function call' - surfaced as
    litellm NotFoundError on every agent call.
    """

    HTTPS = "https://amit-jain--cogniverse-vllm-llm-student-inference.modal.run/v1"
    HTTP = "http://cogniverse-vllm-llm-student:8000/v1"

    def test_external_upstream_rewrites_the_host_header(self):
        route = _llm_route(_render(f"runtime.primaryLLM.apiBase={self.HTTPS}"))

        assert route["auto_host_rewrite"] is True

    def test_in_cluster_upstream_leaves_the_host_alone(self):
        route = _llm_route(_render(f"runtime.primaryLLM.apiBase={self.HTTP}"))

        assert "auto_host_rewrite" not in route


def _envoy_hcm(docs: list[dict]) -> dict:
    for d in docs:
        if (
            d.get("kind") == "ConfigMap"
            and d.get("metadata", {}).get("name") == "cogniverse-semantic-router-envoy"
        ):
            envoy = yaml.safe_load(d["data"]["envoy.yaml"])
            listener = envoy["static_resources"]["listeners"][0]
            return listener["filter_chains"][0]["filters"][0]["typed_config"]
    raise AssertionError("envoy HCM not found")


def test_envoy_access_log_names_the_reason_for_every_local_reply():
    """A proxy-emitted status (413, 504, 503) is attributable from the pod log
    alone: the access log carries Envoy's own reason string and both byte
    counts, so a rejection never has to be reconstructed from the client."""
    hcm = _envoy_hcm(_render())
    logs = hcm["access_log"]
    assert len(logs) == 1, logs
    typed = logs[0]["typed_config"]
    assert typed["@type"].endswith("StdoutAccessLog"), typed
    fields = typed["log_format"]["json_format"]
    assert fields == {
        "ts": "%START_TIME%",
        "method": "%REQ(:METHOD)%",
        "path": "%REQ(X-ENVOY-ORIGINAL-PATH?:PATH)%",
        "status": "%RESPONSE_CODE%",
        "reason": "%RESPONSE_CODE_DETAILS%",
        "flags": "%RESPONSE_FLAGS%",
        "bytes_received": "%BYTES_RECEIVED%",
        "bytes_sent": "%BYTES_SENT%",
        "duration_ms": "%DURATION%",
        "upstream": "%UPSTREAM_HOST%",
        "cluster": "%UPSTREAM_CLUSTER%",
        "request_id": "%REQ(X-REQUEST-ID)%",
    }, fields


@pytest.mark.parametrize("ttl,capacity", [(3600, 1024), (17, 9)])
def test_rendered_lm_cache_bounds_follow_chart_values(ttl, capacity):
    docs = _render(
        f"semanticRouter.router.responseCache.ttlSeconds={ttl}",
        f"semanticRouter.router.responseCache.maxEntries={capacity}",
    )
    bounds = _runtime_config(docs)["semantic_router"]
    assert bounds == {
        "response_cache_ttl_seconds": ttl,
        "response_cache_max_entries": capacity,
    }
