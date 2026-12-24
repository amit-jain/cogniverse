"""The standalone workflow templates run in the deployed runtime's image.

``workflows/tenant-provisioning.yaml`` and ``workflows/video-ingestion.yaml``
are static files, so they read the image from a ConfigMap the chart writes.
"""

import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"
WORKFLOWS = ("tenant-provisioning.yaml", "video-ingestion.yaml")

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _render(*args: str, namespace: str = "cogniverse") -> list[dict]:
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "--namespace",
            namespace,
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


def _named(docs: list[dict], kind: str, name: str) -> list[dict]:
    return [d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name]


def _template(workflow: str) -> dict:
    documents = yaml.safe_load_all((REPO_ROOT / "workflows" / workflow).read_text())
    (template,) = [d for d in documents if d and d["kind"] == "WorkflowTemplate"]
    return template


def _image_reference(workflow: str) -> dict:
    (parameter,) = [
        p
        for p in _template(workflow)["spec"]["arguments"]["parameters"]
        if p["name"] == "runtime-image"
    ]
    return parameter


@pytest.mark.parametrize("backend", ["cpu", "cuda", "rocm"])
@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_the_image_parameter_reads_the_runtime_deployments_image(workflow, backend):
    docs = _render(
        "-f",
        str(CHART_PATH / "values.k3s.yaml"),
        "--set",
        f"runtime.backend={backend}",
        "--set",
        f"runtime.imagesByBackend.{backend}.tag=9.9.9-{backend}",
    )
    (runtime,) = _named(docs, "Deployment", "cogniverse-runtime")
    deployed = runtime["spec"]["template"]["spec"]["containers"][0]["image"]
    reference = _image_reference(workflow)

    assert reference == {
        "name": "runtime-image",
        "valueFrom": {
            "configMapKeyRef": {
                "name": "cogniverse-workflow-runtime-image",
                "key": "runtime-image",
            }
        },
    }
    source = reference["valueFrom"]["configMapKeyRef"]
    (config_map,) = _named(docs, "ConfigMap", source["name"])
    assert deployed == f"cogniverse/runtime-{backend}:9.9.9-{backend}"
    assert config_map["data"] == {source["key"]: deployed}
    # Argo reads parameters only from ConfigMaps labelled as such.
    assert (
        config_map["metadata"]["labels"]["workflows.argoproj.io/configmap-type"]
        == "Parameter"
    )


def test_no_image_config_map_without_argo():
    docs = _render("--set", "argo.enabled=false")

    assert _named(docs, "ConfigMap", "cogniverse-workflow-runtime-image") == []


def test_video_ingestion_uploads_the_claims_videos_through_the_runtime():
    docs = _render("-f", str(CHART_PATH / "values.k3s.yaml"))
    spec = _template("video-ingestion.yaml")["spec"]
    (step,) = spec["templates"]
    values = {p["name"]: p.get("value") for p in spec["arguments"]["parameters"]}

    assert spec["entrypoint"] == step["name"] == "ingest-videos"
    assert step["container"]["image"] == "{{workflow.parameters.runtime-image}}"
    assert step["container"]["command"] == [
        "python",
        "-m",
        "cogniverse_runtime.upload_videos",
    ]
    assert values == {
        "runtime-image": None,
        "runtime-url": "http://cogniverse-runtime:8000",
        "videos-claim": None,
        "video-dir": ".",
        "tenant-id": None,
        "profiles": "",
        "max-workers": "4",
    }
    assert spec["volumes"] == [
        {
            "name": "videos",
            "persistentVolumeClaim": {
                "claimName": "{{workflow.parameters.videos-claim}}",
                "readOnly": True,
            },
        }
    ]
    assert step["container"]["volumeMounts"] == [
        {"name": "videos", "mountPath": "/videos", "readOnly": True}
    ]
    # The account and Service the file names are the chart's own.
    (service,) = _named(docs, "Service", "cogniverse-runtime")
    assert [port["port"] for port in service["spec"]["ports"]] == [8000]
    assert len(_named(docs, "ServiceAccount", spec["serviceAccountName"])) == 1


def test_the_uploader_accepts_the_arguments_the_workflow_passes(tmp_path, capsys):
    from cogniverse_runtime import upload_videos

    spec = _template("video-ingestion.yaml")["spec"]
    given = {"tenant-id": "acme", "videos-claim": "acme-videos"}
    args = " ".join(spec["templates"][0]["container"]["args"])
    for parameter in spec["arguments"]["parameters"]:
        name = parameter["name"]
        args = args.replace(
            f"{{{{workflow.parameters.{name}}}}}",
            given.get(name, parameter.get("value", "")),
        )
    args = args.replace("/videos/", f"{tmp_path}/")

    assert upload_videos.main(args.split(" ")) == 1
    assert capsys.readouterr().err == (f"Upload failed: {tmp_path} holds no video\n")


@pytest.mark.parametrize("namespace", ["cogniverse", "search-prod"])
def test_sandboxes_call_back_to_the_gateway_of_their_release(namespace):
    docs = _render(
        "--set", "runtime.sandbox.inCluster.enabled=true", namespace=namespace
    )
    (gateway,) = [
        d
        for d in docs
        if d["kind"] == "StatefulSet" and "openshell" in d["metadata"]["name"]
    ]
    env = {
        e["name"]: e.get("value")
        for e in gateway["spec"]["template"]["spec"]["containers"][0]["env"]
    }

    assert env["OPENSHELL_GRPC_ENDPOINT"] == (
        f"https://openshell.{namespace}.svc.cluster.local:8080"
    )
