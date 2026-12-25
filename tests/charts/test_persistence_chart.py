"""Chart tests for the prod-persistence stack — PVC-backed HF cache, the
MinIO mirror init container, the populate Job, and nightly DR snapshot
CronWorkflows for vespa + phoenix.

The chart supports three model-cache volume modes that must coexist:

* ``hostStorage.enabled=true`` (dev) — single hostPath bind-mount shared
  by every pod. Lets ``cogniverse cluster create`` mount a host directory
  so model downloads survive pod restarts on the local k3d cluster.
* ``hfCache.persistence.enabled=true`` (prod) — one PVC per pod, with an
  init container that pre-warms the cache via ``snapshot_download``.
* default (legacy) — anonymous emptyDir hostPath fallback. Pods download
  from HF Hub on cold start every time.

Persistence mode also has an optional MinIO sub-mode that runs an extra
init container to mirror models from a MinIO bucket BEFORE
``snapshot_download`` so air-gapped clusters never reach out to HF Hub.

These tests pin the wiring so a refactor of any of those templates can't
silently break the others.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"

pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None,
    reason="helm CLI not installed — chart tests require helm",
)


def _render(*set_args: str) -> list[dict]:
    cmd = ["helm", "template", "cogniverse", str(CHART_PATH)]
    # The chart fail-fasts if qualityMonitor.tenantId is empty; supply a
    # placeholder so persistence wiring is the only variable under test.
    cmd.extend(["--set", "runtime.qualityMonitor.tenantId=test-tenant"])
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AssertionError(
            f"helm template failed (exit {result.returncode}):\n{result.stderr}"
        )
    return [d for d in yaml.safe_load_all(result.stdout) if d is not None]


def _by_kind(docs: list[dict], kind: str) -> list[dict]:
    return [d for d in docs if d.get("kind") == kind]


def _named(docs: list[dict], kind: str, name: str) -> dict | None:
    for d in _by_kind(docs, kind):
        if d.get("metadata", {}).get("name") == name:
            return d
    return None


def _model_cache_volume(pod_spec: dict) -> dict:
    for v in pod_spec.get("volumes", []):
        if v["name"] == "model-cache":
            return v
    raise AssertionError("model-cache volume not found in pod spec")


def _container(pod_spec: dict, name: str) -> dict | None:
    for c in pod_spec.get("containers", []) + pod_spec.get("initContainers", []):
        if c["name"] == name:
            return c
    return None


def _runtime_pod_spec(docs: list[dict]) -> dict:
    for d in _by_kind(docs, "Deployment"):
        labels = d.get("metadata", {}).get("labels", {})
        if labels.get("app.kubernetes.io/component") == "runtime":
            return d["spec"]["template"]["spec"]
    raise AssertionError("runtime Deployment not found")


def _inference_pod_specs(docs: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for d in _by_kind(docs, "Deployment"):
        labels = d.get("metadata", {}).get("labels", {})
        component = labels.get("app.kubernetes.io/component", "")
        if component.startswith("inference-"):
            out[component.removeprefix("inference-")] = d["spec"]["template"]["spec"]
    return out


# Default-enabled inference services that load Hub weights. GLiNER serves an
# ONNX export baked into its image, so it has nothing to warm.
_WARMED_BY_DEFAULT = {
    "vllm_asr",
    "vllm_llm_student",
    "vllm_llm_teacher",
    "vllm_omni_embed",
}


def _warm_containers(docs: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name, spec in _inference_pod_specs(docs).items():
        warm = _container(spec, "model-warm")
        if warm is not None:
            out[name] = warm
    return out


def test_default_mode_uses_legacy_hostpath_and_no_pvcs():
    docs = _render()
    runtime = _runtime_pod_spec(docs)
    vol = _model_cache_volume(runtime)
    assert "hostPath" in vol, "default mode should use hostPath fallback"

    pvcs = [
        d
        for d in _by_kind(docs, "PersistentVolumeClaim")
        if d.get("metadata", {}).get("labels", {}).get("app.kubernetes.io/component")
        == "hf-cache"
    ]
    assert pvcs == [], "default mode should not create hf-cache PVCs"


def test_default_mode_warms_hub_weights_from_each_pods_own_image():
    """The servers run with HF_HUB_OFFLINE in every cache mode, so the legacy
    hostPath cache is warmed too, from the server's own image: no other image
    is pulled, and a runtime release leaves the pod template unchanged."""
    docs = _render()
    specs = _inference_pod_specs(docs)
    warm = _warm_containers(docs)
    assert sorted(warm) == sorted(_WARMED_BY_DEFAULT)
    assert sorted(specs) == sorted(_WARMED_BY_DEFAULT | {"gliner"})
    for name, container in warm.items():
        assert container["image"] == specs[name]["containers"][0]["image"], name
        assert [c["name"] for c in specs[name]["initContainers"]] == ["model-warm"]


def test_host_storage_mode_uses_hostpath_bind_mount():
    docs = _render(
        "hostStorage.enabled=true",
        "hostStorage.path=/var/lib/cogniverse",
    )
    runtime = _runtime_pod_spec(docs)
    vol = _model_cache_volume(runtime)
    assert "hostPath" in vol
    assert vol["hostPath"]["path"].startswith("/var/lib/cogniverse"), (
        f"hostStorage mode should mount under the configured path, got {vol}"
    )


def test_host_storage_mode_does_not_create_pvcs():
    docs = _render("hostStorage.enabled=true")
    pvcs = [
        d
        for d in _by_kind(docs, "PersistentVolumeClaim")
        if d.get("metadata", {}).get("labels", {}).get("app.kubernetes.io/component")
        == "hf-cache"
    ]
    assert pvcs == []


def test_persistence_mode_creates_pvc_per_pod():
    docs = _render(
        "hfCache.persistence.enabled=true",
        "hfCache.persistence.size=100Gi",
    )
    pvcs = {
        d["metadata"]["name"]: d
        for d in _by_kind(docs, "PersistentVolumeClaim")
        if d.get("metadata", {}).get("labels", {}).get("app.kubernetes.io/component")
        == "hf-cache"
    }
    # Runtime + ingestor + each enabled inference svc each get their own PVC.
    assert "cogniverse-runtime-model-cache" in pvcs
    assert "cogniverse-ingestor-model-cache" in pvcs
    assert "cogniverse-vllm-omni-embed-model-cache" in pvcs
    assert "cogniverse-vllm-asr-model-cache" in pvcs

    runtime_pvc = pvcs["cogniverse-runtime-model-cache"]
    assert runtime_pvc["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert runtime_pvc["spec"]["resources"]["requests"]["storage"] == "100Gi"


def test_persistence_mode_runtime_pod_uses_pvc_volume():
    docs = _render("hfCache.persistence.enabled=true")
    runtime = _runtime_pod_spec(docs)
    vol = _model_cache_volume(runtime)
    assert "persistentVolumeClaim" in vol, (
        f"runtime pod should reference PVC in persistence mode, got {vol}"
    )
    assert vol["persistentVolumeClaim"]["claimName"] == "cogniverse-runtime-model-cache"


def test_persistence_mode_inference_pods_use_their_own_pvc():
    docs = _render("hfCache.persistence.enabled=true")
    specs = _inference_pod_specs(docs)
    assert specs, "expected at least one inference Deployment"
    for name, spec in specs.items():
        vol = _model_cache_volume(spec)
        assert "persistentVolumeClaim" in vol, (
            f"inference {name} should reference its own PVC, got {vol}"
        )
        # PVC name follows ``cogniverse-<svc-kebab>-model-cache``.
        kebab = name.replace("_", "-")
        assert vol["persistentVolumeClaim"]["claimName"] == (
            f"cogniverse-{kebab}-model-cache"
        ), (
            f"inference {name} PVC ref should target its own claim, "
            f"got {vol['persistentVolumeClaim']['claimName']}"
        )


def test_model_warm_without_minio_runs_from_the_server_image():
    """Without the MinIO mirror the warm needs only huggingface_hub, which
    every model server image ships; only the mirror needs the runtime
    image's boto3."""
    docs = _render("hfCache.persistence.enabled=true")
    specs = _inference_pod_specs(docs)
    warm = _warm_containers(docs)
    assert sorted(warm) == sorted(_WARMED_BY_DEFAULT)
    for name, container in warm.items():
        assert container["image"] == specs[name]["containers"][0]["image"], name


def test_model_warm_runs_python_directly_not_through_a_shell():
    """The images' /bin/sh differs (vllm-rocm's is dash, which rejects
    bash-only options such as ``pipefail``); the warm runs no shell at all."""
    docs = _render("hfCache.persistence.enabled=true")
    warm = _warm_containers(docs)
    assert sorted(warm) == sorted(_WARMED_BY_DEFAULT)
    for name, container in warm.items():
        assert container["command"] == ["python3", "-c"], name
        assert len(container["args"]) == 1, name
        assert "pipefail" not in container["args"][0], name


def test_persistence_mode_inference_pods_have_model_warm_init():
    docs = _render("hfCache.persistence.enabled=true")
    warm = _warm_containers(docs)
    assert sorted(warm) == sorted(_WARMED_BY_DEFAULT)
    for name, container in warm.items():
        script = container["args"][-1]
        # The cache is consulted offline first; only a miss reaches the Hub.
        local = script.index("local_files_only=True")
        fetch = script.index(
            "path = snapshot_download(repo_id=model, revision=revision)"
        )
        assert local < fetch, name
        # init container must mount the same PVC the runtime container uses.
        mounts = {m["name"]: m["mountPath"] for m in container.get("volumeMounts", [])}
        assert mounts == {"model-cache": "/root/.cache/huggingface"}, name


def test_persistence_mode_without_minio_omits_minio_env_and_no_job():
    """Without minio mode, the single model-warm init must not carry MINIO_*
    env (so the script skips the mirror branch) and the populate Job must
    not render."""
    docs = _render("hfCache.persistence.enabled=true")
    warm_containers = _warm_containers(docs)
    assert sorted(warm_containers) == sorted(_WARMED_BY_DEFAULT)
    for name, warm in warm_containers.items():
        env_names = {e["name"] for e in warm.get("env", [])}
        assert "MINIO_ENDPOINT" not in env_names, (
            f"{name}: model-warm must not carry MINIO_* env when minio disabled, "
            f"got {env_names}"
        )
    populate = _named(docs, "Job", "cogniverse-hf-cache-minio-populate")
    assert populate is None


def test_minio_mode_injects_minio_env_into_model_warm():
    """A single init container handles both paths: try MinIO tarball
    mirror, fall back to snapshot_download. When MinIO mode is on the
    init must carry MINIO_* env so the script knows to try the mirror."""
    docs = _render(
        "hfCache.persistence.enabled=true",
        "hfCache.persistence.minio.enabled=true",
        "hfCache.persistence.minio.existingSecret=cogniverse-minio",
        "hfCache.persistence.minio.models[0]=hf-internal-testing/tiny-random-bert",
    )
    specs = _inference_pod_specs(docs)
    assert sorted(specs) == sorted(_WARMED_BY_DEFAULT | {"gliner"})
    assert "initContainers" not in specs["gliner"]
    for name in sorted(_WARMED_BY_DEFAULT):
        spec = specs[name]
        init_names = [c["name"] for c in spec.get("initContainers", [])]
        assert init_names == ["model-warm"], (
            f"inference {name} should have a single ``model-warm`` init "
            f"(combined mirror + snapshot_download), got {init_names}"
        )
        warm = _container(spec, "model-warm")
        env = {e["name"]: e for e in warm.get("env", [])}
        assert "MINIO_ENDPOINT" in env
        assert "MINIO_BUCKET" in env
        assert env["MINIO_ACCESS_KEY"]["valueFrom"]["secretKeyRef"]["key"] == "rootUser"


def test_minio_mode_creates_populate_job_with_helm_hooks():
    docs = _render(
        "hfCache.persistence.enabled=true",
        "hfCache.persistence.minio.enabled=true",
        "hfCache.persistence.minio.existingSecret=cogniverse-minio",
        "hfCache.persistence.minio.models[0]=hf-internal-testing/tiny-random-bert",
    )
    populate = _named(docs, "Job", "cogniverse-hf-cache-minio-populate")
    assert populate is not None, "MinIO populate Job must render"
    annotations = populate["metadata"].get("annotations", {})
    assert "post-install" in annotations.get("helm.sh/hook", "")
    assert "post-upgrade" in annotations.get("helm.sh/hook", "")


def test_minio_mode_without_models_skips_populate_job():
    """Operators may enable minio mode but defer model selection. The populate
    Job is gated on a non-empty models list — wiring it without inputs would
    schedule a no-op pod every helm upgrade."""
    docs = _render(
        "hfCache.persistence.enabled=true",
        "hfCache.persistence.minio.enabled=true",
        "hfCache.persistence.minio.existingSecret=cogniverse-minio",
    )
    populate = _named(docs, "Job", "cogniverse-hf-cache-minio-populate")
    assert populate is None


def test_backup_disabled_by_default_renders_no_workflows():
    docs = _render()
    cws = [
        d
        for d in _by_kind(docs, "CronWorkflow")
        if d.get("metadata", {}).get("labels", {}).get("app.kubernetes.io/component")
        == "backup"
    ]
    assert cws == [], "backup CronWorkflows must not render when disabled"


def test_backup_enabled_defaults_to_vespa_and_phoenix():
    """Default backup set covers vespa (kubectl-exec into the source pod)
    AND phoenix (pg_dump of the database its rows actually live in)."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
    )
    names = sorted(
        d["metadata"]["name"]
        for d in _by_kind(docs, "CronWorkflow")
        if d.get("metadata", {}).get("labels", {}).get("app.kubernetes.io/component")
        == "backup"
    )
    assert names == ["cogniverse-backup-phoenix", "cogniverse-backup-vespa"]


def test_phoenix_backup_dumps_the_database_and_mounts_assets_read_only():
    """Phoenix's traces, datasets and annotations live in phoenix-postgres,
    so the snapshot is a pg_dump of that database plus the working
    directory it mounts read-only — no exec into the distroless pod."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
        "hostStorage.enabled=true",
    )
    cw = _named(docs, "CronWorkflow", "cogniverse-backup-phoenix")
    vols = cw["spec"]["workflowSpec"]["volumes"]
    assert vols == [
        {
            "name": "source",
            "hostPath": {"path": "/host-data/phoenix", "type": "Directory"},
        }
    ]

    dump = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "dump"
    )
    assert dump["container"]["image"] == "postgres:16.10-alpine"
    env = {e["name"]: e for e in dump["container"]["env"]}
    assert {
        k: env[k]["value"] for k in ("PGHOST", "PGPORT", "PGUSER", "PGDATABASE")
    } == {
        "PGHOST": "cogniverse-phoenix-postgres",
        "PGPORT": "5432",
        "PGUSER": "phoenix",
        "PGDATABASE": "phoenix",
    }
    assert env["PGPASSWORD"]["valueFrom"]["secretKeyRef"] == {
        "name": "cogniverse-phoenix-postgres-auth",
        "key": "password",
    }
    assert dump["container"]["volumeMounts"] == [
        {"name": "stage", "mountPath": "/stage"},
        {"name": "source", "mountPath": "/source", "readOnly": True},
    ]
    assert dump["container"]["command"] == ["sh", "-c"]

    # The snapshot is a database dump plus the assets, and it only takes the
    # name the upload step globs once both halves are written.
    (script,) = dump["container"]["args"]
    assert "pg_dump --format=custom --no-owner --no-privileges" in script
    assert 'pg_restore --list "$WORK/database.dump" > "$WORK/database.list"' in script
    assert (
        'tar -cf "$WORK/working-assets.tar" --exclude=./phoenix.db \\\n'
        "  --exclude=./phoenix.db-wal --exclude=./phoenix.db-shm -C /source .\n"
    ) in script
    assert 'mv "$WORK/archive.tar" "/stage/phoenix-$STAMP.tar"' in script

    upload = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "upload"
    )
    assert (
        'mc cp /stage/phoenix-*.tar "dest/$MINIO_BUCKET/phoenix/"'
        in (upload["container"]["args"][0])
    )

    # The vespa sibling is untouched: it still tars out of the live pod.
    vespa = _named(docs, "CronWorkflow", "cogniverse-backup-vespa")
    vespa_dump = next(
        t for t in vespa["spec"]["workflowSpec"]["templates"] if t["name"] == "dump"
    )
    assert vespa_dump["container"]["image"] == "alpine/k8s:1.31.2"
    assert cw["spec"]["concurrencyPolicy"] == "Forbid"


def test_phoenix_backup_uses_the_phoenix_claim_when_hoststorage_is_off():
    """Cloud operators run phoenix on its own claim; the asset half of the
    snapshot follows that claim instead of a host directory."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
        "hostStorage.enabled=false",
    )
    cw = _named(docs, "CronWorkflow", "cogniverse-backup-phoenix")
    assert cw["spec"]["workflowSpec"]["volumes"] == [
        {
            "name": "source",
            "persistentVolumeClaim": {
                "claimName": "data-cogniverse-phoenix-0",
                "readOnly": True,
            },
        }
    ]


def test_role_only_renders_when_a_service_uses_kubectl_exec():
    """If no service uses kubectl-exec, no pods/exec privilege is
    needed → don't render the Role/RoleBinding (least privilege)."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
        # Override services to phoenix-only (pg_dump, no exec).
        "hostStorage.backup.services[0].name=phoenix",
        "hostStorage.backup.services[0].mode=postgres",
        "hostStorage.backup.services[0].hostPath=/host-data/phoenix",
    )
    role = _named(docs, "Role", "cogniverse-backup-exec")
    assert role is None, "no service uses kubectl-exec → pods/exec Role must not render"


def test_backup_services_list_is_configurable():
    """Operator can extend the backup set to any pod that ships ``tar``."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
        "hostStorage.backup.services[0].name=vespa",
        "hostStorage.backup.services[0].dataPath=/opt/vespa/var",
        "hostStorage.backup.services[0].podLabel=app.kubernetes.io/component=vespa",
        "hostStorage.backup.services[1].name=redis",
        "hostStorage.backup.services[1].dataPath=/data",
        "hostStorage.backup.services[1].podLabel=app.kubernetes.io/component=redis",
    )
    names = sorted(
        d["metadata"]["name"]
        for d in _by_kind(docs, "CronWorkflow")
        if d.get("metadata", {}).get("labels", {}).get("app.kubernetes.io/component")
        == "backup"
    )
    assert names == ["cogniverse-backup-redis", "cogniverse-backup-vespa"]


def test_backup_workflow_dump_step_targets_configured_data_path_and_label():
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
    )
    vespa = _named(docs, "CronWorkflow", "cogniverse-backup-vespa")
    assert vespa["metadata"]["labels"]["app.kubernetes.io/component"] == "backup"

    def _dump_args(cw: dict) -> str:
        for tmpl in cw["spec"]["workflowSpec"]["templates"]:
            if tmpl["name"] == "dump":
                return tmpl["container"]["args"][-1]
        raise AssertionError("dump template not found")

    args = _dump_args(vespa)
    assert "/opt/vespa/var" in args
    assert "app.kubernetes.io/component=vespa" in args


def test_vespa_backup_image_executes_rendered_shell_and_kubectl():
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
    )
    vespa = _named(docs, "CronWorkflow", "cogniverse-backup-vespa")
    assert vespa["metadata"]["labels"]["app.kubernetes.io/component"] == "backup"
    dump = next(
        template
        for template in vespa["spec"]["workflowSpec"]["templates"]
        if template["name"] == "dump"
    )["container"]

    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            dump["command"][0],
            dump["image"],
            "-c",
            (
                'test -x "$(command -v sh)" && '
                'test -x "$(command -v kubectl)" && '
                "printf 'backup-tools-ready\\n'"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, (
        f"{dump['image']} cannot execute the rendered {dump['command']}: "
        f"{result.stderr}"
    )
    assert result.stdout == "backup-tools-ready\n"


def test_backup_inner_subkeys_default_when_only_enabled_is_set():
    """Regression: ``helm upgrade --reuse-values --set hostStorage.backup.enabled=true``
    overlays only the operator's --set on top of stored values; chart defaults
    from values.yaml don't reapply. The rendered CronWorkflow must therefore
    supply its own defaults for bucket/schedule/retainLast or it ships with
    null env vars that the upload step would reject."""
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
        # Replace the entire backup block so chart defaults from values.yaml
        # do NOT apply to inner subkeys; only ``enabled`` + ``existingSecret``
        # are present, matching what ``--reuse-values`` from a release where
        # the backup block didn't exist would overlay.
        "--set-json",
        'hostStorage.backup={"enabled":true,"s3":{"existingSecret":"cogniverse-minio"}}',
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"helm template failed:\n{result.stderr}"
    docs = [d for d in yaml.safe_load_all(result.stdout) if d is not None]
    cw = _named(docs, "CronWorkflow", "cogniverse-backup-vespa")
    assert cw is not None
    assert cw["spec"]["schedule"], "schedule must default, not be empty"
    upload = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "upload"
    )
    env = {e["name"]: e.get("value") for e in upload["container"]["env"]}
    assert env["MINIO_BUCKET"], (
        f"MINIO_BUCKET must default, got {env['MINIO_BUCKET']!r}"
    )
    assert env["RETAIN_LAST"], f"RETAIN_LAST must default, got {env['RETAIN_LAST']!r}"


def test_pvc_inner_subkeys_default_when_only_enabled_is_set():
    """Regression: ``helm upgrade --reuse-values --set hfCache.persistence.enabled=true``
    overlays only the operator's --set on top of stored values; chart defaults
    from values.yaml don't reapply. The rendered PVCs must therefore supply
    their own defaults for accessMode/size or the apply fails with
    ``spec.accessModes: Unsupported value: ""``."""
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
        # Replace the entire persistence block so chart defaults from
        # values.yaml do NOT apply to inner subkeys; only ``enabled`` is
        # present, matching what ``--reuse-values`` would overlay.
        "--set-json",
        'hfCache.persistence={"enabled":true}',
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"helm template failed:\n{result.stderr}"
    docs = [d for d in yaml.safe_load_all(result.stdout) if d is not None]
    runtime_pvc = _named(
        docs, "PersistentVolumeClaim", "cogniverse-runtime-model-cache"
    )
    assert runtime_pvc is not None, "PVC must render with only enabled=true"
    assert runtime_pvc["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert runtime_pvc["spec"]["resources"]["requests"]["storage"], (
        "size must default, not be empty"
    )


def test_render_survives_missing_persistence_block():
    """Regression: ``helm upgrade --reuse-values`` from a release predating
    these keys produces values where ``hfCache.persistence`` and
    ``hostStorage.backup`` are absent. Templates must use ``dig`` so the
    new feature stays disabled instead of crashing the upgrade with
    ``nil pointer evaluating interface {}.enabled``.

    This simulates that case via ``-f`` with a values file that omits both
    blocks (the chart's defaults from values.yaml are bypassed when the
    operator supplies their own values file)."""
    minimal = REPO_ROOT / "charts" / "cogniverse" / "values.k3s.yaml"
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "-f",
        str(minimal),
        # Mimic --reuse-values: erase the new keys by setting their parent
        # blocks to objects that omit them. Plain --set won't drop the
        # values.yaml defaults; --set-json with an explicit empty replaces
        # the parent.
        "--set-json",
        'hfCache={"enabled":false,"path":""}',
        "--set-json",
        'hostStorage={"enabled":false,"path":"/host-data"}',
        "--set",
        "argo-workflows.crds.install=false",
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, (
        f"chart must render without crash when persistence/backup blocks "
        f"are absent (operator upgrading from older release):\n"
        f"{result.stderr}"
    )
    docs = [d for d in yaml.safe_load_all(result.stdout) if d is not None]
    # Newly added resources stay absent — feature is opt-in.
    assert (
        _named(docs, "PersistentVolumeClaim", "cogniverse-runtime-model-cache") is None
    )
    assert _named(docs, "Job", "cogniverse-hf-cache-minio-populate") is None
    backup_cws = [
        d
        for d in _by_kind(docs, "CronWorkflow")
        if d.get("metadata", {}).get("labels", {}).get("app.kubernetes.io/component")
        == "backup"
    ]
    assert backup_cws == []


def test_model_warm_uses_runtime_image_for_boto3_and_tar():
    """Regression: the init script downloads a tarball via boto3 and
    extracts it via tar; both deps must be in the image. The runtime
    image is the only one we control + ship that has all of boto3 +
    huggingface_hub + tar (the inference images may have only some)."""
    docs = _render(
        "hfCache.persistence.enabled=true",
        "hfCache.persistence.minio.enabled=true",
        "hfCache.persistence.minio.existingSecret=cogniverse-minio",
        "hfCache.persistence.minio.models[0]=hf-internal-testing/tiny-random-bert",
    )
    runtime_pod = _runtime_pod_spec(docs)
    runtime_image = runtime_pod["containers"][0]["image"]
    warm_containers = _warm_containers(docs)
    assert sorted(warm_containers) == sorted(_WARMED_BY_DEFAULT)
    for name, warm in warm_containers.items():
        assert warm["image"] == runtime_image, (
            f"inference {name}: model-warm must use the runtime image "
            f"({runtime_image}) which has boto3 + tar. Got {warm['image']}"
        )


def test_model_warm_script_extracts_tar_not_per_file_mirror():
    """Regression: the previous ``mc mirror`` design copied per-file
    and lost HF cache symlinks (snapshots/<sha>/<file> →
    blobs/<hash>), causing snapshot_download to consider the cache
    invalid and re-download from HF Hub. The new script downloads a
    single ``<repo>.tar`` and extracts it — tar preserves symlinks."""
    docs = _render(
        "hfCache.persistence.enabled=true",
        "hfCache.persistence.minio.enabled=true",
        "hfCache.persistence.minio.existingSecret=cogniverse-minio",
        "hfCache.persistence.minio.models[0]=hf-internal-testing/tiny-random-bert",
    )
    warm_containers = _warm_containers(docs)
    assert sorted(warm_containers) == sorted(_WARMED_BY_DEFAULT)
    for name, warm in warm_containers.items():
        script = warm["args"][-1]
        assert '"tar", "-xf"' in script or "tar -xf" in script, (
            f"{name}: script must extract a tarball with ``tar -xf`` "
            f"(symlinks preserved). Got:\n{script}"
        )
        assert "mc mirror" not in script, (
            f"{name}: must not use ``mc mirror`` (loses symlinks). Got:\n{script}"
        )


def test_backup_upload_uses_bash_and_no_awk():
    """Regression: same image-content reason — pgsty/mc lacks ``awk``. The
    retention pruning must use bash + tail/sort, not awk, or the pruning
    pipeline silently fails (script still exits 0 because ``while read``
    consumes empty stdin) and snapshots accumulate forever."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
    )
    for cw_name in ("cogniverse-backup-vespa",):
        cw = _named(docs, "CronWorkflow", cw_name)
        assert cw is not None
        upload = next(
            t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "upload"
        )
        assert upload["container"]["command"] == [
            "bash",
            "-c",
        ], f"{cw_name} upload step must run under bash"
        script = upload["container"]["args"][-1]
        assert "awk " not in script, (
            f"{cw_name} retention must not call awk (mc image lacks it). Got:\n{script}"
        )


def _minio_data_volume(docs: list[dict]) -> dict:
    """Return the ``data`` volume from the MinIO Deployment."""
    for d in _by_kind(docs, "Deployment"):
        if d.get("metadata", {}).get("name") == "cogniverse-minio":
            for v in d["spec"]["template"]["spec"]["volumes"]:
                if v["name"] == "data":
                    return v
    raise AssertionError("MinIO Deployment data volume not found")


def test_minio_default_uses_pvc_backed_storage():
    """Default MinIO config provisions a PVC. Suitable for cloud / multi-node
    prod where a real CSI provider gives durability."""
    docs = _render()
    vol = _minio_data_volume(docs)
    assert "persistentVolumeClaim" in vol, f"default MinIO must use PVC, got {vol}"
    assert vol["persistentVolumeClaim"]["claimName"] == "cogniverse-minio"
    pvc = _named(docs, "PersistentVolumeClaim", "cogniverse-minio")
    assert pvc is not None, "default MinIO must provision a PVC"


def test_minio_hostpath_mode_skips_pvc_and_uses_bind_mount():
    """For laptop-dev clusters, MinIO IS the backup target. Setting
    ``minio.persistence.hostPath`` switches to a bind-mounted host
    directory so the data survives ``k3d cluster delete``. The PVC must
    NOT render in this mode (no point provisioning storage we don't use)."""
    docs = _render("minio.persistence.hostPath=/host-data/minio")
    vol = _minio_data_volume(docs)
    assert "hostPath" in vol, f"hostPath mode must mount a host dir, got {vol}"
    assert vol["hostPath"]["path"] == "/host-data/minio"
    assert vol["hostPath"]["type"] == "DirectoryOrCreate"
    pvc = _named(docs, "PersistentVolumeClaim", "cogniverse-minio")
    assert pvc is None, "hostPath mode must NOT provision a PVC"


def test_minio_persistence_block_missing_does_not_crash():
    """Regression: ``--reuse-values`` from a release predating the
    ``hostPath`` subkey leaves ``minio.persistence`` as a dict without
    that key. Template must default safely (PVC mode)."""
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
        "--set-json",
        'minio.persistence={"size":"50Gi"}',
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"render failed:\n{result.stderr}"
    docs = [d for d in yaml.safe_load_all(result.stdout) if d is not None]
    pvc = _named(docs, "PersistentVolumeClaim", "cogniverse-minio")
    assert pvc is not None, "stripped persistence block must still default to PVC mode"
    assert pvc["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert pvc["spec"]["resources"]["requests"]["storage"] == "50Gi"


def _backup_upload_env(docs: list[dict], cw_name: str) -> dict:
    """Return the upload step's env vars as a name→value-or-secret dict."""
    cw = _named(docs, "CronWorkflow", cw_name)
    assert cw is not None, f"CronWorkflow {cw_name} not found"
    upload = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "upload"
    )
    return {e["name"]: e for e in upload["container"]["env"]}


def test_backup_default_endpoint_targets_in_cluster_minio():
    """Default behaviour (no s3.endpoint override): backup targets the
    chart's own MinIO Deployment + secret. This is the dev-laptop config."""
    docs = _render(
        "hostStorage.backup.enabled=true",
    )
    env = _backup_upload_env(docs, "cogniverse-backup-vespa")
    assert env["MINIO_ENDPOINT"]["value"] == "http://cogniverse-minio:9000"
    assert (
        env["MINIO_ACCESS_KEY"]["valueFrom"]["secretKeyRef"]["name"]
        == "cogniverse-minio"
    )
    assert env["MINIO_ACCESS_KEY"]["valueFrom"]["secretKeyRef"]["key"] == "rootUser"


def test_backup_external_s3_endpoint_overrides_default():
    """Cloud config — single values block change points the same template
    + same code path at an external S3-compatible endpoint (R2/B2/AWS).
    No template edits, no chart rebuild."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.endpoint=https://acct.r2.cloudflarestorage.com",
        "hostStorage.backup.s3.existingSecret=my-r2-creds",
    )
    env = _backup_upload_env(docs, "cogniverse-backup-vespa")
    assert env["MINIO_ENDPOINT"]["value"] == "https://acct.r2.cloudflarestorage.com"
    assert env["MINIO_ACCESS_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "my-r2-creds"
    assert env["MINIO_SECRET_KEY"]["valueFrom"]["secretKeyRef"]["name"] == "my-r2-creds"


def test_the_removed_backup_existing_secret_key_fails_the_render():
    """Ignoring the removed key would send the backup with the in-cluster
    MinIO credentials instead of the named ones."""
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            "--set",
            "hostStorage.backup.enabled=true",
            "--set",
            "hostStorage.backup.existingSecret=my-secret",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stdout[:2000]
    assert result.stderr.strip().splitlines()[0].split("): ", 1)[1] == (
        "hostStorage.backup.existingSecret is removed: set "
        "hostStorage.backup.s3.existingSecret"
    )


def test_backup_without_a_named_secret_uses_the_charts_minio_secret():
    docs = _render("hostStorage.backup.enabled=true")
    env = _backup_upload_env(docs, "cogniverse-backup-vespa")
    assert [
        env[name]["valueFrom"]["secretKeyRef"]["name"]
        for name in ("MINIO_ACCESS_KEY", "MINIO_SECRET_KEY")
    ] == ["cogniverse-minio", "cogniverse-minio"]


def test_backup_grants_pods_exec_via_role():
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
    )
    role = _named(docs, "Role", "cogniverse-backup-exec")
    assert role is not None
    rules = role["rules"]
    exec_rule = next((r for r in rules if "pods/exec" in r["resources"]), None)
    assert exec_rule is not None, f"Role must grant pods/exec, got {rules}"
    assert "create" in exec_rule["verbs"]


def _backup_dump_script(service: str) -> str:
    docs = _render("hostStorage.backup.enabled=true")
    workflow = _named(docs, "CronWorkflow", f"cogniverse-backup-{service}")
    assert workflow is not None, f"no backup CronWorkflow rendered for {service}"
    dump = next(
        t for t in workflow["spec"]["workflowSpec"]["templates"] if t["name"] == "dump"
    )
    return dump["container"]["args"][0]


@pytest.mark.parametrize(
    ("tar_exit", "expected_exit"),
    [(0, 0), (1, 0), (2, 2)],
)
def test_vespa_backup_tolerates_live_file_changes_and_fails_on_tar_errors(
    tmp_path, tar_exit, expected_exit
):
    """tar exits 1 when a live file changes mid-read; the archive stays usable.

    Vespa's data directory is written continuously, so every snapshot of a
    running cluster hits that. Exit 2 and above is a real tar failure.
    """
    script = _backup_dump_script("vespa").replace("/stage", str(tmp_path))

    source = tmp_path / "src" / "var"
    source.mkdir(parents=True)
    (source / "payload").write_text("data")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    kubectl = bin_dir / "kubectl"
    kubectl.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"get pod"*) echo cogniverse-vespa-0 ;;\n'
        f'  *exec*) tar -cf - -C "{tmp_path / "src"}" var; exit {tar_exit} ;;\n'
        "esac\n"
    )
    kubectl.chmod(0o755)

    result = subprocess.run(
        ["sh", "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
    )

    assert result.returncode == expected_exit, result.stderr

    archives = sorted(tmp_path.glob("vespa-*.tar"))
    assert len(archives) == 1, archives
    listing = subprocess.run(
        ["tar", "-tf", str(archives[0])], capture_output=True, text=True
    )
    if expected_exit == 0:
        assert "var/payload" in listing.stdout.split()


_MC_OVERRIDE_DIGEST = "sha256:" + "0" * 64
_MC_OVERRIDE = f"example.test/mc:pinned-by-values@{_MC_OVERRIDE_DIGEST}"


def _steps_running(docs: list[dict], image: str) -> dict:
    """(workload, step) -> imagePullPolicy for every container on *image*."""
    found = {}
    for doc in docs:
        kind = doc.get("kind")
        name = doc.get("metadata", {}).get("name")
        if kind in ("Deployment", "Job", "StatefulSet"):
            spec = doc["spec"]["template"]["spec"]
            for key in ("containers", "initContainers"):
                for container in spec.get(key) or []:
                    if container.get("image") == image:
                        found[(f"{kind}/{name}", container["name"])] = container.get(
                            "imagePullPolicy"
                        )
        elif kind in ("CronWorkflow", "WorkflowTemplate"):
            workflow_spec = doc["spec"].get("workflowSpec") or doc["spec"]
            for template in workflow_spec.get("templates") or []:
                container = template.get("container")
                if container and container.get("image") == image:
                    found[(f"{kind}/{name}", template["name"])] = container.get(
                        "imagePullPolicy"
                    )
    return found


def test_every_mc_step_renders_the_values_pinned_image():
    """Bucket bootstrap and every upload step run the image ``minio.mcImage``
    pins. The e2e MinIO probe derives its image from the same values block, so
    all of them resolve to the one reference the deploy imports into the node.
    """
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
        "minio.mcImage.repository=example.test/mc",
        "minio.mcImage.tag=pinned-by-values",
        f"minio.mcImage.digest={_MC_OVERRIDE_DIGEST}",
    )

    assert _steps_running(docs, _MC_OVERRIDE) == {
        ("Job/cogniverse-minio-bucket-bootstrap", "bucket-bootstrap"): "IfNotPresent",
        ("CronWorkflow/cogniverse-backup-vespa", "upload"): "IfNotPresent",
        ("CronWorkflow/cogniverse-backup-phoenix", "upload"): "IfNotPresent",
        ("CronWorkflow/cogniverse-monthly-reports", "upload-reports"): "IfNotPresent",
    }


def _render_overlay(overlay: str | None, *set_args: str) -> list[dict]:
    """Render the chart the way an operator installs it: base values plus one
    environment overlay, with the secrets that overlay leaves empty."""
    cmd = ["helm", "template", "cogniverse", str(CHART_PATH)]
    if overlay is not None:
        cmd.extend(["-f", str(CHART_PATH / overlay)])
    cmd.extend(
        [
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            "--set",
            "minio.rootPassword=overlay-secret",
            "--set",
            "openshell.server.sshHandshakeSecret=overlay-secret",
            "--set",
            "phoenix.postgres.auth.password=overlay-secret",
            "--set",
            "redis.auth.password=overlay-secret",
        ]
    )
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AssertionError(
            f"helm template failed (exit {result.returncode}):\n{result.stderr}"
        )
    return [d for d in yaml.safe_load_all(result.stdout) if d is not None]


@pytest.mark.parametrize(
    ("overlay", "expected"),
    [
        (None, []),
        (
            "values.prod.yaml",
            ["cogniverse-backup-phoenix", "cogniverse-backup-vespa"],
        ),
        (
            "values.k3s.yaml",
            ["cogniverse-backup-phoenix", "cogniverse-backup-vespa"],
        ),
    ],
)
def test_backup_cronworkflow_set_per_overlay(overlay, expected):
    """Every cluster that holds data an operator cannot recreate takes nightly
    snapshots; the bare chart is a library install and takes none."""
    docs = _render_overlay(overlay)
    names = sorted(
        d["metadata"]["name"]
        for d in _by_kind(docs, "CronWorkflow")
        if d["metadata"]["labels"].get("app.kubernetes.io/component") == "backup"
    )
    assert names == expected


def test_prod_phoenix_snapshot_dumps_the_database_onto_its_own_claim():
    """Production runs Phoenix on a claim rather than a host directory, so the
    database half travels over the Service and the asset half follows the
    claim the Phoenix StatefulSet writes."""
    docs = _render_overlay("values.prod.yaml")
    cw = _named(docs, "CronWorkflow", "cogniverse-backup-phoenix")
    assert cw["spec"]["workflowSpec"]["volumes"] == [
        {
            "name": "source",
            "persistentVolumeClaim": {
                "claimName": "data-cogniverse-phoenix-0",
                "readOnly": True,
            },
        }
    ]
    dump = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "dump"
    )
    assert dump["container"]["image"] == "postgres:16.10-alpine"


def test_phoenix_dump_rejects_an_archive_without_phoenix_tables_and_rows():
    """A dump of a wiped, unmigrated or renamed database exits 0 and would be
    published over the retention window, so the dump step reads the archive
    back and fails on an archive that carries none of Phoenix's data."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
    )
    cw = _named(docs, "CronWorkflow", "cogniverse-backup-phoenix")
    (script,) = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "dump"
    )["container"]["args"]
    assert (
        "for table in projects traces spans datasets dataset_examples "
        "dataset_example_revisions span_annotations; do" in script
    )
    assert 'grep -q " TABLE DATA public $table " "$WORK/database.list"' in script
    assert (
        'ROWS=$(pg_restore --data-only --table=projects -f - "$WORK/database.dump"'
        in script
    )
    assert '[ "$ROWS" -gt 0 ]' in script
    # Both checks precede the name the upload step globs, so a rejected
    # archive never reaches the bucket.
    assert script.index('[ "$ROWS" -gt 0 ]') < script.index(
        'mv "$WORK/archive.tar" "/stage/phoenix-$STAMP.tar"'
    )


def test_phoenix_snapshot_reads_the_working_directory_when_postgres_is_off():
    """With ``phoenix.postgres.enabled=false`` there is no Postgres Service,
    Secret or StatefulSet to dump; the SQLite database in the working
    directory is the store, so the snapshot copies that instead."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
        "hostStorage.enabled=true",
        "phoenix.postgres.enabled=false",
    )
    cw = _named(docs, "CronWorkflow", "cogniverse-backup-phoenix")
    dump = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "dump"
    )["container"]
    assert dump["image"] == "cogniverse/runtime-cuda:0.1.0"
    assert [e["name"] for e in dump["env"]] == ["COGNIVERSE_INFERENCE_API_KEY"]
    assert dump["volumeMounts"] == [
        {"name": "stage", "mountPath": "/stage"},
        {"name": "source", "mountPath": "/source"},
    ]
    assert cw["spec"]["workflowSpec"]["volumes"] == [
        {
            "name": "source",
            "hostPath": {"path": "/host-data/phoenix", "type": "Directory"},
        }
    ]
    (script,) = next(
        t for t in cw["spec"]["workflowSpec"]["templates"] if t["name"] == "dump"
    )["container"]["args"]
    assert "pg_dump" not in script
    # The archive takes the name the upload step globs only once it is whole,
    # so an interrupted dump publishes nothing.
    assert 'tar -cf "$SNAP.tar" -C "$SNAP" .' in script
    assert 'mv "$SNAP.tar" "/stage/phoenix-$STAMP.tar"' in script
    assert script.index('tar -cf "$SNAP.tar"') < script.index('mv "$SNAP.tar"')


def test_phoenix_backup_rejects_a_database_dump_when_postgres_is_off():
    """An operator who pins ``mode: postgres`` while Postgres is disabled gets
    a pod that cannot start; the render says so instead."""
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            "--set",
            "hostStorage.backup.enabled=true",
            "--set",
            "phoenix.postgres.enabled=false",
            "--set",
            "hostStorage.backup.services[0].name=phoenix",
            "--set",
            "hostStorage.backup.services[0].mode=postgres",
            "--set",
            "hostStorage.backup.services[0].hostPath=/host-data/phoenix",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert (
        "Phoenix stores its data in SQLite: hostStorage.backup.services entry "
        "phoenix must use mode=volume-mount" in result.stderr
    )


@pytest.mark.parametrize("mode", ["postgres", "volume-mount"])
def test_backup_source_volume_honours_the_operator_supplied_claim(mode):
    """``pvcName`` names the volume the snapshot reads; it wins over both the
    host directory and the claim the chart would derive."""
    docs = _render(
        "hostStorage.backup.enabled=true",
        "hostStorage.backup.s3.existingSecret=cogniverse-minio",
        "hostStorage.enabled=true",
        f"phoenix.postgres.enabled={'true' if mode == 'postgres' else 'false'}",
        "hostStorage.backup.services[0].name=phoenix",
        f"hostStorage.backup.services[0].mode={mode}",
        "hostStorage.backup.services[0].pvcName=phoenix-snapshot-source",
    )
    cw = _named(docs, "CronWorkflow", "cogniverse-backup-phoenix")
    assert cw["spec"]["workflowSpec"]["volumes"] == [
        {
            "name": "source",
            "persistentVolumeClaim": {
                "claimName": "phoenix-snapshot-source",
                "readOnly": True,
            },
        }
    ]
