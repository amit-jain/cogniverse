# Argo Workflows Guide

---

## Overview

Cogniverse uses Argo Workflows for batch processing and scheduled maintenance:

- **Video Ingestion**: Bulk video processing workflows
- **Batch Optimization**: DSPy/optimizer-mode runs at scale, scheduled or on-demand
- **Tenant Provisioning**: Automated tenant setup
- **Tenant Scheduled Jobs**: Per-tenant, user-defined recurring agent runs
- **Scheduled Maintenance**: Cron-based cleanup, backups, agent optimization, reports

Two chart-installed `WorkflowTemplate`s are the shared execution primitive; everything else either calls one of them on a schedule (`CronWorkflow`) or submits a one-off `Workflow` against them from the runtime API:

```mermaid
flowchart LR
    subgraph triggers["Triggers"]
        API["<span style='color:#000'><b>Runtime admin API</b><br/>POST /admin/tenant/{id}/jobs<br/>POST /admin/tenant/{id}/optimize</span>"]
        CRONS["<span style='color:#000'><b>Chart CronWorkflows</b><br/>agent-optimization, daily-gateway,<br/>serving-pause-reaper, tenant-job-*</span>"]
    end

    subgraph templates["Shared WorkflowTemplates"]
        JR["<span style='color:#000'><b>{release}-job-runner</b></span>"]
        OR["<span style='color:#000'><b>{release}-optimization-runner</b></span>"]
    end

    subgraph pods["Runtime-image pods"]
        JE["<span style='color:#000'><b>job_executor</b><br/>gateway query + post_actions</span>"]
        OC["<span style='color:#000'><b>optimization_cli --mode</b><br/>simba/workflow/profile/...</span>"]
    end

    subgraph standalone["Standalone CronWorkflows (own templates)"]
        BACKUP["<span style='color:#000'><b>{release}-backup-vespa/phoenix</b></span>"]
        CLEANUP["<span style='color:#000'><b>cogniverse-daily-cleanup</b></span>"]
        DISTILL["<span style='color:#000'><b>cogniverse-scheduled-distillation</b></span>"]
        QBANK["<span style='color:#000'><b>cogniverse-question-bank</b></span>"]
        REPORTS["<span style='color:#000'><b>cogniverse-monthly-reports</b></span>"]
        SYNTH["<span style='color:#000'><b>cogniverse-synthetic-generation</b></span>"]
        ANNOT["<span style='color:#000'><b>cogniverse-annotation-cycle/feedback</b></span>"]
    end

    STORES[("<span style='color:#000'><b>Vespa / Phoenix / MinIO</b></span>")]

    API -->|"job-id/tenant-id"| JR
    API -->|"mode/tenant-id"| OR
    CRONS -->|"templateRef"| JR
    CRONS -->|"templateRef"| OR
    JR --> JE
    OR --> OC
    JE --> STORES
    OC --> STORES
    BACKUP --> STORES
    CLEANUP --> STORES
    DISTILL --> STORES
    QBANK --> STORES
    REPORTS --> STORES
    SYNTH --> STORES
    ANNOT --> STORES

    style triggers fill:#90caf9,stroke:#1565c0,color:#000
    style templates fill:#ce93d8,stroke:#7b1fa2,color:#000
    style pods fill:#ba68c8,stroke:#7b1fa2,color:#000
    style standalone fill:#ffcc80,stroke:#ef6c00,color:#000
    style API fill:#64b5f6,stroke:#1565c0,color:#000
    style CRONS fill:#64b5f6,stroke:#1565c0,color:#000
    style JR fill:#ce93d8,stroke:#7b1fa2,color:#000
    style OR fill:#ce93d8,stroke:#7b1fa2,color:#000
    style JE fill:#ba68c8,stroke:#7b1fa2,color:#000
    style OC fill:#ba68c8,stroke:#7b1fa2,color:#000
    style BACKUP fill:#ffb74d,stroke:#ef6c00,color:#000
    style CLEANUP fill:#ffb74d,stroke:#ef6c00,color:#000
    style DISTILL fill:#ffb74d,stroke:#ef6c00,color:#000
    style QBANK fill:#ffb74d,stroke:#ef6c00,color:#000
    style REPORTS fill:#ffb74d,stroke:#ef6c00,color:#000
    style SYNTH fill:#ffb74d,stroke:#ef6c00,color:#000
    style ANNOT fill:#ffb74d,stroke:#ef6c00,color:#000
    style STORES fill:#90caf9,stroke:#1565c0,color:#000
```

The standalone `workflows/*.yaml` templates (video ingestion, tenant provisioning, and the ad-hoc maintenance prototypes) are separate, self-contained `WorkflowTemplate`/`CronWorkflow` definitions applied directly via `kubectl apply` — they don't go through `job-runner` or `optimization-runner` and are covered in their own sections below.

---

## Prerequisites

### Quick Install with K3s (Local Development)

For local testing of Argo Workflows, use K3s:

```bash
# One-command local setup with K3s + Argo
cogniverse up  # Deploys k3d cluster with all services

# This installs:
# - a k3d cluster
# - Argo Workflows (standalone install, in the argo namespace)
# - Cogniverse with Helm
# - All workflow templates

# Argo UI: `up` port-forwards argo-server to localhost
open https://localhost:2746
```

**Why K3s for local Argo testing?**
- ✅ Full Kubernetes API compatibility
- ✅ Runs on laptop/desktop (4GB RAM)
- ✅ Perfect for testing workflows before production
- ✅ Same workflow YAML works on K3s and production K8s

### Manual Install (Production K8s)

For production Kubernetes clusters:

```bash
# Install Argo Workflows controller — pin to v3.7.4 to match the
# argo-workflows subchart version bundled in charts/cogniverse/charts/
# (avoids CronWorkflow/Workflow CRD skew between a manual install and the
# chart-managed dev/staging clusters)
kubectl create namespace argo
kubectl apply -n argo -f https://github.com/argoproj/argo-workflows/releases/download/v3.7.4/install.yaml

# Install Argo CLI
curl -sLO https://github.com/argoproj/argo-workflows/releases/download/v3.7.4/argo-linux-amd64.gz
gunzip argo-linux-amd64.gz
chmod +x argo-linux-amd64
sudo mv argo-linux-amd64 /usr/local/bin/argo

# Verify installation
argo version
```

### Setup Workflow Templates

The chart installs `WorkflowTemplate` and `CronWorkflow` resources automatically via Helm. The chart-managed templates are:

- `{release}-job-runner` — runs `cogniverse_runtime.job_executor` for tenant-scheduled jobs created via `POST /admin/tenant/{id}/jobs` (`charts/cogniverse/templates/job-workflow-template.yaml`; see [Tenant Scheduled Jobs](#tenant-scheduled-jobs))
- `{release}-optimization-runner` — runs `optimization_cli --mode <mode>` for scheduled and on-demand optimization (`charts/cogniverse/templates/optimization-workflow-template.yaml`)

Every chart-managed runtime-image workflow that invokes `optimization_cli` or
`quality_monitor_cli` waits up to 1,200 seconds for both Vespa planes. The
container plane must return HTTP 200 from `/ApplicationStatus`; the feed plane
must return HTTP 200 or 404 from
`/document/v1/config_metadata/config_metadata/docid/probe`. The missing probe
document's 404 response proves that the document route is serving requests.
Every other status is retried within the same deadline. Once both probes pass,
the wrapper replaces itself with the requested CLI; a timeout fails the
workflow without starting it. This also covers a cron firing while Helm is
still bringing Vespa up.

Runtime-derived pods—including scheduled jobs, optimization and backup
workflows, HF-cache population, and model-warm init containers that read
the MinIO mirror—use only
`runtime.imagesByBackend[runtime.backend]`. Helm rendering fails when the
backend or its image entry is absent; there is no implicit CUDA backend or
`runtime.image` fallback.

Standalone workflow files for ad-hoc use live in `workflows/`:

```bash
# Apply standalone workflow templates (ad-hoc use only)
kubectl apply -f workflows/video-ingestion.yaml
kubectl apply -f workflows/tenant-provisioning.yaml

# Verify templates
argo template list -n cogniverse
```

`video-ingestion` and `tenant-provisioning` run in the deployed runtime's
image: their `runtime-image` parameter reads the
`cogniverse-workflow-runtime-image` ConfigMap, which the chart writes when
`argo.enabled` is true.

### Runtime env vars wired by the chart

When `argo.enabled=true` the chart writes these env vars into every runtime pod:

| Variable | Value |
|---|---|
| `WORKFLOW_API_URL` | `https://argo-server.argo.svc.cluster.local:2746` — the standalone install `cogniverse up` manages. Only when `argo.subchart.enabled=true` does it become `http://{release}-argo-workflows-server.{namespace}.svc.cluster.local:2746`; addressing the subchart while it is disabled (the default) points the runtime at a Service that does not exist, and job submission fails DNS resolution. |
| `WORKFLOW_NAMESPACE` | release namespace |
| `RUNTIME_SERVICE_ACCOUNT` | chart service account name |
| `JOB_WORKFLOW_TEMPLATE` | `{release}-job-runner` |
| `OPTIMIZATION_WORKFLOW_TEMPLATE` | `{release}-optimization-runner` |
| `OPTIMIZATION_GPU_MODES` | `argo.optimization.gpuRun.modes`, comma-joined, where the GPU trainer renders; empty otherwise |

The runtime reads them via `get_workflow_settings()` in `libs/runtime/cogniverse_runtime/config_loader.py`.

---

## Video Ingestion Workflow

### Purpose
Bulk ingestion of a directory of videos through the running runtime.

### How it works

One step runs `python -m cogniverse_runtime.upload_videos` over a directory of
an existing `PersistentVolumeClaim`. It posts each video to
`/ingestion/upload`, once per profile, and follows every ingest to its end.
One line per upload names the file, its profiles and, when it failed, the
reason; the step fails when any upload did not complete. A video the tenant
already ingested is not ingested again.

| Parameter | Default | Meaning |
|---|---|---|
| `videos-claim` | required | The claim holding the videos, in the workflow's namespace |
| `tenant-id` | required | A registered tenant |
| `video-dir` | `.` | Directory within the claim, searched recursively |
| `profiles` | empty | Comma-separated video profiles; empty uses the tenant's default video profiles |
| `max-workers` | `4` | Uploads in flight |
| `runtime-url` | `http://cogniverse-runtime:8000` | The runtime's Service |

### Submit Workflow

```bash
kubectl apply -f workflows/video-ingestion.yaml

argo submit --from workflowtemplate/video-ingestion \
  -n cogniverse \
  --parameter videos-claim="acme-videos" \
  --parameter tenant-id="acme_corp"

# Named profiles, one directory of the claim, more uploads at once
argo submit --from workflowtemplate/video-ingestion \
  -n cogniverse \
  --parameter videos-claim="acme-videos" \
  --parameter video-dir="2026/launch" \
  --parameter tenant-id="acme_corp" \
  --parameter profiles="video_embeddinggemma2_sv_chunk_30s,video_embeddinggemma2_sv_chunk_6s" \
  --parameter max-workers="8"
```

### Monitor Progress

```bash
# List workflows
argo list -n cogniverse

# Watch workflow
argo watch <workflow-name> -n cogniverse

# Get logs
argo logs <workflow-name> -n cogniverse

# Get workflow details
argo get <workflow-name> -n cogniverse
```

---

## Batch Optimization Workflow

### Purpose
Run DSPy/optimizer modes (see [Optimization Modes Reference](#optimization-modes-reference) below) against a tenant's Phoenix telemetry at scale.

### Workflow Steps

The `{release}-optimization-runner` `WorkflowTemplate`'s entrypoint `optimize` runs, under a per-tenant Argo mutex (`optimize-<tenant-id>`) so concurrent submits for the same tenant queue instead of racing:

1. `profile-labels` (modes `profile`, `routing`, `unified`): `optimization_cli --mode <mode> --stage labels --run <workflow name>` searches the tenant's ground truth on every candidate profile and saves the derived labels under the workflow's name. Searching needs the query encoders, so this runs before a teacher run stops them.
2. `run-optimizer`: one runtime-image pod running `python -m cogniverse_runtime.optimization_cli --mode <mode> --tenant-id <tenant-id> --lookback-hours <lookback-hours> --stage train --run <workflow name>`. The profile step trains on the labels saved under the run and deletes them once it reports a result that is not a failure.
3. `golden-eval` (mode `triggered`): `--stage eval` scores the tenant's golden set through the runtime's search, each row on the tenant's default profile for the row's modality (skipped when it selected none for a modality the rows name, or has no golden set), moves the baseline when the MRR beat it, and grows the golden set from the trigger dataset's high-scoring queries.

When the teacher is on demand (`inference.vllm_llm_teacher` enabled at `replicaCount: 0`, as `values.rocm.yaml` ships it), a mode in `argo.optimization.teacherRun.modes` (`entity-extraction`, `profile`, `routing`, `simba`, `triggered`, `unified`: the modes whose optimizer calls the teacher) trains as `teacher-run` instead, holding the `optimization-teacher` mutex: `make-room-for-teacher` records the pause (`optimization_cli --mode pause-serving`), scales the `ingestor` in `argo.optimization.teacherRun.pauses` to 0 and waits until its pods have exited (`kubectl wait --for=delete pod`) while the model services it calls still serve, so a job it is running finishes or stays queued, then does the same for the model services there (`vllm_colpali`, `vllm_llm_pro`, `denseon`, `vllm_asr`, `code_colbert_pylate`, `pplx_page_embed`; one the stack does not run is left out; the render fails when one serves `config.embeddingModel`, which the run embeds text with), scales the teacher to 1 and waits until it is ready (`kubectl rollout status`), then `run-optimizer` runs. The `restore-serving` step follows: under the same mutex it scales the teacher to 0 and waits until its pod has exited, scales the model services back to their chart replica counts and waits until each is ready, then does the same for the ingestor, and clears the pause (`--mode resume-serving`); `golden-eval` runs after it. Every lease-mode run runs `restore-serving` again from its exit handler `restore-after-optimize`: a run stopped between its steps (the cancel route, a tenant deletion) skips its own restore and still ends `Succeeded`, and each restore step is idempotent. Holding the mutex for the restore means one run's restore never stops the teacher under another run. A run deleted before it ends never runs its exit handler, so the `serving-pause-reaper` CronWorkflow (`argo.optimization.servingPauseReaper.schedule`, every 10 minutes, rendered with any lease mode) runs `restore-recorded-pause`: `check-serving-pause` (`--mode serving-pause-check`), then `restore-serving` when it printed `paused`. Each wait fails its step after `argo.optimization.teacherRun.readyTimeout` (30m). The steps run `argo.kubectlImage`; the workflow service account may `get`/`patch` `deployments/scale` and `list`/`watch` `deployments` on exactly those deployments, and read pods. On the unified-memory ROCm host the teacher's GPU share must come out of those encoders: what stays resident during a run (student, teacher, `vllm_omni_embed`, and `colbert_pylate` when it is on) fits the host (`test_this_host_runs_the_release_a_workflow_step_and_a_teacher_run` in `tests/charts/test_memory_qos_budget.py`). While a run holds the teacher, uploads queue until the ingestors return, and a search on a profile whose encoder is paused (the ColPali, pplx page-band, transcription-backed and LateOn-Code profiles) answers that it is paused (see `degraded_profiles` in [runtime.md](../modules/runtime.md)). The weekly agent optimization derives the profile labels first, holds the same mutex from making room until its teacher-backed optimizers exit, restores serving, then runs the workflow optimizer and restarts the runtime; its exit handler restores serving after every run, for the same reason. A mode in `argo.optimization.gpuRun.modes` (`router-adapter`) trains on the node's GPU as `gpu-run`, rendered when `argo.optimization.gpuRun.enabled` (`values.rocm.yaml` enables it) and the `gliclass` router service runs in the cluster: under the same `optimization-teacher` mutex, `trainer-image` starts the trainer image and exits (an image the node does not hold fails the run after `gpuRun.imageCheckDeadlineSeconds`, 300 s, with every service still running), `make-room` records the pause and stops the same paused services as `make-room-for-teacher` without starting the teacher, then `run-trainer` runs `optimization_cli` with the same arguments in the trainer image (`argo.optimization.gpuRun.image`, built by `cogniverse up`; see [models-and-inference.md](models-and-inference.md)) with `/dev/kfd` and `/dev/dri`, the `gpuRun.supplementalGroups`, `gpuRun.resources` (requests equal limits), the `gliclass` service's model cache mounted read-only as `HF_HOME` (`HF_HUB_OFFLINE=1`), and MinIO credentials: it publishes the adapter to `s3://<minio.adapterBucket>` (`COGNIVERSE_ADAPTER_STORAGE_URI`) and reads published adapters back through an emptyDir (`COGNIVERSE_ADAPTER_CACHE`). `restore-serving` follows as for a teacher run; with a resident teacher it only restarts the paused services. The chart refuses a GPU run without MinIO. Multi-step pipelines (e.g. running several modes then restarting the runtime) are composed by CronWorkflows that call this template repeatedly with `templateRef` — see [Weekly Agent Optimization](#weekly-agent-optimization-release-agent-optimization-default-sunday-3-am-utc) for the concrete example.

### Submit Workflow

Optimization runs via the chart-installed `{release}-optimization-runner` WorkflowTemplate, referenced by the chart's `CronWorkflow` resources and by the runtime's `POST /admin/tenant/{id}/optimize` endpoint. To trigger manually:

```bash
# Submit via the chart WorkflowTemplate (uses workflowTemplateRef)
argo submit -n cogniverse \
  --from wftmpl/cogniverse-optimization-runner \
  -p mode=simba \
  -p tenant-id="acme_corp" \
  -p lookback-hours=48

# Full --mode choice list accepted by `cogniverse_runtime.optimization_cli`
# (see libs/runtime/cogniverse_runtime/optimization_cli.py build_parser()):
#   cleanup, triggered, simba, workflow, gateway-thresholds,
#   online-routing-eval, llm-annotate, online-eval, profile,
#   profile-ground-truth-check, entity-extraction, synthetic, routing,
#   unified, rollback, ab-compare, egress-netpol, monthly-reports,
#   pause-serving, resume-serving, serving-pause-check, hold-quality-triggers,
#   release-quality-triggers, router-adapter
#
# The runtime's POST /admin/tenant/{id}/optimize endpoint only allows the
# subset it considers safe for on-demand, per-tenant triggering:
#   gateway-thresholds, simba, workflow, profile, entity-extraction,
#   llm-annotate, synthetic, routing, unified
#
# The synthetic, routing, workflow and unified modes take run options as
# JSON in the template's `options` parameter (the CLI's --options), e.g.
#   -p options='{"count":200,"strategy":"diverse","human_review":true}'
#   -p options='{"max_iterations":50,"use_synthetic_data":false,"dataset_name":"golden-acme:acme"}'
```

For on-demand optimization via the runtime API:

```bash
curl -X POST http://localhost:8000/admin/tenant/acme_corp/optimize \
  -H 'Content-Type: application/json' \
  -d '{"mode": "gateway-thresholds"}'
```

### Check Results

The `run-optimizer` template runs the CLI with `--outcome-file /tmp/outcome.json` and declares that file as its `outcome` output parameter (empty when the run wrote none): the JSON result dict every `optimization_cli` mode prints, or `{"status": "failed", "error": "<type>: <message>"}` for a run that raised. Argo keeps it on the node after the pod and its log are gone, failed runs included; the runtime reads a synthetic run's results from it, and reports every step's result in `step_outcomes` of `GET /admin/tenant/{tenant_id}/optimize/runs/{workflow_name}`. A step whose served score is already at the tenant's `optimization_skip_above_score` succeeds without compiling and writes `{"status": "skipped", "reason": "served_score_at_ceiling", "served_score": ..., "skip_above_score": ...}`. Anything else the run produced lives in whatever `ArtifactManager` persisted for the tenant.

```bash
# Read the run's outcome document
argo get <workflow-name> -n cogniverse -o json \
  | jq -r '.status.nodes[] | select(.templateName == "run-optimizer") | .outputs.parameters[] | select(.name == "outcome") | .value'

# Read the run's log output while the pod exists
argo logs <workflow-name> -n cogniverse

# Confirm the run succeeded
argo get <workflow-name> -n cogniverse -o json | jq -r '.status.phase'
```

---

## Tenant Provisioning Workflow

### Purpose
Cold-bootstrap a new tenant's full backend footprint (K8s namespace, Vespa schemas, Phoenix project, resource quotas, storage, memory schema) in one Argo run, without needing a live runtime to drive it.

### How it works

The standalone `workflows/tenant-provisioning.yaml` `WorkflowTemplate` (`provisioning-pipeline` entrypoint) runs twelve sequential steps:

1. `validate-tenant` — admits 1 to 52 lowercase alphanumerics and underscores, starting and ending with an alphanumeric, so the namespace name and the `tenant` label derived from the id are valid; any other id fails the step.
2. `create-namespace` — creates a `cogniverse-<tenant-id>` `Namespace` with the tenant id's underscores replaced by hyphens (`resource: action: create`).
3. `deploy-schemas` — `python -m cogniverse_runtime.provision_tenant --step schemas --profiles <list>`.
4. `create-phoenix-project` — the same entry point with `--step telemetry`.
5. `setup-resource-quotas` — creates a `ResourceQuota` in the tenant namespace from the `cpu-quota` / `memory-quota` / `storage-quota` parameters.
6. `create-storage` — creates a `PersistentVolumeClaim` in the tenant namespace sized to `storage-quota`.
7. `initialize-memory` — the same entry point with `--step memory`.
8. `set-tier` — the same entry point with `--step tier --tier <tier>` (parameter default `default`).
9. `verify-namespace` — reads the `Namespace` back (`resource: action: get`).
10. `verify-storage` — reads the `PersistentVolumeClaim` back (`resource: action: get`).
11. `verify-tenant` — the same entry point with `--step verify --profiles <list>`.
12. `notify-completion` — logs a completion summary (webhook call commented out).

The workflow runs under the `cogniverse-tenant-provisioning` ServiceAccount. The chart creates it, with a ClusterRole granting `create`/`get` on `namespaces` and `persistentvolumeclaims` and `create` on `resourcequotas`, only when `tenantProvisioning.enabled` is `true` (default `false`; `values.k3s.yaml` enables it). Install the chart with the flag set before applying the template.

Every container step runs `python -m cogniverse_runtime.provision_tenant` from the runtime image, which ships the installed packages and `configs/` but no `uv`, no `scripts/` and no `kubectl`. Every one of them carries `BACKEND_URL` / `BACKEND_PORT` (the Vespa data endpoint) and `VESPA_CONFIG_PORT` (the config server the schema deploy posts to), because each builds a `ConfigManager` over the tenant store — the telemetry step included. A step that fails prints one line naming the cause and exits 1.

`--profiles` entries resolve through the tenant's merged backend catalog: the cluster profiles in `configs/config.json` with the tenant's stored overrides on top. A tenant that owns no backend rows yet provisions on the cluster catalog.

`python -m cogniverse_runtime.provision_tenant` supports five `--step` values:

| `--step` | What it does |
|---|---|
| `schemas` | Deploys the `--profiles` entries' schemas through `SchemaRegistry.deploy_schemas` as one application package, under their tenant-scoped names; a profile that cannot be loaded leaves none of them registered |
| `verify` | Confirms each `--profiles` entry's tenant schema carries a registry row and answers a YQL query |
| `memory` | Creates the tenant's Mem0 memory schema via `Mem0MemoryManager` + `lazy_init_memory` |
| `telemetry` | Exports a required probe span so the tenant's Phoenix project is created; an unreachable collector fails the step |
| `tier` | Stores the tenant's semantic-router tier (`--tier`, one of `ROUTER_TIERS`) via `set_tenant_tier`, the seam `PUT /admin/tenants/{id}/tier` writes |

If a runtime is already live for the target cluster, the lighter-weight alternative is to skip this Argo template and drive the same steps through the runtime admin API — see [Register the tenant and deploy schemas](#register-the-tenant-and-deploy-schemas) below.

### Submit Workflow

```bash
# Apply the standalone provisioning template
kubectl apply -f workflows/tenant-provisioning.yaml

# Run the workflow for a new tenant
argo submit --from workflowtemplate/tenant-provisioning \
  -n cogniverse \
  --parameter tenant-id="newcorp_inc"
```

### Run provisioning steps directly

```bash
# Deploy profile schemas
python -m cogniverse_runtime.provision_tenant --tenant-id newcorp_inc --step schemas --profiles video_embeddinggemma2_sv_chunk_30s

# Initialize memory schema
python -m cogniverse_runtime.provision_tenant --tenant-id newcorp_inc --step memory

# Create telemetry project
python -m cogniverse_runtime.provision_tenant --tenant-id newcorp_inc --step telemetry

# Store the router tier
python -m cogniverse_runtime.provision_tenant --tenant-id newcorp_inc --step tier --tier pro
```

### Register the tenant and deploy schemas

Schema deployment is a separate step via the runtime admin API:

```bash
RUNTIME_URL=http://localhost:8000

# Register tenant
curl -sfX POST "$RUNTIME_URL/admin/tenants" \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id": "newcorp_inc"}'

# Deploy profile schemas
curl -sfX POST "$RUNTIME_URL/admin/profiles/video_embeddinggemma2_sv_chunk_30s/deploy" \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id": "newcorp_inc"}'
```

Profile configs read and written by these admin endpoints go through `ConfigManager` with `service="backend"` (the default `service` for profile CRUD in `libs/runtime/cogniverse_runtime/routers/admin.py`) — the same config-service scope the web client's Backend profiles view reads from.

---

## Tenant Scheduled Jobs

### Purpose
Per-tenant, user-defined recurring agent runs (e.g. "run this query every morning and save the result to wiki") — distinct from the built-in system optimization/maintenance crons above.

### How it works

`POST /admin/tenant/{tenant_id}/jobs` (`libs/runtime/cogniverse_runtime/routers/tenant.py`) persists the job (`name`, `schedule`, `query`, `post_actions`) into `ConfigStore` under service `tenant_jobs`, then submits an Argo `CronWorkflow` named `tenant-job-<sanitized-tenant-id>-<sanitized-job-id>` that runs the chart's `{release}-job-runner` `WorkflowTemplate` on the given `schedule`. If the Argo submission fails, the ConfigStore write is not committed — a job never shows as `created` without a live schedule backing it.

Each firing invokes `python -m cogniverse_runtime.job_executor --job-id <id> --tenant-id <tenant-id> --runtime-url <runtime-url>` (`libs/runtime/cogniverse_runtime/job_executor.py`), which:

1. Reads the job's `query` + `post_actions` back out of `ConfigStore`.
2. Sends the query to `gateway_agent` and takes its answer.
3. For each `post_action` string (e.g. `"save to wiki"`, `"send me a summary on Telegram"`), has the answer processed (an action that only delivers skips this): the tenant's summary agent works on the answer as its one item, its report agent does when the action's words include `report`, `analyze` or `analysis`, and an action whose words include `search`, `find` or `research` is a new `gateway_agent` request with the answer as its context. The summary or report agent is the one the runtime names (`GET /agents/route`) for the form and the source the search before the action was routed to (the `gateway.modality` of its reply), so the tenant's `route_agents` applies; when that reply names no one source (a request a rail blocked, or one about several sources), it is the registry's agent for the form. A processing agent that fails, or a route the runtime cannot name, fails the job and nothing is delivered. Then, using the text embedder's similarity to destination keyword phrases (a threshold per model: `0.71` for EmbeddingGemma 2), delivers the result to the detected destination (wiki, Telegram) — or just produces the result with no delivery if no destination matches (e.g. `"create a detailed report"`).

```bash
# Create a scheduled job
curl -sfX POST http://localhost:8000/admin/tenant/acme_corp/jobs \
  -H 'Content-Type: application/json' \
  -d '{"name": "daily-digest", "schedule": "0 8 * * *", "query": "summarize yesterday'"'"'s ingested videos", "post_actions": ["save to wiki"]}'

# List jobs for a tenant
curl http://localhost:8000/admin/tenant/acme_corp/jobs

# Delete a job (also deletes the backing CronWorkflow)
curl -sfX DELETE http://localhost:8000/admin/tenant/acme_corp/jobs/<job-id>

# Inspect the backing CronWorkflow directly (tenant_id is lowercased and
# '_'/':' replaced with '-' to form a valid RFC-1123 CronWorkflow name)
kubectl get cronworkflow tenant-job-acme-corp-<job-id> -n cogniverse
```

---

## Scheduled Maintenance Workflows

The chart renders one `CronWorkflow` per maintenance/optimization concern, gated by its own `argo.*.enabled` value. All are disabled at once if `argo.enabled=false`. A run still active after `argo.scheduledJobDeadlineSeconds` (23 h) is ended so it cannot hold back the next one; `agent-optimization` and `router-adapter` queue for the teacher and have no limit, and `serving-pause-reaper` bounds only its check pod (`argo.optimization.servingPauseReaper.checkDeadlineSeconds`, 5 minutes).

### Daily Backup (`{release}-backup-<service>`, default 3 AM UTC)

Rendered by `charts/cogniverse/templates/data-backup-cronworkflows.yaml`, gated by `hostStorage.backup.enabled`. One `CronWorkflow` per entry in `hostStorage.backup.services` (default: `vespa` via `kubectl exec` + `tar`, `phoenix` via a volume-mount snapshot), all sharing `hostStorage.backup.schedule` (default `"0 3 * * *"`). Each runs two steps — `dump` (tar the service's data into a workflow-scoped staging PVC) then `upload` (`mc cp` the tarball to `s3://<hostStorage.backup.bucket>/<service>/<timestamp>.tar`, then prune all but the most recent `hostStorage.backup.retainLast` snapshots, default 7).

The `kubectl-exec` dump step uses an image that provides both `/bin/sh` and
`kubectl`; the script needs the shell for pod discovery, timestamping, and
streaming the remote tar archive into the staging volume.

```bash
# View cron workflows (one per backed-up service)
kubectl get cronworkflow -n cogniverse -l app.kubernetes.io/component=backup

# Trigger manually
argo submit --from cronwf/cogniverse-backup-vespa -n cogniverse

# View history
argo list -n cogniverse --selector workflows.argoproj.io/cron-workflow=cogniverse-backup-vespa
```

### Weekly Agent Optimization (`{release}-agent-optimization`, default Sunday 3 AM UTC)

Chart `CronWorkflow` (`argo.optimization.agentOptimization`, schedule `0 3 * * 0`, tenant `"default"`) that runs the DSPy-based per-agent optimizers, then the workflow optimizer, then restarts the runtime deployment to pick up the new artifacts. Every optimizer step is a `templateRef` to `{release}-optimization-runner`'s `run-optimizer`:

1. **Profile ground truth** — `check-profile-ground-truth`; without an uploaded ground truth the profile steps are skipped.
2. **Profile labels** — `profile --stage labels` (48h), while the query encoders serve.
3. **Train agents** (`train-agents`, holding the `optimization-teacher` mutex when the teacher is on demand) — `make-room-for-teacher`, then `gateway-thresholds` (48h lookback), `entity-extraction` (48h) and `simba` (168h — spans the full week between runs) in parallel, then `profile` (48h).
4. **Restore serving** — `restore-serving` (when the teacher is on demand).
5. **Workflow** — `workflow` optimization (depends on the agent artifacts).
6. **Restart** — `kubectl rollout restart deployment/{release}-runtime` so the runtime picks up the freshly compiled DSPy modules.

```bash
# View schedule
kubectl get cronworkflow cogniverse-agent-optimization -n cogniverse

# Trigger manually
argo submit --from cronwf/cogniverse-agent-optimization -n cogniverse

# Suspend/resume
argo cron suspend cogniverse-agent-optimization -n cogniverse
argo cron resume cogniverse-agent-optimization -n cogniverse
```

### Daily Gateway Threshold Tuning (`{release}-daily-gateway`, default 4 AM UTC)

Chart `CronWorkflow` (`argo.optimization.dailyGateway`, schedule `0 4 * * *`, tenant `"__system__"`) — a lightweight, single-mode version of the weekly pipeline: runs `gateway-thresholds` (24h lookback) via `templateRef` to `{release}-optimization-runner`, then restarts the runtime deployment.

```bash
kubectl get cronworkflow cogniverse-daily-gateway -n cogniverse
argo submit --from cronwf/cogniverse-daily-gateway -n cogniverse
argo cron suspend cogniverse-daily-gateway -n cogniverse
```

### Router Adapter Training (`{release}-router-adapter`, default Saturday 2 AM UTC)

Rendered with the GPU run. Each `argo.optimization.gpuRun.schedule` it submits the optimization runner (`workflowTemplateRef`) with `mode=router-adapter` for `runtime.qualityMonitor.tenantId` (`concurrencyPolicy: Forbid`): the GPU run above pauses serving for the length of the training. The run's outcome is `optimization_cli --mode router-adapter`'s (see [optimization.md](../modules/optimization.md)).

### Synthetic Data Generation (`{release}-synthetic-generation`, default Saturday 1 AM UTC)

Chart `CronWorkflow` (`argo.optimization.syntheticGeneration`, schedule `0 1 * * 6`) runs `optimization_cli --mode synthetic --tenant-id default --agents query_enhancement,profile,routing,entity_extraction`. These are the optimizer outputs with active training-data consumers. `SyntheticDataService` generates tenant-grounded examples (50 per optimizer unless the run's `options` say otherwise) and submits each optimizer's batch for review: examples at or above the auto-approval threshold enter the tenant-qualified training dataset at once, the rest wait in the approval store until a reviewer approves them; the matching optimizer trains on the approved rows.

```bash
kubectl get cronworkflow cogniverse-synthetic-generation -n cogniverse
argo submit --from cronwf/cogniverse-synthetic-generation -n cogniverse
```

### Question Bank (`{release}-question-bank`, default 6:30 AM UTC, off by default)

Chart `CronWorkflow` (`argo.optimization.questionBank`: `enabled`, `schedule` `30 6 * * *`, `questionsPerDay` 40, `timeoutSeconds` 600) running `python -m cogniverse_runtime.question_bank_cli` for `runtime.qualityMonitor.tenantId` against the in-cluster runtime and Phoenix. Sends that day's slice of the tenant's question bank (`PUT /admin/tenants/{tenant_id}/question_bank`) through the gateway, so the quality monitor has answers to score on a tenant without user traffic. Fails when any question was not answered.

### Scheduled Distillation (`{release}-scheduled-distillation`, default 5 AM UTC)

Chart `CronWorkflow` (`argo.optimization.scheduledDistillation`, schedule `0 5 * * *`) running `python -m cogniverse_runtime.quality_monitor_cli --once --tenant-id default` against the in-cluster runtime and Phoenix. Forces a strategy-distillation pass on a fixed schedule so long stable periods (no detected quality drop) still produce new distilled strategies, rather than relying solely on `QualityMonitor`'s degradation trigger. Uses `cogniverse.primaryLLMModelBare` for its `--llm-model` argument since `quality_monitor_cli` posts directly to `/v1/chat/completions`. If that cycle submits a child optimization workflow, the child receives the same backend-selected runtime image, config map, service endpoints, and development source mount as the CronWorkflow pod.

```bash
kubectl get cronworkflow cogniverse-scheduled-distillation -n cogniverse
argo submit --from cronwf/cogniverse-scheduled-distillation -n cogniverse
```

### Daily Cleanup (`cogniverse-daily-cleanup`, 4 AM UTC)

Chart `CronWorkflow` (`argo.maintenance.cleanup`, schedule `0 4 * * *`) running `python -m cogniverse_runtime.optimization_cli --mode cleanup`. Five sections run in one pod:

- **Memory cleanup** — per-tenant `Mem0MemoryManager.cleanup_with_schema(build_default_registry())` (schema-driven TTLs from `KnowledgeRegistry`); sweeps every org / tenant from `organization_metadata` + `tenant_metadata`.
- **Log rotation** — required `LOG_DIR=/logs`, the container image's writable log directory; files older than `--log-retention-days` (chart `argo.maintenance.cleanup.logRetentionDays`, default 7) are removed.
- **Temp file cleanup** — required `TEMP_DIR=/tmp/cogniverse-cleanup`, an `emptyDir` mounted in the cleanup pod; files older than `TEMP_RETENTION_DAYS` (default 1) are removed. `TMPDIR` points to the same directory for Python temporary files.
- **Config metadata vacuum** — `VespaConfigStore.prune_all_configs(keep=CONFIG_KEEP_VERSIONS)` (default 10) — drains legacy `config_metadata` row bloat down to the latest N per `config_id`.
- **Deleted tenants** — `tenant_manager.forget_deleted_tenants` removes the deletion marks and the operation lease of tenants whose delete completed `DELETED_TENANT_RETENTION_DAYS` ago or earlier (chart `argo.maintenance.cleanup.deletedTenantRetentionDays`, default 7, at least 1). The marks refuse writes by work that began before the delete; a tenant whose delete never completed keeps them and is listed as `pending`.

Each section reports exact counts in the result dict — see [optimization.md `--mode cleanup`](../modules/optimization.md#17-mode-cleanup-memory-logs-temp-config-vacuum).

The CLI resolves cleanup roots and retention environment variables at startup. Both roots must be existing directories; empty paths, `/`, `/tmp`, `/var/tmp`, the user's home, and directories containing the interpreter or checkout are rejected. The pod's filesystem cleanup covers its own files; shared services retain their separate storage lifecycle.

```bash
# View workflow
kubectl get cronworkflow cogniverse-daily-cleanup -n cogniverse

# Check last run
argo list -n cogniverse --selector workflows.argoproj.io/cron-workflow=cogniverse-daily-cleanup --limit 1
```

### Monthly Reports (`cogniverse-monthly-reports`, 1st of month, 5 AM UTC)

Chart `CronWorkflow` (`argo.optimization.monthlyReports`, schedule `0 5 1 * *`) — two-step pipeline.

Step 1 (`generate-reports`): runs `optimization_cli --mode monthly-reports --reports-output-dir /reports --lookback-hours 720` against the in-cluster Phoenix and stages `usage-YYYYMM.json` + `performance-YYYYMM.json` onto a `reports-stage` PVC. Usage is per-org tenant counts + each tenant's `schemas_deployed`; performance is per-tenant span count, latency mean / p50 / p95, and `error_rate` (the share of spans that ended with an `ERROR` status) over the lookback window.

Step 2 (`upload-reports`): `mc` pod (`minio.mcImage`) that `mc cp`s the staged JSON into MinIO at `cogniverse-backups/reports/` (`hostStorage.backup.bucket` + `argo.optimization.monthlyReports.uploadPrefix`).

```bash
# View workflow
kubectl get cronworkflow cogniverse-monthly-reports -n cogniverse

# Trigger manually for testing
argo submit --from cronwf/cogniverse-monthly-reports -n cogniverse
```

### Chart LLM model helpers

The chart resolves the runtime's primary chat LLM into two helper templates in `templates/_helpers.tpl`:

- **`cogniverse.primaryLLMModel`** — DSPy / litellm form, prefixed with the provider (`openai/<bare-model>` for the vLLM student; `anthropic/<id>` for SaaS providers if overridden via `runtime.primaryLLM.model`). Used by DSPy LM construction (`create_dspy_lm`) where the prefix selects provider routing.
- **`cogniverse.primaryLLMModelBare`** — same model id **without** the provider prefix. Use this when calling an OpenAI-compatible `/v1/chat/completions` endpoint directly — vLLM serves the bare model name and returns 404 on the prefixed form. Used by the `quality-monitor` Deployment (`charts/.../all-resources.yaml`) and the scheduled-distillation cron (`charts/.../optimization-workflows.yaml`).

Resolution order for both: `runtime.primaryLLM.model` if set, else `inference.vllm_llm_student.model`.

---

## Optimization Modes Reference

All scheduled and on-demand optimization ultimately runs one `--mode` of `cogniverse_runtime.optimization_cli` in a pod templated by `{release}-optimization-runner` (see [Batch Optimization Workflow](#batch-optimization-workflow) above) or, for cleanup/reports, a dedicated `CronWorkflow` (see [Scheduled Maintenance Workflows](#scheduled-maintenance-workflows) above). There is no separate "module optimizer" vs. "DSPy optimizer" category split in the code — every mode below reads Phoenix spans (or a golden dataset, for `triggered`) and writes an artifact via `ArtifactManager`:

| Mode | What it optimizes | Reads |
|---|---|---|
| `simba` | `QueryEnhancementAgent`'s DSPy module (BootstrapFewShot over original→enhanced query pairs) | `cogniverse.query_enhancement` spans |
| `workflow` | Workflow templates + agent performance profiles | `cogniverse.orchestration` spans (via `OrchestrationEvaluator`) |
| `gateway-thresholds` | GLiNER confidence thresholds for the routing gateway | `cogniverse.gateway` spans |
| `online-routing-eval` | Persists per-span routing/confidence scores as telemetry annotations (no artifact) | `cogniverse.routing` spans (via `OnlineEvaluator`) |
| `online-eval` | Scores each agent type's spans with its registry evaluators and persists them as `online_eval.<evaluator>` annotations (no artifact) | every domain span type |
| `llm-annotate` | Labels the routing decisions `automation_rules.annotation_thresholds` flags for review with `LLMAutoAnnotator`, storing each label for a reviewer (no artifact) | `cogniverse.routing` spans |
| `profile-ground-truth-check` | Prints `present` or `absent` for the tenant's profile-selection ground truth; the weekly workflow's `when` reads it | `ArtifactManager` ground truth |
| `profile` | `ProfileSelectionAgent`'s DSPy module | `cogniverse.profile_selection` spans |
| `entity-extraction` | `EntityExtractionModule`'s DSPy module | `cogniverse.entity_extraction` spans |
| `synthetic` | Generates training examples for other modes via `SyntheticDataService` and submits them for review (auto-approving those at or above the threshold) | none (LLM-generated) |
| `routing` | `gateway-thresholds`, `entity-extraction` and `profile` in one pod | their spans |
| `unified` | `routing`, then `workflow` | their spans |
| `triggered` | Each flagged agent's DSPy module, then strategy distillation from the trigger dataset (`strategy_distillation`: status `success` with `strategies_distilled`, or `failed` with the error, which fails the run); `--stage eval` scores the golden set after serving is restored | golden/trigger dataset |
| `rollback` | Restores a tenant's active prompts/demos artifacts to a prior snapshotted version (self-reversible — snapshots the current version first) | `ArtifactManager` version history |
| `ab-compare` | Runs `RLMABRunner` over a Phoenix queries dataset to compare two RLM configurations ("arms"), emitting an `rlm.ab_compare` span per row | a saved Phoenix dataset (`query`/`context` columns) |
| `egress-netpol` | Emits Kubernetes `NetworkPolicy` YAMLs from each agent's `network_policies.deny_all_other` policy config | policy YAMLs on disk, not spans |
| `pause-serving` | Records that run `--run` stops the inference services `--services` (comma-separated), so a search on a stopped encoder answers that it is paused | config store (`serving_pause`) |
| `resume-serving` | Clears that record | config store (`serving_pause`) |
| `serving-pause-check` | Prints `paused` while a pause is recorded, else `clear`, as its whole stdout; a store that cannot answer exits 1 | config store (`serving_pause`) |
| `hold-quality-triggers` | Holds the quality monitor's triggers for `--holder` over the next `--hold-seconds`: it keeps evaluating but submits no optimization run (see [Trigger holds](../modules/evaluation.md)) | config store (`quality_trigger_hold`) |
| `release-quality-triggers` | Releases `--holder`'s hold | config store (`quality_trigger_hold`) |
| `cleanup` | Memory/log/temp/config housekeeping (no tenant) — see [Daily Cleanup](#daily-cleanup-cogniverse-daily-cleanup-4-am-utc) | DB/filesystem state |
| `monthly-reports` | Usage + performance JSON reports (no tenant) — see [Monthly Reports](#monthly-reports-cogniverse-monthly-reports-1st-of-month-5-am-utc) | Phoenix spans |

### Manual Workflow Submission

Submit optimization workflows on-demand via the chart WorkflowTemplate or the runtime API:

```bash
# Submit via the chart WorkflowTemplate directly
argo submit -n cogniverse \
  --from wftmpl/cogniverse-optimization-runner \
  -p mode=simba \
  -p tenant-id="acme_corp" \
  -p lookback-hours=48

# Or via the runtime API (creates and tracks the Argo Workflow for you;
# restricted to the modes GET /admin/tenant/optimize-modes lists)
curl -X POST http://localhost:8000/admin/tenant/acme_corp/optimize \
  -H 'Content-Type: application/json' \
  -d '{"mode": "simba"}'

# Poll the on-demand run's status (the web client uses this to render progress)
curl http://localhost:8000/admin/tenant/acme_corp/optimize/runs/<workflow-name>
```

### Monitoring Optimization Workflows

```bash
# On-demand runs submitted via POST /admin/tenant/{id}/optimize carry
# cogniverse.ai/* labels (see _build_optimization_workflow_manifest in
# libs/runtime/cogniverse_runtime/routers/tenant.py)
argo list -n cogniverse -l cogniverse.ai/trigger=manual
argo list -n cogniverse -l cogniverse.ai/tenant=acme_corp

# Scheduled runs are selected per-CronWorkflow (Argo doesn't propagate the
# CronWorkflow's own labels to the Workflows it spawns)
argo list -n cogniverse --selector workflows.argoproj.io/cron-workflow=cogniverse-agent-optimization

# Follow a specific run's logs
argo logs <workflow-name> -n cogniverse -f

# Inspect its node statuses
argo get <workflow-name> -n cogniverse -o json | jq '.status.nodes'
```

---

## Operations

### List All Workflows

```bash
# All workflows
argo list -n cogniverse

# Running workflows
argo list -n cogniverse --status Running

# Failed workflows
argo list -n cogniverse --status Failed

# Completed workflows
argo list -n cogniverse --status Succeeded
```

### Delete Workflows

```bash
# Delete specific workflow
argo delete <workflow-name> -n cogniverse

# Delete all completed workflows
argo delete --completed -n cogniverse

# Delete workflows older than 7 days
argo delete --older 7d -n cogniverse
```

### Retry Failed Workflows

```bash
# Retry workflow
argo retry <workflow-name> -n cogniverse

# Retry from specific node
argo retry <workflow-name> --node-field-selector displayName=ingest-videos -n cogniverse
```

### Suspend/Resume Workflows

```bash
# Suspend running workflow
argo suspend <workflow-name> -n cogniverse

# Resume suspended workflow
argo resume <workflow-name> -n cogniverse
```

---

## Monitoring

### View Logs

```bash
# All logs
argo logs <workflow-name> -n cogniverse

# Follow logs
argo logs <workflow-name> -f -n cogniverse

# Logs for specific step
argo logs <workflow-name> --node-field-selector displayName=ingest-videos -n cogniverse
```

### Workflow Status

```bash
# Detailed status
argo get <workflow-name> -n cogniverse

# Watch workflow progress
argo watch <workflow-name> -n cogniverse

# JSON output
argo get <workflow-name> -n cogniverse -o json
```

### Resource Usage

```bash
# Pod resource usage
kubectl top pods -n cogniverse -l workflows.argoproj.io/workflow=<workflow-name>

# Workflow metrics
kubectl get workflow <workflow-name> -n cogniverse -o jsonpath='{.status.resourcesDuration}'
```

---

## Best Practices

### Resource Management

1. **Set appropriate resource limits**
   ```yaml
   resources:
     requests:
       memory: "8Gi"
       cpu: "4"
     limits:
       memory: "16Gi"
       cpu: "8"
   ```

2. **Use volume claim templates for large data**
   ```yaml
   volumeClaimTemplates:
   - metadata:
       name: workspace
     spec:
       accessModes: ["ReadWriteOnce"]
       resources:
         requests:
           storage: 100Gi
   ```

### Error Handling

1. **Set backoff limits**
   ```yaml
   spec:
     backoffLimit: 3
     restartPolicy: OnFailure
   ```

2. **Use retryStrategy**
   ```yaml
   retryStrategy:
     limit: 3
     retryPolicy: "Always"
     backoff:
       duration: "1m"
       factor: 2
       maxDuration: "10m"
   ```

### Notifications

Configure workflow notifications:

```yaml
metadata:
  annotations:
    notifications.argoproj.io/subscribe.on-workflow-completion: |
      slack:your-channel
```

---

## Troubleshooting

### Workflow Stuck

```bash
# Check workflow status
argo get <workflow-name> -n cogniverse

# Check pod status
kubectl get pods -n cogniverse -l workflows.argoproj.io/workflow=<workflow-name>

# Delete stuck workflow
argo delete <workflow-name> -n cogniverse --force
```

### Pod Failures

```bash
# View pod logs
kubectl logs <pod-name> -n cogniverse

# Describe pod
kubectl describe pod <pod-name> -n cogniverse

# Check events
kubectl get events -n cogniverse --sort-by='.lastTimestamp'
```

### Storage Issues

```bash
# Check PVC status
kubectl get pvc -n cogniverse

# Describe PVC
kubectl describe pvc <pvc-name> -n cogniverse

# Check storage class
kubectl get storageclass
```

---

## Related Documentation

- [Kubernetes Deployment](kubernetes-deployment.md) - K8s setup
- [Deployment](deployment.md) - Deployment overview (use `cogniverse up`)
- [Multi-Tenant Operations](multi-tenant-ops.md) - Tenant management

---
