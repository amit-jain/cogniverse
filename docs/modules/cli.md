# CLI Module

**Package:** `cogniverse_cli` (Application Layer)
**Location:** `libs/cli/cogniverse_cli/`
**Entry point:** `cogniverse` (installed via `[project.scripts]` in `libs/cli/pyproject.toml`)

---

## Table of Contents

1. [Overview](#overview)
2. [Package Structure](#package-structure)
3. [Commands](#commands)
4. [Configuration](#configuration)
5. [Testing](#testing)
6. [Architecture Position](#architecture-position)

---

## Overview

The CLI package provides `cogniverse`, a Click-based command line tool for deploying and managing the Cogniverse stack on Kubernetes (k3d locally, or an existing cluster). It wraps `helm`, `kubectl`, and `k3d` invocations, resolves the Helm chart and workflow paths whether run from a monorepo checkout or an installed wheel, and adds client commands for the coding agent REPL, codebase indexing, knowledge graph queries, secrets sync, sandbox management, and Modal inference control.

Key responsibilities:

- **Stack lifecycle** — `up` / `down` / `start` / `stop` / `status` / `logs` for the full Helm release (Vespa, runtime, web client, Phoenix, LLM, Argo)
- **Cluster bootstrap** — creates/deletes a local k3d cluster, checks and installs prerequisites (`docker`, `kubectl`, `helm`)
- **Image handling** — detects the host's torch backend (cpu/cuda/rocm), builds workspace images (the runtime, the web client, and the sidecars the deploy values enable), pre-pulls third-party images one at a time, and imports every image into k3d independently with `k3d image import --mode direct` to bound peak memory; any failed pull or import stops the remaining image operations and aborts deployment
- **Secrets sync** — pushes the local HuggingFace token, Telegram token, and inference API key into cluster Secrets
- **Client commands** — `code` (interactive coding agent REPL), `index` (index a directory into Vespa for agent context search), `graph` (query the knowledge graph), `admin` (tenant/orphan reconciliation, including tenant-orphan removal), `sandbox` (OpenShell gateway management), `inference modal` (Modal service lifecycle)

---

## Package Structure

```mermaid
graph TD
    Root["<span style='color:#000'><b>cogniverse_cli/</b></span>"]

    Root --> Main["<span style='color:#000'><b>main.py</b><br/>Click entry point for stack, client, and inference commands</span>"]
    Root --> Cluster["<span style='color:#000'>cluster.py<br/>k3d lifecycle, prerequisites</span>"]
    Root --> Config["<span style='color:#000'>config.py<br/>Chart/workflow/config path resolution</span>"]
    Root --> Deploy["<span style='color:#000'>deploy.py<br/>helm install/uninstall</span>"]
    Root --> Images["<span style='color:#000'>images.py<br/>Backend detection, image build/import</span>"]
    Root --> Argo["<span style='color:#000'>argo.py<br/>Argo Workflows controller + templates</span>"]
    Root --> Health["<span style='color:#000'>health.py<br/>Service health polling</span>"]
    Root --> Secrets["<span style='color:#000'>secrets.py<br/>HuggingFace + Telegram + inference-key Secret sync</span>"]
    Root --> Sandbox["<span style='color:#000'>sandbox.py<br/>OpenShell sandbox gateway</span>"]
    Root --> Bridge["<span style='color:#000'>teacher_bridge.py<br/>Chat endpoint answered by the Claude Code CLI</span>"]
    Root --> Admin["<span style='color:#000'>admin.py<br/>Orphan reconciliation + messaging invites</span>"]
    Root --> Graph["<span style='color:#000'>graph.py<br/>Knowledge graph CLI commands</span>"]
    Root --> Code["<span style='color:#000'>code.py<br/>Interactive coding agent REPL</span>"]
    Root --> Streaming["<span style='color:#000'>streaming.py<br/>SSE streaming for the coding REPL</span>"]
    Root --> Index["<span style='color:#000'>index.py<br/>Directory indexing into Vespa</span>"]
    Root --> Constants["<span style='color:#000'>constants.py<br/>NAMESPACE, RELEASE_NAME, RUNTIME_URL</span>"]

    style Root fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Main fill:#ffcc80,stroke:#ef6c00,color:#000
    style Cluster fill:#81d4fa,stroke:#0288d1,color:#000
    style Config fill:#81d4fa,stroke:#0288d1,color:#000
    style Deploy fill:#81d4fa,stroke:#0288d1,color:#000
    style Images fill:#81d4fa,stroke:#0288d1,color:#000
    style Argo fill:#81d4fa,stroke:#0288d1,color:#000
    style Health fill:#81d4fa,stroke:#0288d1,color:#000
    style Secrets fill:#81d4fa,stroke:#0288d1,color:#000
    style Sandbox fill:#81d4fa,stroke:#0288d1,color:#000
    style Admin fill:#81d4fa,stroke:#0288d1,color:#000
    style Graph fill:#81d4fa,stroke:#0288d1,color:#000
    style Code fill:#81d4fa,stroke:#0288d1,color:#000
    style Streaming fill:#81d4fa,stroke:#0288d1,color:#000
    style Index fill:#81d4fa,stroke:#0288d1,color:#000
    style Constants fill:#81d4fa,stroke:#0288d1,color:#000
```

Top-level command modules live directly under `cogniverse_cli/`. `modal_inference/`
holds the service apps, including the student and teacher vLLM Modal apps;
`inference_endpoints.py` and `modal_inference_lifecycle.py` resolve endpoints
and drive the Modal lifecycle. Each service's contract (immutable model
revision, GPU candidates, secret requirements such as `requires_hf_token`)
comes from `cogniverse_foundation.inference_specs`, including the
`context_window` a vLLM service launches with and publishes.

The GLiClass server (`modal_inference/servers/gliclass.py`) serves
`POST /classify` for the gateway's router: the pinned
`knowledgator/gliclass-v4-edge` answering every question of a request, each
under the LoRA adapter the question names, on the device `DEVICE` names (see
`docs/operations/models-and-inference.md`). Its image is a
`DEVICE_IMAGE_BUILDS` entry: the service's `device` picks
`cogniverse/gliclass{,-cuda,-rocm}` and the `TORCH_BACKEND` it is built with.

The page embedder (`modal_inference/servers/pplx_page.py`) serves
`POST /v1/embeddings` for the pinned `perplexity-ai/pplx-embed-v2-context-0.6b`:
one 8-bit vector per query text, or one per horizontal band of a page image.
Its image is a `DEVICE_IMAGE_BUILDS` entry, `cogniverse/pplx-page-embed{,-cuda,-rocm}`.

The PyLate server (`modal_inference/servers/pylate.py`) serves `POST /pooling`
for per-token embeddings and `POST /windows`, which returns the character spans
that tile each text into pieces the pinned model encodes whole. The tokenizer
and the document window belong to the model, so ingestion asks the server where
to split and indexes one document per span.

---

## Commands

### Stack lifecycle

```bash
# Deploy the full stack (creates a k3d cluster if none exists, otherwise uses
# the discovered cogniverse* cluster). Derives each first-party image's dev tag
# from that image's build inputs, builds only tags absent from the host, and
# imports only tags absent from the k3d node. Third-party images are pulled one
# at a time. A failed pull, inventory, build, or import aborts deployment. After
# all imports, `up` helm-upgrades with per-image tag overrides; the runtime tag
# supplies the chart's scalar package version. After importing, `up` removes
# image generations older than the current one and the one before it (host and
# k3d node), then prunes the build cache no remaining image references. In dev
# mode the pods mount the
# working tree over the images, so day-to-day code changes only need a
# `kubectl rollout restart` of the affected deployment — rerun `cogniverse up` when
# dependencies, Dockerfiles, or the chart change (see "Development Workflow:
# Three Loops" in docs/DEVELOPER_GUIDE.md).
cogniverse up
cogniverse up --llm external --llm-url http://my-llm:8000/v1
cogniverse up --messaging  # also enable the Telegram gateway (needs TELEGRAM_BOT_TOKEN)

# Pause / resume a cluster without losing data. With no `--name`, the command
# resolves the active cogniverse* cluster; the dev cluster restores
# port-forwards, while the e2e cluster does not use them.
cogniverse stop                        # stop the active cluster
cogniverse stop --name cogniverse-e2e  # stop the e2e cluster explicitly
cogniverse start                       # resume the active cluster
cogniverse start --name cogniverse-e2e
# Both `up` (create) and `start` pin the cluster's CoreDNS upstreams to
# 1.1.1.1/8.8.8.8 (idempotent). k3d's default forwards to the host's
# /etc/resolv.conf — on hosts with a dead/localhost resolver every pod's
# external DNS fails and the vLLM pods crashloop with flapping NodePorts.

# Tear down
cogniverse down
cogniverse down --keep-data  # keep PVCs, only remove workloads

# Health of all services (also lists k3d clusters and their run state)
cogniverse status

# Tail logs for one service
cogniverse logs runtime --follow
```

`up` accepts `--llm {builtin,external}` and `--image-source` to override the workspace directory used for image builds. `builtin` (the default) serves the chat model from the in-cluster vLLM student pod; `external` requires `--llm-url`, which becomes `runtime.primaryLLM.apiBase`, and disables the student. `logs` targets one of `runtime`, `web`, `vespa`, `phoenix`, `llm`, `argo`.

Services with no NodePort — currently the Argo server (it runs in its own namespace) reachable at `localhost:2746` — are bridged by detached, self-restarting `kubectl port-forward` daemons recorded in `/tmp/cogniverse-port-forwards.pids`. `up` and `start` establish them when the resolved cluster is the canonical dev cluster; each first reaps the daemons a prior run recorded, so repeated runs never orphan an earlier restart-loop still retrying its bind. `down` and `stop` reap them for that same cluster.

### Modal inference

```bash
cogniverse inference modal deploy vllm_colpali denseon
cogniverse inference modal warm vllm_colpali denseon
cogniverse inference modal release vllm_colpali denseon
cogniverse inference modal status vllm_colpali denseon
cogniverse inference modal qualify vllm_colpali --gpu A10 --gpu L4
cogniverse inference modal undeploy vllm_colpali --confirm-service vllm_colpali
```

`cogniverse inference modal` uses `ModalInferenceLifecycle` from `modal_inference_lifecycle.py`. `deploy`, `release`, and `status` operate on one or more canonical Modal services; `warm` fetches authenticated endpoints and live runner counts; `qualify` picks the earliest configured GPU from the supplied candidates; `undeploy` requires an exact `--confirm-service` match.

`cogniverse_foundation.inference_specs` is the contract source for each
service's immutable model revision, GPU candidates, secret requirements, the
`context_window` a vLLM service launches with (`--max-model-len`) and publishes
(`max_model_len` on `/v1/models`), the pre-measurement
`boot_deadline_seconds` that Modal serving and the runtime teacher probe share
for scale-to-zero services, and the `scaledown_window` every service shares:
a container idle for 300 s scales to zero, chat models included.

### Coding agent

```bash
# Interactive REPL against the coding agent
cogniverse code --tenant acme --language python --iterations 5 --codebase ./my-repo
```

### Indexing

```bash
# Index a directory of source code into Vespa for agent context search
cogniverse index ./my-repo --type code --tenant acme

# Name the Vespa profile the runtime ingests with (default: the tenant's default for the content)
cogniverse index ./my-repo --type code --tenant acme --profile code_embeddinggemma2_sv

# Point text graph extraction at a GLiNER inference service (default: the URL in system configuration)
cogniverse index ./docs --type docs --tenant acme --gliner-url http://localhost:29007
```

`--type code` and `--type docs` are implemented (each file is uploaded without naming a profile, so the runtime indexes it under the tenant's default profiles for its content type, and every ingest that starts is awaited; `docs` also runs markdown/text graph extraction); `video` is accepted but prints a not-yet-implemented notice. Each file is uploaded to `/ingestion/upload` and polled (`libs/cli/cogniverse_cli/index.py`) to a terminal state — `complete`, `partial`, `failed` or `cancelled` — then a knowledge-graph extraction pass runs locally (tree-sitter for code, GLiNER for text) and POSTs the resulting nodes/edges to `/graph/upsert`. Per-file graph-extraction failures are counted and listed in the run summary as graph errors rather than silently producing zero nodes.

An ingestion job is counted as indexed only when its terminal result reports a
positive integer `documents_fed`. A terminal `complete` result with zero,
missing, boolean, or otherwise invalid `documents_fed` is a per-file indexing
error, not success; it appears in the error list and does not increment
`files_indexed`. A `partial` ingest is an error naming its failed segments
(`<segment_id> (<error_type>)`) and is not counted as indexed. Graph extraction remains a separate best-effort pass, so its
failure is reported under `graph_errors` without rewriting the ingestion
result.

### Knowledge graph

```bash
cogniverse graph stats --tenant acme
cogniverse graph search "authentication flow" --tenant acme --top-k 10
cogniverse graph neighbors <node_id> --tenant acme --depth 1
cogniverse graph path <source_node> <target_node> --tenant acme --max-depth 4
```

Every `graph` subcommand resolves the tenant from `--tenant`, falling back to `$COGNIVERSE_TENANT_ID`; if neither is set the command exits with an error pointing at `POST /admin/tenants`. Failures use the same exit codes as `cogniverse admin`: 2 when the runtime is unreachable, 3 on a non-200 or non-JSON response — so scripts can branch on failure instead of parsing output.

### Admin

`libs/cli/cogniverse_cli/admin.py` implements the commands wired by
`libs/cli/cogniverse_cli/main.py`. Incomplete reconciliation responses return
exit code 3 rather than a clean-cluster report.

```bash
# List both orphan classes and tenant-orphan document counts (dry-run)
cogniverse admin reconcile-orphans

# Drop the registry-orphans
cogniverse admin reconcile-orphans --confirm --runtime-url http://localhost:28000

# Also drop schemas whose tenant no longer has a tenant_metadata record
cogniverse admin reconcile-orphans --confirm --tenant-orphans

# List ingest-bucket prefixes whose tenant is gone, then delete their objects
cogniverse admin reconcile-ingest-orphans
cogniverse admin reconcile-ingest-orphans --confirm

# Report, then apply, merges of article-prefixed KG nodes into their twins
cogniverse admin merge-article-nodes --tenant acme:acme
cogniverse admin merge-article-nodes --tenant acme:acme --apply --exclude the_who

# Mint a messaging invite token for a tenant
cogniverse admin invite acme:alice
cogniverse admin invite acme:alice --expires-in-hours 2 --runtime-url http://localhost:28000
```

`admin invite` calls `POST /admin/messaging/invite` and prints the token plus the
`/start <token>` line the user sends to the bot to link their chat account to
that tenant. Tokens are single-use and expire (24h by default). Exit codes match
the rest of `cogniverse admin`: 2 when the runtime is unreachable, 3 on a
non-200, 4 when the runtime answers without a token.

### Secrets

```bash
cogniverse secrets sync              # warn on anything missing
cogniverse secrets sync --required   # fail on anything missing
```

Syncs the cluster Secrets the chart mounts but does not create:

| Secret | Key | Source |
|---|---|---|
| `hf-token` | `HF_TOKEN` | `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`, else `~/.cache/huggingface/token` |
| `cogniverse-messaging-secrets` | `telegram-bot-token` | `TELEGRAM_BOT_TOKEN` |
| `cogniverse-inference-api-key` | `COGNIVERSE_INFERENCE_API_KEY` | `COGNIVERSE_INFERENCE_API_KEY` |

Every secret resolves through the same order, most specific first:

1. the environment variable — CI, or an explicit one-off override
2. `./.env` — project-local, gitignored
3. `~/.env` — shared across checkouts on this machine
4. any tool-specific location (only `~/.cache/huggingface/token`, for `HF_TOKEN`)

Each `.env` may be a **directory** holding one `<VAR>.env` file per secret (the
file may contain `VAR=value` or just the bare value), or a **single file** of
`KEY=value` lines. Both are read, so a project `.env` overrides `~/.env`
per-variable rather than wholesale — you can keep shared credentials in your
home copy and override just one of them per checkout.

The messaging deployment reads `TELEGRAM_BOT_TOKEN` from
`cogniverse-messaging-secrets`; without this sync the gateway pod cannot start
when `messaging.enabled=true`. The runtime and ingestor read
`COGNIVERSE_INFERENCE_API_KEY` from `cogniverse-inference-api-key` (an
optional secretKeyRef, so a fully-local stack starts without it) to
authenticate outbound calls to `https://*.modal.run` inference endpoints.

### Sandbox

```bash
cogniverse sandbox sync     # re-sync OpenShell gateway certs after rotation
cogniverse sandbox status   # show gateway install/running/cluster-sync state
```

### Teacher bridge

```bash
cogniverse teacher-bridge serve --token-file ~/.cogniverse/teacher-bridge.token \
    --host 172.21.0.1 --port 28450 --model sonnet --effort medium
```

Serves an OpenAI-compatible chat endpoint on this host whose every request is
answered by one `claude --print` call (`teacher_bridge.py`), so a development
cluster can name the Claude Code CLI signed in here as its training teacher.
The CLI's own sign-in pays for each call: the endpoint is for the person
signed in on this host and is not a deployment option.

| Route | Token | Answer |
|---|---|---|
| `GET /health` | no | `{"status": "ok"}` |
| `GET /v1/models` | no | the one id (`--model`) with `max_model_len` (`--context-window`) |
| `POST /tokenize` | no | `count`: the messages' bytes plus 8 per message, a bound no tokenizer exceeds |
| `POST /v1/chat/completions` | bearer from `--token-file` | one CLI call's reply |

Each CLI call runs in an empty directory with `CLI_FLAGS`: no tools, no user
or project settings, hooks, skills or MCP servers, no stored session. System
messages become the system prompt; earlier turns are written out above the
last user message; a `json_schema` response format becomes the CLI's
`--json-schema` and the reply is its structured output. `temperature`,
`max_tokens` and `seed` have no CLI counterpart and are ignored; `stream` and
`n` above 1 are refused.

At most `--max-concurrent` (2) calls run at once and at most `--daily-calls`
(500) start per UTC day of the process; past the cap a request gets 429. A CLI
error is a 502 carrying the CLI's message and its name for the failure
(`no_credential` when it is not signed in), a 429 from the model API is a 429,
and a call still running after `--call-timeout` (180 s) is killed and answered
504. `serve` refuses to start when `claude` is not on `PATH` or when
`ANTHROPIC_API_KEY` is set, since print mode would bill that key instead of
the sign-in.

#### Start it automatically

`deploy/teacher_bridge/cv-teacher-bridge.service` is a systemd user service
that runs the bridge from this checkout's `.venv`. It starts at login and is
started again 10 s after any exit. From the repository root, with `claude`
signed in and `uv sync` done:

```bash
# The token is the cluster's COGNIVERSE_INFERENCE_API_KEY.
install -d -m 700 ~/.cogniverse
(umask 077; printf '%s\n' "$COGNIVERSE_INFERENCE_API_KEY" > ~/.cogniverse/teacher-bridge.token)

systemctl --user enable --now "$PWD/deploy/teacher_bridge/cv-teacher-bridge.service"
curl http://172.21.0.1:28450/health
```

The service is linked, not copied, so the checkout has to stay where it is.
To have the bridge run from boot, before anyone logs in, also run
`loginctl enable-linger`.

| Task | Command |
|---|---|
| State | `systemctl --user status cv-teacher-bridge` |
| Logs | `journalctl --user -u cv-teacher-bridge` |
| Load new bridge code | `systemctl --user restart cv-teacher-bridge` |
| Stop and no longer start it | `systemctl --user disable --now cv-teacher-bridge` |

`BRIDGE_HOST`, `BRIDGE_PORT`, `BRIDGE_MODEL`, `BRIDGE_EFFORT` and
`BRIDGE_DAILY_CALLS` are set in the service file; `BRIDGE_HOST` is the gateway
address of the k3d network, which pods can reach. Change them for one host with
`systemctl --user edit cv-teacher-bridge`:

```ini
[Service]
Environment=BRIDGE_MODEL=sonnet
```

The cluster's `inference.vllm_llm_teacher` values name the same bridge:

```yaml
inference:
  vllm_llm_teacher:
    externalUrl: "http://172.21.0.1:28450"
    trainingOnly: true
    model: claude-opus-5-6
```

---

## Configuration

`resolve_project_root()` (in `config.py`) walks up from the current directory looking for a `pyproject.toml` with a `[tool.uv.workspace]` table and `project.name = "cogniverse"` to find the monorepo root; another uv workspace is skipped. When the CLI is installed as a wheel (no such root), the same functions fall back to bundled package data under `cogniverse_cli/data/`: the Helm chart with its dependency charts, the Argo workflow templates and the configuration tree. `libs/cli/hatch_build.py` bundles the git-tracked files under `charts/cogniverse`, `workflows` and `configs` into both the sdist and the wheel (a wheel built from the unpacked sdist carries the same files), and fails the build when an asset listed in `required-assets` in `libs/cli/pyproject.toml` is missing.

Environment variables read across CLI commands:

| Variable | Used by | Purpose |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | `up --messaging`, `secrets sync` | Required to enable the messaging gateway |
| `COGNIVERSE_INFERENCE_API_KEY` | `up`, `secrets sync`, `inference modal` | Bearer key pushed to the cluster as `Secret/cogniverse-inference-api-key`; authenticates Modal-hosted inference endpoints |
| `COGNIVERSE_TENANT_ID` | `graph`, `code`, `index` | Default tenant when `--tenant` is omitted |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | `up`, `secrets sync` | HuggingFace token pushed to the cluster as `Secret/hf-token`; also checked from `~/.cache/huggingface/token` |
| `COGNIVERSE_TORCH_BACKEND` | `up` | Overrides host torch-backend auto-detection (`cpu`/`cuda`/`rocm`) used to pick image tags and device-values overlays |
| `COGNIVERSE_K3D_PORTS` | `up` (cluster create) | Full override of the k3d loadbalancer port list (comma-separated) |
| — | `create_cluster(ports=…)` | Entries may be plain ints (1:1 host:node mapping) or `"host:node"` strings mapping an offset host port onto a chart NodePort — the e2e suite maps 33xxx host ports onto the canonical NodePorts so its cluster never collides with a dev cluster's |
| `COGNIVERSE_K3D_EXTRA_PORTS` | `up` (cluster create) | Ports added on top of the default k3d loadbalancer port list |
| `COGNIVERSE_K3D_EXCLUDE_PORTS` | `up` (cluster create) | Ports subtracted from the k3d loadbalancer port list |
| `OPENSHELL_GATEWAY_HOST_PORT` | `sandbox sync`, `sandbox status` | Host port for the OpenShell gateway (default `28080`) |

---

## Testing

```bash
uv run pytest tests/cli/unit/ -v --tb=long
```

One test module per source module: `test_main.py` (`up`/`down`/`status`/`logs`/`start`/`stop`, builtin and external LLM options, port-forward start/reap wiring), `test_cluster.py` (prerequisite checks, k3d lifecycle, orphan-free port-forward restart/stop), `test_config.py` (chart/workflow path resolution in dev vs. installed mode), `test_deploy.py` (Helm install/upgrade/uninstall, release-existence classification), `test_images.py` (torch-backend detection, image build/import), `test_argo.py` (WorkflowTemplate/CronWorkflow filtering), `test_health.py` (URL polling and health snapshots), `test_secrets_sync.py` (hf-token + inference-key sync), `test_sandbox_cli.py` (OpenShell gateway install/sync/status, and readiness as an mTLS handshake against a local TLS server holding certificates the test issues), `test_code_cli.py` (A2A request building, SSE event parsing, the REPL session, slash commands, and `index.py`'s `collect_files` filtering), and `test_admin_and_graph_cli.py` (orphan reconciliation, graph stats/search/upsert payloads) — each against a mocked `subprocess`/`kubectl`/`helm`/`httpx` boundary.

`tests/cli/integration/test_installed_assets.py` builds the wheel from the checkout and from an unpacked sdist, installs it into a clean Python 3.12 environment, resolves every path helper from an unrelated directory against the tracked source files' hashes, and renders the packaged chart with `helm template`.

`tests/cli/integration/test_gateway_reboot_survival.py` starts its own OpenShell gateway through `ensure_host_gateway()` (`cogniverse_cli/sandbox.py`) in a private config root, terminates the container's init, and asserts Docker restarts the same container with the same certs, the same certificate served on the same port, and that the next bootstrap reuses it.

`tests/cli/unit/test_teacher_bridge.py` drives the bridge with a stand-in `claude` executable (`tests/utils/claude_cli_stand_in.py`) that replays replies recorded from the real CLI (`tests/cli/data/claude_cli/`) and logs how it was called; `tests/cli/integration/test_teacher_bridge_live.py` (`local_only`) makes real calls with the CLI signed in on the host and fails when the CLI's result fields differ from the recordings. `tests/runtime/integration/test_teacher_through_bridge.py` builds training's teacher LM on the served bridge and reads the request back from what the CLI was handed.

`tests/e2e/test_coding_cli_e2e.py` and `tests/e2e/test_graph_cli_e2e.py` exercise the `index`, `code`, and `graph` commands against a real running runtime (upload → ingest → graph upsert round-trip).

---

## Architecture Position

```mermaid
flowchart TB
    subgraph AppLayer["<span style='color:#000'>Application Layer</span>"]
        CLI["<span style='color:#000'>cogniverse-cli ◄─ YOU ARE HERE<br/>Deployment + operator client</span>"]
        Runtime["<span style='color:#000'>cogniverse-runtime</span>"]
    end

    CLI -->|helm/kubectl/k3d| K8s(("<span style='color:#000'>Kubernetes cluster</span>"))
    CLI -->|HTTP| Runtime

    style AppLayer fill:#90caf9,stroke:#1565c0,color:#000
    style CLI fill:#64b5f6,stroke:#1565c0,color:#000
    style Runtime fill:#64b5f6,stroke:#1565c0,color:#000
```

`cogniverse-cli` imports shared inference contracts from `cogniverse-foundation`,
and `cogniverse index` extracts each file's knowledge graph in the CLI process
with `cogniverse-agents`' code and document extractors before posting it to
`/graph/upsert`. It drives deployed services over `kubectl`/`helm` and the
runtime's HTTP API.

**Dependencies:** `click`, `cogniverse-foundation`, `cogniverse-agents`, `fastapi`, `uvicorn`, `rich`, `httpx`, `httpx-sse`, `modal`, `pathspec`, `pyyaml`, `setuptools-scm`

**Dependents:** none (standalone entry point)

---

## Related

- [Runtime Module](./runtime.md) - HTTP API the CLI's client commands call
- [Messaging Module](./messaging.md) - Telegram gateway enabled via `cogniverse up --messaging`
