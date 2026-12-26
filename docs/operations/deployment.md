# Deployment Guide

---

## Overview

This guide covers verified, implemented deployment patterns:

- **Local Development**: Docker-based setup for development

- **Modal Serverless**: GPU-accelerated VLM frame description generation

- **Multi-Tenant**: Schema deployment and isolation

### Core Services
- **Vespa**: Multi-tenant vector database (ports 8080, 19071)
- **Phoenix**: Telemetry dashboard + OTLP collector (ports 6006, 4317)
- **vLLM student**: chat model `google/gemma-4-12B-it-qat-w4a16-ct` for DSPy, agents and judges (port 8000; host port 29010 on k3d)

### Runtime and Agents
The deployed system runs a single **Runtime** process (port 8000) that
exposes REST + an in-process A2A JSON-RPC server (`/a2a`). All **25**
agents registered in `configs/config.json` `agents.*` (16 enabled by
default, 8 knowledge/federation agents shipped disabled — see the full
roster table below) are registered with an in-process `AgentRegistry`
and dispatched directly by the
Runtime — they are not separate deployments or A2A services on their
own ports. `gateway_agent` is the routing entry point that hands off
to the specialized agents.

`search_agent.py`, `summarizer_agent.py`, `detailed_report_agent.py`,
and `text_analysis_agent.py` each expose their own standalone FastAPI
app with a `uvicorn.run(...)` call, for running that one agent alone
during development (default ports 8002, 8003, 8004, 8005
respectively) — this is not how the chart deploys the system. All
other agent classes (`gateway_agent`,
`entity_extraction_agent`, `query_enhancement_agent`,
`profile_selection_agent`, `image_search_agent`,
`audio_analysis_agent`, `document_agent`, `deep_research_agent`,
`coding_agent`, and the nine knowledge/federation agents) have no
standalone entry point at all; a `port` value on their constructor or
in `configs/config.json` is agent-config metadata used to build the
A2A card, not a way to launch them as their own server.

---

## Service Architecture

```mermaid
flowchart TB
    Client["<span style='color:#000'>Client / Web client</span>"]

    Client --> Runtime["<span style='color:#000'>Runtime<br/>Port 8000<br/>REST + A2A JSON-RPC</span>"]

    subgraph Registry["<span style='color:#000'>In-process AgentRegistry dispatch</span>"]
      Gateway["<span style='color:#000'>gateway_agent</span>"]
      Planner["<span style='color:#000'>search_plan_agent</span>"]
      Search["<span style='color:#000'>search_agent</span>"]
      Summarizer["<span style='color:#000'>summarizer_agent</span>"]
      DetailedReport["<span style='color:#000'>detailed_report_agent</span>"]
      QueryEnh["<span style='color:#000'>query_enhancement_agent</span>"]
      EntityExt["<span style='color:#000'>entity_extraction_agent</span>"]
    end

    Runtime --> Gateway
    Gateway --> Search
    Gateway --> DetailedReport
    Gateway -->|complex| Planner
    Planner --> Search
    Planner --> DetailedReport
    Planner -->|step the router names| QueryEnh
    Planner -->|step the router names| EntityExt
    Runtime --> Summarizer

    Search --> Vespa["<span style='color:#000'>Vespa<br/>Port 8080, 19071<br/>Vector Database</span>"]
    Runtime -.-> Phoenix["<span style='color:#000'>Phoenix<br/>Port 6006, 4317<br/>Telemetry</span>"]
    Summarizer --> Student["<span style='color:#000'>vLLM student<br/>Port 8000<br/>Chat LLM</span>"]

    Vespa --> VespaData[("<span style='color:#000'>Video Embeddings</span>")]
    Phoenix --> PhoenixData[("<span style='color:#000'>Experiments</span>")]
    Student --> StudentData[("<span style='color:#000'>Models</span>")]

    style Client fill:#90caf9,stroke:#1565c0,color:#000
    style Runtime fill:#ffcc80,stroke:#ef6c00,color:#000
    style Gateway fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Planner fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Search fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Summarizer fill:#ce93d8,stroke:#7b1fa2,color:#000
    style DetailedReport fill:#ce93d8,stroke:#7b1fa2,color:#000
    style QueryEnh fill:#ce93d8,stroke:#7b1fa2,color:#000
    style EntityExt fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Vespa fill:#a5d6a7,stroke:#388e3c,color:#000
    style Phoenix fill:#a5d6a7,stroke:#388e3c,color:#000
    style Student fill:#a5d6a7,stroke:#388e3c,color:#000
    style VespaData fill:#b0bec5,stroke:#546e7a,color:#000
    style PhoenixData fill:#b0bec5,stroke:#546e7a,color:#000
    style StudentData fill:#b0bec5,stroke:#546e7a,color:#000
```

The diagram above shows the core dispatch path with a representative
subset of agents. All 26 registered agents are dispatched the
same way, through the in-process `AgentRegistry` — none of them run as
separate deployments.

### Complete Agent Roster

`configs/config.json` `agents.*` registers 26 agents. 18 are enabled
by default; the 8 disabled ones are knowledge-graph and multi-tenant
federation agents.

**Generation + Routing Agents**

| Agent | Enabled | Purpose |
|-------|---------|---------|
| `gateway_agent` | yes | LLM-free A2A entry point that classifies queries via GLiNER and routes simple ones directly, complex ones to the planned search. |
| `search_plan_agent` | yes | Plans the further searches a planned request needs from what its first search found; found by its `search_planning` capability, never a route or a plan step. |
| `cited_answer_agent` | yes | Writes a planned request's answer from the hits, each sentence citing the hits it rests on; found by its `cited_answer` capability, never a route or a plan step. |
| `summarizer_agent` | yes | A2A summarizer that turns search results into structured summaries with a thinking phase and VLM visual analysis. |
| `detailed_report_agent` | yes | A2A agent that generates comprehensive detailed reports (executive summary, findings, technical + visual analysis, recommendations) with optional RLM synthesis. |
| `profile_selection_agent` | yes | Uses DSPy LLM reasoning to pick the optimal backend search profile for a query, with a heuristic fallback. |
| `query_enhancement_agent` | yes | Expands and rewrites queries with synonyms, context, and RRF variants using DSPy. |
| `entity_extraction_agent` | yes | Tiered NER agent: fast GLiNER + SpaCy path (no LLM) with a DSPy ChainOfThought fallback. |

**Search & Analysis Agents**

| Agent | Enabled | Purpose |
|-------|---------|---------|
| `search_agent` | yes | Multi-modal retrieval agent that searches Vespa across video/image/text/audio/document modalities with DSPy query rewriting and RRF ensemble fusion. |
| `code_search_agent` | yes | Searches the tenant's code files for the functions, classes and settings the query asks about, with the tenant's default code profile (`code_embeddinggemma2_sv`); a `SearchAgent` instance. |
| `wiki_search_agent` | yes | Searches the tenant's wiki pages for the decisions, plans and summaries the query asks about, with the tenant's default wiki profile (`wiki_semantic`); a `SearchAgent` instance. |
| `image_search_agent` | yes | Image search on the tenant's photo profile (`image_embeddinggemma2_sv` under the GPU overlays, or multi-vector `image_colpali_mv`), with `semantic` and `hybrid` modes and image-to-image lookup. |
| `document_agent` | yes | Dual-strategy document search over the tenant's page profile (pages as images) and text profile, with a `visual`, `text`, `hybrid` or keyword-based `auto` strategy. |
| `text_analysis_agent` | yes | Runtime-configurable DSPy text analysis agent (sentiment/summary/entities) with per-tenant persisted config and its own FastAPI `/analyze` endpoint. |
| `audio_analysis_agent` | yes | Whisper transcription + Vespa audio search agent supporting transcript (BM25), acoustic (CLAP nearest-neighbor), and hybrid modes. |

**Research + Coding Agents**

| Agent | Enabled | Purpose |
|-------|---------|---------|
| `deep_research_agent` | yes | Multi-step research agent that decomposes a query, iteratively gathers evidence via parallel searches, and synthesizes a cited report. |
| `coding_agent` | yes | Iterative coding agent that searches code semantically, plans and generates code with DSPy, and runs it in an OpenShell sandbox, looping on failures. |

**Knowledge-Graph & Reasoning Agents** (all disabled by default except `audit_explanation_agent`)

| Agent | Enabled | Purpose |
|-------|---------|---------|
| `citation_tracing_agent` | no | Read-only agent that walks a memory's provenance chain back to its primary sources. |
| `contradiction_reconciliation_agent` | no | Resolves conflict sets by applying a knowledge schema's contradiction policy over member memories. |
| `multi_document_synthesis_agent` | no | Synthesises a coherent answer across N source documents while preserving the citation graph. |
| `kg_traversal_agent` | no | Structurally walks `kg_node`/`entity_fact` and `kg_edge` memories from a seed entity into a node+edge graph view. |
| `temporal_reasoning_agent` | no | Compares a subject's knowledge across explicit time windows using `provenance.written_at`. |
| `knowledge_summarization_agent` | no | Distills a knowledge subgraph into a structured, citation-aware summary with optional admin-gated promotion to the org trunk. |
| `audit_explanation_agent` | yes | Explains why a given answer memory was produced — its derivation chain, per-source trust, and active contradictions. |

**Multi-Tenant + Federation Agents** (disabled by default)

| Agent | Enabled | Purpose |
|-------|---------|---------|
| `cross_tenant_comparison_agent` | no | Read-only A2A agent that compares per-tenant views of one subject across all tenants in an org via the federation read path. |
| `federated_query_agent` | no | Read-only A2A agent that answers a free-text query by aggregating federated reads across multiple tenants in the same org, with an optional RLM summariser. |

None of the 26 agents run on their own port in a deployed cluster —
they are all dispatched in-process by the Runtime. See
[Runtime and Agents](#runtime-and-agents) above for which ones also
expose a standalone dev-mode FastAPI server.

---

## Local Development

### Quick Setup

```bash
# Clone repository
git clone https://github.com/amit-jain/cogniverse.git
cd cogniverse

# Install uv 0.12.19, then dependencies with the PyTorch extra for this host
curl -LsSf https://astral.sh/uv/0.12.19/install.sh | sh
scripts/install_with_gpu.sh

# Start Vespa
docker run -d --name vespa \
  -p 8080:8080 -p 19071:19071 \
  -v vespa-data:/opt/vespa/var \
  vespaengine/vespa:latest

# Start Phoenix
docker run -d --name phoenix \
  -p 6006:6006 -p 4317:4317 \
  -v phoenix-data:/data \
  -e PHOENIX_WORKING_DIR=/data \
  arizephoenix/phoenix:latest

# Verify services
curl http://localhost:8080/ApplicationStatus  # Vespa
curl http://localhost:6006/health            # Phoenix
curl http://localhost:29010/v1/models        # chat LLM
```

The chat LLM is the endpoint at `llm_config.primary.api_base` in
`configs/config.json` (`http://localhost:29010/v1`, the vLLM student of a
`cogniverse up` cluster); point it at any OpenAI-compatible endpoint
serving `google/gemma-4-12B-it-qat-w4a16-ct`.

### Service Ports

| Service | Port | Protocol | Purpose |
|---------|------|----------|---------|
| **Vespa HTTP** | 8080 | HTTP | Document feed & search queries |
| **Vespa Config** | 19071 | HTTP | Schema deployment |
| **Phoenix** | 6006 | HTTP | Telemetry & experiments dashboard |
| **Phoenix OTLP** | 4317 | gRPC | OTLP span collection (served by Phoenix) |
| **vLLM student** | 8000 (k3d host: 29010) | HTTP | OpenAI-compatible chat completions |
| **Runtime** | 8000 | HTTP | REST API + in-process A2A JSON-RPC entry point |

None of the 26 agents registered under `configs/config.json`
`agents.*` (see [Complete Agent Roster](#complete-agent-roster) above)
have their own port in a deployed cluster — all are dispatched
in-process by the Runtime. Only `search_agent.py`, `summarizer_agent.py`,
`detailed_report_agent.py`, and `text_analysis_agent.py` define their
own standalone FastAPI app + `uvicorn.run(...)` for running that one
agent on its own during development (default ports 8002, 8003, 8004,
and 8005 respectively). All other agent classes have no standalone
entry point — `gateway_agent`'s constructor defaults `port=8014`, `entity_extraction_agent`'s `port=8010`,
`profile_selection_agent`'s `port=8011`, and `query_enhancement_agent`'s
`port=8012`, but these are only agent-config metadata (used to build
the A2A card), not a way to run the agent as its own server. The nine
knowledge-graph/federation agent classes work the same way, using
their own `_DEFAULT_PORT` module constants (8019–8027, one port per
agent in roster order) purely as A2A card metadata.

### Environment Configuration

Create a `.env` file in the workspace root:

```bash
# Backend (read by BootstrapConfig — REQUIRED)
BACKEND_URL=http://localhost
BACKEND_PORT=8080

# Config file path (optional — defaults to configs/config.json)
# COGNIVERSE_CONFIG=/path/to/config.json

# Tenant ID is per-request (not an env var)
# Agents receive tenant_id in each A2A task payload
```

---

## Deployment Options

Cogniverse supports multiple deployment methods depending on your needs:

### Unified Deployment (k3d/Helm)

Full-stack bring-up on a fresh machine. Two strategies share the same
cluster deploy: **A** — all inference served by local cluster pods;
**B** — selected inference services on Modal, called by the cluster over
`https://*.modal.run`.

#### Prerequisites

- `docker`, `kubectl`, `helm` (checked by `cogniverse up`; it offers to
  install what is missing), plus `k3d` when no existing Kubernetes cluster
  is reachable.
- `uv` with the workspace synced (see
  [Setup & Installation](setup-installation.md)); `cogniverse` is the CLI
  entry point.

#### Credentials

The secret syncs resolve each value in this order: the environment
variable, then `./.env`, then `~/.env` (each may be a directory holding one
`<VAR>.env` file per secret, or a single file of `KEY=value` lines), then
any tool-specific location.

| Value | Cluster Secret | Needed for |
|---|---|---|
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`, else `~/.cache/huggingface/token` | `hf-token` | Gated HuggingFace models (e.g. the Gemma LLM) |
| `TELEGRAM_BOT_TOKEN` | `cogniverse-messaging-secrets` | `--messaging` only |
| `COGNIVERSE_INFERENCE_API_KEY` | `cogniverse-inference-api-key` | Strategy B only |

#### Strategy A — fully local

```bash
cogniverse up          # flags: --llm builtin|external, --llm-url,
                       # --image-source, --messaging, --sandbox, --sandbox-endpoint
cogniverse status
```

`cogniverse up` runs, in order: environment detection (a running k3d
cluster counts as local); prerequisite check; k3d cluster create with NodePort range `1-65535`, workspace
/ HF-cache / host-storage mounts and AMD GPU device mounts, then CoreDNS
upstreams pinned to `1.1.1.1 8.8.8.8` (cluster start fails if pinning
fails); image build + `k3d image import` + prune of the superseded
generation; values composition (`values.k3s.yaml` plus
`values.<backend>.yaml` for the detected torch backend); third-party image
pre-pull; secret syncs (`hf-token`, `cogniverse-inference-api-key` — each a
warn-and-skip when the local value is absent); Argo controller install;
sandbox wiring; `helm install/upgrade` of release `cogniverse` into
namespace `cogniverse`; workflow-template deploy; `kubectl wait` for pod
readiness (300s); port-forwards and HTTP health checks (Vespa `:19071`,
Runtime `:28000`, Web client `:28400`, Phoenix `:26006`, Argo `:2746`).

`--llm builtin` (the default) serves the chat model from the in-cluster
vLLM student. `--llm external --llm-url <url>` sets
`runtime.primaryLLM.apiBase` to that OpenAI-compatible endpoint and
disables the student.

Re-sync cluster Secrets later with `cogniverse secrets sync`
(`--required` fails instead of warning).

The k3d cluster is a single node whose memory the release reserves almost
fully, so nothing rolls with a surge pod: the model, runtime and storage
Deployments use `Recreate`, and `values.k3s.yaml` sets
`global.rollingUpdate` to `maxSurge: 0, maxUnavailable: 1` for the two that
roll pod by pod (web, ingestor). Elsewhere `global.rollingUpdate` is empty
and they keep the Kubernetes default.

#### Strategy B — local cluster + Modal-hosted inference

Modal credentials stay on the control plane — they are never synced to the
cluster. `modal token new` writes `~/.modal.toml`; `MODAL_TOKEN_ID` /
`MODAL_TOKEN_SECRET` override it per-process.

1. Generate the shared bearer key and store it where the sync reads it:

   ```bash
   mkdir -p ~/.env
   openssl rand -hex 32 > ~/.env/COGNIVERSE_INFERENCE_API_KEY.env
   ```

2. Create the Modal-side secrets the apps require:

   ```bash
   modal secret create cogniverse-inference-api-key \
     COGNIVERSE_INFERENCE_API_KEY=$(cat ~/.env/COGNIVERSE_INFERENCE_API_KEY.env)
   modal secret create hf-token HF_TOKEN=<token>   # vllm_llm_student and vllm_llm_teacher only
   ```

3. Deploy and warm the Modal services (canonical names: `vllm_colpali`,
   `colbert_pylate`, `code_colbert_pylate`, `denseon`, `gliner`,
   `vllm_llm_student`, `vllm_llm_teacher`, `vllm_asr`, `clap_embed`,
   `face_embed`):

   ```bash
   cogniverse inference modal deploy vllm_llm_student vllm_asr
   cogniverse inference modal warm vllm_llm_student vllm_asr   # prints each base URL
   ```

4. Point the chart at the printed endpoints: set
   `inference.<svc>.externalUrl` in the values overlay the deploy applies
   (`values.k3s.yaml` + `values.<backend>.yaml` for `cogniverse up`;
   `values.prod.yaml` for prod), or `--set` it on a manual `helm upgrade`.
   The service keeps its `INFERENCE_SERVICE_URLS` entry, pointed at Modal,
   and its local pod, Service, model-cache PVC, and image build are
   skipped — see
   [Models and Inference](models-and-inference.md#modal-hosted-services-inferencesvcexternalurl).
   `externalUrl` is rejected on `vllm_llm_student`, whose endpoint is
   overridden via `runtime.primaryLLM.apiBase` instead; `vllm_llm_teacher`
   accepts `externalUrl`.

5. `cogniverse up`. The sync places the key in
   `cogniverse-inference-api-key`; the runtime and ingestor resolve the
   Modal URLs from `INFERENCE_SERVICE_URLS` and attach
   `Authorization: Bearer $COGNIVERSE_INFERENCE_API_KEY` to
   `https://*.modal.run` calls. After rotating the key, re-run
   `cogniverse secrets sync` and recreate the Modal secret.

**See detailed guides:**

- [Kubernetes Deployment Guide](kubernetes-deployment.md) - K8s/K3s/Helm deployment

- [Istio Service Mesh Guide](istio-service-mesh.md) - Service mesh with mTLS, Phoenix tracing, multi-cluster routing by tenant

- [Argo Workflows Guide](argo-workflows.md) - Batch processing workflows

---

## Modal Deployment (Serverless GPU)

Heavy inference services run on Modal via the `cogniverse inference modal`
lifecycle (`deploy` / `warm` / `release` / `status` / `qualify` /
`undeploy`), authenticated with `COGNIVERSE_INFERENCE_API_KEY`. Setup,
service names, and the per-service `inference.<svc>.externalUrl` chart
override are covered in
[Unified Deployment — Strategy B](#strategy-b-local-cluster-modal-hosted-inference)
and [Models and Inference](models-and-inference.md#modal-hosted-services-inferencesvcexternalurl).

---

## Multi-Tenant Schema Deployment

Cogniverse supports multi-tenant deployment with per-tenant schema isolation.

### Schema Deployment (runtime admin API)

All production schema deployment goes through the runtime's admin API
so it funnels through ``SchemaRegistry.deploy_schema`` and the
``VespaBackend.deploy_schemas`` merge path (which discovers deployed
document types from the live cluster and refuses to silently drop
peer-tenant schemas). The in-cluster init job at
``charts/cogniverse/templates/init-jobs.yaml`` wires this up as a
post-install step that registers each ``.Values.config.tenants`` entry
(``POST /admin/tenants``; a 409 for an already registered tenant proceeds)
and deploys ``.Values.config.defaultProfiles.video`` (none when it is empty)
for it:

```bash
RUNTIME_URL="http://$HOST:$PORT"

# Register a tenant (creates tenant metadata records)
curl -sfX POST "$RUNTIME_URL/admin/tenants" \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id": "acme:production"}'

# Deploy a profile's content schema for that tenant
curl -sfX POST "$RUNTIME_URL/admin/profiles/video_embeddinggemma2_sv_chunk_30s/deploy" \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id": "acme:production", "force": false}'
```

**Tenant-Aware Schema Deployment (programmatic path — what the admin
API calls internally)**:

```python
from cogniverse_foundation.config.utils import create_default_config_manager, get_config
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.registries.schema_registry import SchemaRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_vespa.backend import VespaBackend
from pathlib import Path

# Initialize configuration (SYSTEM_TENANT_ID reads cluster-wide base config;
# per-tenant overrides merge in when a specific tenant is resolved later.)
config_manager = create_default_config_manager()
config = get_config(tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager)

# Get the cluster-wide backend config that tenant overrides merge on top of.
backend_config = config_manager.get_backend_config(tenant_id=SYSTEM_TENANT_ID)

# Initialize schema loader
schemas_dir = Path("configs/schemas")
schema_loader = FilesystemSchemaLoader(schemas_dir)

# Initialize backend with all required parameters
# VespaBackend constructor requires:
#   backend_config: BackendConfig instance (REQUIRED)
#   schema_loader: SchemaLoader instance (REQUIRED)
#   config_manager: ConfigManager instance (REQUIRED)
backend = VespaBackend(
    backend_config=backend_config,
    schema_loader=schema_loader,
    config_manager=config_manager
)

# Initialize schema registry
registry = SchemaRegistry(
    config_manager=config_manager,
    backend=backend,
    schema_loader=schema_loader
)

# Deploy schemas for multiple real tenants. There is no "default" tenant
# in cogniverse — every tenant must have been registered via the admin
# API or created here programmatically.
tenants = ["acme_corp", "globex_inc"]

for tenant_id in tenants:
    # This example deploys only the video content schemas; the same
    # pattern applies to any other profile schema (image_colpali_mv,
    # audio_content, document_text, document_visual, lateon_mv,
    # code_lateon_mv) by adjusting the filter below.
    all_schemas = schema_loader.list_available_schemas()
    video_schemas = [
        s for s in all_schemas
        if s.startswith("video_") and not s.endswith("_metadata")
    ]

    for base_schema in video_schemas:
        # Deploy tenant-specific schema (name: {base_schema}_{tenant_id})
        tenant_schema_name = registry.deploy_schema(
            tenant_id=tenant_id,
            base_schema_name=base_schema,
            force=False
        )
        print(f"Deployed: {tenant_schema_name}")
```

### Deploy Schemas

```bash
# Production: loop tenant × profile against the runtime admin API
# (same pattern as the Helm init job):
RUNTIME_URL="http://localhost:28000"
for tenant in acme:production globex:staging; do
  curl -sfX POST "$RUNTIME_URL/admin/tenants" \
    -H 'Content-Type: application/json' \
    -d "{\"tenant_id\": \"$tenant\"}"
  # Add every content profile the tenant needs, e.g.:
  #   video_embeddinggemma2_sv_chunk_30s image_embeddinggemma2_sv document_text_embeddinggemma2_sv
  for profile in video_embeddinggemma2_sv_chunk_30s; do
    curl -sfX POST "$RUNTIME_URL/admin/profiles/$profile/deploy" \
      -H 'Content-Type: application/json' \
      -d "{\"tenant_id\": \"$tenant\"}"
  done
done
```

**Note:** Deploy through the runtime admin API, which preserves peer-tenant
schemas through redeploys. A failed profile deploy answers 500
(`error: schema_deploy_failed`); the runtime log names the cause.

### Available Schemas

The `configs/schemas/` directory (26 files) breaks down into three
categories:

- **Content/profile schemas** — one per `configs/config.json`
  `profiles.*` entry, deployed on demand through
  `POST /admin/profiles/{profile}/deploy` and always tenant-suffixed.
- **Knowledge/memory schemas** — `agent_memories`, `knowledge_graph`,
  `provenance`, `wiki_pages`. Also tenant-suffixed, but deployed
  automatically on tenant bootstrap (`memory_init.py`,
  `ingestion_worker/worker.py`) rather than through the profile-deploy
  route.
- **Cluster-wide metadata schemas** — `organization_metadata_schema.json`,
  `tenant_metadata_schema.json`, `config_metadata_schema.json`,
  `adapter_registry_schema.json`. Never tenant-suffixed; one instance
  serves the whole cluster.

The schema names inside the schema JSON files do not include the
`_schema.json` suffix.

| Schema File | Schema Name (in JSON) | Profile | Embedding Model | Dimensions | Tenant Suffix |
|-------------|----------------------|---------|-----------------|------------|---------------|
| `video_colpali_smol500_mv_frame_schema.json` | `video_colpali_smol500_mv_frame` | `video_colpali_smol500_mv_frame` | TomoroAI/tomoro-colqwen3-embed-4b | 320 per patch | `_<tenant_id>` |
| `video_colqwen_omni_mv_chunk_30s_schema.json` | `video_colqwen_omni_mv_chunk_30s` | `video_colqwen_omni_mv_chunk_30s` | TomoroAI/tomoro-colqwen3-embed-4b | 320 per patch | `_<tenant_id>` |
| `video_embeddinggemma2_sv_chunk_6s_schema.json` | `video_embeddinggemma2_sv_chunk_6s` | `video_embeddinggemma2_sv_chunk_6s` | google/embeddinggemma-2 | 768 | `_<tenant_id>` |
| `video_embeddinggemma2_sv_chunk_30s_schema.json` | `video_embeddinggemma2_sv_chunk_30s` | `video_embeddinggemma2_sv_chunk_30s` | google/embeddinggemma-2 | 768 sign bits (96 bytes) | `_<tenant_id>` |
| `image_colpali_mv_schema.json` | `image_colpali_mv` | `image_colpali_mv` | TomoroAI/tomoro-colqwen3-embed-4b | 320 per patch | `_<tenant_id>` |
| `image_embeddinggemma2_sv_schema.json` | `image_embeddinggemma2_sv` | `image_embeddinggemma2_sv` | google/embeddinggemma-2 | 768 sign bits (96 bytes) | `_<tenant_id>` |
| `audio_content_schema.json` | `audio_content` | `audio_clap_semantic` | laion/clap-htsat-unfused | 128 per token + 512 dense | `_<tenant_id>` |
| `audio_clap_embeddinggemma2_schema.json` | `audio_clap_embeddinggemma2` | `audio_clap_embeddinggemma2` | laion/clap-htsat-unfused, google/embeddinggemma-2 | 512 dense + 768 dense | `_<tenant_id>` |
| `audio_embeddinggemma2_schema.json` | `audio_embeddinggemma2` | `audio_embeddinggemma2` | google/embeddinggemma-2 | 768 dense | `_<tenant_id>` |
| `document_text_embeddinggemma2_sv_schema.json` | `document_text_embeddinggemma2_sv` | `document_text_embeddinggemma2_sv` | google/embeddinggemma-2 | 768 | `_<tenant_id>` |
| `document_pplx_page_mv_schema.json` | `document_pplx_page_mv` | `document_pplx_page_mv` | perplexity-ai/pplx-embed-v2-context-0.6b | 1024 sign bits (128 bytes) per band | `_<tenant_id>` |
| `document_embeddinggemma2_sv_schema.json` | `document_embeddinggemma2_sv` | `document_embeddinggemma2_sv` | google/embeddinggemma-2 | 768 | `_<tenant_id>` |
| `document_text_schema.json` | `document_text` | `document_text_semantic` | lightonai/LateOn | 128 per token | `_<tenant_id>` |
| `document_text_pplx_schema.json` | `document_text_pplx` | `document_text_pplx` | perplexity-ai/pplx-embed-v1-0.6b | 1024 8-bit values | `_<tenant_id>` |
| `document_visual_schema.json` | `document_visual` | `document_visual_colpali` | TomoroAI/tomoro-colqwen3-embed-4b | 320 per patch | `_<tenant_id>` |
| `lateon_mv_schema.json` | `lateon_mv` | `lateon_mv` | lightonai/LateOn | 128 per token | `_<tenant_id>` |
| `code_embeddinggemma2_sv_schema.json` | `code_embeddinggemma2_sv` | `code_embeddinggemma2_sv` | google/embeddinggemma-2 | 768 | `_<tenant_id>` |
| `code_lateon_mv_schema.json` | `code_lateon_mv` | `code_lateon_mv` | lightonai/LateOn-Code-edge | 48 per token | `_<tenant_id>` |

Knowledge/memory schemas (tenant-suffixed, bootstrap-deployed — no
`profiles.*` entry):

| Schema File | Schema Name (in JSON) | Deployed by |
|-------------|----------------------|-------------|
| `agent_memories_schema.json` | `agent_memories` | `memory_init.py`, `MemoryManager` |
| `knowledge_graph_schema.json` | `knowledge_graph` | `main.py` tenant bootstrap, `ingestion_worker/worker.py` |
| `provenance_schema.json` | `provenance` | `provenance_store.py` |
| `wiki_pages_schema.json` | `wiki_pages` | `main.py` tenant bootstrap |

**Example:** For tenant `acme_corp`, content-schema deployment produces
`video_embeddinggemma2_sv_chunk_30s_acme_corp_acme_corp`,
`image_embeddinggemma2_sv_acme_corp_acme_corp`, `document_pplx_page_mv_acme_corp_acme_corp`, and so on for
every profile deployed for that tenant; bootstrap deployment produces
`agent_memories_acme_corp_acme_corp`, `knowledge_graph_acme_corp_acme_corp`,
`provenance_acme_corp_acme_corp`, and `wiki_pages_acme_corp_acme_corp`.

Each tenant gets completely isolated schemas with their own documents and indexes.

---

## Monitoring & Observability

### Phoenix Dashboard Access

```bash
# Access local Phoenix dashboard
open http://localhost:6006

# View tenant-specific traces (each tenant has isolated project)
# Project names follow "cogniverse-{tenant_id}" (TelemetryConfig
# .get_project_name; there is no "default" tenant/project):
#   - cogniverse-acme_corp:acme_corp
#   - cogniverse-globex_inc:globex_inc
```

### Phoenix Telemetry Integration

Phoenix telemetry is automatically enabled with **per-tenant project isolation**:

**Tracked Spans (per tenant):**

- Query processing spans (tenant-specific)

- Agent routing decisions (tenant-isolated)

- Vespa search operations (tenant schema-specific)

- Embedding generation (tenant context)

- Multi-modal reranking (tenant metrics)

**Tenant Isolation:**

- Each tenant has its own Phoenix project

- No cross-tenant trace visibility

- Tenant-specific experiment tracking

- Isolated span datasets per tenant

**Example Span Attributes:**
```json
{
  "tenant_id": "acme_corp:acme_corp",
  "schema_name": "video_embeddinggemma2_sv_chunk_30s_acme_corp_acme_corp",
  "phoenix_project": "cogniverse-acme_corp:acme_corp",
  "query": "machine learning tutorial",
  "agent_type": "search"
}
```

---

## Troubleshooting

### Vespa Connection Issues

```bash
# Check Vespa health
curl http://localhost:8080/state/v1/health

# Restart Vespa
docker restart vespa

# Check logs
docker logs vespa
```

### Phoenix Not Recording Spans

```bash
# Check Phoenix is running
docker ps | grep phoenix

# Verify OTLP endpoint is reachable (Phoenix serves OTLP on port 4317)
curl -s http://localhost:4317 || echo "Phoenix OTLP not reachable"

# Check Phoenix logs
docker logs phoenix
```

---

## SDK Package Deployment

### Building Distribution Packages

```bash
# Build all 12 SDK packages for distribution
for dir in libs/*/; do
  echo "Building $(basename $dir)..."
  (cd "$dir" && uv build)
done

# Packages created in dist/ directory (all 12 packages):
# Foundation Layer:
# - cogniverse-sdk-0.1.0-py3-none-any.whl
# - cogniverse-foundation-0.1.0-py3-none-any.whl
# Core Layer:
# - cogniverse-core-0.1.0-py3-none-any.whl
# - cogniverse-evaluation-0.1.0-py3-none-any.whl
# - cogniverse-telemetry-phoenix-0.1.0-py3-none-any.whl
# Implementation Layer:
# - cogniverse-agents-0.1.0-py3-none-any.whl
# - cogniverse-vespa-0.1.0-py3-none-any.whl
# - cogniverse-synthetic-0.1.0-py3-none-any.whl
# - cogniverse-finetuning-0.1.0-py3-none-any.whl
# Application Layer:
# - cogniverse-runtime-0.1.0-py3-none-any.whl
# - cogniverse-cli-0.1.0-py3-none-any.whl
# - cogniverse-messaging-0.1.0-py3-none-any.whl
```

### Installing from Wheels

```bash
# Install core package only
pip install dist/cogniverse-core-0.1.0-py3-none-any.whl

# Install agents package (includes core dependency)
pip install dist/cogniverse-agents-0.1.0-py3-none-any.whl

# Install all packages
pip install dist/*.whl
```

### Publishing to PyPI (Optional)

```bash
# Build all packages
for dir in libs/*/; do
  (cd "$dir" && uv build)
done

# Publish to PyPI
for dir in libs/*/; do
  (cd "$dir" && uv publish)
done
```

---

## Related Documentation

- [Setup & Installation](setup-installation.md) - Complete installation guide for UV workspace
- [Configuration](configuration.md) - Multi-tenant configuration management
- [Multi-Tenant Operations](multi-tenant-ops.md) - Multi-tenant deployment patterns
- [Istio Service Mesh](istio-service-mesh.md) - Production service mesh with mTLS and Phoenix tracing
- [SDK Architecture](../architecture/sdk-architecture.md) - SDK package structure
- [Performance & Monitoring](performance-monitoring.md) - Performance targets and monitoring
- [Modal-hosted services](models-and-inference.md#modal-hosted-services-inferencesvcexternalurl) - Serverless GPU serving
