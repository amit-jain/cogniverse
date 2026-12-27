# Live Demo Guide

A hands-on companion to [Intelligent Query Routing](../architecture/intelligent-query-routing.md) and [Evaluation & Optimization Loop](../architecture/evaluation-optimization-loop.md). Walk through deploying, bootstrapping, ingesting, searching, and evaluating — demonstrating the techniques from those docs in a live setting.

---

## 1. Prerequisites & Quick Start

### Environment Setup

```bash
# Clone and install (UV workspace — resolves all 12 packages)
git clone <repo-url> && cd cogniverse
uv sync

# Every `cogniverse index` / `cogniverse code` / `cogniverse graph` command needs a
# tenant — pass `--tenant <id>` per-command, or export it once here:
export COGNIVERSE_TENANT_ID=acme:production
```

### Verify Installation

```bash
# Check the workspace packages are installed
uv run python -c "import cogniverse_core; print('Core OK')"
uv run python -c "import cogniverse_vespa; print('Vespa client OK')"
uv run python -c "import cogniverse_runtime; print('Runtime OK')"
```

---

## 2. Service Architecture

### Topology

```mermaid
graph TB
    subgraph "Kubernetes (k3d) Stack"
        VESPA["<span style='color:#000'>Vespa<br/>:8080 Query/Doc<br/>:19071 Config<br/>:19092 Metrics</span>"]
        RUNTIME["<span style='color:#000'>Runtime (FastAPI)<br/>container :8000<br/>host :28000</span>"]
        WEB["<span style='color:#000'>Web client (Node)<br/>container :4000<br/>host :28400</span>"]
        PHOENIX["<span style='color:#000'>Phoenix (Arize)<br/>container :6006, OTLP gRPC :4317<br/>host :26006, :4317</span>"]
        LLM["<span style='color:#000'>vLLM student (gemma-4-12B-it-qat-w4a16-ct)<br/>container :8000<br/>host :29010</span>"]
    end

    RUNTIME -->|"Query/Ingest"| VESPA
    RUNTIME -->|"Telemetry (OTLP gRPC :4317)"| PHOENIX
    WEB -->|"AG-UI runs, admin API"| RUNTIME
    RUNTIME -->|"LLM inference"| LLM

    USER(("<span style='color:#000'>User</span>")) --> WEB
    USER --> RUNTIME

    style VESPA fill:#90caf9,stroke:#1565c0,color:#000
    style RUNTIME fill:#a5d6a7,stroke:#388e3c,color:#000
    style WEB fill:#ffcc80,stroke:#ef6c00,color:#000
    style PHOENIX fill:#ce93d8,stroke:#7b1fa2,color:#000
    style LLM fill:#ffcc80,stroke:#ef6c00,color:#000
```

Runtime, the web client, Phoenix and the vLLM student each listen on the port
shown above *inside* their container. `cogniverse up` creates the k3d cluster with a
host-port mapping per service (`libs/cli/cogniverse_cli/cluster.py`
`DEFAULT_PORTS`), so from your host machine you reach them on different,
higher-numbered ports. Vespa's host ports match its container ports. There is no separate OTel Collector — Runtime exports
spans directly to Phoenix's built-in OTLP gRPC receiver on `:4317`.

### Port Reference

All commands below assume the stack is running via `cogniverse up` (k3d) and use the **host** port.

| Service | Host Port | Purpose | Health Check |
|---------|-----------|---------|--------------|
| **Vespa** | 8080 | Query & Document API | `curl http://localhost:19071/state/v1/health` |
| **Vespa** | 19071 | Config Server API | (same as above) |
| **Vespa** | 19092 | Metrics endpoint (container-only, not published by the k3d loadbalancer) | — |
| **Runtime** | 28000 | Unified FastAPI (search, ingest, agents, events, tenant admin) — container port 8000 | `curl http://localhost:28000/health` |
| **Web client** | 28400 | The Cogniverse UI — container port 4000 | `curl http://localhost:28400/healthz` |
| **Phoenix** | 26006 | Evaluation & observability UI — container port 6006 | — |
| **Phoenix** | 4317 | OTLP gRPC span receiver (Runtime sends telemetry here directly) | — |
| **vLLM student** | 29010 | Chat LLM inference (`google/gemma-4-12B-it-qat-w4a16-ct`) — container port 8000 | `curl http://localhost:29010/health` |
| **Argo** | 2746 | Argo Workflows API (optimization CronWorkflows) | — |

Tenant management is not a separate service in the k3d stack — it's
served by the Runtime itself at `$RUNTIME_URL/admin/tenants` (see
[Bootstrap](#3-bootstrap-tenant-schema-setup) below). A standalone
`tenant_manager.py` process (default port 9000) is also available for
lightweight local bootstrap without the full Runtime image; see Path B.

### Launch & Verify

```bash
# Start all services via k3d
cogniverse up

# Check status
cogniverse status
```

---

## 3. Bootstrap: Tenant & Schema Setup

The system requires a **tenant** before you can ingest or search. Tenant creation automatically provisions the organization and deploys schemas.

### Path A: Via the Runtime's Tenant API (Recommended for Demo)

> **Note**: The tenant-management endpoints (`admin/tenant_manager.py`) are
> mounted straight into the Runtime's FastAPI app under `/admin` — there is
> no separate tenant service to start. Hit them on the Runtime's own host
> port (`28000` after `cogniverse up`).

This is the single-call bootstrap. Creating a tenant:
1. Auto-creates the organization if it doesn't exist
2. Deploys all requested schemas to Vespa
3. Creates tenant metadata

```bash
RUNTIME_URL=http://localhost:28000

# Create a tenant — this bootstraps everything
curl -X POST "$RUNTIME_URL/admin/tenants" \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "acme:production",
    "created_by": "admin",
    "base_schemas": [
      "video_embeddinggemma2_sv_chunk_6s",
      "video_embeddinggemma2_sv_chunk_30s"
    ]
  }'
```

**Response** (`schemas_deployed` lists the requested base schema names —
the live Vespa schema is each of these suffixed with `_{org_id}_{tenant_name}`):
```json
{
  "tenant_full_id": "acme:production",
  "org_id": "acme",
  "tenant_name": "production",
  "schemas_deployed": [
    "video_embeddinggemma2_sv_chunk_6s",
    "video_embeddinggemma2_sv_chunk_30s"
  ],
  "status": "active",
  "created_at": 1736938200000
}
```

**Schema naming convention**: `{base_schema}_{org_id}_{tenant_name}` (e.g.
`video_embeddinggemma2_sv_chunk_6s_acme_production` — the actual Vespa schema
name; `GET /admin/profiles/{profile}?tenant_id=...` or the
`/admin/profiles/{profile}/deploy` response's `tenant_schema_name` field
returns it directly).

```bash
# Verify tenant exists
curl "$RUNTIME_URL/admin/tenants/acme:production"

# List all tenants for the org
curl "$RUNTIME_URL/admin/organizations/acme/tenants"
```

### Path B: Via CLI Scripts (Dev Setup)

Schema deployment always flows through the runtime admin API so it
goes through `SchemaRegistry.deploy_schema` and the live-Vespa merge
path:

```bash
RUNTIME_URL=http://localhost:28000

# Deploy a profile's content schema for a tenant
curl -sfX POST "$RUNTIME_URL/admin/profiles/video_embeddinggemma2_sv_chunk_6s/deploy" \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id": "acme:production", "force": false}'

# Multiple profiles for the same tenant
for profile in video_embeddinggemma2_sv_chunk_6s video_embeddinggemma2_sv_chunk_30s; do
  curl -sfX POST "$RUNTIME_URL/admin/profiles/$profile/deploy" \
    -H 'Content-Type: application/json' \
    -d '{"tenant_id": "acme:production"}'
done
```

**Alternative: standalone tenant-manager (no Runtime image needed).**
`cogniverse_runtime.admin.tenant_manager` also runs as its own FastAPI app —
useful for bootstrapping tenants against Vespa before the full Runtime
image is built. It serves the identical `/admin/tenants` and
`/admin/organizations` routes on its own port (default `9000`):

```bash
uv run python -m cogniverse_runtime.admin.tenant_manager &

curl -X POST http://localhost:9000/admin/tenants \
  -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme:production", "created_by": "admin"}'
```

### Schema Profiles

| Profile | Model | Embedding Dims | Strategy | Chunk Size |
|---------|-------|---------------|----------|------------|
| `video_colpali_smol500_mv_frame` | Tomoro ColQwen3 (off by default) | 320d (multi-vector, 1024 patches) | Frame-based | per-frame |
| `video_colqwen_omni_mv_chunk_30s` | Tomoro ColQwen3 | 320d (multi-vector, 1024 patches) | Chunk-based | 30s |
| `video_embeddinggemma2_sv_chunk_6s` | EmbeddingGemma 2 (`google/embeddinggemma-2`) | 768d (single-vector) | Chunk-based, 1 fps frames plus audio | 6s |
| `video_embeddinggemma2_sv_chunk_30s` | EmbeddingGemma 2 (`google/embeddinggemma-2`) | 768 sign bits (single-vector, 96 bytes) | Chunk-based, 1 fps frames | 30s |

**Key distinctions:**
- **Tomoro ColQwen3** — multi-vector patch embeddings (1024 patches per frame/chunk), matched via MaxSim
- **EmbeddingGemma 2** — one dense embedding per 6s chunk, built from the chunk's frames and audio, in the same space as text; matched via angular (cosine) distance, so a text query retrieves clips directly
- **`_sv_` profiles** — single-vector (one dense embedding per chunk); `_mv_` profiles — multi-vector (patch/token embeddings per frame or chunk)

---

## 4. Video Ingestion Pipeline

### Pipeline Flow

```mermaid
flowchart LR
    V["<span style='color:#000'>Video Files</span>"] --> KF["<span style='color:#000'>Keyframe<br/>Extraction</span>"]
    KF --> T["<span style='color:#000'>Transcription<br/>(Whisper)</span>"]
    KF --> E["<span style='color:#000'>Embedding<br/>Generation</span>"]
    T --> META["<span style='color:#000'>Metadata<br/>Assembly</span>"]
    E --> META
    META --> VESPA["<span style='color:#000'>Feed to<br/>Vespa</span>"]

    subgraph "Per Profile"
        KF
        T
        E
    end

    style V fill:#90caf9,stroke:#1565c0,color:#000
    style KF fill:#ffcc80,stroke:#ef6c00,color:#000
    style T fill:#ffcc80,stroke:#ef6c00,color:#000
    style E fill:#ffcc80,stroke:#ef6c00,color:#000
    style META fill:#ce93d8,stroke:#7b1fa2,color:#000
    style VESPA fill:#a5d6a7,stroke:#388e3c,color:#000
```

Each profile defines its own keyframe extraction strategy, embedding model, and chunking approach. Multiple profiles can run in parallel against the same videos.

### Ingestion Commands

`--tenant-id` is required — there is no default tenant; register one first via [Bootstrap](#3-bootstrap-tenant-schema-setup).
The 6s profile needs `vllm_omni_embed`, `vllm_asr` and `clap_embed`; the 30s profile also needs `vllm_llm_student`.

```bash
# Single profile — quick test
uv run python scripts/run_ingestion.py \
  --tenant-id acme:production \
  --video_dir data/testset/evaluation/sample_videos \
  --backend vespa \
  --profile video_embeddinggemma2_sv_chunk_6s

# Multi-profile — compare retrieval approaches
uv run python scripts/run_ingestion.py \
  --tenant-id acme:production \
  --video_dir data/testset/evaluation/sample_videos \
  --backend vespa \
  --profile video_embeddinggemma2_sv_chunk_6s \
           video_embeddinggemma2_sv_chunk_30s

# Test mode — limited frames for faster iteration
uv run python scripts/run_ingestion.py \
  --tenant-id acme:production \
  --video_dir data/testset/evaluation/sample_videos \
  --backend vespa \
  --profile video_embeddinggemma2_sv_chunk_6s \
  --test-mode --max-frames 1
```

### Sample Videos (10 test files)

| File | Content |
|------|---------|
| `v_-6dz6tBH77I.mp4` | Discus throwing |
| `v_-D1gdv_gQyw.mp4` | Man lighting fire |
| `v_-HpCLXdtcas.mkv` | Man lifting barbell |
| `v_-IMXSEIabMM.mp4` | Shoveling snow |
| `v_-MbZ-W0AbN0.mp4` | Furniture polish demonstration |
| `v_-cAcA8dO7kA.mp4` | Dirt bike crash |
| `v_-nl4G-00PtA.mp4` | Man washing dishes |
| `v_-pkfcMUIEMo.mp4` | Snow shoveling demonstration |
| `v_-uJnucdW6DY.mp4` | Kids playing with ball |
| `v_-vnSFKJNB94.mp4` | Diving maneuvers |

### Interpreting Output

Watch the log output for:
- **docs/sec** — ingestion throughput per profile
- **Success rate** — percentage of videos successfully processed
- **Embedding dimensions** — confirms the profile schema matches (320d for ColPali, 768d for EmbeddingGemma 2, etc.)

```bash
# Follow logs during ingestion
tail -f outputs/logs/*.log
```

---

## 5. Search & Query Execution

### Ranking Strategies

The system supports 9 ranking strategies, from simple keyword matching to hybrid reranking:

| Strategy | Technique | When to Use |
|----------|-----------|-------------|
| `bm25_only` | BM25 text matching | Baseline, keyword queries |
| `float_float` | Dense float embeddings | Highest visual accuracy |
| `binary_binary` | Binary embeddings | Fastest visual search |
| `float_binary` | Float query, binary index | Speed/accuracy balance |
| `phased` | Binary retrieval → float reranking | Optimized two-phase |
| `hybrid_float_bm25` | Visual + text hybrid | Best overall accuracy |
| `hybrid_bm25_float` | Text matches ranked by float visual + text | Text-heavy queries |
| `hybrid_binary_bm25` | Fast hybrid (binary visual + text) | Low-latency hybrid |
| `hybrid_bm25_binary` | Text matches ranked by binary visual + text | Fast text-first hybrid |

### Run the Comprehensive Query Test

The golden dataset (`sample_videos_retrieval_queries.json`) contains queries matched to expected videos — questions, answer phrases, temporal queries, and consistency queries.

```bash
# Single profile, default strategy
uv run python tests/comprehensive_video_query_test_v2.py \
  --profiles video_embeddinggemma2_sv_chunk_6s

# Multi-profile comparison across strategies
uv run python tests/comprehensive_video_query_test_v2.py \
  --profiles video_embeddinggemma2_sv_chunk_6s video_embeddinggemma2_sv_chunk_30s \
  --test-multiple-strategies
```

### Sample Queries from the Golden Dataset

```json
{"query": "What is the man doing in the video and what is he wearing?",
 "expected_videos": ["v_-HpCLXdtcas"], "query_type": "question"}

{"query": "people shoveling",
 "expected_videos": ["v_-IMXSEIabMM"], "query_type": "answer_phrase"}

{"query": "What direction did the man look after throwing the disk?",
 "expected_videos": ["v_-6dz6tBH77I"], "query_type": "question"}

{"query": "What happens after the biker rides towards the middle of the dirt field?",
 "expected_videos": ["v_-cAcA8dO7kA"], "query_type": "question"}
```

### Result Metrics

Each experiment reports standard IR metrics:

| Metric | What It Measures |
|--------|-----------------|
| **MRR** (Mean Reciprocal Rank) | How high the first relevant result ranks |
| **NDCG@K** | Graded relevance of top-K results |
| **Recall@K** | Fraction of relevant results found in top-K |
| **Precision@K** | Fraction of top-K results that are relevant |

### Search Strategy Decision Flow

```mermaid
flowchart TD
    Q["<span style='color:#000'>Query</span>"] --> HAS_TEXT{"<span style='color:#000'>Has text<br/>signal?</span>"}
    HAS_TEXT -- "No" --> FLOAT["<span style='color:#000'>float_float</span>"]
    HAS_TEXT -- "Yes" --> NEED_VIS{"<span style='color:#000'>Need visual<br/>understanding?</span>"}
    NEED_VIS -- "No" --> BM25["<span style='color:#000'>bm25_only</span>"]
    NEED_VIS -- "Yes" --> LATENCY{"<span style='color:#000'>Latency<br/>budget?</span>"}
    LATENCY -- "Tight" --> BIN["<span style='color:#000'>hybrid_binary_bm25</span>"]
    LATENCY -- "Moderate" --> HYBRID{"<span style='color:#000'>Query<br/>emphasis?</span>"}
    LATENCY -- "Generous" --> PHASED["<span style='color:#000'>phased</span>"]
    HYBRID -- "Visual-first" --> HFB["<span style='color:#000'>hybrid_float_bm25</span>"]
    HYBRID -- "Text-first" --> HBF["<span style='color:#000'>hybrid_bm25_float</span>"]

    style Q fill:#90caf9,stroke:#1565c0,color:#000
    style FLOAT fill:#a5d6a7,stroke:#388e3c,color:#000
    style BM25 fill:#a5d6a7,stroke:#388e3c,color:#000
    style BIN fill:#a5d6a7,stroke:#388e3c,color:#000
    style HFB fill:#a5d6a7,stroke:#388e3c,color:#000
    style HBF fill:#a5d6a7,stroke:#388e3c,color:#000
    style PHASED fill:#a5d6a7,stroke:#388e3c,color:#000
    style HAS_TEXT fill:#ffcc80,stroke:#ef6c00,color:#000
    style NEED_VIS fill:#ffcc80,stroke:#ef6c00,color:#000
    style LATENCY fill:#ffcc80,stroke:#ef6c00,color:#000
    style HYBRID fill:#ffcc80,stroke:#ef6c00,color:#000
```

---

## 6. Intelligent Routing

> **Deep dive**: [Intelligent Query Routing](../architecture/intelligent-query-routing.md)

The routing system uses a DSPy-powered decision pipeline with an A2A agent architecture:

| Stage | Agent | Purpose |
|-------|-------|---------|
| Gateway triage | `GatewayAgent` | Classify simple vs. complex with GLiNER + deterministic rules (no LLM call), pick modality + generation type |
| Entity extraction | `EntityExtractionAgent` | Tiered NER: fast GLiNER + SpaCy path, DSPy ChainOfThought fallback |
| Query enhancement | `QueryEnhancementAgent` | Expand/rewrite queries with synonyms, context, and RRF fusion variants |
| Profile selection | `ProfileSelectionAgent` | DSPy picks the best backend search profile, with a heuristic fallback |
| Execution | `SearchAgent` / other execution agents | Run the routed single- or multi-agent workflow |

### Full Agent Roster

The system ships 26 agents (`configs/config.json` `agents.*`); most run
in-process inside the unified Runtime and share port 8000 internally
(`28000` on the host under `cogniverse up`). See
[Agents Module](../modules/agents.md) for full architecture detail.

**Gateway & routing** (all enabled)

| Agent | Port | Purpose |
|-------|------|---------|
| `gateway_agent` | 8000 | LLM-free entry point: GLiNER classification + deterministic routing |
| `search_plan_agent` | 8000 | Plans a planned request's further searches from its first results |
| `cited_answer_agent` | 8000 | Writes a planned request's answer, each sentence cited |
| `profile_selection_agent` | 8000 | DSPy backend-profile selection |
| `query_enhancement_agent` | 8000 | DSPy query expansion and RRF variant generation |
| `entity_extraction_agent` | 8000 | Tiered GLiNER/SpaCy + DSPy fallback NER |

**Search & analysis** (all enabled)

| Agent | Port | Purpose |
|-------|------|---------|
| `search_agent` | 8002 | Multi-modal Vespa retrieval with DSPy query rewriting and RRF ensemble fusion |
| `code_search_agent` | 8002 | Code search over the tenant's code files (`SearchAgent`) |
| `wiki_search_agent` | 8002 | Wiki search over the tenant's wiki pages (`SearchAgent`) |
| `image_search_agent` | 8006 | Image search on the tenant's photo profile, `semantic` or `hybrid`, with image-to-image lookup |
| `document_agent` | 8008 | Document search over page and text profiles: `visual`, `text`, `hybrid` or `auto` |
| `text_analysis_agent` | 8003 | Runtime-configurable DSPy sentiment/summary/entity analysis |
| `audio_analysis_agent` | 8007 | Whisper transcription plus transcript/acoustic/hybrid Vespa audio search |

**Generation** (all enabled)

| Agent | Port | Purpose |
|-------|------|---------|
| `summarizer_agent` | 8004 | DSPy structured summaries with a thinking phase and VLM visual analysis |
| `detailed_report_agent` | 8005 | DSPy detailed reports (findings, technical + visual analysis) with optional RLM synthesis |
| `deep_research_agent` | 8009 | Decompose → parallel search → evaluate → synthesize research loop |
| `coding_agent` | 8010 | Plan → generate → execute → iterate coding loop in an OpenShell sandbox |

**Knowledge & audit** (reached via `/admin/tenants/{tenant_id}/knowledge/*`; only `audit_explanation_agent` is enabled by default)

| Agent | Port | Enabled | Purpose |
|-------|------|---------|---------|
| `audit_explanation_agent` | 8027 | yes | Explains an answer memory's derivation chain, source trust, and contradictions |
| `citation_tracing_agent` | 8019 | no | Walks a memory's provenance chain back to primary sources |
| `contradiction_reconciliation_agent` | 8020 | no | Resolves conflicting memories under a schema's contradiction policy |
| `multi_document_synthesis_agent` | 8021 | no | Synthesizes an answer across N documents while preserving citations |
| `kg_traversal_agent` | 8022 | no | Walks kg_node/kg_edge memories from a seed entity |
| `temporal_reasoning_agent` | 8025 | no | Compares a subject's knowledge across time windows |
| `knowledge_summarization_agent` | 8026 | no | Distills a knowledge subgraph into a citation-aware summary, with admin-gated org-trunk promotion |

**Multi-tenant & federation** (disabled by default)

| Agent | Port | Purpose |
|-------|------|---------|
| `cross_tenant_comparison_agent` | 8023 | Compares per-tenant views of a subject across an org |
| `federated_query_agent` | 8024 | Aggregates federated reads across tenants in an org, with optional RLM summarization |

### Test Routing via the API

```bash
# Route a query through the A2A protocol
curl -X POST http://localhost:28000/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "messageId": "demo-1",
        "parts": [{"kind": "text", "text": "Find videos of a dog playing fetch"}]
      },
      "metadata": {"tenant_id": "acme:production"}
    }
  }'
```

### Observing Routing in Phoenix

After running queries, open Phoenix at `http://localhost:26006`:
- Each routing decision creates a telemetry span
- Spans show: confidence scores, extracted entities, recommended agent
- Filter by project name to see routing-specific traces

---

## 7. Evaluation & Experiments

> **Deep dive**: [Evaluation & Optimization Loop](../architecture/evaluation-optimization-loop.md)

### Run Experiments

`--dataset-path` takes a CSV with `query`, `expected_videos` and `category` columns.

```bash
# Basic evaluation with quality metrics
uv run python scripts/run_experiments_with_visualization.py \
  --tenant-id acme:production \
  --dataset-path <queries.csv> \
  --dataset-name golden_eval_v1 \
  --profiles video_embeddinggemma2_sv_chunk_6s

# All strategies for a profile
uv run python scripts/run_experiments_with_visualization.py \
  --tenant-id acme:production \
  --dataset-path <queries.csv> \
  --dataset-name golden_eval_v1 \
  --profiles video_embeddinggemma2_sv_chunk_6s \
  --all-strategies

# With LLM-based evaluators
uv run python scripts/run_experiments_with_visualization.py \
  --tenant-id acme:production \
  --dataset-path <queries.csv> \
  --dataset-name golden_eval_v1 \
  --profiles video_embeddinggemma2_sv_chunk_6s \
  --llm-evaluators \
  --evaluator visual_judge
```

### Evaluator Types

| Evaluator | What It Does | Requires |
|-----------|-------------|----------|
| **Quality evaluators** (default) | IR metrics: MRR, NDCG, Recall, Precision | Ground truth labels |
| **`visual_judge`** | LLM scores visual relevance of results | An LLM endpoint (`--llm-base-url`, `--llm-model`) |
| **`llm_judge`** | LLM evaluates text answer quality | An LLM endpoint (`--llm-base-url`, `--llm-model`) |
| **`modal_visual_judge`** | GPU-accelerated visual evaluation on Modal | Modal token |

### View Results in Phoenix

1. Open `http://localhost:26006`
2. Navigate to **Experiments** — each run appears as a named experiment
3. Compare metrics across profiles and strategies
4. Click into individual examples to see per-query scores

---

## 8. Web Client & Observability

### Open the Web Client

```bash
# Via k3d (already running if you did `cogniverse up`) — host port 28400
open http://localhost:28400
```

To run it locally against a running Runtime, see
[Web Client](../modules/web-client.md#local-development).

The sidebar lists every registered agent; picking one opens a chat with it,
streaming the reply and rendering its results (search hits, the coding agent's
files, an orchestration's per-agent hits) beside the conversation. Chat runs
in the tenant of the web server's harness key. The Operations section manages
the runtime, each view picking its tenant:

- **Tenants** and **Backend profiles** — organization, tenant and profile management
- **Configuration** — system, tenant and agent configs with version history, export and import
- **Ingestion** — upload a file and follow the ingest live
- **Optimization runs** — start, follow, cancel and retry optimization runs
- **Memory** — inspect, search, add and delete memories
- **Approvals**, **Annotation queue**, **Workflow reviews** — human review of generated data, routing decisions and orchestration workflows
- **Analytics**, **Evaluation**, **Embedding atlas**, **Routing evaluation**, **Profile metrics**, **RLM A/B** — telemetry views

### Runtime API Explorer

The Runtime exposes full OpenAPI docs:

```bash
# Interactive API docs
open http://localhost:28000/docs
```

Key endpoint groups (Runtime on host port 28000, container port 8000):

| Group | Base Path | Notable Endpoints |
|-------|-----------|-------------------|
| **Search** | `/search` | `POST /search/` — execute query; `GET /search/strategies` — list strategies |
| **Ingestion** | `/ingestion` | `POST /ingestion/start` — launch job; `GET /ingestion/status/{job_id}` — poll status |
| **Admin** | `/admin` | `GET /admin/system/stats`; `POST /admin/profiles`; `GET /admin/profiles`; `POST /admin/profiles/{name}/deploy` |
| **Tenants** | `/admin` | `POST /admin/tenants`; `GET /admin/tenants/{id}`; `POST /admin/organizations`; `GET /admin/organizations/{org_id}/tenants` (see [Bootstrap](#3-bootstrap-tenant-schema-setup)) |
| **Knowledge agents** | `/admin` | `POST /admin/tenants/{tenant_id}/knowledge/audit/explain`, `.../kg/traverse`, `.../summarize`, and 6 more — one per [knowledge & audit agent](#full-agent-roster) |
| **Tenant extensibility** | `/admin/tenant` | `PUT /admin/tenant/{id}/instructions`; `POST /admin/tenant/{id}/memories`; `POST /admin/tenant/{id}/optimize` |
| **Debug** | `/admin/debug` | `POST /admin/debug/memsnap`; `POST /admin/debug/memreset` |
| **Agents** | `/agents` | `POST /agents/register`; `POST /agents/{name}/process`; `GET /agents/` — list agents |
| **A2A** | `/a2a` | `POST /a2a` — JSON-RPC 2.0 (`method: message/send` or `method: message/stream` for SSE streaming) |
| **Events** | `/events` | `GET /events/workflows/{id}` — workflow status; `POST /events/workflows/{id}/cancel` |
| **Wiki** | `/wiki` | See [Wiki Knowledge Base](#12-wiki-knowledge-base) |
| **Graph** | `/graph` | See [Knowledge Graph CLI](#13-knowledge-graph-cli) |
| **Health** | `/health` | `/health/live` (liveness); `/health/ready` (readiness) |

---

## 9. Optimization Pipeline

> **Deep dive**: [Evaluation & Optimization Loop](../architecture/evaluation-optimization-loop.md)

The optimization CLI closes the feedback loop: evaluation reveals quality gaps → optimization compiles improved DSPy modules → agents load them at startup.

### How It Works

```mermaid
flowchart LR
    SPANS["<span style='color:#000'>Phoenix Spans<br/>(production traffic)</span>"]
    BUILD["<span style='color:#000'>Build DSPy<br/>Training Examples</span>"]
    COMPILE["<span style='color:#000'>Compile Optimized<br/>Modules (BootstrapFewShot)</span>"]
    ARTIFACT["<span style='color:#000'>Save Artifact<br/>(ArtifactManager)</span>"]
    LOAD["<span style='color:#000'>Agent loads artifact<br/>at next startup</span>"]

    SPANS --> BUILD --> COMPILE --> ARTIFACT --> LOAD

    style SPANS fill:#90caf9,stroke:#1565c0,color:#000
    style BUILD fill:#ffcc80,stroke:#ef6c00,color:#000
    style COMPILE fill:#ce93d8,stroke:#7b1fa2,color:#000
    style ARTIFACT fill:#a5d6a7,stroke:#388e3c,color:#000
    style LOAD fill:#90caf9,stroke:#1565c0,color:#000
```

### Optimization Modes

`--tenant-id` is required for every mode except `cleanup`, `egress-netpol`, and `monthly-reports`, which run globally.

| Mode | What It Optimizes | When to Use |
|------|-------------------|-------------|
| `gateway-thresholds` | GLiNER confidence thresholds | When fast-path misroutes queries |
| `entity-extraction` | Entity extraction accuracy | When entities are missed or wrong |
| `profile` | Profile performance ranking | After multi-profile experiments |
| `workflow` | Multi-agent workflow orchestration | After the per-agent optimizers, weekly |
| `triggered` | On-demand for specific agents | When quality monitor fires |
| `simba` | Query enhancement | When rewritten queries underperform |
| `online-routing-eval` | Scores `cogniverse.routing` spans (routing outcome + confidence calibration) | Continuous drift detection between full optimization runs |
| `synthetic` | Generates synthetic training examples via `SyntheticDataService` for review (query enhancement, profile, routing, entity extraction, router queries) | Bootstrapping training data before the first real optimization pass |
| `rollback` | Restores an agent's active prompts/demos to a previously-snapshotted version | Undoing a bad optimization run |
| `ab-compare` | Runs `RLMABRunner` over a Phoenix queries dataset, emits `rlm.ab_compare` spans | Comparing RLM configurations head-to-head |
| `egress-netpol` | Generates k8s NetworkPolicy CRDs from `configs/agent_policies/` | Regenerating egress policies after an agent policy change |
| `monthly-reports` | Usage + performance report (per-org/tenant schema counts, per-tenant span latency/error rate) | Scheduled monthly reporting |
| `routing` / `unified` | Routing and unified optimization | On demand |
| `online-eval` / `llm-annotate` | Score and annotate recorded spans | Continuous |
| `router-adapter` | Trains the router adapter on the GPU | Weekly GPU run |
| `cleanup` | Expired memories, old logs, temp files, config versions | Periodic maintenance |

### Run Optimization

```bash
# Workflow orchestration optimization
python -m cogniverse_runtime.optimization_cli \
  --mode workflow --tenant-id acme:production

# Triggered by quality monitor (receives dataset name)
python -m cogniverse_runtime.optimization_cli \
  --mode triggered --tenant-id acme:production \
  --agents search,summary \
  --trigger-dataset optimization-trigger-default-20260403_040000

# Cleanup old logs (keep last 7 days)
python -m cogniverse_runtime.optimization_cli \
  --mode cleanup --log-retention-days 7
```

### What to Observe

After optimization runs, check Phoenix:
- New experiment with optimized module scores vs baseline
- Artifact saved to telemetry provider's dataset store
- On next agent restart, the agent loads the compiled module automatically

---

## 10. Quality Monitor

The quality monitor is a continuous loop in its own Deployment that evaluates all agents and triggers optimization when quality degrades below thresholds.

### Architecture

```mermaid
flowchart TD
    QM["<span style='color:#000'>QualityMonitor<br/>(Deployment)</span>"]
    GOLDEN["<span style='color:#000'>Golden Set Eval<br/>(every 2h)</span>"]
    LIVE["<span style='color:#000'>Live Traffic Eval<br/>(every 4h)</span>"]
    GATE["<span style='color:#000'>XGBoost Gate<br/>(should we optimize?)</span>"]
    ARGO["<span style='color:#000'>Argo CronWorkflow<br/>(optimization_cli)</span>"]

    QM --> GOLDEN
    QM --> LIVE
    GOLDEN --> GATE
    LIVE --> GATE
    GATE -->|"quality below threshold"| ARGO

    style QM fill:#ce93d8,stroke:#7b1fa2,color:#000
    style GOLDEN fill:#90caf9,stroke:#1565c0,color:#000
    style LIVE fill:#90caf9,stroke:#1565c0,color:#000
    style GATE fill:#ffcc80,stroke:#ef6c00,color:#000
    style ARGO fill:#a5d6a7,stroke:#388e3c,color:#000
```

### Run the Quality Monitor

```bash
# Development — single evaluation cycle and exit
TELEMETRY_OTLP_ENDPOINT=localhost:4317 \
python -m cogniverse_runtime.quality_monitor_cli \
  --tenant-id acme:production \
  --runtime-url http://localhost:28000 \
  --phoenix-url http://localhost:26006 \
  --llm-base-url http://localhost:29010/v1 \
  --llm-model google/gemma-4-12B-it-qat-w4a16-ct \
  --once

# Continuous monitoring (production Deployment)
TELEMETRY_OTLP_ENDPOINT=localhost:4317 \
python -m cogniverse_runtime.quality_monitor_cli \
  --tenant-id acme:production \
  --runtime-url http://localhost:28000 \
  --phoenix-url http://localhost:26006 \
  --llm-base-url http://localhost:29010/v1 \
  --llm-model google/gemma-4-12B-it-qat-w4a16-ct \
  --golden-interval 7200 \
  --live-interval 14400 \
  --live-sample-count 20

# With Argo integration (auto-submits optimization workflows)
TELEMETRY_OTLP_ENDPOINT=localhost:4317 \
python -m cogniverse_runtime.quality_monitor_cli \
  --tenant-id acme:production \
  --runtime-url http://localhost:28000 \
  --phoenix-url http://localhost:26006 \
  --llm-base-url http://localhost:29010/v1 \
  --llm-model google/gemma-4-12B-it-qat-w4a16-ct \
  --argo-url http://argo-server:2746 \
  --argo-namespace cogniverse
```

### Configuration

| Flag | Default | Purpose |
|------|---------|---------|
| `--runtime-url` | `http://localhost:28000` | Runtime API URL for running golden queries |
| `--phoenix-url` | *(none)* | Phoenix HTTP endpoint, used when `TELEMETRY_HTTP_ENDPOINT` is unset (`http://localhost:26006` for a `cogniverse up` deployment from the host). `TELEMETRY_OTLP_ENDPOINT` is also required; the CLI exits 2 when either endpoint is missing |
| `--golden-interval` | 7200 (2h) | Seconds between golden set evaluations |
| `--live-interval` | 14400 (4h) | Seconds between live traffic evaluations |
| `--live-sample-count` | 20 | Spans to sample per agent for live eval |
| `--golden-dataset-path` | *(none)* | Seeds the tenant's golden set once at startup when it has none |
| `--llm-base-url` | *(required, no default)* | OpenAI-compatible base URL of the judge endpoint |
| `--llm-model` | *(required, no default)* | LLM model id for judge evaluations, e.g. `google/gemma-4-12B-it-qat-w4a16-ct` |
| `--once` | false | Single cycle and exit (for Argo CronWorkflows) |

In production, the quality monitor runs as its own Kubernetes Deployment (`runtime.qualityMonitor.enabled: true` in Helm values).

---

## 11. Telegram Messaging Gateway

Users can interact with Cogniverse via Telegram — search, summarize, research, and manage the wiki through bot commands.

### Setup

```bash
# Set the bot token (create via @BotFather on Telegram)
export TELEGRAM_BOT_TOKEN=your_bot_token_here

# Start with messaging enabled
cogniverse up --messaging

# Or for development (polling mode):
export GATEWAY_MODE=polling
python -m cogniverse_messaging.gateway
```

### Invite Flow

Telegram access is tenant-scoped. Admins generate invite tokens; users redeem them.

```bash
# Admin: generate an invite token
curl -X POST http://localhost:28000/admin/messaging/invite \
  -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme:production", "expires_in_hours": 24}'

# Returns: {"token": "abc123def456...", "tenant_id": "acme:production"}
```

The user sends `/start abc123def456...` to the bot to link their Telegram account to the tenant.

### Bot Commands

| Command | Agent | Example |
|---------|-------|---------|
| `/search <query>` | the search agent of the source the query is about | `/search machine learning tutorial` |
| `/summarize <query>` | the summary agent of that source | `/summarize the Python basics video` |
| `/report <query>` | the report agent of that source | `/report Q4 content performance` |
| `/research <query>` | deep_research_agent | `/research best practices for async Python` |
| `/code <query>` | coding_agent | `/code write a FastAPI health endpoint` |
| `/wiki search <query>` | — | Search the wiki knowledge base |
| `/wiki topic <name>` | — | Look up a topic page by name |
| `/wiki index` | — | Show the full wiki index |
| `/wiki lint` | — | Check wiki for orphan/stale/empty/malformed pages |
| `/memories` | — | View stored conversation memories |
| `/instructions` | — | View system instructions |
| `/jobs create ...` | — | Create background processing jobs |
| `/jobs list` | — | List job status |
| Plain text | gateway_agent | `what videos do you have on transformers?` |
| Photo/video | the tenant's photo or video search agent | Send media to search for similar content |
| `/help` | — | Show all available commands |

Conversation history is maintained via Mem0 across sessions. The gateway runs in **polling** mode for development and **webhook** mode for production (`GATEWAY_MODE=webhook` with `TELEGRAM_WEBHOOK_URL` set).

---

## 12. Wiki Knowledge Base

The wiki keeps saved interactions and filed answers as searchable pages in Vespa. It requires no configuration — a per-tenant `wiki_pages_<tenant>` schema is deployed automatically on that tenant's first wiki access.

### Auto-Filing Triggers

A reply's written answer is filed in the wiki when:
- It was written from cited items and leaves no part of the request unanswered
- Every sentence is supported by an item it cites, as judged by the router service

A question has one filed page, replaced when the question is answered again.

### REST API

```bash
# Save an interaction manually
curl -X POST http://localhost:28000/wiki/save \
  -H "Content-Type: application/json" \
  -d '{
    "query": "how does ColPali work?",
    "response": {"answer": "ColPali uses patch-level embeddings..."},
    "entities": ["ColPali", "patch_embeddings"],
    "agent_name": "summarizer_agent",
    "tenant_id": "acme:production"
  }'

# Search the wiki
curl -X POST http://localhost:28000/wiki/search \
  -H "Content-Type: application/json" \
  -d '{"query": "ColPali embeddings", "tenant_id": "acme:production", "top_k": 5}'

# Get a topic by slug
curl "http://localhost:28000/wiki/topic/colpali-embeddings?tenant_id=acme:production"

# Browse the full index
curl "http://localhost:28000/wiki/index?tenant_id=acme:production"

# Run lint checks (find orphan, stale, empty, or malformed pages)
curl "http://localhost:28000/wiki/lint?tenant_id=acme:production"

# Delete a topic
curl -X DELETE "http://localhost:28000/wiki/topic/old-topic?tenant_id=acme:production"
```

### Via Telegram

After connecting the messaging gateway, users interact with the wiki through bot commands:

```text
/wiki search ColPali
/wiki topic colpali-embeddings
/wiki index
/wiki lint
```

---

## 13. Knowledge Graph CLI

Index code or documents into a searchable knowledge graph stored in Vespa. The graph captures entities (functions, classes, modules) and their relationships (calls, imports, inherits).

### Build the Graph

```bash
# Index a codebase
cogniverse index ./libs --type code

# Index with a specific tenant
cogniverse index ./libs --type code --tenant acme:production

# Index with a specific Vespa profile
cogniverse index ./libs --type code --profile video_embeddinggemma2_sv_chunk_6s
```

> **Note:** `--type code` and `--type docs` are supported; `video` is not implemented.

### Query the Graph (CLI)

```bash
# View graph statistics
cogniverse graph stats
cogniverse graph stats --tenant acme:production

# Search for nodes by name or description
cogniverse graph search "query encoder" --top-k 10

# Find neighbors of a node
cogniverse graph neighbors "SearchAgent" --depth 2

# Find path between two nodes
cogniverse graph path "GatewayAgent" "SearchAgent" --max-depth 5
```

### REST API

```bash
# Search nodes
curl "http://localhost:28000/graph/search?query=encoder&tenant_id=acme:production&top_k=10"

# Get neighbors
curl "http://localhost:28000/graph/neighbors?node_id=SearchAgent&tenant_id=acme:production&depth=2"

# Find path between nodes
curl "http://localhost:28000/graph/path?source=GatewayAgent&target=SearchAgent&tenant_id=acme:production"

# Graph statistics
curl "http://localhost:28000/graph/stats?tenant_id=acme:production"
```

---

## 14. Coding Agent CLI

An interactive REPL for planning, generating, and executing code changes with streaming output.

### Launch the REPL

```bash
# Default — Python, 5 iterations
cogniverse code

# Specify language and iteration limit
cogniverse code --language python --iterations 10

# With codebase context (index first for best results)
cogniverse index ./libs --type code
cogniverse code --codebase ./libs

# Specify tenant
cogniverse code --tenant acme:production
```

### How It Works

The coding agent follows a plan → generate → execute loop:

1. **Plan** — Analyzes the request and proposes a change plan
2. **Generate** — Writes code changes with streaming output
3. **Execute** — Applies changes and runs validation
4. **Iterate** — Refines based on errors (up to `--iterations` limit)

The agent uses the knowledge graph (if indexed) for codebase context, and refuses to run generated code without an available OpenShell sandbox (`SandboxManager`) — there is no unsandboxed fallback.

> **Full documentation**: [Coding Agent CLI](../user/coding-agent-cli.md)

---

## 15. A2A Protocol

The Runtime exposes a Google A2A (Agent-to-Agent) protocol server for programmatic agent interaction. This is a JSON-RPC 2.0 interface for building applications that talk to Cogniverse agents.

### Agent Card

Every A2A server publishes a discovery document:

```bash
curl http://localhost:28000/a2a/.well-known/agent-card.json
```

Returns the agent card with capabilities, skills, and supported input/output modes. The pre-1.0 `a2a-sdk` path `/a2a/.well-known/agent.json` is also served for backward compatibility but is deprecated.

### Send a Task (Fire-and-Forget)

```bash
curl -X POST http://localhost:28000/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "message/send",
    "params": {
      "message": {
        "role": "user",
        "messageId": "demo-1",
        "parts": [{"kind": "text", "text": "Find videos of a dog playing fetch"}]
      },
      "metadata": {"tenant_id": "acme:production"}
    }
  }'
```

### Stream a Task (SSE)

```bash
curl -X POST http://localhost:28000/a2a \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "2",
    "method": "message/stream",
    "params": {
      "message": {
        "role": "user",
        "messageId": "demo-2",
        "parts": [{"kind": "text", "text": "Summarize the cooking tutorial video"}]
      },
      "metadata": {"tenant_id": "acme:production"}
    }
  }'
```

The response is a Server-Sent Events stream with incremental results. A search
through the gateway sends its hits first, then its written answer sentence by
sentence, then the whole reply
([events](../modules/runtime.md#reply-progress-and-the-answer-setting)).

### REST Alternative

For simpler integrations, the REST agents API provides a direct endpoint:

```bash
# Process a task with a specific agent
curl -X POST http://localhost:28000/agents/search_agent/process \
  -H "Content-Type: application/json" \
  -d '{
    "agent_name": "search_agent",
    "query": "machine learning tutorial",
    "top_k": 10,
    "context": {"tenant_id": "acme:production"}
  }'

# List available agents
curl http://localhost:28000/agents/

# Get agent capabilities
curl http://localhost:28000/agents/search_agent
```

### Multi-Turn Conversations

Both A2A and REST support multi-turn context:

```bash
# REST: pass context_id and conversation_history
curl -X POST http://localhost:28000/agents/search_agent/process \
  -H "Content-Type: application/json" \
  -d '{
    "agent_name": "search_agent",
    "query": "show me longer ones",
    "context_id": "session-abc-123",
    "conversation_history": [
      {"role": "user", "content": "find Python tutorials"},
      {"role": "assistant", "content": "Found 5 results..."}
    ],
    "context": {"tenant_id": "acme:production"}
  }'
```

---

## 16. End-to-End Flow

The complete workflow ties all sections together — from infrastructure through the continuous improvement loop:

```mermaid
flowchart TD
    subgraph "Infrastructure (Section 1-2)"
        DC["<span style='color:#000'>cogniverse up</span>"]
    end

    subgraph "Bootstrap (Section 3)"
        TENANT["<span style='color:#000'>POST /admin/tenants<br/>→ org + schemas</span>"]
    end

    subgraph "Data (Section 4)"
        INGEST["<span style='color:#000'>run_ingestion.py<br/>→ keyframes → embeddings → Vespa</span>"]
        KG["<span style='color:#000'>cogniverse index<br/>→ knowledge graph</span>"]
    end

    subgraph "Query (Sections 5-6)"
        SEARCH["<span style='color:#000'>Search + Routing<br/>→ text, visual, multi-modal</span>"]
    end

    subgraph "Evaluate & Optimize (Sections 7, 9-10)"
        EXP["<span style='color:#000'>Experiments<br/>→ MRR, NDCG, Recall</span>"]
        QM["<span style='color:#000'>Quality Monitor<br/>→ continuous scoring</span>"]
        OPT["<span style='color:#000'>Optimization CLI<br/>→ DSPy compilation</span>"]
    end

    subgraph "Observe (Section 8)"
        DASH["<span style='color:#000'>Web client + Phoenix<br/>→ telemetry, annotations</span>"]
    end

    subgraph "User Interfaces (Sections 11-15)"
        TG["<span style='color:#000'>Telegram Gateway<br/>→ /search, /wiki, /code</span>"]
        WIKI["<span style='color:#000'>Wiki Knowledge Base<br/>→ auto-captured pages</span>"]
        CODE["<span style='color:#000'>cogniverse code<br/>→ interactive REPL</span>"]
        A2A["<span style='color:#000'>A2A Protocol<br/>→ JSON-RPC 2.0</span>"]
    end

    DC --> TENANT --> INGEST
    INGEST --> SEARCH
    KG --> CODE

    SEARCH --> EXP
    SEARCH --> WIKI
    EXP --> QM
    QM -->|"quality below threshold"| OPT
    OPT -.->|"agents reload<br/>optimized modules"| SEARCH
    EXP --> DASH

    TG --> SEARCH
    A2A --> SEARCH

    style DC fill:#90caf9,stroke:#1565c0,color:#000
    style TENANT fill:#ffcc80,stroke:#ef6c00,color:#000
    style INGEST fill:#a5d6a7,stroke:#388e3c,color:#000
    style KG fill:#a5d6a7,stroke:#388e3c,color:#000
    style SEARCH fill:#ce93d8,stroke:#7b1fa2,color:#000
    style EXP fill:#ffcc80,stroke:#ef6c00,color:#000
    style QM fill:#ffcc80,stroke:#ef6c00,color:#000
    style OPT fill:#ffcc80,stroke:#ef6c00,color:#000
    style DASH fill:#90caf9,stroke:#1565c0,color:#000
    style TG fill:#81d4fa,stroke:#0288d1,color:#000
    style WIKI fill:#81d4fa,stroke:#0288d1,color:#000
    style CODE fill:#81d4fa,stroke:#0288d1,color:#000
    style A2A fill:#81d4fa,stroke:#0288d1,color:#000
```

### Quick Reference

```bash
# 1. Start services
cogniverse up --messaging

# 2. Create tenant (auto-provisions org + schemas)
curl -X POST http://localhost:28000/admin/tenants \
  -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme:production", "created_by": "admin",
       "base_schemas": ["video_embeddinggemma2_sv_chunk_6s"]}'

# 3. Ingest videos
uv run python scripts/run_ingestion.py \
  --tenant-id acme:production \
  --video_dir data/testset/evaluation/sample_videos \
  --backend vespa \
  --profile video_embeddinggemma2_sv_chunk_6s

# 4. Search via API
curl -X POST http://localhost:28000/search/ \
  -H "Content-Type: application/json" \
  -d '{"query": "dog playing fetch", "tenant_id": "acme:production", "top_k": 5}'

# 5. Evaluate retrieval quality
uv run python scripts/run_experiments_with_visualization.py \
  --tenant-id acme:production \
  --dataset-path <queries.csv> \
  --dataset-name golden_eval_v1 \
  --profiles video_embeddinggemma2_sv_chunk_6s --all-strategies

# 6. Run optimization
python -m cogniverse_runtime.optimization_cli \
  --mode workflow --tenant-id acme:production

# 7. Start quality monitor (continuous)
TELEMETRY_OTLP_ENDPOINT=localhost:4317 \
python -m cogniverse_runtime.quality_monitor_cli \
  --tenant-id acme:production \
  --runtime-url http://localhost:28000 \
  --phoenix-url http://localhost:26006 \
  --llm-base-url http://localhost:29010/v1 \
  --llm-model google/gemma-4-e4b-it

# 8. Build knowledge graph
cogniverse index ./libs --type code --tenant acme:production

# 9. Interactive coding agent
cogniverse code --codebase ./libs --tenant acme:production

# 10. Open the web client
open http://localhost:28400
```

---

**See also:**
- [Intelligent Query Routing](../architecture/intelligent-query-routing.md) — DSPy routing, entity extraction, multi-agent orchestration
- [Evaluation & Optimization Loop](../architecture/evaluation-optimization-loop.md) — synthetic data, HITL review, adaptive optimization
- [Coding Agent CLI](../user/coding-agent-cli.md) — Full coding agent documentation
- [Knowledge Graph](../user/knowledge-graph.md) — Graph extraction and querying
