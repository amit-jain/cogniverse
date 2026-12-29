# Models and Inference Deployment

Every served model, the container image that serves it, and how the
deployment differs between CPU, ROCm, and CUDA. The chart's
`values.yaml` (chart defaults), `values.k3s.yaml` (the local k3d dev
overlay `cogniverse up` applies by default), `values.rocm.yaml`,
`values.cuda.yaml`, and the `deploy/` sidecars are the underlying
source of truth; this page flattens them into one reference.

---

## Overview

Cogniverse runs five classes of inference services:

| Class | Purpose |
|---|---|
| **LLMs** (chat / generation) | Agent reasoning, query enhancement, distillation. Two tiers: a small **student** model used at runtime, and a larger **teacher** model used only during DSPy optimization (`BootstrapFewShot`'s `teacher_settings`). |
| **Visual / multimodal embeddings** | ColPali/ColQwen (one pod, one model, shared by both retrieval families) for video/image patch embeddings, EmbeddingGemma 2 for single-vector video-chunk, image and audio embeddings. |
| **Text embeddings** | EmbeddingGemma 2 for document text, audio transcripts, code, graph nodes, memories, wiki pages and job actions. Opt-in: LateOn and LateOn-Code (ColBERT-style, served by the PyLate sidecar) and DenseOn (ModernBERT, served by vLLM). |
| **Audio (ASR + acoustic embeddings)** | Whisper transcription of audio files; CLAP for a joint audio/text acoustic embedding space. |
| **Vision/NLP sidecars** | GLiNER zero-shot entity extraction (gateway routing + entity extraction agents), GLiClass index routing with per-tenant LoRA adapters, InsightFace face embeddings (knowledge-graph face clustering). |

Each service lives in `charts/cogniverse/values.yaml` under the
`inference:` block. The chart renders one Deployment + Service per enabled
service.

---

## vLLM build

Every CPU and CUDA vLLM service runs one vLLM build: the official
`vllm/vllm-openai` and `vllm/vllm-openai-cpu` images tagged
`nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2` (vLLM
`0.32.0rc1.dev190+g3f1bcfd82`, multi-arch), `VLLM_IMAGE_TAG`. Every ROCm one
runs `vllm/vllm-openai-rocm:v0.35.0`, `VLLM_ROCM_IMAGE_TAG`: it runs Gemma 4's
256- and 512-wide attention heads on the RDNA kernels (`--attention-backend
ROCM_RDNA_ATTN`, which the chat pods select), and its ROCm runtime keeps no
thread polling an idle GPU. Both constants live in
`libs/foundation/cogniverse_foundation/inference_specs.py`; `deploy/vllm_audio`
builds on the same tags, the chart values files and the audio Dockerfile pin
the same literals, and `tests/charts/test_inference_chart.py` fails when any of
them diverge.

## LLM serving

One chat model serves: the student answers every call, and it is the model
the optimizers train prompts for. The teacher is a larger model that only
optimization runs call. A second serving model is a values change
([Two serving models](#two-serving-models)).

### Student (vLLM chat / generation LLM)

| Field | Value |
|---|---|
| Chart key | `inference.vllm_llm_student` |
| Model | `google/gemma-4-12B-it-qat-w4a16-ct` (Google's quantization-aware 4-bit W4A16 build), pinned revision `1d2c2d7f…` passed to `vllm serve --revision` |
| Image (CPU / CUDA) | `vllm/vllm-openai-cpu:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2` / `vllm/vllm-openai:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2` (official) |
| Image (ROCm) | `vllm/vllm-openai-rocm:v0.35.0` (official) |
| NodePort | 29010 |
| Default state | **`enabled: true`** in base `values.yaml` (CPU); `values.rocm.yaml` moves it to ROCm; `values.modal-llm.yaml` disables it and serves the chat model off-cluster |
| `--max-model-len` | 16384 |
| ROCm GPU memory | `--gpu-memory-utilization 0.22` (21.1 GiB of the 96 GiB unified pool: 9.1 GiB of weights and draft model, 11.1 GiB of KV cache), `--max-num-seqs 8`; pod memory 20Gi |
| Images | up to 4 per prompt (`--limit-mm-per-prompt '{"video":0,"image":4}'`), the agents' `max_keyframes_to_llm` and the frames of one chunk description |
| ROCm serving | compiled (no `--enforce-eager`), `--attention-backend ROCM_RDNA_ATTN --block-size 16`; drafts 4 tokens with `google/gemma-4-12B-it-assistant` (`inference.vllm_llm_student.draft`), which model-warm caches beside the model |
| Multimodal processor cache | off (`--mm-processor-cache-gb 0`): every described keyframe is a new image, so the cache never hits |
| Thinking | `--reasoning-parser gemma4`: a reply that thought returns the thinking in `reasoning` and only the answer in `content` |

The student is the primary chat LLM every agent, judge and DSPy module
calls. The Helm template (`cogniverse.primaryLLMModel` in
`templates/_helpers.tpl`) writes `runtime.primaryLLM.model` when set, else
`openai/` plus the student's model, verbatim into `config.json`;
`create_dspy_lm()` passes it through unchanged. The actual destination
is determined by `api_base` (`cogniverse.primaryLLMEndpoint`), not the prefix.

#### Fast prompt reading (`values.rocm-fast-reading.yaml`)

Composed after `values.rocm.yaml`, this overlay has vLLM keep a second,
unpacked copy of the student's 4-bit weights on the GPU and read prompts with
it (`--kernel-config '{"rdna_hybrid_w4a16_prefill_dequant":"enable"}'`,
`--max-num-batched-tokens 8192`). Measured on gfx1151 it reads 918 prompt
tokens/s instead of 503; answers are written with the 4-bit weights either
way. The option exists on AMD only.

The student then takes `--gpu-memory-utilization 0.43` (41.3 GiB, 8.8 GiB of
it KV cache: 25,089 tokens) and 24Gi of pod memory. An optimization run with the in-cluster
teacher does not fit beside it, 18.2 GiB over the host's memory
(`tests/charts/test_gpu_memory_budget.py`), so compose it only where
`inference.vllm_llm_teacher.externalUrl` names a teacher or the teacher is off.

### Teacher (DSPy optimization only)

| Field | Value |
|---|---|
| Chart key | `inference.vllm_llm_teacher` |
| Model | `RedHatAI/Qwen3.8-27B-INT4` (INT4, 18 GiB resident), text only (`--limit-mm-per-prompt '{"image":0,"video":0}'`) |
| Thinking | `--reasoning-parser qwen3`; optimization requests switch it off (`llm_config.teacher.extra_body.chat_template_kwargs.enable_thinking: false`) and take their reasoning as an output field |
| Image (CPU) | `vllm/vllm-openai-cpu:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2` (official) |
| Image (ROCm) | `vllm/vllm-openai-rocm:v0.35.0` (official) |
| NodePort | 29011 |
| Default state | **`enabled: true`, `replicaCount: 0`, `trainingOnly: true`** — on demand, for optimization runs only |
| `--max-model-len` | 262144; 16384 on ROCm |
| ROCm serving | `--gpu-memory-utilization 0.22` (21.1 GiB of the 96 GiB pool; at 0.20 no KV cache block is left), `--max-num-seqs 1`, and the model's own multi-token-prediction head drafting two tokens (`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`) |

The teacher is **on demand**: it is needed only while
`cogniverse_runtime.optimization_cli` runs a mode that calls it (the larger
model proposes few-shot demos for the optimizer to evaluate), and each such
run scales it up and back down itself (see the optimization runner in
[argo-workflows.md](argo-workflows.md#workflow-steps)). An on-demand service is
left out of `INFERENCE_SERVICE_URLS` and the startup sequence, and with
`trainingOnly: true` the router never sends a served call to it. To bring it up by hand:

```bash
kubectl scale deployment/cogniverse-vllm-llm-teacher -n cogniverse --replicas=1
kubectl rollout status deployment/cogniverse-vllm-llm-teacher -n cogniverse --timeout=600s
# ... run optimization ...
kubectl scale deployment/cogniverse-vllm-llm-teacher -n cogniverse --replicas=0
```

The agent code wires it via `LLMConfig.resolve_teacher()` → `create_dspy_lm()` →
`teacher_settings` on `BootstrapFewShot` in
`libs/agents/cogniverse_agents/optimizer/dspy_agent_optimizer.py`, driven
by `cogniverse_runtime.optimization_cli`. See the
[ColPali/ColQwen embedding flow](#visual-embeddings) for the runtime
side that consumes the optimized program.

### Off-cluster chat model

Set `runtime.primaryLLM.apiBase` to an OpenAI-compatible `/v1` URL (and
`runtime.primaryLLM.model` when it serves another model id) with
`inference.vllm_llm_student.enabled=false` to route every chat call there
and deploy no student; `values.modal-llm.yaml` does this for Modal. The chart
refuses to render with the student disabled and `apiBase` unset, or with
`apiBase` naming the student's own Service.

### Route through the vLLM Semantic Router

`cogniverse up` deploys the vLLM Semantic Router (Envoy front-end + the router)
in front of the LLM backend, and the runtime routes every agent's LLM call
through it. Envoy has one cluster per backend and routes on the catalog model
the router selected (`x-vsr-route-model`): `basic-chat` goes to the same LLM the
runtime would otherwise call directly — the chart's `srUpstream*` helpers derive
its host/port from `primaryLLMEndpoint` (the `-vllm-llm-student` Service, or
`runtime.primaryLLM.apiBase` when set) — and `pro-reasoning` goes to the
backend `srProEndpoint` names. As shipped that is the student too, so every
entry and tier below reaches one model. A pro pod (`inference.vllm_llm_pro`, or
its `externalUrl`) takes `pro-reasoning` when it serves, and without one a
served teacher does unless it is `trainingOnly`; either is reached on Envoy's
`llm_teacher` cluster. With `trainingOnly: false`, no pro pod and no served
teacher, the student serves `pro-reasoning` and the render prints a
`pro_model_unavailable` warning. Claim
extraction during ingestion keeps the direct primary LLM endpoint. Envoy
passes a streamed completion through as it is generated. The division of
labor:

- **cogniverse** sends *who* the tenant is — the tenant identity
  (`x-authz-user-id` = `tenant_id`) and its tier (`x-authz-user-groups`,
  the tenant's stored tier) — and names the router entry the call takes
  (`auto`, `cogniverse-classification`, `cogniverse-vision`,
  `cogniverse-short-reasoning` or `cogniverse-answer`).
- **the router** picks the model + reasoning mode from the tier and the entry
  (its authz signal requires the identity header and refuses to evaluate role
  bindings without it). It does not read the request content and loads no
  model. It drops both identity headers before forwarding to a backend.

The router's own policy — model catalog, tier→role bindings, entrypoints and
one recipe of decisions per entry — lives in the chart at
`charts/cogniverse/files/semantic-router/config.yaml` (v0.5 schema):

| Entry (model name) | Recipe | pro | free / base |
|---|---|---|---|
| `auto` | `default` | `pro-reasoning`, thinking allowed | `basic-chat`, reasoning off |
| `cogniverse-short-reasoning` | `short-reasoning` | `pro-reasoning`, thinking allowed | `basic-chat`, reasoning off |
| `cogniverse-classification` | `classification` | `basic-chat`, reasoning off | `basic-chat`, reasoning off |
| `cogniverse-vision` | `vision` | `basic-chat`, reasoning off | `basic-chat`, reasoning off |
| `cogniverse-answer` | `answer` | `pro-reasoning`, reasoning off | `pro-reasoning`, reasoning off |

`cogniverse-answer` is the entry the cited answer writer takes. The writer
sends every found item it may cite, 1,500 characters of each passage, so the
model serving it needs a `--max-model-len` that holds them: 16384 was measured
to.

Where thinking is allowed the model decides how much to think. Every decision
caches responses on the exact request, partitioned by tenant. Extend
`providers.models` and a recipe's `decisions` there as you add models.

The router names its choice on every response: `x-vsr-selected-recipe`,
`x-vsr-selected-decision`, `x-vsr-selected-model`, and `x-vsr-response-path`
(`upstream`, or `cache` for an answer served from the response cache).

#### `SemanticRouterConfig` — the cogniverse side

`SystemConfig.semantic_router` (a `SemanticRouterConfig`) controls what
cogniverse sends. The helper
`cogniverse_foundation.config.semantic_router.apply_semantic_routing(endpoint,
config, tenant_id)` returns a copy of the endpoint config with `api_base`
rewritten to the router, `model` replaced by the router's auto alias, and the
two authz headers merged onto `extra_headers`:

| Field | Meaning |
|---|---|
| `enabled` | Master switch. `False` ⇒ endpoint passes through untouched. |
| `semantic_router_url` | The router's OpenAI-compatible endpoint. Enabled with an empty value raises. |
| `tier_header` / `user_id_header` | Header names for the tier / identity (default `x-authz-user-groups` / `x-authz-user-id`). |
| `routed_model` | Model sent on routed requests (default `openai/auto`). The router resolves models by its own catalog names / auto alias and rejects raw provider model ids with a 400, so the endpoint's model is replaced, not forwarded. |

The resolved headers win on a key collision with any pre-existing
`extra_headers`. The block is part of `SystemConfig`, which the runtime reads
from the config store (Vespa) — **not** from `config.json`. A deployed runtime
receives it from the chart via the `SEMANTIC_ROUTER_ENABLED` /
`SEMANTIC_ROUTER_URL` env vars, which `main.py` folds into
`SystemConfig.semantic_router` at boot. A tenant's tier is not deployment
config: it is a per-tenant attribute, read per request and set through
`PUT /admin/tenants/{tenant_id}/tier` (see `docs/modules/runtime.md`).

Agents build a router-aware LM through one shared helper,
`semantic_router.create_routed_lm(endpoint, config, tenant_id, tier)`
(`apply_semantic_routing` + `create_dspy_lm`); `resolve_semantic_router_config(...)`
reads the block from a `ConfigUtils`-like accessor (a broken config store
raises — no silent bypass). `DynamicDSPyMixin` uses these at LM-construction
time, and the per-request paths (the orchestrator and the direct-build
execution agents) build their LM the same way with the request's `tenant_id`.

Choosing a model means the router rebuilds the request body from its own
parsed struct before forwarding it, so every field an agent sends has to
survive that round trip. `response_format` is the one with teeth: agents bind
their DSPy signature to a server-enforced `json_schema`
(`StructuredJSONAdapter`), and a router build that keeps only
`{"type": "json_schema"}` makes vLLM reject the request with 400 — the agent
then serves its non-LM fallback on every structured call. `semanticRouter.router.image.digest`
therefore pins a build that rebuilds `response_format` from the client bytes,
and `test_json_schema_response_format_survives_the_router` asserts the schema
the stub upstream receives is the payload production built, field for field.

Every chat engine (`vllm_chat`) starts with `--structured-outputs-config
{"backend":"xgrammar","disable_any_whitespace":true}`, so a schema-bound
reply is one line of JSON with no layout whitespace: fewer tokens to wait for
on every planner, writer and extraction call. The backend is fixed, so a
schema xgrammar cannot compile is refused with 400 and never written under
another backend.

The `SemanticRouterConfig` dataclass defaults to disabled, so unconfigured
library use is a no-op — but `cogniverse up` turns routing on by default
(`semanticRouter.enabled: true`). Opt out with
`cogniverse up ... --set semanticRouter.enabled=false`. The router is ready
within seconds of starting; it downloads each served model's tokenizer into
its PVC in the background. Coverage:
`tests/foundation/integration/test_semantic_router_e2e.py` self-launches the
real router+Envoy+stub via `docker run` (on the image digests
`charts/cogniverse/values.yaml` deploys) and asserts the per-tier decisions;
`tests/e2e/deployment/test_semantic_router_deploy_e2e.py` rides the
`deployed_stack` fixture (its own isolated k3d cluster running the full chart)
and asserts the routing *decision* per tenant tier against the
deployed router's `llm_decision_match_total` metric; `tests/charts/test_semantic_router_chart.py`
pins the rendered upstream endpoint and served model for the student Service
and for an off-cluster `runtime.primaryLLM.apiBase`.

### Two serving models

`inference.vllm_llm_pro` is a second chat pod, off in every values file. When it
serves (`enabled` with `replicaCount` above 0, or an `externalUrl`) it takes
`pro-reasoning`, so it writes the answers, and it describes video chunks; the
student keeps the searches, plans and helper steps. The chart then writes its
endpoint to `llm_config.pro`, and the runtime budgets answer prompts against
it.

| Field | Value |
|---|---|
| Chart key | `inference.vllm_llm_pro` |
| Model | `google/gemma-4-12B-it-qat-w4a16-ct` |
| NodePort | 29013 |
| `--max-model-len` | 16384 |
| ROCm | `--gpu-memory-utilization 0.17`, `--max-num-seqs 4`, the student's draft model, attention kernels and parser, 20Gi; before `vllm_llm_student` in `inferenceStartup.sequence` |

These values, after `values.rocm.yaml`, run Gemma 4 E4B as the student and the
12B as the pro model:

```yaml
inference:
  vllm_llm_student:
    model: google/gemma-4-e4b-it
    revision: ee0ef6023621cff504d758262d4e04895a5af4a2
    draft:
      model: google/gemma-4-E4B-it-assistant
      revision: 8d0031ea8c2109e2b1e86bb9368a4539b537f80a
    resources:
      limits: {memory: 24Gi}
      requests: {memory: 24Gi}
  vllm_llm_pro:
    enabled: true
```

Prompts the optimizers trained are for the student that ran at the time; run
them again after changing it.

---

## Visual embeddings

### ColPali / ColQwen (visual multi-vector retrieval — one pod)

The vectors of the four ColPali indexes are `paged`: Vespa keeps them on disk
and reads what a search touches, so an index left from an earlier ColPali
deployment costs no memory while the model is off. They have no HNSW index; no
search path uses one on patch vectors.

There is a single chart entry, `inference.vllm_colpali`, that serves both the
ColPali and ColQwen retrieval families — both route to the same
`TomoroAI/tomoro-colqwen3-embed-4b` (ColQwen3, 320-dim per-patch multi-vector)
checkpoint. The `video_colpali_smol500_mv_frame`, `image_colpali_mv`, and
`video_colqwen_omni_mv_chunk_30s` profiles all set
`inference_service: "vllm_colpali"` — there is no separate `vllm_colqwen`
chart key.

| Field | Value |
|---|---|
| Chart key | `inference.vllm_colpali` |
| Model | `TomoroAI/tomoro-colqwen3-embed-4b`, pinned revision `bf790bd8…` passed to `vllm serve --revision` |
| Image (base `values.yaml`, no device overlay) | `vllm/vllm-openai-cpu:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2` (official), `engine: vllm_token_embed`, `enabled: false` |
| Image (k3d local dev, `values.k3s.yaml`) | No override: inherits the disabled official CPU vLLM definition from `values.yaml` |
| Image (ROCm 7.12+) | `vllm/vllm-openai-rocm:v0.35.0` (official), `engine: vllm_token_embed` |
| Image (CUDA) | `vllm/vllm-openai:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2` (official), `engine: vllm_token_embed`, `replicaCount: 3` |
| NodePort | 29001 |
| Default state | Disabled in every values file; `inference.vllm_colpali.enabled=true` serves it. |
| Batching (ROCm) | `--max-num-seqs 16`: up to sixteen concurrent queries share one forward pass. `--max-num-batched-tokens 1536` and `--max-model-len 1536` keep the vision encoder at one 1024-patch image per step |

The k3s overlay changes neither this service's image nor its enabled state, so
a CPU-only `cogniverse up` does not allocate a ColPali/ColQwen pod. The ROCm
and CUDA overlays carry its GPU settings, which apply once it is enabled; the
official vLLM pooling runner serves the `vllm_token_embed` multi-vector
contract.

### EmbeddingGemma 2 (text, video and audio in one space, `vllm_omni_embed`)

| Field | Value |
|---|---|
| Chart key | `inference.vllm_omni_embed` |
| Model | `google/embeddinggemma-2` (740M, 768-dim, pinned revision `914f7f89…` passed to `vllm serve --revision`) |
| Image | `cogniverse/vllm-audio-{cpu,cuda,rocm}`, the image `vllm_asr` runs: vLLM serves `input_audio` parts only with the audio packages installed |
| Engine | `vllm_embed`, plus `--runner pooling --max-model-len 8192 --limit-mm-per-prompt '{"image":1,"video":1,"audio":1}' --media-io-kwargs '{"video":{"fps":1}}' --mm-processor-cache-gb 0` |
| Endpoint | `POST /v1/embeddings` with one chat message whose content is a text part (queries) or `video_url` and `input_audio` parts (documents), and `add_special_tokens: true` |
| NodePort | 29003 |
| ROCm GPU memory | `--gpu-memory-utilization 0.08`; TunableOp replays tuned shapes without tuning new ones |
| Default state | disabled in `values.yaml`; enabled by `values.rocm.yaml` and `values.cuda.yaml`. Served only by the cluster: `InferenceServiceSpec.modal_deployable` is false and the Modal lifecycle refuses it |

Video is sampled at one frame per second. Queries carry the prompt
`task: search result | query: `; video, image and audio documents carry no prompt,
since the model takes task prefixes on text only. Without `add_special_tokens` vLLM's chat path drops BOS and EOS and the
vectors drift from the model's own encoding. Used by the
`video_embeddinggemma2_sv_chunk_6s` profile (each 6 s chunk's frames and audio
in one input), the `video_embeddinggemma2_sv_chunk_30s` profile (each 30 s
chunk's frames), the `image_embeddinggemma2_sv` profile (one vector per
image, from the file's bytes as stored) and the `audio_embeddinggemma2`
profile (one vector per audio window of at most 10 s).

Ingesting under `video_embeddinggemma2_sv_chunk_30s` also calls the chat model
once per chunk, with four frames, for the chunk's description: the profile's
`inference_services.description`, which the chart sets to `vllm_llm_student`, or
to `vllm_llm_pro` when that serves. Ingest fails at pipeline start when the
service is not deployed.

---

## Text embeddings

EmbeddingGemma 2 (`vllm_omni_embed`, above) embeds all text, one 768-dim vector
per text, with the prompts its model card gives: a query behind
`task: search result | query: `, a stored text behind
`title: <title> | text: `. The title is what names the text: a document piece's
file name and headings, a transcript's file name, a code chunk's file and
function, a graph node's name, a memory's or page's own title.

| Text | Stored in | Piece |
|---|---|---|
| Documents | `document_text_embeddinggemma2_sv` | 1,300 characters, the context line included |
| Audio transcripts | `audio_clap_embeddinggemma2` | 1,300 characters |
| Code | `code_embeddinggemma2_sv` | one chunk, at most 6,000 characters |
| Graph nodes | `knowledge_graph.text_embedding` | name and description |
| Memories | `agent_memories` | whole, cut to the served window |
| Wiki pages | `wiki_pages` | title, question and content, cut to the served window |

### Turning on an opt-in text model

`denseon`, `colbert_pylate` and `code_colbert_pylate` are off in every values
file. Each is turned on by itself, with the setting that uses it:

| Model | Service | Setting that uses it |
|---|---|---|
| DenseOn | `inference.denseon.enabled=true` | `config.embeddingModel=lightonai/DenseOn`, with `denseon` out of `argo.optimization.teacherRun.pauses` |
| LateOn | `inference.colbert_pylate.enabled=true` | `config.secondPass=true`, or `config.defaultProfiles.document=document_text_semantic`, or `config.defaultProfiles.audio=audio_clap_semantic` |
| LateOn-Code | `inference.code_colbert_pylate.enabled=true` | `config.defaultProfiles.code=code_lateon_mv` |

The render fails when a setting names a model whose service is off. A tenant's
content is searchable under a profile once it is ingested under it, and vectors
of two models are not comparable: changing `config.embeddingModel` needs the
stored memories, wiki pages and graph nodes embedded again. On the
ROCm host with the chat models served locally, one of the three fits beside
the release; all three together do not
(`test_this_host_runs_any_one_opt_in_text_model_but_not_all_three`).

### ColBERT (late-interaction, multi-vector text)

| Field | Value |
|---|---|
| Chart key | `inference.colbert_pylate` |
| Model | `lightonai/LateOn` (ColBERT-style, late-interaction), pinned revision `c01907b7…` |
| Image | **`cogniverse/pylate` (CUSTOM, `deploy/pylate/Dockerfile`)** |
| Engine | `pylate` |
| Endpoint | `POST /pooling` (per-token multi-vector, `{"input", "model", "is_query"}`) |
| NodePort | 29002 |
| Default state | disabled |

**Serving**: the PyLate sidecar
(`libs/cli/cogniverse_cli/modal_inference/servers/pylate.py`) runs
`pylate.models.ColBERT` itself and owns both encode directions: queries
get PyLate's exact expansion — mask-token padding excluded from attention
— and documents get the marker plus punctuation skiplist. Stock vLLM
cannot serve LateOn exactly: its `/pooling` request accepts text or token
IDs but no attention mask, so it attends to all query positions and every
per-token vector drifts from the trained model's output. Clients send raw
text plus `is_query`; no prefixes or token IDs are built client-side.

### Code search (ColBERT variant)

| Field | Value |
|---|---|
| Chart key | `inference.code_colbert_pylate` |
| Model | `lightonai/LateOn-Code-edge` (48-dim), pinned revision `07ef20f4…` |
| Image | **`cogniverse/pylate` (CUSTOM, `deploy/pylate/Dockerfile`)** |
| Engine | `pylate` |
| Default state | disabled |

### DenseOn (single-vector dense text)

| Field | Value |
|---|---|
| Chart key | `inference.denseon` |
| Model | `lightonai/DenseOn` (ModernBERT-base, 768-dim, CLS pooling, 512 ctx), pinned revision `cb9947eb…` passed to `vllm serve --revision` |
| Image | `vllm/vllm-openai-cpu` / `vllm/vllm-openai-rocm` (official) |
| Engine | `vllm_embed` |
| Endpoint | `POST /v1/embeddings` (OpenAI-compatible, single dense vector) |
| NodePort | 29006 |
| Memory | 6Gi under `values.rocm.yaml`: the API and engine processes hold 4.0 GiB at the end of a start |
| Default state | disabled |

DenseOn uses the same vLLM pooling runner as the ColBERT path, but
`vllm_embed` pools to a single dense vector per input (no per-token
reshape), matching DenseOn's dense-retrieval semantics.

`embedding_model` in config.json names the one model that embeds a deployment's
text; the chart writes `config.embeddingModel` there and to the `wiki_semantic`
profile.

### pplx-embed (single-vector text, stored as 8-bit values)

| Field | Value |
|---|---|
| Chart key | `inference.pplx_embed` |
| Model | `perplexity-ai/pplx-embed-v1-0.6b` (0.6B, 1024-dim, mean pooling), pinned revision `2c4d510d…` passed to `vllm serve --revision` |
| Image | `vllm/vllm-openai-cpu` / `vllm/vllm-openai-rocm` (official) |
| Engine | `vllm_embed`, plus `--runner pooling --trust-remote-code --hf-overrides '{"architectures": ["Qwen3ForCausalLM"], "is_causal": false}' --pooler-config '{"seq_pooling_type": "MEAN", "use_activation": false}' --max-model-len 8192` |
| Endpoint | `POST /v1/embeddings` with `{"model", "input": [texts]}`, at most 16 texts per request; no prompt on queries or documents |
| NodePort | 29014 |
| Memory | 4 GiB (measured 2.3 GiB steady, 3.0 GiB peak); `--gpu-memory-utilization 0.05` on ROCm |
| Default state | disabled in `values.yaml` and in `values.rocm.yaml`, which carries its ROCm image and GPU share; set `inference.pplx_embed.enabled=true` to serve it. Served only by the cluster |

The model's own code is a bidirectional Qwen3, which vLLM serves as Qwen3
with causal masking off. The client turns each float vector into the model's
8-bit form, `round(tanh(x) * 127)`, compared by cosine
(`model_loaders.pplx_int8`); documents and queries are stored and sent in that
form. Document text is cut into windows of at most 6,000 characters
(`PPLX_WINDOW_CHARS`), each ending after whitespace where there is one; a text
the server refuses as too long fails its document. Used by the
`document_text_pplx` profile.

### pplx-embed page bands (multi-vector pages, stored as sign bits)

| Field | Value |
|---|---|
| Chart key | `inference.pplx_page_embed` |
| Model | `perplexity-ai/pplx-embed-v2-context-0.6b` (1024-dim, 8-bit output), pinned revision `91073e9a…`; model-warm puts it in the cache and the server loads it with the Hub offline |
| Image | `cogniverse/pplx-page-embed{,-cuda,-rocm}` by `inference.pplx_page_embed.device` (CUSTOM, `deploy/pplx_page_embed/Dockerfile` built with `TORCH_BACKEND=<device>`; the ROCm build derives from `vllm/vllm-openai-rocm`) |
| Engine | `fastapi` (`modal_inference/servers/pplx_page.py`), loading the checkpoint's own code |
| Endpoint | `POST /v1/embeddings` with `{"model", "input": [texts]}` (at most 16 query texts of 8,000 characters) or `{"model", "messages": [one user message holding one base64 `image_url`], "bands": n}`; `GET /health` |
| NodePort | 29015 |
| Memory | 6 GiB request and limit (measured on ROCm: 4.7 GiB peak at load, 3.7 GiB after 1,360 pages; 2.5 GiB of GPU memory) |
| Default state | enabled on the GPU by `values.rocm.yaml`, for its default document profile; disabled in `values.yaml`, `values.k3s.yaml` and `values.cuda.yaml`. Served only by the cluster |

The model reads a page image whole and returns one vector for each of
`bands` horizontal bands of it (1, 2, 4, 8, 16 or 32), top to bottom, and one
vector for a query text, each as 1024 integers in [-128, 127]. A page too
small to hold `bands` rows of visual tokens returns fewer. One forward pass
runs at a time. An image that does not decode is a 400, a model that does not
load a 503 and a failed forward pass a 500.

The `document_pplx_page_mv` profile (`model_loader: pplx_page`,
`model_config.bands: 8`) embeds each rendered PDF page through it and stores
the sign bits of every band (`embedding_binary tensor<int8>(band{}, v[128])`).
A page's score is its nearest band's: Hamming similarity to the query's sign
bits (`default`, `binary_binary`), or the 8-bit query over the stored bits
(`float_binary`).

---

## Audio (ASR + acoustic embeddings)

### Whisper

| Field | Value |
|---|---|
| Chart key | `inference.vllm_asr` |
| Model | `openai/whisper-large-v3-turbo` on ROCm/CUDA, pinned revision `41f01f3f…` passed to `vllm serve --revision`; `openai/whisper-tiny` unpinned in the CPU overlay |
| Image | `cogniverse/vllm-audio-{cpu,cuda,rocm}` (CUSTOM, `deploy/vllm_audio/Dockerfile`: the device's vLLM image (`vllm/vllm-openai-cpu` / `vllm/vllm-openai:nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2`, `vllm/vllm-openai-rocm:v0.35.0`) plus `soundfile` and `librosa`) |
| Engine | `vllm_transcription` |
| NodePort | 29005 |
| Default state | enabled |

vLLM's stock images don't ship the audio packages, so the derived image
installs them at build time and the pod runs `vllm serve` directly. The
service's `device` selects the repository and the upstream image it derives
from. The endpoint is
`/v1/audio/transcriptions` (OpenAI-compatible multipart upload). The remote
clients send each 30 s chunk as `verbose_json` (timings) and, unless the timed
segments run to the end of the chunk, as `json` (text), plus one request per
answer that comes back empty or as a repetition loop. A chunk whose timed
answer is improbable and whose `json` answer carries no other speech is asked
nothing more; one whose timed answer is a short phrase spanning the chunk is
also asked for 10 s windows of it, until two nearby ones say the phrase (at
most nine requests per phrase checked).

### CLAP acoustic embeddings (`clap_embed` sidecar)

| Field | Value |
|---|---|
| Chart key | `inference.clap_embed` |
| Model | `laion/clap-htsat-unfused` (~1.7 GiB) |
| Revision | `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` |
| Image | `cogniverse/clap-embed` (CUSTOM, `deploy/clap_embed/Dockerfile`, module `cogniverse_cli.modal_inference.servers.clap`) |
| Endpoints | `POST /embed/audio`, `POST /embed/text` (one joint space), `POST /detect/voice`, `GET /detect/voice/rule` |
| Voice detection models | Silero VAD 6.3 (inside the `silero-vad` wheel) and FireRedVAD's audio event model (`FireRedTeam/FireRedVAD` at `7990aaccc6b7aec1e527743bd30201f2c4a03b8c`, `AED/`, baked into the image at `/opt/voice-events` with a SHA256 check) |
| Health | `GET /health` loads the pinned model and the voice detection models, then returns `{"status": "ready", "model": "laion/clap-htsat-unfused", "model_revision": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"}` |
| Kubernetes probes | HTTP `GET /health` readiness on port 8000; TCP liveness on port 8000 |
| NodePort | 29008 |
| Default state | disabled in `values.yaml`; enabled by `values.k3s.yaml`, `values.cuda.yaml` and `values.rocm.yaml` |

A clip longer than CLAP's 10 s input is embedded as consecutive windows of at
most 10 s, and `/embed/audio` returns the normalized mean of the normalized
window vectors, so one clip always maps to one vector.

`POST /detect/voice` takes one transcription chunk as `{"audio_b64": ...}`
(16 kHz mono WAV of at most 30 s; anything else is HTTP 400) and returns
`{"heard", "voiced_s", "clear_s", "event_share", "rule"}`:

| Field | Meaning |
|---|---|
| `voiced_s` | seconds of 32 ms windows Silero scores at 0.5 or more |
| `clear_s` | seconds of windows Silero scores at 0.8 or more |
| `event_share` | share of the chunk's 10 ms frames the event model hears as speech (0.4 or more) or singing (0.5 or more), each track averaged over 5 frames |
| `heard` | `none` when `voiced_s` is at most 0.128 and `event_share` at most 0.35; otherwise `speech` when `clear_s` is above 2.0, else `voice` |
| `rule` | 16 hex digits naming the rule the answer was made under |

`GET /detect/voice/rule` returns `{"rule", "limits", "libraries",
"event_model_sha256"}`: every limit above by its constant's name, the installed
versions of `silero-vad`, `fireredvad` and `kaldi-native-fbank`, and the SHA-256
of the event model's `model.pth.tar` and `cmvn.ark`. `rule` is the first 16 hex
digits of the SHA-256 of those three fields as compact JSON with sorted keys,
so a changed limit, library or model file is another rule. Ingestion caches a
transcript under the rule it was made under; a detector answering under
another rule is not served it.

The same audio always gets the same answer. A chunk with no samples is `none`.
Remote transcription asks it before each chunk (profile
`inference_services.voice_detection`): `none` is not transcribed, `voice` is
transcribed and left out when no answer is usable, `speech` must transcribe.
The event model's checkpoint is loaded as tensors only. A detector that cannot
load answers HTTP 503, one that fails on a chunk HTTP 500, each with
`clap_embed: voice detector <load|inference> failed (<ExceptionType>): <cause>`.

When the sidecar is deployed, `AudioEmbeddingGenerator` routes acoustic
embeddings to it via `inference_service_urls["clap_embed"]` (ingestion
side injected by the embedding-generator factory as the profile's
`acoustic_endpoint_url`; query side via `AudioAnalysisDeps.acoustic_endpoint`,
which the dispatcher fills from the tenant's audio profile's
`inference_services.acoustic_embedding`). Without it,
CLAP loads in-process — which requires torch and therefore only works in
dev environments, never in the deployed runtime image; in that case the
acoustic vector is skipped (best-effort) and audio chunks carry only
transcript + semantic embeddings.

The runtime pods also need `NUMBA_CACHE_DIR` writable (set by the
chart) or librosa's numba JIT crashes with "no locator available".
If the pinned CLAP model cannot load, `/health` returns HTTP 503 and its
`detail` matches
`clap_embed: model laion/clap-htsat-unfused load failed (<ExceptionType>): <cause>`;
if the voice detection models cannot load, it matches
`clap_embed: voice detector load failed (<ExceptionType>): <cause>`.
Readiness therefore keeps the pod out of the
Service while the TCP liveness probe leaves the running process available for
diagnosis and recovery.

---

## Vision/NLP sidecars

These sidecars keep heavy ML dependencies (torch + gliner, torch + gliclass +
peft, torch + insightface) out of the slim runtime image. All are FastAPI
services with a model-backed `/health` readiness and model-identity endpoint
plus one predict route. Their liveness probes check only the TCP serving
socket, so a model load fault cannot create a Kubernetes restart loop.

### GLiNER (zero-shot entity extraction)

| Field | Value |
|---|---|
| Chart key | `inference.gliner` |
| Model | `urchade/gliner_large-v2.1` at revision `abd49a1f1ebc12af1be84d06f6848221cf96dcad` (pinned; other request model IDs are rejected) |
| Image | `cogniverse/gliner` (CUSTOM, `deploy/gliner/Dockerfile` + `cogniverse_cli.modal_inference.servers.gliner`) |
| Endpoint | `POST /predict_entities` (mirrors the in-process `model.predict_entities(text, labels, threshold)` shape) |
| Health | `GET /health` loads the pinned model, then returns `{"status": "ready", "model": "urchade/gliner_large-v2.1", "model_revision": "abd49a1f1ebc12af1be84d06f6848221cf96dcad", "loaded_models": ["urchade/gliner_large-v2.1"]}` |
| Inference (cluster image) | ONNX Runtime CPU provider on the export the image build writes to `/opt/gliner-onnx` (`ONNX_MODEL_DIR`); no model download at run time |
| Inference (Modal) | PyTorch on the GPU (`DEVICE=cuda`) |
| Threads | Sized to the container's cgroup v2 CPU quota (`/sys/fs/cgroup/cpu.max`, rounded up); the library default when there is no quota |
| Kubernetes probes | HTTP `GET /health` readiness on port 8080; TCP liveness on port 8080 |
| NodePort | 29007 |
| Default state | enabled |

`GatewayAgent` classifies queries by modality/generation-type using GLiNER
zero-shot NER (`urchade/gliner_large-v2.1`), and `EntityExtractionAgent` /
the knowledge-graph doc extractor use the same sidecar for entity extraction.
The sidecar accepts only the canonical large model and its immutable revision;
the optional request `model` field must match that identifier exactly.
`RemoteGlinerClient` is the client-side loader that replaces the in-process
GLiNER loader transparently. A pinned-model load failure returns HTTP 503; its
`detail` matches
`gliner: model urchade/gliner_large-v2.1 load failed (<ExceptionType>): <cause>`.

The export is DeBERTa-v3-large as an ONNX graph. ONNX Runtime's optimizer
folds the relative-position projections that PyTorch recomputes in every
layer of every request; they depend only on the weights and are more than
half of the forward pass for a gateway-length query. The export writes
`source.json` naming the checkpoint, and the server refuses to load an
export of any other model or revision. `transformers` and `onnxruntime` are
pinned in the Dockerfile because the graph traces one and runs on the other.
`tests/cli/integration/test_gliner_image_serving.py` checks the e2e
cluster's gliner pod: the baked export's `source.json` names the pinned
checkpoint, the server runs it on ONNX Runtime with as many threads as the
pod's CPU limit, and its entities match the PyTorch checkpoint's.

### GLiClass (source router, `gliclass` sidecar)

| Field | Value |
|---|---|
| Chart key | `inference.gliclass` |
| Model | `knowledgator/gliclass-v4-edge` at revision `885af1af8a07edf4ed34df83ca0d995ed8201283` (pinned; `MODEL_NAME`/`MODEL_REVISION` and the request `model` must match) |
| Image | `cogniverse/gliclass{,-cuda,-rocm}` by `inference.gliclass.device` (CUSTOM, `deploy/gliclass/Dockerfile` built with `TORCH_BACKEND=<device>`: the CPU or CUDA torch wheel, or the `rocm/pytorch` base on rocm, + `cogniverse_cli.modal_inference.servers.gliclass`) |
| Endpoint | `POST /classify` `{"queries": [str], "questions": [{"instruction": str, "labels": {key: criterion}, "adapter": {"id", "uri"} \| null, "queries": [str] \| absent}]}` -> `{"answers": [{"predictions": [{key: prob}], "adapter_id"}], "model", "model_revision"}`, one answer per question in order; at most `CLASSIFY_MAX_QUERIES` (16) queries holding at most `CLASSIFY_MAX_CHARS` (4000) characters together and `CLASSIFY_MAX_QUESTIONS` (5) questions; a question's own `queries`, one for each of the request's and under the same limits, are what it is asked about in place of them; questions sharing an adapter (or the base model) are scored together, in forward passes of at most 16 rows holding at most 4000 characters, so a request costs one pass per adapter it names, all under one hold of the model lock (16 rows add ~460 MiB to the pod's 3.14 GiB peak); more answer 422 |
| Adapters | LoRA adapters trained by `ClassifierFinetuner`, loaded on first use from `file://` or `s3://` (MinIO, `objectStore: true`), 16 kept loaded (LRU), each on its own copy of the model's modules sharing the base weights, so a pass switches no adapter; a question without one is scored by the base model |
| Errors | 422 for a request naming another model, no question, a question with fewer than two labels, a blank query, or a question whose own queries are not one for each of the request's; 424 `{"error": "adapter_unavailable", "adapter_id", "adapter_uri", "reason"}` when the adapter of any question cannot be fetched or loaded (no question of the request is answered); 503 when the base model cannot load |
| Health | `GET /health` loads the pinned model on `DEVICE` (`cpu` or `cuda`; a GPU the process cannot see fails the load), then returns `{"status": "ready", "model", "model_revision", "adapters_loaded", "device"}` |
| Inference | PyTorch on `inference.gliclass.device` (`cpu` by default; `rocm`, as `values.rocm.yaml` sets, mounts the GPU and sets `DEVICE=cuda`), float32, at the transformers/peft/gliclass versions the adapters are trained with; the chart's model-warm step puts the checkpoint in the model cache |
| Memory | 4224Mi request and limit (2.24 GiB anonymous with the checkpoint loaded, about 54 MiB per adapter, measured on the host) |
| Kubernetes probes | HTTP `GET /health` readiness on port 8080; TCP liveness on port 8080 |
| NodePort | 29012 |
| Default state | disabled; enabled by `values.k3s.yaml` |

The caller sends each text as the adapter saw it in training; the router
prefixes its queries. Scores match `ClassifierFinetuner.predict` for the same
base, adapter, texts and labels.

### InsightFace (face embeddings, `face_embed` sidecar)

| Field | Value |
|---|---|
| Chart key | `inference.face_embed` |
| Model | `buffalo_l` (InsightFace bundle: RetinaFace detector + ArcFace `w600k_r50` recognizer, 512-dim) |
| Artifact | [InsightFace v0.7 `buffalo_l.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip), SHA-256 `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` |
| Image | `cogniverse/face-embed` (CUSTOM, `deploy/face_embed/Dockerfile`, module `cogniverse_cli.modal_inference.servers.face`) |
| Endpoint | `POST /embed` (`{"image_url": ...}` or `{"image_b64": ...}` → `{"faces": [{bbox, vec, det_score}], "n": int}`); `det_score` is the RetinaFace confidence in `[0, 1]` |
| Health | `GET /health` loads the pinned model, then returns `{"status": "ready", "model": "buffalo_l", "model_revision": "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"}` |
| Kubernetes probes | HTTP `GET /health` readiness on port 8000; TCP liveness on port 8000 |
| NodePort | 29009 |
| Default state | disabled |

The Modal image downloads that official archive during its image build,
verifies the digest before unpacking, and installs the required ONNX files at
`/opt/insightface/models/buffalo_l`. Runtime initialization passes that root
to InsightFace and fails if any required file is missing; it never downloads
model data on the first inference request. A load failure returns HTTP 503; its
`detail` matches
`face_embed: model buffalo_l load failed (<ExceptionType>): <cause>`.

Only the detector and recogniser are loaded (the pack's landmark and
gender/age models produce nothing `/embed` returns). On CPU each ONNX session
runs `FACE_EMBED_INTRA_OP_THREADS` threads (chart value `"1"`, with clients
keeping one request in flight per sidecar CPU); ONNX Runtime's own default
sizes its pool from the node's cores, not the pod's CPU limit. At the chart's
2-CPU limit a 640x480 frame of 5-7 faces takes 0.4-0.6 s, and at most 1.1 s
with 4 requests in flight; with the default pool and all five models the same
frames took 10-12 s each, and up to 43 s with 4 in flight. Boxes, vectors and
scores are unchanged: `test_face_embed_reference_parity` compares the served
faces with `tests/fixtures/model_references/face_embed.json`, recorded from the
full pack with default sessions.

The service is stateless — no persistence. The knowledge-graph face pipeline
(`libs/agents/cogniverse_agents/graph/face_extractor.py`) reads each keyframe
`KeyframeProcessor` wrote from its `path`, POSTs it as `image_b64`, one
keyframe per request with one request per sidecar CPU in flight
(`FACE_EMBED_MAX_CONCURRENCY`, set by the chart from
`inference.face_embed.resources.limits.cpu`), retries a failed request once,
and clusters the returned 512-dim L2-normalized ArcFace vectors
per `source_doc_id` to discover anonymous identity groups, attributing each
cluster to a temporally-aligned named person where possible. It's wired the
same way as CLAP: opt-in via `inference_service_urls["face_embed"]`
(`_lookup_face_embed_endpoint` in `libs/runtime/cogniverse_runtime/routers/ingestion.py`),
additive — a keyframe that still fails is logged as a warning naming its
segment and cause and the rest of the video's faces proceed, and an
unreachable sidecar (every keyframe failing) is logged as a warning rather
than failing the whole ingest. Each run logs its counts at INFO:
`Face pipeline for source_doc_id=<id>: <n> faces in <k> keyframes, <f> failed
keyframes, <c> clusters, <e> same_as edges, <a> anonymous face nodes`, or
`no keyframes in the result` / `no faces in <k> keyframes, <f> failed
keyframes`.

---

## Deployment style summary

| Service | Image source | Custom build? |
|---|---|---|
| `vllm_llm_student` | `vllm/vllm-openai-cpu` / `vllm/vllm-openai` / `vllm/vllm-openai-rocm` | No (official) |
| `vllm_llm_teacher` | same as student | No |
| `vllm_llm_pro` | same as student | No |
| `vllm_colpali` (base and CPU/k3d dev composition; disabled) | `vllm/vllm-openai-cpu` | No |
| `vllm_colpali` (ROCm 7.12+ / CUDA) | `vllm/vllm-openai-rocm` / `vllm/vllm-openai` | No |
| `vllm_asr` | `cogniverse/vllm-audio-{cpu,cuda,rocm}` | **Yes** (`deploy/vllm_audio/Dockerfile`, one build per device) |
| `vllm_omni_embed` | `cogniverse/vllm-audio-{cpu,cuda,rocm}` (shared with `vllm_asr`, built once) | **Yes** (`deploy/vllm_audio/Dockerfile`) |
| `colbert_pylate` | `cogniverse/pylate` | **Yes** (`deploy/pylate/Dockerfile`) |
| `code_colbert_pylate` | `cogniverse/pylate` (shared image, built once) | **Yes** (`deploy/pylate/Dockerfile`) |
| `denseon` | `vllm/vllm-openai-cpu` / `vllm/vllm-openai-rocm` | No (official) |
| `pplx_embed` | `vllm/vllm-openai-cpu` / `vllm/vllm-openai-rocm` | No (official) |
| `pplx_page_embed` | `cogniverse/pplx-page-embed{,-cuda,-rocm}` | **Yes** (`deploy/pplx_page_embed/Dockerfile`, one build per device) |
| `clap_embed` | `cogniverse/clap-embed` | **Yes** (`deploy/clap_embed/`) |
| `gliner` | `cogniverse/gliner` | **Yes** (`deploy/gliner/Dockerfile`) |
| `gliclass` | `cogniverse/gliclass{,-cuda,-rocm}` | **Yes** (`deploy/gliclass/Dockerfile`, one build per device) |
| `face_embed` | `cogniverse/face-embed` | **Yes** (`deploy/face_embed/`) |

The trainer an `argo.optimization.gpuRun` step runs is
`cogniverse/finetuning-rocm` (`deploy/finetuning/Dockerfile`): the runtime and
finetuning packages at their `uv.lock` versions on the ROCm torch its
`rocm/pytorch` base ships (torch and the CUDA wheels only torch pulls in are
pruned from the locked set). It is built when the deploy enables `gpuRun`, as
`values.rocm.yaml` does, for the repository `argo.optimization.gpuRun.image.repository`
names; a repository with no trainer build is refused. Its tag is set through
`argo.optimization.gpuRun.image.tag`.

Custom images are built locally by `cogniverse up` (which calls
`build_images()` in `libs/cli/cogniverse_cli/images.py`) and imported
into the k3d cluster. Each tag comes from the latest commit that touched that
image's Dockerfile, local `COPY`/`ADD` sources, or `.dockerignore`. Images whose
tag already exists on the host are not rebuilt, and tags already present in the
k3d node are not re-imported. They are NOT published to a public registry —
they're loaded from the host docker daemon into the cluster's containerd via
`k3d image import`.

### Starting without network access

Every inference pod starts from its image and the model cache alone, so a
node that comes back without DNS still serves:

- No container installs packages or fetches from outside the cluster when it
  starts; packages are baked in at image build time.
- Each model server runs with `HF_HUB_OFFLINE=1` and loads its pinned
  revision from the cache.
- The `model-warm` init container puts that revision in the cache first. It
  resolves the revision with `local_files_only=True` and makes no network
  call when it is cached; only a missing revision is fetched (from the MinIO
  mirror when configured, then the Hub). It covers every service that loads
  Hub weights (`inference.<svc>.model` and `revision`/`modelRevision`);
  GLiNER and InsightFace serve artifacts baked into their images.

`tests/charts/test_model_pod_offline_startup.py` enforces this for every
inference pod the chart renders. `scripts/check_offline_model_pods.py` applies
the same checks to a running cluster, read-only, and also fails a pod that is
not Ready or has restarted:

```bash
uv run python scripts/check_offline_model_pods.py [deployment ...] \
    --context k3d-cogniverse-e2e --namespace cogniverse
```

### Modal-hosted services (`inference.<svc>.externalUrl`)

A non-LLM service that has a Modal app can be served from Modal instead of an
in-cluster pod (`gliclass`, `vllm_omni_embed`, `pplx_embed` and
`pplx_page_embed` have none).
Setting a non-empty `inference.<svc>.externalUrl` (an absolute https URL, e.g.
`https://<workspace>--cogniverse-<svc>.modal.run`):

- keeps the service's entry in `INFERENCE_SERVICE_URLS`, pointed at the
  external URL;
- skips the local Deployment, Service, and model-cache PVC, drops the service
  from the local image build, and removes it as a startup-sequence gate;
- leaves every other service's rendering unchanged.

Callers authenticate to `https://*.modal.run` endpoints with
`COGNIVERSE_INFERENCE_API_KEY`, delivered to the runtime and ingestor pods
from Secret `cogniverse-inference-api-key` (synced by
`cogniverse secrets sync`). Deploy and warm the Modal side with
`cogniverse inference modal deploy/warm <svc>`.

`externalUrl` is rejected at render time on `vllm_llm_student`: that endpoint
is overridden via `runtime.primaryLLM.apiBase`/`model`/`apiKey` instead. With
the student disabled its `INFERENCE_SERVICE_URLS` entry is that `apiBase`
without its `/v1`.

On `vllm_llm_teacher`, `externalUrl` names the endpoint training jobs call as
their teacher (`llm_config.teacher.api_base`) and renders no teacher pod. With
`trainingOnly: true`, the default, that endpoint answers training only: it is
left out of `INFERENCE_SERVICE_URLS` and the router sends it no served call. The chat client sends
`COGNIVERSE_INFERENCE_API_KEY` as the bearer. On a development host the
endpoint can be `cogniverse teacher-bridge serve` (see
[CLI](../modules/cli.md#teacher-bridge)), started with a token file holding
that key and `model` set to the id the bridge serves. A systemd user service
[starts it automatically](../modules/cli.md#start-it-automatically).

### Selected default profiles (`config.defaultProfiles`)

The reference deployment is `values.k3s.yaml` + `values.rocm.yaml` +
`values.modal-llm.yaml` on an AMD Strix Halo host: EmbeddingGemma 2 and ASR
in-cluster, the student and teacher LMs on external endpoints.

With the Modal LLM apps undeployed the runtime stays ready and search keeps
serving. Each worker's first LM call gets Modal's 404; after it, calls to that
endpoint fail fast and one call rechecks it every 30s
([LM endpoint availability](../modules/foundation.md#lm-endpoint-availability)).
Searches report `query_rewrite.degraded: query_rewrite_lm_not_serving`,
orchestrated queries answer 503 `llm_unavailable` with `Retry-After`, and
`/health` answers `degraded`, naming the endpoint under `dependencies.llm`. A
redeployed app is used again from the next recheck; its first request waits
out the cold start.

`config.defaultProfiles.video` names the profile the chart writes to
`backend.default_profiles.video` (profile only; search takes the ranking from
the profile's schema) and `active_video_profile`, and the one profile the
schema-deployment job deploys. `config.defaultProfiles.image` names the
profile `backend.default_profiles.image` selects for a photo search or upload
that names none, and `config.defaultProfiles.document` the one for documents.
`config.defaultProfilesBeside.<type>` lists profiles indexed and searched
beside a type's default (`backend.default_profiles.<type>.beside`): an upload
naming no profile goes to the default and to each profile beside it that
reads the file, so a PDF is indexed as page images and as text pieces and a
Markdown file as text pieces only. The base values run neither the describing
model nor the voice detector and select no video or audio profile: an upload
of either that names no profile is refused. `values.k3s.yaml` runs
`clap_embed` and selects `audio_clap_embeddinggemma2` and the 6-second video
profile, which stores no chunk descriptions.

| Values | `video` | `image` | `audio` | `document` (beside) |
|---|---|---|---|---|
| `values.yaml` | none | `image_embeddinggemma2_sv` | none | `document_text_embeddinggemma2_sv` |
| `values.k3s.yaml` | `video_embeddinggemma2_sv_chunk_6s` | `image_embeddinggemma2_sv` | `audio_clap_embeddinggemma2` | `document_text_embeddinggemma2_sv` |
| `values.rocm.yaml` | `video_embeddinggemma2_sv_chunk_30s` | `image_embeddinggemma2_sv` | `audio_clap_embeddinggemma2` | `document_pplx_page_mv` (`document_text_embeddinggemma2_sv`) |
| `values.cuda.yaml` | `video_embeddinggemma2_sv_chunk_30s` | `image_embeddinggemma2_sv` | `audio_clap_embeddinggemma2` | `document_pplx_page_mv` (`document_text_embeddinggemma2_sv`) |

Under both GPU overlays video and photos embed with EmbeddingGemma 2
(`vllm_omni_embed`), and document pages with `pplx_page_embed`:
`document_pplx_page_mv` stores 8 band vectors per rendered PDF page as sign
bits. `document_embeddinggemma2_sv` (one EmbeddingGemma 2 vector per page) is
no values file's default. Audio is on `audio_clap_embeddinggemma2`: `clap_embed` is
deployed there as the voice detector of the video and audio profiles, and
`audio_embeddinggemma2` is deployed beside it without being the default.

The 30-second profile's chunk descriptions bind the serving chat model
(`vllm_llm_student`, or `vllm_llm_pro` when that serves). ColPali is opt-in: no values file enables `vllm_colpali` or
selects one of its profiles (`video_colpali_smol500_mv_frame`,
`video_colqwen_omni_mv_chunk_30s`, `image_colpali_mv`,
`document_visual_colpali`). `inference.vllm_colpali.enabled=true` serves it.

For each of `video`, `image`, `audio`, `document` and `code`, and each profile beside
one of them, the render fails, naming the key, the
profile and the service, unless the selected profile is of that type, every
service in its `inference_services` has `enabled: true` or an `externalUrl`,
and a description `vlm_endpoint` on the in-cluster `vllm_llm_student` Service
has that service enabled. A binding to `vllm_llm_student` is also met by
`runtime.primaryLLM.apiBase`. A beside list that repeats its default
fails the render too, and so does a `config.embeddingModel` no enabled service
serves, or one a service in `argo.optimization.teacherRun.pauses` serves.

`config.defaultProfiles.audio` names the profile
`backend.default_profiles.audio` selects when an audio search names none; with
several shipped audio profiles a type-only search has no other way to pick one.
A search mode whose rank profile the profile's schema does not declare
(`semantic` and `hybrid` on `audio_embeddinggemma2`) is refused naming the
modes the profile has. `config.defaultProfiles.code` (`code_embeddinggemma2_sv`) and
`config.defaultProfiles.wiki` (`wiki_semantic`) are the profiles
`code_search_agent` and `wiki_search_agent` search.

---

## Device selection (`device:` per service)

Each vLLM-backed `inference.<svc>` block has a `device:` key (the FastAPI
sidecars that are always CPU-only — `clap_embed`, `face_embed` — omit it
entirely; `gliner` sets `device: cpu` for documentation even though nothing
reads it for GPU scheduling). Values:

| Value | Meaning |
|---|---|
| `cpu` | (default in `values.yaml`) — CPU-only execution. |
| `rocm` | AMD GPU via ROCm. Chart adds `amd.com/gpu: 1` resource limit, the `amd.com/gpu.present=true` nodeSelector, the `/dev/kfd` + `/dev/dri` hostPath mounts, and `supplementalGroups: [992, 44]` for the host's render and video group ids. See [ROCm GPU passthrough](./kubernetes-deployment.md#gpu-passthrough-rocm-cuda) for the device-mount specifics. |
| `cuda` | NVIDIA GPU. Chart adds `nvidia.com/gpu: 1` resource limit and the `nvidia.com/gpu.present=true` nodeSelector. |

`cogniverse up` auto-applies the right values overlay
(`values.rocm.yaml` or `values.cuda.yaml`) and the node label when
the host has the corresponding device — see
[scripts-operations.md](../development/scripts-operations.md).

For Strix Halo (`gfx1151`) iGPU specifically, the GPU "VRAM" IS host
RAM (unified memory). The chart's ROCm overlay gives generation services
bounded `--gpu-memory-utilization` fractions. The Tomoro pooling service uses
an explicit 1 GiB KV cache because its transient image-profile allocation is
larger than its steady-state cache budget; it also caps preprocessing at
1,048,576 pixels, matching the 1,024-patch Vespa document contract. See
`values.rocm.yaml` for the complete per-service allocation. Its 0.18
utilization value is vLLM's initial free-memory guard; the explicit byte value
controls the actual cache reservation.

vLLM sizes the vision batch from the step's token budget, as
`--max-num-batched-tokens // 1024` maximum-size images, both when it profiles
memory at startup and when it schedules concurrent image requests. The ROCm
overlay sets that budget to 1,536 tokens, so concurrent ingestion still
encodes one image per step while sixteen text queries share a step. Chunked
prefill is unsupported for this CLS-pooled model, so `--max-model-len` equals
the budget; the largest request, one 1,024-patch image, is 1,031 tokens.
`--max-cudagraph-capture-size 512` pads every step of up to 512 tokens to one
of 51 captured sizes, so query traffic runs a fixed set of GEMM shapes.
`tests/charts/test_rocm_startup_budget.py` pins these relations.

Inference readiness probes begin immediately. A failed readiness probe only
keeps the Service endpoint out of rotation; it does not restart the container.
A model becomes routable on the first successful `/health` response instead of
waiting through an additional fixed delay. The sidecars that are not vLLM keep
cold-start protection on their separately budgeted liveness probe.

### vLLM pod probes

A vLLM pod runs two processes: the API server, which answers `/health`, and
the engine, which does the GPU work. `/health` stays 200 while the engine is
stuck, so every vLLM pod is probed as follows.

| Probe | What it checks | When the kubelet restarts the container |
|---|---|---|
| Startup | `GET /health` every 10 s. The server listens only after the engine holds its model on the device. | `inference.<svc>.startupSeconds` after the container starts without an answer |
| Liveness | `engine_probe.py` every 30 s, run in the container from the `cogniverse-engine-probe` ConfigMap | Three failures in a row |
| Readiness | `engine_probe.py readiness` every 10 s: `GET /health`, and the outcome of the last liveness check request | Never; three failures in a row take the pod out of the Service |

A vLLM service takes no `startupProbe`, `livenessProbe` or `readinessProbe`
values of its own: the render fails on one. Its probes come from
`inferenceEngineProbe` and `inference.<svc>.startupSeconds`.

`startupSeconds` per service: 600 for the chat model and Whisper on ROCm
(measured: `/health` answers 134 s and 102 s after the container starts),
420 for EmbeddingGemma 2 (measured 71 s), 1,200 for pplx-embed on ROCm
(measured 600 s), 1,620 for the teacher, and 1,320 for the chat model and
Whisper on other devices.

The liveness script reads `/metrics` and `/load`:

- **Progress** is the sum of `vllm:prompt_tokens_total`,
  `vllm:generation_tokens_total`, `vllm:request_success_total` and
  `vllm:iteration_tokens_total_count`. The engine feeds all four.
- **Work** is `/load` above 0 (requests in flight, counted by the API server;
  the chart starts every vLLM server with `--enable-server-load-tracking`), or
  `vllm:num_requests_running` or `vllm:num_requests_waiting` above 0. The two
  gauges come from the engine, so an engine that hangs in the step that would
  report a request leaves them at 0; `/load` still counts it.

A stall clock starts at a reading that shows work and stops only when progress
moves. A caller that times out and disconnects does not stop it. When the
clock reaches `inferenceEngineProbe.stallSeconds` (180), the script sends one
request of its own: a one-token completion, a one-word pooling request, or one
second of silence to transcribe. An answer within `checkTimeoutSeconds` (30)
clears the clock. No answer fails the probe. An idle pod is never sent a
request and never fails.

180 s is three times the longest chat call in ten days of dev-cluster traffic
(62 s over 5,365 calls). The longest transcription in that window took 15 s
and a kernel compiled during a request takes 13 s. A stuck engine is restarted
within about six minutes of stopping: up to 30 s until a probe sees it, 180 s
of stall, and three failed probes.

Readiness sends the engine nothing and writes nothing. It fails while
`/health` does not answer, and from the first unanswered liveness check
request until a counter moves again. A stall clock past 180 s alone does not
fail it, so a busy pod stays in its Service and the startup gates that wait on
it through the Service still pass. A stuck pod leaves its Service about four
minutes after its engine stops, up to a minute and a half before
the restart.

A read of `/health` gets 5 s and the kubelet gives a readiness run 10 s.
Measured inside each pod while it worked, sampled every 0.5 s for 80 s:

| Pod | Work during the samples | Slowest `/health` | Slowest whole probe run |
|---|---|---|---|
| Chat | six requests running, one a 12,553-token prompt, one a new 30-field JSON grammar | 0.03 s | 0.05 s |
| EmbeddingGemma 2 | 247 batches of 32 texts | 0.002 s | 0.06 s |
| Whisper | 24 transcriptions of 104 s of audio | 0.08 s | 0.40 s |

The 5 s read is 60 times the slowest answer and the 10 s run is 25 times the
slowest run, and a pod leaves its Service only after three misses in a row.

With no ready pod behind a Service, a connection is refused at once instead
of hanging until the caller's timeout:

| Caller | What it raises |
|---|---|
| Chat (`RoutedLM`) | `UpstreamUnavailable`, carrying the endpoint, tier and routed model |
| Embeddings (`RemoteInferenceClient`) | `InferenceServiceUnavailableError` naming the service and endpoint URL after three attempts; `CircuitOpenError` once the breaker opens |
| Transcription (`RemoteWhisperLoader`) | `requests.ConnectionError` with the endpoint URL |

The liveness probe also fails when `/health`, `/metrics` or `/load` does not answer 200
within 5 s (`/health` turns 503 when the engine process has died), when the
metrics page lacks one of the series above, or when its state file
(`/tmp/engine-probe.json` in the container) cannot be read or written.

What an operator sees:

```bash
kubectl -n cogniverse get pods            # RESTARTS goes up; CrashLoopBackOff if it repeats
kubectl -n cogniverse describe pod <pod>  # Events
```

| Event | Meaning |
|---|---|
| `Startup probe failed: Get "http://<ip>:8000/health": ... connection refused` | The engine has not finished starting. Repeats every 10 s until `/health` answers; `Killing` follows at `startupSeconds`. |
| `Liveness probe failed: engine stuck: work seen, no progress counter has moved for 213s (in flight 1, running 1, waiting 0); a check request to /v1/completions got no answer: timed out` | The engine stopped working. |
| `Liveness probe failed: cannot read http://127.0.0.1:8000/metrics: timed out` | The API server stopped answering. |
| `Readiness probe failed: engine stuck: the last liveness check request got no answer` | The pod is out of its Service until the restart. |
| `Container vllm-chat failed liveness probe, will be restarted` | The restart. |

A restart clears a stuck engine process. It does not clear a GPU the driver
has stopped scheduling: the new container then fails its startup probe and the
pod goes to `CrashLoopBackOff`, and the GPU needs a reset
(`amdgpu_gpu_recover` on ROCm).

`tests/charts/test_model_engine_probe.py` pins the rendered probes and runs
the script against `/metrics` pages recorded from vLLM 0.35.0 in
`tests/charts/recordings/`. Record the pages again when the vLLM image
changes: `curl http://<pod>:8000/metrics`.

### Extra GPU runtime environment (`gpuRuntimeEnv`)

`inference.<service>.gpuRuntimeEnv` is a map of environment variables added
to that service's vLLM container, so a GPU runtime setting can change without
a new image. No shipped values file sets it. A variable the chart sets itself
keeps the chart's value, and the key on a service whose engine is not vLLM
fails the render.

```yaml
inference:
  vllm_llm_student:
    gpuRuntimeEnv:
      HSA_ENABLE_INTERRUPT: "0"
```

Changing the map restarts the pod.

### GEMM auto-tuning on ROCm (`runtime.tunableOp`)

`runtime.tunableOp` (`false` in `values.yaml`, `true` in
`values.rocm.yaml`) enables PyTorch TunableOp on rocm-device inference
pods. On gfx1151 the default hipBLASLt kernel heuristic mistunes many
GEMM shapes; TunableOp benchmarks the candidate kernels once per shape
and reuses the fastest. The key only takes effect when a pod's `device`
is `rocm` — the `cogniverse.tunableOpEnv` helper gates on both the
device and the toggle, so CPU/CUDA pods are unaffected.

Services on the `pylate` engine are excluded: their server faults the
GPU (exit 139, `Memory access fault by GPU node-1`) while TunableOp
benchmarks an untuned GEMM shape, and each new batch size or sequence
length is a new shape. Set `inference.<service>.tunableOp` to override
the engine-derived default in either direction.

Each participating rocm pod gets `PYTORCH_TUNABLEOP_ENABLED=1`,
`PYTORCH_TUNABLEOP_TUNING=1`, and a per-service
`PYTORCH_TUNABLEOP_FILENAME=/root/.cache/huggingface/tunableop_<svc>_%d.csv`.
The results file lives in the persistent `model-cache` volume, so tuning
survives pod restarts and rollouts — a shape is benchmarked once over the
file's lifetime. The first request hitting a not-yet-tuned shape pays a
one-time tuning latency; the persisted file means later pods skip it.
PyTorch loads a results file only when its validator lines (`PT_VERSION`,
HIP, hipBLASLt, rocBLAS, GPU arch) match the running build, so after an image
moves PyTorch, a service with `tunableOpTuning: false` runs untuned until a
pass with tuning on writes a new file.

`inference.<service>.tunableOpTuning: false` renders
`PYTORCH_TUNABLEOP_TUNING=0`: tuned shapes from the results file still apply,
and a shape the file lacks runs the default kernel instead of being tuned on
the request path. The ROCm overlay sets it on `vllm_colpali` and
`vllm_omni_embed`, whose batched step lengths vary with the mix of concurrent
inputs: tuning one new length stalls every queued request (31 s for a new
1,031-token image length, against 0.76 s once tuned). It also sets it on
`vllm_llm_student` and `vllm_llm_pro`, whose prompt lengths vary per request
(tuning one stalled a 176-token student answer for 75 s), and on
`vllm_llm_teacher`, which runs `--enforce-eager`, where every new prompt length
is a new shape. `tests/charts/test_inference_chart.py` fails any eager-mode
ROCm server that tunes.

---

## Per-tenant Vespa schemas (separate from inference)

A tenant's Vespa schemas (`video_embeddinggemma2_sv_chunk_30s_*`,
`document_text_embeddinggemma2_sv_*`, `knowledge_graph_*`, `wiki_pages_*`,
`agent_memories_*` and the other profile schemas) are NOT served by the
inference services. They're Vespa document schemas the runtime feeds into
directly. The inference services produce the
embeddings; Vespa stores and ranks them. See
[architecture/multi-tenant.md](../architecture/multi-tenant.md) for
the schema lifecycle.

---

## Reusing k3d inference services in tests

The shared e2e cluster maps the chart's inference NodePorts 290NN to host
ports 339NN (EmbeddingGemma 2 on 33903, ASR on 33905) so it can coexist with
the development cluster. Integration fixtures resolve each model from an
explicit `INFERENCE_SERVICE_URLS` entry, the e2e cluster, then Modal
(`tests/fixtures/inference.py`), and accept an endpoint only when it reports
the requested model identifier exactly. Nothing is started on the host.

Warm e2e reuse is tied to both working-tree deployment content and the exact
effective deployment inputs: detected backend, selected device overlay,
the ordered per-image tag tuple, a content digest of the Helm chart, Helm
values-file paths, and `--set` overrides. A stopped shared cluster is started
and polled for Kubernetes access, runtime readiness, exact EmbeddingGemma 2
(on a GPU backend) and ASR identities, healthy sidecars, the semantic router,
and the matching fingerprint. That poll has a 40-minute hard deadline so a
failed model start cannot hang the test session indefinitely.

---

## See also

- [`docs/operations/setup-installation.md`](./setup-installation.md) — local docker-style setup with port table
- [`docs/operations/kubernetes-deployment.md`](./kubernetes-deployment.md) — chart structure, GPU passthrough, manual `helm install`
- [`docs/architecture/overview.md`](../architecture/overview.md) — service graph
- [`charts/cogniverse/values.yaml`](../../charts/cogniverse/values.yaml) — canonical defaults
- [`charts/cogniverse/values.k3s.yaml`](../../charts/cogniverse/values.k3s.yaml) — local k3d dev overlay (`cogniverse up`)
- [`charts/cogniverse/values.rocm.yaml`](../../charts/cogniverse/values.rocm.yaml) — ROCm overlay
- [`charts/cogniverse/values.cuda.yaml`](../../charts/cogniverse/values.cuda.yaml) — CUDA overlay
