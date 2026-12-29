# Intelligent Query Routing for Multi-Modal Search

## Problem Statement

Naive keyword-based routing fails for multi-modal search systems. When a user asks _"Find videos of a golden retriever playing fetch at a park, then summarize the training techniques shown"_, a keyword router might match "videos" and send it to a video search agent — but it misses that this is actually a **two-phase request** requiring search _and_ summarization, involving entities (golden retriever, park), relationships (retriever → plays → fetch), and temporal sequencing ("find... then summarize").

The core challenges:

- **Intent ambiguity** — queries contain multiple implicit intents (search + analyze + summarize)
- **Entity blindness** — keyword matchers don't understand _what_ is being asked about
- **Relationship ignorance** — the connections between entities carry routing signal
- **Static confidence** — fixed thresholds can't adapt to shifting query distributions
- **Single-agent assumption** — complex queries need coordinated multi-agent execution

---

## Architecture Overview

The initial simple/complex decision is made by `GatewayAgent` from the router service, GLiNER entity classification and deterministic keyword rules — **not** a DSPy `ChainOfThought` call.

```mermaid
graph LR
    subgraph Input
        Q["<span style='color:#000'>User Query</span>"]
        CTX["<span style='color:#000'>Conversation Context</span>"]
    end

    subgraph "Gateway Triage (router + GLiNER + keywords, no LLM)"
        GW["<span style='color:#000'>GatewayAgent<br/>modality + generation_type<br/>classification</span>"]
    end

    subgraph "Execution"
        OD{"<span style='color:#000'>Complex?</span>"}
        DDA["<span style='color:#000'>Downstream<br/>Agent Dispatch</span>"]
        PS["<span style='color:#000'>Planned Search<br/>(SearchPlanAgent)</span>"]
    end

    subgraph "Agents"
        VS["<span style='color:#000'>Video Search</span>"]
        TS["<span style='color:#000'>Text/Doc Search</span>"]
        SUM["<span style='color:#000'>Summarizer</span>"]
        RPT["<span style='color:#000'>Report Generator</span>"]
    end

    Q --> GW
    CTX --> GW
    GW --> OD
    OD -- "No" --> DDA --> VS & TS & SUM & RPT
    OD -- "Yes" --> PS
    PS --> VS & TS & RPT

    style Q fill:#90caf9,stroke:#1565c0,color:#000
    style CTX fill:#90caf9,stroke:#1565c0,color:#000
    style GW fill:#a5d6a7,stroke:#388e3c,color:#000
    style OD fill:#ffcc80,stroke:#ef6c00,color:#000
    style DDA fill:#ce93d8,stroke:#7b1fa2,color:#000
    style PS fill:#ce93d8,stroke:#7b1fa2,color:#000
    style VS fill:#ffcc80,stroke:#ef6c00,color:#000
    style TS fill:#ffcc80,stroke:#ef6c00,color:#000
    style SUM fill:#ffcc80,stroke:#ef6c00,color:#000
    style RPT fill:#ffcc80,stroke:#ef6c00,color:#000
```

---

## Query Analysis Pipeline

GLiNER is used twice in this system, for two different purposes with two different label sets — this section covers the general-purpose 15-type extractor; see [Complexity Classification](#complexity-classification) for `GatewayAgent`'s separate, purpose-tuned 7-label triage classifier.

### Entity Extraction via GLiNER

Zero-shot Named Entity Recognition using [GLiNER](https://github.com/urchade/GLiNER) — a generalist model that extracts entities without task-specific fine-tuning. This is `GLiNERRelationshipExtractor` (`libs/agents/cogniverse_agents/routing/relationship_extraction_tools.py`).

```mermaid
flowchart TD
    Q["<span style='color:#000'>Query Text</span>"] --> GLiNER["<span style='color:#000'>GLiNER<br/>urchade/gliner_large-v2.1</span>"]
    GLiNER --> |"predict_entities(text, labels)"| E["<span style='color:#000'>Extracted Entities</span>"]

    subgraph "15 Entity Types"
        direction LR
        L1["<span style='color:#000'>PERSON</span>"]
        L2["<span style='color:#000'>ORGANIZATION</span>"]
        L3["<span style='color:#000'>LOCATION</span>"]
        L4["<span style='color:#000'>EVENT</span>"]
        L5["<span style='color:#000'>PRODUCT</span>"]
        L6["<span style='color:#000'>TECHNOLOGY</span>"]
        L7["<span style='color:#000'>CONCEPT</span>"]
        L8["<span style='color:#000'>ACTION</span>"]
        L9["<span style='color:#000'>OBJECT</span>"]
        L10["<span style='color:#000'>ANIMAL</span>"]
        L11["<span style='color:#000'>SPORT</span>"]
        L12["<span style='color:#000'>ACTIVITY</span>"]
        L13["<span style='color:#000'>TOOL</span>"]
        L14["<span style='color:#000'>VEHICLE</span>"]
        L15["<span style='color:#000'>MATERIAL</span>"]
    end

    E --> |"Each entity"| OUT["<span style='color:#000'>{ text, label,<br/>confidence, start_pos, end_pos }</span>"]

    style Q fill:#90caf9,stroke:#1565c0,color:#000
    style GLiNER fill:#a5d6a7,stroke:#388e3c,color:#000
    style E fill:#ffcc80,stroke:#ef6c00,color:#000
    style OUT fill:#ce93d8,stroke:#7b1fa2,color:#000
    style L1 fill:#90caf9,stroke:#1565c0,color:#000
    style L2 fill:#90caf9,stroke:#1565c0,color:#000
    style L3 fill:#90caf9,stroke:#1565c0,color:#000
    style L4 fill:#90caf9,stroke:#1565c0,color:#000
    style L5 fill:#90caf9,stroke:#1565c0,color:#000
    style L6 fill:#a5d6a7,stroke:#388e3c,color:#000
    style L7 fill:#a5d6a7,stroke:#388e3c,color:#000
    style L8 fill:#a5d6a7,stroke:#388e3c,color:#000
    style L9 fill:#a5d6a7,stroke:#388e3c,color:#000
    style L10 fill:#ffcc80,stroke:#ef6c00,color:#000
    style L11 fill:#ffcc80,stroke:#ef6c00,color:#000
    style L12 fill:#ffcc80,stroke:#ef6c00,color:#000
    style L13 fill:#ffcc80,stroke:#ef6c00,color:#000
    style L14 fill:#ffcc80,stroke:#ef6c00,color:#000
    style L15 fill:#ffcc80,stroke:#ef6c00,color:#000
```

**Why GLiNER over spaCy NER?** GLiNER handles domain-specific entities (TECHNOLOGY, ACTIVITY, TOOL) without training data. Traditional NER models are limited to PERSON/ORG/GPE and miss the entity types most relevant to multi-modal content queries.

### Routing Optimization (Offline)

Routing and orchestration quality is improved offline, not inline with the per-query flow above. The batch jobs in `libs/runtime/cogniverse_runtime/optimization_cli.py` each compile or recompute one target from the input listed:

| Job | Input | Compiles / Computes |
|---|---|---|
| `run_simba_optimization` | `cogniverse.query_enhancement` | `QueryEnhancementAgent`'s own `QueryEnhancementModule` via `dspy.teleprompt.BootstrapFewShot` (despite the function's name, it does not call `dspy.SIMBA`) |
| `run_profile_labels`, then `run_profile_optimization` | Labels from `derive_profile_labels`, saved under the run by the label stage: every query of the shipped label source is run through the tenant's `SearchService` per usable profile, and the label is the single profile whose result titles (the field the schema names under `document_mapping.title`, basename with extension stripped) match all of its `expected_videos` (`cogniverse.profile_selection` spans are counted, not read) | `ProfileSelectionAgent`'s DSPy module via `BootstrapFewShot` |
| `run_entity_extraction_optimization` | `cogniverse.entity_extraction` | `EntityExtractionAgent`'s DSPy module via `BootstrapFewShot` |
| `run_gateway_thresholds_optimization` | `cogniverse.gateway` | The gateway's `fast_path_confidence_threshold`, recalibrated deterministically from classification accuracy (`_compute_gateway_thresholds`) — not a DSPy signature compile |
| `run_workflow_optimization` | `cogniverse.orchestration` | Workflow templates + agent performance profiles, via `OrchestrationEvaluator` extracting `WorkflowExecution` records and feeding `WorkflowIntelligence` — deterministic template mining, not DSPy prompt compilation. `run_workflow_learning` (the `workflow` mode) then writes each template of a planned search into the search planner's memory |

These jobs compile with `BootstrapFewShot`; `dspy.GEPA` runs only for the reflective recompile of an all-failure agent in `--mode triggered`, and `dspy.SIMBA` and `dspy.MIPROv2` are not used.

See [Evaluation & Optimization Loop](./evaluation-optimization-loop.md) for the golden-set-driven prompt optimization pipeline that separately re-optimizes search/summarizer/report-generation agents via quality-monitor triggers.

---

## Multi-Agent Orchestration

Query complexity is determined at the entry point by `GatewayAgent`, which classifies queries as "simple" or "complex" from the router service, GLiNER entity classification and modality keywords (no LLM call). `GatewayAgent` runs its own GLiNER call against a 7-label set — `video_content`, `text_information`, `audio_content`, `image_content`, `document_content`, `summary_request`, `detailed_report_request` (`MODALITY_LABELS` + `GENERATION_LABELS` in `gateway_agent.py`). The router's source decision wins when it binds one; otherwise the GLiNER labels and the deterministic keyword fallback (`MODALITY_KEYWORDS`, which also names `code` and `wiki`) decide. The router's form decision sets the generation type; GLiNER's generation labels do when the router is off or cannot answer.

### Dispatch Execution Paths

`AgentDispatcher.dispatch()` runs an agent where its registration says it runs (`_run_agent`): the runner of the class `ConfigLoader.AGENT_CLASSES` holds for its name (`RUNNER_OF_CLASS`; `GatewayAgent` → `_execute_gateway_task`), or, for a name with no class registered at another address, the process serving it there. The capabilities an agent is registered with choose nothing.

#### Simple Path (Single Agent)

When `GatewayAgent` classifies a query as `complexity="simple"`:

1. `GatewayAgent._process_impl()` returns a `GatewayOutput` with the target agent name, modality, and generation type
2. `_execute_downstream_agent` looks up the target agent in the registry and runs it the same way:
   - `SearchAgent` (`search_agent`, `code_search_agent`, `wiki_search_agent`) → `_execute_search_task` (with `conversation_history` for query rewrite, and the gateway's modality: the search runs on the tenant's default profile for it; a modality the tenant has no profile for answers `No <modality> content indexed for tenant '<tenant>'` with no results)
   - `ImageSearchAgent` → `_execute_image_search_task`
   - `AudioAnalysisAgent` → `_execute_audio_search_task`
   - `DocumentAgent` → `_execute_document_search_task`
   - `DetailedReportAgent` → `_execute_detailed_report_task`
   - `SummarizerAgent` → `_execute_summarization_task`
   - `TextAnalysisAgent` → `_execute_text_analysis_task`
   - `CodingAgent` → `_execute_coding_task` (the `code` source's searches go to `code_search_agent`, which declares `retrieval` for `code`; `coding_agent` does not)
   - an agent served at another address → `POST {url}{process_endpoint}`
   - the gateway's, the deep-research and the generic runner (`DISPATCH_ONLY_RUNNERS`) are not run for a routed request: `ValueError`
3. The response surfaces the executed agent's answer as the top-level response — its user-facing `message` and any hits (`results`/`results_count`) — so the rendered reply and the persisted assistant turn are the answer, not a routing breadcrumb. Gateway triage (`complexity`, `modality`, `generation_type`, `routed_to`, `confidence`, `fast_path_confidence_threshold`, `gliner_threshold`) is stamped under `gateway`, and the raw executed-agent payload is kept under `downstream_result`. A raw-results search also searches its paired sources at the same time, each within the grounding search budget: the router's next-ranked source when it did not bind the routed one, and the documents when the routed source is code, each when the tenant serves it. Their replies are the entries of `searched_with` (`{source, ...}`), and `results` merges every search's hits up to `top_k` (`fuse_hits`, `docs/modules/routing.md`), each hit tagged with its `source` and its search's `span_id`. A failed or late paired search adds no hits and its entry is `{source, degraded: "<reason>"}`; a failed routed search cancels them. A summary or report grounds on the same sources (`detected_modalities` is `[<routed>, <paired sources>]`, then `"wiki"` when the wiki is searched beside). A raw-results search routed to a source other than the wiki, for a tenant that serves a wiki, also carries `wiki`: `{agent: "wiki_search_agent", profile, results, results_count}` with up to three pages in the same hit shape as `results`, or `{degraded: "<reason>"}` when the wiki search failed or timed out. The harness answer text, Telegram and the web client render it after the hits as "From the wiki"; they show each merged hit's source (`[code]` / `[document]` in text, the card's source line on the web) and the degraded paired searches as "Partial results: <reason>; <reason>.".

#### Complex Path (Search, Then Plan)

When `GatewayAgent` classifies a query as `complexity="complex"`:

1. `GatewayAgent._process_impl()` returns `complexity="complex"` (any one of the five signals below, via `_is_complex`) and `routed_to` naming the registered agent that plans the tenant's searches (`search_plan_agent` as shipped)
2. `_execute_planned_search` searches the query as typed, plans further searches from what that found, and fuses them (below the table)
3. The request is recorded as a `cogniverse.orchestration` span with pattern `planned_search` (`typed_search` when it ended before a plan was asked for), read by the workflow optimizer and the web client's Workflow reviews view

A request with `synthesis_depth: "deep"` takes this path whatever its complexity, and deep synthesis answers from the fused hits (`deep_synthesis` in the reply).

### Complexity Classification

`GatewayAgent._is_complex()` classifies a query as complex when **any** (not a count threshold — a single match is enough) of these conditions hold:

| # | Signal | Detection Logic |
|---|---|---|
| 1 | Summary at low confidence | `generation_type == "summary"` with `confidence < fast_path_confidence_threshold` (default 0.4) |
| 2 | Multiple modalities | GatewayAgent classified the query as modality `"both"` |
| 3 | Detailed report requested | `generation_type == "detailed_report"` (the report is written from the hits of the planned search) |
| 4 | Several steps | `steps_decision == "several"`: asked `STEPS_INSTRUCTION` with the two `STEPS_CRITERIA` labels, the router's steps adapter (its base model when none is active) gives several steps the higher probability |
| 5 | The router names a step agent | `step_agent` is set: asked `STEP_AGENT_INSTRUCTION`, the router's step adapter (about the prefixed query it was trained on) or, with none, its base model (about the query as typed) gives one of the tenant's step agents a probability of at least `STEP_AGENT_FLOOR` and above `none`'s |

Confidence below the threshold does not make a raw-results query complex: it is one search of the best-ranked source with the next-ranked one (`next_source`) beside it.

A complex query (`complexity == "complex"`) is routed to the tenant's planner, `search_plan_agent` as shipped: the dispatcher searches it as typed in its routed source (the fast path's own search, with the sources searched beside it), or in every source it names when it names several, then `SearchPlanAgent` reads what that found, the tenant's sources with `ROUTER_CRITERIA`, and the outcomes it remembered for similar requests, and in one LM call under `StructuredJSONAdapter` answers `wants` (`list` or `written`) and up to `MAX_PLANNED_SEARCHES` further searches, each a query and a source. The dispatcher runs those searches together, each as written, and fuses them with the first search and the source paired with it (`fuse_hits`) under `results`: by similarity to the query where their hits carry one on the same scale (one embedding model, measured by one rank feature), by reciprocal rank otherwise. When `wants` is `written`, the wiki's hits beside the first search are fused in too and only hits an answer may cite are ranked (`fuse_hits(..., citable_only=True)`), so `results` holds up to `WIKI_BESIDE_TOP_K` more hits, every one read by the writer. An item several searches returned appears once, as first met; when they found it at different text (two windows of one document), the hit carries each under `passages`. The reply's `plan` is `{status: planned, wants, searches: [{query, source, results_count | degraded}], refused}` (`refused`: searches in a source the tenant does not serve), or `{status: unavailable, reason}` with the first search's reply unchanged when the planner fails, answers outside its schema or overruns `SEARCH_PLAN_BUDGET_S`. Each plan is recorded on a `cogniverse.search_plan` span and its outcome in the agent's memory. When `wants` is `written`, `CitedAnswerAgent` writes the answer from the fused hits it may cite (`citable_hits`: every hit but the wiki index and a wiki page whose `origin` is not `saved`) in one LM call under `StructuredJSONAdapter`: sentences that each cite those hits by number, and `missing`, the part of the request the hits leave unanswered. The writer reads the first `ANSWER_ITEM_TEXT_CHARS` characters of each hit's text, or of each of its `passages`. A sentence that cites nothing, or a number outside the hits given, fails the answer (`UncitedAnswerError`). The reply's `written` is `{status: written, text, sentences: [{text, cites}], sources: [{n, source, id, title}], missing}`, `{status: unanswered, missing}` when the hits answer no part of the request or none of them may be cited, `{status: not_found}` when there are no hits (the writer is not called), or `{status: unavailable, reason}` with the hits unchanged when the writer fails, is uncited or overruns `CITED_ANSWER_BUDGET_S`. A non-empty `missing` gets one more plan, which reads it, and one more set of searches, fused with the earlier ones. An answer that has sentences keeps them: the writer is given those sentences, what they lack and only what it has not read (`hits_since_answer`: a hit that is new, and the texts a hit it read is newly found at), and in one LM call (`AnswerAdditionSignature`) writes the sentences they add, each citing them, what is still `missing`, and `so_far`: `stands`, or `contradicted` when a new hit states the opposite of a sentence so far, in which case the answer is written again from every hit. The reply's `results` are the fused hits followed by any hit the first answer cites that the fusion left out, and every sentence, kept or added, cites them by number (`AgentDispatcher._answer_added_to`). Further searches that find nothing the writer has not read leave the hits and the answer as they were, without a call to the writer. An answer with no sentence is written from every fused hit. An answer still missing a piece after that names it. A written reply's `answer` is the text, `Sources:` and each cited hit as `[n] [source] title`. Each reply the writer gives is recorded on a `cogniverse.cited_answer` span with its items and its `check`: `accepted`, or why the citation check rejected it. The quality monitor scores the writer on the accepted share, and a triggered optimization run gives it worked examples from those recorded answers. A detailed report asked for is then written by `detailed_report_agent` from those hits: its report is under `result`, its reply under `downstream_result`, the hits under `results`. With no hits there is no report and `written` is `{status: not_found}`; when the report fails, `written` is `{status: unavailable, reason}`, the hits stand and the request is recorded as degraded (`detailed_report_unavailable`). A summary asked for without the router judging several steps always gets a written answer unless the request's `answer` is `never`.

A one-search query that asks a question gets a written answer with no plan. In the same request the gateway asks whether the query is a question to answer or a description of items to find (`WANTS_INSTRUCTION`, `WANTS_CRITERIA`), under `__system__`'s active `gateway_wants` adapter, or the router's base model when none is active; `wants_decision` is `answer` when that label has the higher probability, else `items`, and the failure names of `steps_decision` otherwise. For `answer` on a query routed to its source's retrieval agent, the dispatcher fuses the routed search with the wiki's hits beside it under `results` and `CitedAnswerAgent` writes `written` from them. `SearchPlanAgent` plans further searches only for what that answer reports `missing`, or for the whole request when the search found nothing an answer may cite (one round, as in the several-steps lane), and `plan` is in the reply only then. A writer or planner failure leaves the hits, or the first answer, standing. The request's `answer` setting (`auto`, `always`, `never`) overrides whether an answer is written, and a streamed request shows the hits, then each checked sentence, while it is made ([Reply progress](../modules/runtime.md#reply-progress-and-the-answer-setting)).

In the same request the gateway asks whether the query asks for a written report or a summary of what is found (`FORM_INSTRUCTION`, `FORM_CRITERIA`), of the router's base model; `form_decision` is `report` when that label's probability reaches `FORM_FLOOR` (0.5), else `summary` when its does, else `neither`, and the failure names of `steps_decision` otherwise. The form sets `generation_type`: `report` is `detailed_report` and `summary` is `summary`, each with its label's probability as the generation confidence, and `neither` is `raw_results` at 1.0. With the router off or unable to answer, GLiNER's generation labels (`GENERATION_LABELS`, `_classify_generation_type`) set it.

---

## Agent Registry

`libs/agents/cogniverse_agents/` implements 26 agents, declared in `configs/config.json` under `agents.*` (url, capabilities, modalities, `enabled`). Ports below are the `configs/config.json` URLs actually used at runtime; several in-process helper agents share port 8000 because they run in-runtime rather than as independently deployed services.

### Search & Analysis Agents

| Agent | Port | Enabled | Role |
|---|---|---|---|
| `search_agent` | 8002 | yes | Multi-modal retrieval across video/image/text/audio/document via Vespa; DSPy query-rewrite on the plain-text path, RRF ensemble fusion across profiles or query variants |
| `code_search_agent` | 8002 | yes | Searches the tenant's code files for the functions, classes and settings the query asks about, with the tenant's default code profile (`code_embeddinggemma2_sv`); a `SearchAgent` instance |
| `wiki_search_agent` | 8002 | yes | Searches the tenant's wiki pages for the decisions, plans and summaries the query asks about, with the tenant's default wiki profile (`wiki_semantic`); a `SearchAgent` instance |
| `image_search_agent` | 8006 | yes | Image search on the tenant's photo profile: MaxSim over stored patches for a multi-vector (ColPali) profile, nearest-neighbour search for a single-vector one |
| `text_analysis_agent` | 8003 | yes | Runtime-configurable DSPy text analysis (sentiment/summary/entities) with per-tenant persisted config and a `/analyze` endpoint |
| `audio_analysis_agent` | 8007 | yes | Whisper transcription + Vespa audio search: transcript (BM25), acoustic (CLAP nearest-neighbor), or hybrid |
| `document_agent` | 8008 | yes | Dual-strategy document search — ColPali visual (page-as-image), ColBERT/BM25 text, or hybrid — with keyword-based auto strategy selection |

### Generation & Routing Agents

| Agent | Port | Enabled | Role |
|---|---|---|---|
| `gateway_agent` | 8000 | yes | Entry point; router service, GLiNER and keywords classify each query (no LLM) and dispatch it directly or to the planned search (see [Multi-Agent Orchestration](#multi-agent-orchestration)) |
| `search_plan_agent` | 8000 | yes | Plans the further searches a planned request needs from what its first search found; found by its `search_planning` capability, never a route or a plan step |
| `cited_answer_agent` | 8000 | yes | Writes a planned request's answer from the hits, each sentence citing the hits it rests on; found by its `cited_answer` capability, never a route or a plan step |
| `summarizer_agent` | 8004 | yes | Turns search results into structured summaries (brief/comprehensive/bullet_points) with a thinking phase and VLM visual analysis |
| `detailed_report_agent` | 8005 | yes | Generates comprehensive reports (executive summary, findings, technical + visual analysis, recommendations) with optional RLM synthesis |
| `profile_selection_agent` | 8000 | yes | DSPy-driven selection of the optimal backend search profile from the available candidates, with a heuristic fallback |
| `query_enhancement_agent` | 8000 | yes | Expands/rewrites queries with synonyms, context, and RRF variants via its own `QueryEnhancementModule` (`dspy.ChainOfThought`); folds in upstream entity/relationship context |
| `entity_extraction_agent` | 8000 | yes | Tiered NER: DSPy primary path; GLiNER + SpaCy fallback |

### Research & Coding Agents

| Agent | Port | Enabled | Role |
|---|---|---|---|
| `deep_research_agent` | 8009 | yes | Multi-step decompose → parallel search → evaluate → (iterate) → synthesize loop producing a cited report; a failed sub-question search fails the run |
| `coding_agent` | 8010 | yes | Iterative search → plan → generate → execute → evaluate loop; runs generated code in an OpenShell sandbox and hard-fails rather than run unsandboxed |

### Knowledge-Graph & Reasoning Agents

| Agent | Port | Enabled | Role |
|---|---|---|---|
| `citation_tracing_agent` | 8019 | no | Walks a memory's provenance chain to its primary sources (read-only, no LLM) |
| `contradiction_reconciliation_agent` | 8020 | no | Resolves conflict sets via a knowledge schema's contradiction policy (`latest_wins` / `trust_ranked` / `preserve_both`) |
| `multi_document_synthesis_agent` | 8021 | no | Synthesizes an answer across N documents while preserving the citation graph; DSPy `ChainOfThought` or RLM depending on context size |
| `kg_traversal_agent` | 8022 | no | BFS-walks `kg_node`/`kg_edge` memories from a seed entity into a node+edge graph view |
| `temporal_reasoning_agent` | 8025 | no | Compares a subject's knowledge across explicit time windows using provenance timestamps |
| `knowledge_summarization_agent` | 8026 | no | Distills a knowledge subgraph into a citation-aware summary, with admin-gated promotion to the org trunk |
| `audit_explanation_agent` | 8027 | **yes** | Explains why an answer memory was produced: derivation chain, per-source trust, active contradictions |

### Multi-Tenant & Federation Agents

| Agent | Port | Enabled | Role |
|---|---|---|---|
| `cross_tenant_comparison_agent` | 8023 | no | Compares per-tenant views of one subject across all tenants in an org via the federation read path (role- and org-scoped ACL checks) |
| `federated_query_agent` | 8024 | no | Answers a free-text query by aggregating federated reads across tenants in the same org, with an optional RLM summarizer |

The 17 agents in Search & Analysis, Generation & Routing, and Research & Coding are reachable through the request-routing system described above — via the route the registry names for `GatewayAgent` (`AgentRegistry.agent_serving`), direct `AgentDispatcher.dispatch()` calls, as a step the router names on a planned request, or, for `search_plan_agent` and `cited_answer_agent`, as the planner and the writer the registry names for a planned request (`AgentRegistry.agent_declaring`). The remaining 9 (Knowledge-Graph & Reasoning, Multi-Tenant & Federation) sit outside that dispatch path entirely: they're invoked directly via dedicated REST routes under `/admin/tenants/{tenant_id}/knowledge/*` (`libs/runtime/cogniverse_runtime/routers/knowledge.py`), and all but `audit_explanation_agent` are `enabled: false` in `configs/config.json`.

---

## Cross-Modal Fusion

A planned request fuses the hits of every search it ran into one list
(`agent_dispatcher.fuse_hits`). Searches whose hits carry a similarity on the
same scale are one ranking; every other search is a ranking of its own. An
item scores `1 / (PLANNED_FUSION_K + rank)` in each ranking it is in, an item
returned twice appears once with every text it was found at under `passages`,
and each hit is tagged with its `source`.

### Cross-Modal Optimization

`FusionBenefitModel` (`libs/agents/cogniverse_agents/routing/xgboost_meta_models.py`) is an XGBoost regressor that can be trained to predict the benefit of multi-modal fusion from five features: primary/secondary modality confidence, modality agreement, query ambiguity score, and historical fusion success rate (each has a static fallback default when missing — no exponential-moving-average tracking code exists for the success-rate feature). It persists via `ArtifactManager.save_blob`/`load_blob` and has a `_fallback_benefit` heuristic for use before training. It is not called from `_select_fusion_strategy` or anywhere else in the live orchestration path — it is exercised only by its own unit and storage-migration-roundtrip tests, and there is no `>= 0.5` (or any other) threshold gate wired into request-time fusion.

---

## Context-Aware Routing

Follow-up queries carry anaphoric references ("that", "those", "the first one") that only resolve against the prior turn. `AgentDispatcher` rewrites such a query with `_rewrite_query_with_history`, which runs `ConversationalQueryRewriteModule` (a `dspy.Module` in `cogniverse_agents/search_agent.py`) over the caller-supplied `conversation_history`, before the query reaches search, image, audio or document search, deep research, or the orchestrator. The orchestrator's planner also reads the history, but the agents it runs receive only the rewritten query.

- `needs_history_rewrite` (`cogniverse_agents/search_agent.py`) decides whether a query can lean on an earlier turn. An ASCII query of more than three words that holds none of `FOLLOW_UP_REFERENCE_WORDS` (pronouns, positions such as "first", "more", comparatives, refinements such as "only") and opens on none of `FOLLOW_UP_OPENINGS` ("and", "what about", ...) is standalone and runs as asked with no LM call; every other query is rewritten
- The rewriter reads the last five turns of the history, each cut to 200 characters. The history is the request's `conversation_history`, or, for a request carrying a `context_id` and no history, the turns the runtime stored for that context
- The module first decides, from the query alone (`HistoryReferenceSignature`), `refers_to_history`: `self_contained` or `refers_back` (`Literal`). A query refers back only through a pronoun or demonstrative that points outside the query, a selector over earlier results ("the first one"), a comparison or continuation relative to them ("more", "longer"), or an ellipsis starting with "and" / "what about". A self-contained query, however short, runs exactly as asked, and its history never reaches an LM call. Only a `refers_back` decision runs the rewrite (`ConversationalQueryRewriteSignature`) against the history: references to earlier results become the subject the user searched for, and a selector of one result becomes its filename. A `refers_back` decision with no rewritten query raises
- Whenever a `conversation_history` is supplied, search and gateway responses carry both `original_query` and `rewritten_query`, equal when nothing needed resolving
- When the rewrite's LM call fails, the request fails; the unresolved query is never run
- If no `conversation_history` is supplied, the query is passed through unchanged

---

## LLM-Level Semantic Routing

Everything above routes a *query* to an *agent*. A separate, lower layer routes each *LLM call* an agent makes to a *model*: an opt-in [semantic router](https://github.com/vllm-project/semantic-router) sits in front of the configured LLM backend (`libs/foundation/cogniverse_foundation/config/semantic_router.py`, deployed via `charts/cogniverse/templates/semantic-router.yaml`).

When `SemanticRouterConfig.enabled` is set, `apply_semantic_routing` rewrites an agent's `LLMEndpointConfig` to target the router instead of the model backend directly, attaching two headers per request: the tenant id and the tenant's stored tier (`resolve_tenant_tier`, `default` when it has none). The router picks the concrete model and reasoning mode from the tier and the router entry the call names; it does not read the request content. This is wired into `agent_dispatcher.py` and the DynamicDSPyMixin used by agents; when routing is disabled, the direct-to-backend path is unchanged.

---

## Key Techniques Summary

| Technique | Category | Role in System |
|---|---|---|
| **GLiNER** | Zero-shot NER | Entity extraction across 15 custom types without training data |
| **DSPy 3.0 Signatures** | Prompt optimization | 7 typed signatures that are automatically optimizable |
| **ChainOfThought** | Reasoning | Step-by-step reasoning for routing decisions |
| **DSPy Optimizer (BootstrapFewShot)** | Offline prompt optimization | Recompiles per-agent DSPy modules (query enhancement, profile selection, entity extraction) from traced span outcomes via Argo batch jobs; the only teleprompter actually instantiated in the codebase today |
| **Topological Sort** | Graph algorithms | Dependency-aware task scheduling for multi-agent workflows |
| **A2A Protocol** | Agent communication | Structured inter-agent messaging |
| **Cross-Modal Fusion** | Information fusion | 5 selectable strategies; 2 (Score-Based, Hierarchical) have dedicated fusion logic today, the rest fall back to concatenation |
| **FusionBenefitModel** | Learned optimization | Trainable XGBoost regressor for predicting fusion benefit; not called by live fusion-strategy selection |
| **Adaptive Thresholds** | Self-tuning | The gateway's `fast_path_confidence_threshold` is recalibrated offline from real classification accuracy (`run_gateway_thresholds_optimization`); the DSPy `AdaptiveThresholdSignature` is a separate library signature no live path calls |
| **Conversational Query Rewrite** | Session intelligence | DSPy-based anaphora resolution using per-request conversation history |
