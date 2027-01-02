# Routing Module Study Guide

**Package:** `cogniverse_agents` (Implementation Layer)
**Location:** `libs/agents/cogniverse_agents/`

---

## Table of Contents
1. [Module Overview](#module-overview)
2. [Architecture](#architecture)
3. [Core Components](#core-components)
4. [Routing Strategies](#routing-strategies)
5. [Optimization Systems](#optimization-systems)
6. [Data Flow](#data-flow)
7. [Usage Examples](#usage-examples)
8. [Production Considerations](#production-considerations)
9. [Testing](#testing)

---

## Module Overview

### Purpose
The Routing Module provides intelligent query routing via A2A agents: `GatewayAgent` for fast rule-based/GLiNER classification, `SearchPlanAgent` for the further searches of a complex query, `QueryEnhancementAgent` for query enrichment, `ProfileSelectionAgent` for backend-profile selection, and supporting infrastructure in `routing/` for offline optimization, annotation, and relationship extraction.

### Key Features
- **Gateway Classification**: `GatewayAgent` uses the router service, with GLiNER zero-shot NER (and a deterministic keyword fallback) when the router does not decide, to classify modality, generation type, and simple-vs-complex — **no LLM call**, targeting <100ms
- **Planned Search**: Complex queries are searched as typed, then `SearchPlanAgent` plans further searches from what that found
- **Query Enhancement**: `QueryEnhancementAgent` enriches queries via a DSPy `ChainOfThought` module with a heuristic fallback
- **Entity Extraction**: `EntityExtractionAgent` uses DSPy first, with GLiNER + SpaCy fallback
- **Profile Selection**: `ProfileSelectionAgent` uses DSPy reasoning (with a keyword fallback) to pick the best backend search profile; `ProfilePerformanceOptimizer` learns profile choice from Phoenix evaluation data via XGBoost
- **Offline Optimization**: An annotation-driven feedback loop (`AnnotationAgent`, `LLMAutoAnnotator`, `OrchestrationEvaluator`) plus XGBoost meta-models feed a batch optimization CLI that recompiles DSPy modules (`BootstrapFewShot`) and gateway thresholds as tenant artifacts

### Package Structure
```text
libs/agents/cogniverse_agents/
├── gateway_agent.py                       # GLiNER + keyword-fallback classification (<100ms, no LLM)
├── query_enhancement_agent.py             # Query enhancement A2A agent (DSPy ChainOfThought + fallback)
├── profile_selection_agent.py             # Per-query backend profile classifier (DSPy + heuristic fallback)
├── routing/
│   ├── __init__.py
│   ├── annotation_agent.py                # AnnotationAgent (identifies routing spans needing human review)
│   ├── annotation_queue.py                # AnnotationQueue (Redis-backed pending/assigned/completed queue)
│   ├── annotation_storage.py              # AnnotationStorage (persists per-agent-type annotations; RoutingAnnotationStorage alias)
│   ├── config.py                          # AutomationRulesConfig + annotation/optimization threshold schemas
│   ├── llm_auto_annotator.py              # LLMAutoAnnotator (LLM-based auto-labeling of routing spans)
│   ├── orchestration_annotation_storage.py # OrchestrationAnnotationStorage (persists orchestration-workflow annotations)
│   ├── orchestration_evaluator.py         # OrchestrationEvaluator (extracts WorkflowExecution from telemetry spans)
│   ├── profile_performance_optimizer.py   # ProfilePerformanceOptimizer (XGBoost profile-choice learner)
│   ├── relationship_extraction_tools.py   # GLiNERRelationshipExtractor, SpaCyDependencyAnalyzer, RelationshipExtractorTool
│   └── xgboost_meta_models.py             # TrainingDecisionModel, TrainingStrategyModel, FusionBenefitModel
```

`RoutingConfigUnified` — the tenant routing config dataclass referenced throughout this guide — lives in
**`libs/foundation/cogniverse_foundation/config/unified_config.py`** (Foundation layer), not in `cogniverse_agents`.
`routing/config.py` in this package hosts a *different* schema: `AutomationRulesConfig` and its nested
annotation/optimization/feedback threshold models, consumed by `AnnotationAgent` and the optimization CLI,
and `DegradedSearchConfig` (`degraded_search`), the quality monitor's degraded-search warning.

---

## Architecture

### Gateway Decision Flow

`GatewayAgent` makes no LLM call. The router service picks the query's source when one is bound, else
GLiNER zero-shot NER (or the keyword fallback) does; the router decides the generation type, GLiNER's
generation labels when the router is off or cannot answer, and a rule-based complexity check follows.

```mermaid
flowchart TB
    QueryInput["<span style='color:#000'>Query Input</span>"] --> GLiNER["<span style='color:#000'>Router service and GLiNER, asked concurrently<br/>+ deterministic MODALITY_KEYWORDS fallback<br/>No LLM call</span>"]

    GLiNER --> Classify["<span style='color:#000'>decide_source / decide_form, else _classify_modality / _classify_generation_type<br/>modality: video/image/audio/document/code/wiki/both<br/>generation_type: raw_results/summary/detailed_report</span>"]

    Classify --> IsComplex{"<span style='color:#000'>_is_complex?<br/>modality == both<br/>OR generation_type == detailed_report<br/>OR summary below fast_path_confidence_threshold (0.4)<br/>OR the router judges several steps</span>"}

    IsComplex -->|No: simple| RouteMap["<span style='color:#000'>registry route (modality, generation_type)<br/>e.g. (video, raw_results) → search_agent<br/>(*, summary) → summarizer_agent<br/>(*, detailed_report) → detailed_report_agent</span>"]

    IsComplex -->|Yes| Planned["<span style='color:#000'>Search as typed<br/>then SearchPlanAgent plans further searches<br/>from what it found, run together and fused;<br/>a report is written from the hits</span>"]

    RouteMap --> ExecAgent["<span style='color:#000'>Execution Agent<br/>(search_agent, summarizer_agent, ...)</span>"]

    style QueryInput fill:#90caf9,stroke:#1565c0,color:#000
    style GLiNER fill:#a5d6a7,stroke:#388e3c,color:#000
    style Classify fill:#a5d6a7,stroke:#388e3c,color:#000
    style IsComplex fill:#ffcc80,stroke:#ef6c00,color:#000
    style RouteMap fill:#b0bec5,stroke:#546e7a,color:#000
    style Planned fill:#ce93d8,stroke:#7b1fa2,color:#000
    style ExecAgent fill:#a5d6a7,stroke:#388e3c,color:#000
```

`fast_path_confidence_threshold` defaults to **0.4** on `GatewayDeps` and on
`RoutingConfigUnified`, which the dispatcher seeds into the deps. A query with no modality signal at
all (confidence below the threshold) is always planned, never guessed.

### Annotation-Driven Optimization Loop

There is no reinforcement-learning ("GRPO") loop in this codebase. Routing/orchestration quality improves
through an offline, telemetry-driven annotation pipeline that feeds DSPy recompilation and XGBoost meta-models.

```mermaid
flowchart TB
    Spans["<span style='color:#000'>Telemetry Spans<br/>cogniverse.gateway / cogniverse.routing /<br/>cogniverse.orchestration (Phoenix)</span>"]

    AnnotationAgent["<span style='color:#000'>AnnotationAgent<br/>RoutingEvaluator scores each span<br/>flags low-confidence / ambiguous / failed spans<br/>(HIGH/MEDIUM/LOW priority)</span>"]

    OrchEvaluator["<span style='color:#000'>OrchestrationEvaluator<br/>extracts WorkflowExecution<br/>(pattern, agents, timing, success,<br/>parallel efficiency)</span>"]

    Queue["<span style='color:#000'>AnnotationQueue<br/>pending → assigned → completed</span>"]

    AutoAnnotator["<span style='color:#000'>LLMAutoAnnotator<br/>LLM labels: CORRECT_ROUTING / WRONG_ROUTING /<br/>AMBIGUOUS / INSUFFICIENT_INFO<br/>(or human review via web client)</span>"]

    Storage["<span style='color:#000'>RoutingAnnotationStorage /<br/>OrchestrationAnnotationStorage</span>"]

    Meta["<span style='color:#000'>XGBoost Meta-Models<br/>TrainingDecisionModel.should_train<br/>TrainingStrategyModel.select_strategy<br/>ProfilePerformanceOptimizer (profile choice)</span>"]

    CLI["<span style='color:#000'>optimization_cli.py (batch job)<br/>_create_teleprompter: BootstrapFewShot<br/>scaled by trainset size (4/8 or 8/16 demos)<br/>_compute_gateway_thresholds</span>"]

    Artifact["<span style='color:#000'>ArtifactManager<br/>persists compiled DSPy state +<br/>gateway thresholds per tenant</span>"]

    Loaded["<span style='color:#000'>Loaded at next agent startup<br/>QueryEnhancementAgent._load_artifact<br/>GatewayAgent._load_artifact</span>"]

    Spans --> AnnotationAgent
    Spans --> OrchEvaluator
    AnnotationAgent --> Queue
    Queue --> AutoAnnotator
    AutoAnnotator --> Storage
    OrchEvaluator --> Storage
    Storage --> Meta
    Meta --> CLI
    CLI --> Artifact
    Artifact --> Loaded

    style Spans fill:#90caf9,stroke:#1565c0,color:#000
    style AnnotationAgent fill:#a5d6a7,stroke:#388e3c,color:#000
    style OrchEvaluator fill:#a5d6a7,stroke:#388e3c,color:#000
    style Queue fill:#b0bec5,stroke:#546e7a,color:#000
    style AutoAnnotator fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Storage fill:#b0bec5,stroke:#546e7a,color:#000
    style Meta fill:#ffcc80,stroke:#ef6c00,color:#000
    style CLI fill:#ffcc80,stroke:#ef6c00,color:#000
    style Artifact fill:#81d4fa,stroke:#0288d1,color:#000
    style Loaded fill:#a5d6a7,stroke:#388e3c,color:#000
```

`FusionBenefitModel` (part of the XGBoost meta-models) is implemented and trainable but has **no caller** in the
current codebase outside its own tests — it is not wired into any live fusion decision. Document it as an
available, standalone model, not as an active pipeline stage.

## Core Components

### 1. RoutingConfigUnified (`libs/foundation/cogniverse_foundation/config/unified_config.py`)

**Purpose**: Tenant-scoped routing configuration schema. Lives in the Foundation layer, not `cogniverse_agents`.

**Key Attributes**:
```python
@dataclass
class RoutingConfigUnified:
    # tenant_id is REQUIRED — omitting it raises ValueError via __post_init__
    tenant_id: Optional[str] = None  # runtime-required

    # Routing mode. Only "tiered" is meaningful.
    routing_mode: str = "tiered"

    # fast_path_confidence_threshold IS seeded into GatewayDeps by the dispatcher
    # (default aligned to 0.4 so an untouched tenant is a no-op); the optimization
    # artifact still overrides it when present.
    fast_path_confidence_threshold: float = 0.4

    # GLiNER configuration. gliner_model, gliner_threshold, and gliner_device ARE
    # seeded into GatewayDeps by the dispatcher (_get_or_build_gateway_agent), so
    # the tenant's routing config reaches the live gateway; the optimization
    # artifact loaded afterward still overrides gliner_threshold. gliner_device
    # moves a locally-loaded GLiNER onto the given torch device (ignored for the
    # remote gliner sidecar).
    gliner_model: str = "urchade/gliner_large-v2.1"
    gliner_threshold: float = 0.3
    gliner_device: str = "cpu"
    # Route this tenant's queries with the router when the deployment runs the
    # gliclass inference service: the dispatcher binds the gateway to the
    # tenant's sources, its active gateway_router adapter (else __system__'s)
    # and that adapter's router_thresholds; re-resolved on the gateway's
    # artifact reload. False, no gliclass service or no calibrated adapter:
    # GLiNER decides among the tenant's sources.
    router_enabled: bool = True
    # Rewrite each dispatched search's query with the search agent's
    # optimizer before searching it; False searches it as asked.
    search_query_rewrite: bool = False

    # Optimization settings — consumed by scripts/auto_optimization_trigger.py
    enable_auto_optimization: bool = True
    optimization_interval_seconds: int = 3600
    min_samples_for_optimization: int = 100
    min_unique_queries: int = 3

    # Optional per-optimizer floor overrides. Missing optimizer keys fall back
    # to the global 100/3 defaults; query_enhancement keeps the global floor.
    optimizer_floors: Dict[str, Dict[str, int]] = field(default_factory=dict)
    # Tenant overrides of the promotion gate (docs/modules/optimization.md);
    # None takes the deployment's automation_rules.optimization_triggers value.
    optimization_gap_share: Optional[float] = None          # (0, 1]
    optimization_skip_above_score: Optional[float] = None   # (0, 1]

    metadata: Dict[str, Any] = field(default_factory=dict)
```

**Key Methods**:
```python
@classmethod
def from_dict(cls, data: dict) -> "RoutingConfigUnified":
    """Create config from a dictionary. Raises if tenant_id is absent."""

def to_dict(self) -> dict:
    """Serialize config to dictionary"""
```

**Usage**:
```python
from cogniverse_foundation.config.unified_config import RoutingConfigUnified

# tenant_id is REQUIRED — a no-arg RoutingConfigUnified() raises ValueError
config = RoutingConfigUnified(tenant_id="acme:production")

# Or load from a dictionary
data = {"tenant_id": "acme:production", "gliner_threshold": 0.4}
config = RoutingConfigUnified.from_dict(data)  # data must include "tenant_id"

# Serialize back to a dictionary
config_dict = config.to_dict()
```

---

### 2. GatewayAgent (`gateway_agent.py`)

**Purpose**: Entry-point A2A agent that classifies queries as simple or complex — no LLM call, GLiNER-only
(with a deterministic keyword fallback).

**Key Features**:

- GLiNER zero-shot entity detection (`gliner_large-v2.1`, sidecar URL or in-process) plus `MODALITY_KEYWORDS`
  deterministic fallback when GLiNER misses or is unavailable
- Rule-based modality (`_classify_modality`) and generation-type (`_classify_generation_type`) classification of GLiNER's entities, used when the router does not decide
- Direct dispatch for simple queries to the registered agent that serves `(modality, generation_type)` for the tenant (see **Simple routes** below)
- Sources: a tenant's sources are the types of its servable profiles, in `ROUTER_SOURCES` order
  (`video`, `image`, `audio`, `document`, `code`, `wiki`), from `served_sources(config_manager,
  tenant_id)` (`sources_of_profiles(profiles)` over profiles already read); the router labels and
  the search planner both read them. The shipped configuration declares one
  retrieval agent per source: `search_agent`,
  `image_search_agent`, `audio_analysis_agent`, `document_agent`, `code_search_agent` and
  `wiki_search_agent`; the last two run the search agent's search on the tenant's default `code` and
  `wiki` profile
- Router: the agent holds a `RouterBinding` (`set_router`: the GLiClass router client, the tenant's
  sources with their `ROUTER_CRITERIA` text, the source adapter `(id, uri)`, the `bind`/`top2_floor`
  thresholds calibrated with it, and the steps and wants adapters `(id, uri)`). `_ask_router` sends the router one
  request per query carrying the source question (when the router chooses the tenant's source), the
  steps question and the wants question, each under its own adapter, the form question of the base model and, for a tenant with step agents, which of them the query asks for, under the step adapter when one serves the tenant ([Agents](./agents.md)). The router decides the source (`decide_source`): a top probability at
  or above `bind` binds that source (`bound`); otherwise the top source is
  routed (`top2` when the second probability reaches `top2_floor`, else `unsure`) and the router's
  next-ranked source other than the wiki is searched beside it, and the documents are searched beside code whether or not it is bound (`sources_searched_beside`). A tenant with one source routes there without the source question (`single_source`), and so does a request that fixed its source (`fixed`, [Runtime → fixed route](./runtime.md#reply-progress-and-the-answer-setting)). With the
  router off or no calibrated source adapter (`router_off`), or the router unable to answer
  (`router_unavailable`, or `adapter_unavailable` on the service's 424 for either question's adapter), GLiNER and `MODALITY_KEYWORDS` decide among the tenant's
  sources; with no signal it is the tenant's first source at zero confidence, searched with the
  tenant's next source (`next_source`) beside it
- Steps: in the same request the gateway asks whether one search answers the query or it needs several
  steps (`STEPS_INSTRUCTION`, `STEPS_CRITERIA` in `router_vocabulary.py`), under `__system__`'s active
  `gateway_steps` adapter, or the router's base model when none is active. `steps_decision` is `several`
  when that label has the higher probability, else `one`; `router_off` when the tenant turned the router
  off or the deployment runs no gliclass service, and `router_unavailable` or `adapter_unavailable` when
  the call fails. Of these only `several` makes a query complex; a tenant with one source is asked too
- Complex: a query the router judges to need several steps, one that names several media, a detailed report, or a summary below `fast_path_confidence_threshold` is routed to the tenant's planner (`routed_to`: the registered agent that plans its searches, `search_plan_agent` as shipped) when the tenant's fast path is on: the dispatcher searches it as typed in its routed source (the fast path's own search, with the sources searched beside it), or in every source it names when it names several, then `SearchPlanAgent` reads what that found, the tenant's sources with `ROUTER_CRITERIA`, and the outcomes it remembered for similar requests, and in one LM call under `StructuredJSONAdapter` answers `wants` (`list` or `written`) and up to `MAX_PLANNED_SEARCHES` further searches, each a query and a source. The dispatcher runs those searches together, each as written, and fuses them with the first search and the source paired with it (`fuse_hits`) under `results`: by similarity to the query where their hits carry one on the same scale (one embedding model, measured by one rank feature), by reciprocal rank otherwise. When `wants` is `written`, the wiki's hits beside the first search are fused in too and only hits an answer may cite are ranked (`fuse_hits(..., citable_only=True)`), so `results` holds up to `WIKI_BESIDE_TOP_K` more hits, every one read by the writer. An item several searches returned appears once, as first met; when they found it at different text (two windows of one document), the hit carries each under `passages`. The reply's `plan` is `{status: planned, wants, searches: [{query, source, results_count | degraded}], refused}` (`refused`: searches in a source the tenant does not serve), or `{status: unavailable, reason}` with the first search's reply unchanged when the planner fails, answers outside its schema or overruns `SEARCH_PLAN_BUDGET_S`. Each plan is recorded on a `cogniverse.search_plan` span and its outcome in the agent's memory. When `wants` is `written`, `CitedAnswerAgent` writes the answer from the fused hits it may cite (`citable_hits`: every hit but the wiki index and a wiki page whose `origin` is not `saved`) in one LM call under `StructuredJSONAdapter`: sentences that each cite those hits by number, and `missing`, the part of the request the hits leave unanswered. The writer reads the first `ANSWER_ITEM_TEXT_CHARS` characters of each hit's text, or of each of its `passages`. A sentence that cites nothing, or a number outside the hits given, fails the answer (`UncitedAnswerError`). The reply's `written` is `{status: written, text, sentences: [{text, cites}], sources: [{n, source, id, title}], missing}`, `{status: unanswered, missing}` when the hits answer no part of the request or none of them may be cited, `{status: not_found}` when there are no hits (the writer is not called), or `{status: unavailable, reason}` with the hits unchanged when the writer fails, is uncited or overruns `CITED_ANSWER_BUDGET_S`. A non-empty `missing` gets one more plan, which reads it, one more set of searches and one more answer; an answer still missing a piece after that names it. A written reply's `answer` is the text, `Sources:` and each cited hit as `[n] [source] title`. Each reply the writer gives is recorded on a `cogniverse.cited_answer` span with its items and its `check`: `accepted`, or why the citation check rejected it. The quality monitor scores the writer on the accepted share, and a triggered optimization run gives it worked examples from those recorded answers. A detailed report asked for is then written by `detailed_report_agent` from those hits: its report is under `result`, its reply under `downstream_result`, the hits under `results`. With no hits there is no report and `written` is `{status: not_found}`; when the report fails, `written` is `{status: unavailable, reason}`, the hits stand and the request is recorded as degraded (`detailed_report_unavailable`). A summary asked for without the router judging several steps always gets a written answer unless the request's `answer` is `never`.
- Reply form: in the same request the gateway asks whether the query asks for a written report or a summary of what is found (`FORM_INSTRUCTION`, `FORM_CRITERIA`), of the router's base model; `form_decision` is `report` when that label's probability reaches `FORM_FLOOR` (0.5), else `summary` when its does, else `neither`, and the failure names of `steps_decision` otherwise. A request that fixed its form is not asked the question: `form_decision` is `fixed` and `generation_type` is the fixed form at 1.0. The form sets `generation_type`: `report` is `detailed_report` and `summary` is `summary`, each with its label's probability as the generation confidence, and `neither` is `raw_results` at 1.0. With the router off or unable to answer, GLiNER's generation labels (`GENERATION_LABELS`, `_classify_generation_type`) set it.
- Answer first: a one-search query that asks a question gets a written answer with no plan. In the same request the gateway asks whether the query is a question to answer or a description of items to find (`WANTS_INSTRUCTION`, `WANTS_CRITERIA`), under `__system__`'s active `gateway_wants` adapter, or the router's base model when none is active; `wants_decision` is `answer` when that label has the higher probability, else `items`, and the failure names of `steps_decision` otherwise. For `answer` on a query routed to its source's retrieval agent, the dispatcher fuses the routed search with the wiki's hits beside it under `results` and `CitedAnswerAgent` writes `written` from them. `SearchPlanAgent` plans further searches only for what that answer reports `missing`, or for the whole request when the search found nothing an answer may cite (one round, as in the several-steps lane), and `plan` is in the reply only then. A writer or planner failure leaves the hits, or the first answer, standing. The request's `answer` setting (`auto`, `always`, `never`) overrides whether an answer is written, and a streamed request shows the hits, then each checked sentence, and the program of a coding step line by line, while it is made ([Reply progress](./runtime.md#reply-progress-and-the-answer-setting)).
- Returns `GatewayOutput` with `complexity`, `modality`, `generation_type`, `routed_to`, `confidence`, `fast_path_confidence_threshold`, `gliner_threshold`, `entity_extraction_failed` (True on a GLiNER outage), `router_decision` (None when the tenant serves no source), `router_probabilities`, `steps_decision`, `steps_several_probability`, `wants_decision`, `wants_answer_probability`, `form_decision`, `form_report_probability`, `form_summary_probability`, `step_decision`, `step_agent` and `step_agent_probability`; the `cogniverse.routing` span output adds `router_decision`, `router_adapter_id`, `router_probabilities`, `steps_decision`, `steps_adapter_id`, `steps_several_probability`, `wants_decision`, `wants_adapter_id`, `wants_answer_probability`, `form_decision`, `form_report_probability`, `form_summary_probability`, `step_decision`, `step_agent` and `step_agent_probability`
- No circuit breaker in this class — GLiNER failures are handled by falling through to the keyword classifier,
  not by a circuit-breaker/retry wrapper

**Key Method**:
```python
async def _process_impl(self, input: GatewayInput) -> GatewayOutput:
    """
    Classify query complexity and target agent

    Process:
    1. Extract entities with GLiNER (or keyword fallback)
    2. Decide the modality with the router when one is bound, else from
       entity/keyword labels; classify generation_type from the entities
    3. Determine complexity via _is_complex() (a source the router did not bind is not
       complex for its probability alone)
    4. Return routing decision with target agent name (the registry's route, or
       the tenant's planner for a query searched first and then planned)
    """
```

**Complexity Classification Logic** (`_is_complex`, actual code):
```python
# Query classified as complex when ANY holds:
# 1. Combined confidence < GatewayDeps.fast_path_confidence_threshold (default: 0.4)
#    — i.e. neither GLiNER nor the keyword fallback could classify the query
# 2. modality == "both" (entities/keywords span more than one modality)
# 3. generation_type == "detailed_report" (always needs search -> analysis -> report)
# 4. steps_decision == "several" (the router judged the query to need several steps)
# 5. step_agent is set (the router named an agent to take a step)
```

**Performance**:

- No LLM call — GLiNER (or keyword fallback) and one router request answering two questions
- `fast_path_confidence_threshold`: 0.4 (on `GatewayDeps`, configurable)
- Simple queries route directly to the agent the registry names for the route; complex queries are searched first, then planned by the tenant's planner (`search_plan_agent` as shipped)

**Simple routes** (`(modality, generation_type) -> agent name`). A registered agent serves a route
when its registration declares the source among its `modalities` (the router's sources,
`ROUTER_SOURCES`) and the capability of the form of reply (`CAPABILITY_OF_FORM` in
`router_vocabulary.py`: `raw_results` → `retrieval`, `summary` → `summarization`,
`detailed_report` → `detailed_report`), and the configuration does not disable it
(`agents.<name>.enabled`). `AgentRegistry.agent_serving(source, form, preferred=, disabled=)`
names the one a route goes to:

1. the agent the tenant's routing configuration names for the route
   (`RoutingConfigUnified.route_agents`, keyed `<source>:<form>`, e.g.
   `{"document:raw_results": "notes_agent"}`), when that agent serves it;
2. otherwise the agent registered under a configured agent's name (the first by name when
   several are);
3. otherwise the first by name of the agents that serve it.

No agent serving the route raises `NoAgentServesRouteError`, which names the source and the
form. A named agent that does not serve the route falls back by rules 2 and 3, is logged, and is
recorded on the request as the degradation `route_agent_unavailable`.

A caller that holds the results a summary or a report is written from reads the same choice
over HTTP: `GET /agents/route` ([Runtime](runtime.md)).

A complex query is labelled with the agent that plans it: `routed_to` is the planner the registry
resolves for the tenant (`GatewayAgent._planned_by` ← `AgentDispatcher._planner_name`; **The
planner and the answer writer** below), or, when no planner is registered, the agent of its first
search, beside the degradation `search_plan_unavailable`. `complexity` (`simple` or `complex`) is
the field that says a request is planned; the dispatcher branches on it, and nothing reads the
planner's name to tell.

The dispatcher resolves a tenant's routes per request (`AgentDispatcher._tenant_routes` →
`TenantRoutes.agent`): the gateway's `routed_to` (`GatewayAgent.set_routes`), each search beside
the routed source, each planned search and the planned path's detailed report all go to the agent
it names. A route whose agent left the registry between the decision and the call is resolved
again.

A tenant's route agents are a field of its routing config section, read and saved over HTTP
([runtime.md](runtime.md), **Configuration**):

```bash
# value.route_agents and the version to save over
curl "http://localhost:8000/admin/config/sections/routing?tenant_id=acme:prod"

curl -X PUT http://localhost:8000/admin/config/sections/routing \
  -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme:prod", "version": 3,
       "value": {"route_agents": {"document:raw_results": "notes_agent"}}}'
```

The save replaces the whole mapping (`{}` names no agent) and leaves the section's other fields
as stored. It answers with the section at its next version once every worker has dropped the
routing config it held, so the tenant's next request anywhere takes the route. A changed mapping
is checked (`route_agents_problems`): each key is a route (`ROUTE_KEYS`: a source of
`ROUTER_SOURCES`, `:`, a form of `REPLY_FORMS`) and each value names an agent; otherwise the
save is refused whole with 422 `config_value_invalid`, `errors` naming each key. A name no
registered agent carries is stored: its route falls back at request time
(`route_agent_unavailable`). A save over a version another write replaced answers 409; a config
store that does not answer, 503 `config_store_unavailable`, and nothing is stored.

The shipped configuration declares one agent per route:

| Modality | raw_results | summary | detailed_report |
|---|---|---|---|
| video | `search_agent` | `summarizer_agent` | `detailed_report_agent` |
| image | `image_search_agent` | `summarizer_agent` | `detailed_report_agent` |
| audio | `audio_analysis_agent` | `summarizer_agent` | `detailed_report_agent` |
| document | `document_agent` | `summarizer_agent` | `detailed_report_agent` |
| code | `code_search_agent` | `summarizer_agent` | `detailed_report_agent` |
| wiki | `wiki_search_agent` | `summarizer_agent` | `detailed_report_agent` |

**The planner and the answer writer.** `search_plan_agent` and `cited_answer_agent` are
registered agents (`agents.search_plan_agent`, `agents.cited_answer_agent`; `GET /agents/` lists
them). Each declares the one capability a planned request finds it by, `search_planning`
(`SEARCH_PLAN_CAPABILITY`) and `cited_answer` (`CITED_ANSWER_CAPABILITY`), and no modality, so
neither serves a route. Per request the dispatcher asks the registry for each
(`TenantRoutes.declaring` → `AgentRegistry.agent_declaring`). An agent can be chosen when it
declares the capability, the configuration does not disable it (`agents.<name>.enabled`), and
either this runtime runs it with `SearchPlanAgent` or `CitedAnswerAgent`
(`ConfigLoader.AGENT_CLASSES`) or another process serves it (`POST /agents/register` at an
address other than the runtime's own). Of those:

1. the agent the tenant's routing configuration names for the capability
   (`RoutingConfigUnified.capability_agents`, e.g. `{"search_planning": "notes_planner"}`);
2. otherwise the agent registered under a configured agent's name (the first by name when
   several are);
3. otherwise the first by name.

A named agent that cannot be chosen falls back by rules 2 and 3, is logged, and is recorded on
the request as the degradation `capability_agent_unavailable`. `capability_agents` is a field of
the routing config section beside `route_agents`, saved the same way:

```bash
curl -X PUT http://localhost:8000/admin/config/sections/routing \
  -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme:prod", "version": 3,
       "value": {"capability_agents": {"search_planning": "notes_planner",
                                       "cited_answer": "notes_writer"}}}'
```

A changed mapping is checked (`capability_agents_problems`): each key is `search_planning` or
`cited_answer` and each value names an agent; otherwise the save is refused whole with 422
`config_value_invalid`.

An agent this runtime runs is built once per tenant under its registered name, the name its
artefact overlay is read for and its step in the workflow record. A tenant's learned plans are
its own, whichever agent plans: the dispatcher reads how similar requests went and records each
finished plan in the memory namespace `search_plan_agent`, and sends what it read to the planner.

**A planner or a writer another process serves** is sent one task per plan or answer through the
registered-agent call (`RegisteredAgentCalls.call`: `POST {url}{process_endpoint}`, the pooled
client, the `registered_agents` egress policy, trace headers). The call ends at the agent's
registered `timeout` or the step's budget (`SEARCH_PLAN_BUDGET_S`, `CITED_ANSWER_BUDGET_S`),
whichever is shorter.

The planner's task and reply (`registered_plan_agents.plan_task`, `PlanReply`):

```json
{"agent_name": "notes_planner",
 "query": "which port does the web server listen on",
 "context": {
   "tenant_id": "acme:prod",
   "found": [{"source": "document", "title": "port document",
              "text": "The server listens on port 8090.", "passages": []}],
   "sources": ["video", "document", "code"],
   "searched": [["document", "which port does the web server listen on"]],
   "past_outcomes": "",
   "missing": "",
   "budget_s": 30.0}}
```

```json
{"wants": "written",
 "searches": [{"query": "serve port", "source": "code"}]}
```

`found` holds the items found so far, `sources` the sources the plan may name, `searched` each
`[source, query]` already run, `past_outcomes` how similar requests of the tenant went (the outcomes its memory holds at least
`PAST_OUTCOME_MIN_CLOSENESS`, 0.58, close to the request, then the learned plans nearest it) and
`missing` what an answer written from the items lacked. `wants` is `list` or `written`; each
search names a router source. The runtime keeps and refuses the searches as it does its own
planner's (`planned_output` → `kept_searches`: at most `MAX_PLANNED_SEARCHES`, none in a source
the tenant does not serve, none already run).

The writer's task and reply (`registered_plan_agents.answer_task`, `AnswerReply`):

```json
{"agent_name": "notes_writer",
 "query": "which port does the web server listen on",
 "context": {
   "tenant_id": "acme:prod",
   "items": [{"source": "document", "title": "port document",
              "text": "The server listens on port 8090.", "passages": []}],
   "budget_s": 30.0,
   "answer_so_far": [],
   "lacking": ""}}
```

```json
{"sentences": [{"text": "The notes give port 8090.", "cites": [1]}],
 "missing": ""}
```

`cites` number the items from 1 in the order sent; `missing` (default `""`) is the part of the
request the items do not answer. The reply passes the citation check the runtime's own writer's
answer passes (`checked_answer` → `checked_reply`) or the answer is not used. Its sentences are
shown as `answer_sentence` events once the reply arrives and has passed, in order, so the events
of a request and their shapes are those of an answer written here; nothing is withdrawn.

After further searches for what an answer lacks, the writer is sent that answer and only the
items found since. `answer_so_far` (default `[]`) holds its sentences and `lacking` (default
`""`) what they do not answer:

```json
{"agent_name": "notes_writer",
 "query": "which port does the web server listen on",
 "context": {
   "tenant_id": "acme:prod",
   "items": [{"source": "code", "title": "serve code",
              "text": "def serve(port=8090): ...", "passages": []}],
   "budget_s": 30.0,
   "answer_so_far": ["The notes give port 8090."],
   "lacking": "the port the code binds"}}
```

```json
{"so_far": "stands",
 "sentences": [{"text": "The code binds it too.", "cites": [1]}],
 "missing": ""}
```

A task with a non-empty `answer_so_far` asks only for the sentences `items` add; the runtime
keeps the sentences so far and numbers every citation against the reply's hits. `so_far`
(default `stands`) is `contradicted` when an item states the opposite of the answer so far: the
reply's sentences are then not used and the writer is sent a task for the whole answer, with
every hit and an empty `answer_so_far`.

Both record the span the runtime's own agent records (`cogniverse.search_plan`,
`cogniverse.cited_answer`, or `cogniverse.answer_addition` for sentences added to an answer, followed by a `cogniverse.cited_answer` span for the answer those sentences were added to). A reply with keys beyond these is accepted; one outside the schema,
an address the egress policy does not list, an error status, a reply that is not a JSON object
or none in time degrades the request as a failed plan or answer does, with a reason naming the
agent and its address:

| Failure | `reason` |
|---|---|
| Not on the egress policy | `notes_planner at host:port: egress to host:port is not allowed by configs/agent_policies/registered_agents.yaml` |
| Nothing listens | `notes_planner at host:port: ConnectError: ...` |
| Error status | `notes_planner at host:port: HTTP 500` |
| No reply in time | `notes_planner at host:port: no reply within 30 s` |
| Outside the schema | `notes_planner at host:port: the plan is outside its schema: wants: Field required` |
| An uncited answer | `the answer was not cited: a sentence cites no item: '...'` |

| Missing | Reply | Recorded as |
|---|---|---|
| No planner (disabled or not registered) | The hits of the first search; `plan` is `{status: "unavailable", reason: NO_PLANNER_REASON}`; an answer-first request keeps its first answer | `search_plan_unavailable` |
| No answer writer | The hits; `written` is `{status: "unavailable", reason: NO_WRITER_REASON}` | `written_answer_unavailable` |
| The planner gives no usable plan | As with no planner, `reason` saying why | `search_plan_unavailable` |
| The writer gives no usable answer | As with no writer, `reason` saying why | `written_answer_unavailable` |

Neither is offered to the router as a step agent (`PLANNED_SEARCH_CAPABILITIES`), wherever an
agent declaring one of the two capabilities is served. Dispatched by name
(`POST /agents/search_plan_agent/process`), each runs through its class with its typed input
filled from the request `context`: `sources` for the planner, `items` for the writer. A
context without it is refused with 400 and the input's validation error.

**Simple-path reply** (`AgentDispatcher._execute_gateway_task`): the routed agent's reply is the
gateway's reply (`agent` is `gateway_agent`), with that reply again under `downstream_result` and the
triage under `gateway`. A query routed to a search source is also searched in the
sources beside it that the tenant serves (`served_sources`): the paired sources, which are the
router's next-ranked source when the router did not bind the routed one and the documents when the
routed one is code, then the wiki unless it is the routed one. A query the router bound to the wiki is searched in the wiki alone. Which schemas the tenant has deployed comes from the
dispatcher's `DeployedSchemaNames.names` (core module): the read starts beside the routing
decision, the reply and a search plan made later are answered from it, and a schema another
process deploys or deletes is seen within `DEPLOYED_SCHEMAS_MAX_STALENESS_S` (30 s). A registry
that cannot be read fails the request with `RegistryStorageError`.

- A `raw_results` query runs the searches beside the routed one at the same time as it, each held to
  the tenant's grounding search budget (`answer_grounding_search_timeout_seconds`). A routed search
  that fails raises once the searches beside it are cancelled. A search beside it that fails or
  overruns the budget leaves `{"degraded": "<source> search failed: <Type>: <message>"}` or
  `{"degraded": "<source> search timed out after <budget> s"}`, logged as a warning, and the routed
  hits unchanged.
  - Each paired source's reply is an entry of the `searched_with` list, `{"source": "<source>", ...its reply}`, and
    its hits are merged into the reply's (`fuse_hits`): searches whose hits carry a `similarity` to the
    query on the same scale (one embedding model, measured by one rank feature) are one ranking, the
    most similar hit first, equal ones in the order searched. On the shipped profiles documents, code
    and the wiki are one scale and video and photos another. Any other search (audio, photos on a
    ColPali profile, a schema whose ranking reports no similarity) is a ranking of its own, and
    rankings take turns (routed 1, paired 1, routed 2, ...; the longer list continues once the shorter
    runs out). A hit with no similarity (a document found by its pages only), and a wiki page an
    answer may not cite, stays behind the hit above it. An item a search returns twice (a long recording's transcript
    rows) appears once. `results` holds up to `top_k`, each hit tagged with `source` and the `span_id` of the
    search that returned it, and `results_count` and `message` (`Found N results for '<query>'`, or
    `No results found for '<query>'`) count the merged list. A degraded paired search adds no hits; its `searched_with` entry is
    `{"source": "<source>", "degraded": ...}`.
  - The wiki's top three hits are under `wiki`: `{"agent": "wiki_search_agent", "profile", "results",
    "results_count"}` in the search's own hit shape, or the degraded form. The wiki search beside the
    routed one, like a wiki search a plan adds, finds only the pages an answer may cite
    (`CITABLE_WIKI_FILTERS`: `origin` `saved`), so the index page and filed replies never take a
    slot; a query routed to the wiki searches every page, ranked as every wiki search ranks them:
    the pages saved on purpose first, then filed replies, then the index page.

  The stamped `answer` (and the saved conversation turn) lists the merged hits, each after its
  `[<source>]`, then `Partial results: <reason>; <reason>.` for the degraded paired searches, then the wiki section;
  the wiki auto-file hook files a written answer only (`written.text` with the ids of the items it
  cites), never the listed hits. Before filing, the router service's base model is asked `SUPPORT_INSTRUCTION`
  (`SUPPORT_CRITERIA`, `SUPPORT_TEXT` in `router_vocabulary.py`) of each sentence beside each item it
  cites.
- A summary or report grounds on the routed source and the sources beside it (`detected_modalities`
  is `[<source>, <paired sources>, "wiki"]`, each only when served) and carries neither block.

A query routed to the wiki, a query whose source the router bound for a tenant without a wiki, a
tenant that serves neither a paired source nor a wiki, and an orchestrated query get the routed
reply alone.

---

### 3. QueryEnhancementAgent (`query_enhancement_agent.py`)

**Purpose**: A2A agent that expands and rewrites a query with synonyms, context, and RRF query variants using a
single DSPy `ChainOfThought` module, with a heuristic fallback.

**Key Features**:

- `QueryEnhancementModule`: `dspy.ChainOfThought(QueryEnhancementSignature)` producing `enhanced_query`,
  `expansion_terms`, `synonyms`, `context`, `confidence`, `reasoning`
- Falls back to a heuristic expander when the LLM call raises, leaves `enhanced_query` blank, or **echoes the
  input verbatim** (an echo would otherwise poison the SIMBA training set with identity pairs). Blank
  `expansion_terms`, `synonyms` or `context` are valid LM answers. The heuristic keeps the query's meaning:
  it appends only the spelled-out form of an acronym the query contains (`ML` -> `machine learning`) and
  otherwise returns the query unchanged; synonyms are reported, never appended
- `QueryEnhancementOutput.path_used` (and the A2A envelope's `path_used`) names which path answered:
  `lm` or `heuristic_fallback`, empty when the query was empty and no enhancement ran. The same value
  is the span's `enhancement.path` attribute
- Folds in upstream `EntityExtractionAgent` output (entities/relationships) as extra prompt context
- Applies per-tenant memory injection (`MemoryAwareMixin`) while preserving the caller's original query in the
  response
- Can load a previously-optimized DSPy module state from the `simba_query_enhancement` artifact blob at startup

**Key Method**:
```python
async def _process_impl(self, input: QueryEnhancementInput) -> QueryEnhancementOutput:
    """
    Enhance a query with synonyms, context, and RRF variants.

    Process:
    1. Build entity/relationship context string from input.entities/relationships
    2. Run the DSPy QueryEnhancementModule (fallback heuristic on failure)
    3. Parse comma-separated expansion_terms/synonyms/context into lists
    4. Generate RRF query_variants (List[str]) via _generate_variants
    """
```

`QueryEnhancementOutput` fields: `original_query`, `enhanced_query`, `expansion_terms: List[str]`,
`synonyms: List[str]`, `context_additions: List[str]`, `query_variants: List[str]`, `confidence: float`,
`reasoning: str`. `SearchInput.query_variants` takes the variants for RRF multi-query
fusion (see [Ensemble Composition](../architecture/ensemble-composition.md#multi-query-fusion)).

---

### 4. ProfileSelectionAgent (`profile_selection_agent.py`)

**Purpose**: A2A agent that uses DSPy LLM reasoning to pick the optimal backend search profile for a query, with
a keyword/word-count heuristic fallback.

**Key Features**:

- `ProfileSelectionModule`: `dspy.ChainOfThought(ProfileSelectionSignature)` producing `selected_profile`,
  `confidence`, `reasoning`, `query_intent`, `modality`, `complexity`
- Candidate profiles: the request's `available_profiles` when it names them, otherwise the tenant's servable
  profiles (`tenant_usable_profile_names`, see [foundation](foundation.md)), which include the built-in profile
  whose schema registration deployed
- Overrides the LM's `modality` field with the type the chosen profile declares in the tenant's catalog
  (`ConfigUtils.backend_profiles()`), the same catalog the candidates come from; the candidate pool is
  resolved off the serving loop
- Generates up to 3 alternative `ProfileCandidate` entries (`profile_name`, `score`, `reasoning`)
- Applies per-tenant memory injection (`MemoryAwareMixin`) to the prompt while preserving the caller's original
  query in the response

**Key Method**:
```python
async def _process_impl(self, input: ProfileSelectionInput) -> ProfileSelectionOutput:
    """Select the best backend search profile for a query, with alternatives."""
```

---

### 6. XGBoost Meta-Models (`routing/xgboost_meta_models.py`)

**Purpose**: XGBoost-based meta-models for automatic training decisions without hardcoded thresholds

**Classes**:

**TrainingDecisionModel**: Predicts if training will be beneficial

```python
def should_train(self, context: ModelingContext) -> Tuple[bool, float]:
    """
    Predict if training will be beneficial

    Input Features (ModelingContext):
    - modality, real_sample_count, synthetic_sample_count
    - success_rate, avg_confidence
    - days_since_last_training
    - current_performance_score
    - data_quality_score, feature_diversity

    Returns:
        (should_train: bool, expected_improvement: float)
    """
```

**TrainingStrategyModel**: Selects optimal training strategy

```python
class TrainingStrategy(Enum):
    PURE_REAL = "pure_real"    # Train on real data only
    HYBRID = "hybrid"          # Mix real + synthetic
    SYNTHETIC = "synthetic"    # Synthetic only (cold start)
    SKIP = "skip"              # Skip training

def select_strategy(self, context: ModelingContext) -> TrainingStrategy:
    """Select optimal training strategy based on context"""
```

**FusionBenefitModel**: Predicts benefit of multi-modal fusion (implemented and trainable; **no current caller**
outside its own tests — not wired into a live fusion decision)

```python
def predict_benefit(self, fusion_context: Dict[str, float]) -> float:
    """
    Predict fusion benefit from context

    Features:
    - primary_modality_confidence
    - secondary_modality_confidence
    - modality_agreement
    - query_ambiguity_score
    - historical_fusion_success_rate

    Returns:
        Expected benefit (0-1)
    """
```

`quality_monitor.py` (`libs/runtime/cogniverse_runtime/`) is the actual runtime consumer of
`TrainingDecisionModel`; it consults the model only once trained, and leaves the threshold verdicts
standing while it is not.

---

### 7. AnnotationAgent (`routing/annotation_agent.py`)

**Purpose**: Identifies routing spans that need human (or LLM-auto) annotation, based on confidence and outcome.

**Key Method**:
```python
async def identify_spans_needing_annotation(
    self,
    lookback_hours: Optional[int] = None,
    agent_type: str = "routing",
) -> List[AnnotationRequest]:
    """
    Query cogniverse.routing spans from the telemetry provider, score each with
    RoutingEvaluator, and return AnnotationRequest objects sorted by priority
    (HIGH/MEDIUM/LOW), capped at max_annotations_per_run (default 50).
    """
```

Constructor: `AnnotationAgent(tenant_id, confidence_threshold=0.6, failure_lookback_hours=24,
max_annotations_per_run=50, automation_rules=None)` — an `AutomationRulesConfig` (from `routing/config.py`)
can override the individual threshold kwargs.

`routing/annotation_queue.py`'s `AnnotationQueue(redis, key_prefix=..., clock=...)` tracks requests
through `pending -> assigned -> completed` states in Redis, so every runtime process serves the same
queue. Every request belongs to one tenant: `for_tenant(tenant_id)` (simple or `org:tenant` form,
`ValueError` when malformed) gives the tenant's `TenantAnnotationQueue`, which reads and moves only
that tenant's requests — a span of another tenant is not found — and `delete_tenant(tenant_id)`
marks a tenant deleted and removes every request of it, returning how many. The mark
(`<key_prefix>:deleted-tenant:<tenant>`) is set in the script that removes the first batch and read in
the enqueue script, so from then on `enqueue_batch` raises `AnnotationTenantDeletedError` and writes
nothing; `clear_tenant_deleted(tenant_id)` removes it (False when the tenant was not marked). Each tenant's requests live under keys of
their own (`<key_prefix>:tenant:<tenant>:...`): each request is a hash, one sorted set per status
indexes them, and every transition runs in one Lua script that checks the current status first, so a
tenant's reads never touch another tenant's entries. The tenant queue's methods are coroutines:
`enqueue`, `enqueue_batch` (all or none; `ValueError` for a request naming no tenant or another
tenant, `AnnotationQueueFullError` past `max_open` pending plus assigned requests of the tenant),
`get`, `assign`, `begin_completion` / `finish_completion` / `abandon_completion` (a claim that lets
exactly one of concurrent completions persist a label; `complete` runs both steps), `snapshot(limit)`
(the tenant's statistics and its first `limit` pending, assigned and expired requests, read in one
script that first expires assigned requests past their deadline and removes finished requests past
`retention_seconds`) and `statistics`. A Redis failure raises `AnnotationQueueUnavailableError`.
`AnnotationAgent` stamps its tenant on every request it identifies.
Enqueued timestamps must include a timezone offset and are normalized to UTC;
assignment, deadline, and completion timestamps are also stored in UTC. `assign(..., sla_hours=None)`
uses the priority default, while an explicit value, including `0`, is honored.
`routing/annotation_storage.py`'s `AnnotationStorage` persists completed annotations under a
per-agent-type Phoenix annotation name (`review_annotation_name(agent_type)`, i.e. `{agent_type}_annotation`; routing keeps `routing_annotation`,
and `RoutingAnnotationStorage` remains as an alias);
`routing/orchestration_annotation_storage.py`'s `OrchestrationAnnotationStorage` does the same for
orchestration-workflow-level annotations, under `ORCHESTRATION_ANNOTATION_NAME`
(`orchestration_quality`); `store_annotation()` raises when the backend refuses the write.

`AnnotationStorage.get_annotation(span_id)` returns a span's latest annotation as
`{label, score, metadata}`, or `None` when it has none.
`approve_llm_annotation(span_id, annotator_id)` marks the LLM's label as reviewed: it keeps
the label, score and reasoning and adds `human_reviewed: true`, `requires_review: false`,
`approved_by` and `approval_timestamp` to the metadata, returning the stored annotation. A
span without an annotation raises `LLMAnnotationNotFoundError`; one labelled by someone other
than the LLM raises `NotAnLLMAnnotationError`; one the LLM flagged for review
(`requires_review: true`) raises `LLMAnnotationNeedsReviewError`, since a reviewer labels it
instead. `store_llm_annotation` and
`store_human_annotation` replace any earlier label of the span (Phoenix keeps one annotation
per span and name).

`cogniverse-optim --mode llm-annotate` (`run_llm_annotation` in
`cogniverse_runtime.optimization_cli`) labels a tenant's routing decisions with the LLM:
`AnnotationAgent` picks the decisions the tenant's `automation_rules.annotation_thresholds`
flag in the last `--lookback-hours`, those that already have a `routing_annotation` are
skipped, and up to `max_annotations_per_batch` of the rest go to `LLMAutoAnnotator` on the
`llm_config` endpoint resolved for `llm_auto_annotator`; each label is stored with
`store_llm_annotation` for a reviewer to approve or correct. The rest wait for the next run.
It returns `{status ("success" | "no_data"), needing_review, already_labelled, labelled,
deferred, labels}` (`labels` counts the stored labels by value). An LM or Phoenix failure
raises; labels stored before it stay stored, and a re-run skips them.

---

### 8. OrchestrationEvaluator (`routing/orchestration_evaluator.py`)

**Purpose**: Extracts orchestration workflow execution data from `cogniverse.orchestration` telemetry spans and
feeds them to `WorkflowIntelligence` for template-matching and continuous learning.

```python
class OrchestrationEvaluator:
    """
    1. Queries cogniverse.orchestration spans from telemetry
    2. Extracts WorkflowExecution records (pattern, agents, timing, success)
    3. Computes quality metrics (parallel efficiency, agent performance)
    4. Feeds WorkflowExecution records to WorkflowIntelligence
    """

    def __init__(self, workflow_intelligence: WorkflowIntelligence, tenant_id: str): ...
```

Invoked from `libs/runtime/cogniverse_runtime/optimization_cli.py` as part of the batch optimization job.
Concurrent calls on one evaluator instance are serialized so its processed-span set and
incremental resume time advance through one telemetry window at a time.

---

### 9. LLMAutoAnnotator (`routing/llm_auto_annotator.py`)

**Purpose**: Uses an LLM to analyze routing spans and provide initial annotations for training data.

**Annotation Labels**:

| Label | Description |
|-------|-------------|
| CORRECT | The agent's output was right |
| WRONG | The agent's output was wrong |
| AMBIGUOUS | Multiple outputs could work |
| INSUFFICIENT_INFO | Cannot determine |
| CORRECT_ROUTING | Right agent chosen (routing annotations only) |
| WRONG_ROUTING | Wrong agent chosen (routing annotations only) |

`REVIEW_LABELS` holds the labels a reviewer assigns: `CORRECT`, `WRONG`,
`AMBIGUOUS` and `INSUFFICIENT_INFO`.

**Key Methods**:

```python
def __init__(
    self,
    llm_config: LLMEndpointConfig,
    max_annotations_per_batch: Optional[int] = None,
):
    """model/api_base/api_key come from the passed-in LLMEndpointConfig —
    there are no ANNOTATION_MODEL/ANNOTATION_API_BASE env vars.
    max_annotations_per_batch caps how many requests a single batch_annotate
    call sends to the LM; None processes every request."""

def annotate(self, annotation_request: AnnotationRequest) -> AutoAnnotation:
    """
    Generate automatic annotation for a routing decision

    Analyzes:
    - Original query and context
    - Routing decision (chosen agent + confidence)
    - Downstream execution results
    - Error messages or failure indicators

    Returns:
        AutoAnnotation {
            span_id: str,
            label: AnnotationLabel,
            confidence: float,
            reasoning: str,
            suggested_correct_agent: Optional[str],
            requires_human_review: bool
        }
    """

def batch_annotate(self, requests: List[AnnotationRequest]) -> List[AutoAnnotation]:
    """
    Annotate a batch of requests via annotate(). If max_annotations_per_batch
    is set and requests exceeds it, the list is truncated to the cap before
    any LM call and the truncation is logged.

    The per-request annotate() calls run concurrently through a bounded thread
    pool; the returned list stays in request order. A transport/outage failure
    (LM endpoint down, timeout, auth) propagates — the batch raises rather than
    returning fabricated INSUFFICIENT_INFO verdicts the optimization loop would
    consume as real signal. Only a well-formed response that fails the JSON
    schema degrades to a per-span review-needed annotation.
    """
```

---

### 10. ProfilePerformanceOptimizer (`routing/profile_performance_optimizer.py`)

**Purpose**: Learns which backend profile works best for different query types using XGBoost

**Query Features** (`QueryFeatures`):

- query_length, word_count
- has_temporal_keywords (when, before, after, timeline, etc.)
- has_spatial_keywords (where, location, near, scene, etc.)
- has_object_keywords (object, person, what, who, etc.)
- avg_word_length

**Key Methods**:

```python
def predict_best_profile(self, query_text: str) -> Tuple[str, float]:
    """
    Predict best profile for query

    Uses Phoenix evaluation data to learn:
    (query_features, profile, ndcg) → best_profile

    Returns:
        (best_profile: str, confidence: float)
    """

async def extract_training_data_from_phoenix(
    self,
    tenant_id: str,
    project_name: str,
    start_time=None,
    end_time=None,
    min_samples: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Extract training data from telemetry provider evaluation spans

    Returns:
        Tuple of (features_array, labels_array, profile_names)
    """
```

`to_blob()` serializes a trained model (XGBoost's JSON model format plus its
profile names) and `load_blob(blob)` restores it, so a model is stored without
pickling. The runtime's `/admin/tenant/{tenant_id}/profile-selection/*` routes
train it on the tenant's spans, store it in the tenant's artifact store and serve
predictions from it.

---

### 11. Relationship Extraction Tools (`routing/relationship_extraction_tools.py`)

**Purpose**: Non-LLM entity/relationship extraction used by `entity_extraction_agent`'s fast path.

- **`GLiNERRelationshipExtractor`**: `extract_entities(query)` (GLiNER zero-shot NER),
  `infer_relationships_from_entities(query, entities)` (heuristic relation inference).
  `extract_entities` raises `GLiNEREntityExtractionUnavailableError` (naming the model and the
  inference URL) when the model cannot be loaded or the prediction fails, so a GLiNER outage is
  never returned as an empty entity list. `EntityExtractionAgent` then reports the failed fast
  path instead of an empty extraction;
  `RelationshipExtractorTool.extract_comprehensive_relationships` returns its fallback with
  `fallback_reason: "extractor_unavailable"`.
- **`SpaCyDependencyAnalyzer`**: `analyze_dependencies(text)`, `extract_semantic_relationships(text)`
  (dependency-parse-based relationship extraction, enriches the GLiNER fast path). Both raise
  `SpaCyModelUnavailableError` (naming the model) when the pipeline cannot be loaded;
  `is_available()` answers the same question without raising, for callers that serve entities
  without relationships when the pipeline is absent.
- **`RelationshipExtractorTool`**: combines both extractors, deduplicates relationships, and computes an
  overall confidence score. `gliner_inference_url` (also on `create_relationship_extractor`) routes
  its GLiNER through the inference service, the `SystemConfig.inference_service_urls["gliner"]`
  URL the other GLiNER callers use; without it GLiNER loads in-process.

**Entity threshold.** `GLiNERRelationshipExtractor` keeps entities scoring at least its
`threshold`, which defaults to `GLINER_ENTITY_THRESHOLD` (0.4, `cogniverse_core.common.models`)
and is sent explicitly to whichever model answers, so the in-process model and the GLiNER service
return the same entities. `RemoteGlinerClient.predict_entities` and the service's request default
(`cogniverse_cli/modal_inference/servers/gliner.py`) use the same value. The gateway's routing
`gliner_threshold` (0.3, `RoutingConfigUnified`) and the document graph extractor's 0.3 are
separate settings each caller passes explicitly.

---

## Routing Strategies

There is no pluggable "strategy" class hierarchy (no `GLiNERStrategy`/`LLMStrategy`/`KeywordStrategy`/
`LangExtractStrategy`, no `ensemble_vote`) in this codebase. The two real routing decisions are:

| Decision | Component | Mechanism | LLM call? |
|---|---|---|---|
| Simple vs. complex query | `GatewayAgent._is_complex` | Confidence threshold, modality, generation type, and the router's one-search-or-several-steps judgement | No |
| Simple-query target agent | `AgentRegistry.agent_serving` | The registered agent that serves `(modality, generation_type)`; a tenant's `route_agents` names its choice | No |
| Backend search profile | `ProfileSelectionAgent` | DSPy `ChainOfThought` with a keyword/word-count heuristic fallback | Yes (fallback: no) |
| Backend search profile (learned) | `ProfilePerformanceOptimizer` | XGBoost model trained on Phoenix evaluation data (query features → best profile by NDCG) | No |

---

## Optimization Systems

### Annotation-Driven Optimization Lifecycle

The sequence behind the diagram above, spelled out step by step:

1. **Span collection** — telemetry spans `cogniverse.gateway`, `cogniverse.routing`, `cogniverse.orchestration`
   (attributes: `gateway.*`, `routing.*`, orchestration-specific).
2. **Span evaluation**
   - `AnnotationAgent.identify_spans_needing_annotation` (`RoutingEvaluator` scoring)
   - `OrchestrationEvaluator` (`WorkflowExecution` extraction + parallel-efficiency scoring)
3. **Annotation**
   - `AnnotationQueue`: pending → assigned → completed
   - `LLMAutoAnnotator.annotate` (LLM auto-label) or human review (web client)
   - `RoutingAnnotationStorage` / `OrchestrationAnnotationStorage` (persist)
4. **Meta-model decisions (XGBoost)**
   - `TrainingDecisionModel.should_train` — is training worth it?
   - `TrainingStrategyModel.select_strategy` — pure_real / hybrid / synthetic / skip
   - `ProfilePerformanceOptimizer` — learn profile choice from Phoenix NDCG data
5. **Batch recompilation** (`optimization_cli.py`)
   - `_create_teleprompter(trainset_size)`: `BootstrapFewShot`, scaled by training-set size
     (< 50 examples → 4 bootstrapped / 8 labeled demos, 1 round; ≥ 50 examples → 8 bootstrapped / 16 labeled
     demos, 2 rounds)
   - `_compute_gateway_thresholds(spans_df)` — recalibrates `GatewayAgent` thresholds
6. **Artifact persistence** — `ArtifactManager` stores the compiled DSPy module state (e.g.
   `"simba_query_enhancement"`) and gateway threshold blobs (`"gateway_thresholds"`)
7. **Artifact loading** (next agent startup, per tenant) — `QueryEnhancementAgent._load_artifact` loads compiled
   few-shot demos; `GatewayAgent._load_artifact` loads recalibrated thresholds

### Query Enhancement Fallback

`QueryEnhancementModule.forward` (in `query_enhancement_agent.py`) treats three shapes as LLM failure and falls
through to a heuristic expander: the LLM call raising, `enhanced_query` coming back blank, or the LLM echoing the
input query verbatim (which would otherwise poison the SIMBA training set with identity pairs — recorded as
`enhanced_query == query`).

---

## Data Flow

### Routing Flow (Gateway → Execution)

```mermaid
flowchart TB
    UserQuery["<span style='color:#000'>USER QUERY<br/>(via /agents REST or /a2a JSON-RPC)</span>"]

    Dispatcher["<span style='color:#000'>AgentDispatcher.dispatch<br/>content input rails run here</span>"]

    Gateway["<span style='color:#000'>GatewayAgent<br/>GLiNER + keyword fallback (no LLM)<br/>classify modality, generation_type, complexity</span>"]

    Simple{"<span style='color:#000'>complexity == simple?</span>"}

    Planned["<span style='color:#000'>Search as typed, then SearchPlanAgent</span>"]

    RouteMap["<span style='color:#000'>registry route<br/>direct dispatch to execution agent</span>"]


    ExecAgent["<span style='color:#000'>Execution Agent<br/>search_agent / summarizer_agent /<br/>detailed_report_agent / image_search_agent / ...</span>"]

    Spans["<span style='color:#000'>Telemetry Spans<br/>cogniverse.gateway, cogniverse.routing,<br/>cogniverse.orchestration</span>"]

    Response["<span style='color:#000'>RESPONSE<br/>output rails run at the gateway front door</span>"]

    UserQuery --> Dispatcher
    Dispatcher --> Gateway
    Gateway --> Simple
    Simple -->|Yes| RouteMap
    Simple -->|No| Planned
    Planned --> ExecAgent
    RouteMap --> ExecAgent
    ExecAgent --> Spans
    Gateway --> Spans
    ExecAgent --> Response

    style UserQuery fill:#90caf9,stroke:#1565c0,color:#000
    style Dispatcher fill:#b0bec5,stroke:#546e7a,color:#000
    style Gateway fill:#a5d6a7,stroke:#388e3c,color:#000
    style Simple fill:#ffcc80,stroke:#ef6c00,color:#000
    style RouteMap fill:#b0bec5,stroke:#546e7a,color:#000
    style Planned fill:#ce93d8,stroke:#7b1fa2,color:#000
    style ExecAgent fill:#a5d6a7,stroke:#388e3c,color:#000
    style Spans fill:#81d4fa,stroke:#0288d1,color:#000
    style Response fill:#a5d6a7,stroke:#388e3c,color:#000
```

Offline, the spans emitted at the bottom of this diagram feed the
[Annotation-Driven Optimization Loop](#annotation-driven-optimization-loop) shown above, on its own schedule
(not per-request).

---

## Usage Examples

### Example 1: Gateway Classification

```python
from cogniverse_agents.gateway_agent import GatewayAgent, GatewayDeps, GatewayInput

deps = GatewayDeps()
gateway = GatewayAgent(deps=deps)

# Classify a query
query = "Show me videos of robots playing soccer"
input_data = GatewayInput(query=query, tenant_id="your_org:production")

result = await gateway._process_impl(input_data)
print(f"Complexity: {result.complexity}")        # "simple" or "complex"
print(f"Modality: {result.modality}")
print(f"Generation type: {result.generation_type}")
print(f"Routed to: {result.routed_to}")
print(f"Confidence: {result.confidence}")

# Simple query output (video, raw_results -> search_agent, the shipped agent of the route):
# Complexity: simple
# Modality: video
# Generation type: raw_results
# Routed to: search_agent
# Confidence: 0.87
```

### Example 2: Query Enhancement

```python
from cogniverse_agents.query_enhancement_agent import (
    QueryEnhancementAgent,
    QueryEnhancementDeps,
    QueryEnhancementInput,
)

deps = QueryEnhancementDeps()
agent = QueryEnhancementAgent(deps=deps)

# Enhance query
query = "AI robot learning to play games"
input_data = QueryEnhancementInput(query=query, tenant_id="production")

result = await agent._process_impl(input_data)

print(f"Original: {result.original_query}")
print(f"Enhanced: {result.enhanced_query}")
print(f"Expansion: {result.expansion_terms}")
print(f"Variants: {result.query_variants}")
print(f"Confidence: {result.confidence}")

# Output:
# Original: AI robot learning to play games
# Enhanced: AI robot learning to play games with reinforcement learning
# Expansion: ["reinforcement learning", "game AI", "autonomous agent"]
# Variants: ["AI robot learning to play games with reinforcement learning", "AI robot learning to play games reinforcement learning game AI autonomous agent"]
# Confidence: 0.82
```

### Example 3: Profile Selection

```python
from cogniverse_agents.profile_selection_agent import (
    ProfileSelectionAgent,
    ProfileSelectionDeps,
    ProfileSelectionInput,
)

deps = ProfileSelectionDeps()
agent = ProfileSelectionAgent(deps=deps)

input_data = ProfileSelectionInput(
    query="Find scenes with fast camera motion and text overlays",
    tenant_id="production",
)

result = await agent._process_impl(input_data)

print(f"Selected profile: {result.selected_profile}")
print(f"Confidence: {result.confidence}")
print(f"Alternatives: {[c.profile_name for c in result.alternatives]}")

# Output:
# Selected profile: video_embeddinggemma2_sv_chunk_30s
# Confidence: 0.79
# Alternatives: ['video_embeddinggemma2_sv_chunk_6s', 'video_colpali_smol500_mv_frame']
```

---

## Production Considerations

### Configuration Knobs

```python
from cogniverse_foundation.config.unified_config import RoutingConfigUnified

config = RoutingConfigUnified(tenant_id="acme:production")

# fast_path threshold — seeded into GatewayDeps by the dispatcher; the
# optimization artifact overrides it when present.
config.fast_path_confidence_threshold = 0.75

# Auto-optimization trigger (consumed by scripts/auto_optimization_trigger.py)
config.enable_auto_optimization = True
config.optimization_interval_seconds = 3600
config.min_samples_for_optimization = 100
config.min_unique_queries = 3
config.optimizer_floors = {
    "profile_selection": {
        "min_samples_for_optimization": 20,
        "min_unique_queries": 6,
    },
    "entity_extraction": {
        "min_samples_for_optimization": 58,
        "min_unique_queries": 15,
    },
}

# GLiNER device — seeded into GatewayDeps and applied to a locally-loaded model.
config.gliner_device = "cuda"
```


### Error Handling

**Gateway path has no automatic fallback on exception.** `AgentDispatcher._execute_gateway_task`
calls `GatewayAgent._process_impl` directly, with no surrounding `try/except` that reroutes
on failure — a `GatewayAgent` exception propagates to the dispatcher's own error handling.
`GatewayAgent` itself has no circuit breaker; a GLiNER failure at the model layer is expected to fall through to
the deterministic keyword classifier inside `_classify_modality`/`_classify_generation_type`, not to trigger a
breaker-open state.

**Graceful degradation that does exist**:
```python
# GatewayAgent classification:
# - No modality signal at all (confidence < fast_path_confidence_threshold) -> complexity=="simple",
#   with the next-ranked source (next_source) searched beside the routed one
# - "both" modality, detailed_report generation_type, a summary below the threshold, or
#   steps_decision "several" -> complexity=="complex", searched as typed and planned from its
#   results (complexity == "complex"; routed_to names the planner)
```

### Monitoring

**Real telemetry span attributes** (emitted by `GatewayAgent._emit_gateway_span` / `_emit_routing_span`). Both spans start when `_process_impl` began classifying (`started_ns`), so their duration is the decision's latency:

```python
import time

from cogniverse_foundation.telemetry.config import TelemetryConfig
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.span_contract import record_span_io

telemetry_config = TelemetryConfig()
telemetry = TelemetryManager(config=telemetry_config)

start_time = time.time()
result = await gateway._process_impl(input_data)
latency_ms = (time.time() - start_time) * 1000

with telemetry.span(
    "cogniverse.routing",
    tenant_id="prod",
) as span:
    record_span_io(
        span,
        input_value=input_data.query,
        output={
            "chosen_agent": result.routed_to,
            "recommended_agent": result.routed_to,
            "confidence": result.confidence,
            "reasoning": result.reasoning,
            "complexity": result.complexity,
            "modality": result.modality,
            "generation_type": result.generation_type,
        },
        operation="routing",
        modality=result.modality,
    )
    # span auto-closes; GatewayAgent emits this span itself
```

`RoutingEvaluator` and `AnnotationAgent` filter on the `cogniverse.routing` span name and read the
decision from `read_span_io(row)["output"]` (a dict) downstream (see
[Annotation-Driven Optimization Loop](#annotation-driven-optimization-loop)).

### Multi-tenant Configuration

```python
# Separate RoutingConfigUnified per tenant — tenant_id is required for each
tenant_configs = {
    "acme": RoutingConfigUnified(
        tenant_id="acme",
        routing_mode="tiered",
        gliner_threshold=0.4,
        gliner_device="cuda",
    ),
    "startup": RoutingConfigUnified(
        tenant_id="startup",
        routing_mode="tiered",
        gliner_threshold=0.3,
    ),
}

config = tenant_configs[tenant_id]
```

---

## Testing

### Unit Tests
Located in: `tests/routing/unit/`

- `test_annotation_queue.py` - `AnnotationQueue` state-transition tests against the test-owned Redis
- `test_learned_reranker.py` / `test_learned_reranker_integration.py` / `test_learned_reranker_auth.py` - learned reranker tests
- `test_multi_modal_reranker.py` - multi-modal reranker tests
- `test_xgboost_meta_models.py` - XGBoost meta-model tests

### Integration Tests
Located in: `tests/routing/integration/`

- `test_deep_research_integration.py` - deep research flow integration
- `test_feature_integration.py` - feature-level routing integration
- `test_trace_connectivity.py` - A2A trace propagation

---

## Next Steps

For detailed information on related modules:

- **Agents Module** (`agents.md`) - Multi-agent orchestration and the full 23-agent roster (libs/agents/cogniverse_agents/)

- **Common Module** (`common.md`) - Shared configuration and utilities (libs/core/cogniverse_core/common/)

- **Telemetry Module** (`telemetry.md`) - Multi-tenant observability (libs/foundation/cogniverse_foundation/telemetry/)

- **Evaluation Module** (`evaluation.md`) - Experiment tracking and metrics (libs/evaluation/cogniverse_evaluation/)

---

**Study Tips**:
1. Start with the Gateway Decision Flow before the optimization loop
2. `GatewayAgent` makes no LLM call — trace its branches to see what decides each one
3. Review the annotation pipeline (`AnnotationAgent` → `LLMAutoAnnotator` → `optimization_cli.py`) to understand
   how routing quality actually improves over time
4. Test query enhancement with real queries to see the DSPy-vs-fallback behavior
5. Use integration tests to understand end-to-end routing flow

**Key Takeaways**:

- `GatewayAgent` never calls an LLM; complexity is decided by thresholds and the router's several-steps judgement
- There is no in-process per-modality cache, GRPO loop, or confidence calibrator in this module today
- Routing/orchestration quality improves via an offline annotation + XGBoost + DSPy-recompilation pipeline, not
  online reinforcement learning
- `FusionBenefitModel` exists in the schema but has no live consumer — verify before relying on it
