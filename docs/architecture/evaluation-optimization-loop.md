# The Evaluation & Optimization Loop

## Per-tenant signature variants

Some tenants have unusual data shapes — a legal-knowledge tenant whose
queries always carry `jurisdiction`, an audio tenant that needs an extra
`channel_count` field — and benefit from a variant of an agent's DSPy
signature that exposes those fields. A small named-variant registry per agent
holds them. Tenants pick a variant
via config; the artefact manager keys per `(tenant, agent, variant)`.

```python
from cogniverse_agents.optimizer.signature_variants import (
    DEFAULT_VARIANT_ID,
    SignatureVariantRegistry,
    variant_qualified_agent_key,
)

registry = SignatureVariantRegistry()
registry.register(
    "search_agent",
    "with_jurisdiction",
    description="adds jurisdiction + effective_date input fields",
)

# Resolve at request time:
variant_id = registry.selected_for_tenant(tenant_config, "search_agent")
# → "default" or "with_jurisdiction"

# Key the artefact manager dataset:
agent_key = variant_qualified_agent_key("search_agent", variant_id)
# default → "search_agent"
# non-default → "search_agent::variant=with_jurisdiction"
```

Tenant selection lives under
`TenantConfig.metadata["signature_variants"][agent_type] = "<variant_id>"`.
Unknown variant ids fall back to `default` with a warning so operators
catch typos without breaking serving.

| Property | Behaviour |
|---|---|
| Re-register identical variant | Idempotent. |
| Re-register different definition (no `replace=True`) | `ValueError`. |
| Variant id contains `:` or `/` | Sanitised in dataset key (replaced with `_`). |
| Tenant requests an unknown variant | Falls back to `default`, logs a warning. |

## Per-tenant canary promotion

`ArtifactManager` exposes a small state machine for safer promotions:

| Slot | Meaning |
|---|---|
| `active` | Version currently serving 90%+ traffic |
| `canary` | Optional version serving the remaining `traffic_pct` |
| `retired` | History of versions that were active or canary in the past |

```python
# Promote v3 to canary at 10% traffic
await artifact_mgr.promote_to_canary("search_agent", version=3, traffic_pct=10)

# QualityMonitor (or any operator) compares spans + metrics over a window,
# then either:
await artifact_mgr.promote_canary_to_active("search_agent")   # graduate
# or:
await artifact_mgr.retire_canary("search_agent", reason="judge_score_drop")

# Per-request routing (use the request id / trace id as the seed):
result = await artifact_mgr.load_for_request(
    "search_agent", request_seed=request_id
)
# result["served_from"] = "active" | "canary" | "default"
# result["version"]     = int | None
```

**Stable routing** — `request_seed` is hashed to a `[0, 100)` bucket so
the same request always hits the same arm; a canary at 10% traffic
serves a deterministic 10% of seeds.

State is persisted as a single `save_blob` JSON document, so all four
operations (`promote_to_canary`, `promote_canary_to_active`,
`retire_canary`, `get_artefact_state`) are atomic at the dataset layer.

The active dataset (un-versioned) is what existing agents read at
`__init__`; promote_canary_to_active copies the versioned snapshot into
the active dataset name, so no agent code changes are required. The copy
(prompts then demos) and the state-blob save run inside one compensation
scope: a failure mid-copy or mid-save restores the previous active prompts
and demos, so the un-versioned datasets and the state blob never disagree
about which version is live.

## Snapshot + rollback

`promote_if_better` snapshots the soon-to-be-overwritten active artefacts
into a versioned dataset before applying the new ones. The snapshot's
version number is recorded in the `ExperimentMetrics.extra_metrics` under
`pre_promote_snapshot`, so operators can find the rollback target by
reading the experiment ledger.

```python
# Operator decides v3 was a regression — roll back to v2.
out = await artifact_mgr.rollback_to_version(
    "search_agent", prompts_version=2
)
# out["restored"] = {"prompts_version": 2}
# out["backup_versions"] = {"prompts_version": <newer snapshot of the v3 we just left>}
```

The rollback itself takes a fresh snapshot of the current state before
applying the restore, so the rollback is itself reversible. Snapshots
live as `dspy-prompts-{tenant}-{agent}-vN` (and `dspy-demos-…-vN`)
datasets; `list_versions` enumerates them.

Hot reload note: generic agents dispatched through the catch-all path
(`entity_extraction`, `query_enhancement`, `profile_selection`, and other
agents with no dedicated dispatch branch) are cached per `(tenant,
agent_name)` in a bounded `TenantLRUCache` (`GENERIC_AGENT_CACHE_CAPACITY`,
64 tenants; each tenant's cache slot holds a `{agent_name: entry}` dict, so
the cap bounds distinct tenants, not distinct agents). A cache hit re-runs
`_load_artifact` once the reload interval elapses (`GENERIC_AGENT_TTL_S`,
5 minutes), so a new artefact lands on a warm pod within that interval
rather than on every request; the reload stamps `loaded_at` before the
`to_thread` await, so two concurrent dispatches for the same tenant/agent
never stampede duplicate reloads. A cold cache miss is likewise funneled
through a single in-flight build (concurrent first-touches for the same
`(tenant, agent_name)` await one build instead of each running a full build +
schema deploy), and a transient reload failure keeps serving the still-valid
cached agent while rescheduling the retry `RELOAD_RETRY_COOLDOWN_S` out rather
than failing the request or suppressing the reload for a full TTL. Per-request
state (the artefact overlay, session id, and the request tenant used for memory
+ tenant-instruction reads) is not cached — it rides Task-isolated ContextVars,
so `_apply_artefact_overlay` still runs on every dispatch, cache hit or miss,
and a `SearchAgent` shared across tenants by profile never bleeds one request's
tenant into another's offloaded reads.
The gateway agent follows the same pattern in its own cache — it is cached
per tenant in a bounded `TenantLRUCache` (`GATEWAY_AGENT_CACHE_CAPACITY`, 64
tenants; least-recently-dispatched tenants rebuild on their next request),
with cache hits re-running `_load_artifact` once `GATEWAY_ARTIFACT_TTL_S`
(also 5 minutes) elapses. Deleting a tenant evicts both its cached gateway
agent and its cached generic agents immediately
(`evict_tenant_from_registered_caches`, see
[Foundation Module](../modules/foundation.md#tenant-scoped-caching)) rather
than waiting for LRU pressure. A rollback therefore only needs to flip the
active dataset content.

## Regression-reject gate

`ArtifactManager.promote_if_better` is the canonical write path for
optimizer outputs. It compares the candidate against the active baseline
and promotes only when
`candidate_score >= baseline_score + min_improvement - tolerance`
(`min_improvement` defaults to 0; `--mode triggered` passes the tenant's
`PromotionGate`, which sets it to `min(optimization_improvement_threshold,
optimization_gap_share * (max_score - baseline_score))` and never promotes
over a baseline at the metric's maximum, and passes
`serve_versioned=True` so a win lands through the canary state machine).
Failed promotions still land in the experiment ledger with `promoted=False`
and a `rejection_reason`, so the loop is observable end-to-end:

```python
record = await artifact_mgr.promote_if_better(
    agent_type="search_agent",
    candidate_prompts=compiled.prompts,
    candidate_demos=compiled.demos,
    baseline_score=0.62,
    candidate_score=0.58,
    tolerance=0.005,
    optimizer="BootstrapFewShot",
    train_examples=64,
)
if record.promoted:
    logger.info("artefacts updated")
else:
    logger.warning("rejected: %s", record.extra_metrics["rejection_reason"])
```

Operators should use `tolerance` to absorb evaluation noise (typical
golden-set noise is 0.5–1.0 pt). Set `tolerance=0` for strict-better
promotions on stable eval sets.

The rejected runs are queryable via `load_experiments(agent_type)` so the
QualityMonitor → Argo recompile loop has full history to reason over.

## Optimizer execution model

`optimization_cli` is a stateless batch program. Argo workflows run it, on a
CronWorkflow schedule or on submission by the quality monitor, the annotation
feedback cycle or `POST /admin/tenant/{id}/optimize`. Each run is one pod with
its own logs and lifecycle, and Argo's UI lists the runs for a tenant.

Detection is long-lived and compilation is batch: the quality monitor runs in its
own Deployment (`<release>-quality-monitor`) and submits workflows when quality
drops. The runtime reloads the artefacts a run writes (see the hot-reload note
above).

### `optimization_cli` modes

Every `--mode` value `python -m cogniverse_runtime.optimization_cli` accepts:

| Mode | What it does |
|---|---|
| `cleanup` | Daily cleanup workflow: memory + logs + temp files + config vacuum |
| `routing` / `unified` | Run the gateway-thresholds, entity-extraction and profile steps in one pod; `unified` adds `workflow` |
| `router-adapter` | Trains a GLiClass router adapter |
| `llm-annotate` | Labels the tenant's unlabelled routing decisions that need review |
| `profile-ground-truth-check` | Prints whether the tenant uploaded profile-selection ground truth |
| `pause-serving` / `resume-serving` / `serving-pause-check` | Record, clear and read the inference services a run stops |
| `hold-quality-triggers` / `release-quality-triggers` | Hold or release the quality monitor's triggers |
| `monthly-reports` | Generates the monthly usage + performance report |
| `triggered` | Compiles DSPy modules for `--agents` from a scored `--trigger-dataset`, and gives the answer writer worked examples from its recorded answers; runs `StrategyLearner` afterward |
| `simba` | Compiles `QueryEnhancementAgent`'s module from `cogniverse.query_enhancement` spans with `BootstrapFewShot` |
| `workflow` | Compiles orchestration workflow strategies via `WorkflowIntelligence` |
| `gateway-thresholds` | Recalibrates `fast_path_confidence_threshold` / `gliner_threshold` from `cogniverse.gateway` spans |
| `online-routing-eval` | Scores recent `cogniverse.routing` spans (routing outcome + confidence calibration) without compiling anything |
| `online-eval` | Per-agent-type online span scoring: every domain-span agent (routing, query_enhancement, entity_extraction, profile_selection, cited_answer, answer_addition) scored by its evaluator-registry structural evaluators, persisted as `online_eval.*` annotations |
| `profile` | Derives profile labels from ground truth (`--stage labels`), then compiles the search-profile-selection module from them |
| `entity-extraction` | Compiles `EntityExtractionModule` from the tenant's ground truth and approved synthetic rows |
| `rollback` | Restores a previously-snapshotted `--prompts-version`/`--demos-version` via `ArtifactManager.rollback_to_version` |
| `egress-netpol` | Generates Kubernetes NetworkPolicy CRDs from agent policy YAMLs' declared egress |
| `ab-compare` | Runs `RLMABRunner` over a Phoenix queries dataset, comparing two arms per query and emitting an `rlm.ab_compare` span per row |
| `synthetic` | Runs synthetic data generation via `cogniverse_synthetic` |

---

## Problem Statement

Static prompts and fixed routing logic degrade over time. Query distributions shift, new content types appear, and user expectations evolve. A system that was 90% accurate at launch will silently drift to 70% without a mechanism for continuous learning.

The solution is a **closed-loop system** where every routing decision feeds back into optimization — through synthetic data generation, human review, automated evaluation, and annotation-driven retraining.

---

## The Complete Feedback Loop

```mermaid
graph TD
    subgraph "Stage 1: Generate"
        SYN["<span style='color:#000'>Synthetic Data<br/>Generation</span>"]
    end

    subgraph "Stage 2: Review"
        HITL["<span style='color:#000'>Human-in-the-Loop<br/>Approval</span>"]
    end

    subgraph "Stage 3: Optimize"
        OPT["<span style='color:#000'>DSPy Optimizer<br/>Selection & Training</span>"]
    end

    subgraph "Stage 4: Evaluate"
        EVAL["<span style='color:#000'>Evaluation<br/>Pipeline</span>"]
    end

    subgraph "Stage 5: Annotate"
        ANN["<span style='color:#000'>Annotation<br/>Feedback Loop</span>"]
    end

    SYN -->|"Validated examples"| HITL
    HITL -->|"Approved training data"| OPT
    OPT -->|"Optimized routing policy"| EVAL
    EVAL -->|"Telemetry spans"| ANN
    ANN -->|"Routing experiences"| OPT

    style SYN fill:#90caf9,stroke:#1565c0,color:#000
    style HITL fill:#ffcc80,stroke:#ef6c00,color:#000
    style OPT fill:#a5d6a7,stroke:#388e3c,color:#000
    style EVAL fill:#ce93d8,stroke:#7b1fa2,color:#000
    style ANN fill:#ffcc80,stroke:#ef6c00,color:#000
```

Each stage feeds the next, creating a virtuous cycle: generate data → human validates → optimizer learns → evaluation measures → annotations refine → optimizer improves further.

---

## Stage 1: Synthetic Data Generation

### Validated DSPy Modules

Synthetic training data is generated using a `ValidatedEntityQueryGenerator` — a DSPy module with `ChainOfThought` reasoning and built-in retry validation.

```mermaid
flowchart TD
    IN["<span style='color:#000'>Topics + Entities +<br/>Entity Types</span>"] --> COT["<span style='color:#000'>dspy.ChainOfThought<br/>(GenerateEntityQuery)</span>"]
    COT --> Q["<span style='color:#000'>Generated Query</span>"]
    Q --> VAL{"<span style='color:#000'>Entity present<br/>in query?</span>"}
    VAL -- "Yes" --> OUT["<span style='color:#000'>Valid Query<br/>+ Metadata</span>"]
    VAL -- "No" --> RC{"<span style='color:#000'>Retries<br/>< max_retries?</span>"}
    RC -- "Yes" --> COT
    RC -- "No" --> ERR["<span style='color:#000'>Raise with<br/>entity context</span>"]

    OUT --> META["<span style='color:#000'>Metadata:<br/>_retry_count<br/>_max_retries</span>"]

    style IN fill:#90caf9,stroke:#1565c0,color:#000
    style COT fill:#a5d6a7,stroke:#388e3c,color:#000
    style Q fill:#ffcc80,stroke:#ef6c00,color:#000
    style VAL fill:#ffcc80,stroke:#ef6c00,color:#000
    style OUT fill:#a5d6a7,stroke:#388e3c,color:#000
    style RC fill:#ffcc80,stroke:#ef6c00,color:#000
    style ERR fill:#ffcccc,stroke:#c62828,color:#000
    style META fill:#ce93d8,stroke:#7b1fa2,color:#000
```

**Key design decisions:**
- **Invalid generation raises** — `ValidatedEntityQueryGenerator.forward` retries up to the explicitly configured `max_retries` attempts. If none contains every supplied entity as a complete span, it raises with the attempted entities instead of manufacturing training data
- **Validation is exact and case-insensitive** — every entity must appear unmodified in the generated query text
- **Retry count is provenance** — stored on the prediction to explain generation attempts; it is not converted into a confidence score

### Confidence Scoring

`SyntheticDataConfidenceExtractor` first requires one exact canonical synthetic
schema. It returns a native finite confidence only for an observed production
routing or workflow outcome. Profile-selection, query-enhancement,
entity-extraction, generated routing, and unobserved workflow records receive
the explicit `0.0` human-review sentinel. Query length, entity presence,
reasoning text, and retry count never manufacture confidence.

---

## Stage 2: Human-in-the-Loop Approval

### Confidence-Based Auto-Approval

Generated data is sorted into batches with automatic triage:

```mermaid
flowchart LR
    GEN["<span style='color:#000'>Generated<br/>Examples</span>"] --> CONF{"<span style='color:#000'>Confidence<br/>Score</span>"}
    CONF -- "≥ threshold" --> AUTO["<span style='color:#000'>AUTO_APPROVED<br/>(skip human review)</span>"]
    CONF -- "< threshold" --> PEND["<span style='color:#000'>PENDING_REVIEW<br/>(human reviews)</span>"]

    PEND --> HUMAN{"<span style='color:#000'>Human<br/>Decision</span>"}
    HUMAN -- "Approve" --> APP["<span style='color:#000'>APPROVED</span>"]
    HUMAN -- "Reject + Feedback" --> REJ["<span style='color:#000'>REJECTED</span>"]

    REJ --> REGEN["<span style='color:#000'>Regenerate with<br/>corrections applied</span>"]
    REGEN --> CONF

    style GEN fill:#90caf9,stroke:#1565c0,color:#000
    style CONF fill:#ffcc80,stroke:#ef6c00,color:#000
    style AUTO fill:#a5d6a7,stroke:#388e3c,color:#000
    style PEND fill:#ffcc80,stroke:#ef6c00,color:#000
    style HUMAN fill:#ffcc80,stroke:#ef6c00,color:#000
    style APP fill:#a5d6a7,stroke:#388e3c,color:#000
    style REJ fill:#ffcccc,stroke:#c62828,color:#000
    style REGEN fill:#ce93d8,stroke:#7b1fa2,color:#000
```

**Approval statuses:**
- `AUTO_APPROVED` — high confidence, no human needed
- `PENDING_REVIEW` — below threshold, awaiting human
- `APPROVED` — human explicitly approved
- `REJECTED` — human rejected with feedback
- `REGENERATED` — rejected, then regenerated with corrections

### Rejection → Feedback → Regeneration Cycle

When a human rejects an example, the `FeedbackHandler`:

1. Validates the complete original record against its advertised synthetic schema
2. Passes that source record, the freeform review instruction, exact structured
   corrections, and the Pydantic JSON Schema to the configured DSPy regenerator
3. Runs the LM outside the event-loop thread with the primary model's configured
   request deadline
4. Creates a new review item with ID `{original_id}_regen_{attempt}`
5. Sets confidence to `0.0`, rejects unchanged or invalid output, and stores
   generation metadata:
   - `regeneration: True`
   - `original_query` for comparison
   - `human_feedback` text
   - `corrections_applied` dictionary

The default maximum is two regeneration attempts per item. Exhausted, timed-out,
or invalid generation raises a contextual `RuntimeError`; the original remains
pending and no replacement is persisted.

---

## Stage 3: DSPy Optimization

### Optimizer Selection

`optimization_cli.py`'s `_create_teleprompter()` — used by the `simba`, `profile`, and
`entity-extraction` CLI modes — always compiles with `dspy.teleprompt.BootstrapFewShot`,
scaled by training-set size:

```mermaid
flowchart TD
    DATA["<span style='color:#000'>Training<br/>Examples</span>"] --> CHECK{"<span style='color:#000'>trainset_size<br/>>= 50?</span>"}

    CHECK -- "No (< 50)" --> SMALL["<span style='color:#000'>BootstrapFewShot<br/>4 bootstrapped demos<br/>8 labeled, 1 round<br/>max_errors=5</span>"]
    CHECK -- "Yes (>= 50)" --> LARGE["<span style='color:#000'>BootstrapFewShot (scaled)<br/>8 bootstrapped demos<br/>16 labeled, 2 rounds<br/>max_errors=10</span>"]

    SMALL & LARGE --> COMPILE["<span style='color:#000'>Compile optimized<br/>DSPy module</span>"]
    COMPILE --> PROMOTE["<span style='color:#000'>ArtifactManager<br/>.promote_if_better()</span>"]

    style DATA fill:#90caf9,stroke:#1565c0,color:#000
    style CHECK fill:#ffcc80,stroke:#ef6c00,color:#000
    style SMALL fill:#a5d6a7,stroke:#388e3c,color:#000
    style LARGE fill:#a5d6a7,stroke:#388e3c,color:#000
    style COMPILE fill:#ce93d8,stroke:#7b1fa2,color:#000
    style PROMOTE fill:#ce93d8,stroke:#7b1fa2,color:#000
```

The `search`/`summary`/`report` agents under `--mode triggered` do not go through
`_create_teleprompter()`: `_optimize_agent` builds `BootstrapFewShot` directly from
`DSPyAgentPromptOptimizer.optimization_settings`, a fixed configuration
(`max_bootstrapped_demos=8`, `max_labeled_demos=16`, `max_rounds=3`, `max_errors=10`) — not
scaled by training-set size.

Separately, `DSPyOptimizerRegistry` (`cogniverse_core.common.dspy_module_registry`) lets an
individual agent's `OptimizerConfig.optimizer_type` select a different DSPy optimizer class
(consumed by `DynamicDSPyMixin.create_optimizer`):

| `OptimizerType` | Mapped DSPy class | Status |
|---|---|---|
| `BOOTSTRAP_FEW_SHOT` | `dspy.BootstrapFewShot` | Wired; also the batch CLI default |
| `LABELED_FEW_SHOT` | `dspy.LabeledFewShot` | Wired |
| `BOOTSTRAP_FEW_SHOT_WITH_RANDOM_SEARCH` | `dspy.BootstrapFewShotWithRandomSearch` | Wired |
| `COPRO` | `dspy.COPRO` | Wired |
| `MIPRO_V2` | `dspy.MIPROv2` | Wired |
| `GEPA` | — | Enum value exists, no class registered — `get_optimizer_class` raises `ValueError` |
| `SIMBA` | — | Enum value exists, no class registered — `get_optimizer_class` raises `ValueError` |

`--mode simba` in `optimization_cli.py` compiles the
`QueryEnhancementAgent`'s module with the same `BootstrapFewShot`-based
`_create_teleprompter()`, not a `dspy.SIMBA` optimizer.
Selecting `GEPA` or `SIMBA` through this registry fails with a `ValueError` rather than silently falling back. (GEPA is
nonetheless invoked directly — bypassing this registry — by `--mode triggered`'s reflective
recompile for all-failure agents; see the reflective-recompile note under Stage 3.)

### Teacher/Student Pattern

Two independent mechanisms feed a teacher LM into `BootstrapFewShot`:

- **Batch CLI, via `LLMConfig.teacher`.** `simba`, `profile`, and `entity-extraction` pass
  `teacher_settings={"lm": teacher_lm_or_raise(llm_config)}` (the probed `teacher` endpoint) into
  `_create_teleprompter()`; `--mode triggered` resolves the same `llm_config.resolve_teacher()`
  once per run and threads it through `_optimize_agent(teacher_endpoint=...)` →
  `DSPyAgentPromptOptimizer.initialize_language_model(teacher_endpoint_config=...)`, which
  populates `optimization_settings["teacher_settings"]` for `_optimize_agent`'s own
  `BootstrapFewShot` call. `resolve_teacher()` returns an isolated copy of the centralized
  `teacher` endpoint, so every scheduled Argo compile bootstraps demonstrations from that
  endpoint. The role is optional for processes that do not optimize, but these modes require
  it: `resolve_teacher()` raises when it is absent and never substitutes the primary model.
- **Per-agent config, via `OptimizerConfig.teacher_settings`.** Default `{}`, forwarded
  verbatim into the DSPy optimizer constructor by `DynamicDSPyMixin.create_optimizer`
  (`**config.teacher_settings`). An operator sets it per agent — e.g.
  `{"teacher_settings": {"lm": <teacher LM>}}` via the agent config-update API
  (`api_mixin.py`) — for optimizer selections made through that path (e.g. an agent
  configured to run `MIPRO_V2` directly via `OptimizerConfig.optimizer_type`). Independent of
  `LLMConfig.teacher`/`resolve_teacher()` and of the batch CLI.

Either way, `BootstrapFewShot` bootstraps demonstrations from the teacher model while the
compiled module still runs on the agent's regular (smaller/faster) LM in production.

### Optimization Trigger Conditions

Trigger thresholds live in `AutomationRulesConfig` (`cogniverse_agents.routing.config`),
consumed by the annotation cycles in `quality_monitor_cli`, and
`QualityMonitor.QualityThresholds` (`cogniverse_runtime.quality_monitor`), consumed by
the quality-monitor Deployment — not by a live in-process RL loop:

| Config | Field | Default | Meaning |
|---|---|---|---|
| `OptimizationTriggersConfig` | `min_annotations_for_optimization` | 50 | Minimum annotations before an optimization run is worth submitting |
| `OptimizationTriggersConfig` | `optimization_improvement_threshold` | 0.05 | Minimum score improvement required to accept a candidate |
| `OptimizationTriggersConfig` | `optimization_gap_share` | 0.5 | Share of the gap between the served score and the metric's maximum that caps the required improvement; in (0, 1]; a tenant's routing config overrides it |
| `OptimizationTriggersConfig` | `optimization_skip_above_score` | 0.95 | Served score at or above which an optimization step skips its compile and reports `served_score_at_ceiling`; in (0, 1]; a tenant's routing config overrides it |
| `OptimizationTriggersConfig` | `min_days_between_optimizations` | 1 | Cooldown between optimization runs |
| `OptimizationTriggersConfig` | `enable_reflective_recompile` | True | Recompile an all-failure agent (empty positives trainset) with `dspy.GEPA` reflective prompt evolution instead of skipping; on for the three servable agents |
| `OptimizationTriggersConfig` | `min_reflective_failures` | 10 | Minimum rows in the post-split GEPA trainset (not the raw failing-row count) before a reflective recompile runs |
| `OptimizationTriggersConfig` | `reflective_max_metric_calls` | 60 | GEPA metric-call budget cap for a reflective recompile |
| `OptimizationTriggersConfig` | `cited_answer_accept_floor` | 0.95 | Share of written answers the citation check must accept; below it the quality monitor flags the answer writer `OPTIMIZE`; in (0, 1] |
| `FeedbackConfig` | `min_annotations_for_update` | 10 | Minimum new annotations in a polling cycle before triggering an optimizer update |
| `DegradedSearchConfig` | `window_minutes` | 15 | Minutes of gateway requests each degraded-search check of the quality monitor counts; the check runs once per window |
| `DegradedSearchConfig` | `share_threshold` | 0.25 | Share of a window's gateway requests that ran on a fallback at which the quality monitor warns; in (0, 1] |
| `DegradedSearchConfig` | `min_requests` | 20 | Fewest gateway requests in a window for a degraded-search warning |
| `QualityThresholds` | `golden_mrr_drop_pct` | 0.10 | Golden-set MRR drop that flags `OPTIMIZE` |
| `QualityThresholds` | `live_score_floor` | 0.5 | Live-traffic LLM-judge score floor that flags `OPTIMIZE` |
| `QualityThresholds` | `cited_answer_accept_floor` | 0.95 | Floor on the live score of the answer writer and of additions to an answer, set from the `OptimizationTriggersConfig` value of the same name |
| `QualityThresholds` | `min_samples_for_verdict` | 10 | Minimum live samples before a verdict is issued for an agent |

Each batch optimization run (see the diagram above) builds a `dspy.Example` trainset from
approved synthetic data and/or scored spans and compiles with the selected teleprompter.
`--mode triggered` holds out a ~25% tail of the labeled positives and turns the
human-flagged failures into known-bad probes, scores the currently-active baseline on
that probe set before it compiles (token-F1 to labels for `summary`/`report`,
reward for not reproducing a failing output; a label-free enum-validity check for `search`,
whose signature has no free-text label), skips the compile when that score is at or above
`optimization_skip_above_score`, and otherwise scores the compiled candidate on the same probes and
publishes **only a candidate that beats the baseline by the tenant's
`optimization_improvement_threshold`, or by `optimization_gap_share` of the gap left to the
maximum when that is less** — via
`ArtifactManager.promote_if_better(serve_versioned=True)`, which routes the win through
the canary state machine (`save_prompts_versioned` → canary → active) so the dispatcher's
per-request overlay serves it on the next dispatch. A losing candidate never touches live
traffic; it is recorded in the experiments ledger with `promoted=False` and a
`rejection_reason`. Every version is snapshotted, so `--mode rollback` restores a prior
one, and operators can still stage a manual canary via `promote_to_canary`.

For the answer writer `--mode triggered` compiles nothing: it picks worked examples from the
writer's own accepted answers (up to two of each answer shape, each reduced to the items it cites),
fills the shapes still short from the writer's rewrites of rejected answers, cuts them to what fits
the window the writer is served on, and promotes the writer carrying them through the same gate.
Its probes are held-out accepted answers (the candidate must still be accepted and still answer)
and held-out rejected ones (the candidate must be accepted without repeating the rejected
sentence). Every call runs on the LM that serves the writer.

**Reflective recompile for all-failure agents.** An agent whose scored rows are all failures has an
empty positives trainset, so `BootstrapFewShot` (which imitates good exemplars) has nothing to compile.
With `enable_reflective_recompile` (**on by default** for `search`/`summary`/`report`), the failing rows
are first split into a GEPA trainset and a held-out negatives slice (the same ~25% tail split used
elsewhere); only if that trainset has at least `min_reflective_failures` rows does `--mode triggered`
recompile the agent with `dspy.GEPA` (the threshold checks the post-split trainset, not the raw
failing-row count). GEPA's reflection LM then reads the failing rollouts plus a 5-argument feedback
metric that rewards a candidate for
**not** reproducing the recorded failing output (returning `ScoreWithFeedback(score, feedback)`), and it
proposes improved instructions within a `reflective_max_metric_calls` budget. The GEPA candidate goes
through the **same** `promote_if_better(serve_versioned=True)` gate scored on the held-out failures — it
must still clear the same required gain over the baseline to serve, otherwise it is rejected and
the base prompt is left byte-unchanged. An all-failure agent that cannot be improved keeps its base
prompt rather than getting a worse one.

---

## Stage 4: Evaluation

### Reference-Free Evaluators

For live traffic where ground truth isn't available, reference-free evaluators assess result quality:

- **Relevance** — does the result address the query intent?
- **Diversity** — are results covering different aspects/modalities?
- **Temporal Coverage** — for time-sensitive queries, are results well-distributed in time?
- **LLM-Based Assessment** — an LLM evaluates overall response quality

### Golden Dataset Comparison

When a curated golden dataset is available, standard IR metrics measure retrieval quality against known-good results.

### Routing-Specific Metrics

```mermaid
flowchart LR
    subgraph "Routing Spans from Telemetry"
        SP["<span style='color:#000'>cogniverse.routing spans<br/>(chosen_agent, confidence,<br/>reasoning, complexity, modality)</span>"]
    end

    subgraph "Classification"
        CL{"<span style='color:#000'>RoutingEvaluator classifies<br/>outcome from downstream<br/>agent spans</span>"}
        S["<span style='color:#000'>SUCCESS</span>"]
        F["<span style='color:#000'>FAILURE</span>"]
        A["<span style='color:#000'>AMBIGUOUS</span>"]
    end

    subgraph "Metrics"
        RA["<span style='color:#000'>Routing Accuracy<br/>successful / total</span>"]
        CC["<span style='color:#000'>Confidence Calibration<br/>Pearson(confidence, success)</span>"]
        PP["<span style='color:#000'>Per-Agent Precision<br/>TP / (TP + FP)</span>"]
        PR["<span style='color:#000'>Per-Agent Recall<br/>TP / (TP + FN)</span>"]
        PF["<span style='color:#000'>Per-Agent F1<br/>2PR / (P + R)</span>"]
        RL["<span style='color:#000'>Avg Routing Latency</span>"]
    end

    SP --> CL
    CL --> S & F & A
    S & F & A --> RA & CC & PP & PR & PF & RL

    style SP fill:#90caf9,stroke:#1565c0,color:#000
    style CL fill:#ffcc80,stroke:#ef6c00,color:#000
    style S fill:#a5d6a7,stroke:#388e3c,color:#000
    style F fill:#ffcccc,stroke:#c62828,color:#000
    style A fill:#ffcc80,stroke:#ef6c00,color:#000
    style RA fill:#ce93d8,stroke:#7b1fa2,color:#000
    style CC fill:#ce93d8,stroke:#7b1fa2,color:#000
    style PP fill:#ce93d8,stroke:#7b1fa2,color:#000
    style PR fill:#ce93d8,stroke:#7b1fa2,color:#000
    style PF fill:#ce93d8,stroke:#7b1fa2,color:#000
    style RL fill:#ce93d8,stroke:#7b1fa2,color:#000
```

| Metric | What It Measures |
|---|---|
| **Routing Accuracy** | Fraction of routing decisions that led to successful outcomes |
| **Confidence Calibration** | Pearson correlation between stated confidence and actual success rate |
| **Per-Agent Precision** | Per agent: TP / (TP + FP) — how often routing to this agent succeeds |
| **Per-Agent Recall** | Per agent: TP / (TP + FN) — currently degenerate: `RoutingEvaluator._calculate_per_agent_metrics` has no ground truth for "which agent should have been chosen," so `FN` is always 0 and recall is 1.0 whenever `TP > 0` |
| **Per-Agent F1** | Harmonic mean of precision and recall per agent — inherits the recall limitation above |
| **Avg Routing Latency** | Mean time for routing decision (ms) |

### IR Metrics Suite

Standard information retrieval metrics evaluated at multiple K values (1, 5, 10):

| Metric | Formula | Interpretation |
|---|---|---|
| **MRR** | `1 / (position + 1)` of first relevant result | How quickly the first good result appears |
| **NDCG@K** | `DCG / IDCG` with log₂ discount | Ranking quality considering position |
| **Precision@K** | `relevant_in_K / K` | Fraction of top-K results that are relevant |
| **Recall@K** | `relevant_in_K / total_relevant` | Fraction of all relevant results captured in top-K |
| **F1@K** | `2 × (P × R) / (P + R)` | Balanced precision-recall at K |
| **MAP** | Average precision across multiple queries | Overall retrieval effectiveness |

---

## Stage 5: Annotation Feedback Loop

The annotation pipeline turns low-confidence or failed agent decisions — for **every
agent type** (search, summary, report, gateway, routing, query_enhancement,
entity_extraction, profile_selection) — into human- and LLM-reviewed labels, persisted
as per-agent Phoenix span annotations (`{agent_type}_annotation`, so routing's is
`routing_annotation`). It is implemented as cooperating classes in
`cogniverse_agents.routing` — `AnnotationAgent`, `LLMAutoAnnotator`, `AnnotationQueue`,
and `AnnotationStorage` — plus two scheduled cycles in
`cogniverse_runtime.quality_monitor_cli`:

- `run_annotation_cycle` (`--annotation-cycle`, the `annotation-cycle` CronWorkflow, and
  a loop inside the quality-monitor Deployment): identifies spans needing review per agent
  type, drops already-annotated spans, caps at
  `optimization_triggers.max_annotations_per_cycle`, and POSTs the worklist to the
  tenant's queue, `POST /agents/annotations/queue/enqueue?tenant_id=<tenant>`. The "already-annotated" check
  (`AnnotationStorage.query_annotated_spans`) needs the tenant project's spans
  regardless of agent type, so `run_annotation_cycle` fetches that window once via
  `AnnotationStorage.fetch_project_spans` and passes the shared frame into every
  per-agent-type `query_annotated_spans(spans_df=...)` call instead of re-pulling the
  whole project per agent type; `run_annotation_feedback_cycle` does the same for its
  per-agent human-reviewed-annotation counts. That frame carries only
  `context.span_id`; `query_annotated_spans` then fetches the rows of the annotated
  spans alone, by id in batches of 200. Enqueue timestamps must include an
  ISO-8601 timezone offset; the queue normalizes them to UTC and records assignment,
  deadline, and completion timestamps in UTC.
- Reviewers work a tenant's queue over REST (`assign` / `complete`, each naming the
  tenant) or the web client;
  completion claims the request, persists the label durably, and only then marks it
  completed, so a telemetry outage leaves the item open for retry instead of losing the
  label, and of concurrent completions exactly one writes a label.

The worklist
lives in Redis, shared by every runtime process, and is re-derivable; the labels are
durable.

### End-to-End Flow

```mermaid
sequenceDiagram
    participant CYC as run_annotation_cycle
    participant PHX as Phoenix Telemetry
    participant AA as AnnotationAgent
    participant Q as AnnotationQueue
    participant HUM as Human Reviewer
    participant ST as AnnotationStorage

    CYC->>AA: identify_spans_needing_annotation(agent_type)
    AA->>PHX: get_spans(span name, lookback window)
    PHX-->>AA: agent spans
    AA-->>CYC: requests with priority
    CYC->>ST: query_annotated_spans(window)
    ST-->>CYC: already-annotated spans
    CYC->>Q: POST /agents/annotations/queue/enqueue
    HUM->>Q: assign(span_id, reviewer)
    Note over Q: SLA deadline set on assign:<br/>HIGH=4h, MEDIUM=24h, LOW=72h
    HUM->>Q: complete(span_id, label)
    Q->>ST: store_human_annotation(span_id, label, reasoning)
    ST->>PHX: add_annotation({agent_type}_annotation)
```

Routing decisions can also be pre-labelled by an LLM and then approved or
relabelled by a reviewer:

```mermaid
sequenceDiagram
    participant CLI as optimization_cli (llm-annotate)
    participant AA as AnnotationAgent
    participant LLM as LLMAutoAnnotator
    participant ST as AnnotationStorage
    participant HUM as Human Reviewer

    CLI->>AA: identify_spans_needing_annotation("routing")
    AA-->>CLI: requests not yet labelled
    CLI->>LLM: batch_annotate(max_annotations_per_batch)
    LLM-->>CLI: label, confidence, reasoning, requires_human_review
    CLI->>ST: store_llm_annotation(span_id, annotation)
    HUM->>ST: approve_llm_annotation(span_id) or store_human_annotation(...)
```

The reviewer acts through
`/admin/tenant/{tenant_id}/routing-decisions/{span_id}/approve` and `.../label`.
A label the LLM flagged for review cannot be approved, only replaced.

### Phoenix Telemetry Span Polling

`AnnotationAgent.identify_spans_needing_annotation(agent_type=...)` queries Phoenix for
the agent type's spans (the evaluator registry supplies the span name) over
`failure_lookback_hours` (default 24h), reads the canonical `input.value`/`output.value`
slots (legacy `attributes.routing` as fallback), caps output at `max_annotations_per_run`
(default 50). Thresholds come from `automation_rules.annotation_thresholds`:

| Priority | Spans selected |
|---|---|
| HIGH | failure with confidence below `confidence_threshold` (0.6); any confidence below `very_low_confidence` (0.3) |
| MEDIUM | other failures; ambiguous outcome; success with confidence below `confidence_threshold` |
| LOW | success with confidence from `boundary_low` (0.6) to `boundary_high` (0.75) |

Routing and gateway spans take their outcome from `RoutingEvaluator`; other agents'
from the span status. `IntervalConfig` declares the
cadences and the chart mirrors them (identity-tested in
`tests/charts/test_annotation_cronworkflows.py`): `annotation_interval_minutes`=30 → the
`annotation-cycle` CronWorkflow (and the sidecar's annotation loop), and
`feedback_interval_minutes`=15 → the `annotation-feedback` CronWorkflow.
`FeedbackConfig.poll_interval_minutes` additionally self-gates the feedback cycle via
config-store state, so scheduling it densely is safe.

### LLM Auto-Annotation

`--mode llm-annotate` labels up to `max_annotations_per_batch` (10) unlabelled
routing decisions per run with `LLMAutoAnnotator`, on the `llm_auto_annotator`
endpoint through LiteLLM:
- Examines: query content, routing decision, execution outcome
- Produces: `label`, `confidence`, `reasoning`, `suggested_correct_agent`, `requires_human_review`
- Uses low temperature (0.3) for consistency
- When uncertain, flags `requires_human_review: true`

### Annotation Storage

`AnnotationStorage` (per-agent-type; `RoutingAnnotationStorage` is its alias)
persists labels into Phoenix's annotation store under `{agent_type}_annotation` and joins
them back to spans in `query_annotated_spans`, reading span fields from the canonical
`input.value`/`output.value` slots. `FeedbackConfig.quality_map` maps labels to the
quality scores the feedback cycle writes into trigger datasets:

| Annotation Label | Quality score (`FeedbackConfig.quality_map`) |
|---|---|
| `correct` (generic) | 0.9 |
| `wrong` (generic) | 0.3 |
| `correct_routing` (legacy routing) | 0.9 |
| `wrong_routing` (legacy routing) | 0.3 |
| `ambiguous` | 0.6 |
| `insufficient_info` | 0.5 |

### Synthetic Reward Signal (bootstrap training data only)

`RoutingGenerator` (`cogniverse_synthetic.generators.routing`) produces `RoutingExperienceSchema`
records for **synthetic bootstrap training data**, not for live traffic: `routing_confidence`
and `search_quality` are drawn from `random.uniform(0.65, 0.95)` / `random.uniform(0.6, 0.9)`,
`agent_success = routing_confidence > 0.7`, and `user_satisfaction = search_quality *
random.uniform(0.9, 1.1)` when successful. The schema also declares a `reward: Optional[float]`
field, but no formula in the codebase currently computes it — it is populated only if a caller
sets it explicitly.

### Automatic Retraining Trigger

`run_annotation_feedback_cycle` (`quality_monitor_cli --annotation-feedback`, scheduled
by the `annotation-feedback` CronWorkflow; every tenant-scoped optimization cron takes
its tenant from `runtime.qualityMonitor.tenantId`, except the daily gateway pipeline
which deliberately runs against the `__system__` tenant) consumes these thresholds: per agent type it
counts human-reviewed annotations over `annotation_lookback_hours` and

- at `min_annotations_for_optimization` (default 50) submits the agent's compile
  workflow — search/summary/report get a `quality_map`-scored trigger dataset plus
  `--mode triggered`; query_enhancement→`simba`, entity_extraction→`entity-extraction`,
  profile_selection→`profile`;
- at `min_annotations_for_update` (default 10) gateway/routing get the cheaper
  `gateway-thresholds` recalibration (one submit covers both);
- `min_days_between_optimizations` is a per-agent cooldown and
  `poll_interval_minutes` a self-gate, both persisted in the config store
  (`optimization_loop` state), so the stateless cron is idempotent-safe.

This is the annotation-volume twin of the `QualityMonitor` quality-drop trigger (see
below); both submit Argo workflows through the same
`submit_argo_optimization_workflow` helper.

**One canonical tenant everywhere.** The runtime canonicalizes tenant ids
(`default` → `default:default`) before emitting spans and keying artifacts, so
every loop component normalizes the same way or it reads a parallel world real
traffic never touches: `AnnotationStorage` canonicalizes in its constructor,
both CLI entrypoints (`quality_monitor_cli`, `optimization_cli`) canonicalize
`--tenant-id`, and the cycle functions canonicalize at entry (loop state, Argo
parameters, trigger datasets). Workflow *labels* sanitize the `:` to `_` —
Kubernetes label values reject colons — while parameters keep the exact
canonical value.

### Spawned-Workflow Pod Wiring

The workflows both triggers spawn run `optimization_cli` in their own pod. That
pod is defined once, by the chart's shared `WorkflowTemplate`
`{release}-optimization-runner`
(`charts/cogniverse/templates/optimization-workflow-template.yaml`): image and
command, the `BACKEND_*` / `TELEMETRY_*` / `INFERENCE_SERVICE_URLS` /
`COGNIVERSE_INFERENCE_API_KEY` / `LLM_*` env, cpu+memory requests and limits,
the `config.json` mount, the devMode source mounts, and the workflow-level
`optimize-{{workflow.parameters.tenant-id}}` mutex that queues a tenant's
optimizations instead of stacking pods.

Every path submits a `Workflow` whose spec is a `workflowTemplateRef` at that
template plus its five arguments (`mode`, `tenant-id`, `lookback-hours`,
`agents`, `trigger-dataset`); none of them builds a container spec:

| Path | Entry point |
|---|---|
| manual | `POST /admin/tenant/{id}/optimize` (`routers/tenant.py`) |
| quality drop | `QualityMonitor.submit_optimization` |
| annotation volume | `run_annotation_feedback_cycle` |
| scheduled | the `agent-optimization` / `daily-gateway` CronWorkflow steps, via step-level `templateRef` |

`agents` and `trigger-dataset` default to `""` and are read only by
`--mode triggered` (and `--mode synthetic` for `agents`); the other modes
ignore them.

The chart's `cogniverse.optimizationWorkflowEnv` helper puts
`OPTIMIZATION_WORKFLOW_TEMPLATE` on every submitting pod (the runtime
Deployment, the quality-monitor Deployment, the annotation-feedback and
scheduled-distillation CronWorkflows).
`quality_monitor_cli._workflow_template_from_env` reads it once at the
entrypoint and passes the name down to
`run_annotation_feedback_cycle(workflow_template=…)` /
`QualityMonitor(workflow_template=…)` →
`submit_argo_optimization_workflow(workflow_template=…)`. With it unset,
`quality_monitor_cli.main` exits 2 rather than submitting Workflows that carry
no pod spec, and `submit_argo_optimization_workflow` raises `ValueError`.

---

## What Gets Stored in Telemetry

`GatewayAgent._emit_routing_span` writes the query to `input.value` and the decision as a
JSON object in `output.value` on every `cogniverse.routing` span, via `record_span_io`
(`libs/agents/cogniverse_agents/gateway_agent.py`). Consumers read the decision back with
`read_span_io(row)["output"]` (a dict):

| Attribute / `output.value` key | Type | Purpose |
|---|---|---|
| `input.value` | string | Original user query (truncated to 200 chars) |
| `output.value.chosen_agent` | string | Which agent was selected |
| `output.value.recommended_agent` | string | DSPy-recommended agent (same as chosen_agent for GatewayAgent) |
| `output.value.confidence` | float | Routing confidence score |
| `output.value.reasoning` | string | Routing decision rationale (truncated to 200 chars) |
| `output.value.complexity` | string | Query complexity classification |
| `output.value.modality` | string | Content modality (video, text, etc.) |
| `output.value.generation_type` | string | Generation type (search, qa, synthesis, etc.) |
| `output.value.fast_path_confidence_threshold` | float | Active gateway threshold this decision ran under (serving-state proof for the calibration loop) |
| `output.value.gliner_threshold` | float | Active GLiNER gate this decision ran under |
| `output.value.entity_extraction_failed` | bool | GLiNER did not answer for this decision |
| `output.value.router_decision` / `router_adapter_id` / `router_probabilities` | string / string / dict | The router's source decision |
| `output.value.steps_decision` / `steps_adapter_id` / `steps_several_probability` | string / string / float | Whether the request needs several steps |
| `output.value.wants_decision` / `wants_adapter_id` / `wants_answer_probability` | string / string / float | Whether it asks for a written answer |
| `output.value.form_decision` / `form_report_probability` / `form_summary_probability` | string / float / float | Whether it asks for a report, a summary or neither |
| `output.value.step_decision` / `step_adapter_id` / `step_agent` / `step_agent_probability` | string / string / string / float | Which agent, if any, takes a step on the found items; `step_adapter_id` is null when the router's base model answered |

`RoutingEvaluator` and `AnnotationAgent` additionally read `processing_time` and `context`
from the same `output.value` dict defensively (`.get(..., default)`) for forward
compatibility, but no current writer populates them — outcome (`SUCCESS`/`FAILURE`/`AMBIGUOUS`)
is *derived* by `RoutingEvaluator._classify_routing_outcome` from downstream agent spans, not
stored in `output.value` at write time.

`AnnotationStorage` attaches a `{agent_type}_annotation` annotation to the same span
(`libs/agents/cogniverse_agents/routing/annotation_storage.py`):

| Annotation field | Type | Purpose |
|---|---|---|
| `label` | enum | `correct_routing` / `wrong_routing` / `ambiguous` / `insufficient_info` |
| `score` | float | Annotator's confidence (1.0 for human annotations) |
| `metadata.reasoning` | string | Why this label was chosen |
| `metadata.annotator` | string | `"llm"`, or the human annotator id |
| `metadata.timestamp` | string (ISO, UTC offset) | When the annotation was written |
| `metadata.human_reviewed` | bool | Whether a human (not just the LLM) produced this annotation |
| `metadata.requires_review` | bool | Whether the LLM flagged this for human verification |
| `metadata.suggested_agent` | string | If `wrong_routing`: which agent should have been used |
| `metadata.approved_by` | string | Set by `approve_llm_annotation` when a human approves an LLM label |
| `metadata.approval_timestamp` | string (ISO, UTC offset) | When the LLM label was approved |

---

## Continuous Quality Monitoring

The Quality Monitor (`cogniverse_runtime.quality_monitor.QualityMonitor`) runs in its own Deployment (`cogniverse-quality-monitor`) and reaches the runtime over its Service DNS name, so a monitor crash never drops the runtime Service endpoints. It applies two independent evaluation strategies on a schedule and triggers Argo optimization workflows when quality falls below threshold.

### Dual Evaluation Strategy

```mermaid
flowchart TD
    subgraph "Quality Monitor (Deployment)"
        GM["<span style='color:#000'>Golden Set Eval<br/>every 2h</span>"]
        LT["<span style='color:#000'>Live Traffic Eval<br/>every 4h</span>"]
        THR{"<span style='color:#000'>Naive threshold:<br/>MRR dropped?<br/>Score below floor?</span>"}
        XGB{"<span style='color:#000'>XGBoost<br/>TrainingDecisionModel:<br/>is optimization<br/>worth running?</span>"}
    end

    PHX["<span style='color:#000'>Phoenix<br/>Telemetry</span>"]
    ARGO["<span style='color:#000'>Argo Workflow<br/>(triggered mode)</span>"]
    BASELINE["<span style='color:#000'>Phoenix Dataset<br/>Baselines</span>"]
    SKIP["<span style='color:#000'>Skip optimization<br/>(data/timing not ready)</span>"]

    GM -->|"eval results"| THR
    LT -->|"agent scores"| THR
    PHX -->|"Sample recent spans"| LT
    GM -->|"Update on improvement"| BASELINE

    THR -- "Yes: quality dropped" --> XGB
    THR -- "No: within threshold" --> XGB

    XGB -- "Confirms OPTIMIZE" --> ARGO
    XGB -- "Overrides OPTIMIZE to SKIP\n(low expected improvement)" --> SKIP
    XGB -- "Upgrades SKIP to OPTIMIZE\n(model staleness signal)" --> ARGO

    style GM fill:#a5d6a7,stroke:#388e3c,color:#000
    style LT fill:#90caf9,stroke:#1565c0,color:#000
    style THR fill:#ffcc80,stroke:#ef6c00,color:#000
    style XGB fill:#ce93d8,stroke:#7b1fa2,color:#000
    style PHX fill:#81d4fa,stroke:#0288d1,color:#000
    style ARGO fill:#ffcc80,stroke:#ef6c00,color:#000
    style BASELINE fill:#b0bec5,stroke:#546e7a,color:#000
    style SKIP fill:#b0bec5,stroke:#546e7a,color:#000
```

- **Golden set evaluation**: runs curated queries against the runtime API, scores with IR metrics (MRR, NDCG@K, Precision@5). When MRR improves, the baseline is updated in Phoenix. Each row names its modality (searched on the tenant's default profile for it) and its set; MRR, nDCG and P@5 are kept per set. Verdict flips to `OPTIMIZE` when the overall MRR or any one set's MRR drops ≥ `golden_mrr_drop_pct` (10%) from the stored baseline.
- **Live traffic evaluation**: samples recent spans from Phoenix (default: 20 per agent, `min_samples_for_verdict`=10 required before a verdict is issued), uses an LLM judge to assess quality. Verdict flips to `OPTIMIZE` when a per-agent score falls below `live_score_floor` (0.5) or degrades more than `golden_mrr_drop_pct` (10%) from that agent's baseline. The answer writer is not judged: every `cogniverse.cited_answer` span in the window is scored from its recorded `check` (1.0 accepted, 0.0 rejected), and its verdict flips to `OPTIMIZE` when the accepted share falls below `cited_answer_accept_floor` (0.95). A request whose answer got sentences added after further searches has two of these spans: its first answer, and the answer added to, over every hit the reply holds. The call that added the sentences is scored the same way as its own agent type, `answer_addition`, from its `cogniverse.answer_addition` span, against the same floor; its rows hold the whole call (the answer so far, what it lacked, the items read, `so_far`, the sentences and `missing`). No optimizer compiles `answer_addition` and the writer reads no strategies: additions below the floor store their trigger dataset, and a run is submitted only when it compiles another agent that is due or distils strategies that agent's serving agent reads. Its accepted answers are the trigger dataset's high-scoring rows and its rejected answers the low-scoring rows, each with the request, the items the writer read and what it wrote.
- **XGBoost `TrainingDecisionModel`**, once trained, then runs on every verdict (not only `OPTIMIZE` ones) and can move it either direction: override a naive `OPTIMIZE` down to `SKIP` when expected improvement is too low, or upgrade a naive `SKIP` up to `OPTIMIZE` when data volume/staleness signals warrant it. While it is untrained the threshold verdicts stand: whether there is enough data to train is each optimizer's population floor (lookback spans plus approved synthetic data), not a live-sample count.

The monitor also **grows the golden set** by promoting high-scoring live queries (score ≥ 0.8) into the curated evaluation dataset.

Once per `degraded_search.window_minutes` it also counts the gateway requests that ran on a fallback; a window at or above `share_threshold` with at least `min_requests` requests is logged and appended to the tenant's `quality-degraded-search-<tenant>` dataset.

CLI: `python -m cogniverse_runtime.quality_monitor_cli`
Helm: `runtime.qualityMonitor.enabled: true`

---

## Strategy Distillation

When `--mode triggered` optimization runs, it invokes the `StrategyLearner` after compiling DSPy modules. The learner distills reusable workflow strategies from the scored trigger dataset and stores them in Vespa memory for runtime retrieval.

### Two Distillation Paths

```mermaid
flowchart TD
    TDS["<span style='color:#000'>Trigger Dataset<br/>(scored spans)</span>"] --> PE["<span style='color:#000'>Path A:<br/>Pattern Extraction<br/>(statistical)</span>"]
    TDS --> LD["<span style='color:#000'>Path B:<br/>LLM Contrastive<br/>Distillation</span>"]

    PE --> STR["<span style='color:#000'>Strategy objects<br/>(org-level)</span>"]
    LD --> STR

    STR --> DEDUP["<span style='color:#000'>Jaccard deduplication<br/>(threshold: 0.9)</span>"]
    DEDUP --> MEM["<span style='color:#000'>Vespa Memory<br/>(type=strategy)</span>"]

    MEM --> AGT["<span style='color:#000'>Agent prompt context<br/>via get_strategies()</span>"]

    style TDS fill:#90caf9,stroke:#1565c0,color:#000
    style PE fill:#a5d6a7,stroke:#388e3c,color:#000
    style LD fill:#a5d6a7,stroke:#388e3c,color:#000
    style STR fill:#ffcc80,stroke:#ef6c00,color:#000
    style DEDUP fill:#b0bec5,stroke:#546e7a,color:#000
    style MEM fill:#ce93d8,stroke:#7b1fa2,color:#000
    style AGT fill:#81d4fa,stroke:#0288d1,color:#000
```

- **Pattern extraction** groups spans by agent, identifies keyword categories (temporal, object, action, comparison), and produces org-level strategies without LLM calls.
- **LLM contrastive distillation** pairs high-scoring and low-scoring traces per agent, feeds them to a DSPy `Predict` module to identify what made the difference. Requires `llm_config`.

Strategies are scoped at two levels:
- **Org-level**: shared across all users of the same org (org prefix from `tenant_id`, e.g., `"acme"` from `"acme:alice"`)
- **User-level**: per-`tenant_id` strategies for personalized behavior

Agents retrieve strategies at inference time via `MemoryAwareMixin.get_strategies(query)` in `cogniverse_agents.memory_aware_mixin`, which calls `StrategyLearner.get_strategies_for_agent()` and returns a formatted Markdown string for prompt injection. A strategy distilled from a scored agent type's trigger rows is stored for the agent that serves the type (`serving_agent`), the name that agent reads under. An agent class with `reads_strategies = False` (the writer, `CitedAnswerAgent`) reads none; `GatewayAgent`, which serves the `gateway` and `routing` types without a model call, holds no memory.

---

## Key Techniques Summary

| Technique | Category | Role in System |
|---|---|---|
| **DSPy ChainOfThought** | Prompt engineering | Entity-query generation with retry validation and explicit failure |
| **Observed confidence contract** | Data quality | Strict schema validation plus native routing/workflow confidence; unobserved generated records use the `0.0` review sentinel |
| **HITL Approval** | Data curation | Confidence-based auto-approval with rejection/regeneration cycle |
| **BootstrapFewShot** | Few-shot learning | Batch CLI's default optimizer for all agent types; `simba`/`profile`/`entity-extraction` scale by trainset size (<50 vs >=50 examples), `triggered` uses fixed settings |
| **DSPyOptimizerRegistry** | Optimizer selection | Per-agent `OptimizerConfig.optimizer_type`: BootstrapFewShot, LabeledFewShot, BootstrapFewShotWithRandomSearch, COPRO, MIPROv2 wired; GEPA/SIMBA unmapped |
| **Regression-Reject Gate** | Promotion safety | `ArtifactManager.promote_if_better` only writes artefacts when candidate ≥ baseline + min_improvement − tolerance; `--mode triggered` gates every compile through it with the tenant's `PromotionGate` (`optimization_improvement_threshold` capped by `optimization_gap_share` of the gap to the maximum) |
| **Canary Promotion** | Rollout safety | Stable per-request-seed routing between active/canary versions at a configurable traffic % |
| **Reference-Free Evaluation** | Quality assessment | Relevance, diversity, temporal coverage without ground truth |
| **IR Metrics Suite** | Retrieval evaluation | MRR, NDCG@K, Precision@K, Recall@K, MAP |
| **Confidence Calibration** | Model quality | Pearson correlation between confidence and actual success |
| **Phoenix Telemetry** | Observability | Span-level routing instrumentation with annotation support |
| **LLM Auto-Annotation** | Semi-automated labeling | Pre-screen routing decisions before human review |
| **Quality Monitor** | Continuous evaluation | Dual-strategy Deployment: golden set (2h) + live LLM judge (4h); triggers Argo on degradation |
| **XGBoost Training Decision Model** | Optimization gating | Once trained, the meta-model confirms, downgrades, or upgrades naive threshold verdicts based on data volume, model staleness, and expected improvement; untrained, it leaves them standing |
| **Strategy Distillation** | Knowledge transfer | Pattern + LLM contrastive distillation from traces into Vespa-stored strategies |
| **Two-Level Strategy Scoping** | Personalization | Org-level shared strategies + user-level personalized strategies via Mem0 |
