# Cogniverse Agents

**Layer:** Implementation
**Dependencies:** cogniverse-sdk, cogniverse-foundation, cogniverse-core, cogniverse-synthetic, cogniverse-vespa, cogniverse-evaluation

Agent implementations for routing, multi-modal search, and orchestration.

## Overview

The Agents package sits in the **Implementation Layer**, providing concrete agent implementations that power the Cogniverse platform. It includes routing agents with DSPy optimization, multi-modal search agents (video, image, document), and OrchestratorAgent for A2A orchestration. Every agent is described in [docs/modules/agents.md](../../docs/modules/agents.md).

Agents build on the base classes from `cogniverse-core`. Search agents use
the configured Vespa backends and query encoders from `cogniverse-vespa`.

## Package Structure

```text
cogniverse_agents/
├── __init__.py
├── gateway_agent.py         # A2A gateway entry point
├── orchestrator_agent.py    # Central A2A orchestration (OrchestratorAgent)
├── image_search_agent.py    # Image search with visual embeddings
├── document_agent.py        # Document retrieval agent
├── summarizer_agent.py      # Content summarization
├── audio_analysis_agent.py  # Audio content analysis
├── text_analysis_agent.py   # Text analysis agent
├── detailed_report_agent.py # Report generation
├── search_agent.py          # General search agent
├── search_plan_agent.py     # Plans a several-step request's further searches
├── cited_answer_agent.py    # Writes a cited answer from search hits
├── answer_support.py        # Checks answer sentences against cited items
├── query_enhancement_agent.py
├── entity_extraction_agent.py
├── profile_selection_agent.py
├── coding_agent.py          # Code generation with sandboxed execution
├── deep_research_agent.py
├── deep_synthesis_workflow.py
├── audit_explanation_agent.py
├── multimodal.py            # Keyframe injection for answering agents
├── background_memory_writes.py # Memory writes after the response
├── workflow_types.py
├── mixins/                  # RLMAwareMixin
├── memory_aware_mixin.py    # Memory integration (MemoryAwareMixin)
├── graph_bindable.py        # Shared knowledge-graph binding
├── adapter_loader.py        # Adapter (LoRA/fine-tune) loading utilities
├── citation_tracing_agent.py
├── contradiction_reconciliation_agent.py
├── cross_tenant_comparison_agent.py
├── federated_query_agent.py
├── kg_traversal_agent.py
├── knowledge_summarization_agent.py
├── multi_document_synthesis_agent.py
├── temporal_reasoning_agent.py
├── wiki/                   # Wiki schema and manager
├── workflow/               # Workflow state, intelligence, telemetry store
├── graph/                  # Knowledge-graph extraction and management
├── inference/              # RLM inference, instrumentation, evaluation
├── routing/                # Routing module
│   ├── dspy_routing_signatures.py  # DSPy routing signatures
│   ├── dspy_relationship_router.py # Relationship-based routing
│   ├── annotation_agent.py         # Annotation generation
│   ├── annotation_queue.py         # UTC-aware review queue
│   ├── annotation_storage.py       # Phoenix annotation persistence
│   ├── llm_auto_annotator.py       # Auto-annotation
│   ├── config.py                   # Automation-rule thresholds
│   ├── orchestration_annotation_storage.py, orchestration_evaluator.py
│   ├── relationship_extraction_tools.py
│   ├── profile_performance_optimizer.py  # Profile optimization
│   └── xgboost_meta_models.py      # XGBoost meta-models
├── search/                 # Search and reranking utilities
│   ├── service.py, vespa_query.py # Search execution and Vespa query building
│   ├── second_pass.py      # ColBERT second pass over text hits
│   ├── temporal_query.py   # Temporal query parsing
│   ├── rerank_service.py   # Reranking entry point
│   ├── hybrid_reranker.py  # Hybrid reranking
│   ├── multi_modal_reranker.py  # Multi-modal reranking
│   ├── learned_reranker.py      # Learned reranking
│   └── rerankers/          # Empty package
├── optimizer/              # DSPy optimization
│   ├── artifact_manager.py       # Versioned telemetry artifacts
│   ├── dspy_agent_optimizer.py  # DSPyAgentPromptOptimizer, DSPyAgentOptimizerPipeline
│   ├── signature_variants.py    # Served signature variants
│   ├── cited_answer_examples.py # Cited-answer training examples
│   ├── question_bank.py         # Recorded questions for optimization
│   ├── *_ground_truth.py        # Ground-truth builders
│   ├── ground_truth_blob.py, entity_self_consistency.py, example_selection.py
│   └── strategy_learner.py      # Learned strategy persistence
├── orchestrator/           # Orchestration utilities
│   └── sufficient_context_signature.py
└── approval/               # Approval workflows
```

## Key Modules

### Gateway Agent (`cogniverse_agents.gateway_agent`)

A2A entry point that classifies queries without an LM call (GLiNER, plus the router service when the tenant has it on) and routes a simple query to its execution agent, a several-step one to `search_plan_agent`, and the rest to `orchestrator_agent`:

**Key Classes:**
- `GatewayAgent`: query classification and route choice

### Video Search (see `cogniverse-vespa`)

Video search profiles and query encoders come from `cogniverse-vespa` and `cogniverse-core`; `search_agent.py` searches them.

**Profiles:**
- `video_embeddinggemma2_sv_chunk_30s` (default): described 30-second chunks over frames and audio (EmbeddingGemma 2)
- `video_embeddinggemma2_sv_chunk_6s`: 6-second chunks over frames and audio
- `video_colpali_smol500_mv_frame`: frame-level ColPali search, when the ColPali model is served

### Image Search Agent (`cogniverse_agents.image_search_agent`)

Searches the tenant's photo profile (default `image_embeddinggemma2_sv`; a multi-vector ColPali profile is ranked by MaxSim):

**Features:**
- Text-to-image search
- Hybrid search (BM25 + visual similarity)
- Image-to-image similarity search

### Document Agent (`cogniverse_agents.document_agent`)

Document search over the tenant's text profile and page-image profile:

**Features:**
- `visual`, `text`, `hybrid` and `auto` strategies
- ColBERT second pass over text hits, when configured

### OrchestratorAgent (`cogniverse_agents.orchestrator_agent`)

Central A2A entry point with DSPy-based multi-agent orchestration:

**Features:**
- DSPy planning via `OrchestrationModule`
- Agent discovery via `AgentRegistry`
- Parallel execution groups
- A2A calls to downstream agents
- Graceful error handling and result aggregation

### Summarizer Agent (`cogniverse_agents.summarizer_agent`)

Summarizes search results:

**Features:**
- `brief`, `comprehensive` and `bullet_points` summary types
- Key points and a maximum summary length
- Visual analysis of result keyframes

### Audio Analysis Agent (`cogniverse_agents.audio_analysis_agent`)

Search over the tenant's audio profile:

**Features:**
- Speech-to-text transcription
- `transcript`, `semantic`, `acoustic` and `hybrid` search modes
- Similar-audio search from a reference file

### Detailed Report Agent (`cogniverse_agents.detailed_report_agent`)

Report generation from search results:

**Features:**
- Executive summary, detailed findings, technical details and recommendations
- Visual analysis of result keyframes
- Confidence assessment
- Optional RLM synthesis

### Routing Module (`cogniverse_agents.routing`)

Comprehensive routing infrastructure:

**Components:**
- DSPy-based routing signatures (`dspy_routing_signatures.py`)
- Relationship-based routing (`dspy_relationship_router.py`)
- `AnnotationAgent`: finds agent decisions that need review
- `LLMAutoAnnotator`: Automatic annotation via LLM
- `TrainingDecisionModel`, `TrainingStrategyModel`, `FusionBenefitModel`: XGBoost models
- Profile performance optimization (`profile_performance_optimizer.py`)

### Search Module (`cogniverse_agents.search`)

Search and reranking utilities:

**Components:**
- `HybridReranker`: Combine multiple ranking signals
- `MultiModalReranker`: Cross-modal reranking
- `LearnedReranker`: ML-based reranking

## Installation

```bash
uv add cogniverse-agents
```

Or with pip:
```bash
pip install cogniverse-agents
```

## Dependencies

**Internal:**
- `cogniverse-sdk`: Backend interfaces
- `cogniverse-foundation`: Configuration and telemetry
- `cogniverse-core`: Base classes and registries
- `cogniverse-synthetic`: Synthetic data generation
- `cogniverse-vespa`: Vespa backends, schemas, and query encoders
- `cogniverse-evaluation`: Evaluation metrics and experiment tracking

**Optional local inference (`torch-local`):**
- `torch==2.8.0`
- `transformers==5.3.0`
- `colpali-engine==0.3.18`
- `sentence-transformers==5.3.0`
- `gliner==0.2.30`

**External (Optimization):**
- `xgboost==3.2.0`
- `scikit-learn==1.8.0`
- `scipy==1.17.1`

**External (NLP):**
- `spacy==3.8.14`
- `langextract==1.2.1`

**spaCy pipeline (installed separately):** relationship analysis loads
`en_core_web_sm`, which is not a package dependency. Without it,
`SpaCyDependencyAnalyzer` raises `SpaCyModelUnavailableError`. Install the
pinned wheel before enabling the feature:

```bash
pip install "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
```

In the workspace and the runtime images it comes from the root
`runtime-models` dependency group.

**External (Tracking):**
- `mlflow==3.11.1`

## Usage Examples

### OrchestratorAgent (Direct Use)

```python
from cogniverse_agents.orchestrator_agent import OrchestratorAgent, OrchestratorDeps, OrchestratorInput
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.utils import create_default_config_manager

config_manager = create_default_config_manager()

# Create orchestrator with agent registry
registry = AgentRegistry(tenant_id="acme:production", config_manager=config_manager)
orchestrator = OrchestratorAgent(
    deps=OrchestratorDeps(), registry=registry, config_manager=config_manager
)

# Execute multi-agent workflow — DSPy plans the pipeline automatically
result = await orchestrator.process(
    OrchestratorInput(
        query="show me videos about quantum computing",
        tenant_id="acme:production",
    )
)
```

### Image Search

```python
from pathlib import Path

from cogniverse_agents.image_search_agent import ImageSearchAgent, ImageSearchDeps, ImageSearchInput
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.utils import create_default_config_manager, get_config

config_manager = create_default_config_manager()
config = get_config(tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager)

deps = ImageSearchDeps(
    tenant_id="acme:production",
    vespa_endpoint="http://localhost:8080",
    image_profile="image_embeddinggemma2_sv",
    image_schema="image_embeddinggemma2_sv",
    encoder_config=config,
    schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
    config_manager=config_manager,
    backend_config={
        "url": "http://localhost",
        "port": 8080,
        "schema_name": "image_embeddinggemma2_sv",
        "backend": config.get("backend"),
    },
)
image_agent = ImageSearchAgent(deps=deps)

# Text-to-image search via the typed process() interface
result = await image_agent.process(ImageSearchInput(
    query="red sports car on mountain road",
    tenant_id="acme:production",
    limit=20,
))
for r in result.results:
    print(r.image_id, r.relevance_score)
```

### Multi-Agent Orchestration

```python
from cogniverse_agents.orchestrator_agent import OrchestratorAgent, OrchestratorDeps, OrchestratorInput
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.utils import create_default_config_manager

config_manager = create_default_config_manager()

# Create orchestrator with agent registry
registry = AgentRegistry(tenant_id="acme:production", config_manager=config_manager)
orchestrator = OrchestratorAgent(
    deps=OrchestratorDeps(), registry=registry, config_manager=config_manager
)

# Execute multi-agent workflow — DSPy plans the pipeline automatically
result = await orchestrator.process(
    OrchestratorInput(
        query="Find videos about neural networks and create a summary",
        tenant_id="acme:production",
    )
)
```

### A2A (Agent-to-Agent) Communication

```python
from cogniverse_agents.orchestrator_agent import OrchestratorAgent, OrchestratorDeps, OrchestratorInput
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.utils import create_default_config_manager
from cogniverse_foundation.telemetry.config import TelemetryConfig

config_manager = create_default_config_manager()
registry = AgentRegistry(tenant_id="acme:production", config_manager=config_manager)

# Initialize orchestrator with A2A registry. Its LM resolves from config.json
# llm_config (the orchestrator_agent override, else primary).
deps = OrchestratorDeps(telemetry_config=TelemetryConfig())
orchestrator = OrchestratorAgent(
    deps=deps, registry=registry, config_manager=config_manager
)

# Orchestrator routes and delegates via A2A protocol
result = await orchestrator.process(OrchestratorInput(
    query="Find and summarize videos about AI",
    tenant_id="acme:production",
))
```

### DSPy Optimization

```python
from cogniverse_agents.optimizer.dspy_agent_optimizer import (
    DSPyAgentPromptOptimizer,
    DSPyAgentOptimizerPipeline,
)

# DSPyAgentPromptOptimizer: optimizes prompts for individual agent predictors
optimizer = DSPyAgentPromptOptimizer(config={})

# DSPyAgentOptimizerPipeline: end-to-end optimization pipeline
# (See cogniverse_agents/optimizer/dspy_agent_optimizer.py for full API)
pipeline = DSPyAgentOptimizerPipeline()
```

## Multi-Modal Support

- **Video**: text-to-video search over chunk or frame profiles, with temporal ranges from the query
- **Image**: text-to-image and image-to-image search
- **Audio**: transcript, semantic and acoustic search
- **Document**: text and page-image search
- **Routing**: the gateway detects the modality and picks the agent

## Agent Architecture

### Hierarchy

```text
AgentBase (cogniverse_core.agents.base)
    └── A2AAgent (cogniverse_core.agents.a2a_agent)
        ├── GatewayAgent
        ├── OrchestratorAgent (+ MemoryAwareMixin)
        ├── ImageSearchAgent
        ├── DocumentAgent (+ MemoryAwareMixin)
        ├── AudioAnalysisAgent
        ├── SummarizerAgent (+ MemoryAwareMixin)
        └── DetailedReportAgent (+ RLMAwareMixin, MemoryAwareMixin)

# TextAnalysisAgent is not an A2AAgent: A2AEndpointsMixin, DynamicDSPyMixin,
# TenantAwareAgentMixin, MemoryAwareMixin and others
```

### A2A Protocol

Agents communicate using the A2A (Agent-to-Agent) protocol:
- **Structured Messaging**: Type-safe message passing
- **Result Aggregation**: Combine results from multiple agents
- **Error Handling**: Graceful error propagation
- **Context Sharing**: Shared context across agents

## Architecture Position

```text
Foundation Layer:
  cogniverse-sdk → cogniverse-foundation
    ↓
Core Layer:
  cogniverse-core, cogniverse-evaluation
    ↓
Implementation Layer:
  cogniverse-agents ← YOU ARE HERE
  cogniverse-vespa (backend implementation)
  cogniverse-synthetic (data generation)
    ↓
Application Layer:
  cogniverse-runtime (FastAPI runtime)
```

## Development

```bash
# Install in editable mode
cd libs/agents
uv pip install -e .

# Run tests
uv run pytest tests/agents/ tests/routing/ -v --tb=long

# Run specific agent tests
uv run pytest tests/agents/unit/test_orchestrator_agent.py -v --tb=long

# Static checks
uv run ruff check libs/agents/cogniverse_agents tests/agents tests/routing
uv run ruff format --check libs/agents/cogniverse_agents tests/agents tests/routing
```

## Testing

The agents package includes:
- Unit tests for individual agents
- Integration tests with Vespa backend
- DSPy optimization tests
- A2A protocol tests
- Multi-agent orchestration tests
- Multi-modal search tests
- Routing accuracy tests

## Performance

Latency and quality depend on the configured language-model and Vespa
endpoints, active search profiles, and deployment resources. Use the
evaluation and telemetry workflows in `docs/modules/evaluation.md` and
`docs/modules/telemetry.md` to measure the deployed system.

## Optimization

### Caching
- Keyframe images (LRU)
- Optimization artefacts (TTL)

### Parallelization
- Concurrent agent execution
- Batch processing
- Async I/O

### Model Optimization
- DSPy prompt optimization
- XGBoost training-decision models

## License

MIT
