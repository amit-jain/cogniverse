# Tutorial: Creating a Custom Agent

This tutorial walks you through creating a custom agent from scratch, covering type-safe generics, A2A protocol integration, DSPy modules, and testing.

---

## Table of Contents

1. [Overview](#overview)
2. [Step 1: Define Input/Output Types](#step-1-define-inputoutput-types)
3. [Step 2: Define Dependencies](#step-2-define-dependencies)
4. [Step 3: Create the Agent Class](#step-3-create-the-agent-class)
5. [Step 4: Implement the Process Method](#step-4-implement-the-process-method)
6. [Step 5: Add DSPy Module](#step-5-add-dspy-module)
7. [Step 6: Register the Agent](#step-6-register-the-agent)
8. [Step 7: Write Tests](#step-7-write-tests)
9. [Complete Example](#complete-example)
10. [Real-World Examples](#real-world-examples)
11. [Next Steps](#next-steps)

---

## Overview

Cogniverse agents are built on a type-safe foundation:

```mermaid
flowchart TB
    AgentBase["<span style='color:#000'><b>AgentBase[InputT, OutputT, DepsT]</b><br/>Generic base class</span>"]
    A2AAgent["<span style='color:#000'><b>A2AAgent[InputT, OutputT, DepsT]</b><br/>A2A protocol + DSPy</span>"]
    YourAgent["<span style='color:#000'><b>YourCustomAgent</b><br/>Your implementation</span>"]

    AgentBase --> A2AAgent --> YourAgent

    style AgentBase fill:#90caf9,stroke:#1565c0,color:#000
    style A2AAgent fill:#ce93d8,stroke:#7b1fa2,color:#000
    style YourAgent fill:#a5d6a7,stroke:#388e3c,color:#000
```

### Agent Creation Flowchart

```mermaid
flowchart TB
    Start(["<span style='color:#000'>Start: New Agent Needed</span>"]) --> DefineTypes

    subgraph Types["<span style='color:#000'>Step 1: Define Types</span>"]
        DefineTypes["<span style='color:#000'>Define Input Type<br/>extends AgentInput</span>"] --> DefineOutput["<span style='color:#000'>Define Output Type<br/>extends AgentOutput</span>"]
        DefineOutput --> DefineDeps["<span style='color:#000'>Define Dependencies<br/>extends AgentDeps</span>"]
    end

    DefineDeps --> CreateClass

    subgraph Class["<span style='color:#000'>Step 2: Create Agent Class</span>"]
        CreateClass["<span style='color:#000'>Create Agent Class<br/>extends A2AAgent</span>"] --> SetMetadata["<span style='color:#000'>Create A2AAgentConfig<br/>with name, capabilities</span>"]
        SetMetadata --> ChooseMixins{"<span style='color:#000'>Need Mixins?</span>"}
        ChooseMixins -->|Memory| AddMemory["<span style='color:#000'>Add MemoryAwareMixin</span>"]
        ChooseMixins -->|DSPy| AddDSPy["<span style='color:#000'>Add DynamicDSPyMixin</span>"]
        ChooseMixins -->|Health| AddHealth["<span style='color:#000'>Add HealthCheckMixin</span>"]
        ChooseMixins -->|None| SkipMixins["<span style='color:#000'>Skip</span>"]
        AddMemory --> ImplementProcess
        AddDSPy --> ImplementProcess
        AddHealth --> ImplementProcess
        SkipMixins --> ImplementProcess
    end

    ImplementProcess["<span style='color:#000'>Implement Process</span>"] --> DSPy

    subgraph Process["<span style='color:#000'>Step 3: Implement Process</span>"]
        DSPy{"<span style='color:#000'>Use DSPy?</span>"}
        DSPy -->|Yes| CreateSignature["<span style='color:#000'>Create DSPy Signature</span>"]
        CreateSignature --> CreateModule["<span style='color:#000'>Create DSPy Module</span>"]
        CreateModule --> CallModule["<span style='color:#000'>Call Module in process()</span>"]
        DSPy -->|No| DirectImpl["<span style='color:#000'>Direct Implementation</span>"]
        CallModule --> ReturnOutput
        DirectImpl --> ReturnOutput["<span style='color:#000'>Return OutputT</span>"]
    end

    ReturnOutput --> Register

    subgraph Deploy["<span style='color:#000'>Step 4: Register & Test</span>"]
        Register["<span style='color:#000'>Register in AgentRegistry</span>"] --> WriteTests["<span style='color:#000'>Write Unit Tests</span>"]
        WriteTests --> Integration["<span style='color:#000'>Integration Test</span>"]
    end

    Integration --> Done(["<span style='color:#000'>Agent Ready</span>"])

    style Types fill:#90caf9,stroke:#1565c0,color:#000
    style Class fill:#ffcc80,stroke:#ef6c00,color:#000
    style Process fill:#ce93d8,stroke:#7b1fa2,color:#000
    style Deploy fill:#a5d6a7,stroke:#388e3c,color:#000
```

By the end of this tutorial, you'll have created a `SummarizationAgent` that:

- Accepts text content and summarization parameters

- Uses a DSPy module for LLM-driven summarization

- Returns structured summaries with confidence scores

- Is fully type-safe with IDE autocomplete support

---

## Step 1: Define Input/Output Types

First, define what your agent receives and returns. These must extend `AgentInput` and `AgentOutput`.

```python
# libs/agents/cogniverse_agents/summarization/types.py

from cogniverse_core.agents.base import AgentInput, AgentOutput
from pydantic import Field
from typing import Optional, List

class SummarizationInput(AgentInput):
    """Input for summarization agent."""

    content: str = Field(..., description="Text content to summarize")
    max_length: int = Field(default=200, description="Maximum summary length")
    style: str = Field(default="concise", description="Summary style: concise, detailed, bullet")
    focus_topics: Optional[List[str]] = Field(default=None, description="Topics to focus on")

class SummarizationOutput(AgentOutput):
    """Output from summarization agent."""

    summary: str = Field(..., description="Generated summary")
    key_points: List[str] = Field(default_factory=list, description="Key points extracted")
    confidence: float = Field(default=0.0, description="Confidence score 0-1")
    word_count: int = Field(default=0, description="Summary word count")
    style_used: str = Field(default="", description="Style applied")
    error: Optional[str] = Field(default=None, description="Error message if processing failed")
```

`★ Insight ─────────────────────────────────────`
- `AgentInput` and `AgentOutput` are Pydantic models that provide automatic validation
- Using `Field(...)` makes fields required; `Field(default=...)` makes them optional
- Type annotations enable IDE autocomplete throughout your agent code
`─────────────────────────────────────────────────`

---

## Step 2: Define Dependencies

Dependencies are services your agent needs (LLMs, backends, other agents). They're injected at runtime.

```python
# libs/agents/cogniverse_agents/summarization/types.py (continued)

from cogniverse_core.agents.base import AgentDeps
from pydantic import ConfigDict
from typing import Optional, Any
import dspy

class SummarizationDeps(AgentDeps):
    """Dependencies for summarization agent."""

    lm: Optional[dspy.LM] = None  # DSPy language model
    config_manager: Optional[Any] = None  # For configuration access
    telemetry_manager: Optional[Any] = None  # For tracing

    model_config = ConfigDict(arbitrary_types_allowed=True)  # Allow dspy.LM type
```

`★ Insight ─────────────────────────────────────`
- Dependency fields CAN be optional (like `lm`, `config_manager`). Note: `tenant_id` arrives per-request in the A2A task payload, not at agent construction time
- Use Pydantic v2 `model_config = ConfigDict(arbitrary_types_allowed=True)` for non-Pydantic types like `dspy.LM`
- This pattern allows easy mocking in tests
`─────────────────────────────────────────────────`

---

## Step 3: Create the Agent Class

Now create the agent class extending `A2AAgent` with your generic types.

```python
# libs/agents/cogniverse_agents/summarization/agent.py

from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_agents.summarization.types import (
    SummarizationInput,
    SummarizationOutput,
    SummarizationDeps
)

class SummarizationAgent(A2AAgent[SummarizationInput, SummarizationOutput, SummarizationDeps]):
    """
    Agent that summarizes text content using LLM.

    Supports multiple styles: concise, detailed, bullet points.
    """

    def __init__(self, deps: SummarizationDeps, port: int = 8003):
        """
        Initialize summarization agent.

        Args:
            deps: Typed dependencies (tenant_id arrives per-request, not here)
            port: A2A server port

        Raises:
            TypeError: If deps is not SummarizationDeps
            ValidationError: If deps fails Pydantic validation
        """
        # Create A2A config
        a2a_config = A2AAgentConfig(
            agent_name="summarization_agent",
            agent_description="Summarizes text content with configurable styles",
            capabilities=["text_summarization", "key_point_extraction"],
            port=port,
            version="1.0.0"
        )

        # Initialize DSPy module first
        self.summarization_module = None
        self._init_dspy_module()

        # Initialize A2A base with config and DSPy module
        super().__init__(deps=deps, config=a2a_config, dspy_module=self.summarization_module)

    def _init_dspy_module(self):
        """Initialize DSPy module for summarization."""
        # We'll implement this in Step 5
        pass
```

`★ Insight ─────────────────────────────────────`
- The type parameters `[SummarizationInput, SummarizationOutput, SummarizationDeps]` enable full type safety
- `A2AAgentConfig` contains agent metadata: name, description, capabilities, port, version
- `deps` is REQUIRED (not optional) and must include `tenant_id` for multi-tenancy
- DSPy module is initialized before calling `super().__init__()` and passed to A2A base
`─────────────────────────────────────────────────`

---

## Step 4: Implement the Process Method

Agents use a two-method pattern for processing:

- `_process_impl()` - Core logic (you implement this)

- `process()` - Public API that supports streaming (inherited from base)

The base class `process()` method handles:

- Dict-to-typed-input conversion

- Streaming vs non-streaming routing

- Input validation

```python
# libs/agents/cogniverse_agents/summarization/agent.py (continued)

from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_agents.summarization.types import (
    SummarizationInput,
    SummarizationOutput,
    SummarizationDeps
)
import logging

logger = logging.getLogger(__name__)

class SummarizationAgent(A2AAgent[SummarizationInput, SummarizationOutput, SummarizationDeps]):
    """Agent that summarizes text content using LLM."""

    def __init__(self, deps: SummarizationDeps, port: int = 8003):
        """Initialize summarization agent with typed dependencies."""
        # Create A2A config
        a2a_config = A2AAgentConfig(
            agent_name="summarization_agent",
            agent_description="Summarizes text content with configurable styles",
            capabilities=["text_summarization", "key_point_extraction"],
            port=port,
            version="1.0.0"
        )

        # Initialize DSPy module
        self.summarization_module = None
        self._init_dspy_module()

        # Initialize A2A base
        super().__init__(deps=deps, config=a2a_config, dspy_module=self.summarization_module)

    def _init_dspy_module(self):
        """Initialize DSPy module."""
        pass  # Implemented in Step 5

    async def _process_impl(self, input: SummarizationInput) -> SummarizationOutput:
        """
        Core processing logic. Override this method (not process()).

        Args:
            input: SummarizationInput with content and parameters

        Returns:
            SummarizationOutput with summary and metadata
        """
        logger.info(f"Summarizing {len(input.content)} chars with style={input.style}")

        # Validate input
        if not input.content.strip():
            return SummarizationOutput(
                summary="",
                key_points=[],
                confidence=0.0,
                word_count=0,
                style_used=input.style,
                error="Empty content provided"
            )

        # Generate summary using DSPy module
        try:
            result = self._generate_summary(
                content=input.content,
                max_length=input.max_length,
                style=input.style,
                focus_topics=input.focus_topics
            )

            return SummarizationOutput(
                summary=result["summary"],
                key_points=result["key_points"],
                confidence=result["confidence"],
                word_count=len(result["summary"].split()),
                style_used=input.style
            )

        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return SummarizationOutput(
                summary="",
                key_points=[],
                confidence=0.0,
                word_count=0,
                style_used=input.style,
                error=str(e)
            )

    def _generate_summary(
        self,
        content: str,
        max_length: int,
        style: str,
        focus_topics: list | None
    ) -> dict:
        """Generate summary using DSPy module."""
        # Placeholder - implemented in Step 5
        return {
            "summary": content[:max_length] + "...",
            "key_points": ["Point 1", "Point 2"],
            "confidence": 0.85
        }
```

### Calling the Agent

```python
# Standard call (returns SummarizationOutput)
result = await agent.process(input)
print(result.summary)

# With dict input (auto-converted to SummarizationInput)
result = await agent.process({"content": "...", "max_length": 100})

# Streaming call (returns AsyncGenerator; process() is a coroutine, so await it first)
async for event in await agent.process(input, stream=True):
    if event["type"] == "status":
        print(f"Status: {event['message']}")
    elif event["type"] == "final":
        print(f"Result: {event['data']}")
```

`★ Insight ─────────────────────────────────────`
- Override `_process_impl()` not `process()` - the base handles streaming/validation
- `process()` accepts both typed inputs and dicts (auto-converts)
- Use `stream=True` for progressive results (OpenAI-style streaming API)
- Logging is crucial for debugging agent behavior in production
`─────────────────────────────────────────────────`

### Adding Streaming Support (Optional)

Call `self.emit_progress()` from within `_process_impl()` to emit streaming events.
When `stream=False`, these calls are no-ops. When `stream=True`, the base class
runs `_process_impl()` concurrently and yields progress events as they arrive:

```python
class SummarizationAgent(A2AAgent[...]):
    async def _process_impl(self, input: SummarizationInput) -> SummarizationOutput:
        self.emit_progress("analysis", "Analyzing content...")
        key_points = self._extract_key_points(input.content)
        self.emit_progress("analysis", "Content analyzed",
                          data={"key_points": key_points})

        self.emit_progress("summarization", "Generating summary...")
        summary = await self._generate(input.content, key_points)
        return SummarizationOutput(summary=summary, key_points=key_points)
```

No separate streaming method needed. The base class `_stream_with_progress()` handles
yielding events from `emit_progress()` followed by the final result.

---

## Step 5: Add DSPy Module

DSPy modules enable LLM-driven logic with automatic optimization.

```python
# libs/agents/cogniverse_agents/summarization/dspy_module.py

import dspy
from typing import List

class SummarizationSignature(dspy.Signature):
    """Generate a summary of the provided content."""

    content: str = dspy.InputField(desc="Text content to summarize")
    max_length: int = dspy.InputField(desc="Maximum summary length in words")
    style: str = dspy.InputField(desc="Summary style: concise, detailed, bullet")
    focus_topics: str = dspy.InputField(desc="Comma-separated topics to focus on, or 'none'")

    summary: str = dspy.OutputField(desc="Generated summary")
    key_points: str = dspy.OutputField(desc="Comma-separated key points")
    confidence: float = dspy.OutputField(desc="Confidence score 0-1")

class SummarizationModule(dspy.Module):
    """DSPy module for text summarization."""

    def __init__(self):
        super().__init__()
        self.summarize = dspy.ChainOfThought(SummarizationSignature)

    def forward(
        self,
        content: str,
        max_length: int = 200,
        style: str = "concise",
        focus_topics: List[str] | None = None
    ) -> dspy.Prediction:
        """
        Generate summary using chain-of-thought reasoning.

        Args:
            content: Text to summarize
            max_length: Max words in summary
            style: Summary style
            focus_topics: Topics to emphasize

        Returns:
            DSPy Prediction with summary, key_points, confidence
        """
        topics_str = ",".join(focus_topics) if focus_topics else "none"

        result = self.summarize(
            content=content,
            max_length=max_length,
            style=style,
            focus_topics=topics_str
        )

        return result
```

Now integrate the module into the agent:

```python
# libs/agents/cogniverse_agents/summarization/agent.py (update _init_dspy_module)

from cogniverse_agents.summarization.dspy_module import SummarizationModule
import dspy

class SummarizationAgent(A2AAgent[SummarizationInput, SummarizationOutput, SummarizationDeps]):
    # ... existing code ...

    def _init_dspy_module(self):
        """Initialize DSPy module."""
        self.summarization_module = SummarizationModule()

        # Note: DSPy LM is scoped per-call via dspy.context(lm=...), not globally.
        # Use create_dspy_lm() from cogniverse_foundation.config.llm_factory
        # Example: lm = create_dspy_lm(llm_endpoint_config)
        #          with dspy.context(lm=lm): module(query=...)

    def _generate_summary(
        self,
        content: str,
        max_length: int,
        style: str,
        focus_topics: list | None
    ) -> dict:
        """Generate summary using DSPy module."""
        result = self.summarization_module(
            content=content,
            max_length=max_length,
            style=style,
            focus_topics=focus_topics
        )

        # Parse key points from comma-separated string
        key_points = [p.strip() for p in result.key_points.split(",") if p.strip()]

        return {
            "summary": result.summary,
            "key_points": key_points,
            "confidence": float(result.confidence)
        }
```

`★ Insight ─────────────────────────────────────`
- `dspy.Signature` defines the LLM's input/output contract declaratively
- `dspy.ChainOfThought` adds reasoning steps before generating output
- DSPy modules can be optimized with training data to improve performance
`─────────────────────────────────────────────────`

---

## Step 6: Register the Agent

Register your agent so it can be discovered and routed to.

```python
# libs/agents/cogniverse_agents/summarization/__init__.py

from cogniverse_agents.summarization.agent import SummarizationAgent
from cogniverse_agents.summarization.types import (
    SummarizationInput,
    SummarizationOutput,
    SummarizationDeps
)

__all__ = [
    "SummarizationAgent",
    "SummarizationInput",
    "SummarizationOutput",
    "SummarizationDeps"
]
```

```python
# libs/agents/cogniverse_agents/__init__.py (add to existing exports)

from cogniverse_agents.summarization import (
    SummarizationAgent,
    SummarizationInput,
    SummarizationOutput,
    SummarizationDeps
)
```

Register in the agent registry:

```python
# Usage: Register at startup
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.common.agent_models import AgentEndpoint

registry = AgentRegistry(tenant_id="your_org:production", config_manager=config_manager)

# Register agent endpoint (not the class)
agent = AgentEndpoint(
    name="summarization_agent",
    url="http://localhost:8003",
    capabilities=["text_summarization", "key_point_extraction"],
    health_endpoint="/health",
    process_endpoint="/process"
)
registry.register_agent(agent)

# The agent is now discoverable
agents = registry.list_agents()
# -> ["summarization_agent", ...]

# Get specific agent
agent_endpoint = registry.get_agent("summarization_agent")
# -> AgentEndpoint(name="summarization_agent", url="http://localhost:8003", ...)
```

Agents running as standalone services can also self-register via the runtime HTTP API at startup:

```python
import httpx

httpx.post(
    "http://runtime-host/agents/register",
    json={
        "name": "summarization_agent",
        "url": "http://localhost:8003",
        "capabilities": ["text_summarization", "key_point_extraction"],
        "health_endpoint": "/health",
        "process_endpoint": "/tasks/send",
        "description": "Summarises a text into its key points.",
    },
)
```

The runtime dispatches to agents via `POST /agents/{agent_name}/process`. An agent it holds no class for, registered at its own address, is sent the task, whatever capabilities it is registered with, as `POST {url}{process_endpoint}` with the JSON body `{"agent_name", "query", "context"}` and answers with a JSON object. Its host and port must be on the allow-list in `configs/agent_policies/registered_agents.yaml`, and its `description` is what lets the router name it for a step of a planned request ([Agents registered at their own address](../modules/runtime.md#agents-registered-at-their-own-address)).

To have the gateway route a source's queries to the agent, register it with the source in `modalities` and the capability of the form of reply it gives (`retrieval` for search hits, `summarization` for a summary, `detailed_report` for a report), then name it in the tenant's routing configuration (`route_agents`, e.g. `{"document:raw_results": "summary_agent"}`, saved with `PUT /admin/config/sections/routing`; [routing.md](../modules/routing.md), **Simple routes**). The task's `context` carries the request context with `tenant_id`, the source as `modality` and the number of items to find as `top_k`, for a routed request and for a search beside the routed source alike; a report written from a planned search's hits carries `search_results` and no `modality`. The agent replies in the shape of the built-in agent of the route: a search with `results` and `results_count`, a report with `message`, `result` and `grounding`.

The capabilities `search_planning` and `cited_answer` name the planner and the answer writer of a planned request. An agent registered at its own address with one of them is chosen when the tenant's routing configuration names it (`capability_agents`, e.g. `{"search_planning": "summary_planner"}`, saved with `PUT /admin/config/sections/routing`) or no configured agent declares the capability; it is never offered as a step agent.

A planner is sent the request as `query` and, in `context`, what the runtime's own planner reads; it answers with what the person wants and the further searches:

```json
{"agent_name": "summary_planner",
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

`wants` is `list` (the items are the reply) or `written` (an answer is written from them). Each search names one of `sources`; a search in another source, one already in `searched`, or one past the fourth is not run.

A writer is sent the request and the items, numbered from 1 in order; it answers with sentences that each cite the items they rest on:

```json
{"agent_name": "summary_writer",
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

A sentence that cites nothing or an item it was not sent fails the answer whole: the reply keeps the hits and says why (`written.reason`). `missing` names the part of the request the items do not answer; a `missing` has the request searched again. After those searches a writer whose answer has sentences is sent them as `answer_so_far`, what they lack as `lacking`, and only the items found since: it answers with the sentences those items add, each citing them, and `"so_far": "contradicted"` in place of any sentence when an item states the opposite of the answer so far, after which it is sent every item for a whole answer. Reply within `budget_s` seconds or the agent's registered `timeout`, whichever is shorter ([routing.md](../modules/routing.md), **The planner and the answer writer**).

---

## Step 7: Write Tests

Test your agent thoroughly.

```python
# tests/agents/unit/test_summarization_agent.py

import pytest
from cogniverse_agents.summarization.agent import SummarizationAgent
from cogniverse_agents.summarization.types import (
    SummarizationInput,
    SummarizationOutput,
    SummarizationDeps
)

class TestSummarizationAgent:
    """Tests for SummarizationAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent instance (no tenant_id — it's per-request)."""
        deps = SummarizationDeps()
        return SummarizationAgent(deps=deps)

    @pytest.fixture
    def sample_input(self):
        """Create sample input."""
        return SummarizationInput(
            content="Machine learning is a subset of artificial intelligence. "
                    "It enables computers to learn from data without explicit programming. "
                    "Common techniques include neural networks and decision trees.",
            max_length=50,
            style="concise"
        )

    @pytest.mark.asyncio
    async def test_process_returns_output(self, agent, sample_input):
        """Test that process returns SummarizationOutput."""
        result = await agent.process(sample_input)

        assert isinstance(result, SummarizationOutput)
        assert result.summary != ""
        assert result.style_used == "concise"

    @pytest.mark.asyncio
    async def test_empty_content_returns_error(self, agent):
        """Test that empty content returns error output."""
        input = SummarizationInput(content="", max_length=100, style="concise")
        result = await agent.process(input)

        assert result.summary == ""
        assert result.error == "Empty content provided"

    @pytest.mark.asyncio
    async def test_key_points_extracted(self, agent, sample_input):
        """Test that key points are extracted."""
        result = await agent.process(sample_input)

        assert isinstance(result.key_points, list)

    def test_agent_name(self, agent):
        """Test agent has correct name."""
        assert agent.agent_name == "summarization_agent"

    def test_capabilities(self, agent):
        """Test agent advertises capabilities."""
        assert "text_summarization" in agent.capabilities
        assert "key_point_extraction" in agent.capabilities
```

Run the tests:

```bash
uv run pytest tests/agents/unit/test_summarization_agent.py -v
```

---

## Complete Example

Here's the complete agent in one file for reference:

```python
# libs/agents/cogniverse_agents/summarization/agent.py

import logging
from typing import List, Optional

import dspy
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentInput, AgentOutput, AgentDeps
from pydantic import Field, ConfigDict

logger = logging.getLogger(__name__)
# ============ Types ============

class SummarizationInput(AgentInput):
    """Input for summarization agent."""
    content: str = Field(..., description="Text content to summarize")
    max_length: int = Field(default=200, description="Maximum summary length")
    style: str = Field(default="concise", description="Summary style")
    focus_topics: Optional[List[str]] = Field(default=None, description="Topics to focus on")

class SummarizationOutput(AgentOutput):
    """Output from summarization agent."""
    summary: str = Field(..., description="Generated summary")
    key_points: List[str] = Field(default_factory=list, description="Key points")
    confidence: float = Field(default=0.0, description="Confidence score")
    word_count: int = Field(default=0, description="Summary word count")
    style_used: str = Field(default="", description="Style applied")
    error: Optional[str] = Field(default=None, description="Error message if processing failed")

class SummarizationDeps(AgentDeps):
    """Dependencies for summarization agent."""
    lm: Optional[dspy.LM] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

# ============ DSPy Module ============

class SummarizationSignature(dspy.Signature):
    """Generate a summary of the provided content."""
    content: str = dspy.InputField(desc="Text to summarize")
    max_length: int = dspy.InputField(desc="Max length in words")
    style: str = dspy.InputField(desc="Style: concise, detailed, bullet")
    focus_topics: str = dspy.InputField(desc="Topics to focus on")

    summary: str = dspy.OutputField(desc="Generated summary")
    key_points: str = dspy.OutputField(desc="Comma-separated key points")
    confidence: float = dspy.OutputField(desc="Confidence 0-1")

class SummarizationModule(dspy.Module):
    """DSPy module for summarization."""
    def __init__(self):
        super().__init__()
        self.summarize = dspy.ChainOfThought(SummarizationSignature)

    def forward(self, content: str, max_length: int, style: str, focus_topics: List[str] | None):
        topics_str = ",".join(focus_topics) if focus_topics else "none"
        return self.summarize(
            content=content, max_length=max_length, style=style, focus_topics=topics_str
        )

# ============ Agent ============

class SummarizationAgent(A2AAgent[SummarizationInput, SummarizationOutput, SummarizationDeps]):
    """Agent that summarizes text content using LLM."""

    def __init__(self, deps: SummarizationDeps, port: int = 8003):
        """Initialize summarization agent with typed dependencies."""
        # Create A2A config
        a2a_config = A2AAgentConfig(
            agent_name="summarization_agent",
            agent_description="Summarizes text content with configurable styles",
            capabilities=["text_summarization", "key_point_extraction"],
            port=port,
            version="1.0.0"
        )

        # Initialize DSPy module
        self.module = SummarizationModule()

        # Initialize A2A base
        super().__init__(deps=deps, config=a2a_config, dspy_module=self.module)

    async def _process_impl(self, input: SummarizationInput) -> SummarizationOutput:
        """Core processing logic. Override _process_impl(), not process()."""
        if not input.content.strip():
            return SummarizationOutput(
                summary="", key_points=[], confidence=0.0,
                word_count=0, style_used=input.style, error="Empty content"
            )

        try:
            result = self.module(
                content=input.content,
                max_length=input.max_length,
                style=input.style,
                focus_topics=input.focus_topics
            )
            key_points = [p.strip() for p in result.key_points.split(",") if p.strip()]

            return SummarizationOutput(
                summary=result.summary,
                key_points=key_points,
                confidence=float(result.confidence),
                word_count=len(result.summary.split()),
                style_used=input.style
            )
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return SummarizationOutput(
                summary="", key_points=[], confidence=0.0,
                word_count=0, style_used=input.style, error=str(e)
            )
```

---

## Real-World Examples

The `SummarizationAgent` above is a minimal teaching example. Cogniverse ships 25
production agents (see [Agents Module](../modules/agents.md) for the full roster);
these show the same patterns with real mixins and dependencies:

- **`MemoryAwareMixin`** — used by `SummarizerAgent`, `SearchAgent`, `DocumentAgent`,
  `QueryEnhancementAgent`, `EntityExtractionAgent`, and most other
  agents in `libs/agents/cogniverse_agents/` to persist and recall conversation
  context across turns.
- **`DynamicDSPyMixin`** (`cogniverse_core.common.dynamic_dspy_mixin`) — used by
  `TextAnalysisAgent` (`libs/agents/cogniverse_agents/text_analysis_agent.py`) to
  load and hot-swap DSPy modules at runtime instead of hardcoding one at `__init__`.
- **`HealthCheckMixin`** (`cogniverse_core.common.health_mixin`) — also used by
  `TextAnalysisAgent`, which combines it with `A2AEndpointsMixin`, `ConfigAPIMixin`,
  `TenantAwareAgentMixin`, and `MemoryAwareMixin` in a single class to compose
  A2A endpoints, health checks, config API, tenancy, and memory:

  ```python
  class TextAnalysisAgent(
      A2AEndpointsMixin,
      DynamicDSPyMixin,
      ConfigAPIMixin,
      HealthCheckMixin,
      TenantAwareAgentMixin,
      MemoryAwareMixin,
  ):
      ...
  ```

Mixins compose via standard Python multiple inheritance — list them before the
`A2AAgent[...]` base (as `TextAnalysisAgent` does) or alongside it (as
`SummarizerAgent` does with `MemoryAwareMixin, A2AAgent[SummarizerInput, ...]`).

---

## Next Steps

- **Add streaming**: Call `self.emit_progress()` in `_process_impl()` for progressive results
- **Add telemetry**: Use `TelemetryManager` from `cogniverse_foundation.telemetry`
- **Add memory**: Use `MemoryAwareMixin` from `cogniverse_agents.memory_aware_mixin` for conversation context
- **Optimize with DSPy**: Train the module with synthetic data

See [Core Module](../modules/core.md) for mixin documentation.
