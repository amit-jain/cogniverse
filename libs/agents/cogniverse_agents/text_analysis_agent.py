"""
Text Analysis Agent with runtime-configurable DSPy modules.
Simple agent demonstrating dynamic DSPy configuration and optimization.
"""

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import dspy
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from cogniverse_agents._confidence import parse_confidence
from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_core.agents.a2a_mixin import A2AEndpointsMixin
from cogniverse_core.agents.tenant_aware_mixin import TenantAwareAgentMixin
from cogniverse_core.common.dynamic_dspy_mixin import DynamicDSPyMixin
from cogniverse_core.common.health_mixin import HealthCheckMixin
from cogniverse_foundation.config.agent_config import (
    AgentConfig,
    DSPyModuleType,
    ModuleConfig,
)
from cogniverse_foundation.config.api_mixin import ConfigAPIMixin
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.utils import create_default_config_manager, get_config
from cogniverse_foundation.telemetry.context import request_trace_context

logger = logging.getLogger(__name__)

# Distinguishes "never successfully asked the registry" from a remembered
# answer of None (no active adapter) in the outage-reuse path.
_ADAPTER_UNKNOWN = object()

# Default A2A metadata: seeds the persisted per-tenant AgentConfig on first
# run and backs /health + /agent.json before any agent instance is warm.
AGENT_NAME = "text_analysis_agent"
AGENT_DESCRIPTION = "Text analysis with runtime-configurable DSPy modules"
AGENT_VERSION = "1.0.0"
DEFAULT_PORT = 8005
AGENT_CAPABILITIES = [
    "text_analysis",
    "sentiment",
    "summarization",
    "entity_extraction",
]
AGENT_SKILLS = [
    {
        "name": "analyze_text",
        "description": "Analyze text with configurable DSPy module",
        "input_types": ["text", "analysis_type"],
        "output_types": ["result", "confidence"],
    }
]


class TextAnalysisSignature(dspy.Signature):
    """Analyze text content and extract insights"""

    text = dspy.InputField(desc="Text content to analyze")
    analysis_type = dspy.InputField(
        desc="Type of analysis: sentiment, summary, entities"
    )

    result = dspy.OutputField(desc="Analysis result")
    confidence = dspy.OutputField(desc="Confidence score (0.0-1.0)")


class TextAnalysisAgent(
    A2AEndpointsMixin,
    DynamicDSPyMixin,
    ConfigAPIMixin,
    HealthCheckMixin,
    TenantAwareAgentMixin,
    MemoryAwareMixin,
):
    """
    Text analysis agent with runtime-configurable DSPy modules.
    Supports dynamic reconfiguration of modules and optimizers via REST API.
    """

    def __init__(self, tenant_id: str, config_manager: ConfigManager):
        """
        Initialize text analysis agent with dynamic configuration.

        Args:
            tenant_id: Tenant identifier (REQUIRED - no default)
            config_manager: ConfigManager instance for persistence

        Raises:
            ValueError: If tenant_id is empty or None
        """
        # Initialize tenant support via TenantAwareAgentMixin
        # This validates tenant_id and stores it (eliminates duplication)
        TenantAwareAgentMixin.__init__(
            self, tenant_id=tenant_id, config_manager=config_manager
        )
        MemoryAwareMixin.__init__(self)
        self.set_tenant_for_context(tenant_id)

        logger.info(f"Initializing TextAnalysisAgent for tenant: {tenant_id}...")
        self.system_config = get_config(
            tenant_id=tenant_id, config_manager=config_manager
        )

        # Try to load persisted agent config from ConfigManager
        self.config = config_manager.get_agent_config(
            tenant_id=tenant_id, agent_name="text_analysis_agent"
        )

        if self.config is None:
            # No persisted config - create default and persist
            logger.info(
                f"No persisted config for {tenant_id}:text_analysis_agent, creating default"
            )

            module_config = ModuleConfig(
                module_type=DSPyModuleType.PREDICT,
                signature="TextAnalysisSignature",
                max_retries=3,
                temperature=0.7,
            )

            self.config = AgentConfig(
                agent_name=AGENT_NAME,
                agent_version=AGENT_VERSION,
                agent_description=AGENT_DESCRIPTION,
                agent_url=f"http://localhost:{self.system_config.get('text_analysis_port', DEFAULT_PORT)}",
                capabilities=list(AGENT_CAPABILITIES),
                skills=[dict(skill) for skill in AGENT_SKILLS],
                module_config=module_config,
                llm_model=self.system_config.get("llm_model", "gpt-4"),
                llm_base_url=self.system_config.get("llm_base_url"),
                llm_temperature=0.7,
            )

            # Persist default config
            self.config_manager.set_agent_config(
                tenant_id=tenant_id,
                agent_name="text_analysis_agent",
                agent_config=self.config,
            )
            logger.info(f"Persisted default config for {tenant_id}:text_analysis_agent")
        else:
            logger.info(f"Loaded persisted config for {tenant_id}:text_analysis_agent")

        # Initialize dynamic DSPy (creates LM, signatures, modules)
        self.initialize_dynamic_dspy(self.config)

        # Register signatures
        self.register_signature("text_analysis", TextAnalysisSignature)

        # Set A2A metadata from config
        self.agent_name = self.config.agent_name
        self.agent_description = self.config.agent_description
        self.agent_version = self.config.agent_version
        self.agent_url = self.config.agent_url
        self.agent_capabilities = self.config.capabilities
        self.agent_skills = self.config.skills

        logger.info(
            f"TextAnalysisAgent initialized with module type: {self.config.module_config.module_type.value}"
        )

    def _active_adapter_model(self) -> Optional[str]:
        """Route the LM to this tenant's active entity_extraction adapter.

        Closes the finetuning->inference loop: a LoRA adapter trained for this
        tenant's entity extraction is served by vLLM under its registry name, so
        returning that name makes analyze_text() run against the fine-tuned
        model. No active adapter (the common case) → None → base model. A
        registry OUTAGE reuses the last successful answer for this agent; only
        an outage with no prior answer degrades to the base model (import
        failures always do) rather than breaking agent construction.
        """
        tenant_id = getattr(self, "tenant_id", None)
        if not tenant_id:
            return None
        try:
            from cogniverse_finetuning.registry import AdapterRegistry
        except ImportError:
            return None
        try:
            adapter = AdapterRegistry().get_active_adapter(
                tenant_id, "entity_extraction"
            )
        except Exception as exc:  # noqa: BLE001 — outage, not absence
            last = getattr(self, "_last_known_adapter_name", _ADAPTER_UNKNOWN)
            if last is not _ADAPTER_UNKNOWN:
                logger.warning(
                    "active-adapter lookup failed for %s/entity_extraction: %r "
                    "— reusing last known answer %r",
                    tenant_id,
                    exc,
                    last,
                )
                return last
            logger.error(
                "active-adapter lookup failed for %s/entity_extraction: %r — "
                "no known prior state, base model",
                tenant_id,
                exc,
            )
            return None
        name = adapter.name if adapter else None
        self._last_known_adapter_name = name
        return name

    _ADAPTER_RECHECK_INTERVAL_S = 300.0

    def _refresh_adapter_lm_if_changed(self) -> None:
        """Rebuild the DSPy LM when the tenant's active adapter changed.

        The LM is baked at construction, and standalone agents are cached per
        tenant — without this, an adapter activated after the agent warmed up
        never applied until a restart. Bounded cost: one registry lookup per
        interval per warm agent.
        """
        import time as _time

        now = _time.monotonic()
        if now - getattr(self, "_adapter_checked_at", 0.0) < (
            self._ADAPTER_RECHECK_INTERVAL_S
        ):
            return
        self._adapter_checked_at = now
        current = self._active_adapter_model()
        if current != getattr(self, "_active_adapter_model_name", None):
            logger.info(
                "Active adapter changed (%s -> %s); rebuilding LM",
                getattr(self, "_active_adapter_model_name", None),
                current,
            )
            # Reuse the already-resolved value so the rebuild doesn't hit the
            # adapter registry a second time for the same refresh.
            self._configure_dspy_lm(self.config, adapter_model=current)

    def analyze_text(self, text: str, analysis_type: str = "summary") -> Dict[str, Any]:
        """
        Analyze text using dynamically configured DSPy module.

        Args:
            text: Text content to analyze
            analysis_type: Type of analysis (sentiment, summary, entities)

        Returns:
            Analysis result with confidence score
        """
        # Get or create module (will use cached if available)
        self._refresh_adapter_lm_if_changed()
        module = self.get_or_create_module("text_analysis")

        text = self.inject_context_into_prompt(text, text)
        # DynamicDSPyMixin.initialize_dynamic_dspy() always sets _dspy_lm; if
        # this guard fires the agent was constructed without that init step
        # (subclass error or partial test setup). Silently falling back to
        # dspy.settings.lm would run against the global runtime LM (or none on
        # a standalone endpoint), ignoring the tenant config — raise instead so
        # the misconfiguration surfaces immediately.
        lm = getattr(self, "_dspy_lm", None)
        if lm is None:
            raise RuntimeError(
                "TextAnalysisAgent._dspy_lm is not initialized; "
                "call initialize_dynamic_dspy() before analyze_text(). "
                "Silently falling back to dspy.settings.lm would ignore the "
                "per-tenant LM configuration."
            )
        with dspy.context(lm=lm):
            result = module(text=text, analysis_type=analysis_type)

        return {
            "result": result.result,
            "confidence": parse_confidence(result.confidence, default=0.0),
            "module_type": self.config.module_config.module_type.value,
            "analysis_type": analysis_type,
        }


@asynccontextmanager
async def lifespan(application):
    """Wire the ConfigManager at startup so /analyze works under both the
    standalone launch and programmatic (TestClient) launches. Without this the
    module-level _config_manager stayed None and every /analyze raised
    RuntimeError -> HTTP 500."""
    set_config_manager(create_default_config_manager())
    yield


# Create FastAPI app
app = FastAPI(
    title="Text Analysis Agent",
    description="Text analysis with runtime-configurable DSPy modules",
    version="1.0.0",
    lifespan=lifespan,
)

# Per-tenant agent instances cache (LRU-bounded). Each instance holds a
# compiled DSPy module + LM config, non-trivial in memory across many
# tenants. Capacity defaults to DEFAULT_TENANT_CACHE_CAPACITY; startup code
# can reconfigure it before the first agent is cached.
from cogniverse_foundation.caching import TenantLRUCache

DEFAULT_TENANT_CACHE_CAPACITY = 16
_CONFIGURED_TENANT_CACHE_CAPACITY: Optional[int] = None


def _tenant_cache_capacity() -> int:
    try:
        configured_capacity = _CONFIGURED_TENANT_CACHE_CAPACITY
        if configured_capacity is not None:
            return max(1, int(configured_capacity))
        return DEFAULT_TENANT_CACHE_CAPACITY
    except (TypeError, ValueError):
        return DEFAULT_TENANT_CACHE_CAPACITY


def configure_tenant_cache_capacity(capacity: int) -> None:
    """Set the tenant cache capacity used for text-analysis agents."""
    global _CONFIGURED_TENANT_CACHE_CAPACITY, _agent_instances
    _CONFIGURED_TENANT_CACHE_CAPACITY = capacity
    _agent_instances = TenantLRUCache(capacity=_tenant_cache_capacity())


_agent_instances: TenantLRUCache[TextAnalysisAgent] = TenantLRUCache(
    capacity=_tenant_cache_capacity(),
)
_config_manager: ConfigManager = None


def set_config_manager(config_manager: ConfigManager) -> None:
    """
    Set the ConfigManager instance for this module.

    Must be called during application startup before handling requests.

    Args:
        config_manager: ConfigManager instance to use
    """
    global _config_manager
    _config_manager = config_manager


def get_agent(tenant_id: str) -> TextAnalysisAgent:
    """
    Get or create TextAnalysisAgent instance for tenant

    Args:
        tenant_id: Tenant identifier (REQUIRED - no default)

    Returns:
        TextAnalysisAgent instance for the tenant

    Raises:
        ValueError: If tenant_id is empty or None
        RuntimeError: If ConfigManager not initialized
    """
    if not tenant_id:
        raise ValueError("tenant_id is required - no default tenant")

    if _config_manager is None:
        raise RuntimeError(
            "ConfigManager not initialized. Call set_config_manager() during app startup."
        )

    def _build() -> TextAnalysisAgent:
        logger.info(f"Creating new TextAnalysisAgent for tenant: {tenant_id}")
        return TextAnalysisAgent(tenant_id=tenant_id, config_manager=_config_manager)

    return _agent_instances.get_or_set(tenant_id, _build)


def _agent_card_payload() -> Dict[str, Any]:
    """Serve the A2A card from a warm agent's configured attributes.

    Instances set agent_name/agent_url/agent_capabilities/... from their
    persisted per-tenant AgentConfig, so the most recently used instance is
    the source of truth. Before any instance exists the card is built through
    the same mixin from the module defaults __init__ seeds new configs with.
    """
    instances = _agent_instances.values()
    if instances:
        return instances[-1].get_agent_card_data()

    card_source = A2AEndpointsMixin()
    card_source.agent_name = AGENT_NAME
    card_source.agent_description = AGENT_DESCRIPTION
    card_source.agent_version = AGENT_VERSION
    card_source.agent_url = f"http://localhost:{DEFAULT_PORT}"
    card_source.agent_capabilities = list(AGENT_CAPABILITIES)
    card_source.agent_skills = [dict(skill) for skill in AGENT_SKILLS]
    return card_source.get_agent_card_data()


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy" if _config_manager is not None else "initializing",
        "agent": AGENT_NAME,
        "capabilities": _agent_card_payload()["capabilities"],
    }


@app.get("/agent.json")
async def get_agent_card():
    """Agent card served from the configured agent attributes."""
    return _agent_card_payload()


class AnalyzeRequest(BaseModel):
    """Request body for POST /analyze."""

    text: str
    tenant_id: str
    analysis_type: str = "summary"


@app.post("/analyze")
async def analyze_text_endpoint(http_request: Request, request: AnalyzeRequest):
    """
    Analyze text using current DSPy configuration.

    Returns:
        Analysis result
    """
    import asyncio

    try:
        with request_trace_context(http_request.headers):
            agent = get_agent(request.tenant_id)
            # analyze_text runs a blocking DSPy LM call; off-load to a worker so the
            # event loop stays responsive (matches the dispatcher path).
            result = await asyncio.to_thread(
                agent.analyze_text, request.text, request.analysis_type
            )
        return {"status": "success", "analysis": result}
    except HTTPException:
        raise
    except ValueError as e:
        # Bad client input (e.g. an empty tenant_id) — a 400, not a 500.
        logger.info(f"Text analysis rejected invalid input: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Text analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.entrypoint_env import resolve_library_env_defaults

    _runtime_defaults = resolve_library_env_defaults()
    configure_tenant_cache_capacity(_runtime_defaults["tenant_cache_capacity"])

    config = get_config(
        tenant_id=SYSTEM_TENANT_ID, config_manager=create_default_config_manager()
    )
    port = config.get("text_analysis_port", 8005)

    logger.info(f"Starting Text Analysis Agent on port {port}")
    logger.info(f"Configuration API: http://localhost:{port}/config")
    logger.info(f"Available modules: http://localhost:{port}/config/modules/available")

    uvicorn.run(app, host="0.0.0.0", port=port)
