"""Configuration-driven backend and agent loader.

This module dynamically loads backends and agents based on configs/config.json,
enabling third-party extensions and clean separation of concerns.
"""

import importlib
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from cogniverse_core.common.agent_models import DEFAULT_AGENT_CALL_TIMEOUT_SECONDS
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_foundation.config.bootstrap import (
    OPTIMIZATION_GPU_MODES_ENV,
    OPTIMIZATION_WORKFLOW_TEMPLATE_ENV,
)
from cogniverse_foundation.config.utils import get_config

logger = logging.getLogger(__name__)

# Agent capabilities are read from config.json agents.{name}.capabilities
# No hardcoded mapping — config is the single source of truth.
AGENT_CAPABILITIES: Dict[str, List[str]] = {}


def parse_gpu_modes(value: str) -> frozenset[str]:
    """The modes in an ``OPTIMIZATION_GPU_MODES`` value (comma-separated)."""
    return frozenset(mode.strip() for mode in value.split(",") if mode.strip())


@dataclass(frozen=True)
class WorkflowSettings:
    """Settings for submitting jobs to the workflow engine, read from the env.

    The runtime submits work by referencing job templates the deployment
    installs; it owns no pod spec or image.
    """

    api_url: Optional[str] = None
    namespace: str = "cogniverse"
    service_account: str = "default"
    job_template: Optional[str] = None
    optimization_template: Optional[str] = None
    # Optimization modes the template trains in the GPU trainer image.
    gpu_modes: frozenset[str] = frozenset()

    @classmethod
    def from_environment(cls) -> "WorkflowSettings":
        return cls(
            api_url=os.environ.get("WORKFLOW_API_URL") or None,
            namespace=os.environ.get("WORKFLOW_NAMESPACE", "cogniverse"),
            service_account=os.environ.get("RUNTIME_SERVICE_ACCOUNT") or "default",
            job_template=os.environ.get("JOB_WORKFLOW_TEMPLATE") or None,
            optimization_template=os.environ.get(OPTIMIZATION_WORKFLOW_TEMPLATE_ENV)
            or None,
            gpu_modes=parse_gpu_modes(os.environ.get(OPTIMIZATION_GPU_MODES_ENV, "")),
        )


class ConfigLoader:
    """Loads backends and agents from configuration."""

    # Mapping of backend types to Python packages.
    # To add a new backend, create a package implementing the Backend interface
    # (see cogniverse_sdk.interfaces.backend) and register it here.
    BACKEND_PACKAGES = {
        "vespa": "cogniverse_vespa",
    }

    # Mapping of agent types to classes (for import validation)
    AGENT_CLASSES = {
        "search_agent": "cogniverse_agents.search_agent:SearchAgent",
        # The search agent's search on the tenant's default code and wiki
        # profile.
        "code_search_agent": "cogniverse_agents.search_agent:SearchAgent",
        "wiki_search_agent": "cogniverse_agents.search_agent:SearchAgent",
        "text_analysis_agent": "cogniverse_agents.text_analysis_agent:TextAnalysisAgent",
        "summarizer_agent": "cogniverse_agents.summarizer_agent:SummarizerAgent",
        "detailed_report_agent": "cogniverse_agents.detailed_report_agent:DetailedReportAgent",
        "image_search_agent": "cogniverse_agents.image_search_agent:ImageSearchAgent",
        "audio_analysis_agent": "cogniverse_agents.audio_analysis_agent:AudioAnalysisAgent",
        "document_agent": "cogniverse_agents.document_agent:DocumentAgent",
        "deep_research_agent": "cogniverse_agents.deep_research_agent:DeepResearchAgent",
        "coding_agent": "cogniverse_agents.coding_agent:CodingAgent",
        "gateway_agent": "cogniverse_agents.gateway_agent:GatewayAgent",
        "search_plan_agent": "cogniverse_agents.search_plan_agent:SearchPlanAgent",
        "cited_answer_agent": "cogniverse_agents.cited_answer_agent:CitedAnswerAgent",
        "entity_extraction_agent": "cogniverse_agents.entity_extraction_agent:EntityExtractionAgent",
        "query_enhancement_agent": "cogniverse_agents.query_enhancement_agent:QueryEnhancementAgent",
        "profile_selection_agent": "cogniverse_agents.profile_selection_agent:ProfileSelectionAgent",
        # Knowledge-system agents. Off by default in config.json so operators
        # opt in per deployment; entries here make them loadable.
        "citation_tracing_agent": (
            "cogniverse_agents.citation_tracing_agent:CitationTracingAgent"
        ),
        "contradiction_reconciliation_agent": (
            "cogniverse_agents.contradiction_reconciliation_agent"
            ":ContradictionReconciliationAgent"
        ),
        "multi_document_synthesis_agent": (
            "cogniverse_agents.multi_document_synthesis_agent"
            ":MultiDocumentSynthesisAgent"
        ),
        "kg_traversal_agent": (
            "cogniverse_agents.kg_traversal_agent:KnowledgeGraphTraversalAgent"
        ),
        "cross_tenant_comparison_agent": (
            "cogniverse_agents.cross_tenant_comparison_agent:CrossTenantComparisonAgent"
        ),
        "federated_query_agent": (
            "cogniverse_agents.federated_query_agent:FederatedQueryAgent"
        ),
        "temporal_reasoning_agent": (
            "cogniverse_agents.temporal_reasoning_agent:TemporalReasoningAgent"
        ),
        "knowledge_summarization_agent": (
            "cogniverse_agents.knowledge_summarization_agent"
            ":KnowledgeSummarizationAgent"
        ),
        "audit_explanation_agent": (
            "cogniverse_agents.audit_explanation_agent:AuditExplanationAgent"
        ),
    }

    def __init__(self):
        """Initialize config loader.

        ConfigLoader loads cluster-wide config sections (``backends``,
        ``agents``) from config.json and registers their classes. It is
        a singleton accessed without a tenant context, so the internal
        ``get_config`` read is scoped to ``SYSTEM_TENANT_ID`` — the
        cluster-wide view. Per-request tenant scoping happens in the
        code that *uses* the loaded backends/agents, not in the loader.
        """
        from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
        from cogniverse_foundation.config.utils import create_default_config_manager

        self.config_manager = create_default_config_manager()
        self.backend_registry = BackendRegistry.get_instance()
        self.config = get_config(
            tenant_id=SYSTEM_TENANT_ID, config_manager=self.config_manager
        )

    def load_backends(self) -> None:
        """Load and register backends from configuration."""
        backends_config = self.config.get("backends", {})

        logger.info(f"Loading {len(backends_config)} backends from configuration...")

        for backend_name, backend_config in backends_config.items():
            try:
                backend_type = backend_config.get("type")
                if not backend_type:
                    logger.warning(
                        f"Backend '{backend_name}' missing 'type' field, skipping"
                    )
                    continue

                package_name = self.BACKEND_PACKAGES.get(backend_type)
                if not package_name:
                    logger.warning(
                        f"Unknown backend type '{backend_type}', skipping {backend_name}"
                    )
                    continue

                # Import package to trigger auto-registration side effect
                try:
                    _ = importlib.import_module(package_name)
                    logger.info(
                        f"✓ Loaded backend package: {package_name} for {backend_name}"
                    )

                    if backend_name in self.backend_registry.list_backends():
                        logger.info(
                            f"✓ Backend '{backend_name}' registered successfully"
                        )
                    else:
                        logger.warning(
                            f"Backend '{backend_name}' loaded but not registered"
                        )

                except ImportError as e:
                    logger.warning(
                        f"Backend package '{package_name}' not available: {e}"
                    )
                    logger.info(
                        f"  To use {backend_type}, install: pip install {package_name}"
                    )

            except Exception as e:
                logger.error(f"Failed to load backend '{backend_name}': {e}")

        logger.info(
            f"Backend loading complete. {len(self.backend_registry.list_backends())} backends registered"
        )

    def load_agents(self, agent_registry: Optional[AgentRegistry] = None) -> None:
        """Load and register agents from configuration.

        Registers agent endpoints in the AgentRegistry for A2A discovery.
        In unified runtime mode, all agents share the same base URL (localhost:8000)
        and are routed by the runtime's agent router.

        Args:
            agent_registry: External registry instance (from main.py). If None,
                agents are validated but not registered.
        """
        agents_config = self.config.get("agents", {})

        logger.info(f"Loading {len(agents_config)} agents from configuration...")

        for agent_name, agent_config in agents_config.items():
            try:
                if not agent_config.get("enabled", True):
                    logger.info(f"Agent '{agent_name}' is disabled, skipping")
                    continue

                agent_class_path = self.AGENT_CLASSES.get(agent_name)
                if not agent_class_path:
                    logger.warning(f"Unknown agent '{agent_name}', skipping")
                    continue

                module_path, class_name = agent_class_path.split(":")
                try:
                    module = importlib.import_module(module_path)
                    _ = getattr(module, class_name)
                except (ImportError, AttributeError) as e:
                    logger.warning(
                        f"Agent class '{agent_class_path}' not importable: {e}"
                    )
                    continue

                if agent_registry is not None:
                    url = agent_config.get("url", "http://localhost:8000")
                    capabilities = agent_config.get("capabilities", [])

                    success = agent_registry.register_agent_from_data(
                        {
                            "name": agent_name,
                            "url": url,
                            "capabilities": capabilities,
                            "streams_answer_tokens": agent_config.get(
                                "streams_answer_tokens", False
                            ),
                            "health_endpoint": "/health",
                            "process_endpoint": f"/agents/{agent_name}/process",
                            "timeout": agent_config.get(
                                "timeout", DEFAULT_AGENT_CALL_TIMEOUT_SECONDS
                            ),
                            "description": agent_config.get("description", ""),
                            "modalities": agent_config.get("modalities", []),
                        }
                    )

                    if success:
                        logger.info(
                            f"✓ Agent '{agent_name}' registered (url={url}, "
                            f"capabilities={capabilities})"
                        )
                    else:
                        logger.error(
                            f"Failed to register agent '{agent_name}' in registry"
                        )
                else:
                    logger.info(
                        f"✓ Agent '{agent_name}' validated (no registry provided)"
                    )

            except Exception as e:
                logger.error(f"Failed to load agent '{agent_name}': {e}")

        registered_count = len(agent_registry.list_agents()) if agent_registry else 0
        logger.info(f"Agent loading complete. {registered_count} agents registered")

    def get_backend_config(self, backend_name: str) -> Optional[Dict[str, Any]]:
        """Get configuration for a specific backend."""
        backends_config = self.config.get("backends", {})
        return backends_config.get(backend_name)

    def get_agent_config(self, agent_name: str) -> Optional[Dict[str, Any]]:
        """Get configuration for a specific agent."""
        agents_config = self.config.get("agents", {})
        return agents_config.get(agent_name)

    def reload_config(self) -> None:
        """Reload configuration and re-initialize components.

        Re-reads cluster-wide config (scoped to ``SYSTEM_TENANT_ID``)
        and re-registers backends/agents. Tenant-scoped config changes
        take effect through ``ConfigManager`` on the next per-request
        read — they don't flow through this loader.
        """
        from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID

        logger.info("Reloading configuration...")

        self.config = get_config(
            tenant_id=SYSTEM_TENANT_ID, config_manager=self.config_manager
        )
        self.load_backends()
        self.load_agents()

        logger.info("Configuration reloaded successfully")


def get_config_loader() -> ConfigLoader:
    """Get singleton config loader instance."""
    if not hasattr(get_config_loader, "_instance"):
        get_config_loader._instance = ConfigLoader()
    return get_config_loader._instance


def get_workflow_settings() -> WorkflowSettings:
    """Cached accessor for workflow-engine settings (no backend/agent load)."""
    if not hasattr(get_workflow_settings, "_instance"):
        get_workflow_settings._instance = WorkflowSettings.from_environment()
    return get_workflow_settings._instance
