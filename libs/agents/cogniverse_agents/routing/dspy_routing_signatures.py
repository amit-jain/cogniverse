"""
DSPy 3.0 Signatures for Intelligent Routing

This module defines the core DSPy 3.0 signatures used throughout the routing system.
These signatures leverage DSPy's type system and optimization capabilities to create
intelligent, self-improving routing decisions.
"""

from typing import Any, Dict, List, Optional

import dspy
from pydantic import BaseModel


# Data Models for Structured Outputs
class EntityInfo(BaseModel):
    """Extracted entity information"""

    text: str
    label: str
    confidence: float
    start_pos: Optional[int] = None
    end_pos: Optional[int] = None


class RelationshipTuple(BaseModel):
    """Relationship between entities"""

    subject: str
    relation: str
    object: str
    confidence: float
    subject_type: Optional[str] = None
    object_type: Optional[str] = None


class TemporalInfo(BaseModel):
    """Temporal information extracted from query"""

    time_references: List[str]
    date_patterns: List[str]
    temporal_context: str
    has_temporal_constraints: bool


class RelationshipRoutingDecision(BaseModel):
    """Full routing decision emitted by the relationship-aware DSPy router.

    Carries modality + generation_type plus an agent execution plan
    (primary + secondaries, mode), confidence and reasoning — the fields
    the relationship router needs
    for multi-agent orchestration."""

    search_modality: str  # video_only, text_only, both, multimodal
    generation_type: str  # raw_results, summary, detailed_report
    primary_agent: str
    secondary_agents: List[str]
    execution_mode: str  # sequential, parallel, hybrid
    confidence: float
    reasoning: str


# Core DSPy 3.0 Signatures


class BasicQueryAnalysisSignature(dspy.Signature):
    """Basic query analysis for routing decisions"""

    query: str = dspy.InputField(desc="User query to analyze")
    context: Optional[str] = dspy.InputField(desc="Optional conversation context")

    # Intent and complexity analysis
    primary_intent: str = dspy.OutputField(
        desc="Primary intent: search, compare, analyze, summarize, report, explain"
    )
    complexity_level: str = dspy.OutputField(
        desc="Query complexity: simple, moderate, complex"
    )

    # Search requirements
    needs_video_search: bool = dspy.OutputField(
        desc="Whether video content search is needed"
    )
    needs_text_search: bool = dspy.OutputField(
        desc="Whether text/document search is needed"
    )
    needs_multimodal: bool = dspy.OutputField(
        desc="Whether multimodal processing is required"
    )

    # Routing decision
    recommended_agent: str = dspy.OutputField(desc="Primary agent to handle the query")
    confidence_score: float = dspy.OutputField(
        desc="Confidence in routing decision (0.0-1.0)"
    )
    reasoning: str = dspy.OutputField(desc="Brief explanation of routing decision")


class QueryReformulationSignature(dspy.Signature):
    """Reformulate a query using pre-extracted entities and relationships (Path A: GLiNER fast path).

    Given the original query, extracted entities, and inferred relationships,
    produce an enhanced query and diverse search variants for multi-query fusion.
    """

    original_query: str = dspy.InputField(desc="Original user query")
    entities: str = dspy.InputField(
        desc="JSON array of extracted entities, each with text, label, confidence"
    )
    relationships: str = dspy.InputField(
        desc="JSON array of relationship tuples, each with subject, relation, object, confidence"
    )
    search_context: str = dspy.InputField(
        desc="Search context: general, video, text, multimodal"
    )

    enhanced_query: str = dspy.OutputField(
        desc="Query enhanced with entity and relationship context for better retrieval"
    )
    query_variants: List[Dict[str, str]] = dspy.OutputField(
        desc='Query variants, each {"name": str, "query": str}. '
        "Generate 2-4 diverse reformulations: synonym expansion, relationship-focused, "
        "boolean-structured, domain-specialized."
    )
    reasoning: str = dspy.OutputField(
        desc="Brief explanation of enhancement strategy and variant generation rationale"
    )
    confidence: str = dspy.OutputField(
        desc="Confidence score 0.0-1.0 as string for the quality of reformulation"
    )


class UnifiedExtractionReformulationSignature(dspy.Signature):
    """Extract entities, relationships, and reformulate query in a single pass (Path B: LLM unified path).

    When GLiNER entities are unavailable or low-confidence, perform entity extraction,
    relationship inference, and query reformulation together.
    """

    original_query: str = dspy.InputField(desc="Original user query")
    search_context: str = dspy.InputField(
        desc="Search context: general, video, text, multimodal"
    )

    entities: List[Dict[str, Any]] = dspy.OutputField(
        desc='Entities, each {"text": str, "label": str, "confidence": float}'
    )
    relationships: List[Dict[str, Any]] = dspy.OutputField(
        desc='Relationships, each {"subject": str, "relation": str, "object": str, "confidence": float}'
    )
    enhanced_query: str = dspy.OutputField(
        desc="Query enhanced with entity and relationship context for better retrieval"
    )
    query_variants: List[Dict[str, str]] = dspy.OutputField(
        desc='Query variants, each {"name": str, "query": str}. '
        "Generate 2-4 diverse reformulations: synonym expansion, relationship-focused, "
        "boolean-structured, domain-specialized."
    )
    domain_classification: str = dspy.OutputField(
        desc="Domain/topic classification of the query"
    )
    reasoning: str = dspy.OutputField(
        desc="Brief explanation of extraction and reformulation strategy"
    )
    confidence: str = dspy.OutputField(
        desc="Confidence score 0.0-1.0 as string for overall extraction and reformulation quality"
    )


class MultiAgentOrchestrationSignature(dspy.Signature):
    """Orchestrate multiple agents for complex queries"""

    query: str = dspy.InputField(desc="Original user query")
    query_analysis: Dict[str, Any] = dspy.InputField(desc="Results from query analysis")
    available_agents: List[str] = dspy.InputField(desc="List of available agent types")
    agent_capabilities: Dict[str, List[str]] = dspy.InputField(
        desc="Capabilities of each agent"
    )

    # Orchestration plan
    execution_plan: Dict[str, Any] = dspy.OutputField(
        desc="Complete execution plan with agent sequence and parameters"
    )
    agent_assignments: List[Dict[str, Any]] = dspy.OutputField(
        desc="Specific tasks assigned to each agent"
    )
    coordination_strategy: str = dspy.OutputField(
        desc="How agents should be coordinated: sequential, parallel, hybrid"
    )

    # Success criteria
    success_metrics: Dict[str, Any] = dspy.OutputField(
        desc="How to measure task success"
    )
    fallback_strategy: str = dspy.OutputField(desc="What to do if primary plan fails")
    expected_processing_time: float = dspy.OutputField(
        desc="Estimated total processing time"
    )


class AdvancedRoutingSignature(dspy.Signature):
    """Advanced routing with relationship-aware query enhancement"""

    query: str = dspy.InputField(desc="User query to route")
    context: Optional[str] = dspy.InputField(desc="Conversation context")
    user_preferences: Optional[Dict[str, Any]] = dspy.InputField(
        desc="User preferences"
    )
    system_state: Optional[Dict[str, Any]] = dspy.InputField(
        desc="Current system state"
    )

    # Comprehensive analysis
    query_analysis: Dict[str, Any] = dspy.OutputField(
        desc="Complete query analysis results"
    )
    extracted_entities: List[Dict[str, Any]] = dspy.OutputField(
        desc="All extracted entities"
    )
    extracted_relationships: List[Dict[str, Any]] = dspy.OutputField(
        desc="All relationship tuples"
    )
    enhanced_query: str = dspy.OutputField(desc="Relationship-enhanced query")

    # Routing decision
    routing_decision: Dict[str, Any] = dspy.OutputField(
        desc="Complete routing decision"
    )
    agent_workflow: List[Dict[str, Any]] = dspy.OutputField(
        desc="Step-by-step agent workflow"
    )
    optimization_suggestions: List[str] = dspy.OutputField(
        desc="Suggestions for better performance"
    )

    # Confidence and quality
    overall_confidence: float = dspy.OutputField(
        desc="Overall confidence in routing decision"
    )
    reasoning_chain: List[str] = dspy.OutputField(desc="Step-by-step reasoning process")


class MetaRoutingSignature(dspy.Signature):
    """Meta-level routing to choose optimal routing strategy"""

    query: str = dspy.InputField(desc="User query")
    query_characteristics: Dict[str, Any] = dspy.InputField(
        desc="Query complexity and features"
    )
    routing_history: List[Dict[str, Any]] = dspy.InputField(
        desc="Recent routing decisions"
    )
    performance_metrics: Dict[str, Any] = dspy.InputField(
        desc="System performance data"
    )

    # Strategy selection
    recommended_strategy: str = dspy.OutputField(
        desc="Optimal routing strategy: fast_path, slow_path, hybrid"
    )
    strategy_confidence: float = dspy.OutputField(desc="Confidence in strategy choice")

    # Optimization
    threshold_adjustments: Dict[str, float] = dspy.OutputField(
        desc="Suggested confidence threshold adjustments"
    )
    learning_opportunities: List[str] = dspy.OutputField(
        desc="Opportunities for system learning and improvement"
    )
    reasoning: str = dspy.OutputField(desc="Reasoning for strategy selection")


class AdaptiveThresholdSignature(dspy.Signature):
    """Learn and adapt routing confidence thresholds"""

    recent_performance: List[Dict[str, Any]] = dspy.InputField(
        desc="Recent routing performance data"
    )
    query_patterns: List[Dict[str, Any]] = dspy.InputField(
        desc="Patterns in recent queries"
    )
    user_feedback: Optional[List[Dict[str, Any]]] = dspy.InputField(
        desc="User satisfaction scores"
    )
    system_metrics: Dict[str, Any] = dspy.InputField(
        desc="System-wide performance metrics"
    )

    # Adaptive thresholds
    fast_path_threshold: float = dspy.OutputField(
        desc="Optimal fast path confidence threshold"
    )
    slow_path_threshold: float = dspy.OutputField(
        desc="Optimal slow path confidence threshold"
    )
    escalation_threshold: float = dspy.OutputField(
        desc="When to escalate between tiers"
    )

    # Learning insights
    performance_insights: List[str] = dspy.OutputField(desc="Key performance insights")
    optimization_opportunities: List[str] = dspy.OutputField(
        desc="Areas for improvement"
    )
    confidence_explanation: str = dspy.OutputField(
        desc="Reasoning for threshold values"
    )


# Utility functions for signature usage


def create_routing_signature(complexity_level: str = "basic") -> type:
    """
    Factory function to create appropriate routing signature based on complexity.

    Args:
        complexity_level: "basic", "advanced", or "meta"

    Returns:
        Appropriate DSPy signature class
    """
    signature_map = {
        "basic": BasicQueryAnalysisSignature,
        "advanced": AdvancedRoutingSignature,
        "meta": MetaRoutingSignature,
    }

    return signature_map.get(complexity_level, BasicQueryAnalysisSignature)


def validate_signature_output(
    signature_output: dspy.Prediction, required_fields: List[str]
) -> bool:
    """
    Validate that signature output contains required fields.

    Args:
        signature_output: Output from DSPy signature
        required_fields: List of required field names

    Returns:
        True if all required fields present
    """
    return all(hasattr(signature_output, field) for field in required_fields)


def _demo() -> Dict[str, List[str]]:
    """Report the declared input/output fields of each routing signature.

    DSPy signatures are used as classes (passed to ``dspy.Predict`` /
    ``ChainOfThought``), not instantiated directly — their fields carry no
    defaults, so a bare ``SignatureClass()`` raises. This inspects the declared
    fields via ``model_fields`` instead, which is what "the signatures are ready"
    actually means. Returns ``{name: sorted_field_names}``. Kept as a function
    (not inline under ``__main__``) so a smoke test can drive the demo body.
    """
    print("DSPy 3.0 Routing Signatures")
    print("=" * 40)

    signatures = [
        ("BasicQueryAnalysis", BasicQueryAnalysisSignature),
        ("QueryReformulation", QueryReformulationSignature),
        ("UnifiedExtractionReformulation", UnifiedExtractionReformulationSignature),
        ("MultiAgentOrchestration", MultiAgentOrchestrationSignature),
        ("AdvancedRouting", AdvancedRoutingSignature),
        ("MetaRouting", MetaRoutingSignature),
        ("AdaptiveThreshold", AdaptiveThresholdSignature),
    ]

    fields_by_signature: Dict[str, List[str]] = {}
    for name, signature_class in signatures:
        field_names = sorted(getattr(signature_class, "model_fields", {}).keys())
        fields_by_signature[name] = field_names
        print(f"✅ {name}: {len(field_names)} fields -> {', '.join(field_names)}")

    print("\n🎉 All DSPy 3.0 routing signatures are ready!")
    return fields_by_signature


if __name__ == "__main__":
    _demo()
