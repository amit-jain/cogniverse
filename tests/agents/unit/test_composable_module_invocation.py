"""Both consumers call the analysis module through the DSPy call protocol, and
the module returns what the student LM wrote.

The module runs end to end over recorded services -- the production GLiNER
extractor and a real LM endpoint, each answering from a recording -- so the
call protocol, what each consumer reads back, and the entities, relationships
and query variants the module returns are all pinned exactly.
"""

import json

import dspy
import pytest
from dspy.utils.callback import BaseCallback

from cogniverse_agents.orchestrator_agent import OrchestratorAgent
from cogniverse_agents.routing.dspy_relationship_router import (
    ComposableQueryAnalysisModule,
    DSPyAdvancedRoutingModule,
)
from cogniverse_agents.routing.relationship_extraction_tools import (
    SpaCyDependencyAnalyzer,
)
from cogniverse_foundation.dspy import LenientJSONAdapter
from tests.utils.recorded_endpoints import (
    recorded_completion_lm,
    recorded_gliner_extractor,
)

GLINER_TEST_MODEL = "urchade/gliner_small-v2.1"
RECORDED_ENHANCED_QUERY = "robot soccer clip with players in red jerseys"
RECORDED_REASONING = "The gap names a visual attribute of the players."
RECORDED_ANSWER = json.dumps(
    {
        "reasoning": RECORDED_REASONING,
        "entities": json.dumps([]),
        "relationships": json.dumps([]),
        "enhanced_query": RECORDED_ENHANCED_QUERY,
        "query_variants": json.dumps([]),
        "domain_classification": "sports",
        "confidence": "0.8",
    }
)


class _ModuleCallRecorder(BaseCallback):
    def __init__(self):
        self.inputs = []

    def on_module_start(self, call_id, instance, inputs):
        if isinstance(instance, ComposableQueryAnalysisModule):
            self.inputs.append(inputs)


@pytest.fixture()
def recorded_services():
    """The production extractor with no entities, and an LM answering once."""
    with (
        recorded_gliner_extractor([], model_name=GLINER_TEST_MODEL) as extractor,
        recorded_completion_lm(RECORDED_ANSWER) as lm,
    ):
        yield extractor, lm


def _analysis_module(extractor, recorder):
    module = ComposableQueryAnalysisModule(
        gliner_extractor=extractor,
        spacy_analyzer=SpaCyDependencyAnalyzer(),
    )
    module.callbacks = [recorder]
    return module


def test_advanced_router_uses_composable_module_call_protocol(recorded_services):
    extractor, lm = recorded_services
    recorder = _ModuleCallRecorder()
    router = DSPyAdvancedRoutingModule(
        analysis_module=_analysis_module(extractor, recorder)
    )

    with dspy.context(lm=lm):
        prediction = router(
            "Find the robot soccer clip",
            available_agents=["search_agent", "summarizer_agent"],
        )

    assert recorder.inputs == [
        {
            "args": (),
            "kwargs": {
                "query": "Find the robot soccer clip",
                "search_context": "general",
            },
        }
    ]
    assert prediction.enhanced_query == RECORDED_ENHANCED_QUERY
    assert prediction.extracted_entities == []
    assert prediction.extracted_relationships == []


@pytest.mark.asyncio
async def test_iterative_reformulation_uses_composable_module_call_protocol(
    recorded_services,
):
    extractor, lm = recorded_services
    recorder = _ModuleCallRecorder()
    analysis_module = _analysis_module(extractor, recorder)

    class _ReformulationHarness:
        _reformulate_query = OrchestratorAgent._reformulate_query

        def _get_query_analysis_module(self):
            return analysis_module

    with dspy.context(lm=lm):
        reformulated, rationale = await _ReformulationHarness()._reformulate_query(
            "Find the robot soccer clip",
            ["red jerseys"],
        )

    expected_query = "Find the robot soccer clip (focus on: red jerseys)"
    assert recorder.inputs == [
        {
            "args": (),
            "kwargs": {
                "query": expected_query,
                "search_context": "general",
            },
        }
    ]
    assert reformulated == RECORDED_ENHANCED_QUERY
    assert rationale == RECORDED_REASONING


# Answers of the served student (google/gemma-4-e4b-it), recorded on the
# cluster on 2026-11-12. On the fast path it writes the variants as a JSON
# array; on the unified path it wrote each list as a JSON string.
NAVRATIL_QUERY = "Michal Navratil diving"
NAVRATIL_ENTITY = {
    "text": "Michal Navratil",
    "label": "PERSON",
    "score": 0.93,
    "start": 0,
    "end": 15,
}
STUDENT_FAST_PATH_ANSWER = {
    "reasoning": (
        "The original query is very short and contains a person's name and an "
        "activity. The entity 'Michal Navratil' is identified. Since there are no "
        "relationships, the enhancement focuses on incorporating the activity "
        "('diving') directly with the entity for a more specific search. Variants "
        "are generated using synonym expansion (e.g., 'swimming'), relationship "
        "focus (implied action), and direct phrasing."
    ),
    "enhanced_query": "Michal Navratil diving performance",
    "query_variants": [
        {"name": "Synonym Expansion", "query": "Michal Navratil aquatic sports"},
        {
            "name": "Relationship Focused",
            "query": "What is Michal Navratil's diving record?",
        },
        {"name": "Direct Search", "query": "Michal Navratil diving"},
    ],
    "confidence": "0.9",
}
FIRE_QUERY = "who tries to light a fire like Bear Grylls on the first try"
FIRE_ENTITIES = [
    {"text": "Bear Grylls", "label": "Person", "confidence": 0.95},
    {"text": "light a fire", "label": "Activity", "confidence": 0.85},
]
FIRE_RELATIONSHIPS = [
    {
        "subject": "Person",
        "relation": "possesses_skill_like",
        "object": "Bear Grylls",
        "confidence": 0.80,
    }
]
FIRE_VARIANTS = [
    {
        "name": "Synonym Expansion",
        "query": "Who are survivalists skilled at immediate fire starting?",
    },
    {
        "name": "Relationship Focused",
        "query": "People comparable to Bear Grylls in wilderness survival skills?",
    },
    {
        "name": "Boolean Structured",
        "query": "(Survivalist OR Adventurer) AND (Fire Starting) AND (High Success Rate)",
    },
]
STUDENT_UNIFIED_PATH_ANSWER = {
    "reasoning": (
        "The user is asking for individuals who possess the skill or tenacity of "
        "Bear Grylls, specifically in the context of starting a fire on the first "
        "attempt. I will extract 'Bear Grylls' as a key entity and infer the "
        "desired characteristic (fire-starting ability/survival skills). The "
        "enhanced query will focus on finding similar survival experts. Query "
        "variants will explore synonyms and different phrasing."
    ),
    "entities": json.dumps(FIRE_ENTITIES),
    "relationships": json.dumps(FIRE_RELATIONSHIPS),
    "enhanced_query": (
        "Survival experts who can start a fire on the first try like Bear Grylls"
    ),
    "query_variants": json.dumps(FIRE_VARIANTS),
    "domain_classification": "Survival/Adventure",
    "confidence": "0.90",
}


def _analyse(entities: list[dict], answer: dict, query: str) -> dspy.Prediction:
    """The served module over a recorded extractor and LM, under the served
    adapter."""
    with (
        recorded_gliner_extractor(entities, model_name=GLINER_TEST_MODEL) as extractor,
        recorded_completion_lm(json.dumps(answer, indent=2)) as lm,
    ):
        module = ComposableQueryAnalysisModule(
            gliner_extractor=extractor, spacy_analyzer=SpaCyDependencyAnalyzer()
        )
        with dspy.context(lm=lm, adapter=LenientJSONAdapter()):
            return module(query=query, search_context="general")


def test_the_fast_path_returns_the_variants_the_student_wrote():
    prediction = _analyse([NAVRATIL_ENTITY], STUDENT_FAST_PATH_ANSWER, NAVRATIL_QUERY)

    assert prediction.path_used == "gliner_fast_path"
    assert prediction.enhanced_query == "Michal Navratil diving performance"
    assert prediction.query_variants == STUDENT_FAST_PATH_ANSWER["query_variants"]
    assert prediction.confidence == 0.9


@pytest.mark.parametrize(
    "answer",
    [
        STUDENT_UNIFIED_PATH_ANSWER,
        {
            **STUDENT_UNIFIED_PATH_ANSWER,
            "entities": FIRE_ENTITIES,
            "relationships": FIRE_RELATIONSHIPS,
            "query_variants": FIRE_VARIANTS,
        },
    ],
    ids=["lists-written-as-json-strings", "lists-written-as-arrays"],
)
def test_the_unified_path_returns_the_lists_the_student_wrote(answer):
    prediction = _analyse([], answer, FIRE_QUERY)

    assert prediction.path_used == "llm_unified_path"
    assert prediction.entities == FIRE_ENTITIES
    assert prediction.relationships == FIRE_RELATIONSHIPS
    assert prediction.query_variants == FIRE_VARIANTS
    assert prediction.enhanced_query == (
        "Survival experts who can start a fire on the first try like Bear Grylls"
    )
