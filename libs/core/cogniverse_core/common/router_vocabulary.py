"""The router's vocabulary: the content sources it chooses between and how a
search query is phrased.

A source is the ``type`` of a backend profile; a tenant's sources are the
types of the profiles it can serve, in ``ROUTER_SOURCES`` order."""

from __future__ import annotations

import re
from typing import Any, Literal, Mapping, Optional, Tuple, get_args

RouterSource = Literal["video", "image", "audio", "document", "code", "wiki"]
ROUTER_SOURCES: tuple[RouterSource, ...] = get_args(RouterSource)

ReplyForm = Literal["raw_results", "summary", "detailed_report"]
REPLY_FORMS: tuple[ReplyForm, ...] = get_args(ReplyForm)
# The capability a registered agent declares to serve each form of reply for
# the sources it declares (its ``modalities``).
CAPABILITY_OF_FORM: dict[ReplyForm, str] = {
    "raw_results": "retrieval",
    "summary": "summarization",
    "detailed_report": "detailed_report",
}


def route_key(source: str, form: str) -> str:
    """The name of one route, ``<source>:<form>``, as a tenant's routing
    configuration keys the agent it uses for it (``route_agents``)."""
    return f"{source}:{form}"


ROUTE_KEYS: frozenset[str] = frozenset(
    route_key(source, form) for source in ROUTER_SOURCES for form in REPLY_FORMS
)


def route_agents_problems(route_agents: Mapping[str, str]) -> list[str]:
    """What a tenant's ``route_agents`` gets wrong, a line per key that names
    no route and per route given no agent name, in key order. Whether a named
    agent is registered is not checked: a request for a route whose named
    agent does not serve it goes to the configured one."""
    problems = []
    for key, agent in sorted(route_agents.items()):
        if key not in ROUTE_KEYS:
            problems.append(
                f"route_agents.{key}: not a route; a route is <source>:<form> "
                f"with a source of {', '.join(ROUTER_SOURCES)} and a form of "
                f"{', '.join(REPLY_FORMS)}"
            )
        elif not agent.strip():
            problems.append(f"route_agents.{key}: names no agent")
    return problems


# The capabilities a registered agent declares to plan a request's further
# searches and to write its cited answer.
SEARCH_PLAN_CAPABILITY = "search_planning"
CITED_ANSWER_CAPABILITY = "cited_answer"
PLANNED_SEARCH_CAPABILITIES: tuple[str, ...] = (
    SEARCH_PLAN_CAPABILITY,
    CITED_ANSWER_CAPABILITY,
)


def capability_agents_problems(capability_agents: Mapping[str, str]) -> list[str]:
    """What a tenant's ``capability_agents`` gets wrong, a line per key that
    is no capability a tenant can name an agent for and per capability given
    no agent name, in key order. Whether a named agent is registered is not
    checked: a request whose named agent is not there goes to the configured
    one."""
    problems = []
    for key, agent in sorted(capability_agents.items()):
        if key not in PLANNED_SEARCH_CAPABILITIES:
            problems.append(
                f"capability_agents.{key}: not a capability an agent is named "
                f"for; those are {', '.join(PLANNED_SEARCH_CAPABILITIES)}"
            )
        elif not agent.strip():
            problems.append(f"capability_agents.{key}: names no agent")
    return problems


# What a request fixes of its own route: ``{"source": ..., "form": ...}``,
# either or both. The gateway takes each given value as decided and asks its
# router only for the other.
ROUTE_CONTEXT_KEY = "route"
# The gateway's source or form decision for a value the request fixed.
FIXED_DECISION = "fixed"


def fixed_route(context: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """``(source, form)`` a request fixes under ``context["route"]``, each
    None when the request leaves it to the router.

    Raises:
        ValueError: ``context["route"]`` is not a mapping of ``source`` and
            ``form``, or one of them is outside its vocabulary.
    """
    route = context.get(ROUTE_CONTEXT_KEY)
    if route is None:
        return None, None
    if not isinstance(route, Mapping) or set(route) - {"source", "form"}:
        raise ValueError(
            f"context['{ROUTE_CONTEXT_KEY}'] must be a mapping of 'source' "
            f"and 'form', got {route!r}"
        )
    source, form = route.get("source"), route.get("form")
    if source is not None and source not in ROUTER_SOURCES:
        raise ValueError(
            f"context['{ROUTE_CONTEXT_KEY}']['source'] must be one of "
            f"{', '.join(ROUTER_SOURCES)}, got {source!r}"
        )
    if form is not None and form not in REPLY_FORMS:
        raise ValueError(
            f"context['{ROUTE_CONTEXT_KEY}']['form'] must be one of "
            f"{', '.join(REPLY_FORMS)}, got {form!r}"
        )
    return source, form


QueryStyle = Literal["phrase", "question", "description"]
QUERY_STYLES: tuple[QueryStyle, ...] = get_args(QueryStyle)

QueryKind = Literal["question", "short_phrase", "request", "description"]
QUERY_KINDS: tuple[QueryKind, ...] = get_args(QueryKind)

# What the router's adapters see before each query, in training and serving.
ROUTER_QUERY_PREFIX = "search: "

ROUTER_INSTRUCTION = (
    "Which collection should be searched to find what this search is looking for?"
)
ROUTER_CRITERIA: dict[RouterSource, str] = {
    "video": "Videos: recordings with motion over time, showing actions and "
    "events, often with speech and sound",
    "image": "Photos and images: single still pictures",
    "audio": "Audio: sound recordings, music, podcasts and speech, with no pictures",
    "document": "Documents: PDFs and scanned pages such as forms, letters, reports "
    "and papers, with text, tables and charts",
    "code": "Code: a software project's source files, with functions, classes, "
    "settings and comments",
    "wiki": "Wiki: the team's own pages recording decisions, plans and summaries "
    "of its content",
}

RouterSteps = Literal["one", "several"]

# Asked beside the source question, under the steps adapter.
STEPS_INSTRUCTION = "Can one search answer this, or does it need several steps of work?"
STEPS_CRITERIA: dict[RouterSteps, str] = {
    "one": "One search: find or show a single item, or answer a question from it",
    "several": "Several steps: analyse, compare, evaluate or write a report from "
    "several things found",
}

RouterWants = Literal["answer", "items"]

# Asked beside the steps question, of the router's base model.
WANTS_INSTRUCTION = (
    "Is this a question to answer, or a description of something to find?"
)
WANTS_CRITERIA: dict[RouterWants, str] = {
    "answer": "A question: asks what, why, how, who, when, whether, or to "
    "explain, compare or summarise",
    "items": "A description: words describing a clip, picture, recording, "
    "page or file to find",
}

RouterForm = Literal["report", "summary", "neither"]

# Asked beside the wants question, of the router's base model.
FORM_INSTRUCTION = "Does this ask for a written report or a summary of what is found?"
FORM_CRITERIA: dict[RouterForm, str] = {
    "report": "A report: asks to write a detailed report, a write-up or a full analysis",
    "summary": "A summary: asks to summarise, give an overview or list the key points",
    "neither": "Neither: asks a question, or describes items to find",
}

# Asked of the router's base model about the query as typed. The labels are
# the tenant's step agents, each with what its configuration says it does,
# and ``STEP_AGENT_NONE``.
STEP_AGENT_INSTRUCTION = (
    "Beyond finding items and answering from them, which agent's work does "
    "this request ask for?"
)
STEP_AGENT_NONE = "none"
STEP_AGENT_NONE_CRITERION = (
    "None: find items, or answer, explain, compare or summarise from what is found"
)
# The least probability at which the router names an agent for a step.
STEP_AGENT_FLOOR = 0.8

AnswerSupport = Literal["supported", "unsupported"]

# Asked of a sentence of a written answer with a source it cites, as
# ``SUPPORT_TEXT``.
SUPPORT_INSTRUCTION = "Does the source say what the claim says?"
SUPPORT_CRITERIA: dict[AnswerSupport, str] = {
    "supported": "Supported: the source states the claim",
    "unsupported": "Unsupported: the source does not state the claim",
}
SUPPORT_TEXT = "Claim: {claim}\nSource: {source}"

_INTERROGATIVES = frozenset(
    "what which who whom whose where when why how is are was were do does did "
    "can could should would will has have".split()
)
_PHRASE_MAX_WORDS = 4


def query_style(query: str) -> QueryStyle:
    """``question`` when it ends with "?" or opens with an interrogative,
    ``phrase`` when it is at most four words, else ``description``."""
    words = re.findall(r"[\w']+", query.lower())
    if query.rstrip().endswith("?") or (words and words[0] in _INTERROGATIVES):
        return "question"
    if len(words) <= _PHRASE_MAX_WORDS:
        return "phrase"
    return "description"
