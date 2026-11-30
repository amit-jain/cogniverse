"""The router's vocabulary: the content sources it chooses between and how a
search query is phrased.

A source is the ``type`` of a backend profile; a tenant's sources are the
types of the profiles it can serve, in ``ROUTER_SOURCES`` order."""

from __future__ import annotations

import re
from typing import Literal, get_args

RouterSource = Literal["video", "image", "audio", "document", "code", "wiki"]
ROUTER_SOURCES: tuple[RouterSource, ...] = get_args(RouterSource)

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

# Asked of the router's base model, with no adapter, beside the source
# question.
STEPS_INSTRUCTION = "Can one search answer this, or does it need several steps of work?"
STEPS_CRITERIA: dict[RouterSteps, str] = {
    "one": "One search: find or show a single item, or answer a question from it",
    "several": "Several steps: analyse, compare, evaluate or write a report from "
    "several things found",
}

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
