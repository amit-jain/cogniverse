"""The index router's vocabulary: the indexes it chooses between and how a
search query is phrased."""

from __future__ import annotations

import re
from typing import Literal, get_args

RouterIndex = Literal["video", "image", "audio", "document"]
ROUTER_INDEXES: tuple[RouterIndex, ...] = get_args(RouterIndex)

QueryStyle = Literal["phrase", "question", "description"]
QUERY_STYLES: tuple[QueryStyle, ...] = get_args(QueryStyle)

QueryKind = Literal["question", "short_phrase", "request", "description"]
QUERY_KINDS: tuple[QueryKind, ...] = get_args(QueryKind)

# What the router's adapters see before each query, in training and serving.
ROUTER_QUERY_PREFIX = "search: "

ROUTER_INSTRUCTION = (
    "Which collection should be searched to find what this search is looking for?"
)
ROUTER_CRITERIA: dict[RouterIndex, str] = {
    "video": "Videos: recordings with motion over time, showing actions and "
    "events, often with speech and sound",
    "image": "Photos and images: single still pictures",
    "audio": "Audio: sound recordings, music, podcasts and speech, with no pictures",
    "document": "Documents: PDFs and scanned pages such as forms, letters, reports "
    "and papers, with text, tables and charts",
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
