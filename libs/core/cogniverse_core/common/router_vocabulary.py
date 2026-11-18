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
