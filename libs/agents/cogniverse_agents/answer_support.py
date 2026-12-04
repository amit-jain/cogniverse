"""Whether a written answer says only what the items it cites say.

The router service's base model reads each sentence beside a source it cites
and answers ``SUPPORT_INSTRUCTION``. A source longer than one request holds
is read in overlapping windows; a sentence is supported when any window of
any source it cites is.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

from cogniverse_core.common.models.model_loaders import (
    GLICLASS_MAX_CHARS_PER_REQUEST,
)
from cogniverse_core.common.router_vocabulary import (
    SUPPORT_CRITERIA,
    SUPPORT_INSTRUCTION,
    SUPPORT_TEXT,
)

# A sentence, then the text of each item it cites.
CitedSentence = Tuple[str, Sequence[str]]


def support_texts(sentence: str, source: str) -> List[str]:
    """``sentence`` beside ``source`` as the router service reads them: one
    text when it fits a request, else one per window of ``source``, each
    window sharing half its length with the one before. Raises ``ValueError``
    for a sentence that leaves a window no room."""
    room = GLICLASS_MAX_CHARS_PER_REQUEST - len(
        SUPPORT_TEXT.format(claim=sentence, source="")
    )
    if room < 2:
        raise ValueError(
            f"a sentence of {len(sentence)} characters leaves no room for its "
            f"source in a request of {GLICLASS_MAX_CHARS_PER_REQUEST}"
        )
    step = room // 2
    starts = range(0, max(len(source) - step, 1), step)
    return [
        SUPPORT_TEXT.format(claim=sentence, source=source[start : start + room])
        for start in starts
    ]


def unsupported_sentences(client: Any, sentences: Sequence[CitedSentence]) -> List[str]:
    """The sentences of ``sentences`` that no source they cite supports, in
    order; a sentence citing nothing, or only items with no text, is one.
    Blocking: one call to the router service per request its texts fill;
    its failure raises."""
    texts: List[str] = []
    owner: List[int] = []
    for position, (sentence, sources) in enumerate(sentences):
        for source in sources:
            if not source.strip():
                continue
            windows = support_texts(sentence, source)
            texts.extend(windows)
            owner.extend([position] * len(windows))
    supported = set()
    if texts:
        answers = client.classify(texts, SUPPORT_INSTRUCTION, SUPPORT_CRITERIA)
        for position, answer in zip(owner, answers):
            if answer["supported"] > answer["unsupported"]:
                supported.add(position)
    return [
        sentence
        for position, (sentence, _) in enumerate(sentences)
        if position not in supported
    ]
