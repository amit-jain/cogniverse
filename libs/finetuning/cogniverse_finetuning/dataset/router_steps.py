"""Training examples for the router's steps question: does one search answer
a query, or does it need several steps of work. Requests the student LM wrote
about open-corpus items are recorded and replayed; one-search queries drawn
from the open corpus balance them."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, get_args

from cogniverse_core.common.router_vocabulary import (
    ROUTER_SOURCES,
    STEPS_CRITERIA,
    RouterSteps,
    query_style,
)
from cogniverse_finetuning.dataset.open_router_corpus import (
    PhraseWriter,
    read_open_router_manifest,
)
from cogniverse_finetuning.dataset.router_dataset import RouterExample

logger = logging.getLogger(__name__)

STEPS_WRITTEN = Path(__file__).with_name("router_steps_written.json")
STEPS_LABELS: tuple[RouterSteps, ...] = get_args(RouterSteps)
# What a written request is, and the label it carries.
STEPS_WRITTEN_KINDS: Dict[str, RouterSteps] = {"several": "several", "two_part": "one"}
STEPS_LIBRARY = {
    "video": "video clips",
    "image": "photos",
    "audio": "sound recordings and podcasts",
    "document": "PDF documents and reports",
    "code": "a software project's source code",
    "wiki": "a team's wiki pages",
}
STEPS_TASKS = (
    "a comparison of several items",
    "an evaluation or critique of what several items show",
    "a written summary across several items",
    "a report built from several items",
    "an analysis of patterns or trends across many items",
    "a ranked list with reasons",
    "an explanation that needs evidence from several items",
    "an investigation that takes several steps",
    "a review of how something changed across items",
)
STEPS_FORMS = (
    "as a question of at most 18 words",
    "as a short instruction of at most 12 words",
    "as a casual chat message of at most 20 words",
    "in under ten words",
    "as a detailed instruction of at most 35 words",
    "as a polite request of at most 20 words",
    "as a terse lowercase note of at most 9 words",
)


def text_key(query: str) -> str:
    return " ".join(query.split()).casefold()


def several_steps_prompt(first: RouterExample, second: RouterExample, position: int):
    """The request for one several-steps request about two items of one
    source. The task and the form turn with ``position``."""
    task = STEPS_TASKS[position % len(STEPS_TASKS)]
    form = STEPS_FORMS[position % len(STEPS_FORMS)]
    return (
        "Users type requests into an assistant over a library of "
        f"{STEPS_LIBRARY[first.label]}. Two things in the library are about:\n"
        f"- {first.query}\n- {second.query}\n\n"
        f"Write ONE request from a user who wants {task} on that subject "
        "matter. It must need several steps of work, not a lookup of one item. "
        f"Write it {form}. Do not copy the two lines above. Reply with the "
        "request only, no quotes."
    )


def two_part_search_prompt(first: RouterExample, second: RouterExample, position: int):
    """The request for one search that asks for two items, which stays one
    search. The form turns with ``position``."""
    form = STEPS_FORMS[position % len(STEPS_FORMS)]
    return (
        "A user wants to find two things in their library:\n"
        f"- ({STEPS_LIBRARY[first.label]}) {first.query}\n"
        f"- ({STEPS_LIBRARY[second.label]}) {second.query}\n\n"
        "Write ONE search request asking for both, in the user's own words, "
        f"{form}. It is only a search for the two things: no analysis, no "
        "comparison, no summary. Reply with the request only, no quotes."
    )


def steps_check_prompt(query: str) -> str:
    """The question whose answer keeps or drops a written several-steps
    request: ``B`` keeps it."""
    return (
        f"A user typed this into an assistant over their library:\n{query}\n\n"
        f"Which describes it?\nA. {STEPS_CRITERIA['one']}\n"
        f"B. {STEPS_CRITERIA['several']}\nReply with A or B only."
    )


async def write_router_steps(
    examples: Sequence[RouterExample],
    writer: PhraseWriter,
    judge: PhraseWriter,
    several: int,
    two_part: int,
    seed: int,
) -> List[RouterExample]:
    """``several`` several-steps requests, each about two items of one source
    taken in turn from the sources of ``examples``, then ``two_part`` searches
    for two items of any sources, written by ``writer`` and kept in the first
    item's group. A several-steps request is kept only when ``judge`` answers
    ``steps_check_prompt`` with ``B``; a reply that is empty, spans lines or
    repeats an earlier one is dropped. A writer or judge that fails raises
    naming the item."""
    by_source: Dict[str, List[RouterExample]] = {}
    for example in examples:
        by_source.setdefault(example.label, []).append(example)
    sources = sorted(by_source)
    rng = random.Random(seed)
    jobs = []
    for position in range(several):
        first, second = rng.sample(by_source[sources[position % len(sources)]], 2)
        jobs.append(("several", first, several_steps_prompt(first, second, position)))
    for position in range(two_part):
        first = rng.choice(by_source[rng.choice(sources)])
        second = rng.choice(by_source[rng.choice(sources)])
        jobs.append(
            ("two_part", first, two_part_search_prompt(first, second, position))
        )

    written: List[RouterExample] = []
    seen: set[str] = set()
    dropped: Counter = Counter()
    for kind, item, prompt in jobs:
        try:
            query = (await writer(prompt)).strip().strip('"').strip()
            if not query or "\n" in query or text_key(query) in seen:
                dropped[f"{kind}:malformed_or_repeat"] += 1
                continue
            if kind == "several":
                verdict = (await judge(steps_check_prompt(query))).strip()
                if verdict[:1].upper() != "B":
                    dropped["several:judged_one_search"] += 1
                    continue
        except Exception as exc:
            raise RuntimeError(
                f"steps request writer failed for item {item.group}"
            ) from exc
        seen.add(text_key(query))
        written.append(
            RouterExample(
                query=query,
                label=STEPS_WRITTEN_KINDS[kind],
                source="open",
                group=item.group,
                style=query_style(query),
                origin=f"{kind}:{item.group}",
            )
        )
    logger.info("steps requests kept %d, dropped %s", len(written), dict(dropped))
    return written


def save_written_steps(rows: Sequence[RouterExample], path: Path) -> None:
    """Record written requests so training replays them instead of an LM."""
    Path(path).write_text(
        json.dumps(
            [
                {
                    "query": r.query,
                    "label": r.label,
                    "group": r.group,
                    "origin": r.origin,
                }
                for r in rows
            ],
            indent=1,
        )
        + "\n"
    )


def load_written_steps(
    path: Optional[Path] = None, manifest: Optional[Path] = None
) -> List[RouterExample]:
    """The recorded requests at ``path`` (the shipped ones when None),
    refusing one whose group names a source ``manifest`` does not list, whose
    label is not a steps label, or whose origin names another kind of request
    than its label."""
    sources = {source.name for source in read_open_router_manifest(manifest)}
    recorded = []
    for row in json.loads(Path(path or STEPS_WRITTEN).read_text()):
        source = row["group"].split(":", 1)[0]
        if source not in sources:
            raise ValueError(
                f"recorded request {row['query']!r} comes from {source}, which "
                "is not a source in the open router manifest"
            )
        if row["label"] not in STEPS_LABELS:
            raise ValueError(
                f"recorded request {row['query']!r} has label {row['label']!r}, "
                f"not one of {list(STEPS_LABELS)}"
            )
        kind = row["origin"].split(":", 1)[0]
        if STEPS_WRITTEN_KINDS.get(kind) != row["label"]:
            raise ValueError(
                f"recorded request {row['query']!r} has origin {row['origin']!r} "
                f"with label {row['label']!r}"
            )
        recorded.append(
            RouterExample(
                query=row["query"],
                label=row["label"],
                source="open",
                group=row["group"],
                style=query_style(row["query"]),
                origin=row["origin"],
            )
        )
    return recorded


def draw_open_queries(
    opened: Sequence[RouterExample],
    needed: int,
    taken: set[str],
    rng: random.Random,
    label: str,
) -> List[RouterExample]:
    """Up to ``needed`` queries of ``opened`` carrying ``label``. The draw
    takes the sources in ``ROUTER_SOURCES`` order in turn, each in an order
    shuffled by ``rng``, skips a query whose text is in ``taken`` and adds
    each drawn one to it."""
    pools = []
    for source in ROUTER_SOURCES:
        pool = [e for e in opened if e.label == source]
        rng.shuffle(pool)
        if pool:
            pools.append(pool)
    drawn: List[RouterExample] = []
    while len(drawn) < needed and any(pools):
        for pool in pools:
            while pool and len(drawn) < needed:
                example = pool.pop()
                key = text_key(example.query)
                if key in taken:
                    continue
                taken.add(key)
                drawn.append(
                    RouterExample(
                        query=example.query,
                        label=label,
                        source="open",
                        group=example.group,
                        style=example.style,
                        origin=example.origin,
                    )
                )
                break
    return drawn


def steps_examples(
    written: Sequence[RouterExample], opened: Sequence[RouterExample], seed: int
) -> List[RouterExample]:
    """The written requests, then one-search queries drawn from ``opened``
    (the open router corpus, whose every query is one search) by
    ``draw_open_queries`` until both labels have as many examples. Too few
    open queries to balance the labels raises."""
    counts = Counter(example.label for example in written)
    needed = counts["several"] - counts["one"]
    taken = {text_key(example.query) for example in written}
    drawn = draw_open_queries(opened, needed, taken, random.Random(seed), "one")
    if len(drawn) < needed:
        raise ValueError(
            f"steps training has {counts['several']} several-steps requests and "
            f"{counts['one'] + len(drawn)} one-search examples: the open corpus "
            f"holds too few queries to balance them"
        )
    return [*written, *drawn]
