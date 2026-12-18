#!/usr/bin/env python3
"""Record the router queries the open corpus replays.

The student LM (``llm_config.primary`` in ``configs/config.json``, reached at
``--api-base`` when given) writes them through the ``RouterQueryGenerator``
the product uses for tenant items:

- ``phrases``: one short phrase per item of ``open_router_phrase_items`` of
  the query sources, into the manifest's ``phrases`` file;
- ``written``: every query kind for each item of
  ``open_router_content_items``, into the manifest's ``written`` file.

The file is saved after every batch, and a rerun skips the items it already
holds, so a failed LM call loses one batch. Delete the file to re-record.

    uv run python scripts/record_open_router_queries.py phrases \\
        --items-per-label 200 --api-base http://localhost:33910/v1
    uv run python scripts/record_open_router_queries.py written \\
        --api-base http://localhost:33910/v1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import dspy

from cogniverse_finetuning.dataset.open_router_corpus import (
    MANIFEST,
    PHRASES,
    WRITTEN,
    load_open_router_corpus,
    load_recorded_router_queries,
    open_router_content_items,
    open_router_phrase_items,
    save_recorded_router_queries,
    write_open_router_phrases,
    write_open_router_queries,
)
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_synthetic.dspy_modules import dspy_router_query_writer
from cogniverse_synthetic.generators.router_queries import RouterQueryGenerator

REPO_ROOT = Path(__file__).resolve().parents[1]


def _query_examples(cache_dir: str):
    """The query sources' examples without any recorded queries."""
    raw = json.loads(MANIFEST.read_text())
    raw.pop("phrases", None)
    raw.pop("written", None)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / MANIFEST.name
        manifest.write_text(json.dumps(raw))
        return load_open_router_corpus(manifest, cache_dir)


def _todo(args):
    """Items still to write, with each item's group and the writing call."""
    if args.mode == "phrases":
        items = open_router_phrase_items(
            _query_examples(args.cache_dir), args.items_per_label
        )
        return items, (lambda item: item.group), write_open_router_phrases
    items = open_router_content_items(cache_dir=args.cache_dir)
    return items, (lambda item: item["source_id"]), write_open_router_queries


async def _record(args) -> None:
    out = Path(args.out or (PHRASES if args.mode == "phrases" else WRITTEN))
    recorded = load_recorded_router_queries(out) if out.exists() else []
    done = {row.group for row in recorded}
    items, group_of, write = _todo(args)
    todo = [item for item in items if group_of(item) not in done]
    print(f"{len(items)} items, {len(items) - len(todo)} already written")
    llm = json.loads((REPO_ROOT / "configs/config.json").read_text())["llm_config"]
    endpoint = LLMEndpointConfig.from_dict(
        {**llm["primary"], **({"api_base": args.api_base} if args.api_base else {})}
    )
    generator = RouterQueryGenerator(
        query_writer=dspy_router_query_writer,
        writer_timeout_seconds=args.writer_timeout,
    )
    with dspy.context(lm=create_dspy_lm(endpoint)):
        for start in range(0, len(todo), args.batch):
            batch = todo[start : start + args.batch]
            recorded += await write(batch, generator)
            save_recorded_router_queries(recorded, out)
            print(f"{start + len(batch)}/{len(todo)} items, {len(recorded)} queries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=["phrases", "written"])
    parser.add_argument("--items-per-label", type=int)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--writer-timeout", type=float, default=210.0)
    parser.add_argument("--api-base")
    parser.add_argument("--cache-dir", default="outputs/open_router_corpus")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.mode == "phrases" and args.items_per_label is None:
        parser.error("phrases needs --items-per-label")
    asyncio.run(_record(args))


if __name__ == "__main__":
    main()
