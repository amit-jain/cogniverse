"""Open router examples downloaded from the Hugging Face Hub at their pinned
revisions."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict

import pytest

from cogniverse_finetuning.dataset.open_router_corpus import (
    load_open_router_corpus,
    read_open_router_manifest,
)

pytestmark = pytest.mark.integration

ECONOMICS = [
    "How do the fiscal challenges in small states compare to those in larger "
    "economies?",
    "What are the key risks identified in the global economic outlook?",
    "How might climate change impact the banking sector in emerging markets?",
]


def _one_source_manifest(tmp_path, **overrides):
    (source,) = [
        s for s in read_open_router_manifest() if s.name == "vidore_v2_economics"
    ]
    entry = {**asdict(source), "limit": 3, **overrides}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sources": [entry]}))
    return path


def test_the_pinned_revision_yields_its_first_english_queries(tmp_path):
    examples = load_open_router_corpus(
        _one_source_manifest(tmp_path), str(tmp_path / "cache")
    )

    assert [(e.query, e.label, e.group, e.style) for e in examples] == [
        (query, "document", f"vidore_v2_economics:{i}", "question")
        for i, query in enumerate(ECONOMICS)
    ]


def test_concurrent_loads_into_one_cache_agree(tmp_path):
    manifest = _one_source_manifest(tmp_path)
    cache = str(tmp_path / "cache")
    barrier = threading.Barrier(3, timeout=120)
    loaded, errors = [], []

    def load():
        barrier.wait()
        try:
            loaded.append(load_open_router_corpus(manifest, cache))
        except Exception as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=load) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert [[e.query for e in examples] for examples in loaded] == [ECONOMICS] * 3


def test_a_revision_the_hub_does_not_have_raises_naming_the_source(tmp_path):
    missing = "0" * 40
    manifest = _one_source_manifest(tmp_path, revision=missing)

    with pytest.raises(RuntimeError) as raised:
        load_open_router_corpus(manifest, str(tmp_path / "cache"))

    assert str(raised.value) == (
        "could not fetch open router source vidore_v2_economics "
        f"(vidore/economics_reports_v2@{missing} queries/test-00000-of-00001.parquet)"
    )
    assert type(raised.value.__cause__).__name__ == "RemoteEntryNotFoundError"
