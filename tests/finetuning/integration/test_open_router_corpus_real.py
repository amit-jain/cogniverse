"""Open router examples downloaded from the Hugging Face Hub at their pinned
revisions."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path

import pytest

from cogniverse_core.adapters.storage import (
    S3StorageConfig,
    configure_adapter_storage_defaults,
)
from cogniverse_finetuning.dataset.open_router_corpus import (
    file_sha256,
    load_open_router_corpus,
    mirror_fetch,
    read_open_router_manifest,
    write_open_router_mirror,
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


def test_the_pinned_docs_questions_come_one_per_page(tmp_path):
    (source,) = [s for s in read_open_router_manifest() if s.name == "k8s_docs"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sources": [{**asdict(source), "limit": 4}]}))

    examples = load_open_router_corpus(path, str(tmp_path / "cache"))

    assert [(e.query, e.label, e.group, e.origin) for e in examples] == [
        (query, "document", f"k8s_docs:{page}", f"{ORIGIN}#{line}")
        for query, page, line in [
            ("What does Kubernetes facilitate?", "concepts", 0),
            (
                "What reclaim policy makes dynamically provisioned "
                "PersistentVolumes eligible for garbage collection?",
                "concepts_architecture_garbage-collection",
                2,
            ),
            (
                "Does Kubernetes directly support hybrid clusters?",
                "concepts_cluster-administration",
                11,
            ),
            (
                "What do add-ons do in Kubernetes?",
                "concepts_cluster-administration_addons",
                12,
            ),
        ]
    ]


ORIGIN = "evgenypal/k8s-docs-rag-bench@f81942075443:qa_train.jsonl"

MEETINGS = "Ahren09/QMSum@47b79b6206d9:data/train-00000-of-00001.parquet"


def test_the_pinned_meeting_questions_come_three_per_meeting(tmp_path):
    sources = {s.name: s for s in read_open_router_manifest()}
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "sources": [
                    {**asdict(sources["qmsum_ami"]), "limit": 2},
                    {**asdict(sources["qmsum_icsi"]), "limit": 2},
                ]
            }
        )
    )

    examples = load_open_router_corpus(path, str(tmp_path / "cache"))

    assert [(e.query, e.label, e.group, e.origin) for e in examples] == [
        (query, "wiki", f"{source}:{meeting}", f"{MEETINGS}#{position}")
        for source, meeting, position, queries in [
            (
                "qmsum_ami",
                "ES2002a",
                41,
                [
                    "Summarize the groupmates' self-introduction and the project "
                    "introduction.",
                    "Summarize the job role for each groupmate.",
                    "What did the group discuss about the email they received on "
                    "the project announcement?",
                ],
            ),
            (
                "qmsum_ami",
                "ES2002b",
                42,
                [
                    "Summarize the presentation on market inspirations.",
                    "What did Marketing think of installing a new remote control "
                    "when presenting the second inspiration on technology "
                    "simplicity?",
                    "What's the conclusion on the age group when discussing the "
                    "target group and why?",
                ],
            ),
            (
                "qmsum_icsi",
                "Bdb001",
                0,
                [
                    "Summarize the discussion about the current XML format to link "
                    "up different components in data",
                    "What did F think about the current XML format to link up "
                    "different components in data?",
                    "What did A think about the current XML format to link up "
                    "different components in data?",
                ],
            ),
            (
                "qmsum_icsi",
                "Bed004",
                1,
                [
                    "Summarize the details about setting up the wizard and "
                    "recruiting participants",
                    "What did Grad D and Grad C discuss about who was acting as the "
                    "computer and wizard?",
                    "What did the Professor think about hiring Fey?",
                ],
            ),
        ]
        for query in queries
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


ECONOMICS_KEY = (
    "open-router-corpus/vidore/economics_reports_v2/"
    "{revision}/queries/test-00000-of-00001.parquet"
)


def _mirror_manifest(tmp_path):
    """The economics query source and a content source, as shipped."""
    sources = {s.name: s for s in read_open_router_manifest()}
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "sources": [
                    {**asdict(sources["vidore_v2_economics"]), "limit": 3},
                    asdict(sources["fsd50k"]),
                ]
            }
        )
    )
    return path, sources["vidore_v2_economics"]


def _keys(minio, bucket):
    listed = minio.boto3_client().list_objects_v2(Bucket=bucket)
    return sorted(entry["Key"] for entry in listed.get("Contents", []))


def test_a_mirrored_corpus_loads_what_the_hub_does_and_mirrors_once(
    tmp_path, minio, corpus_mirror
):
    bucket, root = corpus_mirror
    manifest, economics = _mirror_manifest(tmp_path)
    hub_cache = str(tmp_path / "hub")

    first = write_open_router_mirror(root, manifest, hub_cache)
    second = write_open_router_mirror(root, manifest, hub_cache)
    from_mirror = load_open_router_corpus(
        manifest, str(tmp_path / "mirror-cache"), fetch=mirror_fetch(root)
    )

    assert (first, second) == (
        {"vidore_v2_economics": "uploaded"},
        {"vidore_v2_economics": "present"},
    )
    assert _keys(minio, bucket) == [ECONOMICS_KEY.format(revision=economics.revision)]
    assert from_mirror == load_open_router_corpus(manifest, hub_cache)
    assert [e.query for e in from_mirror] == ECONOMICS


def test_a_mirrored_object_with_other_bytes_is_refused_then_replaced(
    tmp_path, minio, corpus_mirror
):
    bucket, root = corpus_mirror
    manifest, economics = _mirror_manifest(tmp_path)
    key = ECONOMICS_KEY.format(revision=economics.revision)
    minio.boto3_client().put_object(Bucket=bucket, Key=key, Body=b"not the parquet")
    junk = tmp_path / "junk"
    junk.write_bytes(b"not the parquet")

    with pytest.raises(ValueError) as refused:
        load_open_router_corpus(
            manifest, str(tmp_path / "cache"), fetch=mirror_fetch(root)
        )
    replaced = write_open_router_mirror(root, manifest, str(tmp_path / "hub"))

    assert str(refused.value) == (
        f"open router source vidore_v2_economics "
        f"(vidore/economics_reports_v2@{economics.revision} "
        f"queries/test-00000-of-00001.parquet) has sha256 {file_sha256(str(junk))}, "
        f"not the pinned {economics.sha256}"
    )
    assert replaced == {"vidore_v2_economics": "uploaded"}
    assert [
        e.query
        for e in load_open_router_corpus(
            manifest, str(tmp_path / "cache"), fetch=mirror_fetch(root)
        )
    ] == ECONOMICS


def test_a_source_missing_from_the_mirror_raises_naming_it_and_its_key(
    tmp_path, corpus_mirror
):
    bucket, root = corpus_mirror
    manifest, economics = _mirror_manifest(tmp_path)

    with pytest.raises(RuntimeError) as raised:
        load_open_router_corpus(
            manifest, str(tmp_path / "cache"), fetch=mirror_fetch(root)
        )

    assert str(raised.value) == (
        "could not fetch open router source vidore_v2_economics "
        f"(vidore/economics_reports_v2@{economics.revision} "
        "queries/test-00000-of-00001.parquet)"
    )
    key = ECONOMICS_KEY.format(revision=economics.revision)
    assert str(raised.value.__cause__) == (
        f"Source adapter not found: s3://{bucket}/{key}"
    )


def test_an_unreachable_mirror_raises_instead_of_reading_as_empty(
    tmp_path, corpus_mirror
):
    _bucket, root = corpus_mirror
    manifest, _economics = _mirror_manifest(tmp_path)
    configure_adapter_storage_defaults(
        S3StorageConfig(
            endpoint_url="http://127.0.0.1:9", access_key="none", secret_key="none"
        )
    )

    with pytest.raises(RuntimeError) as reading:
        load_open_router_corpus(
            manifest, str(tmp_path / "cache"), fetch=mirror_fetch(root)
        )
    with pytest.raises(RuntimeError) as writing:
        write_open_router_mirror(root, manifest, str(tmp_path / "hub"))

    assert str(reading.value).startswith(
        "could not fetch open router source vidore_v2_economics "
    )
    assert type(reading.value.__cause__) is RuntimeError
    assert str(writing.value).startswith(f"failed to check adapter at {root}/")


def test_concurrent_mirror_loads_into_one_cache_agree(tmp_path, corpus_mirror):
    _bucket, root = corpus_mirror
    manifest, _economics = _mirror_manifest(tmp_path)
    write_open_router_mirror(root, manifest, str(tmp_path / "hub"))
    cache = tmp_path / "cache"
    barrier = threading.Barrier(4, timeout=120)
    loaded, errors = [], []

    def load():
        barrier.wait()
        try:
            loaded.append(
                load_open_router_corpus(manifest, str(cache), fetch=mirror_fetch(root))
            )
        except Exception as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=load) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert [[e.query for e in examples] for examples in loaded] == [ECONOMICS] * 4
    assert sorted(
        str(path.relative_to(cache)) for path in cache.rglob("*") if path.is_file()
    ) == [
        str(
            Path("mirror")
            / _economics.hf_id
            / _economics.revision
            / _economics.file
            / Path(_economics.file).name
        )
    ]
