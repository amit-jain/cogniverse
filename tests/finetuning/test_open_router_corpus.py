"""Router examples read from open datasets pinned by revision and license."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version

import pandas as pd
import pytest

from cogniverse_core.common.router_vocabulary import QUERY_KINDS
from cogniverse_finetuning.dataset.open_router_corpus import (
    ALLOWED_LICENSES,
    MANIFEST,
    PHRASES,
    SEARCH_PHRASE_WORDS,
    SEARCH_PHRASES,
    WRITTEN,
    file_sha256,
    load_open_router_corpus,
    load_recorded_router_queries,
    mirror_uri,
    open_router_content_items,
    open_router_phrase_items,
    read_open_router_manifest,
    save_recorded_router_queries,
    search_phrase_prompt,
    write_open_router_phrases,
    write_open_router_queries,
    write_open_router_search_phrases,
)
from cogniverse_finetuning.dataset.router_dataset import RouterExample, style_mix
from cogniverse_synthetic.generators.base import ContentRejection
from cogniverse_synthetic.generators.router_queries import RouterQueryGenerator

pytestmark = pytest.mark.unit

REVISION = "0123456789abcdef0123456789abcdef01234567"
UNFETCHED_SHA256 = "f" * 64


def _source(**overrides):
    source = {
        "name": "clips",
        "hf_id": "acme/clips",
        "revision": REVISION,
        "license": "cc-by-4.0",
        "label": "video",
        "file": "data/clips.parquet",
        "sha256": UNFETCHED_SHA256,
        "text_field": "captions",
        "group_field": "clip_id",
        "limit": 2,
        "per_row": 2,
    }
    source.update(overrides)
    return source


@pytest.fixture
def fixture_files(tmp_path):
    clips = tmp_path / "clips.parquet"
    pd.DataFrame(
        {
            "clip_id": ["c1", "c2", "c3"],
            "captions": [
                ["A man shovels snow off a driveway.", "Someone clears snow at dusk"],
                ["A dog runs along the beach and fetches a ball.", "dog on beach"],
                ["A girl practises piano scales.", "piano practice"],
            ],
        }
    ).to_parquet(clips)
    pages = tmp_path / "pages.parquet"
    pd.DataFrame(
        {
            "query_id": [0, 1, 2],
            "query": [
                "What are the key risks in the global outlook?",
                "Quels sont les risques ?",
                "  Explain   the emergency shutdown sequence ",
            ],
            "language": ["english", "french", "english"],
        }
    ).to_parquet(pages)
    return {"acme/clips": str(clips), "acme/pages": str(pages)}


def _pinned(source, files):
    """``source`` pinned to the bytes of its fixture file in ``files``."""
    if source["hf_id"] not in files:
        return source
    return {**source, "sha256": file_sha256(files[source["hf_id"]])}


def _manifest(tmp_path, sources, files=None):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"sources": [_pinned(source, files or {}) for source in sources]})
    )
    return path


def _local(files):
    def fetch(source, cache_dir):
        return files[source.hf_id]

    return fetch


def test_examples_come_from_the_pinned_files_in_file_order(tmp_path, fixture_files):
    manifest = _manifest(
        tmp_path,
        [
            _source(),
            _source(
                name="pages",
                hf_id="acme/pages",
                license="mit",
                label="document",
                file="queries/test.parquet",
                text_field="query",
                group_field="query_id",
                limit=5,
                per_row=1,
                where={"language": "english"},
            ),
        ],
        fixture_files,
    )

    examples = load_open_router_corpus(
        manifest, str(tmp_path / "cache"), fetch=_local(fixture_files)
    )

    assert examples == [
        RouterExample(
            query="A man shovels snow off a driveway.",
            label="video",
            source="open",
            group="clips:c1",
            style="description",
            origin="acme/clips@0123456789ab:data/clips.parquet#0",
        ),
        RouterExample(
            query="Someone clears snow at dusk",
            label="video",
            source="open",
            group="clips:c1",
            style="description",
            origin="acme/clips@0123456789ab:data/clips.parquet#0",
        ),
        RouterExample(
            query="A dog runs along the beach and fetches a ball.",
            label="video",
            source="open",
            group="clips:c2",
            style="description",
            origin="acme/clips@0123456789ab:data/clips.parquet#1",
        ),
        RouterExample(
            query="dog on beach",
            label="video",
            source="open",
            group="clips:c2",
            style="phrase",
            origin="acme/clips@0123456789ab:data/clips.parquet#1",
        ),
        RouterExample(
            query="What are the key risks in the global outlook?",
            label="document",
            source="open",
            group="pages:0",
            style="question",
            origin="acme/pages@0123456789ab:queries/test.parquet#0",
        ),
        RouterExample(
            query="Explain the emergency shutdown sequence",
            label="document",
            source="open",
            group="pages:2",
            style="description",
            origin="acme/pages@0123456789ab:queries/test.parquet#2",
        ),
    ]
    assert style_mix(examples) == {
        "document": {"phrase": 0, "question": 1, "description": 1},
        "video": {"phrase": 1, "question": 0, "description": 3},
    }


def test_a_repeated_query_within_a_label_is_kept_once(tmp_path):
    path = tmp_path / "dupes.parquet"
    pd.DataFrame(
        {"clip_id": ["c1", "c2"], "captions": [["dog on beach"], ["Dog on  beach"]]}
    ).to_parquet(path)
    files = {"acme/clips": str(path)}
    manifest = _manifest(tmp_path, [_source(per_row=1)], files)

    examples = load_open_router_corpus(
        manifest, str(tmp_path / "cache"), fetch=_local(files)
    )

    assert [(e.query, e.group) for e in examples] == [("dog on beach", "clips:c1")]


def test_an_unpinned_revision_is_refused(tmp_path):
    manifest = _manifest(tmp_path, [_source(revision="main")])

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(manifest)

    assert str(raised.value) == (
        "open router source clips must pin a 40-hex commit revision, not 'main'"
    )


@pytest.mark.parametrize("sha256", ["", "F" * 64, "f" * 63, None])
def test_a_source_without_a_pinned_file_digest_is_refused(tmp_path, sha256):
    source = _source(sha256=sha256)
    if sha256 is None:
        del source["sha256"]
    manifest = _manifest(tmp_path, [source])

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(manifest)

    assert str(raised.value) == (
        f"open router source clips must pin the sha256 of its file, not {sha256!r}"
    )


def test_a_fetched_file_other_than_the_pinned_bytes_is_refused(tmp_path, fixture_files):
    manifest = _manifest(tmp_path, [_source()])

    with pytest.raises(ValueError) as raised:
        load_open_router_corpus(
            manifest, str(tmp_path / "cache"), fetch=_local(fixture_files)
        )

    assert str(raised.value) == (
        f"open router source clips (acme/clips@{REVISION} data/clips.parquet) "
        f"has sha256 {file_sha256(fixture_files['acme/clips'])}, not the pinned "
        f"{UNFETCHED_SHA256}"
    )


def test_a_source_without_a_license_is_refused(tmp_path):
    source = _source()
    del source["license"]
    manifest = _manifest(tmp_path, [source])

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(manifest)

    assert str(raised.value) == "open router source clips has no license"


def test_a_license_outside_the_allowed_set_is_refused(tmp_path):
    manifest = _manifest(tmp_path, [_source(license="cc-by-nc-4.0")])

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(manifest)

    assert str(raised.value) == (
        "open router source clips is licensed 'cc-by-nc-4.0', not one of "
        f"{sorted(ALLOWED_LICENSES)}"
    )


def test_a_label_outside_the_router_sources_is_refused(tmp_path):
    manifest = _manifest(tmp_path, [_source(label="notes")])

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(manifest)

    assert str(raised.value) == (
        "open router source clips has label 'notes', not one of "
        "['video', 'image', 'audio', 'document', 'code', 'wiki']"
    )


def test_drop_words_leave_the_query_without_them(tmp_path):
    queries = tmp_path / "queries.parquet"
    pd.DataFrame(
        {
            "_id": ["q1", "q2", "q3"],
            "text": [
                '"python how to manipulate clipboard"',
                "how to use range with a dictionary Python",
                "get local path in python2",
            ],
        }
    ).to_parquet(queries)
    files = {"acme/queries": str(queries)}
    manifest = _manifest(
        tmp_path,
        [
            _source(
                name="queries",
                hf_id="acme/queries",
                license="c-uda-1.0",
                label="code",
                file="queries.parquet",
                text_field="text",
                group_field="_id",
                limit=3,
                per_row=1,
                drop_words=["python", "python2"],
            )
        ],
        files,
    )

    examples = load_open_router_corpus(
        manifest, str(tmp_path / "cache"), fetch=_local(files)
    )

    assert [(e.query, e.label, e.group) for e in examples] == [
        ('how to manipulate clipboard"', "code", "queries:q1"),
        ("how to use range with a dictionary", "code", "queries:q2"),
        ("get local path in", "code", "queries:q3"),
    ]


def test_per_group_takes_the_first_rows_of_each_group_from_a_jsonl_file(tmp_path):
    questions = tmp_path / "qa.jsonl"
    questions.write_text(
        "".join(
            json.dumps({"page": page, "question": question}) + "\n"
            for page, question in [
                ("concepts", "What does Kubernetes facilitate?"),
                ("concepts", "Which nodes does Kubernetes support?"),
                ("garbage-collection", "Are cross-namespace owner references allowed?"),
                ("concepts", "What is a Pod?"),
                ("addons", "What do add-ons do?"),
                ("logging", "What is the easiest logging method?"),
            ]
        )
    )
    files = {"acme/docs": str(questions)}
    manifest = _manifest(
        tmp_path,
        [
            _source(
                name="docs",
                hf_id="acme/docs",
                label="document",
                file="qa_train.jsonl",
                text_field="question",
                group_field="page",
                per_group=1,
                limit=3,
                per_row=1,
            )
        ],
        files,
    )

    examples = load_open_router_corpus(
        manifest, str(tmp_path / "cache"), fetch=_local(files)
    )

    assert [(e.query, e.label, e.group, e.origin) for e in examples] == [
        (
            "What does Kubernetes facilitate?",
            "document",
            "docs:concepts",
            "acme/docs@0123456789ab:qa_train.jsonl#0",
        ),
        (
            "Are cross-namespace owner references allowed?",
            "document",
            "docs:garbage-collection",
            "acme/docs@0123456789ab:qa_train.jsonl#2",
        ),
        (
            "What do add-ons do?",
            "document",
            "docs:addons",
            "acme/docs@0123456789ab:qa_train.jsonl#4",
        ),
    ]


def _meetings(tmp_path, records_of_m3=None):
    meetings = tmp_path / "meetings.parquet"
    pd.DataFrame(
        {
            "id": ["m1", "m2", "m3"],
            "topic": ["Product", "Academic", "Product"],
            "specific_query_list": [
                [
                    {"query": "What did the group decide about the budget?", "a": "x"},
                    {"query": "Summarize the kickoff.", "a": "y"},
                    {"query": "Who chose the colour?", "a": "z"},
                ],
                [{"query": "What did the Professor think about hiring?", "a": "x"}],
                records_of_m3
                or [
                    {"query": "Why was the launch moved?", "a": "x"},
                    {"query": "What did Marketing propose?", "a": "y"},
                ],
            ],
        }
    ).to_parquet(meetings)
    return {"acme/meetings": str(meetings)}


def _meeting_source(**overrides):
    return _source(
        name="meetings",
        hf_id="acme/meetings",
        label="wiki",
        file="data/meetings.parquet",
        text_field="specific_query_list",
        text_key="query",
        group_field="id",
        where={"topic": "Product"},
        limit=2,
        per_row=2,
        **overrides,
    )


def test_text_key_takes_each_record_text_from_a_list_column(tmp_path):
    files = _meetings(tmp_path)
    manifest = _manifest(tmp_path, [_meeting_source()], files)

    examples = load_open_router_corpus(
        manifest, str(tmp_path / "cache"), fetch=_local(files)
    )

    assert [(e.query, e.label, e.group, e.origin) for e in examples] == [
        (
            "What did the group decide about the budget?",
            "wiki",
            "meetings:m1",
            "acme/meetings@0123456789ab:data/meetings.parquet#0",
        ),
        (
            "Summarize the kickoff.",
            "wiki",
            "meetings:m1",
            "acme/meetings@0123456789ab:data/meetings.parquet#0",
        ),
        (
            "Why was the launch moved?",
            "wiki",
            "meetings:m3",
            "acme/meetings@0123456789ab:data/meetings.parquet#2",
        ),
        (
            "What did Marketing propose?",
            "wiki",
            "meetings:m3",
            "acme/meetings@0123456789ab:data/meetings.parquet#2",
        ),
    ]


def test_a_record_without_the_text_key_raises_naming_the_row(tmp_path):
    files = _meetings(tmp_path, records_of_m3=[{"question": "Why?", "a": "x"}])
    manifest = _manifest(tmp_path, [_meeting_source()], files)

    with pytest.raises(ValueError) as raised:
        load_open_router_corpus(manifest, str(tmp_path / "cache"), fetch=_local(files))

    assert str(raised.value) == (
        "open router source meetings row 2 has a specific_query_list record "
        "without 'query'"
    )


def test_a_text_key_without_a_text_field_is_refused(tmp_path):
    manifest = _manifest(
        tmp_path,
        [
            _source(
                text_field=None,
                text_key="query",
                item_fields={"description": "captions"},
            )
        ],
    )

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(manifest)

    assert str(raised.value) == (
        "open router source clips names text_key 'query' without a text_field"
    )


def test_a_failed_fetch_raises_naming_the_source(tmp_path):
    manifest = _manifest(tmp_path, [_source()])

    def unreachable(source, cache_dir):
        raise ConnectionError("hub unreachable")

    with pytest.raises(RuntimeError) as raised:
        load_open_router_corpus(manifest, str(tmp_path / "cache"), fetch=unreachable)

    assert str(raised.value) == (
        f"could not fetch open router source clips (acme/clips@{REVISION} "
        "data/clips.parquet)"
    )
    assert str(raised.value.__cause__) == "hub unreachable"


def _zenodo_source(**overrides):
    source = {
        "name": "sounds",
        "zenodo_record": 4242,
        "license": "cc-by-4.0",
        "label": "audio",
        "file": "captions.csv",
        "sha256": UNFETCHED_SHA256,
        "text_field": "text",
        "group_field": "filename",
        "limit": 3,
    }
    source.update(overrides)
    return source


def _captions(tmp_path):
    path = tmp_path / "captions.csv"
    path.write_text(
        "filename,text\n"
        '0001.mp3,"Rain falls on a tin roof, then thunder rolls."\n'
        "0002.mp3,A kettle whistles on the stove.\n"
        "0003.mp3,NA\n"
        "0004.mp3,Birds sing at dawn.\n"
    )
    return path


def test_a_zenodo_record_csv_gives_its_rows_in_file_order(tmp_path):
    captions = _captions(tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"sources": [_zenodo_source(sha256=file_sha256(str(captions)))]})
    )
    fetched = []

    def fetch(source, cache_dir):
        fetched.append((source.name, source.zenodo_record, source.hf_id))
        return str(captions)

    examples = load_open_router_corpus(path, str(tmp_path / "cache"), fetch=fetch)

    assert fetched == [("sounds", 4242, None)]
    assert [(e.query, e.label, e.group, e.origin) for e in examples] == [
        (
            "Rain falls on a tin roof, then thunder rolls.",
            "audio",
            "sounds:0001.mp3",
            "zenodo:4242:captions.csv#0",
        ),
        (
            "A kettle whistles on the stove.",
            "audio",
            "sounds:0002.mp3",
            "zenodo:4242:captions.csv#1",
        ),
        ("NA", "audio", "sounds:0003.mp3", "zenodo:4242:captions.csv#2"),
    ]


def test_a_zenodo_download_names_this_package_as_its_client(tmp_path, monkeypatch):
    from cogniverse_finetuning.dataset import open_router_corpus

    served = _captions(tmp_path).read_bytes()
    requests = []

    class Record(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers["User-Agent"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(served)))
            self.end_headers()
            self.wfile.write(served)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Record)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        open_router_corpus,
        "ZENODO_FILE_URL",
        f"http://127.0.0.1:{server.server_port}"
        "/records/{record}/files/{file}/content",
    )
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {"sources": [_zenodo_source(sha256=hashlib.sha256(served).hexdigest())]}
        )
    )
    cache = tmp_path / "cache"

    try:
        examples = load_open_router_corpus(path, str(cache))
    finally:
        server.shutdown()
        server.server_close()

    assert requests == [
        (
            "/records/4242/files/captions.csv/content",
            f"cogniverse-finetuning/{version('cogniverse-finetuning')}",
        )
    ]
    assert (cache / "zenodo/4242/captions.csv").read_bytes() == served
    assert [e.query for e in examples] == [
        "Rain falls on a tin roof, then thunder rolls.",
        "A kettle whistles on the stove.",
        "NA",
    ]


def test_a_zenodo_source_mirrors_under_its_record(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sources": [_zenodo_source()]}))
    (source,) = read_open_router_manifest(path)

    assert mirror_uri("s3://bucket/open-router-corpus/", source) == (
        "s3://bucket/open-router-corpus/zenodo/4242/captions.csv"
    )


def test_a_failed_zenodo_fetch_raises_naming_the_record(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sources": [_zenodo_source()]}))

    def unreachable(source, cache_dir):
        raise ConnectionError("zenodo unreachable")

    with pytest.raises(RuntimeError) as raised:
        load_open_router_corpus(path, str(tmp_path / "cache"), fetch=unreachable)

    assert str(raised.value) == (
        "could not fetch open router source sounds (zenodo:4242 captions.csv)"
    )


@pytest.mark.parametrize(
    "entry, message",
    [
        (
            _zenodo_source(hf_id="acme/sounds"),
            "open router source sounds names both a Hugging Face dataset and a "
            "Zenodo record",
        ),
        (
            _zenodo_source(revision=REVISION),
            "open router source sounds names both a Hugging Face dataset and a "
            "Zenodo record",
        ),
        (
            {k: v for k, v in _zenodo_source().items() if k != "zenodo_record"},
            "open router source sounds names neither a Hugging Face dataset nor "
            "a Zenodo record",
        ),
        (
            _source(hf_id=None),
            "open router source clips names neither a Hugging Face dataset nor "
            "a Zenodo record",
        ),
        (
            _zenodo_source(zenodo_record="4242"),
            "open router source sounds must name its Zenodo record by number, "
            "not '4242'",
        ),
        (
            _zenodo_source(zenodo_record=0),
            "open router source sounds must name its Zenodo record by number, not 0",
        ),
        (
            _zenodo_source(zenodo_record=True),
            "open router source sounds must name its Zenodo record by number, not True",
        ),
    ],
    ids=[
        "record-and-hub-id",
        "record-and-revision",
        "neither",
        "hub-revision-without-id",
        "record-as-text",
        "record-zero",
        "record-bool",
    ],
)
def test_a_source_names_exactly_one_published_location(tmp_path, entry, message):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sources": [entry]}))

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(path)

    assert str(raised.value) == message


def test_the_shipped_manifest_pins_every_source():
    sources = read_open_router_manifest()

    assert [(s.name, s.hf_id, s.label, s.license) for s in sources] == [
        ("nextqa", "lmms-eval/NExTQA", "video", "mit"),
        ("vatex", "VLM2Vec/VATEX", "video", "cc-by-4.0"),
        ("coco", "yerevann/coco-karpathy", "image", "cc-by-4.0"),
        ("gqa", "lmms-lab-encoder/GQA", "image", "cc-by-4.0"),
        *(
            (f"vidore_v3_{part}", f"vidore/vidore_v3_{part}", "document", "cc-by-4.0")
            for part in (
                "industrial",
                "finance_en",
                "computer_science",
                "pharmaceuticals",
                "hr",
                "energy",
                "physics",
            )
        ),
        (
            "vidore_v2_economics",
            "vidore/economics_reports_v2",
            "document",
            "cc-by-3.0",
        ),
        ("fsd50k", "Fhrozen/FSD50k", "audio", "cc-by-4.0"),
        (
            "libritts_r_descriptions",
            "parler-tts/libritts-r-filtered-speaker-descriptions",
            "audio",
            "cc-by-4.0",
        ),
        ("voxpopuli_en", "facebook/voxpopuli", "audio", "cc0-1.0"),
        ("cosqa", "CoIR-Retrieval/cosqa", "code", "c-uda-1.0"),
        ("k8s_docs", "evgenypal/k8s-docs-rag-bench", "document", "cc-by-4.0"),
        ("qmsum_ami", "Ahren09/QMSum", "wiki", "mit"),
        ("qmsum_icsi", "Ahren09/QMSum", "wiki", "mit"),
        ("tacos", None, "audio", "cc-by-4.0"),
    ]
    assert [(s.name, s.zenodo_record, s.file) for s in sources if s.hf_id is None] == [
        ("tacos", 15379789, "annotations_weak.csv")
    ]


ITEMS = [
    RouterExample(
        query="A man shovels snow off a driveway.",
        label="video",
        source="open",
        group="vatex:c1",
        style="description",
        origin="VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#0",
    ),
    RouterExample(
        query="Someone clears snow at dusk",
        label="video",
        source="open",
        group="vatex:c1",
        style="description",
        origin="VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#0",
    ),
    RouterExample(
        query="A dog runs along the beach.",
        label="video",
        source="open",
        group="vatex:c2",
        style="description",
        origin="VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#1",
    ),
    RouterExample(
        query="A bowl of oranges on a kitchen table.",
        label="image",
        source="open",
        group="coco:57870",
        style="description",
        origin="yerevann/coco-karpathy@448fdb1bc7b2:data/train.parquet#0",
    ),
]
WRITTEN_PHRASES = {
    "A man shovels snow off a driveway.": "man shoveling snow",
    "A dog runs along the beach.": "dog running on beach",
    "A bowl of oranges on a kitchen table.": "oranges in a bowl",
}


class _PhraseWriter:
    """Writes each item's fixed short phrase and records what it was asked."""

    def __init__(self):
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, medium, content):
        self.asked.append((medium, content))
        phrase = WRITTEN_PHRASES[content]
        return {
            "question": f"where is the {phrase}?",
            "short_phrase": phrase,
            "request": f"find the {phrase}",
            "description": f"a clip or picture of {phrase} in daylight",
        }


async def test_phrases_are_written_once_per_item_and_keep_its_group():
    from cogniverse_synthetic.generators.router_queries import RouterQueryGenerator

    writer = _PhraseWriter()
    generator = RouterQueryGenerator(query_writer=writer, writer_timeout_seconds=30)

    phrases = await write_open_router_phrases(
        open_router_phrase_items(ITEMS, items_per_label=2), generator
    )

    assert writer.asked == [
        ("video", "A man shovels snow off a driveway."),
        ("photo", "A bowl of oranges on a kitchen table."),
        ("video", "A dog runs along the beach."),
    ]
    assert phrases == [
        RouterExample(
            query="man shoveling snow",
            label="video",
            source="open",
            group="vatex:c1",
            style="phrase",
            origin="phrase:VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#0",
        ),
        RouterExample(
            query="oranges in a bowl",
            label="image",
            source="open",
            group="coco:57870",
            style="phrase",
            origin="phrase:yerevann/coco-karpathy@448fdb1bc7b2:data/train.parquet#0",
        ),
        RouterExample(
            query="dog running on beach",
            label="video",
            source="open",
            group="vatex:c2",
            style="phrase",
            origin="phrase:VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#1",
        ),
    ]


def _caption(group, query, label="video"):
    return RouterExample(
        query=query,
        label=label,
        source="open",
        group=group,
        style="description",
        origin=f"{group}#0",
    )


def test_phrase_items_take_each_source_of_a_label_in_turn():
    examples = [
        _caption("nextqa:a", "why does the boy wave"),
        _caption("nextqa:a", "what does the boy hold"),
        _caption("nextqa:b", "where is the dog going"),
        _caption("nextqa:c", "how many people dance"),
        _caption("vatex:x", "A man shovels snow."),
        _caption("vatex:y", "A dog runs on a beach."),
        _caption("coco:1", "A bowl of oranges.", "image"),
        _caption("coco:2", "A red bus on a street.", "image"),
    ]

    items = open_router_phrase_items(examples, items_per_label=3)

    assert [(i.group, i.query) for i in items] == [
        ("nextqa:a", "why does the boy wave"),
        ("vatex:x", "A man shovels snow."),
        ("nextqa:b", "where is the dog going"),
        ("coco:1", "A bowl of oranges."),
        ("coco:2", "A red bus on a street."),
    ]


def test_recorded_phrases_round_trip(tmp_path):
    path = tmp_path / "phrases.json"
    phrases = [
        RouterExample(
            query="man shoveling snow",
            label="video",
            source="open",
            group="vatex:c1",
            style="phrase",
            origin="phrase:VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#0",
        )
    ]

    save_recorded_router_queries(phrases, path)

    assert load_recorded_router_queries(path) == phrases


def test_a_recorded_phrase_from_a_source_outside_the_manifest_is_refused(tmp_path):
    path = tmp_path / "phrases.json"
    path.write_text(
        json.dumps(
            [
                {
                    "query": "man shoveling snow",
                    "label": "video",
                    "group": "msrvtt:v1",
                    "origin": "phrase:msrvtt@0:x#0",
                }
            ]
        )
    )

    with pytest.raises(ValueError) as raised:
        load_recorded_router_queries(path)

    assert str(raised.value) == (
        "recorded query 'man shoveling snow' comes from msrvtt, which is not a "
        "source in the open router manifest"
    )


def test_a_manifest_carries_its_recorded_phrases(tmp_path, fixture_files):
    phrases = [
        RouterExample(
            query="snow shoveling",
            label="video",
            source="open",
            group="clips:c1",
            style="phrase",
            origin="phrase:acme/clips@0123456789ab:data/clips.parquet#0",
        ),
        RouterExample(
            query="dog on beach",
            label="video",
            source="open",
            group="clips:c2",
            style="phrase",
            origin="phrase:acme/clips@0123456789ab:data/clips.parquet#1",
        ),
    ]
    save_recorded_router_queries(phrases, tmp_path / "phrases.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"sources": [_pinned(_source(), fixture_files)], "phrases": "phrases.json"}
        )
    )

    examples = load_open_router_corpus(
        manifest, str(tmp_path / "cache"), fetch=_local(fixture_files)
    )

    # "dog on beach" is already a caption of c2, so its phrase is dropped.
    assert [(e.query, e.group, e.style) for e in examples] == [
        ("A man shovels snow off a driveway.", "clips:c1", "description"),
        ("Someone clears snow at dusk", "clips:c1", "description"),
        ("A dog runs along the beach and fetches a ball.", "clips:c2", "description"),
        ("dog on beach", "clips:c2", "phrase"),
        ("snow shoveling", "clips:c1", "phrase"),
    ]


def test_a_manifest_without_sources_is_refused(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"phrases": "phrases.json"}))

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(path)

    assert str(raised.value) == f"open router manifest {path} has no sources"


RECORDED_PHRASE_COUNTS = {"video": 192, "image": 197, "document": 178}
RECORDED_PHRASE_FIELDS = ["group", "label", "origin", "query"]


def _phrase_drift(rows):
    """What a recorded phrase file breaks of what training needs from it,
    checked against the shipped manifest and the generator's own rules."""
    sources = {s.name: s for s in read_open_router_manifest()}
    drift = []
    counts = dict(sorted(Counter(row.get("label") for row in rows).items()))
    if counts != dict(sorted(RECORDED_PHRASE_COUNTS.items())):
        drift.append(f"label counts {counts}")
    repeated = sorted(
        g for g, n in Counter(row.get("group") for row in rows).items() if n > 1
    )
    if repeated:
        drift.append(f"groups phrased twice {repeated}")
    for i, row in enumerate(rows):
        if sorted(row) != RECORDED_PHRASE_FIELDS:
            drift.append(f"row {i} fields {sorted(row)}")
            continue
        source = sources.get(row["group"].split(":", 1)[0])
        if source is None:
            drift.append(f"row {i} group {row['group']} names no manifest source")
            continue
        if row["label"] != source.label:
            drift.append(
                f"row {i} label {row['label']}, its source's is {source.label}"
            )
        prefix = f"phrase:{source.hf_id}@{source.revision[:12]}:{source.file}#"
        position = row["origin"].removeprefix(prefix)
        if position == row["origin"] or not position.isdigit():
            drift.append(f"row {i} origin {row['origin']}")
        try:
            RouterQueryGenerator._check(
                "short_phrase", row["query"], {"source_id": row["group"]}
            )
        except ContentRejection as rejection:
            drift.append(f"row {i} {rejection}")
    return drift


def _recorded_rows():
    return json.loads(PHRASES.read_text())


def test_the_recorded_phrases_hold_their_pinned_shape():
    rows = _recorded_rows()

    assert json.loads(MANIFEST.read_text())["phrases"] == PHRASES.name
    assert len(rows) == sum(RECORDED_PHRASE_COUNTS.values())
    assert _phrase_drift(rows) == []
    assert len(load_recorded_router_queries(PHRASES)) == len(rows)


def _same_label_pair(rows):
    return next(j for j in range(1, len(rows)) if rows[j]["label"] == rows[0]["label"])


def _other_label_pair(rows):
    return next(j for j in range(1, len(rows)) if rows[j]["label"] != rows[0]["label"])


def _drop_last(rows):
    label = rows[-1]["label"]
    counts = {**RECORDED_PHRASE_COUNTS, label: RECORDED_PHRASE_COUNTS[label] - 1}
    return rows[:-1], [f"label counts {dict(sorted(counts.items()))}"]


def _repeat_a_group(rows):
    j = _same_label_pair(rows)
    rows[j]["group"], rows[j]["origin"] = rows[0]["group"], rows[0]["origin"]
    return rows, [f"groups phrased twice {[rows[0]['group']]}"]


def _extra_field(rows):
    rows[0]["style"] = "phrase"
    return rows, [f"row 0 fields {sorted([*RECORDED_PHRASE_FIELDS, 'style'])}"]


def _unknown_source(rows):
    rows[0]["group"] = "msrvtt:v1"
    return rows, ["row 0 group msrvtt:v1 names no manifest source"]


def _swapped_labels(rows):
    j = _other_label_pair(rows)
    a, b = rows[0]["label"], rows[j]["label"]
    rows[0]["label"], rows[j]["label"] = b, a
    return rows, [
        f"row 0 label {b}, its source's is {a}",
        f"row {j} label {a}, its source's is {b}",
    ]


def _origin_of_another_revision(rows):
    origin = rows[0]["origin"]
    at = origin.index("@") + 1
    rows[0]["origin"] = origin[:at] + "f" * 12 + origin[at + 12 :]
    return rows, [f"row 0 origin {rows[0]['origin']}"]


def _long_phrase(rows):
    rows[0]["query"] = "one two three four five six seven"
    return rows, [
        "row 0 short_phrase query 'one two three four five six seven' "
        "short_phrase must be 2 to 6 words"
    ]


def _phrase_naming_its_item(rows):
    rows[0]["query"] = f"clip {rows[0]['group']}"
    return rows, [
        f"row 0 short_phrase query {rows[0]['query']!r} names its item's file"
    ]


@pytest.mark.parametrize(
    "mutate",
    [
        _drop_last,
        _repeat_a_group,
        _extra_field,
        _unknown_source,
        _swapped_labels,
        _origin_of_another_revision,
        _long_phrase,
        _phrase_naming_its_item,
    ],
)
def test_each_recorded_phrase_pin_fires_on_a_mutated_copy(mutate):
    rows, expected = mutate(copy.deepcopy(_recorded_rows()))

    assert _phrase_drift(rows) == expected


SEARCH_ITEMS = [ITEMS[0], ITEMS[2], ITEMS[3]]
SEARCH_PROMPTS = [
    "Caption of a video clip: A man shovels snow off a driveway.\n\n"
    "Write the short search phrase a person would type into a search box to "
    "find this video clip. Describe who or what, then the action as it "
    "unfolds, then where. Use 4 to 10 words, lowercase, not a full sentence, "
    "no quotes, no final full stop. Reply with the phrase only.",
    "Caption of a video clip: A dog runs along the beach.\n\n"
    "Write the short search phrase a person would type into a search box to "
    "find this video clip. Describe the action in progress and how it is "
    "filmed (for example: filmed from, slow motion, camera follows, footage, "
    "on screen). Use 4 to 10 words, lowercase, not a full sentence, no "
    "quotes, no final full stop. Reply with the phrase only.",
    "Caption of a photograph: A bowl of oranges on a kitchen table.\n\n"
    "Write the short search phrase a person would type into a search box to "
    "find this photograph. Describe the objects and how they are arranged "
    "(use words like next to, on top of, in front of, behind). Use 4 to 10 "
    "words, lowercase, not a full sentence, no quotes, no final full stop. "
    "Reply with the phrase only.",
]


class _SearchPhraseWriter:
    def __init__(self, replies):
        self.replies = list(replies)
        self.asked: list[str] = []

    async def __call__(self, prompt):
        self.asked.append(prompt)
        reply = self.replies[len(self.asked) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


async def test_a_search_phrase_is_written_per_item_with_a_turning_angle():
    writer = _SearchPhraseWriter(
        [
            '"man shoveling snow off a driveway"\n',
            "dog running along beach camera follows.",
            "bowl of oranges on top of kitchen table\nsecond line",
        ]
    )

    phrases = await write_open_router_search_phrases(SEARCH_ITEMS, writer)

    assert writer.asked == SEARCH_PROMPTS
    assert [search_phrase_prompt(i, n) for n, i in enumerate(SEARCH_ITEMS)] == (
        SEARCH_PROMPTS
    )
    assert phrases == [
        RouterExample(
            query="man shoveling snow off a driveway",
            label="video",
            source="open",
            group="vatex:c1",
            style="description",
            origin="phrase:VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#0",
        ),
        RouterExample(
            query="dog running along beach camera follows",
            label="video",
            source="open",
            group="vatex:c2",
            style="description",
            origin="phrase:VLM2Vec/VATEX@612aa954a938:vatex_test/test.parquet#1",
        ),
        RouterExample(
            query="bowl of oranges on top of kitchen table",
            label="image",
            source="open",
            group="coco:57870",
            style="description",
            origin="phrase:yerevann/coco-karpathy@448fdb1bc7b2:data/train.parquet#0",
        ),
    ]


@pytest.mark.parametrize(
    "reply, message",
    [
        (
            "snow shoveling man",
            "search phrase 'snow shoveling man' for item vatex:c1 has 3 words, not 4 to 10",
        ),
        ("", "search phrase '' for item vatex:c1 has 0 words, not 4 to 10"),
        (
            "a man is out shoveling deep snow off his long driveway today",
            "search phrase 'a man is out shoveling deep snow off his long driveway "
            "today' for item vatex:c1 has 12 words, not 4 to 10",
        ),
    ],
)
async def test_a_search_phrase_outside_the_word_range_raises_naming_its_item(
    reply, message
):
    with pytest.raises(ValueError) as raised:
        await write_open_router_search_phrases(
            SEARCH_ITEMS[:1], _SearchPhraseWriter([reply])
        )

    assert str(raised.value) == message


async def test_a_failed_search_phrase_writer_raises_naming_the_item():
    down = ConnectionError("student LM unreachable")
    writer = _SearchPhraseWriter(["man shoveling snow off a driveway", down])

    with pytest.raises(RuntimeError) as raised:
        await write_open_router_search_phrases(SEARCH_ITEMS, writer)

    assert str(raised.value) == "search phrase writer failed for item vatex:c2"
    assert raised.value.__cause__ is down
    assert len(writer.asked) == 2


def test_a_manifest_carries_its_recorded_search_phrases(tmp_path, fixture_files):
    phrases = [
        RouterExample(
            query="girl practising piano scales filmed from behind",
            label="video",
            source="open",
            group="clips:c3",
            style="description",
            origin="phrase:acme/clips@0123456789ab:data/clips.parquet#2",
        )
    ]
    save_recorded_router_queries(phrases, tmp_path / "search.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "sources": [_pinned(_source(), fixture_files)],
                "search_phrases": "search.json",
            }
        )
    )

    examples = load_open_router_corpus(
        manifest, str(tmp_path / "cache"), fetch=_local(fixture_files)
    )

    assert [(e.query, e.group, e.style, e.origin) for e in examples[4:]] == [
        (
            "girl practising piano scales filmed from behind",
            "clips:c3",
            "description",
            "phrase:acme/clips@0123456789ab:data/clips.parquet#2",
        )
    ]
    assert len(examples) == 5


RECORDED_SEARCH_PHRASE_COUNTS = {"video": 300, "image": 300}
RECORDED_SEARCH_PHRASE_SOURCES = {"video": "vatex", "image": "coco"}


def _search_phrase_drift(rows):
    """What a recorded search-phrase file breaks of what training needs from
    it, checked against the shipped manifest and the writer's own rules."""
    sources = {s.name: s for s in read_open_router_manifest()}
    short_phrased = {row["group"] for row in _recorded_rows()}
    drift = []
    counts = dict(sorted(Counter(row.get("label") for row in rows).items()))
    if counts != dict(sorted(RECORDED_SEARCH_PHRASE_COUNTS.items())):
        drift.append(f"label counts {counts}")
    repeated = sorted(
        g for g, n in Counter(row.get("group") for row in rows).items() if n > 1
    )
    if repeated:
        drift.append(f"groups phrased twice {repeated}")
    written = Counter(row.get("query", "").lower() for row in rows)
    again = sorted(q for q, n in written.items() if n > 1)
    if again:
        drift.append(f"phrases written twice {again}")
    for i, row in enumerate(rows):
        if sorted(row) != RECORDED_PHRASE_FIELDS:
            drift.append(f"row {i} fields {sorted(row)}")
            continue
        name = row["group"].split(":", 1)[0]
        if name != RECORDED_SEARCH_PHRASE_SOURCES.get(row["label"]):
            drift.append(f"row {i} label {row['label']} with group {row['group']}")
            continue
        source = sources[name]
        if row["group"] in short_phrased:
            drift.append(f"row {i} group {row['group']} already has a short phrase")
        prefix = f"phrase:{source.hf_id}@{source.revision[:12]}:{source.file}#"
        position = row["origin"].removeprefix(prefix)
        if position == row["origin"] or not position.isdigit():
            drift.append(f"row {i} origin {row['origin']}")
        elif int(position) < source.limit:
            drift.append(f"row {i} origin row {position} is one the corpus reads")
        words = len(re.findall(r"[\w'-]+", row["query"]))
        if not SEARCH_PHRASE_WORDS[0] <= words <= SEARCH_PHRASE_WORDS[1]:
            drift.append(f"row {i} query {row['query']!r} has {words} words")
        try:
            RouterQueryGenerator._check(
                "description", row["query"], {"source_id": row["group"]}
            )
        except ContentRejection as rejection:
            drift.append(f"row {i} {rejection}")
    return drift


def _recorded_search_rows():
    return json.loads(SEARCH_PHRASES.read_text())


def test_the_recorded_search_phrases_hold_their_pinned_shape():
    rows = _recorded_search_rows()

    assert json.loads(MANIFEST.read_text())["search_phrases"] == SEARCH_PHRASES.name
    assert SEARCH_PHRASE_WORDS == (4, 10)
    assert len(rows) == sum(RECORDED_SEARCH_PHRASE_COUNTS.values())
    assert _search_phrase_drift(rows) == []
    assert len(load_recorded_router_queries(SEARCH_PHRASES)) == len(rows)


def _search_drop_last(rows):
    label = rows[-1]["label"]
    counts = {
        **RECORDED_SEARCH_PHRASE_COUNTS,
        label: RECORDED_SEARCH_PHRASE_COUNTS[label] - 1,
    }
    return rows[:-1], [f"label counts {dict(sorted(counts.items()))}"]


def _search_repeat_a_group(rows):
    rows[1]["group"], rows[1]["origin"] = rows[0]["group"], rows[0]["origin"]
    return rows, [f"groups phrased twice {[rows[0]['group']]}"]


def _search_repeat_a_phrase(rows):
    rows[1]["query"] = rows[0]["query"].upper()
    return rows, [f"phrases written twice {[rows[0]['query'].lower()]}"]


def _search_extra_field(rows):
    rows[0]["caption"] = "A toddler climbs two ladders."
    return rows, [f"row 0 fields {sorted([*RECORDED_PHRASE_FIELDS, 'caption'])}"]


def _search_label_of_another_source(rows):
    rows[0]["label"] = "image"
    return rows, [
        "label counts {'image': 301, 'video': 299}",
        f"row 0 label image with group {rows[0]['group']}",
    ]


def _search_group_with_a_short_phrase(rows):
    taken = next(r for r in _recorded_rows() if r["group"].startswith("vatex:"))
    rows[0]["group"] = taken["group"]
    return rows, [f"row 0 group {taken['group']} already has a short phrase"]


def _search_origin_of_a_corpus_row(rows):
    origin = rows[0]["origin"]
    rows[0]["origin"] = origin[: origin.index("#") + 1] + "149"
    return rows, ["row 0 origin row 149 is one the corpus reads"]


def _search_origin_of_another_revision(rows):
    origin = rows[0]["origin"]
    at = origin.index("@") + 1
    rows[0]["origin"] = origin[:at] + "f" * 12 + origin[at + 12 :]
    return rows, [f"row 0 origin {rows[0]['origin']}"]


def _search_short_query(rows):
    rows[0]["query"] = "toddler climbing ladders"
    return rows, ["row 0 query 'toddler climbing ladders' has 3 words"]


def _search_query_naming_its_item(rows):
    rows[0]["query"] = f"toddler climbing in clip {rows[0]['group']}"
    return rows, [f"row 0 description query {rows[0]['query']!r} names its item's file"]


@pytest.mark.parametrize(
    "mutate",
    [
        _search_drop_last,
        _search_repeat_a_group,
        _search_repeat_a_phrase,
        _search_extra_field,
        _search_label_of_another_source,
        _search_group_with_a_short_phrase,
        _search_origin_of_a_corpus_row,
        _search_origin_of_another_revision,
        _search_short_query,
        _search_query_naming_its_item,
    ],
)
def test_each_recorded_search_phrase_pin_fires_on_a_mutated_copy(mutate):
    rows, expected = mutate(copy.deepcopy(_recorded_search_rows()))

    assert _search_phrase_drift(rows) == expected


CC0 = "http://creativecommons.org/publicdomain/zero/1.0/"


@pytest.fixture
def sound_files(tmp_path):
    clips = tmp_path / "clips.json"
    clips.write_text(
        json.dumps(
            {
                "101": {
                    "title": "rain_on_roof.wav",
                    "description": "Heavy rain on tin roof.",
                    "tags": ["rain", "roof"],
                    "license": CC0,
                    "uploader": "ann",
                },
                "102": {
                    "title": "loop.wav",
                    "description": "A drum loop.",
                    "tags": ["drums"],
                    "license": "http://creativecommons.org/licenses/by-nc/3.0/",
                    "uploader": "dan",
                },
                "103": {
                    "title": "dog bark.wav",
                    "description": "A dog barks twice.",
                    "tags": ["dog"],
                    "license": "http://creativecommons.org/licenses/by/3.0/",
                    "uploader": "bob",
                },
                "104": {
                    "title": "cut.wav",
                    "description": "A sampled cut.",
                    "tags": [],
                    "license": "http://creativecommons.org/licenses/sampling+/1.0/",
                    "uploader": "eve",
                },
                "105": {
                    "title": "dawn.wav",
                    "description": "Birds at dawn.",
                    "tags": [],
                    "license": CC0,
                    "uploader": "cy",
                },
            }
        )
    )
    voices = tmp_path / "voices.parquet"
    pd.DataFrame(
        {
            "id": ["u1", "u2"],
            "text_description": [
                "A female speaker talks slowly in a quiet room.",
                "A man speaks fast with some background noise.",
            ],
            "text": ["The ship left at noon.", "Prices rose again this year."],
        }
    ).to_parquet(voices)
    return {"acme/sounds": str(clips), "acme/voices": str(voices)}


def _sounds(**overrides):
    source = {
        "name": "sounds",
        "hf_id": "acme/sounds",
        "revision": REVISION,
        "license": "cc-by-4.0",
        "label": "audio",
        "file": "meta/clips.json",
        "sha256": UNFETCHED_SHA256,
        "group_field": "key",
        "item_fields": {"description": ["description", "tags"], "topic": "title"},
        "row_license_field": "license",
        "attribution_field": "uploader",
        "limit": 2,
    }
    source.update(overrides)
    return source


def _voices():
    return {
        "name": "voices",
        "hf_id": "acme/voices",
        "revision": REVISION,
        "license": "cc-by-4.0",
        "label": "audio",
        "file": "data/voices.parquet",
        "sha256": UNFETCHED_SHA256,
        "group_field": "id",
        "item_fields": {"description": "text_description", "transcript": "text"},
        "limit": 1,
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"text_field": "description"},
            "open router source sounds names both text_field and item_fields",
        ),
        (
            {"item_fields": {}},
            "open router source sounds names neither text_field nor item_fields",
        ),
        (
            {"item_fields": {"title": "title"}},
            "open router source sounds maps item field 'title', not one of "
            "['description', 'topic', 'transcript']",
        ),
    ],
)
def test_a_source_names_either_its_query_text_or_its_item_fields(
    tmp_path, overrides, message
):
    manifest = _manifest(tmp_path, [_sounds(**overrides)])

    with pytest.raises(ValueError) as raised:
        read_open_router_manifest(manifest)

    assert str(raised.value) == message


def test_content_items_keep_permissively_licensed_rows_and_credit_them(
    tmp_path, fixture_files, sound_files
):
    manifest = _manifest(
        tmp_path, [_source(), _sounds(), _voices()], {**fixture_files, **sound_files}
    )

    items = open_router_content_items(
        manifest,
        str(tmp_path / "cache"),
        fetch=_local({**fixture_files, **sound_files}),
    )

    assert items == [
        {
            "source_id": "sounds:101",
            "profile_name": "sounds",
            "profile_type": "audio",
            "description": "Heavy rain on tin roof.\nrain, roof",
            "topic": "rain_on_roof.wav",
            "origin": "acme/sounds@0123456789ab:meta/clips.json#0 by ann",
        },
        {
            "source_id": "sounds:103",
            "profile_name": "sounds",
            "profile_type": "audio",
            "description": "A dog barks twice.\ndog",
            "topic": "dog bark.wav",
            "origin": "acme/sounds@0123456789ab:meta/clips.json#2 by bob",
        },
        {
            "source_id": "voices:u1",
            "profile_name": "voices",
            "profile_type": "audio",
            "description": "A female speaker talks slowly in a quiet room.",
            "transcript": "The ship left at noon.",
            "origin": "acme/voices@0123456789ab:data/voices.parquet#0",
        },
    ]


SOUND_QUERIES = {
    "Heavy rain on tin roof.\nrain, roof": "rain on tin roof",
    "A female speaker talks slowly in a quiet room.\nSpeech: The ship left at noon.": (
        "woman reading about a ship"
    ),
}


class _SoundWriter:
    def __init__(self):
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, medium, content):
        self.asked.append((medium, content))
        phrase = SOUND_QUERIES[content]
        return {
            "question": f"where is the recording of {phrase}?",
            "short_phrase": phrase,
            "request": f"play the {phrase} recording",
            "description": f"a sound recording of {phrase}",
        }


async def test_every_query_kind_is_written_for_each_content_item():
    items = [
        {
            "source_id": "sounds:101",
            "profile_name": "sounds",
            "profile_type": "audio",
            "description": "Heavy rain on tin roof.\nrain, roof",
            "topic": "rain_on_roof.wav",
            "origin": "acme/sounds@0123456789ab:meta/clips.json#0 by ann",
        },
        {
            "source_id": "voices:u1",
            "profile_name": "voices",
            "profile_type": "audio",
            "description": "A female speaker talks slowly in a quiet room.",
            "transcript": "The ship left at noon.",
            "origin": "acme/voices@0123456789ab:data/voices.parquet#0",
        },
    ]
    writer = _SoundWriter()
    generator = RouterQueryGenerator(query_writer=writer, writer_timeout_seconds=30)

    written = await write_open_router_queries(items, generator)

    assert writer.asked == [
        ("sound recording", "Heavy rain on tin roof.\nrain, roof"),
        (
            "sound recording",
            "A female speaker talks slowly in a quiet room.\n"
            "Speech: The ship left at noon.",
        ),
    ]
    assert [(e.query, e.group, e.style, e.origin) for e in written] == [
        (
            "where is the recording of rain on tin roof?",
            "sounds:101",
            "question",
            "written:acme/sounds@0123456789ab:meta/clips.json#0 by ann",
        ),
        (
            "rain on tin roof",
            "sounds:101",
            "phrase",
            "written:acme/sounds@0123456789ab:meta/clips.json#0 by ann",
        ),
        (
            "play the rain on tin roof recording",
            "sounds:101",
            "description",
            "written:acme/sounds@0123456789ab:meta/clips.json#0 by ann",
        ),
        (
            "a sound recording of rain on tin roof",
            "sounds:101",
            "description",
            "written:acme/sounds@0123456789ab:meta/clips.json#0 by ann",
        ),
        (
            "where is the recording of woman reading about a ship?",
            "voices:u1",
            "question",
            "written:acme/voices@0123456789ab:data/voices.parquet#0",
        ),
        (
            "woman reading about a ship",
            "voices:u1",
            "description",
            "written:acme/voices@0123456789ab:data/voices.parquet#0",
        ),
        (
            "play the woman reading about a ship recording",
            "voices:u1",
            "description",
            "written:acme/voices@0123456789ab:data/voices.parquet#0",
        ),
        (
            "a sound recording of woman reading about a ship",
            "voices:u1",
            "description",
            "written:acme/voices@0123456789ab:data/voices.parquet#0",
        ),
    ]
    assert {(e.label, e.source) for e in written} == {("audio", "open")}


def test_the_corpus_replays_written_queries_and_never_fetches_a_content_source(
    tmp_path, fixture_files
):
    written = [
        RouterExample(
            query="rain on tin roof",
            label="audio",
            source="open",
            group="sounds:101",
            style="phrase",
            origin="written:acme/sounds@0123456789ab:meta/clips.json#0 by ann",
        )
    ]
    save_recorded_router_queries(written, tmp_path / "written.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "sources": [_pinned(_source(limit=1), fixture_files), _sounds()],
                "written": "written.json",
            }
        )
    )
    fetched = []

    def fetch(source, cache_dir):
        fetched.append(source.name)
        return fixture_files[source.hf_id]

    examples = load_open_router_corpus(manifest, str(tmp_path / "cache"), fetch=fetch)

    assert fetched == ["clips"]
    assert [(e.query, e.label, e.group) for e in examples] == [
        ("A man shovels snow off a driveway.", "video", "clips:c1"),
        ("Someone clears snow at dusk", "video", "clips:c1"),
        ("rain on tin roof", "audio", "sounds:101"),
    ]


RECORDED_WRITTEN_COUNTS = {
    "fsd50k": 486,
    "libritts_r_descriptions": 87,
    "voxpopuli_en": 99,
}


def _written_drift(rows):
    """What a recorded written-query file breaks of what training needs from
    it, checked against the shipped manifest and the generator's own rules."""
    sources = {s.name: s for s in read_open_router_manifest()}
    drift = []
    counts = dict(
        sorted(Counter(row.get("group", "").split(":", 1)[0] for row in rows).items())
    )
    if counts != dict(sorted(RECORDED_WRITTEN_COUNTS.items())):
        drift.append(f"source counts {counts}")
    over = sorted(
        g
        for g, n in Counter(row.get("group") for row in rows).items()
        if n > len(QUERY_KINDS)
    )
    if over:
        drift.append(f"groups written more than once per kind {over}")
    for i, row in enumerate(rows):
        if sorted(row) != RECORDED_PHRASE_FIELDS:
            drift.append(f"row {i} fields {sorted(row)}")
            continue
        source = sources.get(row["group"].split(":", 1)[0])
        if source is None or not source.item_fields:
            drift.append(f"row {i} group {row['group']} names no content source")
            continue
        if row["label"] != source.label:
            drift.append(
                f"row {i} label {row['label']}, its source's is {source.label}"
            )
        prefix = f"written:{source.hf_id}@{source.revision[:12]}:{source.file}#"
        position, _, credit = row["origin"].removeprefix(prefix).partition(" by ")
        if (
            not row["origin"].startswith(prefix)
            or not position.isdigit()
            or bool(credit) != (source.attribution_field is not None)
        ):
            drift.append(f"row {i} origin {row['origin']}")
        try:
            RouterQueryGenerator._check(
                "question", row["query"], {"source_id": row["group"]}
            )
        except ContentRejection as rejection:
            drift.append(f"row {i} {rejection}")
    return drift


def _written_rows():
    return json.loads(WRITTEN.read_text())


def test_the_recorded_written_queries_hold_their_pinned_shape():
    rows = _written_rows()

    assert json.loads(MANIFEST.read_text())["written"] == WRITTEN.name
    assert len(rows) == sum(RECORDED_WRITTEN_COUNTS.values())
    assert _written_drift(rows) == []
    assert len(load_recorded_router_queries(WRITTEN)) == len(rows)


def _first_of(rows, source):
    return next(i for i, row in enumerate(rows) if row["group"].startswith(source))


def _drop_last_written(rows):
    source = rows[-1]["group"].split(":", 1)[0]
    counts = {**RECORDED_WRITTEN_COUNTS, source: RECORDED_WRITTEN_COUNTS[source] - 1}
    return rows[:-1], [f"source counts {dict(sorted(counts.items()))}"]


def _five_for_one_item(rows):
    sizes = Counter(row["group"] for row in rows)
    group = next(g for g, n in sizes.items() if n == len(QUERY_KINDS))
    first = next(row for row in rows if row["group"] == group)
    other = next(
        row
        for row in rows
        if row["group"] != group and row["group"].split(":")[0] == group.split(":")[0]
    )
    other["group"], other["origin"] = group, first["origin"]
    return rows, [f"groups written more than once per kind {[group]}"]


def _written_extra_field(rows):
    rows[0]["kind"] = "question"
    return rows, [f"row 0 fields {sorted([*RECORDED_PHRASE_FIELDS, 'kind'])}"]


def _query_source_group(rows):
    group = rows[0]["group"]
    rows[0]["group"] = "coco:57870"
    counts = dict(
        sorted(
            {
                **RECORDED_WRITTEN_COUNTS,
                group.split(":")[0]: RECORDED_WRITTEN_COUNTS[group.split(":")[0]] - 1,
                "coco": 1,
            }.items()
        )
    )
    return rows, [
        f"source counts {counts}",
        "row 0 group coco:57870 names no content source",
    ]


def _written_wrong_label(rows):
    rows[0]["label"] = "video"
    return rows, ["row 0 label video, its source's is audio"]


def _uncredited_fsd50k(rows):
    i = _first_of(rows, "fsd50k:")
    rows[i]["origin"] = rows[i]["origin"].split(" by ")[0]
    return rows, [f"row {i} origin {rows[i]['origin']}"]


def _credited_voxpopuli(rows):
    i = _first_of(rows, "voxpopuli_en:")
    rows[i]["origin"] += " by someone"
    return rows, [f"row {i} origin {rows[i]['origin']}"]


def _written_of_another_revision(rows):
    origin = rows[0]["origin"]
    at = origin.index("@") + 1
    rows[0]["origin"] = origin[:at] + "f" * 12 + origin[at + 12 :]
    return rows, [f"row 0 origin {rows[0]['origin']}"]


def _narrating_the_user(rows):
    rows[0]["query"] = "the user wants rain sounds"
    return rows, [
        "row 0 question query 'the user wants rain sounds' narrates the user "
        "instead of searching"
    ]


@pytest.mark.parametrize(
    "mutate",
    [
        _drop_last_written,
        _five_for_one_item,
        _written_extra_field,
        _query_source_group,
        _written_wrong_label,
        _uncredited_fsd50k,
        _credited_voxpopuli,
        _written_of_another_revision,
        _narrating_the_user,
    ],
)
def test_each_recorded_written_pin_fires_on_a_mutated_copy(mutate):
    rows, expected = mutate(copy.deepcopy(_written_rows()))

    assert _written_drift(rows) == expected


def test_a_failed_content_fetch_raises_naming_the_source(tmp_path):
    manifest = _manifest(tmp_path, [_sounds()])

    def unreachable(source, cache_dir):
        raise ConnectionError("hub unreachable")

    with pytest.raises(RuntimeError) as raised:
        open_router_content_items(manifest, str(tmp_path / "cache"), fetch=unreachable)

    assert str(raised.value) == (
        f"could not fetch open router source sounds (acme/sounds@{REVISION} "
        "meta/clips.json)"
    )
    assert str(raised.value.__cause__) == "hub unreachable"
