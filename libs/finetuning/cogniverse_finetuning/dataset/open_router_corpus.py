"""Router examples from open datasets, each pinned to a commit and a license
that permits training a shipped model on its text. A query source's text is
the query; a content source's text describes an item, and the queries the
student LM wrote for its items are recorded and replayed."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import string
import tempfile
import threading
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Union

import pandas as pd

from cogniverse_core.common.router_vocabulary import (
    QUERY_KINDS,
    ROUTER_SOURCES,
    query_style,
)
from cogniverse_finetuning.dataset.router_dataset import RouterExample

logger = logging.getLogger(__name__)

# C-UDA 1.0 places no restriction on Results, which include models trained on
# the data (sections 2.2 and 5.5).
ALLOWED_LICENSES = frozenset(
    {"cc0-1.0", "cc-by-3.0", "cc-by-4.0", "mit", "apache-2.0", "c-uda-1.0"}
)
MANIFEST = Path(__file__).with_name("open_router_corpus.json")
PHRASES = Path(__file__).with_name("open_router_phrases.json")
WRITTEN = Path(__file__).with_name("open_router_written.json")
SEARCH_PHRASES = Path(__file__).with_name("open_router_search_phrases.json")
SEARCH_PHRASE_WORDS = (4, 10)
SEARCH_PHRASE_MEDIUM = {"video": "video clip", "image": "photograph"}
SEARCH_PHRASE_ANGLES = {
    "video": (
        "who or what, then the action as it unfolds, then where",
        "the action in progress and how it is filmed (for example: filmed "
        "from, slow motion, camera follows, footage, on screen)",
        "two things that happen one after the other or at the same time (use "
        "a word like then, while, before or after)",
        "the movement or activity and one detail that tells it apart from "
        "similar clips",
    ),
    "image": (
        "what is in the picture with its colour or material, then where it is",
        "the subject and how the picture is framed (for example: close-up, "
        "photo, picture, shot from above, portrait)",
        "the objects and how they are arranged (use words like next to, on "
        "top of, in front of, behind)",
        "the scene as a still: the things in it and one visual detail, with no action",
    ),
}
ITEM_FIELDS = ("description", "topic", "transcript")
ROW_LICENSES = {
    "creativecommons.org/publicdomain/zero/1.0": "cc0-1.0",
    "creativecommons.org/licenses/by/3.0": "cc-by-3.0",
    "creativecommons.org/licenses/by/4.0": "cc-by-4.0",
}
PhraseWriter = Callable[[str], Awaitable[str]]
_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class OpenRouterSource:
    """One parquet, JSON, JSON Lines or CSV file of a Hugging Face dataset at
    a commit ``revision`` or of a Zenodo record, pinned by its ``sha256``.
    ``text_field`` holds
    a query source's query text, or a list of records whose ``text_key``
    holds it; ``item_fields`` map a content source's
    columns to the generator's item fields. ``group_field`` groups rows of one
    item; the first ``limit`` rows matching ``where`` and, with
    ``row_license_field``, carrying an allowed license are taken, at most
    ``per_group`` of them from one group.
    ``attribution_field`` credits each row in its origin. ``drop_words`` are
    removed from a query source's text as whole words, case-insensitively:
    words nearly every query of the source carries, which would teach the
    router the word instead of the kind of query."""

    name: str
    license: str
    label: str
    file: str
    sha256: str
    group_field: str
    limit: int
    hf_id: Optional[str] = None
    revision: Optional[str] = None
    zenodo_record: Optional[int] = None
    text_field: Optional[str] = None
    text_key: Optional[str] = None
    item_fields: Dict[str, Union[str, List[str]]] = field(default_factory=dict)
    per_row: int = 1
    per_group: Optional[int] = None
    where: Dict[str, Any] = field(default_factory=dict)
    row_license_field: Optional[str] = None
    attribution_field: Optional[str] = None
    drop_words: List[str] = field(default_factory=list)


Fetch = Callable[[OpenRouterSource, str], str]


def query_text(source: OpenRouterSource, text: Any) -> str:
    """A query source's text as a query: ``drop_words`` removed (a word with
    punctuation around it, such as a quote, included) and the spacing
    collapsed."""
    dropped = {word.lower() for word in source.drop_words}
    return " ".join(
        word
        for word in str(text).split()
        if word.strip(string.punctuation).lower() not in dropped
    )


def read_open_router_manifest(path: Optional[Path] = None) -> List[OpenRouterSource]:
    """The manifest's sources, refusing any that names other than one of a
    Hugging Face dataset and a Zenodo record, is unpinned, unlicensed,
    licensed outside ``ALLOWED_LICENSES`` or labelled outside the indexes."""
    raw = json.loads(Path(path or MANIFEST).read_text())
    if "sources" not in raw:
        raise ValueError(f"open router manifest {path or MANIFEST} has no sources")
    sources = []
    for entry in raw["sources"]:
        name = entry["name"]
        record = entry.get("zenodo_record")
        if record is not None:
            if entry.get("hf_id") is not None or entry.get("revision") is not None:
                raise ValueError(
                    f"open router source {name} names both a Hugging Face dataset "
                    "and a Zenodo record"
                )
            if type(record) is not int or record < 1:
                raise ValueError(
                    f"open router source {name} must name its Zenodo record by "
                    f"number, not {record!r}"
                )
        elif entry.get("hf_id") is None:
            raise ValueError(
                f"open router source {name} names neither a Hugging Face dataset "
                "nor a Zenodo record"
            )
        elif not _REVISION.fullmatch(str(entry.get("revision", ""))):
            raise ValueError(
                f"open router source {name} must pin a 40-hex commit revision, "
                f"not {entry.get('revision')!r}"
            )
        if not _SHA256.fullmatch(str(entry.get("sha256", ""))):
            raise ValueError(
                f"open router source {name} must pin the sha256 of its file, "
                f"not {entry.get('sha256')!r}"
            )
        if "license" not in entry:
            raise ValueError(f"open router source {name} has no license")
        if entry["license"] not in ALLOWED_LICENSES:
            raise ValueError(
                f"open router source {name} is licensed {entry['license']!r}, "
                f"not one of {sorted(ALLOWED_LICENSES)}"
            )
        if entry["label"] not in ROUTER_SOURCES:
            raise ValueError(
                f"open router source {name} has label {entry['label']!r}, not one "
                f"of {list(ROUTER_SOURCES)}"
            )
        has_text, has_items = (
            bool(entry.get("text_field")),
            bool(entry.get("item_fields")),
        )
        if has_text and has_items:
            raise ValueError(
                f"open router source {name} names both text_field and item_fields"
            )
        if not has_text and not has_items:
            raise ValueError(
                f"open router source {name} names neither text_field nor item_fields"
            )
        if entry.get("text_key") is not None and not has_text:
            raise ValueError(
                f"open router source {name} names text_key {entry['text_key']!r} "
                "without a text_field"
            )
        for item_field in entry.get("item_fields", {}):
            if item_field not in ITEM_FIELDS:
                raise ValueError(
                    f"open router source {name} maps item field {item_field!r}, "
                    f"not one of {list(ITEM_FIELDS)}"
                )
        sources.append(OpenRouterSource(**entry))
    return sources


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


ZENODO_FILE_URL = "https://zenodo.org/api/records/{record}/files/{file}/content"
ZENODO_CLIENT = f"cogniverse-finetuning/{version('cogniverse-finetuning')}"
_ZENODO_FETCH_LOCK = threading.Lock()


def _published_at(source: OpenRouterSource) -> str:
    """``<hf_id>@<revision>`` or ``zenodo:<record>``."""
    if source.zenodo_record is not None:
        return f"zenodo:{source.zenodo_record}"
    return f"{source.hf_id}@{source.revision}"


def _published_path(source: OpenRouterSource) -> str:
    """The source's file under a mirror root."""
    if source.zenodo_record is not None:
        return f"zenodo/{source.zenodo_record}/{source.file}"
    return f"{source.hf_id}/{source.revision}/{source.file}"


def published_fetch(source: OpenRouterSource, cache_dir: str) -> str:
    """The source's file from where it is published: the Hugging Face Hub
    at its pinned revision, or its Zenodo record."""
    if source.zenodo_record is not None:
        return _zenodo_fetch(source, cache_dir)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=source.hf_id,
        filename=source.file,
        repo_type="dataset",
        revision=source.revision,
        cache_dir=cache_dir,
    )


def _zenodo_fetch(source: OpenRouterSource, cache_dir: str) -> str:
    """The source's file from its Zenodo record under
    ``<cache_dir>/zenodo/<record>/``, reusing a cached copy that carries the
    pinned bytes. The download lands under a partial name and replaces the
    file only when complete."""
    import httpx

    local = Path(cache_dir) / "zenodo" / str(source.zenodo_record) / source.file
    url = ZENODO_FILE_URL.format(record=source.zenodo_record, file=source.file)
    with _ZENODO_FETCH_LOCK:
        if local.is_file() and file_sha256(str(local)) == source.sha256:
            return str(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        partial = local.with_name(f".{local.name}.{os.getpid()}.part")
        try:
            with (
                httpx.stream(
                    "GET",
                    url,
                    headers={"User-Agent": ZENODO_CLIENT},
                    follow_redirects=True,
                    timeout=60.0,
                ) as response,
                partial.open("wb") as handle,
            ):
                response.raise_for_status()
                for block in response.iter_bytes(1 << 20):
                    handle.write(block)
            os.replace(partial, local)
        finally:
            partial.unlink(missing_ok=True)
    return str(local)


def mirror_uri(storage_uri: str, source: OpenRouterSource) -> str:
    """Where the mirror under ``storage_uri`` keeps the source's file."""
    return f"{storage_uri.rstrip('/')}/{_published_path(source)}"


_MIRROR_FETCH_LOCK = threading.Lock()


def mirror_fetch(storage_uri: str) -> Fetch:
    """A fetch that reads each source's file from the mirror under
    ``storage_uri``, reusing a cached copy that carries the pinned bytes."""
    from cogniverse_core.adapters.storage import get_storage_backend

    storage = get_storage_backend(storage_uri)

    def fetch(source: OpenRouterSource, cache_dir: str) -> str:
        target = Path(cache_dir) / "mirror" / _published_path(source)
        local = target / Path(source.file).name
        with _MIRROR_FETCH_LOCK:
            if not (local.is_file() and file_sha256(str(local)) == source.sha256):
                storage.download(mirror_uri(storage_uri, source), str(target))
        return str(local)

    return fetch


def write_open_router_mirror(
    storage_uri: str,
    manifest: Optional[Path] = None,
    cache_dir: str = "outputs/open_router_corpus",
    fetch: Fetch = published_fetch,
) -> Dict[str, str]:
    """Mirror the pinned file of every query source under ``storage_uri``.
    A source whose mirrored bytes already match its pin is ``present``; any
    other is fetched, checked against its pin and ``uploaded``. Content
    sources are never trained on, so never mirrored."""
    from cogniverse_core.adapters.storage import get_storage_backend

    storage = get_storage_backend(storage_uri)
    outcome: Dict[str, str] = {}
    with tempfile.TemporaryDirectory() as mirrored:
        read_mirror = mirror_fetch(storage_uri)
        for source in read_open_router_manifest(manifest):
            if source.text_field is None:
                continue
            uri = mirror_uri(storage_uri, source)
            if storage.exists(uri) and (
                file_sha256(read_mirror(source, mirrored)) == source.sha256
            ):
                outcome[source.name] = "present"
                continue
            local = fetch(source, cache_dir)
            _check_pin(source, local)
            storage.upload(local, uri)
            outcome[source.name] = "uploaded"
    return outcome


def _check_pin(source: OpenRouterSource, local: str) -> None:
    digest = file_sha256(local)
    if digest != source.sha256:
        raise ValueError(
            f"open router source {source.name} "
            f"({_published_at(source)} {source.file}) has sha256 "
            f"{digest}, not the pinned {source.sha256}"
        )


def _rows(source: OpenRouterSource, cache_dir: str, fetch: Fetch):
    """The source's taken rows with their position in the file."""
    try:
        local = fetch(source, cache_dir)
    except Exception as exc:
        raise RuntimeError(
            f"could not fetch open router source {source.name} "
            f"({_published_at(source)} {source.file})"
        ) from exc
    _check_pin(source, local)
    if source.file.endswith(".json"):
        rows = json.loads(Path(local).read_text())
        frame = pd.DataFrame.from_dict(rows, orient="index")
        frame = frame.rename_axis("key").reset_index()
    elif source.file.endswith(".jsonl"):
        frame = pd.read_json(local, lines=True)
    elif source.file.endswith(".csv"):
        frame = pd.read_csv(local, dtype=str, keep_default_na=False)
    else:
        frame = pd.read_parquet(local)
    for column, value in source.where.items():
        frame = frame[frame[column] == value]
    if source.row_license_field is not None:
        licenses = frame[source.row_license_field].map(_row_license)
        frame = frame[licenses.isin(ALLOWED_LICENSES)]
    if source.per_group is not None:
        frame = frame.groupby(source.group_field, sort=False).head(source.per_group)
    return frame.head(source.limit).iterrows()


def _row_license(value: Any) -> str:
    key = re.sub(r"^https?://", "", str(value)).rstrip("/")
    return ROW_LICENSES.get(key, str(value))


def _record_text(source: OpenRouterSource, position: int, record: Any) -> str:
    """The record's ``text_key`` text. Parquet gives every record of a list
    column the same keys, so a record that lacks the text holds None."""
    text = record.get(source.text_key) if isinstance(record, dict) else None
    if not isinstance(text, str):
        raise ValueError(
            f"open router source {source.name} row {position} has a "
            f"{source.text_field} record without {source.text_key!r}"
        )
    return text


def _origin(source: OpenRouterSource, position: int, row: Any) -> str:
    if source.zenodo_record is not None:
        origin = f"zenodo:{source.zenodo_record}:{source.file}#{position}"
    else:
        origin = f"{source.hf_id}@{source.revision[:12]}:{source.file}#{position}"
    if source.attribution_field is not None:
        origin += f" by {row[source.attribution_field]}"
    return origin


def load_open_router_corpus(
    manifest: Optional[Path] = None,
    cache_dir: str = "outputs/open_router_corpus",
    fetch: Fetch = published_fetch,
) -> List[RouterExample]:
    """Examples of every query source, in manifest then file order, up to
    ``per_row`` texts per taken row, then the queries recorded in the
    manifest's ``phrases``, ``written`` and ``search_phrases`` files; content
    sources are never
    fetched. A query repeated within a label, compared case- and
    space-insensitively, is kept once."""
    manifest_path = Path(manifest or MANIFEST)
    examples: List[RouterExample] = []
    seen: set[tuple[str, str]] = set()

    def keep(example: RouterExample) -> None:
        key = (example.label, example.query.lower())
        if example.query and key not in seen:
            seen.add(key)
            examples.append(example)

    for source in read_open_router_manifest(manifest_path):
        if source.text_field is None:
            continue
        for position, row in _rows(source, cache_dir, fetch):
            texts = row[source.text_field]
            if isinstance(texts, str):
                texts = [texts]
            texts = list(texts)[: source.per_row]
            if source.text_key is not None:
                texts = [_record_text(source, position, r) for r in texts]
            for text in texts:
                query = query_text(source, text)
                keep(
                    RouterExample(
                        query=query,
                        label=source.label,
                        source="open",
                        group=f"{source.name}:{row[source.group_field]}",
                        style=query_style(query),
                        origin=_origin(source, position, row),
                    )
                )
    raw = json.loads(manifest_path.read_text())
    for recorded in ("phrases", "written", "search_phrases"):
        if raw.get(recorded) is not None:
            for example in load_recorded_router_queries(
                manifest_path.parent / raw[recorded], manifest_path
            ):
                keep(example)
    return examples


def open_router_content_items(
    manifest: Optional[Path] = None,
    cache_dir: str = "outputs/open_router_corpus",
    fetch: Fetch = published_fetch,
) -> List[Dict[str, str]]:
    """The generator items of every content source, in manifest then file
    order: ``source_id`` ``<source>:<group>``, the source's name and label as
    profile, its mapped item fields (a list of columns joined by newlines, a
    list cell by commas) and the row's ``origin``."""
    items: List[Dict[str, str]] = []
    for source in read_open_router_manifest(manifest):
        if not source.item_fields:
            continue
        for position, row in _rows(source, cache_dir, fetch):
            item = {
                "source_id": f"{source.name}:{row[source.group_field]}",
                "profile_name": source.name,
                "profile_type": source.label,
                "origin": _origin(source, position, row),
            }
            for item_field, columns in source.item_fields.items():
                item[item_field] = _joined(row, columns)
            items.append(item)
    return items


def _joined(row: Any, columns: Union[str, List[str]]) -> str:
    parts = []
    for column in [columns] if isinstance(columns, str) else columns:
        value = row[column]
        text = value if isinstance(value, str) else ", ".join(map(str, value))
        if text.strip():
            parts.append(text.strip())
    return "\n".join(parts)


async def write_open_router_queries(
    items: Sequence[Dict[str, str]], generator: Any
) -> List[RouterExample]:
    """Every query kind the ``generator`` (a ``RouterQueryGenerator``) writes
    for each item of ``open_router_content_items``, kept in its item's group."""
    origins = {item["source_id"]: item["origin"] for item in items}
    rows = await generator.generate(
        [{k: v for k, v in item.items() if k != "origin"} for item in items],
        target_count=len(items) * len(QUERY_KINDS),
        generation_floor_count=1,
    )
    return [
        RouterExample(
            query=row.query,
            label=row.label,
            source="open",
            group=row.source_item_id,
            style=query_style(row.query),
            origin=f"written:{origins[row.source_item_id]}",
        )
        for row in rows
    ]


def open_router_phrase_items(
    examples: Sequence[RouterExample], items_per_label: int
) -> List[RouterExample]:
    """The first example of each item (group), at most ``items_per_label``
    items per label, taken in turn from each source of the label so every
    source is phrased. Labels and sources keep their first-appearance order."""
    by_label: Dict[str, Dict[str, List[RouterExample]]] = {}
    seen: set[str] = set()
    for example in examples:
        if example.group in seen:
            continue
        seen.add(example.group)
        source = example.group.split(":", 1)[0]
        by_label.setdefault(example.label, {}).setdefault(source, []).append(example)
    items: List[RouterExample] = []
    for sources in by_label.values():
        queues = [list(queue) for queue in sources.values()]
        taken = 0
        while taken < items_per_label and any(queues):
            for queue in queues:
                if queue and taken < items_per_label:
                    items.append(queue.pop(0))
                    taken += 1
    return items


async def write_open_router_phrases(
    items: Sequence[RouterExample], generator: Any
) -> List[RouterExample]:
    """The short-phrase query ``generator`` (a ``RouterQueryGenerator``)
    writes for each item of ``open_router_phrase_items``, kept in its item's
    group so a split never separates them. The open datasets hold almost no
    phrases; this is how the router sees that style for every index."""
    origins = {item.group: item.origin for item in items}
    rows = await generator.generate(
        [
            {
                "source_id": item.group,
                "profile_name": item.group.split(":", 1)[0],
                "profile_type": item.label,
                "description": item.query,
            }
            for item in items
        ],
        target_count=len(items) * len(QUERY_KINDS),
        generation_floor_count=1,
    )
    return [
        RouterExample(
            query=row.query,
            label=row.label,
            source="open",
            group=row.source_item_id,
            style=query_style(row.query),
            origin=f"phrase:{origins[row.source_item_id]}",
        )
        for row in rows
        if row.kind == "short_phrase"
    ]


def search_phrase_prompt(item: RouterExample, position: int) -> str:
    """The request for one search phrase of ``item``, a captioned video or
    image example. The angle the phrase describes turns with ``position`` so
    the phrases of a label differ in what they lead with."""
    medium = SEARCH_PHRASE_MEDIUM[item.label]
    angles = SEARCH_PHRASE_ANGLES[item.label]
    low, high = SEARCH_PHRASE_WORDS
    return (
        f"Caption of a {medium}: {item.query}\n\n"
        "Write the short search phrase a person would type into a search box "
        f"to find this {medium}. Describe {angles[position % len(angles)]}. "
        f"Use {low} to {high} words, lowercase, not a full sentence, no "
        "quotes, no final full stop. Reply with the phrase only."
    )


async def write_open_router_search_phrases(
    items: Sequence[RouterExample], writer: PhraseWriter
) -> List[RouterExample]:
    """One search phrase per captioned video or image item, written by
    ``writer`` from ``search_phrase_prompt`` and kept in the item's group.
    The open datasets caption a clip or picture in a sentence; a searcher
    types a phrase that leads with the action, the framing or the layout. A
    phrase outside ``SEARCH_PHRASE_WORDS`` raises naming its item."""
    phrases = []
    for position, item in enumerate(items):
        try:
            reply = await writer(search_phrase_prompt(item, position))
        except Exception as exc:
            raise RuntimeError(
                f"search phrase writer failed for item {item.group}"
            ) from exc
        lines = reply.strip().splitlines()
        query = lines[0].strip().strip('"').strip(".").strip() if lines else ""
        words = len(re.findall(r"[\w'-]+", query))
        if not SEARCH_PHRASE_WORDS[0] <= words <= SEARCH_PHRASE_WORDS[1]:
            raise ValueError(
                f"search phrase {query!r} for item {item.group} has {words} "
                f"words, not {SEARCH_PHRASE_WORDS[0]} to {SEARCH_PHRASE_WORDS[1]}"
            )
        phrases.append(
            RouterExample(
                query=query,
                label=item.label,
                source="open",
                group=item.group,
                style=query_style(query),
                origin=f"phrase:{item.origin}",
            )
        )
    return phrases


def save_recorded_router_queries(rows: Sequence[RouterExample], path: Path) -> None:
    """Record written queries so training replays them instead of an LM."""
    Path(path).write_text(
        json.dumps(
            [
                {
                    "query": p.query,
                    "label": p.label,
                    "group": p.group,
                    "origin": p.origin,
                }
                for p in rows
            ],
            indent=1,
        )
        + "\n"
    )


def load_recorded_router_queries(
    path: Path, manifest: Optional[Path] = None
) -> List[RouterExample]:
    """The recorded queries at ``path``, refusing one whose group names a
    source ``manifest`` does not list."""
    sources = {source.name for source in read_open_router_manifest(manifest)}
    recorded = []
    for row in json.loads(Path(path).read_text()):
        source = row["group"].split(":", 1)[0]
        if source not in sources:
            raise ValueError(
                f"recorded query {row['query']!r} comes from {source}, which is "
                "not a source in the open router manifest"
            )
        if row["label"] not in ROUTER_SOURCES:
            raise ValueError(
                f"recorded query {row['query']!r} has label {row['label']!r}, "
                f"not one of {list(ROUTER_SOURCES)}"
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


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Mirror the corpus's query sources into the object store named by
    ``--to``, with the MinIO connection from the process env."""
    from cogniverse_core.adapters.storage import (
        S3StorageConfig,
        configure_adapter_storage_defaults,
    )
    from cogniverse_foundation.config.entrypoint_env import (
        resolve_library_env_defaults,
    )

    parser = argparse.ArgumentParser(
        description="Mirror the open router corpus's pinned files."
    )
    parser.add_argument("--to", required=True, help="e.g. s3://bucket/prefix")
    parser.add_argument("--cache-dir", default="/tmp/open-router-corpus")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    env = resolve_library_env_defaults()
    configure_adapter_storage_defaults(
        S3StorageConfig(
            endpoint_url=env["minio_endpoint"],
            access_key=env["minio_access_key"],
            secret_key=env["minio_secret_key"],
        )
    )
    for name, state in write_open_router_mirror(
        args.to, cache_dir=args.cache_dir
    ).items():
        logger.info("open router source %s: %s", name, state)


if __name__ == "__main__":
    main()
