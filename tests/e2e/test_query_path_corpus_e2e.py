"""The query-path corpus on the cluster: what each tenant serves, that every
seeded item is found by its own words, that seeding twice is an echo, and
that a hole in the media mirror is named."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

from tests.e2e import query_path_corpus as corpus
from tests.e2e import query_path_media as media
from tests.e2e.cluster import RUNTIME

pytestmark = pytest.mark.e2e

MANIFEST = media.load_manifest()
CONFIG = json.loads(corpus.CONFIG_PATH.read_text())
PROFILE = corpus.source_profiles(CONFIG)
SEARCH_AGENT = {
    "video": "search_agent",
    "image": "image_search_agent",
    "audio": "audio_analysis_agent",
    "document": "document_agent",
}
# One literal phrase of each text item: the passage or anchor a query of the
# committed set expects from it.
QUERIES = json.loads((media.DATA_DIR / "queries.json").read_text())


def _own_words() -> dict[str, str]:
    words: dict[str, str] = {}
    for row in QUERIES:
        for expected in row["expected"]:
            phrase = expected.get("must_contain") or expected.get("unit")
            if phrase is not None:
                words.setdefault(expected["item"], phrase)
    return words


def _search(client: httpx.Client, tenant_id: str, profile: str, **body) -> list[dict]:
    response = client.post(
        "/search/",
        json={"tenant_id": tenant_id, "profile": profile, **body},
        timeout=300.0,
    )
    assert response.status_code == 200, response.text[:500]
    return response.json()["results"]


def _held_sources(client: httpx.Client, tenant_id: str, profile: str) -> set[str]:
    """Ids of the items the tenant holds under ``profile``."""
    results = _search(
        client,
        tenant_id,
        profile,
        query="the",
        top_k=1000,
        result_granularity="source",
    )
    return {row["source_id"] for row in results}


def _file_of(code_unit_id: str) -> str:
    """The file a code result belongs to: a unit id is ``<file id>_<symbol>_<line>``."""
    file_id, separator, _ = code_unit_id.partition("_")
    assert separator == "_", code_unit_id
    return file_id


# The strategy of each source's profile that matches on the stored title.
TITLE_STRATEGY = {
    "video": "bm25_only",
    "image": "bm25_only",
    "audio": "transcript_search",
}


def _ids(seeded: dict[str, dict], source: str) -> set[str]:
    return {item["id"] for item in seeded.values() if item["source"] == source}


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=RUNTIME) as opened:
        yield opened


def test_each_tenant_serves_exactly_its_sources(client, query_path_tenants):
    served = {}
    for tenant_id in (corpus.TENANT_MIXED, corpus.TENANT_NOTES):
        response = client.get("/search/profiles", params={"tenant_id": tenant_id})
        assert response.status_code == 200, response.text[:500]
        served[tenant_id] = {
            (profile["type"], profile["name"])
            for profile in response.json()["profiles"]
        }
    assert served == {
        corpus.TENANT_MIXED: {(source, name) for source, name in PROFILE.items()}
        | {("wiki", "wiki_semantic")},
        corpus.TENANT_NOTES: {("document", PROFILE["document"])},
    }


def test_each_tenant_holds_exactly_the_seeded_items(client, query_path_tenants):
    for tenant_id, seeded in query_path_tenants.items():
        for source in sorted({item["source"] for item in seeded.values()} - {"wiki"}):
            held = _held_sources(client, tenant_id, PROFILE[source])
            if source == "code":
                held = {_file_of(unit_id) for unit_id in held}
            assert held == _ids(seeded, source), f"{tenant_id} {source}"


# The words printed in two of the images.
PRINTED = {
    "i_blazes_title": "FOR BIGGER BLAZES",
    "i_blazes_price": "For $35. For everyone.",
}


def test_every_image_is_stored_with_a_description_that_reads_its_text(
    client, query_path_tenants
):
    seeded = query_path_tenants[corpus.TENANT_MIXED]
    described = {
        row["source_id"]: row["metadata"].get("image_description", "")
        for row in _search(
            client,
            corpus.TENANT_MIXED,
            PROFILE["image"],
            query="picture",
            top_k=1000,
        )
    }
    assert {image for image, text in described.items() if text} == _ids(seeded, "image")
    assert {
        name: phrase in described[seeded[name]["id"]]
        for name, phrase in PRINTED.items()
    } == dict.fromkeys(PRINTED, True)


def test_every_media_item_is_first_for_its_file_title(client, query_path_tenants):
    seeded = query_path_tenants[corpus.TENANT_MIXED]
    first = {}
    for name, file in media.cache_files(MANIFEST).items():
        if seeded[name]["source"] == "document":
            continue
        results = _search(
            client,
            corpus.TENANT_MIXED,
            seeded[name]["profile"],
            query=Path(file).stem,
            strategy=TITLE_STRATEGY[seeded[name]["source"]],
            top_k=3,
        )
        first[name] = results[0]["source_id"] if results else None
    assert first == {name: seeded[name]["id"] for name in first}
    assert len(first) == 119


def test_every_text_item_is_first_for_its_own_words(client, query_path_tenants):
    seeded = query_path_tenants[corpus.TENANT_MIXED]
    words = _own_words()
    first = {}
    for name, item in seeded.items():
        if item["source"] == "document":
            agent = SEARCH_AGENT["document"]
            response = client.post(
                f"/agents/{agent}/process",
                json={
                    "agent_name": agent,
                    "context": {"tenant_id": corpus.TENANT_MIXED},
                    "query": words[name],
                    "top_k": 3,
                },
                timeout=300.0,
            )
            assert response.status_code == 200, response.text[:500]
            first[name] = response.json()["results"][0]["document_id"]
        elif item["source"] == "code":
            results = _search(
                client, corpus.TENANT_MIXED, item["profile"], query=words[name], top_k=3
            )
            first[name] = _file_of(results[0]["source_id"])
        elif item["source"] == "wiki":
            response = client.post(
                "/wiki/search",
                json={
                    "query": words[name],
                    "tenant_id": corpus.TENANT_MIXED,
                    "top_k": 3,
                },
                timeout=300.0,
            )
            assert response.status_code == 200, response.text[:500]
            # An answer filed from a note quotes it and can rank beside it;
            # the seeding owns the saved pages only.
            saved = [
                page["doc_id"]
                for page in response.json()["results"]
                if page["origin"] == "saved"
            ]
            first[name] = saved[0]
    assert first == {name: seeded[name]["id"] for name in first}
    assert len(first) == 39


def test_the_notes_tenant_answers_from_its_notes(client, query_path_tenants):
    agent = SEARCH_AGENT["document"]
    response = client.post(
        f"/agents/{agent}/process",
        json={
            "agent_name": agent,
            "context": {"tenant_id": corpus.TENANT_NOTES},
            "query": "4224Mi",
            "top_k": 3,
        },
        timeout=300.0,
    )
    assert response.status_code == 200, response.text[:500]
    top = response.json()["results"][0]
    assert (top["document_id"], top["title"]) == (
        query_path_tenants[corpus.TENANT_NOTES]["models-and-inference"]["id"],
        "models-and-inference.md",
    )


def test_second_seeding_is_an_echo(client, query_path_tenants, tmp_path):
    before = {
        (tenant_id, source): _held_sources(client, tenant_id, PROFILE[source])
        for tenant_id, seeded in query_path_tenants.items()
        for source in {item["source"] for item in seeded.values()} - {"wiki"}
    }
    with corpus.mirror_store() as (s3, bucket):
        local = media.fetch_mirror(MANIFEST, s3, bucket, tmp_path)
    again = corpus.seed(MANIFEST, local)
    assert {
        tenant_id: {
            name: (item["id"], item["existing"]) for name, item in items.items()
        }
        for tenant_id, items in again.items()
    } == {
        tenant_id: {name: (item["id"], True) for name, item in items.items()}
        for tenant_id, items in query_path_tenants.items()
    }
    after = {key: _held_sources(client, key[0], PROFILE[key[1]]) for key in before}
    assert after == before


def test_missing_mirror_object_fails_with_its_name(tmp_path):
    manifest = copy.deepcopy(MANIFEST)
    manifest["audio"][0]["file"] = "a_never_published.wav"
    with corpus.mirror_store() as (s3, bucket):
        with pytest.raises(FileNotFoundError) as raised:
            media.fetch_mirror(manifest, s3, bucket, tmp_path)
    assert str(raised.value) == (
        f"corpus mirror s3://{bucket}/query-path-corpus/a_never_published.wav "
        "is absent; run `python -m tests.e2e.query_path_media publish`"
    )
