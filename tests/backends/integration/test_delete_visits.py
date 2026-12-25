"""The Document v1 visits deletes list documents with, against real Vespa.

``delete_item_documents`` lists an item's documents with ``iter_document_ids``
and a graph delete lists the nodes naming a source with
``iter_documents_matching``. Both walk the whole schema, page by page, several
buckets at a time; an id missed on the way is a document left behind.
"""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from cogniverse_core.factories.backend_factory import BackendFactory
from cogniverse_foundation.config.unified_config import BackendConfig
from cogniverse_vespa.backend import VespaBackend
from cogniverse_vespa.search_backend import VISIT_PAGE_DOCUMENTS
from tests.utils.http_fault_proxy import InterceptFaultProxy
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    stored_document_ids,
)

pytestmark = [pytest.mark.integration]

TENANT = f"delvisit{uuid.uuid4().hex[:6]}"
CONTENT = "document_text"
GRAPH = "knowledge_graph"
GRAPH_NAMESPACE = "graph_content"
ITEM = "9f2c.item"
SOURCE = "source.one"
ITEM_IDS = {ITEM, *(f"{ITEM}_seg_{index}" for index in range(119))}
# Neither id is the item's: one the item id matches as a pattern, one it begins.
OTHER_IDS = {
    *(f"9f2c-item_seg_{index}" for index in range(60)),
    *(f"{ITEM}s_seg_{index}" for index in range(60)),
}
HOLDERS = {f"kg_node_holder_{index}" for index in range(120)}
BYSTANDERS = {f"kg_node_bystander_{index}" for index in range(120)}


@pytest.fixture(scope="module")
def schemas(vespa_instance, temp_config_manager):
    return {
        base: deploy_tenant_schema(
            vespa_instance,
            tenant_id=TENANT,
            base_schema_name=base,
            config_manager=temp_config_manager,
        )
        for base in (CONTENT, GRAPH)
    }


@pytest.fixture
def stored(schemas, vespa_instance):
    """Both schemas holding exactly this module's documents."""
    base = f"http://localhost:{vespa_instance['http_port']}/document/v1"

    def put(document):
        namespace, schema, document_id, fields = document
        requests.post(
            f"{base}/{namespace}/{schema}/docid/{document_id}",
            json={"fields": fields},
            timeout=30,
        ).raise_for_status()

    documents = [
        ("content", schemas[CONTENT], document_id, {"document_id": document_id})
        for document_id in ITEM_IDS | OTHER_IDS
    ] + [
        (
            GRAPH_NAMESPACE,
            schemas[GRAPH],
            document_id,
            {
                "doc_id": document_id,
                "doc_type": "node",
                "mentions": f'[{{"source_doc_id": "{source}"}}]',
            },
        )
        for ids, source in ((HOLDERS, SOURCE), (BYSTANDERS, "source-one"))
        for document_id in ids
    ]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(put, documents))
    return schemas


@pytest.fixture
def visited(stored, vespa_instance, temp_config_manager, schema_loader):
    """The tenant's backend reading Vespa through a proxy, and the visit
    pages it asked for as ``(parameters, answer)``. ``fail_page`` names the
    page answered 503."""
    upstream = f"http://localhost:{vespa_instance['http_port']}"
    pages: list = []
    fail_page: list = []

    def intercept(method, path, _body):
        if method != "GET" or not urlsplit(path).path.endswith("/docid"):
            return None
        params = {k: v for k, [v] in parse_qs(urlsplit(path).query).items()}
        if fail_page == [len(pages) + 1]:
            pages.append((params, {}))
            return 503, {"message": "visitor session lost"}
        answer = requests.get(upstream + path, timeout=60)
        pages.append((params, answer.json()))
        return answer.status_code, answer.content

    with InterceptFaultProxy(upstream, intercept) as proxy:
        backend = BackendFactory.create_backend_with_dependencies(
            backend_class=VespaBackend,
            backend_config=BackendConfig(
                backend_type="vespa",
                url="http://localhost",
                port=proxy.port,
                tenant_id=TENANT,
            ),
            config_manager=temp_config_manager,
            schema_loader=schema_loader,
            backend_init_config={"config_port": vespa_instance["config_port"]},
        )
        try:
            yield backend, pages, fail_page
        finally:
            backend.close()


def _holders(backend, schemas) -> list:
    return [
        document["doc_id"]
        for document in backend.iter_documents_matching(
            schemas[GRAPH],
            "mentions",
            r"source\.one",
            ["doc_id"],
            namespace=GRAPH_NAMESPACE,
        )
    ]


def _assert_every_page_asked_in_turn(pages, selection, field_set) -> None:
    """Each page carries the visit's own parameters and the continuation the
    page before it answered, and the visit ends at the page that has none."""
    continuations = [answer.get("continuation") for _, answer in pages]
    assert [params for params, _ in pages] == [
        {
            "selection": selection,
            "fieldSet": field_set,
            "concurrency": "4",
            "wantedDocumentCount": str(VISIT_PAGE_DOCUMENTS),
            **({"continuation": before} if before else {}),
        }
        for before in [None, *continuations[:-1]]
    ]
    assert [bool(continuation) for continuation in continuations] == [
        *[True] * (len(pages) - 1),
        False,
    ]
    # 120 documents never fit the first four pages.
    assert len(pages[:5]) == 5


def test_an_item_delete_lists_each_of_its_documents_once_over_many_pages(
    visited, stored, vespa_instance
):
    backend, pages, _ = visited

    listed = list(
        backend._initialize_search_backend().iter_document_ids(stored[CONTENT], ITEM)
    )

    assert sorted(listed) == sorted(ITEM_IDS)
    _assert_every_page_asked_in_turn(
        pages, 'id.specific =~ "^9f2c\\\\.item(_|$)"', "[id]"
    )

    assert backend.delete_item_documents(CONTENT, ITEM) == 120
    assert (
        stored_document_ids(vespa_instance["http_port"], stored[CONTENT]) == OTHER_IDS
    )


def test_a_graph_delete_lists_each_node_naming_the_source_once_over_many_pages(
    visited, stored
):
    backend, pages, _ = visited

    assert sorted(_holders(backend, stored)) == sorted(HOLDERS)
    _assert_every_page_asked_in_turn(
        pages,
        f'{stored[GRAPH]}.mentions =~ "source\\\\.one"',
        f"{stored[GRAPH]}:doc_id",
    )


def test_visits_running_together_each_list_their_own_documents_once(visited, stored):
    backend, _, _ = visited

    def list_one(turn: int) -> list:
        if turn % 2:
            return sorted(_holders(backend, stored))
        search = backend._initialize_search_backend()
        return sorted(search.iter_document_ids(stored[CONTENT], ITEM))

    with ThreadPoolExecutor(8) as pool:
        assert (
            list(pool.map(list_one, range(8)))
            == [
                sorted(ITEM_IDS),
                sorted(HOLDERS),
            ]
            * 4
        )


def test_a_page_failing_midway_raises_and_a_repeat_deletes_the_item(
    visited, stored, vespa_instance
):
    backend, pages, fail_page = visited
    port = vespa_instance["http_port"]
    fail_page.append(3)

    with pytest.raises(RuntimeError) as failure:
        backend.delete_item_documents(CONTENT, ITEM)

    assert str(failure.value).startswith(
        "Vespa embedding export returned HTTP 503 from http://localhost:"
    )
    assert str(failure.value).endswith(f"/document/v1/content/{stored[CONTENT]}/docid")
    assert len(pages) == 3
    assert stored_document_ids(port, stored[CONTENT]) == ITEM_IDS | OTHER_IDS

    pages.clear()
    with pytest.raises(RuntimeError, match="HTTP 503"):
        _holders(backend, stored)
    assert len(pages) == 3

    fail_page.clear()
    assert backend.delete_item_documents(CONTENT, ITEM) == 120
    assert stored_document_ids(port, stored[CONTENT]) == OTHER_IDS
    assert sorted(_holders(backend, stored)) == sorted(HOLDERS)


def test_a_read_of_whole_documents_asks_for_one_bucket_at_a_time(visited, stored):
    """Vespa holds a page in memory per visitor, and these pages carry the
    documents' tensors."""
    backend, pages, _ = visited

    read = [
        d["id"].rsplit("::", 1)[-1] for d in backend.iter_documents(stored[CONTENT])
    ]

    assert sorted(read) == sorted(ITEM_IDS | OTHER_IDS)
    assert [params for params, _ in pages if "concurrency" in params] == []
