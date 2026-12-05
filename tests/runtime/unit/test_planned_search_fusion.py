"""How a first search and the searches planned after it are fused, and how a
plan that could not be made is named."""

from __future__ import annotations

import asyncio

import pytest
from dspy.utils.exceptions import AdapterParseError

from cogniverse_agents.search_plan_agent import SearchPlanSignature
from cogniverse_runtime import agent_dispatcher
from cogniverse_runtime.agent_dispatcher import (
    PLANNED_FUSION_K,
    fuse_hits,
    hit_identity,
    plan_failure_reason,
)


def _reply(span_id, *hits):
    return {"results": list(hits), "span_id": span_id}


def _ids(hits):
    return [hit_identity(hit) for hit in hits]


def test_an_item_found_by_two_searches_outranks_items_found_once():
    notes = _reply("s-notes", {"document_id": "a"}, {"document_id": "b"})
    first = _reply("s-one", {"id": "x", "document_id": "x"}, {"id": "y"})
    second = _reply("s-two", {"id": "y"}, {"id": "x", "document_id": "x"})

    hits = fuse_hits([("document", notes), ("code", first), ("code", second)], 10)

    assert PLANNED_FUSION_K == 60
    assert hits == [
        {"source": "code", "span_id": "s-one", "id": "x", "document_id": "x"},
        {"source": "code", "span_id": "s-one", "id": "y"},
        {"source": "document", "span_id": "s-notes", "document_id": "a"},
        {"source": "document", "span_id": "s-notes", "document_id": "b"},
    ]


def test_ties_keep_the_order_first_met_and_stop_at_top_k():
    video = _reply("s-v", {"id": "v1"}, {"id": "v2"}, {"id": "v3"})
    image = _reply(None, {"image_id": "i1"}, {"image_id": "i2"})
    audio = _reply(None, {"audio_id": "a1"})

    hits = fuse_hits([("video", video), ("image", image), ("audio", audio)], 5)

    assert _ids(hits) == [
        ("video", "v1"),
        ("image", "i1"),
        ("audio", "a1"),
        ("video", "v2"),
        ("image", "i2"),
    ]


def test_the_same_id_in_two_sources_is_two_items():
    hits = fuse_hits(
        [
            ("document", _reply(None, {"document_id": "readme"})),
            ("code", _reply(None, {"document_id": "readme"})),
        ],
        10,
    )

    assert _ids(hits) == [("document", "readme"), ("code", "readme")]


def test_a_hit_keeps_the_source_and_span_it_already_carries():
    merged = _reply(
        "s-routed",
        {"document_id": "a", "source": "document", "span_id": "s-doc"},
        {"id": "c", "source": "code", "span_id": "s-code"},
    )
    planned = _reply("s-planned", {"id": "c"})

    hits = fuse_hits([("document", merged), ("code", planned)], 10)

    assert hits == [
        {"id": "c", "source": "code", "span_id": "s-code"},
        {"document_id": "a", "source": "document", "span_id": "s-doc"},
    ]


def test_hits_without_an_id_are_each_their_own_item():
    hits = fuse_hits([("wiki", _reply(None, {"title": "one"}, {"title": "one"}))], 10)

    assert hits == [
        {"source": "wiki", "span_id": None, "title": "one"},
        {"source": "wiki", "span_id": None, "title": "one"},
    ]


def test_no_searches_fuse_to_no_hits():
    assert fuse_hits([], 10) == []
    assert fuse_hits([("video", _reply(None))], 10) == []


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (
            AdapterParseError(
                adapter_name="StructuredJSONAdapter",
                signature=SearchPlanSignature,
                lm_response="no",
            ),
            "the planner answered outside its schema",
        ),
        (asyncio.TimeoutError(), "no plan within 30 s"),
        (
            ConnectionError("memory store unreachable"),
            "ConnectionError: memory store unreachable",
        ),
    ],
    ids=["schema", "budget", "other"],
)
def test_a_plan_that_could_not_be_made_is_named(exc, reason):
    assert agent_dispatcher.SEARCH_PLAN_BUDGET_S == 30.0
    assert plan_failure_reason(exc) == reason


def _wiki_hit(page_type: str, origin: str | None, nested: bool) -> dict:
    fields = {"page_type": page_type, "content": "c"}
    if origin is not None:
        fields["origin"] = origin
    return {"id": "w", "metadata": fields} if nested else {"doc_id": "w", **fields}


@pytest.mark.parametrize("nested", [True, False])
def test_a_wiki_page_is_cited_only_when_its_content_was_saved_on_purpose(nested):
    from cogniverse_runtime.agent_dispatcher import citable_hits

    document = {"document_id": "d", "content_preview": "p", "metadata": {}}
    video = {"id": "v", "metadata": {"video_id": "v", "segment_description": "s"}}
    saved_session = _wiki_hit("session", "saved", nested)
    saved_topic = _wiki_hit("topic", "saved", nested)
    hits = [
        document,
        _wiki_hit("session", "filed", nested),
        saved_session,
        _wiki_hit("topic", "filed", nested),
        saved_topic,
        _wiki_hit("index", "saved", nested),
        _wiki_hit("index", None, nested),
        _wiki_hit("session", None, nested),
        _wiki_hit("topic", None, nested),
        video,
    ]

    assert citable_hits(hits) == [document, saved_session, saved_topic, video]


def test_pages_an_answer_may_not_cite_take_none_of_the_hits_kept_for_it():
    filed = {
        "id": "f",
        "metadata": {"page_type": "session", "origin": "filed", "content": "c"},
    }
    index = {"id": "i", "metadata": {"page_type": "index", "content": "c"}}
    saved = {
        "id": "s",
        "metadata": {"page_type": "session", "origin": "saved", "content": "c"},
    }
    wiki = _reply("s-wiki", filed, index, saved)
    notes = _reply("s-notes", {"document_id": "a"}, {"document_id": "b"})
    searches = [("document", notes), ("wiki", wiki)]

    # Ranked together the two pages no answer cites come second and fourth.
    assert _ids(fuse_hits(searches, 3)) == [
        ("document", "a"),
        ("wiki", "f"),
        ("document", "b"),
    ]
    kept = fuse_hits(searches, 3, citable_only=True)
    assert _ids(kept) == [("document", "a"), ("document", "b"), ("wiki", "s")]
    assert kept[2] == {"source": "wiki", "span_id": "s-wiki", **saved}
    assert _ids(fuse_hits(searches, 5, citable_only=True)) == _ids(kept)


def _window(text: str) -> dict:
    return {
        "document_id": "d",
        "title": "guide.md",
        "content_preview": text[:200],
        "metadata": {"full_text": text},
    }


def test_a_file_found_at_two_passages_keeps_both_for_the_writer():
    from cogniverse_runtime.agent_dispatcher import found_items

    routed = _reply("s-routed", _window("The guide opens with an overview."))
    planned = _reply("s-planned", _window("Scores are combined by weight."))
    again = _reply("s-again", _window("The guide opens with an overview."))

    hits = fuse_hits(
        [("document", routed), ("document", planned), ("document", again)], 10
    )

    assert hits == [
        {
            "source": "document",
            "span_id": "s-routed",
            **_window("The guide opens with an overview."),
            "passages": [
                "The guide opens with an overview.",
                "Scores are combined by weight.",
            ],
        }
    ]
    assert [item.model_dump() for item in found_items(hits)] == [
        {
            "source": "document",
            "title": "guide.md",
            "text": "The guide opens with an overview.",
            "passages": [
                "The guide opens with an overview.",
                "Scores are combined by weight.",
            ],
        }
    ]
    # The searches' own hits are left as they were returned.
    assert routed["results"] == [_window("The guide opens with an overview.")]


def test_an_item_found_twice_at_one_passage_or_with_no_text_is_unchanged():
    window = _reply("s-one", _window("Scores are combined by weight."))
    same = _reply("s-two", _window("Scores are combined by weight."))
    bare = _reply(None, {"image_id": "i", "description": ""})

    hits = fuse_hits(
        [("document", window), ("document", same), ("image", bare), ("image", bare)],
        10,
    )

    assert hits == [
        {
            "source": "document",
            "span_id": "s-one",
            **_window("Scores are combined by weight."),
        },
        {"source": "image", "span_id": None, "image_id": "i", "description": ""},
    ]
