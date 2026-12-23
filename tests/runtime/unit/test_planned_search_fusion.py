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
from cogniverse_vespa.search_backend import (
    EMBEDDING_CLOSENESS_FEATURE,
    FLOAT_BINARY_SIMILARITY_FEATURE,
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


GEMMA = "google/embeddinggemma-2"


def _like(
    value: float,
    model: str = GEMMA,
    measure: str = EMBEDDING_CLOSENESS_FEATURE,
    **hit,
) -> dict:
    return {**hit, "similarity": {"model": model, "measure": measure, "value": value}}


def _scored(value: float, **hit) -> dict:
    """A video or photo hit: its score is the query's float vector against
    its sign bits, which its ranking reports."""
    return _like(value, measure=FLOAT_BINARY_SIMILARITY_FEATURE, **hit)


def test_searches_measured_by_one_model_are_ranked_by_similarity():
    """The note that answers is second in its own list and closer to the query
    than every code chunk, so no chunk or wiki page is placed above it."""
    notes = _reply(
        "s-notes",
        _like(0.57, document_id="n1"),
        _like(0.61, document_id="answer"),
    )
    code = _reply(
        "s-code", _like(0.576, id="c1"), _like(0.573, id="c2"), _like(0.55, id="c3")
    )
    wiki = _reply("s-wiki", _like(0.56, id="w1"))

    hits = fuse_hits([("code", code), ("document", notes), ("wiki", wiki)], 10)

    assert _ids(hits) == [
        ("document", "answer"),
        ("code", "c1"),
        ("code", "c2"),
        ("document", "n1"),
        ("wiki", "w1"),
        ("code", "c3"),
    ]
    assert hits[0] == {
        "source": "document",
        "span_id": "s-notes",
        **_like(0.61, document_id="answer"),
    }


def test_a_search_with_no_similarity_takes_turns_with_the_similarity_list():
    video = _reply("s-v", {"id": "v1"}, {"id": "v2"}, {"id": "v3"})
    code = _reply("s-c", _like(0.55, id="c1"), _like(0.54, id="c2"))
    wiki = _reply("s-w", _like(0.60, id="w1"))

    assert _ids(fuse_hits([("video", video), ("code", code), ("wiki", wiki)], 10)) == [
        ("video", "v1"),
        ("wiki", "w1"),
        ("video", "v2"),
        ("code", "c1"),
        ("video", "v3"),
        ("code", "c2"),
    ]


def test_similarities_of_two_models_are_never_compared():
    notes = _reply(None, _like(0.9, "model-a", document_id="n1"))
    more = _reply(None, _like(0.8, "model-a", id="k1"))
    code = _reply(None, _like(0.1, "model-b", id="c1"), _like(0.05, "model-b", id="c2"))

    assert _ids(
        fuse_hits([("code", code), ("document", notes), ("wiki", more)], 10)
    ) == [
        ("code", "c1"),
        ("document", "n1"),
        ("code", "c2"),
        ("wiki", "k1"),
    ]


def test_one_search_keeps_its_own_order():
    """A search ranks by more than similarity (keywords, a document's pages);
    with nothing to compare it to, its order stands."""
    notes = _reply(None, _like(0.5, document_id="a"), _like(0.6, document_id="b"))

    assert _ids(fuse_hits([("document", notes)], 10)) == [
        ("document", "a"),
        ("document", "b"),
    ]


def test_a_hit_with_no_similarity_stays_right_behind_the_hit_above_it():
    """A scanned page has no text to measure; it keeps its place in its list."""
    notes = _reply(
        None,
        _like(0.60, document_id="n1"),
        {"document_id": "scan"},
        _like(0.52, document_id="n2"),
    )
    code = _reply(None, _like(0.59, id="c1"), _like(0.53, id="c2"))

    assert _ids(fuse_hits([("document", notes), ("code", code)], 10)) == [
        ("document", "n1"),
        ("document", "scan"),
        ("code", "c1"),
        ("code", "c2"),
        ("document", "n2"),
    ]


def test_a_first_hit_with_no_similarity_goes_with_the_first_measured_one():
    notes = _reply(None, {"document_id": "scan"}, _like(0.55, document_id="n1"))
    code = _reply(None, _like(0.60, id="c1"), _like(0.50, id="c2"))

    assert _ids(fuse_hits([("document", notes), ("code", code)], 10)) == [
        ("code", "c1"),
        ("document", "scan"),
        ("document", "n1"),
        ("code", "c2"),
    ]


def test_a_filed_page_never_passes_the_saved_page_above_it():
    """The wiki ranks pages saved on purpose before filed replies, however
    close a filed reply is to the query."""

    def page(name, origin, value):
        return _like(value, id=name, metadata={"page_type": "topic", "origin": origin})

    wiki = _reply(None, page("saved", "saved", 0.55), page("filed", "filed", 0.90))
    code = _reply(None, _like(0.58, id="c1"), _like(0.51, id="c2"))

    assert _ids(fuse_hits([("wiki", wiki), ("code", code)], 10)) == [
        ("code", "c1"),
        ("wiki", "saved"),
        ("wiki", "filed"),
        ("code", "c2"),
    ]


def test_an_item_found_by_two_searches_counts_at_its_best_similarity():
    first = _reply(None, _like(0.58, id="x"), _like(0.57, id="y"))
    planned = _reply(None, _like(0.62, id="y"), _like(0.40, id="x"))

    assert _ids(fuse_hits([("code", first), ("code", planned)], 10)) == [
        ("code", "y"),
        ("code", "x"),
    ]


def test_an_item_a_search_returns_twice_counts_once_at_its_best_rank():
    """A long recording's transcript is several rows of one audio id."""
    audio = _reply(
        "s-a",
        {"audio_id": "one", "transcript": "first"},
        {"audio_id": "long", "transcript": "part one"},
        {"audio_id": "long", "transcript": "part two"},
    )

    assert fuse_hits([("audio", audio)], 10) == [
        {
            "source": "audio",
            "span_id": "s-a",
            "audio_id": "one",
            "transcript": "first",
        },
        {
            "source": "audio",
            "span_id": "s-a",
            "audio_id": "long",
            "transcript": "part one",
            "passages": ["part one", "part two"],
        },
    ]


def _media() -> tuple:
    video = _reply(
        "s-v",
        _scored(12.9, id="v1"),
        _scored(7.5, id="v2"),
        _scored(6.0, id="v3"),
    )
    photo = _reply("s-i", _scored(8.3, image_id="i1"), _scored(7.0, image_id="i2"))
    return video, photo


@pytest.mark.parametrize("routed", ["image", "video"])
def test_video_and_photos_ranked_on_one_scale_merge_by_score(routed):
    """The photo list is routed and the right video is in the list beside it;
    the video's score is higher, so no photo is placed above it."""
    video, photo = _media()
    searches = [("image", photo), ("video", video)]
    if routed == "video":
        searches.reverse()

    hits = fuse_hits(searches, 10)

    assert _ids(hits) == [
        ("video", "v1"),
        ("image", "i1"),
        ("video", "v2"),
        ("image", "i2"),
        ("video", "v3"),
    ]
    assert hits[0] == {"source": "video", "span_id": "s-v", **_scored(12.9, id="v1")}
    assert _ids(fuse_hits(searches, 2)) == [("video", "v1"), ("image", "i1")]


COLQWEN = "TomoroAI/tomoro-colqwen3-embed-4b"


@pytest.mark.parametrize(
    "photo_hit",
    [
        lambda value, name: _like(value, COLQWEN, "max_sim", image_id=name),
        lambda value, name: _like(value, COLQWEN, image_id=name),
        lambda value, name: _like(value, image_id=name),
        lambda value, name: {"image_id": name, "relevance_score": value},
    ],
    ids=["other_model_and_measure", "other_model", "other_measure", "none_reported"],
)
def test_photos_ranked_on_another_scale_keep_taking_turns_with_video(photo_hit):
    """A late-interaction photo profile scores with another model; a score is
    only compared with one the same model and rank feature produced."""
    video, _ = _media()
    photo = _reply("s-i", photo_hit(30.1, "i1"), photo_hit(29.4, "i2"))

    assert _ids(fuse_hits([("image", photo), ("video", video)], 10)) == [
        ("image", "i1"),
        ("video", "v1"),
        ("image", "i2"),
        ("video", "v2"),
        ("video", "v3"),
    ]
    assert _ids(fuse_hits([("video", video), ("image", photo)], 10)) == [
        ("video", "v1"),
        ("image", "i1"),
        ("video", "v2"),
        ("image", "i2"),
        ("video", "v3"),
    ]


def test_audio_takes_turns_with_the_video_and_photos_merged_by_score():
    """Audio is ranked by another model: it is a ranking of its own beside
    the one the video and the photos form."""
    video, photo = _media()
    audio = _reply("s-a", {"audio_id": "a1"}, {"audio_id": "a2"})

    assert _ids(
        fuse_hits([("image", photo), ("video", video), ("audio", audio)], 10)
    ) == [
        ("video", "v1"),
        ("audio", "a1"),
        ("image", "i1"),
        ("audio", "a2"),
        ("video", "v2"),
        ("image", "i2"),
        ("video", "v3"),
    ]
    assert _ids(
        fuse_hits([("audio", audio), ("video", video), ("image", photo)], 10)
    ) == [
        ("audio", "a1"),
        ("video", "v1"),
        ("audio", "a2"),
        ("image", "i1"),
        ("video", "v2"),
        ("image", "i2"),
        ("video", "v3"),
    ]


def test_video_scores_are_never_compared_with_the_closeness_of_text():
    """Code and video are embedded by one model and measured by two rank
    features: a video's 12.9 says nothing beside a chunk's 0.61."""
    video, photo = _media()
    code = _reply("s-c", _like(0.61, id="c1"), _like(0.55, id="c2"))
    notes = _reply("s-n", _like(0.58, document_id="n1"))

    assert _ids(
        fuse_hits(
            [("code", code), ("video", video), ("document", notes), ("image", photo)],
            10,
        )
    ) == [
        ("code", "c1"),
        ("video", "v1"),
        ("document", "n1"),
        ("image", "i1"),
        ("code", "c2"),
        ("video", "v2"),
        ("image", "i2"),
        ("video", "v3"),
    ]


def test_equal_scores_keep_the_order_of_the_searches_then_of_each_list():
    video = _reply(
        None, _scored(9.0, id="v1"), _scored(8.0, id="v2"), _scored(8.0, id="v3")
    )
    photo = _reply(None, _scored(9.0, image_id="i1"), _scored(8.0, image_id="i2"))

    assert _ids(fuse_hits([("image", photo), ("video", video)], 10)) == [
        ("image", "i1"),
        ("video", "v1"),
        ("image", "i2"),
        ("video", "v2"),
        ("video", "v3"),
    ]
    assert _ids(fuse_hits([("video", video), ("image", photo)], 10)) == [
        ("video", "v1"),
        ("image", "i1"),
        ("video", "v2"),
        ("video", "v3"),
        ("image", "i2"),
    ]


def test_a_video_hit_with_no_score_stays_right_behind_the_hit_above_it():
    """It is placed at the score of the hit above it in its own list, so it
    neither leads the reply nor drops behind every scored hit."""
    unscored = {"id": "v2", "score": 7.5}
    video = _reply("s-v", _scored(12.9, id="v1"), unscored, _scored(6.0, id="v3"))
    _, photo = _media()

    hits = fuse_hits([("image", photo), ("video", video)], 10)

    assert _ids(hits) == [
        ("video", "v1"),
        ("video", "v2"),
        ("image", "i1"),
        ("image", "i2"),
        ("video", "v3"),
    ]
    assert hits[1] == {"source": "video", "span_id": "s-v", "id": "v2", "score": 7.5}
    assert unscored == {"id": "v2", "score": 7.5}


def test_a_first_video_hit_with_no_score_goes_with_the_first_scored_one():
    video = _reply(None, {"id": "v0", "score": 13.0}, _scored(9.0, id="v1"))
    photo = _reply(None, _scored(9.5, image_id="i1"), _scored(8.0, image_id="i2"))

    assert _ids(fuse_hits([("video", video), ("image", photo)], 10)) == [
        ("image", "i1"),
        ("video", "v0"),
        ("video", "v1"),
        ("image", "i2"),
    ]
