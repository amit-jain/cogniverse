"""Router training queries written from a tenant's own indexed items."""

from __future__ import annotations

import pytest

from cogniverse_core.common.router_vocabulary import query_style
from cogniverse_synthetic.generators.base import ContentRejection, GenerationTracker
from cogniverse_synthetic.generators.router_queries import RouterQueryGenerator

pytestmark = pytest.mark.unit

VIDEO_A = {
    "source_id": "dd95bb382700f5aa2f17a1d6a8163ffd6ce4057b3c108e077ed34efb08e67691",
    "topic": "v_-6dz6tBH77I.mp4",
    "description": "An outdoor sporting event viewed through a wire mesh fence, "
    "an athlete spins and throws a discus across the field.",
    "profile_name": "video_embeddinggemma2_sv_chunk_30s",
    "profile_type": "video",
}
VIDEO_B = {
    "source_id": "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9",
    "topic": "v_snow01.mp4",
    "description": "People shovel deep snow off a driveway in front of a red house.",
    "transcript": "We have to clear this before the plow comes.",
    "profile_name": "video_embeddinggemma2_sv_chunk_30s",
    "profile_type": "video",
}
AUDIO = {
    "source_id": "fd9f426e5e2b9448ea01cdf5009736fb07bb8c90785086891b4c9a46d6ce6564",
    "topic": "tracked_video_audio.wav",
    "transcript": "I'm about to light a fire Bear Grylls style. Or at least try.",
    "profile_name": "audio_clap_semantic",
    "profile_type": "audio",
}
WIKI = {
    "source_id": "wiki_session_walkthrough_demo_20261104060632402389",
    "topic": "Session — What is the man wearing",
    "description": "Found 10 results for 'What is the man wearing?'\n- v_-D1gdv_gQyw.mp4",
    "profile_name": "wiki_semantic",
    "profile_type": "wiki",
}

WRITTEN = {
    VIDEO_A["source_id"]: {
        "question": "Who throws the discus in the outdoor competition?",
        "short_phrase": "discus throw competition",
        "request": "find the athlete spinning before a throw",
        "description": "a sports event filmed through a fence",
    },
    VIDEO_B["source_id"]: {
        "question": "Why are they clearing the driveway?",
        "short_phrase": "shoveling snow driveway",
        "request": "show me people clearing snow",
        "description": "neighbours digging out a snowy driveway by a red house",
    },
    AUDIO["source_id"]: {
        "question": "Where does someone talk about lighting a fire?",
        "short_phrase": "lighting a fire",
        "request": "find the clip about starting a campfire",
        "description": "a man narrating his attempt to start a fire outdoors",
    },
}


class _Writer:
    """Answers each item with its fixed queries and records what it was asked."""

    def __init__(self, written):
        self.written = written
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, medium: str, content: str) -> dict[str, str]:
        self.calls.append((medium, content))
        for item_id, queries in self.written.items():
            for item in (VIDEO_A, VIDEO_B, AUDIO):
                if (
                    item["source_id"] == item_id
                    and item.get("description", item.get("transcript", ""))[:30]
                    in content
                ):
                    return dict(queries)
        raise AssertionError(f"unexpected content {content!r}")


async def test_each_item_yields_one_query_per_kind_with_its_index_label():
    writer = _Writer(WRITTEN)
    generator = RouterQueryGenerator(query_writer=writer, writer_timeout_seconds=30)

    rows = await generator.generate([VIDEO_A, VIDEO_B, AUDIO], target_count=12)

    assert [(r.label, r.kind, r.source_item_id, r.source_profile) for r in rows] == [
        (
            "video",
            "question",
            VIDEO_A["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
        (
            "video",
            "short_phrase",
            VIDEO_A["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
        (
            "video",
            "request",
            VIDEO_A["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
        (
            "video",
            "description",
            VIDEO_A["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
        ("audio", "question", AUDIO["source_id"], "audio_clap_semantic"),
        ("audio", "short_phrase", AUDIO["source_id"], "audio_clap_semantic"),
        ("audio", "request", AUDIO["source_id"], "audio_clap_semantic"),
        ("audio", "description", AUDIO["source_id"], "audio_clap_semantic"),
        (
            "video",
            "question",
            VIDEO_B["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
        (
            "video",
            "short_phrase",
            VIDEO_B["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
        (
            "video",
            "request",
            VIDEO_B["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
        (
            "video",
            "description",
            VIDEO_B["source_id"],
            "video_embeddinggemma2_sv_chunk_30s",
        ),
    ]
    assert [r.query for r in rows[:4]] == list(WRITTEN[VIDEO_A["source_id"]].values())
    assert [r.style for r in rows[:4]] == [
        "question",
        "phrase",
        "description",
        "description",
    ]
    assert writer.calls[0] == ("video", VIDEO_A["description"])
    assert writer.calls[2] == (
        "video",
        f"{VIDEO_B['description']}\nSpeech: {VIDEO_B['transcript']}",
    )
    assert writer.calls[1] == ("sound recording", f"Speech: {AUDIO['transcript']}")


@pytest.mark.parametrize(
    ("kind", "query", "reason"),
    [
        ("short_phrase", "v_-6dz6tBH77I discus", "names its item's file"),
        ("short_phrase", "discus", "short_phrase must be 2 to 6 words"),
        (
            "description",
            "The user wants to see a discus throw at a track meet",
            "narrates the user instead of searching",
        ),
    ],
)
async def test_a_query_copying_its_item_is_rejected(kind, query, reason):
    written = {VIDEO_A["source_id"]: {**WRITTEN[VIDEO_A["source_id"]], kind: query}}
    tracker = GenerationTracker(
        optimizer="router_queries", target_count=4, floor_count=1
    )
    generator = RouterQueryGenerator(
        query_writer=_Writer(written), writer_timeout_seconds=30
    )

    rows = await generator.generate(
        [VIDEO_A], target_count=4, generation_tracker=tracker
    )

    assert [r.kind for r in rows] == [
        k for k in ("question", "short_phrase", "request", "description") if k != kind
    ]
    assert [(d.candidate, d.category) for d in tracker.dropped_examples] == [
        (query, "invalid_label")
    ]
    assert tracker.dropped_examples[0].reason == f"{kind} query {query!r} {reason}"


async def test_wiki_pages_written_from_other_indexes_are_not_sampled():
    tracker = GenerationTracker(
        optimizer="router_queries", target_count=4, floor_count=1
    )
    writer = _Writer(WRITTEN)
    generator = RouterQueryGenerator(query_writer=writer, writer_timeout_seconds=30)

    rows = await generator.generate(
        [WIKI, VIDEO_A], target_count=4, generation_tracker=tracker
    )

    assert [r.source_item_id for r in rows] == [VIDEO_A["source_id"]] * 4
    assert [c[0] for c in writer.calls] == ["video"]
    assert [(d.candidate, d.category, d.reason) for d in tracker.dropped_examples] == [
        (
            WIKI["source_id"],
            "ungrounded_source",
            "wiki_semantic items are pages written from other indexes' results",
        )
    ]


async def test_no_usable_item_raises_with_every_drop():
    generator = RouterQueryGenerator(
        query_writer=_Writer(WRITTEN), writer_timeout_seconds=30
    )

    with pytest.raises(ContentRejection) as raised:
        await generator.generate([WIKI], target_count=4)

    assert raised.value.category == "ungrounded_source"


async def test_a_writer_outage_raises_naming_the_item():
    async def down(medium, content):
        raise ConnectionError("student endpoint refused")

    generator = RouterQueryGenerator(query_writer=down, writer_timeout_seconds=30)

    with pytest.raises(RuntimeError) as raised:
        await generator.generate([VIDEO_A], target_count=4)

    assert str(raised.value) == (
        f"router query writer failed for item {VIDEO_A['source_id']} "
        "(video_embeddinggemma2_sv_chunk_30s)"
    )
    assert type(raised.value.__cause__) is ConnectionError


async def test_a_hung_writer_times_out_naming_the_item():
    import asyncio

    async def hung(medium, content):
        await asyncio.sleep(30)

    generator = RouterQueryGenerator(query_writer=hung, writer_timeout_seconds=0.05)

    with pytest.raises(RuntimeError) as raised:
        await generator.generate([AUDIO], target_count=4)

    assert str(raised.value) == (
        f"router query writer failed for item {AUDIO['source_id']} "
        "(audio_clap_semantic)"
    )
    assert type(raised.value.__cause__) is TimeoutError


async def test_concurrent_writes_keep_the_item_order():
    import asyncio

    arrived = 0
    all_in = asyncio.Event()
    finished: list[str] = []
    base = _Writer(WRITTEN)

    async def writer(medium, content):
        nonlocal arrived
        arrived += 1
        if arrived == 3:
            all_in.set()
        await asyncio.wait_for(all_in.wait(), 5)
        if VIDEO_A["description"][:30] in content:
            await asyncio.sleep(0.05)
        finished.append(content[:12])
        return await base(medium, content)

    generator = RouterQueryGenerator(query_writer=writer, writer_timeout_seconds=30)

    rows = await generator.generate([VIDEO_A, VIDEO_B, AUDIO], target_count=12)

    assert finished[-1] == VIDEO_A["description"][:12]
    assert [r.source_item_id for r in rows[::4]] == [
        VIDEO_A["source_id"],
        AUDIO["source_id"],
        VIDEO_B["source_id"],
    ]


def test_query_style_golden():
    queries = {
        "man lifting": "phrase",
        "a yellow t": "phrase",
        "people shoveling snow": "phrase",
        "quarterly revenue table": "phrase",
        "What is the man wearing?": "question",
        "Can you describe the video content in detail?": "question",
        "what happens after the throw": "question",
        "Is the dog barking": "question",
        "how to fix a flat tire": "question",
        "where?": "question",
        "man dressed in winter clothing is outside standing next to a wall during": "description",
        "invoice from acme corp dated march 2024": "description",
    }

    assert {q: query_style(q) for q in queries} == queries


async def test_an_item_sampled_from_two_profiles_is_written_once():
    tracker = GenerationTracker(
        optimizer="router_queries", target_count=8, floor_count=1
    )
    writer = _Writer(WRITTEN)
    generator = RouterQueryGenerator(query_writer=writer, writer_timeout_seconds=30)
    again = {**VIDEO_A, "profile_name": "video_embeddinggemma2_sv_chunk_6s"}

    rows = await generator.generate(
        [VIDEO_A, again], target_count=8, generation_tracker=tracker
    )

    assert [r.source_profile for r in rows] == [
        "video_embeddinggemma2_sv_chunk_30s"
    ] * 4
    assert len(writer.calls) == 1
    assert [(d.candidate, d.category, d.reason) for d in tracker.dropped_examples] == [
        (
            VIDEO_A["source_id"],
            "duplicate_label",
            f"item {VIDEO_A['source_id']} was sampled from another profile of its index",
        )
    ]


CODE = {
    "source_id": "search_agent.py_result_fusion_field_1210",
    "topic": "result_fusion_field",
    "description": (
        "def result_fusion_field(profile_config):\n"
        '    """The hit field multi-query fusion merges on: the source id for a\n'
        '    profile that returns one result per source, else the segment id."""'
    ),
    "profile_name": "code_lateon_mv",
    "profile_type": "code",
}
CODE_WRITTEN = {
    "question": "which function decides the field search results are merged on?",
    "short_phrase": "fusion merge field",
    "request": "find where multi-query results are merged",
    "description": "the helper choosing source or segment ids when fusing results",
}


async def test_a_code_file_yields_code_labelled_queries():
    calls = []

    async def writer(medium, content):
        calls.append((medium, content))
        return dict(CODE_WRITTEN)

    rows = await RouterQueryGenerator(
        query_writer=writer, writer_timeout_seconds=30
    ).generate([CODE], target_count=4)

    assert calls == [("code file", CODE["description"])]
    assert [(r.query, r.label, r.kind, r.source_profile) for r in rows] == [
        (query, "code", kind, "code_lateon_mv") for kind, query in CODE_WRITTEN.items()
    ]
