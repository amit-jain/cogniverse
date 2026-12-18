"""The page, heading chain and context line of each document text piece."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import numpy as np
import pytest

from cogniverse_core.common.models.model_loaders import char_windows
from cogniverse_core.ingestion.exceptions import ContentProcessingError
from cogniverse_runtime.ingestion.document_text import (
    context_line,
    extract_document_text,
    markdown_sections,
    piece_position,
)
from cogniverse_runtime.ingestion.processing_strategy_set import ProcessingStrategySet
from cogniverse_runtime.ingestion.processors.embedding_generator import (
    embedding_generator_impl,
)
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
)
from cogniverse_runtime.ingestion.strategies import DocumentSegmentationStrategy
from tests.utils.pdf_fixture import write_text_pdf

pytestmark = pytest.mark.unit

MARKDOWN = (
    "Preface before any heading.\n"
    "\n"
    "# Field Guide\n"
    "\n"
    "Opening remarks.\n"
    "\n"
    "## Birds\n"
    "\n"
    "Herons wade in the shallows.\n"
    "\n"
    "### Waders ###\n"
    "\n"
    "Curlews probe the mud.\n"
    "\n"
    "```python\n"
    "# not a heading\n"
    'print("still code")\n'
    "```\n"
    "\n"
    "## Mammals\n"
    "\n"
    "Otters hunt at dusk.\n"
    "\n"
    "# Appendix\n"
    "\n"
    "Closing notes.\n"
)
MARKDOWN_TEXT = MARKDOWN.strip()

SURVEY_PAGES = [
    ["Tidal Survey", "Opening summary of the tidal survey."],
    ["Methods", "The walrus count used fixed transects."],
    None,
    ["Sampling plan for the northern shore."],
]
SURVEY_OUTLINE = [
    (1, "Summary", 1),
    (1, "Methods", 2),
    (2, "Transects", 2),
    (2, "Sampling", 4),
]
SURVEY_TEXT = (
    "Tidal Survey\nOpening summary of the tidal survey.\n\n"
    "Methods\nThe walrus count used fixed transects.\n\n"
    "Sampling plan for the northern shore."
)


class _CharWindowEncoder:
    """A text model whose window is ``size`` characters, cut by the
    production splitter. Records the texts it is asked to window and embed."""

    def __init__(self, size: int):
        self.size = size
        self.windowed: list[str] = []
        self.embedded: list[str] = []

    def text_windows(self, texts):
        self.windowed.extend(texts)
        return [char_windows(text, self.size) for text in texts]

    def encode(self, texts, is_query=False):
        self.embedded.extend(texts)
        return [np.zeros((2, 128), dtype=np.float32) for _ in texts]


class _Feed:
    """The backend client the generator feeds; keeps what it is given."""

    def __init__(self):
        self.documents = []

    def ingest_documents(self, documents, schema_name):
        self.documents.extend(documents)
        return {"success_count": len(documents), "failed_documents": []}


class _Context:
    def __init__(self, output_dir: Path):
        self.profile_output_dir = output_dir
        self.logger = logging.getLogger(__name__)


def _segment(path: Path) -> list[dict]:
    """``path`` as the document segmentation step hands it to embedding."""
    strategy = DocumentSegmentationStrategy()
    result = asyncio.run(
        ProcessingStrategySet(segmentation=strategy)._process_segmentation(
            strategy, path, None, _Context(path.parent)
        )
    )
    return result["document_files"]


def _generator(window_chars: int):
    encoder = _CharWindowEncoder(window_chars)
    feed = _Feed()
    generator = EmbeddingGeneratorImpl(
        {
            "schema_name": "document_text",
            "embedding_model": "lightonai/LateOn",
            "embedding_type": "multi_vector",
            "model_loader": "colpali",
        },
        logging.getLogger(__name__),
        feed,
    )
    generator.colbert_model = encoder
    return generator, encoder, feed


def _pieces(feed: _Feed) -> list[tuple]:
    return [
        (
            doc.metadata["chunk_index"],
            doc.metadata["chunk_start"],
            doc.metadata["chunk_end"],
            doc.metadata["page_number"],
            doc.metadata["page_count"],
            doc.metadata["section_headings"],
            doc.metadata["full_text"],
        )
        for doc in feed.documents
    ]


def test_markdown_headings_nest_and_fenced_code_holds_no_heading():
    assert markdown_sections(MARKDOWN_TEXT) == [
        {"start": 29, "headings": ["Field Guide"]},
        {"start": 62, "headings": ["Field Guide", "Birds"]},
        {"start": 102, "headings": ["Field Guide", "Birds", "Waders"]},
        {"start": 193, "headings": ["Field Guide", "Mammals"]},
        {"start": 227, "headings": ["Appendix"]},
    ]
    assert [MARKDOWN_TEXT[start : start + 14] for start in (29, 62, 102, 193, 227)] == [
        "# Field Guide\n",
        "## Birds\n\nHero",
        "### Waders ###",
        "## Mammals\n\nOt",
        "# Appendix\n\nCl",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#5 bolts\n#\ttabbed\n####### seven", [(9, ["tabbed"])]),
        ("    # indented code\n   # three spaces", [(20, ["three spaces"])]),
        ("# a\n## b\n#\ntext", [(0, ["a"]), (4, ["a", "b"]), (9, [])]),
        ("# a\n### c\n## b", [(0, ["a"]), (4, ["a", "c"]), (10, ["a", "b"])]),
        (
            "# trailing#\n## closed ##  \n# #",
            [(0, ["trailing#"]), (12, ["trailing#", "closed"]), (27, [])],
        ),
        ("~~~\n# in tildes\n```\n# still fenced\n~~~\n# out", [(39, ["out"])]),
        ("````\n```\n# inside a longer fence\n````\n# out", [(38, ["out"])]),
        ("```\n# an unclosed fence runs to the end", []),
        (
            "`code` # not a heading\n``` a`b\n# heading after inline ticks",
            [(31, ["heading after inline ticks"])],
        ),
    ],
)
def test_markdown_heading_and_fence_forms(text, expected):
    assert markdown_sections(text) == [
        {"start": start, "headings": headings} for start, headings in expected
    ]


def test_markdown_pieces_carry_the_heading_chain_at_their_first_character(tmp_path):
    source = tmp_path / "guide.md"
    source.write_text(MARKDOWN, encoding="utf-8")
    generator, encoder, feed = _generator(window_chars=90)

    segments = _segment(source)
    result = generator._process_document_segments({"video_id": "guide"}, segments)

    assert segments == [
        {
            "document_id": "guide",
            "file_index": 0,
            "path": str(source),
            "filename": "guide.md",
            "document_type": "md",
            "extracted_text": MARKDOWN_TEXT,
            "text_length": 253,
            "page_count": 1,
            "page_starts": None,
            "sections": [
                {"start": 29, "headings": ["Field Guide"]},
                {"start": 62, "headings": ["Field Guide", "Birds"]},
                {"start": 102, "headings": ["Field Guide", "Birds", "Waders"]},
                {"start": 193, "headings": ["Field Guide", "Mammals"]},
                {"start": 227, "headings": ["Appendix"]},
            ],
        }
    ]
    assert (result.documents_fed, result.errors) == (5, [])
    assert _pieces(feed) == [
        (
            0,
            0,
            79,
            1,
            1,
            "",
            "Preface before any heading.\n\n# Field Guide\n\nOpening remarks.\n\n"
            "## Birds\n\nHerons ",
        ),
        (
            1,
            79,
            136,
            1,
            1,
            "Field Guide > Birds",
            "wade in the shallows.\n\n### Waders ###\n\nCurlews probe the ",
        ),
        (
            2,
            136,
            181,
            1,
            1,
            "Field Guide > Birds > Waders",
            'mud.\n\n```python\n# not a heading\nprint("still ',
        ),
        (
            3,
            181,
            229,
            1,
            1,
            "Field Guide > Birds > Waders",
            'code")\n```\n\n## Mammals\n\nOtters hunt at dusk.\n\n# ',
        ),
        (4, 229, 253, 1, 1, "Appendix", "Appendix\n\nClosing notes."),
    ]
    assert encoder.embedded == [
        "guide.md\nPreface before any heading.\n\n# Field Guide\n\n"
        "Opening remarks.\n\n## Birds\n\nHerons ",
        "guide.md > Field Guide > Birds\nwade in the shallows.\n\n"
        "### Waders ###\n\nCurlews probe the ",
        "guide.md > Field Guide > Birds > Waders\nmud.\n\n```python\n"
        '# not a heading\nprint("still ',
        'guide.md > Field Guide > Birds > Waders\ncode")\n```\n\n## Mammals\n\n'
        "Otters hunt at dusk.\n\n# ",
        "guide.md > Appendix\nAppendix\n\nClosing notes.",
    ]
    assert [len(text) for text in encoder.embedded] == [88, 88, 85, 88, 44]
    assert "".join(piece[-1] for piece in _pieces(feed)) == MARKDOWN_TEXT
    assert [doc.metadata["chunk_count"] for doc in feed.documents] == [5] * 5


def test_pdf_text_keeps_each_page_start_and_the_outline_chain(tmp_path):
    survey = write_text_pdf(tmp_path / "survey.pdf", SURVEY_PAGES, SURVEY_OUTLINE)

    assert extract_document_text(survey) == {
        "extracted_text": SURVEY_TEXT,
        "page_count": 4,
        "page_starts": [0, 51, 99, 99],
        "sections": [
            {"start": 0, "headings": ["Summary"]},
            {"start": 51, "headings": ["Methods", "Transects"]},
            {"start": 99, "headings": ["Methods", "Sampling"]},
        ],
    }
    assert [SURVEY_TEXT[start : start + 8] for start in (0, 51, 99)] == [
        "Tidal Su",
        "Methods\n",
        "Sampling",
    ]


def test_pdf_pieces_carry_their_page_and_outline_chain(tmp_path):
    survey = write_text_pdf(tmp_path / "survey.pdf", SURVEY_PAGES, SURVEY_OUTLINE)
    generator, encoder, feed = _generator(window_chars=80)

    result = generator._process_document_segments(
        {"video_id": "survey"}, _segment(survey)
    )

    assert (result.documents_fed, result.errors) == (4, [])
    assert _pieces(feed) == [
        (
            0,
            0,
            51,
            1,
            4,
            "Summary",
            "Tidal Survey\nOpening summary of the tidal survey.\n\n",
        ),
        (
            1,
            51,
            87,
            2,
            4,
            "Methods > Transects",
            "Methods\nThe walrus count used fixed ",
        ),
        (
            2,
            87,
            121,
            2,
            4,
            "Methods > Transects",
            "transects.\n\nSampling plan for the ",
        ),
        (3, 121, 136, 4, 4, "Methods > Sampling", "northern shore."),
    ]
    assert encoder.embedded == [
        "survey.pdf > Summary > p.1\n"
        "Tidal Survey\nOpening summary of the tidal survey.\n\n",
        "survey.pdf > Methods > Transects > p.2\nMethods\nThe walrus count used fixed ",
        "survey.pdf > Methods > Transects > p.2\ntransects.\n\nSampling plan for the ",
        "survey.pdf > Methods > Sampling > p.4\nnorthern shore.",
    ]
    assert "".join(piece[-1] for piece in _pieces(feed)) == SURVEY_TEXT


def test_an_outline_entry_without_a_page_takes_its_first_childs(tmp_path):
    parts = write_text_pdf(
        tmp_path / "parts.pdf",
        [["one"], ["two"]],
        [
            (1, "Part One", None),
            (2, "Chapter 1", 1),
            (2, "Chapter 2", 2),
            (1, "Loose note", None),
        ],
    )

    assert extract_document_text(parts) == {
        "extracted_text": "one\n\ntwo",
        "page_count": 2,
        "page_starts": [0, 5],
        "sections": [
            {"start": 0, "headings": ["Part One", "Chapter 1"]},
            {"start": 5, "headings": ["Part One", "Chapter 2"]},
        ],
    }


def test_a_pdf_without_an_outline_has_no_headings(tmp_path):
    plain = write_text_pdf(tmp_path / "plain.pdf", [["one"], ["two"]])
    generator, encoder, feed = _generator(window_chars=80)

    document = extract_document_text(plain)
    generator._process_document_segments({"video_id": "plain"}, _segment(plain))

    assert document == {
        "extracted_text": "one\n\ntwo",
        "page_count": 2,
        "page_starts": [0, 5],
        "sections": [],
    }
    assert _pieces(feed) == [(0, 0, 8, 1, 2, "", "one\n\ntwo")]
    assert encoder.embedded == ["plain.pdf > p.1\none\n\ntwo"]


def test_plain_text_is_one_page_without_headings(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("# reads like a heading\nbut this is plain text\n")
    generator, encoder, feed = _generator(window_chars=80)

    document = extract_document_text(notes)
    generator._process_document_segments({"video_id": "notes"}, _segment(notes))

    assert document == {
        "extracted_text": "# reads like a heading\nbut this is plain text",
        "page_count": 1,
        "page_starts": None,
        "sections": [],
    }
    assert _pieces(feed) == [
        (0, 0, 45, 1, 1, "", "# reads like a heading\nbut this is plain text")
    ]
    assert encoder.embedded == [
        "notes.txt\n# reads like a heading\nbut this is plain text"
    ]


def test_the_context_line_names_only_the_parts_a_piece_has():
    assert (
        context_line("report.pdf", ["Methods", "Sampling"], 3)
        == "report.pdf > Methods > Sampling > p.3\n"
    )
    assert context_line("report.pdf", [], 3) == "report.pdf > p.3\n"
    assert context_line("notes.txt", [], None) == "notes.txt\n"
    assert context_line("guide.md", ["Birds"], None) == "guide.md > Birds\n"
    assert context_line("", ["Birds"], 2) == "Birds > p.2\n"
    assert context_line("", [], None) == ""


def test_a_piece_is_placed_by_its_first_character():
    document = {
        "page_starts": [0, 0, 40, 90, 90],
        "sections": [
            {"start": 0, "headings": ["A"]},
            {"start": 40, "headings": ["A", "B"]},
        ],
    }

    assert [piece_position(document, start) for start in (0, 39, 40, 89, 90)] == [
        (2, ["A"]),
        (2, ["A"]),
        (3, ["A", "B"]),
        (3, ["A", "B"]),
        (5, ["A", "B"]),
    ]
    assert piece_position({"page_starts": None, "sections": []}, 500) == (1, [])


def test_a_page_whose_text_cannot_be_read_fails_the_document(tmp_path):
    broken = write_text_pdf(
        tmp_path / "broken.pdf", [["one"], ["two"], ["three"]], unreadable_page=2
    )

    with pytest.raises(ContentProcessingError) as raised:
        _segment(broken)

    assert raised.value.args[0] == (
        "Cannot extract the text of page 2 of 'broken.pdf': "
        "unsupported filter /JBIG2Decode"
    )
    assert raised.value.context == {
        "page": 2,
        "content_path": str(broken),
        "stage": "segmentation",
        "profile": None,
    }
    assert type(raised.value.__cause__) is NotImplementedError


def test_an_outline_that_cannot_be_read_fails_the_document(tmp_path):
    broken = write_text_pdf(
        tmp_path / "tangled.pdf", [["one"], ["two"]], broken_outline=True
    )

    with pytest.raises(ContentProcessingError) as raised:
        _segment(broken)

    assert raised.value.args[0] == (
        "Cannot read the outline of 'tangled.pdf': "
        "'NumberObject' object is not subscriptable"
    )
    assert raised.value.context == {
        "content_path": str(broken),
        "stage": "segmentation",
        "profile": None,
    }
    assert type(raised.value.__cause__) is TypeError


def test_an_outline_that_links_back_on_itself_fails_the_document(tmp_path):
    """PyPDF2 follows such an outline without end; the document is refused
    before it is walked."""
    looped = write_text_pdf(
        tmp_path / "looped.pdf",
        [["one"], ["two"]],
        [(1, "First", 1), (1, "Second", 2)],
        cyclic_outline=True,
    )

    with pytest.raises(ContentProcessingError) as raised:
        _segment(looped)

    assert raised.value.args[0] == (
        "Cannot read the outline of 'looped.pdf': its entries link back to one "
        "already listed"
    )
    assert type(raised.value.__cause__) is ValueError


def test_a_nested_outline_is_not_taken_for_one_that_links_back(tmp_path):
    nested = write_text_pdf(
        tmp_path / "nested.pdf",
        [["one"], ["two"], ["three"]],
        [(1, "Part", 1), (2, "Chapter", 2), (2, "Appendix", 3), (1, "Index", 3)],
    )

    [document] = _segment(nested)

    assert [section["headings"] for section in document["sections"]] == [
        ["Part"],
        ["Part", "Chapter"],
        ["Index"],
    ]


def test_document_text_is_extracted_off_the_event_loop(tmp_path, monkeypatch):
    """The file read and PDF parse block; the segmentation step runs them on
    a worker thread."""
    import threading

    from cogniverse_runtime.ingestion import processing_strategy_set

    notes = tmp_path / "notes.md"
    notes.write_text("# Title\n\nbody")
    extract = processing_strategy_set.extract_document_text
    threads: list[int] = []

    def recording(path):
        threads.append(threading.get_ident())
        return extract(path)

    monkeypatch.setattr(processing_strategy_set, "extract_document_text", recording)

    async def segment() -> tuple[int, list[dict]]:
        strategy = DocumentSegmentationStrategy()
        result = await ProcessingStrategySet(
            segmentation=strategy
        )._process_segmentation(strategy, notes, None, _Context(tmp_path))
        return threading.get_ident(), result["document_files"]

    loop_thread, [document] = asyncio.run(segment())

    assert len(threads) == 1
    assert threads[0] != loop_thread
    assert document["extracted_text"] == "# Title\n\nbody"


def _whole_text_spans(text: str, size: int, context: str) -> list[tuple[int, int]]:
    """Each piece as the first window cut from its context line followed by
    all the text that remains."""
    spans, start = [], 0
    while start < len(text):
        end = start + char_windows(context + text[start:], size)[0][1] - len(context)
        spans.append((start, end))
        start = end
    return spans


def test_pieces_are_cut_from_a_bounded_stretch_of_the_text_ahead():
    text = " ".join(f"word{n:05d}" for n in range(9000))
    generator, encoder, _ = _generator(window_chars=6000)
    context = "ledger.txt > Totals\n"

    spans = generator._text_windows(text, lambda start: context)

    assert len(text) == 89999
    assert spans == _whole_text_spans(text, 6000, context)
    assert len(spans) == 16
    assert spans[:2] == [(0, 5980), (5980, 11960)]
    assert spans[-1] == (89700, 89999)
    assert [end for _, end in spans[:-1]] == [start for start, _ in spans[1:]]
    assert [
        len(context) + end - start for start, end in spans if end - start != 5980
    ] == [319]
    lookahead = embedding_generator_impl.TEXT_WINDOW_LOOKAHEAD_CHARS
    assert lookahead == 16384
    assert [len(sent) for sent in encoder.windowed] == [
        len(context) + min(lookahead, len(text) - start) for start, _ in spans
    ]


def test_a_window_longer_than_the_stretch_reads_further_ahead():
    text = " ".join(f"word{n:05d}" for n in range(9000))
    generator, encoder, _ = _generator(window_chars=20000)
    context = "ledger.txt\n"

    spans = generator._text_windows(text, lambda start: context)

    assert spans == _whole_text_spans(text, 20000, context)
    assert spans == [
        (0, 19980),
        (19980, 39960),
        (39960, 59940),
        (59940, 79920),
        (79920, 89999),
    ]
    assert [len(sent) - len(context) for sent in encoder.windowed] == [
        16384,
        32768,
        65536,
        65536,
        50039,
        30059,
        10079,
    ]


def test_pieces_follow_the_context_line_in_effect_where_each_begins():
    text = " ".join(f"word{n:05d}" for n in range(300))
    generator, _, _ = _generator(window_chars=1000)

    def context_at(start: int) -> str:
        return "short\n" if start < 1500 else "a much longer context line\n"

    spans = generator._text_windows(text, context_at)

    assert spans == [(0, 990), (990, 1980), (1980, 2950), (2950, 2999)]
    assert [len(context_at(start)) + end - start for start, end in spans] == [
        996,
        996,
        997,
        76,
    ]


def test_a_context_line_that_fills_the_window_fails_the_document(tmp_path):
    source = tmp_path / "crowded.md"
    source.write_text("# " + "heading " * 20 + "\n\nBody text under it.\n")
    generator, encoder, feed = _generator(window_chars=90)

    result = generator._process_document_segments(
        {"video_id": "crowded"}, _segment(source)
    )

    assert (result.documents_processed, result.documents_fed) == (0, 0)
    assert feed.documents == []
    assert encoder.embedded == []
    assert result.errors == [
        {
            "segment_id": "crowded_crowded",
            "error_type": "ValueError",
            "error": (
                "The 173-character context line of the piece at character 0 "
                "leaves no room for text in the window of 'lightonai/LateOn'."
            ),
        }
    ]
