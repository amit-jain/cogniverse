"""Document text with the pages and headings each indexed piece sits under."""

import re
from bisect import bisect_right
from pathlib import Path
from typing import Any, Iterable

from cogniverse_core.ingestion.exceptions import ContentProcessingError

SECTION_SEPARATOR = " > "

_ATX_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+|$)(.*)")
_ATX_CLOSING = re.compile(r"(?:^|[ \t]+)#+$")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def extract_document_text(doc_path: Path) -> dict[str, Any]:
    """The text of ``doc_path`` and where its pages and sections begin.

    ``page_starts`` holds, per page of a PDF, the offset in ``extracted_text``
    at which the page begins; it is ``None`` for a document without pages.
    ``sections`` lists, in order, the offset from which a heading chain
    (outermost first) is in effect.
    """
    suffix = doc_path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(doc_path)

    if suffix in {".txt", ".md", ".rtf"}:
        text = doc_path.read_text(encoding="utf-8").strip()
        return {
            "extracted_text": text,
            "page_count": 1,
            "page_starts": None,
            "sections": markdown_sections(text) if suffix == ".md" else [],
        }

    if suffix in {".docx", ".doc"}:
        raise ValueError(
            f"Document type {suffix!r} requires python-docx. "
            f"Install it with: pip install python-docx"
        )

    raise ValueError(f"Unsupported document type: {suffix!r} for {doc_path}")


def markdown_sections(text: str) -> list[dict[str, Any]]:
    """The heading chain in effect from each ATX heading of ``text``.

    A heading closes every open heading of its own or a deeper level. Lines
    inside a fenced code block are not headings.
    """
    headings = []
    fence = None
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        fenced = _FENCE.match(content)
        if fence is not None:
            if (
                fenced
                and fenced.group(1)[0] == fence[0]
                and len(fenced.group(1)) >= len(fence)
                and not fenced.group(2).strip()
            ):
                fence = None
        elif fenced and not (fenced.group(1)[0] == "`" and "`" in fenced.group(2)):
            fence = fenced.group(1)
        else:
            heading = _ATX_HEADING.fullmatch(content)
            if heading:
                title = _ATX_CLOSING.sub("", heading.group(2).strip()).strip()
                headings.append((offset, len(heading.group(1)), title))
        offset += len(line)
    return [{"start": start, "headings": chain} for start, chain in _chains(headings)]


def piece_position(document: dict[str, Any], start: int) -> tuple[int, list[str]]:
    """The 1-based page and the heading chain at offset ``start`` of the
    document's extracted text."""
    page_starts = document.get("page_starts")
    page_number = bisect_right(page_starts, start) if page_starts else 1
    sections = document.get("sections") or []
    begun = bisect_right(sections, start, key=lambda section: section["start"])
    return page_number, list(sections[begun - 1]["headings"]) if begun else []


def piece_context(document: dict[str, Any], title: str, start: int) -> str:
    """The context line of the piece of ``document`` beginning at ``start``.
    Only a document with pages names the page."""
    page_number, headings = piece_position(document, start)
    paged = document.get("page_starts") is not None
    return context_line(title, headings, page_number if paged else None)


def context_line(title: str, headings: Iterable[str], page_number: int | None) -> str:
    """The line a piece is embedded behind: its document title, heading chain
    and page, each present only when the piece has one."""
    parts = [part for part in (title, *headings) if part]
    if page_number is not None:
        parts.append(f"p.{page_number}")
    return SECTION_SEPARATOR.join(parts) + "\n" if parts else ""


def _chains(
    headings: Iterable[tuple[int, int, str]],
) -> Iterable[tuple[int, list[str]]]:
    """The open heading chain after each ``(position, level, title)``."""
    open_headings: dict[int, str] = {}
    for position, level, title in headings:
        open_headings = {
            open_level: open_title
            for open_level, open_title in open_headings.items()
            if open_level < level
        }
        if title:
            open_headings[level] = title
        yield position, [open_headings[key] for key in sorted(open_headings)]


def _extract_pdf(doc_path: Path) -> dict[str, Any]:
    import PyPDF2

    with open(doc_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        page_count = len(reader.pages)
        parts = []
        raw_starts = []
        length = 0
        for number, page in enumerate(reader.pages, 1):
            try:
                page_text = page.extract_text()
            except Exception as exc:
                raise ContentProcessingError(
                    f"Cannot extract the text of page {number} of "
                    f"{doc_path.name!r}: {exc}",
                    content_path=doc_path,
                    stage="segmentation",
                    page=number,
                ) from exc
            raw_starts.append(length)
            if page_text:
                parts.append(page_text + "\n")
                length += len(page_text) + 1
        try:
            _refuse_cyclic_outline(reader)
            outline = _outline_headings(reader, reader.outline)
        except Exception as exc:
            raise ContentProcessingError(
                f"Cannot read the outline of {doc_path.name!r}: {exc}",
                content_path=doc_path,
                stage="segmentation",
            ) from exc

    raw = "".join(parts)
    text = raw.strip()
    lead = len(raw) - len(raw.lstrip())
    page_starts = [min(max(start - lead, 0), len(text)) for start in raw_starts]
    return {
        "extracted_text": text,
        "page_count": page_count,
        "page_starts": page_starts,
        "sections": _page_sections(outline, page_starts),
    }


def _refuse_cyclic_outline(reader) -> None:
    """Raise when the outline's ``/First`` and ``/Next`` links lead back to an
    entry already walked: PyPDF2 follows them without end."""
    root = reader.trailer["/Root"].get("/Outlines")
    seen: set[tuple[int, int]] = set()
    pending = (
        [root.get_object().raw_get("/First")]
        if root is not None and ("/First" in root.get_object())
        else []
    )
    while pending:
        reference = pending.pop()
        key = (
            getattr(reference, "idnum", id(reference)),
            getattr(reference, "generation", 0),
        )
        if key in seen:
            raise ValueError("its entries link back to one already listed")
        seen.add(key)
        entry = reference.get_object()
        if not hasattr(entry, "raw_get"):
            continue
        for link in ("/First", "/Next"):
            if link in entry:
                pending.append(entry.raw_get(link))


def _outline_headings(reader, outline, level: int = 1) -> list[tuple[int, int, str]]:
    """``(page, level, title)`` of each outline entry, in outline order.

    An entry without a destination takes the page of its first descendant
    that has one; an entry with neither is left out.
    """
    headings: list[tuple[int, int, str]] = []
    entries = iter(range(len(outline)))
    for index in entries:
        item = outline[index]
        if isinstance(item, list):
            headings.extend(_outline_headings(reader, item, level + 1))
            continue
        children: list[tuple[int, int, str]] = []
        if index + 1 < len(outline) and isinstance(outline[index + 1], list):
            children = _outline_headings(reader, outline[next(entries)], level + 1)
        page = reader.get_destination_page_number(item) + 1
        if page < 1 and children:
            page = children[0][0]
        if page >= 1:
            headings.append((page, level, " ".join(str(item.title).split())))
        headings.extend(children)
    return headings


def _page_sections(
    outline: list[tuple[int, int, str]], page_starts: list[int]
) -> list[dict[str, Any]]:
    """The heading chain in effect from the start of each page that changes
    it: the outline entries on that page or an earlier one, nearest per level."""
    sections: list[dict[str, Any]] = []
    current: list[str] = []
    for page in sorted({page for page, _, _ in outline}):
        chain = [
            open_chain for _, open_chain in _chains(e for e in outline if e[0] <= page)
        ][-1]
        if chain == current:
            continue
        current = chain
        start = page_starts[page - 1]
        if sections and sections[-1]["start"] == start:
            sections.pop()
        sections.append({"start": start, "headings": chain})
    return sections
