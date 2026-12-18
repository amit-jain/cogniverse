"""Write small PDFs with extractable text pages and an outline."""

from __future__ import annotations

from pathlib import Path

from PyPDF2 import PdfWriter
from PyPDF2.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    StreamObject,
)


def _writer(
    pages: list[list[str] | None],
    outline: list[tuple[int, str, int | None]],
) -> PdfWriter:
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    for lines in pages:
        writer.add_blank_page(612, 792)
        if lines is None:
            continue
        operators = ["BT", "/F1 12 Tf", "14 TL", "72 720 Td"]
        operators += [f"({line}) Tj T*" for line in lines]
        operators.append("ET")
        content = DecodedStreamObject()
        content.set_data("\n".join(operators).encode("latin-1"))
        page = writer.pages[-1]
        page[NameObject("/Contents")] = writer._add_object(content)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    parents: dict[int, object] = {}
    for level, title, page_number in outline:
        parents[level] = writer.add_outline_item(
            title,
            None if page_number is None else page_number - 1,
            parent=parents.get(level - 1),
        )
    return writer


def write_text_pdf(
    path: Path,
    pages: list[list[str] | None],
    outline: list[tuple[int, str, int | None]] = (),
    *,
    unreadable_page: int | None = None,
    broken_outline: bool = False,
    cyclic_outline: bool = False,
) -> Path:
    """Write a PDF whose pages print ``pages`` (one list of lines per page,
    ``None`` for a page without text) under ``outline``: ``(level, title,
    page)`` entries in order, level 1 outermost, page 1-based or ``None`` for
    an entry without a destination.

    ``unreadable_page`` gives that page a content stream in a filter PyPDF2
    cannot decode; ``broken_outline`` points the outline's first entry at a
    number instead of an outline item; ``cyclic_outline`` makes the last
    top-level entry's ``/Next`` the first one again.
    """
    writer = _writer(pages, list(outline))
    if unreadable_page is not None:
        content = StreamObject()
        content._data = b"not a decodable stream"
        content[NameObject("/Filter")] = NameObject("/JBIG2Decode")
        writer.pages[unreadable_page - 1][NameObject("/Contents")] = writer._add_object(
            content
        )
    if broken_outline:
        writer._root_object[NameObject("/Outlines")] = writer._add_object(
            DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Outlines"),
                    NameObject("/First"): NumberObject(7),
                    NameObject("/Count"): NumberObject(1),
                }
            )
        )
    if cyclic_outline:
        first = writer._root_object["/Outlines"]["/First"]
        last = writer._root_object["/Outlines"]["/Last"]
        last.get_object()[NameObject("/Next")] = first
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        writer.write(handle)
    return path
