"""Which names a piece of code calls without defining them."""

from __future__ import annotations

import pytest

from cogniverse_agents.code_references import CodeNames, code_names

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

PYTHON = '''
def thresholds(rows, target, *more, key=None, **options):
    """Calls nothing named in_prose(here)."""
    best = pick(rows)
    for score, right in sorted(rows):
        best = max(best, weigh(score))
    clean = lambda row: row.strip()
    if (found := self._cached(target)) and key(found):
        return found
    rows[0].append(cls.make(best))
    return Thresholds(best, clean(more), other.method(options))
'''


def test_python_names_called_defined_and_bound():
    names = code_names(PYTHON, "/media/a.py")

    assert names.called == (
        "pick",
        "weigh",
        "_cached",
        "key",
        "make",
        "Thresholds",
        "clean",
    )
    assert names.defined == {"thresholds"}
    assert names.bound == {
        "thresholds",
        "rows",
        "target",
        "more",
        "key",
        "options",
        "best",
        "score",
        "right",
        "clean",
        "row",
        "found",
    }
    assert names.unresolved == ("pick", "weigh", "_cached", "make", "Thresholds")


@pytest.mark.parametrize(
    ("source", "file_path", "unresolved", "defined"),
    [
        (
            "holdout)]\n\n        kept = await scored(path)\n        return decide(kept)",
            "window.py",
            ("scored", "decide"),
            set(),
        ),
        (
            "const save = (row) => { this.check(row); send(new Batch(row)); }\n"
            "function flush({queue}) { queue(); return drain(1) }",
            "store.ts",
            ("check", "send", "Batch", "drain"),
            {"flush"},
        ),
        (
            "class Store { put(row) { return pack(row) } }",
            "store.js",
            ("pack",),
            {"Store", "put"},
        ),
        (
            "package m\ntype Row struct{}\n"
            "func (s *Store) Save(r Row) error { x := enc(r); return write(x) }",
            "store.go",
            ("enc", "write"),
            {"Row", "Save"},
        ),
    ],
    ids=["python-fragment", "typescript", "javascript", "go"],
)
def test_unresolved_calls_by_language(source, file_path, unresolved, defined):
    names = code_names(source, file_path)

    assert names.unresolved == unresolved
    assert names.defined == defined


@pytest.mark.parametrize("file_path", ["notes.md", "Makefile"])
def test_a_language_without_a_grammar_has_no_names(file_path):
    assert code_names("run(this)", file_path) == CodeNames((), frozenset(), frozenset())
