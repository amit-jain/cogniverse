"""Find where a ColPali profile is named outside ColPali's own tests."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from typing import Any

from tests.fixtures.colpali_opt_in import MARKER


def _names_marker(node: ast.AST) -> bool:
    """Whether ``node`` mentions ``pytest.mark.colpali``."""
    return any(
        isinstance(child, ast.Attribute)
        and child.attr == MARKER
        and isinstance(child.value, ast.Attribute)
        and child.value.attr == "mark"
        for child in ast.walk(node)
    )


def _sets_module_marker(body: list[ast.stmt]) -> bool:
    return any(
        isinstance(statement, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in statement.targets
        )
        and _names_marker(statement.value)
        for statement in body
    )


def _marked_lines(tree: ast.Module) -> set[int]:
    """The lines of every test, class and ``pytest.param`` marked ``colpali``."""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            marked = any(
                # A parametrize list may mark one of its cases; that case is
                # its own call below, not a mark on the whole test.
                not isinstance(decorator, ast.Call) and _names_marker(decorator)
                for decorator in node.decorator_list
            ) or (isinstance(node, ast.ClassDef) and _sets_module_marker(node.body))
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        elif isinstance(node, ast.Call):
            marked = any(
                keyword.arg == "marks" and _names_marker(keyword.value)
                for keyword in node.keywords
            )
            first = node.lineno
        else:
            continue
        if marked:
            lines.update(range(first, node.end_lineno + 1))
    return lines


def references(text: str, names: Iterable[str]) -> list[tuple[int, str]]:
    """``(line, name)`` for each of ``names`` in ``text``, tenant-scoped forms
    included."""
    names = sorted(names)
    return [
        (number, name)
        for number, line in enumerate(text.splitlines(), start=1)
        for name in names
        if name in line
    ]


def unmarked_references(source: str, names: Iterable[str]) -> list[tuple[int, str]]:
    """The references in Python test ``source`` that no ``colpali`` mark covers."""
    tree = ast.parse(source)
    if _sets_module_marker(tree.body):
        return []
    marked = _marked_lines(tree)
    return [found for found in references(source, names) if found[0] not in marked]


def _docstrings(tree: ast.Module) -> set[ast.Constant]:
    return {
        node.body[0].value
        for node in ast.walk(tree)
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        )
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }


def code_references(source: str, names: Iterable[str]) -> list[tuple[int, str]]:
    """The references in the strings Python ``source`` uses, leaving out its
    docstrings and comments."""
    tree = ast.parse(source)
    prose = _docstrings(tree)
    names = sorted(names)
    return sorted(
        (node.lineno, name)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node not in prose
        for name in names
        if name in node.value
    )


def selected_profiles(value: Any, key: str = "") -> Iterator[str]:
    """Every string a shipped configuration selects, leaving out the profile
    definitions under ``profiles``."""
    if isinstance(value, dict):
        for name, child in value.items():
            if name != "profiles":
                yield from selected_profiles(child, name)
    elif isinstance(value, list):
        for child in value:
            yield from selected_profiles(child, key)
    elif isinstance(value, str):
        yield value
