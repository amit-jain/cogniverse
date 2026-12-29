"""The names a piece of code calls and the names it binds itself."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Iterator, NamedTuple, Set, Tuple

from cogniverse_agents.graph.code_extractor import code_parser, language_of

_DEFINITIONS = {
    "function_definition",
    "class_definition",
    "function_declaration",
    "method_definition",
    "method_declaration",
    "class_declaration",
    "type_spec",
}
_PARAMETERS = {"parameters", "lambda_parameters", "formal_parameters", "parameter_list"}
_BOUND_FIELD = {
    "variable_declarator": "name",
    "assignment": "left",
    "named_expression": "name",
    "short_var_declaration": "left",
    "for_statement": "left",
    "for_in_clause": "left",
}
_CALLED_FIELD = {
    "call": "function",
    "call_expression": "function",
    "new_expression": "constructor",
}
_MEMBER_NAME = {"attribute": "attribute", "member_expression": "property"}
_OWN_INSTANCE = {"self", "cls", "this"}
_LANGUAGE_NAMES = {"python": frozenset(dir(builtins))}


class CodeNames(NamedTuple):
    """``called``: names called bare or on the code's own instance, in order of
    first use, without the language's own. ``defined``: its functions, classes
    and types. ``bound``: those, and the names it assigns or takes as
    parameters."""

    called: Tuple[str, ...] = ()
    defined: Set[str] = frozenset()
    bound: Set[str] = frozenset()

    @property
    def unresolved(self) -> Tuple[str, ...]:
        return tuple(name for name in self.called if name not in self.bound)


def code_names(source: str, file_path: str) -> CodeNames:
    """The names in ``source``, whole or a fragment, read as the language of
    ``file_path``'s extension; none for a language without a grammar."""
    language = language_of(Path(file_path))
    parser = code_parser(language) if language else None
    if parser is None:
        return CodeNames()
    called: dict[str, None] = {}
    defined: Set[str] = set()
    bound: Set[str] = set()
    for node in _walk(parser.parse(source.encode()).root_node):
        if node.type in _DEFINITIONS:
            defined.update(_identifiers(node.child_by_field_name("name")))
        elif node.type in _PARAMETERS:
            for parameter in node.named_children:
                name = parameter.child_by_field_name("name") or parameter
                pattern = name.type.endswith("pattern")
                bound.update(_identifiers(name, first_only=not pattern))
        elif node.type in _BOUND_FIELD:
            bound.update(
                _identifiers(node.child_by_field_name(_BOUND_FIELD[node.type]))
            )
        elif node.type in _CALLED_FIELD:
            name = _called_name(node.child_by_field_name(_CALLED_FIELD[node.type]))
            if name:
                called.setdefault(name)
    own = _LANGUAGE_NAMES.get(language, frozenset())
    return CodeNames(
        tuple(name for name in called if name not in own), defined, defined | bound
    )


def _walk(root) -> Iterator:
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(reversed(node.children))


def _called_name(target) -> str:
    if target is None:
        return ""
    if target.type == "identifier":
        return target.text.decode()
    member = _MEMBER_NAME.get(target.type)
    owner = target.child_by_field_name("object") if member else None
    if owner is None or owner.text.decode() not in _OWN_INSTANCE:
        return ""
    return target.child_by_field_name(member).text.decode()


def _identifiers(node, first_only: bool = False) -> Iterator[str]:
    """The names ``node`` binds; ``a.b`` and ``a[b]`` bind none."""
    if node is None:
        return
    pending = [node]
    while pending:
        found = pending.pop()
        if found.type in ("attribute", "member_expression", "subscript"):
            continue
        if "identifier" in found.type:
            yield found.text.decode()
            if first_only:
                return
        pending.extend(reversed(found.children))
