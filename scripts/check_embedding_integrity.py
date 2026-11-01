#!/usr/bin/env python3
"""Check the embeddings in a Vespa document export against their schemas.

Reads the JSONL ``vespa visit`` writes (one ``{"id": ..., "fields": ...}``
document per line, as ``scripts/analyze_vespa_embeddings.sh`` collects it) and
checks every vector of every tensor field the document's schema declares:

* its length equals the schema's declared indexed dimension,
* every value is finite,
* it is not all zeros.

A document's schema is the one in ``configs/schemas`` whose document name is
its document type, or the longest one its tenant-scoped type starts with
(``<schema>_<tenant>``).

Exit status: 0 when every vector passes, 1 when any fails (each failure is
printed with its document id), 2 when the file cannot be checked (a line that
is not a document, a document type no schema declares, a tensor rendering
this script does not read, or no vectors at all).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

DEFAULT_SCHEMAS_DIR = Path(__file__).absolute().parents[1] / "configs" / "schemas"

_TENSOR_TYPE = re.compile(r"^tensor(?:<\w+>)?\((?P<dims>[^)]*)\)$")
_INDEXED_DIM = re.compile(r"^\w+\[(?P<size>\d+)\]$")


class UncheckableExport(Exception):
    """The export cannot be checked; the message says where and why."""


@dataclass(frozen=True)
class TensorField:
    name: str
    dimension: int


def declared_tensor_fields(schema: Dict[str, Any]) -> List[TensorField]:
    """The schema's tensor fields with their one indexed dimension's size."""
    fields = []
    for spec in schema.get("document", {}).get("fields", []):
        match = _TENSOR_TYPE.match(str(spec.get("type", "")).replace(" ", ""))
        if match is None:
            continue
        sizes = [
            int(indexed.group("size"))
            for dim in match.group("dims").split(",")
            if (indexed := _INDEXED_DIM.match(dim))
        ]
        if len(sizes) != 1:
            raise UncheckableExport(
                f"schema {schema.get('name')} field {spec['name']} has "
                f"{len(sizes)} indexed dimensions; expected exactly one"
            )
        fields.append(TensorField(spec["name"], sizes[0]))
    return fields


def load_schemas(schemas_dir: Path) -> Dict[str, List[TensorField]]:
    """Each schema's document name mapped to its tensor fields."""
    schemas = {}
    for path in sorted(schemas_dir.glob("*.json")):
        schema = json.loads(path.read_text())
        document = schema.get("document", {}).get("name")
        if document:
            schemas[document] = declared_tensor_fields(schema)
    return schemas


def schema_for(document_type: str, schemas: Dict[str, Any]) -> Optional[str]:
    """The schema named exactly ``document_type`` or, failing that, the longest
    schema name ``document_type`` extends with a ``_<tenant>`` suffix."""
    if document_type in schemas:
        return document_type
    candidates = [name for name in schemas if document_type.startswith(f"{name}_")]
    return max(candidates, key=len) if candidates else None


def vectors(value: Any) -> Iterator[Tuple[Optional[str], List[Any]]]:
    """Each vector of a rendered tensor with its block address (None when the
    tensor is a single dense vector)."""
    if isinstance(value, dict) and "values" in value:
        value = value["values"]
    if isinstance(value, dict) and "blocks" in value:
        blocks = value["blocks"]
        if isinstance(blocks, dict):
            for address, cells in blocks.items():
                yield address, _cells(cells)
            return
        if isinstance(blocks, list) and all(
            isinstance(block, dict) and "values" in block for block in blocks
        ):
            for block in blocks:
                address = ",".join(str(v) for v in block.get("address", {}).values())
                yield address, _cells(block["values"])
            return
    if isinstance(value, list):
        yield None, _cells(value)
        return
    raise ValueError("unreadable tensor rendering")


def _cells(cells: Any) -> List[Any]:
    if not isinstance(cells, list) or not all(
        isinstance(cell, (int, float)) and not isinstance(cell, bool) for cell in cells
    ):
        raise ValueError("unreadable tensor rendering")
    return cells


def vector_problem(cells: List[float], dimension: int) -> Optional[str]:
    if len(cells) != dimension:
        return f"has {len(cells)} values, schema declares {dimension}"
    if not all(math.isfinite(cell) for cell in cells):
        return "holds non-finite values"
    if not any(cells):
        return "is all zeros"
    return None


@dataclass
class Report:
    documents: int = 0
    vectors: int = 0
    failed_documents: int = 0
    failures: List[str] = field(default_factory=list)


def _document(line: str, where: str) -> Tuple[str, Dict[str, Any]]:
    try:
        document = json.loads(line)
    except json.JSONDecodeError as exc:
        raise UncheckableExport(f"{where}: not a JSON document") from exc
    if not isinstance(document, dict):
        raise UncheckableExport(f"{where}: not a document with an id and fields")
    doc_id = document.get("id", document.get("put"))
    fields = document.get("fields")
    if not isinstance(doc_id, str) or not isinstance(fields, dict):
        raise UncheckableExport(f"{where}: not a document with an id and fields")
    return doc_id, fields


def check(path: Path, schemas_dir: Path) -> Report:
    """Check every vector in the export at ``path``."""
    schemas = load_schemas(schemas_dir)
    report = Report()
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{line_number}"
        doc_id, fields = _document(line, where)
        parts = doc_id.split(":", 3)
        if len(parts) != 4 or parts[0] != "id":
            raise UncheckableExport(f"{where}: {doc_id} is not a Vespa document id")
        schema = schema_for(parts[2], schemas)
        if schema is None:
            raise UncheckableExport(
                f"{where}: document type {parts[2]} matches no schema in {schemas_dir}"
            )
        report.documents += 1
        failures_before = len(report.failures)
        for tensor in schemas[schema]:
            if tensor.name not in fields:
                continue
            try:
                field_vectors = list(vectors(fields[tensor.name]))
            except ValueError as exc:
                raise UncheckableExport(
                    f"{where}: {doc_id} {tensor.name}: {exc}"
                ) from exc
            for address, cells in field_vectors:
                report.vectors += 1
                problem = vector_problem(cells, tensor.dimension)
                if problem is not None:
                    label = (
                        tensor.name if address is None else f"{tensor.name}[{address}]"
                    )
                    report.failures.append(f"{doc_id} {label} {problem}")
        if len(report.failures) > failures_before:
            report.failed_documents += 1
    if report.vectors == 0:
        raise UncheckableExport(f"{path}: no embedding vectors found")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export", type=Path, help="JSONL written by vespa visit")
    parser.add_argument(
        "--schemas-dir",
        type=Path,
        default=DEFAULT_SCHEMAS_DIR,
        help="Directory of schema JSON files (default: the repository's configs/schemas)",
    )
    args = parser.parse_args(argv)
    try:
        report = check(args.export, args.schemas_dir)
    except (UncheckableExport, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    if report.failures:
        print(
            f"FAIL {args.export}: {report.failed_documents} of "
            f"{report.documents} documents failed"
        )
        for failure in report.failures:
            print(failure)
        return 1
    print(
        f"PASS {args.export}: {report.documents} documents, "
        f"{report.vectors} vectors checked"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
