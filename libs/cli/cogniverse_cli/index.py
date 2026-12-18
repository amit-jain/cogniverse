"""Codebase indexing command — uploads files to runtime for Vespa indexing.

``cogniverse index <path> --type code|docs`` does two things per file
(files are processed sequentially):

1. **Content indexing** — uploads each file to ``/ingestion/upload`` with
   the appropriate profile so it becomes searchable via the normal
   semantic / hybrid search.

2. **Knowledge graph extraction** (code + text docs only) — pulls entities
   and relationships out of each file and upserts them to the graph via
   ``/graph/upsert``. The graph is queryable via ``cogniverse graph``.

The ``docs`` type uploads each file without naming a profile, so the runtime
indexes it under the tenant's default profiles for its content type, and
waits for every ingest that starts. Code maps to ``code_lateon_mv``.
"""

import dataclasses
import time
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn

from cogniverse_cli.constants import RUNTIME_URL

console = Console()


CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".sh",
    ".bash",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".sql",
    ".r",
    ".jl",
    ".lua",
    ".zig",
}

# Files the ``docs`` type uploads; the runtime indexes each under the
# tenant's default profiles for its content type.
DOCS_EXTENSIONS = frozenset(
    {
        ".md",
        ".txt",
        ".rst",
        ".html",
        ".htm",
        ".pdf",
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".gif",
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
    }
)

GRAPH_TEXT_EXTENSIONS = {".md", ".txt", ".rst", ".html", ".htm", ".pdf"}

IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    "dist",
    "build",
    ".eggs",
    ".ruff_cache",
    ".cache",
    ".idea",
    ".vscode",
}

IGNORE_EXTENSIONS = {
    ".lock",
    ".sum",
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".dylib",
    ".dll",
    ".class",
    ".o",
    ".a",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".DS_Store",
}


def _should_ignore(path: Path) -> bool:
    for part in path.parts:
        if part in IGNORE_DIRS or part.endswith(".egg-info"):
            return True
    return False


def _load_gitignore(root: Path) -> list:
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        return []
    patterns = []
    for line in gitignore.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.append(line)
    return patterns


def _matches_gitignore(path: Path, root: Path, patterns: list) -> bool:
    rel = str(path.relative_to(root))
    for pattern in patterns:
        pattern = pattern.rstrip("/")
        if pattern in rel or rel.startswith(pattern):
            return True
        if path.name == pattern:
            return True
    return False


def collect_files(root: Path, content_type: str) -> List[Path]:
    """Collect files to index based on content type.

    - ``code``: only files with known code extensions
    - ``docs``: everything else except obviously-binary / junk extensions

    Empty files are skipped: there is nothing in them to index.
    """
    files: List[Path] = []
    gitignore_patterns = _load_gitignore(root)

    for path in root.rglob("*"):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        if _should_ignore(path):
            continue
        if _matches_gitignore(path, root, gitignore_patterns):
            continue

        ext = path.suffix.lower()

        if content_type == "code":
            if ext in CODE_EXTENSIONS:
                files.append(path)
        elif content_type == "docs":
            if ext in IGNORE_EXTENSIONS:
                continue
            if ext in CODE_EXTENSIONS:
                continue
            if ext in DOCS_EXTENSIONS:
                files.append(path)

    return sorted(files)


def _profile_for_file(path: Path, content_type: str) -> Optional[str]:
    """The profile an upload names: the code profile for code, and none for a
    document, which the runtime indexes under the tenant's defaults."""
    if content_type == "code":
        return "code_lateon_mv"
    return None


def _upload_file(
    client: httpx.Client,
    file_path: Path,
    rel_path: Path,
    profile: Optional[str],
    tenant_id: str,
    poll_timeout_s: float = 900.0,
) -> Optional[Dict]:
    # Upload async and poll to terminal state. A ``wait=true`` hold keeps
    # the socket silent for the whole ingest, and load balancers cut
    # long-silent streams (k3d serverlb: ``proxy_timeout 600``); polling
    # gives the same completed-before-return guarantee — schema
    # registration is done before follow-up requests — without it.
    with open(file_path, "rb") as f:
        resp = client.post(
            "/ingestion/upload",
            files={"file": (str(rel_path), f, "application/octet-stream")},
            data={
                **({"profile": profile} if profile else {}),
                "backend": "vespa",
                "tenant_id": tenant_id,
            },
        )
    if resp.status_code not in (200, 202):
        return {"error": resp.text[:200], "status": resp.status_code}
    body = resp.json()
    if not body.get("ingest_id"):
        return {
            "error": f"no ingest_id in upload response: {str(body)[:200]}",
            "status": resp.status_code,
        }

    # One ingest per profile the runtime indexes the file under.
    deadline = time.monotonic() + poll_timeout_s
    totals = {"chunks_created": 0, "documents_fed": 0}
    first: Dict = {}
    for position, ingest in enumerate([body, *(body.get("beside") or [])]):
        ingest_id = ingest["ingest_id"]
        label = (
            f"ingest {ingest_id}"
            if position == 0
            else f"ingest {ingest_id} ({ingest.get('profile')})"
        )
        outcome = _await_ingest(
            client, ingest_id, label, ingest.get("state", "queued"), deadline
        )
        if "error" in outcome:
            return {**outcome, "status": resp.status_code}
        for key in totals:
            totals[key] += outcome[key]
        if position == 0:
            first = outcome
    return {
        "status": "success",
        "ingest_id": body["ingest_id"],
        "video_id": first.get("video_id"),
        **totals,
    }


def _await_ingest(
    client: httpx.Client, ingest_id: str, label: str, state: str, deadline: float
) -> Dict:
    """Poll ``ingest_id`` to a terminal state: what it fed, or an ``error``."""
    latest: Dict = {}
    while time.monotonic() < deadline:
        status = client.get(f"/ingestion/{ingest_id}/status")
        if status.status_code == 200:
            payload = status.json()
            state = payload.get("state", state)
            latest = payload.get("latest", {}) or {}
            if state in ("complete", "partial", "failed", "cancelled"):
                break
        time.sleep(2)

    if state == "partial":
        failed = "; ".join(
            f"{f['segment_id']} ({f['error_type']})"
            for f in (latest.get("result") or {}).get("segment_errors") or []
        )
        return {
            "error": (
                f"{label} was partial, failed segments: {failed}; {latest.get('error')}"
            )
        }
    if state != "complete":
        return {"error": f"{label} did not complete: state={state!r}"}
    result = latest.get("result", {}) or {}
    documents_fed = result.get("documents_fed", 0)
    if not isinstance(documents_fed, int) or isinstance(documents_fed, bool):
        return {
            "error": f"{label} completed with invalid documents_fed={documents_fed!r}"
        }
    if documents_fed <= 0:
        return {"error": f"{label} completed without feeding any documents"}
    return {
        "video_id": result.get("video_id"),
        "chunks_created": result.get("chunks", result.get("keyframes", 0)),
        "documents_fed": documents_fed,
    }


def _build_graph_payload(result, tenant_id: str, source_doc_id: str) -> Dict:
    """Serialise an ExtractionResult into the /graph/upsert request body.

    Every field the route's EdgeDoc declares required must be present —
    a missing provenance field 422s the whole upsert and the CLI summary
    silently reports zero graph nodes.
    """
    return {
        "tenant_id": tenant_id,
        "source_doc_id": source_doc_id,
        "nodes": [
            {
                "name": n.name,
                "description": n.description,
                "kind": n.kind,
                # Mention dataclasses are not JSON-serialisable as-is.
                "mentions": [
                    m if isinstance(m, dict) else dataclasses.asdict(m)
                    for m in n.mentions
                ],
            }
            for n in result.nodes
        ],
        "edges": [
            {
                "source": e.source,
                "target": e.target,
                "relation": e.relation,
                "evidence_span": e.evidence_span,
                "segment_id": e.segment_id,
                "ts_start": e.ts_start,
                "ts_end": e.ts_end,
                "modality": e.modality,
                "provenance": e.provenance,
                "confidence": e.confidence,
            }
            for e in result.edges
        ],
    }


def _extract_and_upsert_graph(
    client: httpx.Client,
    file_path: Path,
    source_doc_id: str,
    tenant_id: str,
    gliner_url: Optional[str] = None,
) -> Optional[Dict]:
    """Extract a file's nodes+edges locally and POST them to /graph/upsert.

    Graph extraction runs in the CLI process (not the runtime) so the user's
    local tree-sitter / GLiNER do the work. Only the resulting nodes+edges
    are shipped to the runtime — the runtime doesn't need to read the file.
    ``gliner_url`` names the GLiNER inference service text extraction calls;
    ``None`` lets ``DocExtractor`` resolve it from system configuration.
    """
    from cogniverse_agents.graph.code_extractor import CodeExtractor
    from cogniverse_agents.graph.code_extractor import (
        supported_extensions as code_exts,
    )
    from cogniverse_agents.graph.doc_extractor import DocExtractor

    ext = file_path.suffix.lower()
    result = None
    try:
        if ext in code_exts():
            result = CodeExtractor().extract(file_path, tenant_id, source_doc_id)
        elif ext in GRAPH_TEXT_EXTENSIONS:
            result = DocExtractor(gliner_inference_url=gliner_url).extract(
                file_path, tenant_id, source_doc_id
            )
    except Exception as exc:  # noqa: BLE001 — surfaced in the run summary
        # Swallowing this made a broken extractor read as "no graph in any
        # file": every file silently contributed zero nodes.
        return {"error": f"graph extraction failed: {exc}"}

    if result is None or (not result.nodes and not result.edges):
        return None

    payload = _build_graph_payload(result, tenant_id, source_doc_id)

    try:
        resp = client.post("/graph/upsert", json=payload, timeout=60.0)
        if resp.status_code == 200:
            return resp.json()
        return {"error": resp.text[:200], "status": resp.status_code}
    except Exception as exc:
        return {"error": str(exc)}


def index_files(
    root: Path,
    content_type: str,
    tenant_id: str,
    profile: Optional[str] = None,
    runtime_url: str = RUNTIME_URL,
    gliner_url: Optional[str] = None,
) -> dict:
    """Index files from a directory into Vespa via the runtime ingestion API.

    Also extracts a knowledge graph (nodes + edges) from code and text
    files, and POSTs it to ``/graph/upsert``. ``gliner_url`` is the GLiNER
    inference service used for text files; ``None`` resolves it from system
    configuration.

    Returns a summary dict with counts.
    """
    files = collect_files(root, content_type)

    if not files:
        console.print(f"[yellow]No {content_type} files found in {root}[/yellow]")
        return {
            "files_found": 0,
            "files_indexed": 0,
            "chunks_created": 0,
            "graph_nodes": 0,
            "graph_edges": 0,
        }

    console.print(f"Found [bold]{len(files)}[/bold] {content_type} files in {root}")

    indexed = 0
    total_chunks = 0
    total_docs = 0
    total_nodes = 0
    total_edges = 0
    errors: List = []
    graph_errors: List = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("Indexing", total=len(files))

        with httpx.Client(timeout=120.0, base_url=runtime_url) as client:
            for file_path in files:
                rel_path = file_path.relative_to(root)
                progress.update(task, description=f"Indexing {rel_path}")

                file_profile = profile or _profile_for_file(file_path, content_type)

                upload_result = _upload_file(
                    client,
                    file_path,
                    rel_path,
                    file_profile,
                    tenant_id,
                )

                if upload_result and "error" not in upload_result:
                    total_chunks += upload_result.get("chunks_created", 0)
                    total_docs += upload_result.get("documents_fed", 0)
                    indexed += 1
                    source_doc_id = upload_result.get("video_id", str(rel_path)) or str(
                        rel_path
                    )
                elif upload_result:
                    errors.append(
                        (
                            str(rel_path),
                            upload_result.get("status", 0),
                            upload_result.get("error", ""),
                        )
                    )
                    source_doc_id = str(rel_path)
                else:
                    source_doc_id = str(rel_path)

                graph_result = _extract_and_upsert_graph(
                    client,
                    file_path,
                    source_doc_id,
                    tenant_id,
                    gliner_url=gliner_url,
                )
                if graph_result and "error" not in graph_result:
                    total_nodes += graph_result.get("nodes_upserted", 0)
                    total_edges += graph_result.get("edges_upserted", 0)
                elif graph_result:
                    graph_errors.append(
                        (str(rel_path), str(graph_result.get("error", "")))
                    )

                progress.advance(task)

    summary = {
        "files_found": len(files),
        "files_indexed": indexed,
        "chunks_created": total_chunks,
        "documents_fed": total_docs,
        "graph_nodes": total_nodes,
        "graph_edges": total_edges,
        "errors": len(errors),
        "graph_errors": len(graph_errors),
    }

    console.print()
    console.print(f"[bold green]Indexed {indexed}/{len(files)} files[/bold green]")
    console.print(f"  Chunks created: {total_chunks}")
    console.print(f"  Documents fed: {total_docs}")
    if total_nodes or total_edges:
        console.print(f"  [cyan]Graph:[/cyan] {total_nodes} nodes, {total_edges} edges")
    if errors:
        console.print(f"  [red]Errors: {len(errors)}[/red]")
        for path, code, msg in errors[:5]:
            console.print(f"    {path}: {code} {msg[:100]}")
    if graph_errors:
        console.print(f"  [red]Graph errors: {len(graph_errors)}[/red]")
        for path, msg in graph_errors[:5]:
            console.print(f"    {path}: {msg[:100]}")

    return summary
