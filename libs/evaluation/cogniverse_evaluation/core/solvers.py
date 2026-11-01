"""
Solvers for evaluation modes.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Provider import moved to solver functions
from inspect_ai.model import ModelOutput
from inspect_ai.solver import Solver, solver

logger = logging.getLogger(__name__)

TraceReranker = Callable[
    [list[dict[str, Any]], str, dict[str, Any]], Awaitable[list[dict[str, Any]]]
]
"""``reranker(traces, strategy, config) -> traces`` reorders each trace's
``results``; the runtime supplies
``cogniverse_runtime.trace_reranking.apply_reranking_to_traces``."""


def _resolve_project(config: dict[str, Any]) -> str:
    """Span project for batch/live trace reads.

    An explicit ``project_name`` wins; otherwise the project is derived from
    ``tenant_id`` (canonicalized, same derivation the span writers use).
    Raises when neither is configured — no writer emits to a default project,
    so falling back to one would read an empty namespace and report success
    on zero traces.
    """
    project = config.get("project_name")
    if project:
        return project
    tenant_id = config.get("tenant_id")
    if tenant_id:
        from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        return get_telemetry_manager().config.get_project_name(
            canonical_tenant_id(tenant_id)
        )
    raise ValueError(
        "batch/live evaluation requires 'project_name' or 'tenant_id' in the "
        "evaluation config to resolve the span project to read"
    )


def _filter_by_trace_ids(df, trace_ids: list[str], project: str):
    """Restrict the span frame to the requested trace ids.

    Trace identity lives in ``context.trace_id`` in the Phoenix span frame;
    raises when a non-empty frame carries no trace-id column rather than
    silently evaluating the whole project window.
    """
    if df.empty:
        return df
    id_col = next(
        (c for c in ("context.trace_id", "trace_id") if c in df.columns), None
    )
    if id_col is None:
        raise ValueError(
            f"span frame from project '{project}' has no trace-id column "
            f"(columns: {list(df.columns)[:10]}); cannot filter the "
            "requested trace_ids"
        )
    return df[df[id_col].isin(trace_ids)]


def _sample_query(state) -> str:
    """The query this Inspect sample evaluates."""
    raw = state.input
    query = raw.get("query", "") if isinstance(raw, dict) else raw
    query = str(query or "").strip()
    if not query:
        raise ValueError("evaluation sample carries no query to score")
    return query


def _trace_search_configs(traces: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """One scoreable retrieval per trace, keyed by its trace id."""
    configs: dict[str, dict[str, Any]] = {}
    for trace in traces:
        trace_id = trace.get("trace_id")
        results = trace.get("results")
        if not trace_id:
            raise ValueError(f"span row carries no trace id: {trace!r}")
        if not isinstance(results, list) or any(
            not isinstance(result, dict) for result in results
        ):
            raise ValueError(
                f"trace {trace_id} carries no retrieval result objects: {results!r}"
            )
        configs[str(trace_id)] = {
            "results": results,
            "profile": trace.get("profile", "unknown"),
            "strategy": trace.get("strategy", "unknown"),
            "success": True,
            "count": len(results),
        }
    return configs


def _trace_output(
    query: str, traces: list[dict[str, Any]], metadata: dict[str, Any]
) -> ModelOutput:
    """Pack the sample's traces into the output contract the scorers read."""
    from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant

    from .solver_output import pack_solver_output

    packed = pack_solver_output(
        query=query,
        search_results=_trace_search_configs(traces),
        phoenix_trace_id=str(traces[0]["trace_id"]),
        metadata=metadata,
    )
    return ModelOutput(
        model="trace_eval",
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=packed, source="generate"),
                stop_reason="stop",
            )
        ],
    )


def _traces_for_query(
    traces: list[dict[str, Any]], query: str, project: str
) -> list[dict[str, Any]]:
    """The traces that answered this sample's query.

    Raises rather than scoring a sample against another sample's retrieval or
    against nothing at all.
    """
    matched = [
        trace for trace in traces if str(trace.get("query", "")).strip() == query
    ]
    if not matched:
        raise ValueError(
            f"no trace for query {query!r} in project {project!r} "
            f"({len(traces)} traces read)"
        )
    return matched


@solver
def create_retrieval_solver(
    profiles: list[str], strategies: list[str], config: dict[str, Any] | None = None
) -> Solver:
    """
    Solver that runs new searches via SearchService.

    Args:
        profiles: Video processing profiles to test
        strategies: Ranking strategies to test
        config: Additional configuration

    Returns:
        Solver that runs actual searches
    """
    config = config or {}
    runtime_url = config.get("runtime_url", "http://localhost:8000")

    async def solve(state, generate):
        """Execute searches for all profile/strategy combinations."""
        # Extract query from state.input (can be string or dict)
        if isinstance(state.input, dict):
            query = state.input.get("query", "")
        else:
            query = state.input

        if not query:
            logger.error("No query found in state.input")
            return state

        query_str = str(query)
        logger.info(f"Running retrieval for query: {query_str[:50]}...")

        import httpx

        tenant_id = config.get("tenant_id", "flywheel_org:production")

        # Store results for each configuration
        all_results = {}

        for profile in profiles:
            for strategy in strategies:
                config_key = f"{profile}_{strategy}"

                try:
                    logger.info(f"Searching with {config_key}: {query_str[:30]}...")

                    # Call runtime search API
                    response = httpx.post(
                        f"{runtime_url}/search/",
                        json={
                            "query": query_str,
                            "profile": profile,
                            "top_k": config.get("top_k", 10),
                            "strategy": strategy,
                            "tenant_id": tenant_id,
                        },
                        timeout=30.0,
                    )
                    response.raise_for_status()
                    search_response = response.json()

                    # Convert API results to standard format
                    formatted_results = []
                    results_list = search_response.get("results", [])
                    for i, result in enumerate(results_list):
                        # Extract video_id
                        video_id = result.get("source_id", "")
                        if not video_id and "document_id" in result:
                            doc_id = result["document_id"]
                            if "_frame_" in doc_id:
                                video_id = doc_id.split("_frame_")[0]
                            else:
                                video_id = doc_id

                        formatted_results.append(
                            {
                                "video_id": video_id,
                                "source_title": result.get("source_title"),
                                "score": float(result.get("score", 1.0 / (i + 1))),
                                "rank": i + 1,
                                "content": result.get("content", ""),
                            }
                        )

                    all_results[config_key] = {
                        "results": formatted_results,
                        "profile": profile,
                        "strategy": strategy,
                        "success": True,
                        "count": len(formatted_results),
                    }

                    logger.info(
                        f"Retrieved {len(formatted_results)} results for {config_key}"
                    )

                except Exception as e:
                    logger.error(f"Search failed for {config_key}: {e}")
                    all_results[config_key] = {
                        "results": [],
                        "profile": profile,
                        "strategy": strategy,
                        "success": False,
                        "error": str(e),
                    }

        # Pack all results into structured output for scorers
        from .solver_output import pack_solver_output

        # Get Phoenix trace ID if available
        phoenix_trace_id = None
        if hasattr(state, "trace_id"):
            # Only use if it's a string (not a Mock or other object)
            trace_id = getattr(state, "trace_id", None)
            if isinstance(trace_id, str):
                phoenix_trace_id = trace_id

        # Create model output with packed results
        packed_output = pack_solver_output(
            query=query_str,
            search_results=all_results,
            phoenix_trace_id=phoenix_trace_id,
            metadata={"profiles": profiles, "strategies": strategies, "config": config},
        )

        # Create ModelOutput with proper structure
        from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant

        state.output = ModelOutput(
            model="search_eval",
            choices=[
                ChatCompletionChoice(
                    message=ChatMessageAssistant(
                        content=packed_output, source="generate"
                    ),
                    stop_reason="stop",
                )
            ],
        )

        logger.info(
            f"Solver set state.output (length={len(packed_output)}): {packed_output[:100] if packed_output else 'EMPTY'}"
        )

        state.metadata["search_results"] = all_results

        return state

    return solve


def _ground_truth_backend(config: dict[str, Any]):
    """The shared search backend from core's BackendRegistry."""
    from cogniverse_core.registries.backend_registry import BackendRegistry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

    return BackendRegistry.get_instance().get_search_backend(
        config.get("search_backend", "vespa"),
        config_manager=config["config_manager"],
        schema_loader=FilesystemSchemaLoader(Path(config["schemas_dir"])),
    )


@solver
def create_batch_solver(
    trace_ids: list[str] | None = None,
    config: dict[str, Any] | None = None,
    reranker: TraceReranker | None = None,
) -> Solver:
    """
    Solver that loads existing traces from Phoenix and extracts ground truth.

    Args:
        trace_ids: Specific trace IDs to load (None for recent)
        config: Additional configuration including ground_truth_strategy
        reranker: Reorders trace results when ``config["reranking_strategy"]``
            names a strategy (anything but ``"none"``).

    Returns:
        Solver that loads actual traces with ground truth

    Raises:
        ValueError: ``reranking_strategy`` is set without ``reranker``, or
            ``use_backend_for_ground_truth`` is set without ``config_manager``
            and ``schemas_dir``.
    """
    config = config or {}
    reranking_strategy = config.get("reranking_strategy")
    rerank = bool(reranking_strategy) and reranking_strategy != "none"
    if rerank and reranker is None:
        raise ValueError(
            f"reranking_strategy {reranking_strategy!r} requires a reranker "
            "callable: pass reranker= to create_batch_solver / evaluation_task "
            "(the runtime provides "
            "cogniverse_runtime.trace_reranking.apply_reranking_to_traces)"
        )
    if config.get("use_backend_for_ground_truth", False) and (
        config.get("config_manager") is None or not config.get("schemas_dir")
    ):
        raise ValueError(
            "use_backend_for_ground_truth requires 'config_manager' and "
            "'schemas_dir' in the evaluation config"
        )

    async def solve(state, generate):
        """Load and evaluate existing traces with ground truth extraction."""
        from cogniverse_evaluation.providers import get_evaluation_provider

        query = _sample_query(state)

        provider = get_evaluation_provider()

        # Get ground truth strategy
        from .ground_truth import GroundTruthExtractionError, get_ground_truth_strategy

        ground_truth_strategy = get_ground_truth_strategy(config)

        backend = None
        if config.get("use_backend_for_ground_truth", False):
            backend = _ground_truth_backend(config)

        # Get traces
        project = _resolve_project(config)
        if trace_ids:
            logger.info(f"Loading {len(trace_ids)} specific traces")
            # Get spans and filter by trace_ids client-side
            df = await provider.telemetry.traces.get_spans(
                project=project,
                limit=config.get("limit", 1000),
            )
            df = _filter_by_trace_ids(df, trace_ids, project)
        else:
            # Get recent traces
            hours_back = config.get("hours_back", 24)
            limit = config.get("limit", 100)

            logger.info(f"Loading traces from last {hours_back} hours (limit: {limit})")

            start_time = datetime.now(timezone.utc) - timedelta(hours=hours_back)
            df = await provider.telemetry.traces.get_spans(
                project=project,
                start_time=start_time,
                limit=limit,
            )

        if df.empty:
            raise ValueError(
                f"batch evaluation read no spans from project {project!r}; "
                "there is nothing to score"
            )

        # Extract trace data and ground truth
        from cogniverse_evaluation.data.traces import trace_dict_from_span_row

        traces = []
        for _, row in df.iterrows():
            trace_data = trace_dict_from_span_row(row)

            # A failed extraction is recorded on its trace and carries no
            # ground truth or confidence; the other traces still extract.
            try:
                ground_truth_result = await ground_truth_strategy.extract_ground_truth(
                    trace_data, backend
                )
            except GroundTruthExtractionError as e:
                logger.warning(
                    f"Ground truth extraction failed for trace "
                    f"{trace_data.get('trace_id')}: {e}"
                )
                trace_data["ground_truth_error"] = {
                    "error_type": type(e).__name__,
                    "error": str(e),
                }
                traces.append(trace_data)
                continue

            trace_data["ground_truth"] = ground_truth_result["expected_items"]
            trace_data["ground_truth_confidence"] = ground_truth_result["confidence"]
            trace_data["ground_truth_source"] = ground_truth_result["source"]

            traces.append(trace_data)

        logger.info(f"Loaded {len(traces)} traces with ground truth extraction")

        if rerank:
            rerank_cfg = dict(config.get("reranking_config", {}))
            rerank_cfg.setdefault("tenant_id", config.get("tenant_id", ""))
            traces = await reranker(traces, reranking_strategy, rerank_cfg)
            logger.info(f"Applied {reranking_strategy} reranking strategy")

        matched = _traces_for_query(traces, query, project)
        state.metadata["trace_ids"] = [str(trace["trace_id"]) for trace in matched]
        extracted = [t for t in matched if "ground_truth_error" not in t]
        state.metadata["ground_truth_stats"] = {
            "total_traces": len(matched),
            "traces_with_ground_truth": sum(
                1 for t in extracted if t.get("ground_truth")
            ),
            "average_confidence": (
                float(np.mean([t["ground_truth_confidence"] for t in extracted]))
                if extracted
                else None
            ),
            "ground_truth_failures": [
                {"trace_id": str(t["trace_id"]), **t["ground_truth_error"]}
                for t in matched
                if "ground_truth_error" in t
            ],
        }
        if reranking_strategy:
            state.metadata["reranking_strategy"] = reranking_strategy
        state.output = _trace_output(
            query,
            matched,
            {
                "mode": "batch",
                "project": project,
                "ground_truth_stats": state.metadata["ground_truth_stats"],
            },
        )

        return state

    return solve


@solver
def create_live_solver(config: dict[str, Any] | None = None) -> Solver:
    """
    Solver for live/continuous evaluation.

    Args:
        config: Additional configuration

    Returns:
        Solver that monitors live traces
    """
    config = config or {}

    async def solve(state, generate):
        """Monitor and evaluate live traces."""
        from cogniverse_evaluation.data.traces import trace_dict_from_span_row
        from cogniverse_evaluation.providers import get_evaluation_provider

        provider = get_evaluation_provider()

        query = _sample_query(state)
        poll_interval = config.get("poll_interval", 10)
        max_iterations = config.get("max_iterations", 10)
        project = _resolve_project(config)

        logger.info(f"Starting live monitoring (interval: {poll_interval}s)")

        all_traces = []
        last_check = datetime.now(timezone.utc)

        for iteration in range(max_iterations):
            # Get new traces since last check
            df = await provider.telemetry.traces.get_spans(
                project=project,
                start_time=last_check,
                limit=100,
            )

            if not df.empty:
                logger.info(f"Found {len(df)} new traces")

                for _, row in df.iterrows():
                    all_traces.append(trace_dict_from_span_row(row))

            last_check = datetime.now(timezone.utc)

            # Wait before next poll
            if iteration < max_iterations - 1:
                await asyncio.sleep(poll_interval)

        logger.info(f"Live monitoring complete. Collected {len(all_traces)} traces")

        matched = _traces_for_query(all_traces, query, project)
        state.metadata["trace_ids"] = [str(trace["trace_id"]) for trace in matched]
        state.output = _trace_output(
            query,
            matched,
            {"mode": "live", "project": project, "iterations": max_iterations},
        )

        return state

    return solve
