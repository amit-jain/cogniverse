#!/usr/bin/env python3
"""
Unified CLI for evaluation framework.
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import click

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from inspect_ai import eval as inspect_eval

from cogniverse_evaluation.core import evaluation_task
from cogniverse_evaluation.data import DatasetManager, TraceManager
from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_foundation.telemetry.manager import configure_telemetry_endpoints

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def cli(verbose):
    """Cogniverse Evaluation Framework CLI."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    # The deployment names its Phoenix through these variables; every
    # provider this process builds reads them from the telemetry manager.
    configure_telemetry_endpoints(
        otlp_endpoint=os.environ.get("TELEMETRY_OTLP_ENDPOINT"),
        http_endpoint=os.environ.get("TELEMETRY_HTTP_ENDPOINT"),
    )


def _require_successful(results) -> list:
    """Every Inspect log must have reached terminal success.

    ``inspect_ai.eval`` returns ``EvalLogs`` (a ``list[EvalLog]``); a failed
    run is an ordinary returned log with a non-success ``status``, not a raised
    exception, so the status is the only signal an operator gets.
    """
    logs = list(results)
    failures = []
    for log in logs:
        if log.status == "success":
            continue
        detail = f"Inspect evaluation {log.eval.eval_id}: status={log.status}"
        if log.error is not None:
            detail += f" ({log.error.message})"
        failures.append(detail)
    if failures:
        raise RuntimeError("; ".join(failures))
    return logs


def _sample_rows(logs) -> list:
    """One exported row per scored sample, carrying its own identity."""
    rows = []
    for log in logs:
        for sample in log.samples or []:
            rows.append(
                {
                    "eval_id": log.eval.eval_id,
                    "sample_id": sample.id,
                    "epoch": sample.epoch,
                    "input": sample.input,
                    "target": sample.target,
                    "trace_ids": list((sample.metadata or {}).get("trace_ids", [])),
                    "scores": {
                        name: {
                            "value": score.value,
                            "explanation": score.explanation,
                        }
                        for name, score in (sample.scores or {}).items()
                    },
                }
            )
    return rows


@cli.command()
@click.option(
    "--mode",
    type=click.Choice(["experiment", "batch", "live"]),
    required=True,
    help="Evaluation mode",
)
@click.option("--dataset", required=True, help="Phoenix dataset name")
@click.option(
    "--profiles",
    "-p",
    multiple=True,
    help="Video processing profiles (for experiment mode)",
)
@click.option(
    "--strategies", "-s", multiple=True, help="Ranking strategies (for experiment mode)"
)
@click.option(
    "--trace-ids", "-t", multiple=True, help="Specific trace IDs (for batch mode)"
)
@click.option(
    "--tenant-id",
    help="Tenant whose span project to read (required for batch/live modes "
    "unless the config file sets project_name or tenant_id)",
)
@click.option("--config", type=click.Path(exists=True), help="Configuration file path")
@click.option("--output", "-o", type=click.Path(), help="Output file for results")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def evaluate(
    mode, dataset, profiles, strategies, trace_ids, tenant_id, config, output, verbose
):
    """
    Run evaluation in specified mode.

    Examples:
        # Run new experiment
        cogniverse-eval evaluate --mode experiment --dataset test_dataset \\
            -p video_embeddinggemma2_sv_chunk_30s -s binary_binary

        # Evaluate existing traces
        cogniverse-eval evaluate --mode batch --dataset test_dataset \\
            --tenant-id acme:acme -t trace_id_1 -t trace_id_2

        # Live evaluation
        cogniverse-eval evaluate --mode live --dataset test_dataset \\
            --tenant-id acme:acme
    """
    # Validate mode-specific requirements
    if mode == "experiment":
        if not profiles or not strategies:
            raise click.UsageError(
                "--profiles and --strategies required for experiment mode"
            )

    if mode == "batch" and not trace_ids:
        click.echo("Warning: No trace IDs provided, will evaluate recent traces")

    # Load configuration if provided
    eval_config = {}
    if config:
        with open(config) as f:
            if config.endswith(".json"):
                eval_config = json.load(f)
            else:
                import yaml

                eval_config = yaml.safe_load(f)

    if tenant_id:
        eval_config["tenant_id"] = tenant_id

    # batch/live read spans from the tenant's project; fail here rather than
    # inside the solver so the requirement surfaces as a usage error.
    if mode in ("batch", "live") and not (
        eval_config.get("tenant_id") or eval_config.get("project_name")
    ):
        raise click.UsageError(
            "--tenant-id (or project_name/tenant_id in --config) is required "
            "for batch/live modes to resolve the span project"
        )

    click.echo(f"Starting {mode} evaluation with dataset '{dataset}'")

    try:
        # Create evaluation task
        task = evaluation_task(
            mode=mode,
            dataset_name=dataset,
            profiles=list(profiles) if profiles else None,
            strategies=list(strategies) if strategies else None,
            trace_ids=list(trace_ids) if trace_ids else None,
            config=eval_config,
        )

        # Run evaluation
        click.echo("Running evaluation...")
        rows = _sample_rows(_require_successful(inspect_eval(task)))

        # Process results
        click.echo("\n" + "=" * 60)
        click.echo("EVALUATION RESULTS")
        click.echo("=" * 60)

        for i, row in enumerate(rows):
            click.echo(f"\nSample {i + 1}:")
            click.echo(f"  Query: {str(row['input'])[:50]}")
            for scorer_name, score in row["scores"].items():
                value = score["value"]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    status = "✓" if value > 0.5 else "✗"
                    click.echo(f"  {status} {scorer_name}: {value:.3f}")
                else:
                    click.echo(f"  - {scorer_name}: N/A")

        # Save results if output specified
        if output:
            output_data = {
                "mode": mode,
                "dataset": dataset,
                "timestamp": datetime.now().isoformat(),
                "results": rows,
            }

            with open(output, "w") as f:
                json.dump(output_data, f, indent=2)

            click.echo(f"\nResults saved to {output}")

        click.echo("\n✓ Evaluation complete")

    except Exception as e:
        click.echo(f"✗ Evaluation failed: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@cli.command()
@click.option("--name", required=True, help="Dataset name")
@click.option("--tenant-id", required=True, help="Tenant whose dataset store to use")
@click.option("--csv", type=click.Path(exists=True), help="CSV file with queries")
@click.option(
    "--queries-json", type=click.Path(exists=True), help="JSON file with queries"
)
@click.option("--description", help="Dataset description")
def create_dataset(name, tenant_id, csv, queries_json, description):
    """
    Create a new dataset in Phoenix.

    Examples:
        # From CSV
        cogniverse-eval create-dataset --name my_dataset --tenant-id acme:acme --csv queries.csv

        # From JSON
        cogniverse-eval create-dataset --name my_dataset --tenant-id acme:acme --queries-json queries.json
    """
    if not csv and not queries_json:
        raise click.UsageError("Either --csv or --queries-json must be provided")

    dataset_manager = DatasetManager(tenant_id=tenant_id)

    try:
        if csv:
            click.echo(f"Creating dataset from CSV: {csv}")
            dataset_id = dataset_manager.create_from_csv(
                csv_path=csv, dataset_name=name, description=description
            )
        else:
            click.echo(f"Creating dataset from JSON: {queries_json}")
            with open(queries_json) as f:
                queries = json.load(f)
            dataset_id = dataset_manager.create_from_queries(
                queries=queries, dataset_name=name, description=description
            )

        click.echo(f"✓ Dataset '{name}' created with ID: {dataset_id}")

    except Exception as e:
        click.echo(f"✗ Failed to create dataset: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--tenant-id", required=True, help="Tenant whose span project to read")
@click.option("--hours", type=int, default=1, help="Hours to look back")
@click.option("--limit", type=int, default=100, help="Maximum number of traces")
def list_traces(tenant_id, hours, limit):
    """
    List recent traces from Phoenix.

    Example:
        cogniverse-eval list-traces --tenant-id acme:acme --hours 2 --limit 50
    """
    trace_manager = TraceManager(tenant_id=tenant_id)

    try:
        click.echo(f"Fetching traces from last {hours} hours...")
        df = trace_manager.get_recent_traces(hours_back=hours, limit=limit)

        if df.empty:
            click.echo("No traces found")
            return

        traces = trace_manager.extract_trace_data(df)

        click.echo(f"\nFound {len(traces)} traces:")
        click.echo("-" * 80)

        for trace in traces[:10]:  # Show first 10
            trace_id = trace["trace_id"] or ""
            duration_ms = trace["duration_ms"]
            duration = f"{duration_ms:.0f}ms" if duration_ms is not None else "n/a"
            click.echo(f"ID: {trace_id[:8]}...")
            click.echo(f"  Query: {str(trace['query'])[:50]}...")
            click.echo(f"  Profile: {trace['profile']}, Strategy: {trace['strategy']}")
            click.echo(
                f"  Results: {len(trace.get('results', []))}, Duration: {duration}"
            )
            click.echo("-" * 80)

        if len(traces) > 10:
            click.echo(f"... and {len(traces) - 10} more traces")

    except Exception as e:
        click.echo(f"✗ Failed to fetch traces: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option(
    "--tenant-id",
    default=SYSTEM_TENANT_ID,
    help="Tenant whose dataset store to use (default: system tenant)",
)
def test(tenant_id):
    """
    Run a quick test evaluation.
    """
    click.echo("Running test evaluation...")

    try:
        # Constructed inside the try so a configuration error (e.g.
        # BACKEND_URL unset) reports through the clean failure path below
        # instead of a raw traceback.
        dataset_manager = DatasetManager(tenant_id=tenant_id)

        # Use the name create_test_dataset actually wrote — re-deriving it from
        # a second (naive, local) clock read pointed at a dataset that was
        # never created.
        dataset_name = dataset_manager.create_test_dataset()

        click.echo(f"Created test dataset: {dataset_name}")

        # Run experiment mode test
        click.echo("\nTesting experiment mode...")
        task = evaluation_task(
            mode="experiment",
            dataset_name=dataset_name,
            profiles=["video_embeddinggemma2_sv_chunk_30s"],
            strategies=["binary_binary"],
            config={"use_custom": True},
        )

        logs = _require_successful(inspect_eval(task))
        click.echo(f"✓ Experiment mode test passed ({len(logs)} log(s))")

        click.echo("\n✓ All tests complete")

    except Exception as e:
        click.echo(f"✗ Test failed: {e}", err=True)
        import traceback

        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
