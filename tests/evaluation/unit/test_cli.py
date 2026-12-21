"""
Unit tests for CLI commands.
"""

import json
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from click.testing import CliRunner
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec
from inspect_ai.scorer import Score


def _eval_sample(sample_id, query, target, scores, trace_ids=()):
    return EvalSample(
        id=sample_id,
        epoch=1,
        input=query,
        target=list(target),
        metadata={"trace_ids": list(trace_ids)},
        scores={
            name: Score(value=value, explanation=f"{name} explanation")
            for name, value in scores.items()
        },
    )


def _inspect_log(*, status="success", samples=None):
    return EvalLog(
        status=status,
        eval=EvalSpec(
            created="2026-09-15T00:00:00Z",
            task="offline_scoring",
            eval_id="eval-1",
            run_id="run-1",
            dataset=EvalDataset(samples=1),
            model="mockllm/model",
            config=EvalConfig(),
        ),
        samples=samples
        if samples is not None
        else [
            EvalSample(
                id=1,
                epoch=1,
                input="alpha",
                target=["video-a"],
                scores={"relevance_scorer": Score(value=1.0)},
            )
        ],
    )


# Import CLI functions directly to avoid import issues
try:
    from cogniverse_evaluation.cli import (
        cli,
        create_dataset,
        evaluate,
        list_traces,
        test,
    )
except ImportError:
    # Mock imports if they fail
    cli = None
    evaluate = None
    create_dataset = None
    list_traces = None
    test = None


class TestCLI:
    """Test CLI commands."""

    @pytest.fixture
    def runner(self):
        """Create CLI test runner."""
        return CliRunner()

    @pytest.mark.unit
    @pytest.mark.parametrize("status", ["error", "cancelled", "started"])
    @pytest.mark.parametrize("command", ["evaluate", "test"])
    def test_inspect_terminal_status_controls_cli_exit(
        self,
        runner,
        mock_task,
        mock_inspect_eval,
        mock_dataset_manager,
        status,
        command,
    ):
        mock_inspect_eval.return_value = [_inspect_log(status=status)]
        arguments = (
            [
                "evaluate",
                "--mode",
                "batch",
                "--dataset",
                "test_dataset",
                "--tenant-id",
                "a:a",
            ]
            if command == "evaluate"
            else ["test"]
        )
        result = runner.invoke(cli, arguments)
        assert result.exit_code == 1
        assert f"Inspect evaluation eval-1: status={status}" in result.output
        assert "✓ Evaluation complete" not in result.output
        assert "✓ All tests complete" not in result.output

    @pytest.fixture
    def mock_task(self):
        """Mock evaluation task."""
        with patch("cogniverse_evaluation.cli.evaluation_task") as mock:
            # Create a mock task object
            task = Mock()
            task.name = "test_task"
            mock.return_value = task
            yield mock

    @pytest.fixture
    def mock_inspect_eval(self):
        """Stand in for inspect_ai.eval with its real EvalLogs contract."""
        with patch("cogniverse_evaluation.cli.inspect_eval") as mock:
            mock.return_value = [_inspect_log(samples=[])]
            yield mock

    @pytest.fixture
    def mock_dataset_manager_cls(self):
        """Mock DatasetManager class (to assert construction kwargs)."""
        with patch("cogniverse_evaluation.cli.DatasetManager") as mock_cls:
            manager = Mock()
            manager.create_from_csv.return_value = "dataset_123"
            manager.create_from_queries.return_value = "dataset_456"
            manager.create_test_dataset.return_value = "test_dataset_789"
            mock_cls.return_value = manager
            yield mock_cls

    @pytest.fixture
    def mock_dataset_manager(self, mock_dataset_manager_cls):
        """Mock DatasetManager instance."""
        return mock_dataset_manager_cls.return_value

    @pytest.fixture
    def mock_trace_manager(self):
        """Mock TraceManager."""
        with patch("cogniverse_evaluation.cli.TraceManager") as mock_cls:
            manager = Mock()
            manager.get_recent_traces.return_value = pd.DataFrame()
            manager.extract_trace_data.return_value = []
            mock_cls.return_value = manager
            yield manager

    @pytest.mark.unit
    def test_cli_verbose_flag(self):
        """--verbose sets the root logger to DEBUG. Invoked with --help the
        group callback short-circuits and never runs, so test the callback
        directly against its real effect."""
        import logging

        root = logging.getLogger()
        original = root.level
        try:
            root.setLevel(logging.WARNING)
            cli.callback(verbose=True)
            assert root.level == logging.DEBUG
        finally:
            root.setLevel(original)

    @pytest.mark.unit
    def test_evaluate_experiment_mode(self, runner, mock_task, mock_inspect_eval):
        """Test evaluate command in experiment mode."""
        result = runner.invoke(
            evaluate,
            [
                "--mode",
                "experiment",
                "--dataset",
                "test_dataset",
                "-p",
                "frame_based_colpali",
                "-s",
                "binary_binary",
            ],
        )

        assert result.exit_code == 0
        assert "Starting experiment evaluation" in result.output

        # Verify task was created with correct parameters
        mock_task.assert_called_once()
        call_kwargs = mock_task.call_args[1]
        assert call_kwargs["mode"] == "experiment"
        assert call_kwargs["dataset_name"] == "test_dataset"
        assert call_kwargs["profiles"] == ["frame_based_colpali"]
        assert call_kwargs["strategies"] == ["binary_binary"]

        # Verify evaluation was run
        mock_inspect_eval.assert_called_once()

    @pytest.mark.unit
    def test_evaluate_experiment_mode_missing_params(self, runner):
        """Test evaluate command with missing required parameters."""
        result = runner.invoke(
            evaluate, ["--mode", "experiment", "--dataset", "test_dataset"]
        )

        assert result.exit_code != 0
        assert "profiles and --strategies required" in result.output

    @pytest.mark.unit
    def test_evaluate_batch_mode(self, runner, mock_task, mock_inspect_eval):
        """Test evaluate command in batch mode."""
        result = runner.invoke(
            evaluate,
            [
                "--mode",
                "batch",
                "--dataset",
                "test_dataset",
                "--tenant-id",
                "acme:acme",
                "-t",
                "trace1",
                "-t",
                "trace2",
            ],
        )

        assert result.exit_code == 0
        assert "Starting batch evaluation" in result.output

        mock_task.assert_called_once()
        call_kwargs = mock_task.call_args[1]
        assert call_kwargs["mode"] == "batch"
        assert call_kwargs["trace_ids"] == ["trace1", "trace2"]
        assert call_kwargs["config"]["tenant_id"] == "acme:acme"

    @pytest.mark.unit
    def test_evaluate_batch_mode_no_traces(self, runner, mock_task, mock_inspect_eval):
        """Test evaluate command in batch mode without trace IDs."""
        result = runner.invoke(
            evaluate,
            ["--mode", "batch", "--dataset", "test_dataset", "--tenant-id", "a:a"],
        )

        assert result.exit_code == 0
        assert "Warning: No trace IDs provided" in result.output

    @pytest.mark.unit
    def test_evaluate_batch_mode_requires_tenant_or_project(self, runner, mock_task):
        """batch/live without a tenant or project is a usage error — the
        solver would otherwise have no span project to read."""
        for mode in ("batch", "live"):
            result = runner.invoke(evaluate, ["--mode", mode, "--dataset", "d"])
            assert result.exit_code != 0
            assert "--tenant-id" in result.output
        mock_task.assert_not_called()

    @pytest.mark.unit
    def test_evaluate_with_config_json(self, runner, mock_task, mock_inspect_eval):
        """Test evaluate command with JSON config file. The config file's
        tenant_id satisfies the batch/live project requirement without the
        --tenant-id flag."""
        config_data = {"test": "config", "value": 123, "tenant_id": "acme:acme"}

        with runner.isolated_filesystem():
            # Create config file
            with open("config.json", "w") as f:
                json.dump(config_data, f)

            result = runner.invoke(
                evaluate,
                [
                    "--mode",
                    "live",
                    "--dataset",
                    "test_dataset",
                    "--config",
                    "config.json",
                ],
            )

            assert result.exit_code == 0

            # Verify config was passed to task
            mock_task.assert_called_once()
            call_kwargs = mock_task.call_args[1]
            assert call_kwargs["config"] == config_data

    @pytest.mark.unit
    def test_evaluate_with_config_yaml(self, runner, mock_task, mock_inspect_eval):
        """Test evaluate command with YAML config file."""
        import tempfile

        import yaml

        config_data = {
            "top_k": 20,
            "use_ragas": True,
            "metrics": ["relevance", "diversity"],
        }

        # Create temporary YAML file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_file = f.name

        try:
            with patch("yaml.safe_load", return_value=config_data):
                result = runner.invoke(
                    evaluate,
                    [
                        "--mode",
                        "experiment",
                        "--dataset",
                        "test_dataset",
                        "-p",
                        "profile1",
                        "-s",
                        "strategy1",
                        "--config",
                        config_file,
                    ],
                )

                assert result.exit_code == 0

                # Verify config was passed to task
                mock_task.assert_called_once()
                call_kwargs = mock_task.call_args[1]
                assert call_kwargs["config"] == config_data
        finally:
            import os

            if os.path.exists(config_file):
                os.unlink(config_file)

    @pytest.mark.unit
    def test_evaluate_with_results(self, runner, mock_task, mock_inspect_eval):
        """Test evaluate command with actual results."""
        mock_inspect_eval.return_value = [
            _inspect_log(
                samples=[
                    _eval_sample(1, "test query 1", ["video-a"], {"mrr": 0.8}),
                    _eval_sample(2, "test query 2", ["video-b"], {"recall": 0.3}),
                ]
            )
        ]

        result = runner.invoke(
            evaluate,
            ["--mode", "live", "--dataset", "test_dataset", "--tenant-id", "a:a"],
        )

        assert result.exit_code == 0
        assert "EVALUATION RESULTS" in result.output
        assert "Sample 1:\n  Query: test query 1\n  ✓ mrr: 0.800" in result.output
        assert "Sample 2:\n  Query: test query 2\n  ✗ recall: 0.300" in result.output

    @pytest.mark.unit
    def test_evaluate_save_output(self, runner, mock_task, mock_inspect_eval):
        """Test evaluate command with output file."""
        mock_inspect_eval.return_value = [
            _inspect_log(
                samples=[
                    _eval_sample(
                        1, "test", ["video-a"], {"test_score": 0.9}, ["trace-1"]
                    )
                ]
            )
        ]

        with runner.isolated_filesystem():
            result = runner.invoke(
                evaluate,
                [
                    "--mode",
                    "live",
                    "--dataset",
                    "test_dataset",
                    "--tenant-id",
                    "a:a",
                    "--output",
                    "results.json",
                ],
            )

            assert result.exit_code == 0
            assert "Results saved to results.json" in result.output

            # Verify output file was created
            with open("results.json") as f:
                output_data = json.load(f)
                assert output_data["mode"] == "live"
                assert output_data["dataset"] == "test_dataset"
                assert output_data["results"] == [
                    {
                        "eval_id": "eval-1",
                        "sample_id": 1,
                        "epoch": 1,
                        "input": "test",
                        "target": ["video-a"],
                        "trace_ids": ["trace-1"],
                        "scores": {
                            "test_score": {
                                "value": 0.9,
                                "explanation": "test_score explanation",
                            }
                        },
                    }
                ]

    @pytest.mark.unit
    def test_evaluate_exception_handling(self, runner, mock_task):
        """Test evaluate command error handling."""
        mock_task.side_effect = Exception("Task creation failed")

        result = runner.invoke(
            evaluate,
            ["--mode", "live", "--dataset", "test_dataset", "--tenant-id", "a:a"],
        )

        assert result.exit_code == 1
        assert "Evaluation failed: Task creation failed" in result.output

    @pytest.mark.unit
    def test_create_dataset_from_csv(
        self, runner, mock_dataset_manager, mock_dataset_manager_cls
    ):
        """Test create-dataset command with CSV."""
        with runner.isolated_filesystem():
            # Create CSV file
            with open("queries.csv", "w") as f:
                f.write("query,expected_videos\n")
                f.write("test query,video1,video2\n")

            result = runner.invoke(
                create_dataset,
                [
                    "--name",
                    "my_dataset",
                    "--tenant-id",
                    "acme:cli",
                    "--csv",
                    "queries.csv",
                    "--description",
                    "Test dataset",
                ],
            )

            assert result.exit_code == 0
            assert "Dataset 'my_dataset' created with ID: dataset_123" in result.output

            mock_dataset_manager_cls.assert_called_once_with(tenant_id="acme:cli")
            mock_dataset_manager.create_from_csv.assert_called_once_with(
                csv_path="queries.csv",
                dataset_name="my_dataset",
                description="Test dataset",
            )

    @pytest.mark.unit
    def test_create_dataset_from_json(self, runner, mock_dataset_manager):
        """Test create-dataset command with JSON."""
        queries = [{"query": "test", "expected_items": ["item1"]}]

        with runner.isolated_filesystem():
            # Create JSON file
            with open("queries.json", "w") as f:
                json.dump(queries, f)

            result = runner.invoke(
                create_dataset,
                [
                    "--name",
                    "my_dataset",
                    "--tenant-id",
                    "acme:cli",
                    "--queries-json",
                    "queries.json",
                ],
            )

            assert result.exit_code == 0
            assert "Dataset 'my_dataset' created with ID: dataset_456" in result.output

            mock_dataset_manager.create_from_queries.assert_called_once_with(
                queries=queries, dataset_name="my_dataset", description=None
            )

    @pytest.mark.unit
    def test_create_dataset_no_input(self, runner):
        """Test create-dataset command without input file."""
        result = runner.invoke(
            create_dataset, ["--name", "my_dataset", "--tenant-id", "acme:cli"]
        )

        assert result.exit_code != 0
        assert "Either --csv or --queries-json must be provided" in result.output

    @pytest.mark.unit
    def test_create_dataset_exception(self, runner, mock_dataset_manager):
        """Test create-dataset command error handling."""
        mock_dataset_manager.create_from_csv.side_effect = Exception("Failed to create")

        with runner.isolated_filesystem():
            with open("queries.csv", "w") as f:
                f.write("query\ntest\n")

            result = runner.invoke(
                create_dataset,
                [
                    "--name",
                    "my_dataset",
                    "--tenant-id",
                    "acme:cli",
                    "--csv",
                    "queries.csv",
                ],
            )

            assert result.exit_code == 1
            assert "Failed to create dataset: Failed to create" in result.output

    @pytest.mark.unit
    def test_list_traces_empty(self, runner, mock_trace_manager):
        """Test list-traces command with no traces."""
        mock_trace_manager.get_recent_traces.return_value = pd.DataFrame()

        result = runner.invoke(
            list_traces, ["--tenant-id", "acme:acme", "--hours", "2", "--limit", "50"]
        )

        assert result.exit_code == 0
        assert "No traces found" in result.output

    @pytest.mark.unit
    def test_list_traces_with_data(self, runner, mock_trace_manager):
        """Test list-traces command with traces."""
        # Create mock traces
        traces = [
            {
                "trace_id": "trace123456789",
                "query": "test query for searching videos",
                "profile": "frame_based",
                "strategy": "binary",
                "results": [1, 2, 3],
                "duration_ms": 150,
            },
            {
                "trace_id": "trace987654321",
                "query": "another test query",
                "profile": "global",
                "strategy": "float",
                "results": [4, 5],
                "duration_ms": 200,
            },
        ]

        mock_trace_manager.get_recent_traces.return_value = pd.DataFrame(traces)
        mock_trace_manager.extract_trace_data.return_value = traces

        result = runner.invoke(
            list_traces, ["--tenant-id", "acme:acme", "--hours", "1", "--limit", "100"]
        )

        assert result.exit_code == 0
        assert "Found 2 traces:" in result.output
        assert "ID: trace123" in result.output
        assert "Query: test query for searching videos" in result.output
        assert "Profile: frame_based, Strategy: binary" in result.output
        assert "Results: 3, Duration: 150ms" in result.output

    @pytest.mark.unit
    def test_list_traces_many_results(self, runner, mock_trace_manager):
        """Test list-traces command with many traces."""
        # Create 15 mock traces
        traces = []
        for i in range(15):
            traces.append(
                {
                    "trace_id": f"trace{i:010d}",
                    "query": f"query {i}",
                    "profile": "test",
                    "strategy": "test",
                    "results": [],
                    "duration_ms": 100,
                }
            )

        mock_trace_manager.get_recent_traces.return_value = pd.DataFrame(traces)
        mock_trace_manager.extract_trace_data.return_value = traces

        result = runner.invoke(list_traces, ["--tenant-id", "acme:acme"])

        assert result.exit_code == 0
        assert "Found 15 traces:" in result.output
        assert "... and 5 more traces" in result.output

    @pytest.mark.unit
    def test_list_traces_exception(self, runner, mock_trace_manager):
        """Test list-traces command error handling."""
        mock_trace_manager.get_recent_traces.side_effect = Exception(
            "Connection failed"
        )

        result = runner.invoke(list_traces, ["--tenant-id", "acme:acme"])

        assert result.exit_code == 1
        assert "Failed to fetch traces: Connection failed" in result.output

    @pytest.mark.unit
    def test_test_command(
        self,
        runner,
        mock_dataset_manager,
        mock_dataset_manager_cls,
        mock_task,
        mock_inspect_eval,
    ):
        """Test the test command."""
        result = runner.invoke(test, [])

        assert result.exit_code == 0
        assert "Running test evaluation..." in result.output
        assert "Created test dataset:" in result.output
        assert "Testing experiment mode..." in result.output
        assert "Experiment mode test passed" in result.output
        assert "All tests complete" in result.output

        # DatasetManager.__init__ requires tenant_id; a bare DatasetManager()
        # call raises TypeError against the real class (masked here if the
        # constructor call itself isn't asserted, since the mocked class
        # accepts any arguments).
        from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

        mock_dataset_manager_cls.assert_called_once_with(tenant_id=SYSTEM_TENANT_ID)

        # Verify test dataset was created
        mock_dataset_manager.create_test_dataset.assert_called_once()

        # Verify task was created against the name create_test_dataset
        # RETURNED — not a name re-derived from a second clock read (which
        # pointed at a dataset that was never created).
        mock_task.assert_called_once()
        call_kwargs = mock_task.call_args[1]
        assert call_kwargs["mode"] == "experiment"
        assert call_kwargs["dataset_name"] == "test_dataset_789"
        assert call_kwargs["profiles"] == ["video_embeddinggemma2_sv_chunk_30s"]
        assert call_kwargs["strategies"] == ["binary_binary"]
        assert "Created test dataset: test_dataset_789" in result.output

    @pytest.mark.unit
    def test_test_command_failure(self, runner, mock_dataset_manager):
        """Test the test command when it fails."""
        mock_dataset_manager.create_test_dataset.side_effect = Exception("Test failed")

        result = runner.invoke(test, [])

        assert result.exit_code == 1
        assert "Test failed: Test failed" in result.output

    @pytest.mark.unit
    def test_test_command_binds_real_dataset_manager_signature(self):
        """Bind the CLI's actual constructor call against the REAL
        DatasetManager class (not a mock). ``DatasetManager()`` with zero
        args raised TypeError since tenant_id has no default — a bug the
        mocked test_test_command could never surface because the mocked
        class accepts any arguments."""
        import inspect

        from cogniverse_evaluation.data import DatasetManager
        from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

        sig = inspect.signature(DatasetManager.__init__)
        sig.bind(None, tenant_id=SYSTEM_TENANT_ID)

    @pytest.mark.unit
    def test_main_entry_point(self):
        """Test main entry point."""
        with patch("cogniverse_evaluation.cli.cli") as mock_cli:
            from cogniverse_evaluation.cli import main

            main()
            mock_cli.assert_called_once()
