"""
Unit tests for experiment tracker module.
"""

from pathlib import Path
from unittest.mock import Mock, mock_open, patch

import pandas as pd
import pytest

from cogniverse_evaluation.core.experiment_tracker import ExperimentTracker


class TestExperimentTracker:
    """Test experiment tracker functionality."""

    @pytest.fixture
    def mock_dependencies(self):
        """Mock all external dependencies."""
        with patch(
            "cogniverse_evaluation.core.experiment_tracker.get_evaluation_provider"
        ) as mock_provider:
            # Mock provider to avoid actual Phoenix connection
            mock_provider_instance = Mock()
            mock_provider_instance.get_dataset_url.return_value = (
                "http://localhost:6006/datasets/test"
            )
            mock_provider.return_value = mock_provider_instance

            yield {"provider": mock_provider_instance}

    @pytest.fixture
    def tracker(self, mock_dependencies):
        """Create experiment tracker with mocked dependencies."""
        return ExperimentTracker(
            tenant_id="test:unit",
            experiment_project_name="test_project",
            enable_quality_evaluators=True,
            enable_llm_evaluators=False,
        )

    @pytest.mark.unit
    def test_init_default_params(self, mock_dependencies):
        """Test initialization with default parameters."""
        tracker = ExperimentTracker(tenant_id="test:unit")

        assert tracker.experiment_project_name == "experiments"
        assert tracker.enable_quality_evaluators is True
        assert tracker.enable_llm_evaluators is False
        assert tracker.evaluator_name == "visual_judge"
        # llm_model is None by default; required only when enable_llm_evaluators=True
        assert tracker.llm_model is None
        assert tracker.experiments == []
        assert tracker.configurations == []

    @pytest.mark.unit
    def test_init_llm_evaluators_without_model_raises(self, mock_dependencies):
        """LLM evaluators require an explicit model from config."""
        with pytest.raises(ValueError, match="llm_model is required"):
            ExperimentTracker(tenant_id="test:unit", enable_llm_evaluators=True)

    @pytest.mark.unit
    def test_init_custom_params(self, mock_dependencies):
        """Test initialization with custom parameters."""
        output_dir = Path("/tmp/test_output")

        tracker = ExperimentTracker(
            tenant_id="test:unit",
            experiment_project_name="custom_project",
            output_dir=output_dir,
            enable_quality_evaluators=False,
            enable_llm_evaluators=True,
            evaluator_name="custom_evaluator",
            llm_model="gpt-4",
            llm_base_url="http://custom.api",
        )

        assert tracker.experiment_project_name == "custom_project"
        assert tracker.output_dir == output_dir
        assert tracker.enable_quality_evaluators is False
        assert tracker.enable_llm_evaluators is True
        assert tracker.evaluator_name == "custom_evaluator"
        assert tracker.llm_model == "gpt-4"
        assert tracker.llm_base_url == "http://custom.api"

    @pytest.mark.unit
    def test_run_experiment_threads_quality_flag_into_task_config(self, tracker):
        """enable_quality_evaluators must reach evaluation_task's config so the
        Inspect scorer set adds the quality scorer (get_configured_scorers)."""
        captured = {}

        def _capture(*args, **kwargs):
            captured.update(kwargs)
            return Mock()

        eval_log = Mock()
        eval_log.results = Mock()
        eval_log.results.scores = []
        with (
            patch(
                "cogniverse_evaluation.core.experiment_tracker.evaluation_task",
                side_effect=_capture,
            ),
            patch("inspect_ai.eval", return_value=[eval_log]),
        ):
            tracker.run_experiment(
                profile="p",
                strategy="s",
                dataset_name="d",
                description="x",
            )

        assert captured["config"]["evaluation"]["enable_quality_evaluators"] is True

    @pytest.mark.unit
    def test_get_experiment_configurations_default(self, tracker):
        """Test getting experiment configurations with defaults."""
        with patch(
            "cogniverse_core.registries.registry.get_registry"
        ) as mock_get_registry:
            mock_registry = Mock()
            mock_registry.list_profiles.return_value = ["profile1", "profile2"]
            mock_registry.list_ranking_strategies.return_value = [
                "binary_binary",
                "float_float",
                "custom_strategy",
            ]
            mock_get_registry.return_value = mock_registry

            configs = tracker.get_experiment_configurations()

            assert len(configs) == 2
            assert configs[0]["profile"] == "profile1"
            assert configs[1]["profile"] == "profile2"

            # Should filter to common strategies only
            strategies = [strategy for strategy, desc in configs[0]["strategies"]]
            assert "binary_binary" in strategies
            assert "float_float" in strategies
            assert "custom_strategy" not in strategies

    @pytest.mark.unit
    def test_get_experiment_configurations_specific_profiles(self, tracker):
        """Test getting configurations for specific profiles."""
        with patch(
            "cogniverse_core.registries.registry.get_registry"
        ) as mock_get_registry:
            mock_registry = Mock()
            mock_registry.list_ranking_strategies.return_value = [
                "binary_binary",
                "float_float",
            ]
            mock_get_registry.return_value = mock_registry

            configs = tracker.get_experiment_configurations(profiles=["profile1"])

            assert len(configs) == 1
            assert configs[0]["profile"] == "profile1"

    @pytest.mark.unit
    def test_get_experiment_configurations_specific_strategies(self, tracker):
        """Test getting configurations for specific strategies."""
        with patch(
            "cogniverse_core.registries.registry.get_registry"
        ) as mock_get_registry:
            mock_registry = Mock()
            mock_registry.list_profiles.return_value = ["profile1"]
            mock_registry.list_ranking_strategies.return_value = [
                "binary_binary",
                "float_float",
                "phased",
            ]
            mock_get_registry.return_value = mock_registry

            configs = tracker.get_experiment_configurations(
                strategies=["binary_binary"]
            )

            assert len(configs) == 1
            strategies = [strategy for strategy, desc in configs[0]["strategies"]]
            assert strategies == ["binary_binary"]

    @pytest.mark.unit
    def test_get_experiment_configurations_all_strategies(self, tracker):
        """Test getting configurations with all strategies."""
        with patch(
            "cogniverse_core.registries.registry.get_registry"
        ) as mock_get_registry:
            mock_registry = Mock()
            mock_registry.list_profiles.return_value = ["profile1"]
            mock_registry.list_ranking_strategies.return_value = [
                "binary_binary",
                "custom_strategy",
            ]
            mock_get_registry.return_value = mock_registry

            configs = tracker.get_experiment_configurations(all_strategies=True)

            assert len(configs) == 1
            strategies = [strategy for strategy, desc in configs[0]["strategies"]]
            assert "binary_binary" in strategies
            assert "custom_strategy" in strategies

    @pytest.mark.unit
    def test_get_experiment_configurations_registry_error(self, tracker):
        """Test handling registry errors gracefully."""
        with patch(
            "cogniverse_core.registries.registry.get_registry"
        ) as mock_get_registry:
            mock_registry = Mock()
            mock_registry.list_profiles.return_value = ["profile1"]
            mock_registry.list_ranking_strategies.side_effect = Exception(
                "Registry error"
            )
            mock_get_registry.return_value = mock_registry

            configs = tracker.get_experiment_configurations()

            # Should handle error and return empty list
            assert configs == []

    @pytest.mark.unit
    def test_run_experiment_success(self, tracker):
        """run_experiment extracts each scorer's mean from the EvalLog list."""
        mean_metric = Mock()
        mean_metric.value = 0.85
        score = Mock()
        score.name = "result_count_scorer"
        score.metrics = {"mean": mean_metric}
        eval_log = Mock()
        eval_log.results = Mock()
        eval_log.results.scores = [score]
        mock_result = [eval_log]

        with (
            patch("cogniverse_evaluation.core.experiment_tracker.evaluation_task"),
            patch("inspect_ai.eval", return_value=mock_result),
        ):
            result = tracker.run_experiment(
                profile="test_profile",
                strategy="test_strategy",
                dataset_name="test_dataset",
                description="Test Description",
            )

            assert result["status"] == "success"
            assert result["profile"] == "test_profile"
            assert result["strategy"] == "test_strategy"
            assert result["description"] == "Test Description"
            assert result["metrics"] == {"result_count_scorer": 0.85}
            assert "timestamp" in result

    @pytest.mark.unit
    def test_run_experiment_failure(self, tracker):
        """Test experiment execution failure."""
        with (
            patch("cogniverse_evaluation.core.experiment_tracker.evaluation_task"),
            patch("inspect_ai.eval", side_effect=Exception("Evaluation failed")),
        ):
            result = tracker.run_experiment(
                profile="test_profile",
                strategy="test_strategy",
                dataset_name="test_dataset",
                description="Test Description",
            )

            assert result["status"] == "failed"
            assert result["error"] == "Evaluation failed"
            assert result["profile"] == "test_profile"
            assert result["strategy"] == "test_strategy"

    @pytest.mark.unit
    def test_create_or_get_dataset_existing(self, tracker, mock_dependencies):
        """Test getting existing dataset."""
        # Mock provider method
        mock_dependencies[
            "provider"
        ].get_dataset_url.return_value = (
            "http://localhost:6006/datasets/existing_dataset"
        )

        result = tracker.create_or_get_dataset(dataset_name="existing_dataset")

        assert result == "existing_dataset"
        assert tracker.dataset_url == "http://localhost:6006/datasets/existing_dataset"

    @pytest.mark.unit
    def test_create_or_get_dataset_new_from_csv(
        self, tracker, mock_dependencies, tmp_path
    ):
        """Test creating new dataset from CSV."""
        # Create a test CSV file
        csv_path = tmp_path / "test.csv"
        csv_path.write_text("query,expected\ntest query,test result\n")

        mock_dependencies["provider"].create_dataset.return_value = "new_dataset_id"
        mock_dependencies[
            "provider"
        ].get_dataset_url.return_value = "http://localhost:6006/datasets/new_dataset"

        result = tracker.create_or_get_dataset(
            dataset_name="new_dataset", csv_path=str(csv_path), force_new=True
        )

        assert result == "new_dataset"
        mock_dependencies["provider"].create_dataset.assert_called_once()

    @pytest.mark.unit
    def test_create_or_get_dataset_test_dataset(self, tracker, mock_dependencies):
        """Test creating test dataset."""
        mock_dependencies["provider"].create_dataset.return_value = "test_dataset_id"
        mock_dependencies[
            "provider"
        ].get_dataset_url.return_value = "http://localhost:6006/datasets/test"

        result = tracker.create_or_get_dataset()

        # Should generate a timestamp-based name
        assert result.startswith("experiment_")
        mock_dependencies["provider"].create_dataset.assert_called_once()

    @pytest.mark.unit
    def test_run_all_experiments_no_configurations(self, tracker):
        """Test running experiments with no configurations."""
        with pytest.raises(ValueError, match="No configurations set"):
            tracker.run_all_experiments("test_dataset")

    @pytest.mark.unit
    def test_run_all_experiments_success(self, tracker):
        """Test running all experiments successfully."""
        # Set up configurations
        tracker.configurations = [
            {
                "profile": "profile1",
                "strategies": [
                    ("strategy1", "Strategy 1"),
                    ("strategy2", "Strategy 2"),
                ],
            }
        ]

        mock_result = {"status": "success", "metrics": {"mrr": 0.8}}

        with patch.object(tracker, "run_experiment", return_value=mock_result):
            results = tracker.run_all_experiments("test_dataset")

            assert len(results) == 2
            assert all(r["status"] == "success" for r in results)
            assert tracker.experiments == results

    @pytest.mark.unit
    def test_create_visualization_tables_empty(self, tracker):
        """Test creating visualization tables with no experiments."""
        tables = tracker.create_visualization_tables([])

        assert "profile_summary" in tables
        assert "detailed_results" in tables
        assert "strategy_comparison" in tables
        assert len(tables["profile_summary"]) == 0
        assert len(tables["detailed_results"]) == 0

    @pytest.mark.unit
    def test_create_visualization_tables_with_data(self, tracker):
        """Test creating visualization tables with experiment data."""
        experiments = [
            {
                "profile": "profile1",
                "strategy": "strategy1",
                "description": "Test 1",
                "status": "success",
                "experiment_name": "exp1",
                "metrics": {"mrr": 0.85, "diversity": 0.7},
            },
            {
                "profile": "profile1",
                "strategy": "strategy2",
                "description": "Test 2",
                "status": "failed",
                "experiment_name": "exp2",
            },
        ]

        tracker.configurations = [
            {
                "profile": "profile1",
                "strategies": [
                    ("strategy1", "Strategy 1"),
                    ("strategy2", "Strategy 2"),
                ],
            }
        ]

        tables = tracker.create_visualization_tables(experiments)

        # Check profile summary
        profile_summary = tables["profile_summary"]
        assert len(profile_summary) == 1
        assert profile_summary.iloc[0]["Profile"] == "profile1"
        assert profile_summary.iloc[0]["Total"] == 2
        assert profile_summary.iloc[0]["Success"] == 1
        assert profile_summary.iloc[0]["Failed"] == 1

        # Check detailed results
        detailed_results = tables["detailed_results"]
        assert len(detailed_results) == 2
        assert detailed_results.iloc[0]["Status"] == "✅"
        assert detailed_results.iloc[1]["Status"] == "❌"

        # Check strategy comparison
        strategy_comparison = tables["strategy_comparison"]
        assert len(strategy_comparison) == 2
        assert strategy_comparison.iloc[0]["Status"] == "✅ Success"
        assert strategy_comparison.iloc[1]["Status"] == "❌ Failed"

    @pytest.mark.unit
    def test_print_visualization(self, tracker):
        """Test printing visualization output."""
        mock_tables = {
            "profile_summary": pd.DataFrame(
                [
                    {
                        "Profile": "test",
                        "Total": 1,
                        "Success": 1,
                        "Failed": 0,
                        "Success Rate": "100%",
                    }
                ]
            ),
            "detailed_results": pd.DataFrame(
                [{"Profile": "test", "Strategy": "test", "Status": "✅"}]
            ),
            "strategy_comparison": pd.DataFrame(
                [
                    {
                        "Profile": "test",
                        "Strategy": "test",
                        "Description": "Test",
                        "Status": "✅ Success",
                    }
                ]
            ),
        }

        tracker.experiments = [{"status": "success"}]
        tracker.dataset_url = "http://localhost:6006/datasets/test"

        # Should not raise exception
        tracker.print_visualization(mock_tables)

    @pytest.mark.unit
    def test_save_results(self, tracker):
        """Test saving experiment results."""
        experiments = [
            {
                "status": "success",
                "profile": "test",
                "result": Mock(),  # Non-serializable object
            }
        ]

        mock_tables = {
            "strategy_comparison": pd.DataFrame(
                [{"Profile": "test", "Strategy": "test"}]
            )
        }

        tracker.output_dir = Path("/tmp/test")
        tracker.dataset_url = "http://test.com"

        with (
            patch("builtins.open", mock_open()),
            patch("pandas.DataFrame.to_csv") as mock_to_csv,
            patch("json.dump") as mock_json_dump,
        ):
            csv_path, json_path = tracker.save_results(mock_tables, experiments)

            assert csv_path.name.startswith("experiment_summary_")
            assert json_path.name.startswith("experiment_details_")
            mock_to_csv.assert_called_once()
            mock_json_dump.assert_called_once()

    @pytest.mark.unit
    def test_generate_html_report_renders_the_saved_results(
        self, mock_dependencies, tmp_path, monkeypatch
    ):
        """save_results writes the experiment files; generate_html_report
        reads exactly those files back into the report."""
        monkeypatch.chdir(tmp_path)
        tracker = ExperimentTracker(
            tenant_id="test:unit", output_dir=tmp_path / "experiment_results"
        )
        tracker.dataset_url = "http://phoenix:6006/datasets/golden"
        tables = {
            "strategy_comparison": pd.DataFrame(
                [
                    {
                        "Profile": "frame_based_colpali",
                        "Strategy": "binary_binary",
                        "Status": "Success",
                        "Experiment Name": "exp_colpali_binary",
                    }
                ]
            )
        }
        experiments = [
            {
                "status": "success",
                "experiment_name": "exp_colpali_binary",
                "description": "ColPali binary run",
                "profile": "frame_based_colpali",
                "strategy": "binary_binary",
            },
            {"status": "failed", "experiment_name": "exp_broken"},
        ]
        tracker.save_results(tables, experiments)

        report = tracker.generate_html_report()

        assert report.resolve().parent == tmp_path.resolve() / "outputs" / "reports"
        html = report.read_text()
        assert (
            '<div class="stat-value">2</div>\n                <div class="stat-label">Total Experiments</div>'
            in html
        )
        assert '<div class="stat-value">50.0%</div>' in html
        assert "<td>frame_based_colpali</td>" in html
        assert '<td class="experiment-name">exp_colpali_binary</td>' in html
        assert "<h4>ColPali binary run</h4>" in html
        assert (
            'Phoenix URL: <a href="http://phoenix:6006/datasets/golden" '
            'target="_blank">View in Phoenix</a>'
        ) in html

    @pytest.mark.unit
    def test_generate_html_report_failure_raises(
        self, mock_dependencies, tmp_path, monkeypatch
    ):
        """A report that cannot be written raises; it is not returned as None."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "outputs").mkdir()
        (tmp_path / "outputs" / "reports").write_text("not a directory")
        tracker = ExperimentTracker(
            tenant_id="test:unit", output_dir=tmp_path / "experiment_results"
        )

        with pytest.raises(FileExistsError) as info:
            tracker.generate_html_report()

        assert info.value.filename == "outputs/reports"

    @pytest.mark.unit
    def test_main_function_with_args(self, mock_dependencies):
        """Test main function with arguments."""
        from cogniverse_evaluation.core.experiment_tracker import main

        mock_args = Mock()
        mock_args.quality_evaluators = True
        mock_args.llm_evaluators = False
        mock_args.evaluator = "test_evaluator"
        mock_args.llm_model = "test_model"
        mock_args.llm_base_url = "http://test.com"
        mock_args.profiles = ["profile1"]
        mock_args.strategies = ["strategy1"]
        mock_args.all_strategies = False
        mock_args.dataset_name = "test_dataset"
        mock_args.csv_path = None
        mock_args.force_new = False

        with patch(
            "cogniverse_evaluation.core.experiment_tracker.ExperimentTracker"
        ) as mock_tracker_class:
            mock_tracker = Mock()
            mock_tracker_class.return_value = mock_tracker
            mock_tracker.get_experiment_configurations.return_value = []
            mock_tracker.create_or_get_dataset.return_value = "test_dataset"
            mock_tracker.run_all_experiments.return_value = []
            mock_tracker.create_visualization_tables.return_value = {}

            # Should not raise exception
            main(mock_args)

            mock_tracker_class.assert_called_once()
            mock_tracker.get_experiment_configurations.assert_called_once()
            mock_tracker.run_all_experiments.assert_called_once()

    @pytest.mark.unit
    def test_main_requires_parsed_args(self, mock_dependencies):
        """main() takes the parsed argparse namespace — the old optional-args
        form silently built a tracker without the required tenant_id and
        crashed on every __main__ run."""
        import inspect

        from cogniverse_evaluation.core.experiment_tracker import main

        params = inspect.signature(main).parameters
        assert list(params) == ["args"]
        assert params["args"].default is inspect.Parameter.empty


class TestMainEntryPoint:
    @pytest.mark.unit
    def test_main_threads_tenant_into_tracker(self):
        """The __main__ path must pass the required tenant_id through —
        it previously omitted it and crashed with TypeError on every run."""
        import argparse

        from cogniverse_evaluation.core import experiment_tracker as mod

        args = argparse.Namespace(
            tenant_id="acme:exp",
            dataset_name="d",
            csv_path=None,
            profiles=None,
            strategies=None,
            all_strategies=False,
            quality_evaluators=False,
            llm_evaluators=False,
            evaluator="visual_judge",
            llm_model=None,
            llm_base_url=None,
            force_new=False,
        )

        with patch.object(mod, "ExperimentTracker") as tracker_cls:
            tracker = tracker_cls.return_value
            tracker.create_or_get_dataset.return_value = "d"
            tracker.run_all_experiments.return_value = []
            tracker.create_visualization_tables.return_value = {}

            mod.main(args)

        assert tracker_cls.call_args.kwargs["tenant_id"] == "acme:exp"
