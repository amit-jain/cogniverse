#!/usr/bin/env python3
"""
Generate integrated HTML report combining quantitative test results and evaluation experiments
"""

import argparse

from cogniverse_evaluation.core.integrated_report import generate_integrated_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate integrated evaluation report"
    )
    parser.add_argument("--test-results", help="Path to quantitative test results JSON")
    parser.add_argument(
        "--experiments-dir", help="Path to experiments results directory"
    )
    parser.add_argument("--output", help="Output HTML file path")

    args = parser.parse_args()

    generate_integrated_report(
        test_results_file=args.test_results,
        experiment_results_dir=args.experiments_dir,
        output_file=args.output,
    )
