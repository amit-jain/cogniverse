"""
Cogniverse Evaluation

Provider-agnostic evaluation framework for experiments, datasets, and evaluators.
Supports multiple evaluation backends (Phoenix, Langsmith, etc) via provider pattern.
"""

from importlib.metadata import version

from cogniverse_evaluation.providers import (
    EvaluationProvider,
    get_evaluation_provider,
    set_evaluation_provider,
)

__version__ = version("cogniverse-evaluation")

__all__ = [
    "EvaluationProvider",
    "get_evaluation_provider",
    "set_evaluation_provider",
]
