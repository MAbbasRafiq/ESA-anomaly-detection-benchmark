"""
An Evaluation Tool for Anomaly Detection Algorithms on Time Series Data.

**How to use the documentation:**

Documentation is available in two forms: docstrings provided with the code, and a loose standing reference guide,
available on `timeeval.readthedocs.io <https://timeeval.readthedocs.io>`_.

Code snippets in the docstring examples are indicated by three greater-than signs::

  >>> x = 42
  >>> x = x + 1

Use the built-in ``help`` function to view a function's or class' docstring::

  >>> from timeeval import TimeEval
  >>> help(TimeEval)
  ... # doctest: +SKIP
"""

from ._version import __version__
from .algorithm import Algorithm
from .data_types import AlgorithmParameter, TrainingType, InputDimensionality
from .resource_constraints import ResourceConstraints

__all__ = [
    "__version__",
    "Algorithm",
    "AlgorithmParameter",
    "TrainingType",
    "InputDimensionality",
    "Datasets",
    "DatasetManager",
    "MultiDatasetManager",
    "MultiChannelMetric",
    "Metric",
    "DefaultMetrics",
    "RemoteConfiguration",
    "ResourceConstraints",
    "TimeEval",
    "Status",
]


def __getattr__(name: str):
    if name in {"Datasets", "DatasetManager", "MultiDatasetManager"}:
        from .datasets import Datasets, DatasetManager, MultiDatasetManager
        return {
            "Datasets": Datasets,
            "DatasetManager": DatasetManager,
            "MultiDatasetManager": MultiDatasetManager,
        }[name]
    if name in {"MultiChannelMetric", "Metric", "DefaultMetrics"}:
        from .metrics import MultiChannelMetric, Metric, DefaultMetrics
        return {
            "MultiChannelMetric": MultiChannelMetric,
            "Metric": Metric,
            "DefaultMetrics": DefaultMetrics,
        }[name]
    if name == "RemoteConfiguration":
        from .remote_configuration import RemoteConfiguration
        return RemoteConfiguration
    if name in {"TimeEval", "Status"}:
        from .timeeval import TimeEval, Status
        return {"TimeEval": TimeEval, "Status": Status}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
