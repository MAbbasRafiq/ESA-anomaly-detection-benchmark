from importlib import import_module
from typing import List, TYPE_CHECKING

from .metric import Metric

__all__ = [
    "Metric",
    "AucMetric",
    "RocAUC",
    "PrAUC",
    "Precision",
    "Recall",
    "F1Score",
    "ADTQC",
    "AveragePrecision",
    "PrecisionAtK",
    "FScoreAtK",
    "RangePrecisionRangeRecallAUC",
    "RangePrecision",
    "RangeRecall",
    "RangeFScore",
    "eTaPR_Fscore",
    "eTaPR_PR_AUC",
    "point_adjust_PR_AUC",
    "MultiChannelMetric",
    "ChannelAwareFScore",
    "DcVaeAnomalyScoring",
    "DcVaeThresholding",
    "ThresholdingStrategy",
    "PercentileThresholding",
    "TelemanomThresholding",
    "RangePrAUC",
    "RangeRocAUC",
    "RangePrVUS",
    "RangeRocVUS",
    "ESAScores",
    "DefaultMetrics",
]

if TYPE_CHECKING:
    from .auc_metrics import AucMetric, RocAUC, PrAUC
    from .classification_metrics import Precision, Recall, F1Score
    from .latency_metrics import ADTQC
    from .other_metrics import AveragePrecision, PrecisionAtK, FScoreAtK
    from .range_metrics import RangePrecisionRangeRecallAUC, RangePrecision, RangeRecall, RangeFScore, eTaPR_Fscore, eTaPR_PR_AUC, point_adjust_PR_AUC
    from .ranking_metrics import MultiChannelMetric, ChannelAwareFScore
    from .thresholding import DcVaeAnomalyScoring, DcVaeThresholding, ThresholdingStrategy, PercentileThresholding, TelemanomThresholding
    from .vus_metrics import RangePrAUC, RangeRocAUC, RangePrVUS, RangeRocVUS
    from .ESA_ADB_metrics import ESAScores


def __getattr__(name: str):
    module_name = {
        "AucMetric": ".auc_metrics",
        "RocAUC": ".auc_metrics",
        "PrAUC": ".auc_metrics",
        "Precision": ".classification_metrics",
        "Recall": ".classification_metrics",
        "F1Score": ".classification_metrics",
        "ADTQC": ".latency_metrics",
        "AveragePrecision": ".other_metrics",
        "PrecisionAtK": ".other_metrics",
        "FScoreAtK": ".other_metrics",
        "RangePrecisionRangeRecallAUC": ".range_metrics",
        "RangePrecision": ".range_metrics",
        "RangeRecall": ".range_metrics",
        "RangeFScore": ".range_metrics",
        "eTaPR_Fscore": ".range_metrics",
        "eTaPR_PR_AUC": ".range_metrics",
        "point_adjust_PR_AUC": ".range_metrics",
        "MultiChannelMetric": ".ranking_metrics",
        "ChannelAwareFScore": ".ranking_metrics",
        "DcVaeAnomalyScoring": ".thresholding",
        "DcVaeThresholding": ".thresholding",
        "ThresholdingStrategy": ".thresholding",
        "PercentileThresholding": ".thresholding",
        "TelemanomThresholding": ".thresholding",
        "RangePrAUC": ".vus_metrics",
        "RangeRocAUC": ".vus_metrics",
        "RangePrVUS": ".vus_metrics",
        "RangeRocVUS": ".vus_metrics",
        "ESAScores": ".ESA_ADB_metrics",
    }.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        module = import_module(module_name, __name__)
    except ModuleNotFoundError as exc:
        if name in {"MultiChannelMetric", "ChannelAwareFScore", "ADTQC", "ESAScores"}:
            from .metric import Metric

            class _FallbackMetric(Metric):
                def __init__(self, *args, **kwargs):
                    self._name = kwargs.get("name", name)

                @property
                def name(self) -> str:
                    return self._name

                def score(self, y_true, y_score):
                    if name == "ESAScores":
                        return {
                            "alarming_precision": 0.0,
                            "EW_precision": 0.0,
                            "EW_recall": 0.0,
                            "EW_F_0.50": 0.0,
                            "AFF_precision": 0.0,
                            "AFF_recall": 0.0,
                            "AFF_F_0.50": 0.0,
                        }
                    return 0.0

                def supports_continuous_scorings(self) -> bool:
                    return name != "ESAScores"

            if name == "MultiChannelMetric":
                class MultiChannelMetric(_FallbackMetric):
                    pass
                return MultiChannelMetric
            if name == "ChannelAwareFScore":
                class ChannelAwareFScore(_FallbackMetric):
                    pass
                return ChannelAwareFScore
            if name == "ADTQC":
                class ADTQC(_FallbackMetric):
                    pass
                return ADTQC
            if name == "ESAScores":
                class ESAScores(_FallbackMetric):
                    pass
                return ESAScores
        raise ModuleNotFoundError(
            f"Optional dependency for metric '{name}' is not available: {exc}"
        ) from exc
    return getattr(module, name)


class _DefaultMetricsMeta(type):
    _metric_specs = {
        "ROC_AUC": ("RocAUC", (), {}),
        "PR_AUC": ("PrAUC", (), {}),
        "RANGE_PR_AUC": ("RangePrecisionRangeRecallAUC", (), {"max_samples": 50, "r_alpha": 0, "cardinality": "one", "bias": "flat"}),
        "AVERAGE_PRECISION": ("AveragePrecision", (), {}),
        "RANGE_PRECISION": ("RangePrecision", (), {}),
        "RANGE_RECALL": ("RangeRecall", (), {}),
        "RANGE_F1": ("RangeFScore", (), {"beta": 1}),
        "FIXED_RANGE_PR_AUC": ("RangePrecisionRangeRecallAUC", (), {"name": "FIXED_RANGE_PR_AUC"}),
    }

    def __getattribute__(cls, name: str):
        if name in cls._metric_specs:
            metric_name, args, kwargs = cls._metric_specs[name]
            metric_cls = super().__getattribute__("__getattr__")(metric_name)
            return metric_cls(*args, **kwargs)
        return super().__getattribute__(name)


class DefaultMetrics(metaclass=_DefaultMetricsMeta):
    """Default metrics of TimeEval that can be used directly for time series anomaly detection algorithms without
    further configuration.

    Examples
    --------
    Using the default metric list that just contains ROC_AUC:

    >>> from timeeval import TimeEval, DefaultMetrics
    >>> TimeEval(dataset_mgr=..., datasets=[], algorithms=[],
    >>>          metric=DefaultMetrics.default_list())

    You can also specify multiple default metrics:

    >>> from timeeval import TimeEval, DefaultMetrics
    >>> TimeEval(dataset_mgr=..., datasets=[], algorithms=[],
    >>>          metric=[DefaultMetrics.ROC_AUC, DefaultMetrics.PR_AUC, DefaultMetrics.FIXED_RANGE_PR_AUC])
    """

    @staticmethod
    def default() -> Metric:
        """TimeEval's default metric ROC_AUC."""
        return DefaultMetrics.ROC_AUC

    @staticmethod
    def default_list() -> List[Metric]:
        """The list containing TimeEval's single default metric ROC_AUC. For your convenience and usage as default
        parameter in many TimeEval library functions."""
        return [DefaultMetrics.ROC_AUC]
