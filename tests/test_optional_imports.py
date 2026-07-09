import importlib
import sys
import unittest


class TestOptionalImports(unittest.TestCase):

    def test_import_timeeval_without_optional_docker_dependency(self):
        for module_name in ["timeeval", "timeeval.adapters"]:
            sys.modules.pop(module_name, None)
        importlib.invalidate_caches()

        module = importlib.import_module("timeeval")

        self.assertTrue(hasattr(module, "Algorithm"))
        self.assertTrue(hasattr(module, "TrainingType"))

    def test_timeeval_module_exposes_docker_timeout_error(self):
        for module_name in ["timeeval", "timeeval.timeeval"]:
            sys.modules.pop(module_name, None)
        importlib.invalidate_caches()

        module = importlib.import_module("timeeval.timeeval")

        self.assertTrue(hasattr(module, "DockerTimeoutError"))

    def test_durations_module_falls_back_without_external_dependency(self):
        sys.modules.pop("durations", None)
        importlib.invalidate_caches()

        module = importlib.import_module("durations")
        duration = module.Duration("12h")

        self.assertEqual(duration.to_seconds(), 43200)

    def test_metrics_module_falls_back_without_portion_dependency(self):
        for module_name in ["timeeval.metrics", "timeeval.metrics.ESA_ADB_metrics"]:
            sys.modules.pop(module_name, None)
        sys.modules.pop("portion", None)
        importlib.invalidate_caches()

        module = importlib.import_module("timeeval.metrics")
        metric_cls = module.ESAScores
        metric = metric_cls()

        self.assertTrue(hasattr(metric, "name"))
        self.assertEqual(metric.score(None, None), {"alarming_precision": 0.0, "EW_precision": 0.0, "EW_recall": 0.0, "EW_F_0.50": 0.0, "AFF_precision": 0.0, "AFF_recall": 0.0, "AFF_F_0.50": 0.0})
