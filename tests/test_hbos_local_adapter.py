import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from timeeval.adapters import FunctionAdapter
from timeeval_experiments.algorithms import hbos


class TestHbosLocalAdapter:
    def test_hbos_uses_local_function_adapter(self):
        algorithm = hbos()

        assert isinstance(algorithm.main, FunctionAdapter)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            train_path = tmp_path / "train.csv"
            test_path = tmp_path / "test.csv"

            train_df = pd.DataFrame(
                {
                    "timestamp": pd.date_range("2020-01-01", periods=20, freq="H"),
                    "feature_1": np.linspace(0, 1, 20),
                    "feature_2": np.linspace(1, 2, 20),
                    "is_anomaly_feature_1": np.zeros(20, dtype=np.uint8),
                    "is_anomaly_feature_2": np.zeros(20, dtype=np.uint8),
                }
            )
            train_df.to_csv(train_path, index=False)

            test_df = pd.DataFrame(
                {
                    "timestamp": pd.date_range("2020-01-02", periods=10, freq="H"),
                    "feature_1": np.linspace(0.2, 0.8, 10),
                    "feature_2": np.linspace(1.2, 1.8, 10),
                    "is_anomaly_feature_1": np.zeros(10, dtype=np.uint8),
                    "is_anomaly_feature_2": np.zeros(10, dtype=np.uint8),
                }
            )
            test_df.to_csv(test_path, index=False)

            train_args = {
                "executionType": "train",
                "results_path": tmp_path,
                "hyper_params": {"n_bins": 5, "target_channels": ["missing_feature"]},
            }
            algorithm.train(train_path, train_args)

            model_path = tmp_path / "hbos_model.pkl"
            assert model_path.exists()
            with model_path.open("rb") as fh:
                model = pickle.load(fh)
            assert len(model._bin_edges) == 2

            execute_args = {"executionType": "execute", "results_path": tmp_path}
            scores = algorithm.execute(test_path, execute_args)

            assert scores is not None
            assert len(scores) == len(test_df)
            assert set(np.unique(scores)).issubset({0, 1})
