import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from timeeval import Algorithm, TrainingType, InputDimensionality
from timeeval.adapters import FunctionAdapter
from timeeval.params import ParameterConfig


class _HbosAdapter(FunctionAdapter):
    def _call(self, dataset: Any, args: dict) -> Any:
        return self.fn(dataset, args)


_hbos_parameters: Dict[str, Dict[str, Any]] = {
 "alpha": {
  "defaultValue": 0.1,
  "description": "Regulizing alpha to prevent overflows.",
  "name": "alpha",
  "type": "float"
 },
 "bin_tol": {
  "defaultValue": 0.5,
  "description": "Parameter to decide the flexibility while dealing with the samples falling outside the bins.",
  "name": "bin_tol",
  "type": "float"
 },
 "n_bins": {
  "defaultValue": 10,
  "description": "The number of bins.",
  "name": "n_bins",
  "type": "int"
 },
 "random_state": {
  "defaultValue": 42,
  "description": "Seed for random number generation.",
  "name": "random_state",
  "type": "int"
 },
    "target_channels": {
        "defaultValue": None,
        "description": "channels to detect anomalies in. If None, all channels in data are used",
        "name": "target_channels",
        "type": "List[String]"
    },
}


def _load_dataset(path: Path, target_channels: Optional[List[str]] = None) -> Tuple[np.ndarray, float]:
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    anomaly_columns = [col for col in df.columns if col.startswith("is_anomaly")]
    data_columns = [col for col in df.columns if col not in anomaly_columns]

    if target_channels is None:
        selected_columns = data_columns
    else:
        selected_columns = [col for col in data_columns if col in set(target_channels)]
        if not selected_columns:
            selected_columns = data_columns
            print(
                "Input channels not given or not present in the data, selecting all data columns: "
                f"{selected_columns}",
                flush=True,
            )

    if not selected_columns:
        raise ValueError(f"No feature columns found in dataset {path}")

    if anomaly_columns:
        labels = df[anomaly_columns].to_numpy(dtype=np.uint8)
        labels = labels.max(axis=1)
        contamination = labels.sum() / len(labels)
        if contamination == 0.0:
            contamination = np.nextafter(0, 1)
    else:
        contamination = np.nextafter(0, 1)

    return df[selected_columns].to_numpy(dtype=np.float32), contamination


class _SimpleHBOS:
    def __init__(self, n_bins: int = 10, alpha: float = 0.1, tol: float = 0.5, contamination: float = 0.1) -> None:
        self.n_bins = n_bins
        self.alpha = alpha
        self.tol = tol
        self.contamination = contamination
        self._bin_edges = None
        self._bin_counts = None
        self._threshold = None

    def fit(self, X: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        self._bin_edges = []
        self._bin_counts = []
        for col in range(X.shape[1]):
            values = X[:, col]
            finite = np.isfinite(values)
            values = values[finite]
            if values.size == 0:
                self._bin_edges.append([])
                self._bin_counts.append([])
                continue
            hist, bin_edges = np.histogram(values, bins=self.n_bins)
            hist = hist.astype(np.float64)
            hist = np.maximum(hist, self.alpha)
            hist = hist / hist.sum()
            self._bin_edges.append(bin_edges)
            self._bin_counts.append(hist)
        train_scores = self.decision_function(X)
        if train_scores.size == 0:
            self._threshold = np.inf
        else:
            percentile = 100 * (1 - self.contamination)
            self._threshold = np.percentile(train_scores, percentile)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        scores = np.zeros(X.shape[0], dtype=np.float64)
        for col in range(X.shape[1]):
            if self._bin_edges[col] is None or len(self._bin_edges[col]) == 0:
                continue
            values = X[:, col]
            finite = np.isfinite(values)
            bin_idx = np.searchsorted(self._bin_edges[col], values[finite], side="right") - 1
            bin_idx = np.clip(bin_idx, 0, len(self._bin_counts[col]) - 1)
            probabilities = np.maximum(self._bin_counts[col][bin_idx], np.finfo(np.float64).tiny)
            scores[finite] += -np.log(probabilities)
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        if self._threshold is None:
            raise ValueError("HBOS model must be fitted before calling predict().")
        return (scores > self._threshold).astype(np.uint8)


def _get_model_path(args: dict) -> Path:
    results_path = args.get("results_path")
    if results_path is None:
        return Path("hbos_model.pkl")
    return Path(results_path) / "hbos_model.pkl"


def _train_hbos(dataset: Any, args: dict) -> Any:
    print("Entered train()", flush=True)
    params = args.get("hyper_params", {})
    model_path = _get_model_path(args)
    target_channels = params.get("target_channels")
    if isinstance(dataset, Path):
        print(f"Loading training CSV: {dataset}", flush=True)
    else:
        print("Loading training data from in-memory dataset", flush=True)
    if isinstance(dataset, Path):
        data, contamination = _load_dataset(dataset, target_channels=target_channels)
    else:
        data = dataset
        contamination = float(params.get("contamination", 0.1))
    print(f"Reading dataframe complete (shape={getattr(data, 'shape', None)})", flush=True)

    print("Creating HBOS model", flush=True)
    clf = _SimpleHBOS(
        n_bins=int(params.get("n_bins", 10)),
        alpha=float(params.get("alpha", 0.1)),
        tol=float(params.get("bin_tol", 0.5)),
        contamination=contamination,
    )
    print("Calling fit()", flush=True)
    clf.fit(data)
    print("Finished fit()", flush=True)
    with model_path.open("wb") as fh:
        pickle.dump(clf, fh)
    return model_path


def _execute_hbos(dataset: Any, args: dict) -> np.ndarray:
    print("Entered execute()", flush=True)
    model_path = _get_model_path(args)
    params = args.get("hyper_params", {})
    target_channels = params.get("target_channels")
    if isinstance(dataset, Path):
        print(f"Loading test CSV: {dataset}", flush=True)
    else:
        print("Loading test data from in-memory dataset", flush=True)
    data = _load_dataset(dataset, target_channels=target_channels)[0] if isinstance(dataset, Path) else dataset
    print(f"Reading dataframe complete (shape={getattr(data, 'shape', None)})", flush=True)
    with model_path.open("rb") as fh:
        clf = pickle.load(fh)
    print("Calling predict()", flush=True)
    scores = clf.predict(data)
    print("Finished scoring", flush=True)
    print("Writing scores", flush=True)
    print("Finished execute()", flush=True)
    return scores


def hbos(params: ParameterConfig = None, skip_pull: bool = False, timeout: Optional[Any] = None) -> Algorithm:
    def local_hbos(dataset: Any, args: dict) -> Any:
        execution_type = getattr(args.get("executionType"), "value", args.get("executionType"))
        if execution_type == "train":
            return _train_hbos(dataset, args)
        if execution_type == "execute":
            return _execute_hbos(dataset, args)
        return _execute_hbos(dataset, args)

    return Algorithm(
        name="HBOS",
        main=_HbosAdapter(local_hbos),
        preprocess=None,
        postprocess=None,
        param_schema=_hbos_parameters,
        param_config=params or ParameterConfig.defaults(),
        data_as_file=True,
        training_type=TrainingType.SEMI_SUPERVISED,
        input_dimensionality=InputDimensionality("multivariate")
    )
