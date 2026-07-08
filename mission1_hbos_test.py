from pathlib import Path
import os

from durations import Duration

from timeeval import TimeEval, DatasetManager, ResourceConstraints
from timeeval.metrics import ESAScores, ChannelAwareFScore, ADTQC
from timeeval.params import FixedParameters

from timeeval_experiments.algorithms import hbos


current_dir = os.path.dirname(os.path.realpath(__file__))

data_raw_folder = os.path.join(current_dir, "data")
data_processed_folder = os.path.join(data_raw_folder, "preprocessed")


dm = DatasetManager(data_processed_folder)

collection = "ESA-Mission1"

datasets = dm.select(
    collection=collection,
    dataset="84_months"
)

subset_channels = [
    "channel_41",
    "channel_42",
    "channel_43",
    "channel_44",
    "channel_45",
    "channel_46",
]

limits = ResourceConstraints(
    train_timeout=Duration("12h"),
    execute_timeout=Duration("12h")
)

beta = 0.5

metrics = [
    ESAScores(
        betas=beta,
        select_labels={"Category": ["Rare Event", "Anomaly"]}
    )
]

ranking_metrics = [
    ChannelAwareFScore(
        beta=beta,
        select_labels={"Category": ["Rare Event", "Anomaly"]}
    ),
    ADTQC(
        select_labels={"Category": ["Rare Event", "Anomaly"]}
    )
]

labels_csv = Path(
    os.path.join(
        data_raw_folder,
        collection,
        "labels.csv"
    )
)

test_dataset_path = Path(
    os.path.join(
        data_processed_folder,
        "multivariate",
        "ESA-Mission1-semi-supervised",
        "84_months.test.csv"
    )
)

algorithms = [
    hbos(
        params=FixedParameters(
            {
                "target_channels": subset_channels,
                "n_bins": 50
            }
        )
    )
]

timeeval = TimeEval(
    dm,
    datasets,
    algorithms,
    metrics=metrics,
    ranking_metrics=ranking_metrics,
    resource_constraints=limits,
    labels_csv_path=labels_csv,
    test_dataset_path=test_dataset_path
)

timeeval.run()

print(timeeval.get_results(aggregated=False))