"""Define the feature contract and reproduce the group-aware data split."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


DATA = Path("data/Customer Churn.csv")
TARGET = "churn"
ID = "customer_id"
SEED = 42
NUMERIC = (
    "call_failure", "complains", "subscription_length", "charge_amount",
    "seconds_of_use", "frequency_of_use", "frequency_of_sms", "distinct_called_numbers",
)
CATEGORICAL = ("tariff_plan",)
FEATURES = NUMERIC + CATEGORICAL
SOURCE_ONLY = ("status", "customer_value", "age", "age_group")
PARTITIONS = ("train", "validation", "test")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_source(path=DATA):
    frame = pd.read_csv(path)
    frame.columns = ["_".join(column.lower().split()) for column in frame.columns]
    expected = set(FEATURES + SOURCE_ONLY + (TARGET,))
    if set(frame.columns) != expected or not frame.columns.is_unique:
        raise ValueError("Unexpected UCI source columns.")
    counts = frame.loc[:, FEATURES].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("Expected complete, nonnegative whole-number source inputs.")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected both binary churn labels.")
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="row_id")
    return frame


def profile_groups(frame):
    keys = pd.MultiIndex.from_frame(frame.loc[:, FEATURES])
    return pd.factorize(keys)[0]


def make_manifest(frame):
    groups = profile_groups(frame)
    labels = frame[TARGET].to_numpy()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    development, test = next(outer.split(frame, labels, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    train, validation = next(inner.split(frame.iloc[development],
                                        labels[development], groups[development]))
    partition = np.empty(len(frame), dtype=object)
    partition[development[train]] = "train"
    partition[development[validation]] = "validation"
    partition[test] = "test"
    manifest = pd.DataFrame({"split": partition}, index=frame.index)
    audit_partitions(frame, manifest)
    return manifest


def audit_partitions(frame, manifest):
    if not manifest.index.equals(frame.index) or set(manifest["split"]) != set(PARTITIONS):
        raise ValueError("Manifest must assign each source row to a valid partition.")
    check = pd.DataFrame({"group": profile_groups(frame), "split": manifest["split"]})
    if check.groupby("group")["split"].nunique().gt(1).any():
        raise ValueError("Model-input profiles cross partition boundaries.")
    counts = {}
    for split in PARTITIONS:
        target = frame.loc[manifest["split"].eq(split), TARGET]
        if target.nunique() != 2:
            raise ValueError(f"{split} does not include both classes.")
        counts[split] = {"rows": len(target), "churn": int(target.sum()),
                         "prevalence": float(target.mean())}
    return counts


def source_summary(frame):
    groups = profile_groups(frame)
    profile_sizes = Counter(groups)
    profile_labels = frame.groupby(groups)[TARGET].nunique()
    return {
        "rows": len(frame),
        "churn": int(frame[TARGET].sum()),
        "exact_duplicate_rows_beyond_first": int(frame.duplicated().sum()),
        "distinct_profiles": len(profile_sizes),
        "repeated_profiles": sum(size > 1 for size in profile_sizes.values()),
        "mixed_label_profiles": int(profile_labels.eq(2).sum()),
    }
