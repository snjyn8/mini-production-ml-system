"""Train weighted churn candidates and lock a threshold on validation."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.artifacts import MANIFEST, MODEL, SCHEMA_VERSION, atomic_output, write_json
from src.data_pipeline import (CATEGORICAL, DATA, FEATURES, NUMERIC, SEED, TARGET,
                               audit_partitions, digest, load_source, make_manifest,
                               source_summary)
from src.evaluate import measure
from src.monitor import build_reference


PRECISION_FLOOR = 0.50


def pipeline(estimator):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    preprocess = ColumnTransformer([("numeric", numeric, list(NUMERIC)),
                                    ("categorical", categorical, list(CATEGORICAL))])
    return Pipeline([("preprocess", preprocess), ("estimator", estimator)])


def select_threshold(labels, scores, floor):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    eligible = np.flatnonzero(precision[:-1] >= floor)
    if not len(eligible):
        return None
    best = max(eligible, key=lambda idx: (recall[idx], precision[idx], thresholds[idx]))
    return float(thresholds[best])


def train(data, artifact, manifest_file, evidence):
    frame = load_source(data)
    manifest = make_manifest(frame)
    partition_counts = audit_partitions(frame, manifest)
    training = frame.loc[manifest["split"].eq("train")]
    validation = frame.loc[manifest["split"].eq("validation")]
    x_train, y_train = training.loc[:, FEATURES], training[TARGET]
    x_val, y_val = validation.loc[:, FEATURES], validation[TARGET]
    baseline = DummyClassifier(strategy="prior").fit(x_train, y_train)
    candidates = {
        "weighted_logistic": LogisticRegression(class_weight="balanced", max_iter=1000,
                                                random_state=SEED),
        "weighted_random_forest": RandomForestClassifier(
            n_estimators=160, min_samples_leaf=6, max_features="sqrt",
            class_weight="balanced_subsample", random_state=SEED, n_jobs=1),
    }
    records, fitted = {}, {}
    for name, estimator in candidates.items():
        fitted[name] = pipeline(estimator).fit(x_train, y_train)
        scores = fitted[name].predict_proba(x_val)[:, 1]
        threshold = select_threshold(y_val, scores, PRECISION_FLOOR)
        records[name] = {"average_precision": float(average_precision_score(y_val, scores)),
                         "threshold": threshold}
        if threshold is not None:
            records[name].update(measure(y_val, scores, threshold))
    feasible = [name for name, row in records.items() if row["threshold"] is not None]
    if not feasible:
        raise ValueError("No model meets the validation precision floor. Preserve the active artifact.")
    selected = max(feasible, key=lambda name: records[name]["average_precision"])
    threshold = records[selected]["threshold"]
    source_sha = digest(data)
    with atomic_output(manifest_file) as file:
        manifest.to_csv(file, lineterminator="\n")
    split_sha = digest(manifest_file)
    version = "churn-" + joblib.hash((fitted[selected], threshold, source_sha, split_sha))[:12]
    bundle = {
        "schema_version": SCHEMA_VERSION, "model_version": version,
        "model_name": selected, "feature_names": FEATURES, "threshold": threshold,
        "sklearn_version": sklearn.__version__, "source_sha256": source_sha,
        "split_sha256": split_sha, "pipeline": fitted[selected], "baseline": baseline,
        "monitor_reference": build_reference(x_train),
    }
    with atomic_output(artifact) as file:
        joblib.dump(bundle, file, compress=3)
    write_json(evidence, {
        "source_sha256": source_sha, "split_sha256": split_sha, "seed": SEED,
        "source": source_summary(frame), "partitions": partition_counts,
        "validation_precision_floor": PRECISION_FLOOR, "validation_candidates": records,
        "selected_model": selected, "threshold": threshold, "version": version,
        "artifact_sha256": digest(artifact), "artifact_bytes": artifact.stat().st_size,
    })
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--artifact", type=Path, default=MODEL)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/training.json"))
    args = parser.parse_args()
    bundle = train(args.data, args.artifact, args.manifest, args.evidence)
    print(f'Saved {bundle["model_name"]} ({bundle["model_version"]}) to {args.artifact}')


if __name__ == "__main__":
    main()
