"""Evaluate the locked model against the prior baseline on the held-out split."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)

from src.artifacts import MANIFEST, MODEL, atomic_output, load_model, write_json
from src.data_pipeline import DATA, FEATURES, ID, TARGET, audit_partitions, digest, load_source


def measure(labels, scores, threshold):
    predictions = scores >= threshold
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "flagged": int(predictions.sum()),
    }


def evaluate(data, artifact, manifest_file, output):
    bundle = load_model(artifact)
    if digest(data) != bundle["source_sha256"] or digest(manifest_file) != bundle["split_sha256"]:
        raise ValueError("Source data or split manifest differs from the training artifact.")
    frame = load_source(data)
    manifest = pd.read_csv(manifest_file, index_col="row_id")
    audit_partitions(frame, manifest)
    heldout = frame.loc[manifest["split"].eq("test")]
    features, labels = heldout.loc[:, FEATURES], heldout[TARGET]
    scores = bundle["pipeline"].predict_proba(features)[:, 1]
    prior = bundle["baseline"].predict_proba(features)[:, 1]
    axes = []
    for model, ranking in [("prior_baseline", prior), (bundle["model_name"], scores)]:
        precision, recall, _ = precision_recall_curve(labels, ranking)
        axes.append(pd.DataFrame({"model": model, "precision": precision, "recall": recall}))
    with atomic_output(output / "pr_curve.csv") as file:
        pd.concat(axes, ignore_index=True).to_csv(file, index=False, lineterminator="\n")
    sample = features.copy()
    sample.insert(0, ID, [f"demo_{index:05d}" for index in sample.index])
    with atomic_output(output / "heldout_input.csv") as file:
        sample.to_csv(file, index=False, lineterminator="\n")
    write_json(output / "evaluation.json", {
        "model_version": bundle["model_version"],
        "heldout": {"rows": len(labels), "churn": int(labels.sum()),
                    "prevalence": float(labels.mean())},
        "prior_baseline": measure(labels, prior, 0.5),
        "selected_model": {"name": bundle["model_name"],
                           **measure(labels, scores, bundle["threshold"])},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--artifact", type=Path, default=MODEL)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    evaluate(args.data, args.artifact, args.manifest, args.output_dir)
    print(f"Saved held-out evaluation to {args.output_dir}")


if __name__ == "__main__":
    main()
