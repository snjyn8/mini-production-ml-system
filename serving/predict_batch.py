"""Score a validated CSV in one batch and publish results atomically."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from serving.schemas import InputError, read_batch
from src.artifacts import MODEL, atomic_output, load_model
from src.data_pipeline import ID


def run(input_file, output_file, model_file):
    if output_file.resolve() in {input_file.resolve(), model_file.resolve()}:
        raise InputError("Output must differ from the input and model paths.")
    started = time.perf_counter()
    keys, features = read_batch(input_file)
    bundle = load_model(model_file)
    scores = bundle["pipeline"].predict_proba(features)[:, 1]
    valid_scores = np.isfinite(scores) & (scores >= 0) & (scores <= 1)
    if len(scores) != len(keys) or not valid_scores.all():
        raise RuntimeError("Model produced an invalid score array.")
    predictions = scores >= bundle["threshold"]
    known = bundle["monitor_reference"]["tariff_plan"]["known"]
    unknown = features["tariff_plan"].notna() & ~features["tariff_plan"].isin(known)
    missing = features.isna().sum().astype(int).to_dict()
    with atomic_output(output_file) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([ID, "churn_score", "prediction", "model_version"])
            writer.writerows((key, float(score), int(flag), bundle["model_version"])
                             for key, score, flag in zip(keys, scores, predictions))
    duration = time.perf_counter() - started
    return {"event": "batch_scored", "model_version": bundle["model_version"],
            "rows": len(keys), "flagged": int(predictions.sum()),
            "elapsed_seconds": duration, "records_per_second": len(keys) / duration,
            "missing_by_feature": missing,
            "unknown_tariff_rows": int(unknown.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=MODEL)
    args = parser.parse_args()
    try:
        result = run(args.input, args.output, args.artifact)
    except InputError as error:
        print(json.dumps({"event": "batch_rejected", "reason": str(error)}), file=sys.stderr)
        return 2
    except Exception as error:
        # Parsing, artifact and model I/O may raise library-specific exceptions.
        print(json.dumps({"event": "batch_failed", "error_type": type(error).__name__,
                          "message": "Check input access, artifact compatibility and output access."}),
              file=sys.stderr)
        return 1
    print(json.dumps(result), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
