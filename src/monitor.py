"""Compare a validated batch with a training-only distribution reference."""

import argparse
from pathlib import Path

import numpy as np

from src.artifacts import MODEL, load_model, write_json
from src.data_pipeline import CATEGORICAL, NUMERIC


MIN_ROWS = 200
PSI_REVIEW = 0.25
UNKNOWN_REVIEW = 0.02
MISSING_DELTA_REVIEW = 0.05


def numeric_counts(series, edges):
    present = series.dropna().to_numpy()
    counts = np.bincount(np.searchsorted(edges, present, side="right"),
                         minlength=len(edges) + 1)
    return [*counts.tolist(), int(series.isna().sum())]


def categorical_counts(series, known):
    counts = [int(series.eq(value).sum()) for value in known]
    return [*counts, int((series.notna() & ~series.isin(known)).sum()),
            int(series.isna().sum())]


def build_reference(frame):
    reference = {}
    for name in NUMERIC:
        series = frame[name]
        edges = np.unique(series.dropna().quantile([.2, .4, .6, .8])).tolist()
        reference[name] = {"edges": edges, "counts": numeric_counts(series, edges)}
    for name in CATEGORICAL:
        series = frame[name]
        known = sorted(int(value) for value in series.dropna().unique())
        reference[name] = {"known": known, "counts": categorical_counts(series, known)}
    return reference


def compute_psi(expected, observed):
    def proportions(counts):
        values = np.asarray(counts, dtype=float)
        clipped = np.maximum(values / values.sum(), 1e-6)
        return clipped / clipped.sum()

    reference, live = proportions(expected), proportions(observed)
    return float(np.sum((live - reference) * np.log(live / reference)))


def compare(frame, reference):
    size = len(frame)
    result = {"rows": size, "minimum_rows": MIN_ROWS, "alert_features": [], "features": {}}
    for name, spec in reference.items():
        expected = spec["counts"]
        categorical = "known" in spec
        observed = (categorical_counts(frame[name], spec["known"]) if categorical
                    else numeric_counts(frame[name], spec["edges"]))
        psi = compute_psi(expected, observed)
        missing_delta = observed[-1] / size - expected[-1] / sum(expected)
        unknown = observed[-2] / size if categorical else 0.0
        reasons = []
        if size >= MIN_ROWS:
            if psi >= PSI_REVIEW:
                reasons.append("psi")
            if missing_delta >= MISSING_DELTA_REVIEW:
                reasons.append("missingness")
            if unknown >= UNKNOWN_REVIEW:
                reasons.append("unknown_category")
        if reasons:
            result["alert_features"].append(name)
        result["features"][name] = {"psi": psi, "missing_rate_change": missing_delta,
                                    "unknown_rate": unknown, "review_reasons": reasons}
    return result


def main():
    from serving.schemas import read_batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--artifact", type=Path, default=MODEL)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.input.resolve(), args.artifact.resolve()}:
        parser.error("Output must differ from the input and model paths.")
    _, frame = read_batch(args.input)
    bundle = load_model(args.artifact)
    result = compare(frame, bundle["monitor_reference"])
    write_json(args.output, {"model_version": bundle["model_version"], **result})
    print(f"Saved drift comparison to {args.output}")


if __name__ == "__main__":
    main()
