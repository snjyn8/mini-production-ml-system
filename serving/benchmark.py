"""Measure fresh-process throughput at two sizes using the held-out batch."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

from serving.schemas import COLUMNS, read_batch
from src.artifacts import MODEL, write_json


def replay(source, destination, size):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream, strict=True))
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({**records[index % len(records)], "customer_id": f"replay_{index:07d}"}
                         for index in range(size))


def profile(source, destination, artifact, records, repeats):
    durations, process_bodies = [], []
    command = [sys.executable, "-m", "serving.predict_batch", "--input", str(source),
               "--output", str(destination), "--artifact", str(artifact)]
    for _ in range(repeats):
        started = time.perf_counter()
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        durations.append(time.perf_counter() - started)
        stats = json.loads(completed.stderr)
        with destination.open(encoding="utf-8", newline="") as stream:
            written = sum(1 for _ in csv.DictReader(stream))
        if stats["rows"] != records or written != records:
            raise ValueError("Scoring or persisted output row count differs from benchmark input.")
        process_bodies.append(stats["elapsed_seconds"])
    return {"rows_per_run": records, "repeats": repeats, "elapsed_seconds": durations,
            "in_process_seconds": process_bodies, "median_wall_seconds": statistics.median(durations),
            "wall_records_per_second": records * repeats / sum(durations)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("evidence/heldout_input.csv"))
    parser.add_argument("--artifact", type=Path, default=MODEL)
    parser.add_argument("--replay-rows", default=20000, type=int)
    parser.add_argument("--repeats", default=7, type=int)
    parser.add_argument("--output", type=Path, default=Path("evidence/benchmark.json"))
    args = parser.parse_args()
    if args.replay_rows < 1 or args.repeats < 1:
        parser.error("Replay rows and repeat count must be positive.")
    keys, _ = read_batch(args.input)
    with tempfile.TemporaryDirectory(prefix="churn_bench_") as folder:
        output = Path(folder) / "scores.csv"
        expanded = Path(folder) / "replay.csv"
        replay(args.input, expanded, args.replay_rows)
        cases = {
            "heldout": profile(args.input, output, args.artifact, len(keys), args.repeats),
            "repeated_heldout": profile(expanded, output, args.artifact, args.replay_rows,
                                        args.repeats),
        }
    write_json(args.output, {
        "timing_boundary": "Fresh subprocess including startup, imports, load, validation, scoring and CSV write",
        "machine": platform.machine(), "os": platform.platform(), "python": platform.python_version(),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "cases": cases,
    })
    print(f"Saved batch throughput benchmark to {args.output}")


if __name__ == "__main__":
    main()
