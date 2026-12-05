# Mini Production ML System

Machine Learning Model Engineering · Graded Assignment 1

The course requires student-original code and technical
writing. This implementation and its report are reference material for review.

## Project scope

Option A uses batch customer churn scoring to prioritize telecom subscribers for retention outreach. The dataset summarizes subscriber activity during months 1–9 and records churn status at the end of month 12. [UCI Iranian Churn dataset](https://doi.org/10.24432/C5JW3Z)

## Reproduce the system

Use Python 3.12. From the repository root in PowerShell, create the environment and install the pinned packages.

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip check
```

Run the rest of the workflow from the project root in the same PowerShell session.

```powershell
& $py -m src.train
& $py -m src.evaluate
& $py -m serving.predict_batch --input evidence/heldout_input.csv --output evidence/heldout_scores.csv
& $py -m serving.benchmark --repeats 7 --replay-rows 20000
& $py -m src.monitor --input evidence/heldout_input.csv --output evidence/drift_heldout.json
& $py -m unittest discover -s tests -v
```

On macOS or Linux, create the environment with `python3.12 -m venv .venv` and replace
each `& $py` with `.venv/bin/python`.

Train creates `artifacts/churn.joblib`, `artifacts/split_manifest.csv` and `evidence/training.json`.
Evaluation checks the source and manifest hashes, then exports held-out metrics, PR points,
and a label-free batch. Benchmarking scores the held-out batch and a larger replay in fresh
processes. Measured wall time includes startup, imports, artifact loading, validation, scoring,
and CSV write. Use only trusted joblib files.

## Data

The original UCI CSV is bundled under `data/`. The source notes give the attribution, license, observation window and file checksum. [Dataset source and integrity notes](data/SOURCE.md)

The 3,150 source rows share a nine-month observation window with churn measured at month 12.
Group identical nine-feature profiles before a seeded stratified group split. Retain repeat
rows because customer identity cannot be determined. Fit imputation, scaling, encoding,
estimators, and the monitoring reference on the training partition. Rank candidate models
by validation average precision among those meeting the operating constraint. At validation
precision of at least 0.50, choose the score threshold giving the highest recall. Apply it
unchanged to holdout and new batches.

## Batch contract

```csv
customer_id,call_failure,complains,subscription_length,charge_amount,seconds_of_use,frequency_of_use,frequency_of_sms,distinct_called_numbers,tariff_plan
```

Input is UTF-8 CSV with exactly those columns in any order and unique nonblank string IDs.
Blank feature values are imputed. Present values must be finite nonnegative whole numbers,
and `complains` is binary. An unknown numeric tariff code is encoded as an all-zero tariff
vector and counted in the execution log. Test IDs in the example are derived from source row
positions. Use actual upstream record IDs for real scoring.

Output preserves row order and contains `customer_id,churn_score,prediction,model_version`.
The score is a ranking signal from a weighted classifier. The CLI emits a JSON record to stderr.
Exit status 0 indicates publication, 2 indicates invalid input, and 1 indicates a runtime
failure. The output is written via a same-directory atomic replace on success. A failed run
preserves valid prior output and should stop downstream delivery until the batch is recovered.

## Monitoring

- Run `src.monitor` on the most recent seven daily batches scored by the active model
  version, with at least 200 distinct subscriber records. Inspect score throughput and
  missingness for smaller batches. Compare raw inputs with train-only quantile bins
  and categorical counts. Review PSI ≥ 0.25, missingness up at least 5 percentage
  points, or unknown tariff rate ≥ 2%.
- Page on a failed run. Review wall throughput below 70% of the established rate at
  comparable batch size in three consecutive successful runs. Confirm upstream schema and
  artifact integrity, correct the issue, and rerun the same input before releasing results.
- Join scored records to labels once three months have elapsed. Review model quality
  when average precision falls by 0.10 or observed precision falls below 0.50 in two
  sufficiently sized labeled cohorts. Investigate before retraining. Compare updated models
  on a later cohort and retain the last verified model for rollback.

Measured results are in `evidence/`. The public source is a single aggregate cohort without
row-level calendar dates, so the held-out evaluation measures within-cohort performance.
