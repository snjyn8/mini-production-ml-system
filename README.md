# Mini Production ML System

Machine Learning Model Engineering · Graded Assignment 1

## Project scope

Option A uses batch customer churn scoring to prioritize telecom subscribers for retention outreach. The dataset summarizes subscriber activity during months 1–9 and records churn status at the end of month 12. [UCI Iranian Churn dataset](https://doi.org/10.24432/C5JW3Z)

## Environment

Use Python 3.12. From the repository root on Windows, create the environment and install the pinned packages.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

On macOS or Linux, use `python3.12 -m venv .venv` and run the remaining commands with `.venv/bin/python`.

## Data

The original UCI CSV is bundled under `data/`. The source notes give the attribution, license, observation window and file checksum. [Dataset source and integrity notes](data/SOURCE.md)

## Project status

The dataset and Python environment are prepared. Training, held-out evaluation, batch scoring, and profiling evidence are pending.
