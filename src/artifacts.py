"""Read validated model bundles and publish files after complete writes."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

import joblib
import sklearn

from src.data_pipeline import FEATURES


MODEL = Path("artifacts/churn.joblib")
MANIFEST = Path("artifacts/split_manifest.csv")
SCHEMA_VERSION = 1


@contextmanager
def atomic_output(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{destination.stem}.",
                                       dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")


def load_model(path):
    # Only load a trusted joblib artifact from the repository or your own training run.
    bundle = joblib.load(path)
    if (not isinstance(bundle, dict)
            or bundle.get("schema_version") != SCHEMA_VERSION
            or bundle.get("feature_names") != FEATURES
            or bundle.get("sklearn_version") != sklearn.__version__):
        raise ValueError("Artifact schema or scikit-learn version is incompatible.")
    if not 0 <= bundle["threshold"] <= 1:
        raise ValueError("Artifact has an invalid score threshold.")
    return bundle
