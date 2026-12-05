import csv
import io
import json
from contextlib import redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from serving.predict_batch import main as score_main, run
from serving.schemas import COLUMNS, InputError, read_batch
from src.artifacts import load_model
from src.data_pipeline import DATA, FEATURES, NUMERIC, TARGET, audit_partitions, load_source, make_manifest
from src.evaluate import evaluate
from src.monitor import build_reference, compare
from src.train import PRECISION_FLOOR, select_threshold, train


class ChurnSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(prefix="churn_tests_")
        cls.addClassCleanup(scratch.cleanup)
        cls.directory = Path(scratch.name)
        cls.artifact = cls.directory / "churn.joblib"
        cls.manifest = cls.directory / "splits.csv"
        cls.frame = load_source()
        cls.bundle = train(DATA, cls.artifact, cls.manifest, cls.directory / "train.json")

    def setUp(self):
        self.fixture = self.directory / f"{self._testMethodName}.csv"
        self.output = self.fixture.with_suffix(".out.csv")

    def sample(self, key="00001"):
        values = self.frame.loc[:, FEATURES].iloc[0].to_dict()
        return {"customer_id": key, **values}

    def save_input(self, rows, headings=COLUMNS):
        with self.fixture.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=headings)
            writer.writeheader()
            writer.writerows(rows)

    def score_cli(self, artifact=None):
        command = ["predict_batch", "--input", str(self.fixture), "--output", str(self.output),
                   "--artifact", str(self.artifact if artifact is None else artifact)]
        with patch("sys.argv", command), redirect_stderr(io.StringIO()) as stderr:
            exit_code = score_main()
        return exit_code, json.loads(stderr.getvalue())

    def test_grouped_split_is_reproducible(self):
        saved = pd.read_csv(self.manifest, index_col="row_id")
        pd.testing.assert_frame_equal(saved, make_manifest(self.frame))
        counts = audit_partitions(self.frame, saved)
        self.assertEqual(sum(item["rows"] for item in counts.values()), len(self.frame))
        self.assertEqual(sum(item["churn"] for item in counts.values()), int(self.frame[TARGET].sum()))

    def test_threshold_uses_validation_precision_floor(self):
        scores = np.array([.9, .8, .7, .5, .3])
        labels = np.array([1, 0, 1, 0, 0])
        self.assertEqual(select_threshold(labels, scores, PRECISION_FLOOR), .7)
        self.assertIsNone(select_threshold(np.array([1, 0]), np.array([.1, .9]), .75))

    def test_imputer_is_fitted_on_training_rows(self):
        split = pd.read_csv(self.manifest, index_col="row_id")["split"]
        pipeline = self.bundle["pipeline"]
        transformer = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
        expected = self.frame.loc[split.eq("train"), NUMERIC].median().to_numpy()
        np.testing.assert_array_equal(transformer.named_steps["impute"].statistics_, expected)

    def test_serialized_pipeline_matches_fit(self):
        inputs = self.frame.loc[:, FEATURES].iloc[:8]
        reloaded = load_model(self.artifact)
        np.testing.assert_array_equal(reloaded["pipeline"].predict_proba(inputs),
                                      self.bundle["pipeline"].predict_proba(inputs))

    def test_heldout_evidence_reconciles(self):
        evaluate(DATA, self.artifact, self.manifest, self.directory)
        metrics = json.loads((self.directory / "evaluation.json").read_text())
        result = metrics["selected_model"]
        self.assertEqual(sum(sum(row) for row in result["confusion_matrix"]),
                         metrics["heldout"]["rows"])
        ids, features = read_batch(self.directory / "heldout_input.csv")
        self.assertEqual(len(ids), metrics["heldout"]["rows"])
        self.assertNotIn(TARGET, features.columns)

    def test_missing_unseen_and_extreme_inputs_score_in_order(self):
        self.save_input([
            {**self.sample("00003"), "seconds_of_use": ""},
            {**self.sample("00002"), "tariff_plan": 99},
            {**self.sample("00001"), "seconds_of_use": 1_000_000},
        ])
        status = run(self.fixture, self.output, self.artifact)
        self.assertEqual(status["missing_by_feature"]["seconds_of_use"], 1)
        self.assertEqual(status["unknown_tariff_rows"], 1)
        with self.output.open(newline="") as stream:
            results = list(csv.DictReader(stream))
        self.assertEqual([row["customer_id"] for row in results], ["00003", "00002", "00001"])
        for row in results:
            score = float(row["churn_score"])
            self.assertTrue(0 <= score <= 1)
            self.assertEqual(int(row["prediction"]), int(score >= self.bundle["threshold"]))

    def test_malformed_batch_returns_two_and_preserves_existing_output(self):
        self.output.write_bytes(b"prior valid output\n")
        self.save_input([{**self.sample(), "seconds_of_use": "inf"}])
        exit_code, event = self.score_cli()
        self.assertEqual(exit_code, 2)
        self.assertEqual(event["event"], "batch_rejected")
        self.assertEqual(self.output.read_bytes(), b"prior valid output\n")

    def test_duplicates_missing_header_and_empty_batch_rejected(self):
        self.save_input([self.sample(), self.sample()])
        with self.assertRaisesRegex(InputError, "unique"):
            read_batch(self.fixture)
        self.save_input([], COLUMNS[:-1])
        with self.assertRaisesRegex(InputError, "nine documented"):
            read_batch(self.fixture)
        self.save_input([])
        with self.assertRaisesRegex(InputError, "no records"):
            read_batch(self.fixture)

    def test_missing_and_corrupt_artifacts_fail_closed(self):
        self.save_input([self.sample()])
        missing = self.directory / "missing.joblib"
        corrupt = self.directory / "corrupt.joblib"
        corrupt.write_bytes(b"unreadable artifact")
        for artifact in [missing, corrupt]:
            with self.subTest(artifact=artifact.name):
                exit_code, event = self.score_cli(artifact)
                self.assertEqual(exit_code, 1)
                self.assertEqual(event["event"], "batch_failed")
                self.assertFalse(self.output.exists())

    def test_drift_has_minimum_sample_and_detects_unknown_tariff(self):
        original = self.frame.loc[:, FEATURES].iloc[:250].copy()
        reference = build_reference(original)
        self.assertFalse(compare(original, reference)["alert_features"])
        shifted = original.copy()
        shifted["tariff_plan"] = 99
        self.assertFalse(compare(shifted.iloc[:50], reference)["alert_features"])
        self.assertIn("tariff_plan", compare(shifted, reference)["alert_features"])


if __name__ == "__main__":
    unittest.main()
