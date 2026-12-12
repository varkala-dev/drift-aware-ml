from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from api import app
from artifact import load_artifact, scores
from data import FEATURES, WINDOW, demo_batch
from monitor import monitor, proportions, psi
from train import MONITOR_SPLITS, SPLITS, choose_threshold, train

SAMPLE = {
    "amount_units": 56,
    "account_age_days": 380,
    "events_last_day": 4,
    "quality_index": 0.68,
}


class Workflow(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path = Path(cls.temp.name) / "model.json"
        cls.report = train(cls.path)
        cls.artifact = load_artifact(cls.path)
        environment = patch.dict(os.environ, {"DRIFT_ARTIFACT": str(cls.path)})
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.client = cls.enterClassContext(TestClient(app))

    def test_train_determinism_and_honest_holdout_metrics(self):
        repeated = train(Path(self.temp.name) / "again.json")
        self.assertEqual(self.report, repeated)
        holdout = self.report["holdout"]
        self.assertEqual(holdout["rows"], 8000)
        self.assertEqual(sum(holdout["confusion"].values()), 8000)
        self.assertGreater(holdout["average_precision"], holdout["prevalence"])
        self.assertLess(holdout["prevalence"], 0.1)
        seeds = [seed for (_, seed) in [*SPLITS.values(), *MONITOR_SPLITS.values()]]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_threshold_optimizes_validation_f2(self):
        y = np.array([0, 1, 1, 0])
        score = np.array([0.25, 0.50, 0.75, 0.10])
        self.assertEqual(choose_threshold(y, score), 0.50)

    def test_shift_monitor_in_fresh_batches(self):
        stable = self.report["monitor_checks"]["stable"]["alert_rate"]
        shifted = self.report["monitor_checks"]["shifted"]["alert_rate"]
        self.assertLessEqual(stable, 0.15)
        self.assertGreaterEqual(shifted, 0.90)
        replay = monitor(demo_batch("shifted"), self.artifact["monitor"])
        self.assertEqual(
            [item["feature"] for item in replay["features"] if item["alert"]],
            ["amount_units", "quality_index"],
        )
        with self.assertRaises(ValueError):
            monitor(demo_batch("stable")[:-1], self.artifact["monitor"])

    def test_psi_is_zero_for_identical_profiles_and_finite_for_empty_bins(self):
        reference = proportions(np.array([1.0, 1.0, 1.0]), [2.0, 3.0])
        distant = proportions(np.array([3.0, 3.0, 3.0]), [2.0, 3.0])
        self.assertEqual(psi(reference, reference), 0)
        self.assertTrue(np.isfinite(psi(reference, distant)))
        self.assertGreater(psi(reference, distant), 0)

    def test_artifact_rejects_changed_content(self):
        altered = json.loads(self.path.read_text())
        altered["model"]["threshold"] = 0.0
        path = Path(self.temp.name) / "altered.json"
        path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            load_artifact(path)

    def test_prediction_parity_and_provenance(self):
        response = self.client.post("/predict", json=SAMPLE)
        self.assertEqual(response.status_code, 200)
        got = response.json()
        model = self.artifact["model"]
        expected = scores(np.array([[SAMPLE[key] for key in FEATURES]]), model)[0]
        self.assertAlmostEqual(got["review_score"], expected)
        self.assertEqual(got["flag_for_review"], expected >= model["threshold"])
        self.assertEqual(got["artifact_sha256"], self.client.get("/health").json()["artifact_sha256"])

    def test_request_validation(self):
        examples = [
            {**SAMPLE, "quality_index": 1.01},
            {**SAMPLE, "amount_units": -1},
            {**SAMPLE, "account_age_days": "380"},
            {**SAMPLE, "events_last_day": 1.2},
            {**SAMPLE, "events_last_day": True},
            {**SAMPLE, "extra": "not part of schema"},
            {},
        ]
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(self.client.post("/predict", json=example).status_code, 422)
        for bad_number in ("NaN", "Infinity", "-Infinity"):
            raw = json.dumps(SAMPLE).replace("0.68", bad_number)
            result = self.client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
            self.assertEqual(result.status_code, 422)
            self.assertNotIn(bad_number, result.text)

    def test_monitor_endpoint_and_demo_use_same_reference(self):
        self.assertEqual(self.client.post("/monitor", json={"rows": [SAMPLE]}).status_code, 422)
        self.assertEqual(self.client.post("/monitor", json={"rows": [SAMPLE] * (WINDOW + 1)}).status_code, 422)
        self.assertEqual(self.client.get("/demo/batches/not-a-scenario").status_code, 422)
        for scenario, should_alert in [("stable", False), ("shifted", True)]:
            rows = [
                dict(zip(FEATURES, (float(a), int(b), int(c), float(d))))
                for a, b, c, d in demo_batch(scenario)
            ]
            from_api = self.client.post("/monitor", json={"rows": rows})
            self.assertEqual(from_api.status_code, 200)
            from_shortcut = self.client.get(f"/demo/batches/{scenario}").json()
            self.assertEqual({**from_api.json(), "scenario": scenario}, from_shortcut)
            self.assertIs(from_shortcut["alert"], should_alert)

    def test_demo_assets_and_model_card(self):
        self.assertIn("Drift-Aware ML", self.client.get("/").text)
        self.assertIn("/monitor", self.client.get("/openapi.json").text)
        for path in ("/assets/demo.css", "/assets/demo.js", "/model-card"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(
            self.client.get("/model-card").json()["report"]["holdout"],
            self.report["holdout"],
        )
