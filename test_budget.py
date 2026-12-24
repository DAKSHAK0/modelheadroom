"""Budget CLI tests use synthetic reports only."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import compare
import fit
from test_compare import synthetic_report


class BudgetTests(unittest.TestCase):
    def check_budget(self, report, status, text, rss="123", ttft="2"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "report.json")
            path.write_text(json.dumps(report))
            result = subprocess.run(
                [sys.executable, "budget.py", path, "--max-rss-mib", rss, "--max-ttft-ms", ttft],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertIn(text, result.stderr if status == 2 else result.stdout)
            if status == 2:
                self.assertEqual(result.stdout, "")
            return result.stdout

    def test_ceiling_is_inclusive_and_worst_case_is_per_metric(self):
        report = synthetic_report()
        self.check_budget(report, 0, "WITHIN BUDGET")
        for index, key, value, where in [(3, "ttft_ms", 2.001, "run 2, long"),
                                         (2, "peak_rss_mib", 123.01, "run 2, short")]:
            report = synthetic_report()
            report["results"][index][key] = value
            report["summary"] = fit.summarize(report["results"], "live")
            output = self.check_budget(report, 1, "OVER BUDGET")
            self.assertIn(f"[OVER] ({where})", output)
            self.assertIn("[OK]", output)

    def test_local_model_is_not_a_verified_comparison(self):
        report = synthetic_report()
        report["smoke_inputs_verified"] = False
        report["model"]["sha256"] = "f" * 64
        report["hardware"]["cpu_max"] = None
        self.check_budget(report, 0, "local inputs, unverified")
        with self.assertRaisesRegex(ValueError, "live smoke verification"):
            compare.metadata(report)

    def test_insufficient_data_takes_priority(self):
        self.check_budget(json.loads(Path("sample.json").read_text()), 2, "INSUFFICIENT DATA")
        for bad in (0, -1, True, None, float("nan"), float("inf")):
            report = synthetic_report()
            report["results"][0]["peak_rss_mib"] = 200
            report["results"][-1]["ttft_ms"] = bad
            self.check_budget(report, 2, "INSUFFICIENT DATA")
        report = synthetic_report()
        report["results"].pop()
        self.check_budget(report, 2, "INSUFFICIENT DATA")

    def test_duplicate_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "report.json")
            path.write_text(json.dumps(synthetic_report()).replace(
                '"ttft_ms": 1', '"ttft_ms": 9000, "ttft_ms": 1', 1))
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                compare.read_report(path)

    def json_budget(self, raw, expected, rss="123"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "private-report.json")
            if raw is not None:
                path.write_text(raw)
            result = subprocess.run(
                [sys.executable, "budget.py", "--json", path,
                 "--max-rss-mib", rss, "--max-ttft-ms", "2"],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, expected)
            if rss == "0":
                self.assertEqual(result.stdout, "")
                self.assertIn("positive finite", result.stderr)
                return
            self.assertEqual(result.stderr, "")
            self.assertNotIn(path.name, result.stdout)
            data = json.loads(result.stdout)
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["exit_code"], result.returncode)
            return data

    def test_json_measured_verdicts(self):
        report = synthetic_report()
        data = self.json_budget(json.dumps(report), 0)
        self.assertEqual((data["mode"], data["verdict"], data["runs"]),
                         ("live", "within_budget", 2))
        self.assertIs(data["smoke_inputs_verified"], True)
        self.assertIsNone(data["reason"])
        self.assertFalse(any(m["exceeded"] for m in data["metrics"].values()))

        report["smoke_inputs_verified"] = False
        report["results"][3]["ttft_ms"] = 2.001
        report["summary"] = fit.summarize(report["results"], "live")
        data = self.json_budget(json.dumps(report), 1)
        self.assertEqual(data["verdict"], "over_budget")
        self.assertIs(data["smoke_inputs_verified"], False)
        self.assertEqual(data["metrics"]["ttft_ms"], dict(
            observed=2.001, limit=2, exceeded=True, run=2, case="long"))
        self.assertIs(data["metrics"]["peak_rss_mib"]["exceeded"], False)

    def test_json_insufficient_data(self):
        report = synthetic_report()
        report["results"][0]["peak_rss_mib"] = 999
        report["results"].pop()
        for raw, reason in [(Path("sample.json").read_text(), "mock_report"),
                            (json.dumps(report), "invalid_report"), ("{", "invalid_report"),
                            (None, "unreadable_input")]:
            with self.subTest(reason=reason):
                data = self.json_budget(raw, 2)
                self.assertEqual(data["verdict"], "insufficient_data")
                self.assertEqual(data["reason"], reason)
                self.assertEqual(data["mode"], "mock" if reason == "mock_report" else None)
                self.assertEqual(data["metrics"], {})
                self.assertIsNone(data["smoke_inputs_verified"])
                self.assertIsNone(data["runs"])
        self.json_budget(None, 2, rss="0")

    def test_bad_thresholds(self):
        for bad in ("0", "-1", "nan", "inf"):
            self.check_budget(synthetic_report(), 2, "positive finite", ttft=bad)
