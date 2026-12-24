"""Offline comparison fixtures. No inference or model files required."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import compare
import fit


def synthetic_report():
    ref = json.loads(Path("smoke-provenance.json").read_text())
    rows = []
    for run in (1, 2):
        for case, prompt in fit.PROMPTS.items():
            rows.append(dict(run=run, case=case, mode="live", prompt_chars=len(prompt),
                             prompt_sha256=fit.prompt_hash(prompt),
                             prompt_tokens=13 if case == "short" else 1803,
                             output_tokens=64, ttft_ms=run, output_tokens_s=20, peak_rss_mib=123))
    return dict(mode="live", smoke_inputs_verified=True, runtime="llama.cpp llama-server",
                version="synthetic fixture", server_sha256=ref["runtime"]["executable_sha256"],
                model=ref["model"], settings=dict(device="CPU", gpu_layers=0, parallel=1,
                threads=4, context=fit.CONTEXT, **fit.OPTIONS), results=rows,
                hardware=dict(cpu="fixture", logical_cpus=5, ram_mib=100, os="fixture",
                              affinity_cpus=5, cpu_max="400000 100000"),
                summary=fit.summarize(rows, "live"))


class ComparisonTests(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "a"), Path(tmp, "b")
            report = synthetic_report()
            a.write_text(json.dumps(report))

            def check(status, text):
                b.write_text(json.dumps(report))
                before = b.read_bytes()
                run = subprocess.run([sys.executable, "compare.py", a, b],
                                     capture_output=True, text=True, timeout=10)
                self.assertEqual(run.returncode, status, run.stderr)
                self.assertIn(text, run.stderr if status else run.stdout)
                self.assertEqual(b.read_bytes(), before)
                if status:
                    self.assertEqual(run.stdout, "")

            report["results"][0]["ttft_ms"] += 2
            report["summary"] = fit.summarize(report["results"], "live")
            check(0, "Recorded inputs match")
            for row in report["results"]:
                if row["case"] == "long":
                    row["prompt_tokens"] += 1
            check(1, "long.prompt_tokens")
            report = synthetic_report()
            report["settings"]["threads"] = 2
            report["hardware"]["affinity_cpus"] = 2
            check(1, "settings.threads")
            check(1, "affinity_cpus")
            report = synthetic_report()
            del report["hardware"]["cpu_max"]
            check(2, "missing field")
            report["hardware"]["cpu_max"] = "200000 100000"
            check(1, "cpu_max")
            report["hardware"]["cpu_max"] = None
            check(2, "cpu_max")

    def test_reject_incomplete_or_changed_inputs(self):
        original = synthetic_report()
        for path, value in [
                (("mode",), "MOCK"), (("smoke_inputs_verified",), False),
                (("model", "sha256"), "0" * 64), (("server_sha256",), "0" * 64),
                (("results", 3, "prompt_tokens"), 1804),
                (("results", 2, "prompt_sha256"), "0" * 64),
                (("results", 2, "case"), "long"), (("results",), original["results"][:-1]),
                (("summary", 1, "runs"), 1)]:
            report = copy.deepcopy(original)
            node = report
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                compare.metadata(report)

    @unittest.skipUnless(sys.platform == "linux", "requires CPU affinity")
    def test_cpu_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            member = root / "membership"
            member.write_text("0::/\n")
            for raw, expected in [("50000 100000", "50000 100000"),
                                  ("max 100000", "max 100000"), ("broken", None)]:
                (root / "cpu.max").write_text(raw)
                self.assertEqual(fit.cpu_limits(root, member)["cpu_max"], expected)
            member.write_text("0::/nested\n")
            (root / "cpu.max").write_text("max 100000")
            self.assertIsNone(fit.cpu_limits(root, member)["cpu_max"])
