"""Offline comparison fixtures. No inference or model files required."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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
    def test_comparison_explains_input_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp, "fixture.json")
            report = synthetic_report()
            fixture.write_text(json.dumps(report))

            def reject(first, second, reason):
                result = subprocess.run([sys.executable, "compare.py", "--ranges", first, second],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual((result.returncode, result.stdout), (2, ""))
                self.assertIn(reason, result.stderr)

            reject("sample.json", fixture, "report 1: MOCK timings are simulated")
            reject(fixture, "sample.json", "report 2: MOCK timings are simulated")
            reject("sample.json", "sample.json", "cmp sample.json mock.json")
            report["smoke_inputs_verified"] = False
            fixture.write_text(json.dumps(report))
            reject(fixture, fixture, "fit.py --verify-smoke")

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
            check(0, "Live CPU measurements with pinned smoke inputs")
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
            report["hardware"]["cpu_max_chain"] = ["400000 100000"]
            check(0, "Recorded inputs match")
            report["hardware"]["cpu_max_chain"] = ["400000 100000", "max 100000"]
            check(1, "hardware.cpu_max_chain")
            report["hardware"]["cpu_max_chain"] = ["200000 100000", "400000 100000"]
            check(2, "cpu_max_chain")
            report["hardware"]["cpu_max_chain"] = None
            check(2, "cpu_max_chain")
            report = synthetic_report()
            del report["hardware"]["cpu_max"]
            check(2, "missing field")
            report["hardware"]["cpu_max"] = "200000 100000"
            check(1, "cpu_max")
            report["hardware"]["cpu_max"] = None
            check(2, "cpu_max")

    def test_deltas_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "baseline"), Path(tmp, "candidate")
            baseline = synthetic_report()
            candidate = copy.deepcopy(baseline)
            candidate["results"][0]["ttft_ms"] = 4
            candidate["results"][1]["output_tokens_s"] = 10
            candidate["summary"] = fit.summarize(candidate["results"], "live")
            a.write_text(json.dumps(baseline))

            def run(*options):
                b.write_text(json.dumps(candidate))
                return subprocess.run([sys.executable, "compare.py", *options, a, b],
                                      capture_output=True, text=True, timeout=10)

            plain = run()
            self.assertEqual(plain.returncode, 0)
            self.assertEqual(len(plain.stdout.splitlines()), 1)
            result = run("--deltas")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("[min, max]", result.stdout)
            rows = [line.split() for line in result.stdout.splitlines()
                    if line.startswith(("short", "long"))]
            self.assertEqual([row[-4:] for row in rows], [
                ["20.0000", "20.0000", "+0.0000", "+0.00%"],
                ["1.5000", "3.0000", "+1.5000", "+100.00%"],
                ["20.0000", "15.0000", "-5.0000", "-25.00%"],
                ["1.5000", "1.5000", "+0.0000", "+0.00%"]])
            candidate["settings"]["threads"] = 2
            mismatch = run("--deltas")
            self.assertEqual((mismatch.returncode, mismatch.stdout), (1, ""))
            candidate["settings"]["threads"] = 4
            candidate["summary"][1]["runs"] = 99
            stale = run("--deltas")
            self.assertEqual((stale.returncode, stale.stdout), (2, ""))

    def test_ranges_cli(self):
        def repeated(latencies, rates):
            report = synthetic_report()
            rows = []
            for run, (latency, rate) in enumerate(zip(latencies, rates, strict=True), 1):
                short, long = copy.deepcopy(report["results"][:2])
                short.update(run=run, ttft_ms=latency)
                long.update(run=run, output_tokens_s=rate)
                rows.extend([short, long])
            report.update(results=rows, summary=fit.summarize(rows, "live"))
            return report

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "a"), Path(tmp, "b")

            def run(left, right, *flags):
                a.write_text(json.dumps(left))
                b.write_text(json.dumps(right))
                return subprocess.run([sys.executable, "compare.py", "--ranges", *flags, a, b],
                                      capture_output=True, text=True, timeout=10)

            before = repeated([10, 12, 8], [5, 8, 7])
            after = repeated([10, 99, 1], [9, 6, 7])
            result = run(before, after)
            self.assertEqual(result.returncode, 0, result.stderr)
            intervals = [line.strip() for line in result.stdout.splitlines() if "[min, max]" in line]
            self.assertEqual(intervals, [
                "[min, max]  Before [20.0000, 20.0000]  After [20.0000, 20.0000]",
                "[min, max]  Before [8.0000, 12.0000]  After [1.0000, 99.0000]",
                "[min, max]  Before [5.0000, 8.0000]  After [6.0000, 9.0000]",
                "[min, max]  Before [1.0000, 1.0000]  After [1.0000, 1.0000]"])
            self.assertEqual(result.stdout.count("+0.00%"), 4)
            single = run(repeated([10], [5]), repeated([11], [6]), "--deltas")
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertIn("Ranges unavailable", single.stdout)
            self.assertNotIn("[min, max]", single.stdout)

            after["settings"]["threads"] = 2
            mismatch = run(before, after)
            self.assertEqual((mismatch.returncode, mismatch.stdout), (1, ""))
            after["settings"]["threads"] = 4
            del after["results"]
            legacy = run(before, after)
            self.assertEqual((legacy.returncode, legacy.stdout), (2, ""))
            self.assertIn("missing field 'results'", legacy.stderr)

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
    @patch("fit.os.sched_getaffinity", return_value={0, 1})
    def test_cpu_quota(self, affinity):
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

    @unittest.skipUnless(sys.platform == "linux", "requires CPU affinity")
    @patch("fit.os.sched_getaffinity", return_value={0, 1})
    def test_nested_bandwidth(self, affinity):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "pool"
            leaf = parent / "worker"
            leaf.mkdir(parents=True)
            member = root / "membership"
            member.write_text("0::/pool/worker\n")
            unlimited = "max 100000"
            for chain, expected in [
                ([unlimited, "50000 100000", unlimited], "50000 100000"),
                (["80000 200000", "50000 100000", "60000 100000"], "80000 200000"),
                ([unlimited, "999999 1000000", "999998 999999"], "999998 999999"),
                ([unlimited, "50000 100000", "100000 200000"], "50000 100000"),
                ([unlimited] * 3, unlimited),
            ]:
                with self.subTest(chain=chain):
                    for folder, pair in zip((root, parent, leaf), chain):
                        (folder / "cpu.max").write_text(pair + "\n")
                    self.assertEqual(fit.cpu_limits(root, member), dict(
                        affinity_cpus=2, cpu_max=expected, cpu_max_chain=chain))

    @unittest.skipUnless(sys.platform == "linux", "requires CPU affinity")
    @patch("fit.os.sched_getaffinity", return_value={0})
    def test_ambiguous_bandwidth(self, affinity):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            member = root / "membership"
            parent = root / "pool"
            leaf = parent / "worker"
            leaf.mkdir(parents=True)
            unknown = dict(affinity_cpus=1, cpu_max=None, cpu_max_chain=None)
            for folder in (parent, leaf):
                (folder / "cpu.max").write_text("max 100000")
            member.write_text("0::/pool/worker")
            self.assertEqual(fit.cpu_limits(root, member), unknown)  # Missing root
            (root / "cpu.max").write_text("max 100000")
            (root / "alias").symlink_to(parent)
            for path in ("0::/\n0::/pool", "0::/pool/../pool", "0::/alias/worker",
                         "0:://pool", "0::/pool/.", "0::/pool (deleted)"):
                member.write_text(path)
                self.assertEqual(fit.cpu_limits(root, member), unknown)
            member.write_text("0::/pool/worker")
            read = Path.read_text

            def deny_parent(path, *args, **kwargs):
                if path == parent / "cpu.max":
                    raise PermissionError
                return read(path, *args, **kwargs)

            with patch.object(Path, "read_text", deny_parent):
                self.assertEqual(fit.cpu_limits(root, member), unknown)
            for malformed in ("0 100000", "max 0", "max\n100000", "bad", "1_000 100000"):
                (parent / "cpu.max").write_text(malformed)
                self.assertEqual(fit.cpu_limits(root, member), unknown)
            (parent / "cpu.max").unlink()
            self.assertEqual(fit.cpu_limits(root, member), unknown)
            (parent / "cpu.max").symlink_to(leaf / "cpu.max")
            self.assertEqual(fit.cpu_limits(root, member), unknown)
