"""Synthetic CLI fixtures only. These tests never start a server."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import fit
from test_compare import synthetic_report


class ShortlistTests(unittest.TestCase):
    def screen(self, *reports, status=0):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, report in enumerate(reports):
                path = Path(tmp, f"private-{i}.json")
                path.write_text(json.dumps(report))
                paths.append(path)
            result = subprocess.run(
                [sys.executable, "shortlist.py", *paths, "--max-rss-mib", "123",
                 "--max-ttft-ms", "2"], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, status, result)
            self.assertNotIn("private-", result.stderr + result.stdout)
            if status == 2:
                self.assertEqual(result.stdout, "")
                return result.stderr
            self.assertEqual(result.stderr, "")
            return result.stdout

    def test_distinct_configs_and_worst_repeat(self):
        a, b, repeat, c = (synthetic_report() for _ in range(4))
        b["settings"]["threads"] = 2
        repeat["results"][0]["ttft_ms"] = 3
        repeat["summary"] = fit.summarize(repeat["results"], "live")
        c["smoke_inputs_verified"] = False
        c["model"]["sha256"] = "f" * 64
        c["results"][-1]["peak_rss_mib"] = 124
        c["summary"] = fit.summarize(c["results"], "live")
        out = self.screen(a, b, repeat, c)
        self.assertIn("OVER BUDGET | reports #1, #3", out)
        self.assertIn("3 ms [OVER] (#3, run 1, short)", out)
        self.assertIn("WITHIN BUDGET | reports #2 | threads=2", out)
        self.assertIn("OVER BUDGET | reports #4 | threads=4 | includes unverified", out)
        self.assertIn("124 MiB [OVER] (#4, run 2, long)", out)
        self.assertIn("1/3 configurations", out)
        self.assertIn("0/1 configurations", self.screen(repeat, a, status=1))

    def test_incompatibility_suppresses_all_verdicts(self):
        a, cpu, server, workload, runs, version = (synthetic_report() for _ in range(6))
        cpu["hardware"]["affinity_cpus"] = 2
        server["smoke_inputs_verified"] = False
        server["server_sha256"] = "b" * 64
        for row in workload["results"]:
            row["prompt_tokens"] += 1
        runs["results"] = runs["results"][:2]
        runs["summary"] = fit.summarize(runs["results"], "live")
        version["version"] = "different"
        err = self.screen(a, cpu, server, workload, runs, version, status=2)
        for i, key in enumerate(("hardware.affinity_cpus", "server_sha256",
                                  "short.prompt_tokens", "runs", "version"), 2):
            self.assertIn(f"#{i} INCOMPATIBLE with #1: {key}", err)

    def test_no_silent_exclusions(self):
        a, unknown, stale = (synthetic_report() for _ in range(3))
        unknown["hardware"]["cpu_max"] = None
        stale["results"][0]["ttft_ms"] = 999
        err = self.screen(a, a, {"mode": "MOCK - synthetic data only"}, unknown,
                          stale, status=2)
        self.assertIn("#3 MOCK", err)
        self.assertIn("#4 INSUFFICIENT DATA", err)
        self.assertIn("#5 INSUFFICIENT DATA", err)
        self.assertIn("at least two", self.screen(a, status=2))
