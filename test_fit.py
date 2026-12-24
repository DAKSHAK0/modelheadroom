import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import fit


def cli(*args):
    return subprocess.run([sys.executable, "fit.py", *args], text=True,
                          capture_output=True, timeout=20)


class FitTests(unittest.TestCase):
    def test_sample(self):
        run = cli("--mock")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, Path("sample.json").read_text())
        self.assertIn("MOCK", json.loads(run.stdout)["mode"])

    def test_repeat_cli(self):
        run = cli("--mock", "--runs", "3")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual([(r["run"], r["case"]) for r in report["results"]],
                         [(i, case) for i in (1, 2, 3) for case in ("short", "long")])
        for row in report["results"] + report["summary"]:
            self.assertIn("MOCK", row["mode"])
        self.assertEqual([r["runs"] for r in report["summary"]], [3, 3])
        self.assertEqual(cli("--mock", "--runs", "0").returncode, 2)

    def test_summary_groups_and_outliers(self):
        rows = [dict(case=case, ttft_ms=n, output_tokens_s=100 - n, peak_rss_mib=n)
                for case, values in [("short", [2, 80, 4]), ("long", [10, 20, 30])]
                for n in values]
        short, long = fit.summarize(rows, "MOCK")
        self.assertEqual(short["median_ttft_ms"], 4)
        self.assertEqual(short["median_output_tokens_s"], 96)
        self.assertEqual(short["max_peak_rss_mib"], 80)
        self.assertEqual(long["median_ttft_ms"], 20)

    def test_bundled_library_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lib = root / "libexample.so.1"
            link = root / "libexample.so"
            runtime = dict(library_sha256={lib.name: hashlib.sha256(b"original").hexdigest()},
                           library_symlinks={link.name: lib.name})
            link.symlink_to(lib.name)
            with self.assertRaisesRegex(ValueError, "bundled library"):
                fit.verify_libraries(root, runtime)
            lib.write_bytes(b"original")
            fit.verify_libraries(root, runtime)
            lib.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "bundled library"):
                fit.verify_libraries(root, runtime)
            lib.write_bytes(b"original")
            link.unlink()
            link.symlink_to("different.so")
            with self.assertRaisesRegex(ValueError, "bundled link"):
                fit.verify_libraries(root, runtime)
            link.unlink()
            link.symlink_to(lib.name)
            lib.rename(root / "copy")
            lib.symlink_to("copy")
            with self.assertRaisesRegex(ValueError, "bundled library"):
                fit.verify_libraries(root, runtime)

    def test_reference_inputs(self):
        ref = json.loads(Path("smoke-provenance.json").read_text())
        runtime = ref["runtime"]
        self.assertEqual(len(runtime["library_sha256"]), 28)
        self.assertEqual(len(runtime["library_symlinks"]), 10)
        self.assertIn("libllama-server-impl.so", runtime["library_sha256"])
        binary = runtime["executable_sha256"]
        model = ref["model"]["sha256"]
        quant = ref["model"]["quantization"]
        fit.verify_smoke(ref, binary, model, quant)
        for bad in [(ref["runtime"]["archive_sha256"], model, quant),
                    (binary, "0" * 64, quant), (binary, model, "Q8_0")]:
            with self.assertRaises(ValueError):
                fit.verify_smoke(ref, *bad)
        readme = Path("README.md").read_text(encoding="utf-8")
        for value in (ref["runtime"]["url"], ref["runtime"]["archive_sha256"],
                      ref["model"]["url"], model):
            self.assertIn(value, readme)
        self.assertEqual(cli("--mock", "--verify-smoke").returncode, 2)

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_unverified_server_never_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory, "server")
            marker = Path(directory, "executed")
            stub.write_text(f"#!{sys.executable}\nfrom pathlib import Path\n"
                            f"Path({str(marker)!r}).touch()\n")
            stub.chmod(0o700)
            run = cli("--model", str(stub), "--quant", "Q4_K_M",
                      "--server", str(stub), "--verify-smoke")
            self.assertEqual(run.returncode, 1)
            self.assertIn("llama-server SHA-256 mismatch", run.stderr)
            self.assertFalse(marker.exists())
            self.assertEqual(run.stdout, "")

    def test_invalid_options(self):
        for args in [[], ["--mock", "--completion-timeout", "0"],
                     ["--mock", "--readiness-timeout", "0"],
                     ["--model", "x"], ["--mock", "--model", "x"],
                     ["--mock", "--threads", "0"]]:
            self.assertEqual(cli(*args).returncode, 2)

    def test_first_token_including_zero_id(self):
        data = fit.measure(fit.mock_stream(27, 10, 16))
        self.assertEqual(data["ttft_ms"], 27)
        self.assertEqual(data["output_tokens_s"], 16)

    def test_invalid_ids_and_timings(self):
        events = list(fit.mock_stream(50, 14, 32))
        for tokens in ("oops", [False], [-1], [1.5]):
            with self.subTest(tokens=tokens), self.assertRaisesRegex(ValueError, "token IDs"):
                fit.measure([(1, {"tokens": tokens})] + events[2:])
        events[-1][1]["timings"] = [1]
        with self.assertRaisesRegex(ValueError, "timings"):
            fit.measure(events)

    def test_incomplete_generation(self):
        events = list(fit.mock_stream(50, 14, 32))
        for reported in (1, 64):
            events[-1][1]["timings"]["predicted_n"] = reported
            with self.subTest(reported=reported), self.assertRaisesRegex(ValueError, "Expected 64"):
                fit.measure([events[1], events[-1]])

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_missing_server_before_model_read(self):
        with tempfile.TemporaryDirectory() as directory:
            server = str(Path(directory, "missing-server"))
            run = cli("--model", directory, "--quant", "fixture", "--server", server)
            self.assertEqual(run.returncode, 1)
            self.assertIn(server, run.stderr)
            self.assertEqual(run.stdout, "")

    def test_context_budget_boundary(self):
        limit = fit.CONTEXT - fit.OPTIONS["n_predict"]
        row = fit.measure(fit.mock_stream(50, limit, 32))
        self.assertEqual(row["prompt_tokens"] + row["output_tokens"], fit.CONTEXT)
        for size in (limit + 1, fit.CONTEXT + 1):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "Context budget"):
                fit.measure(fit.mock_stream(50, size, 32))

    def test_requires_explicit_untruncated_prompt(self):
        events = list(fit.mock_stream(50, 14, 32))
        final = events[-1][1]
        del final["truncated"]
        with self.assertRaisesRegex(ValueError, "truncation status"):
            fit.measure(events)
        for flag in (None, 0, "", [], "false"):
            final["truncated"] = flag
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "truncation status"):
                fit.measure(events)
        final["truncated"] = True
        with self.assertRaisesRegex(ValueError, "Context truncated"):
            fit.measure(events)

    def test_decode_rate_outside_numeric_range(self):
        events = list(fit.mock_stream(50, 14, 32))
        for rate in (10**310, float("inf"), float("nan"), 0, -1, True):
            events[-1][1]["timings"]["predicted_per_second"] = rate
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "decode rate"):
                fit.measure(events)

    def test_invalid_streams(self):
        events = list(fit.mock_stream(50, 14, 32))
        for invalid in [events[:-1], events[-1:], [(0, {"error": "failure"})],
                        events[:-1] + [(99, {"stop": True, "truncated": False})]]:
            with self.assertRaises(ValueError):
                fit.measure(invalid)

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_slow_health_response(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / "stub"
            stub.write_text(f"#!{sys.executable}\n" + STUB)
            stub.chmod(0o700)
            model = root / "fixture.gguf"
            model.write_text("1514")
            (root / "delay-health").touch()
            run = cli("--model", str(model), "--quant", "fixture", "--server", str(stub),
                      "--readiness-timeout", "1")
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertEqual(run.stdout, "")
            self.assertIn("Run 1, short prompt server readiness timed out after 1s", run.stderr)
            self.assertTrue((root / "health-start").exists())
            self.assertFalse((root / "health-end").exists())
            pid = (root / "pids").read_text().strip()
            self.assertTrue(pid.isdecimal())
            self.assertFalse(Path("/proc", pid).exists())

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_partial_stream_timeout(self):
        for mode, fail_run in (("silent", 1), ("trickle", 1), ("trickle", 2)):
            with self.subTest(mode=mode, run=fail_run), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                stub = root / "stub"
                stub.write_text(f"#!{sys.executable}\n" + STUB)
                stub.chmod(0o700)
                model = root / "fixture.gguf"
                model.write_text("1514")
                (root / "stall").write_text(mode)
                completed = ["short", "long"] * (fail_run - 1) + ["short"]
                (root / "stall-after").write_text(str(len(completed)))
                run = cli("--model", str(model), "--quant", "fixture", "--server", str(stub),
                          "--runs", "3", "--completion-timeout", "1")
                self.assertEqual(run.returncode, 1, run.stderr)
                self.assertEqual(run.stdout, "")
                self.assertIn(f"Run {fail_run}, long prompt exceeded the 1s completion deadline",
                              run.stderr)
                self.assertEqual((root / "completed").read_text().splitlines(), completed)
                self.assertTrue((root / "partial").exists())
                pids = (root / "pids").read_text().splitlines()
                self.assertEqual(len(pids), len(completed) + 1)  # No further server launched.
                for pid in pids:
                    self.assertFalse(Path("/proc", pid).exists())

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_loopback_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory, "stub")
            stub.write_text(f"#!{sys.executable}\n" + STUB)
            stub.chmod(0o700)
            model = Path(directory, "fixture.gguf")
            model.write_text("1514")
            run = cli("--model", str(model), "--quant", "fixture", "--server", str(stub))
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)
            self.assertFalse(report["smoke_inputs_verified"])
            self.assertEqual(report["server_sha256"], hashlib.sha256(stub.read_bytes()).hexdigest())
            self.assertNotIn(directory, run.stdout)
            self.assertEqual(report["version"], "synthetic test server")
            self.assertEqual([row["prompt_tokens"] for row in report["results"]], [14, 1514])
            for row in report["results"]:
                self.assertGreater(row["peak_rss_mib"], 0)
                self.assertGreater(row["ttft_ms"], 0)
                self.assertEqual(row["output_tokens_s"], 20)
            # A successful short case must not leak into stdout when the long case fails.
            model.write_text(str(fit.CONTEXT - fit.OPTIONS["n_predict"] + 1))
            failed = cli("--model", str(model), "--quant", "fixture", "--server", str(stub))
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(failed.stdout, "")
            self.assertIn("Context budget exceeded", failed.stderr)
            for pid in Path(directory, "pids").read_text().splitlines():
                self.assertFalse(Path("/proc", pid).exists())


STUB = r'''
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, sys, os
from pathlib import Path

if "--version" in sys.argv:
    sys.exit(print("synthetic test server"))

assert sys.argv[sys.argv.index("-ngl") + 1] == "0"
assert sys.argv[sys.argv.index("--device") + 1] == "none"

assert sys.argv[sys.argv.index("-c") + 1] == "4096"
assert sys.argv[sys.argv.index("-np") + 1] == "1"
long_tokens = int(Path(sys.argv[sys.argv.index("-m") + 1]).read_text())

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        root = Path(__file__).parent
        if (root / "delay-health").exists():
            import time
            (root / "health-start").touch()
            time.sleep(1.5)
            (root / "health-end").touch()
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/completion" and body["stream"] and body["return_tokens"]
        assert not body["cache_prompt"] and body["n_predict"] == 64
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        stall = Path(__file__).with_name("stall")
        completed = stall.with_name("completed")
        prior = len(completed.read_text().splitlines()) if completed.exists() else 0
        should_stall = stall.exists() and prior == int(stall.with_name("stall-after").read_text())
        for index in range(64):
            self.wfile.write(b': comment\n\ndata: {"tokens":[0],"stop":false}\n\n')
            if index == 0 and should_stall:
                import time
                stall.with_name("partial").touch()
                # Bounded even if the deadline regresses. Never finish the comment line early.
                trickle = stall.read_text() == "trickle"
                for _ in range(50):
                    time.sleep(0.05)
                    if trickle:
                        self.wfile.write(b":")
                self.wfile.write(b"\n\n")
        final = dict(stop=True, truncated=False, tokens_evaluated=14 if len(body["prompt"]) < 100 else long_tokens,
                     timings=dict(predicted_n=64, predicted_per_second=20))
        if stall.exists():
            with completed.open("a") as log:
                print("short" if len(body["prompt"]) < 100 else "long", file=log)
        self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")

with Path(__file__).with_name("pids").open("a") as f:
    print(os.getpid(), file=f)
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port")+1])), Handler).serve_forever()
'''
