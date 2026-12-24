"""Local Model Fit Check. Run with --mock or --model FILE."""
import argparse
from fractions import Fraction
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager

QUESTION = "List practical ways to reduce the memory usage of a Python program."
PROMPTS = {
    "short": QUESTION,
    "long": "".join(
        f"Observation {i}: The worker keeps a copy of every record in memory.\n"
        for i in range(100)
    ) + QUESTION,
}
OPTIONS = dict(stream=True, return_tokens=True, n_predict=64, temperature=0,
               seed=42, cache_prompt=False, ignore_eos=True)
HOST = "127.0.0.1"
SERVER_ENV = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
CONTEXT = 4096


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"Missing or invalid {name}")
    return value


def measure(events):
    """Consume (elapsed nanoseconds, native completion event) pairs."""
    first = None
    streamed = 0
    for elapsed, event in events:
        if not isinstance(event, dict) or "error" in event:
            raise ValueError("Invalid completion event or server error")
        if event.get("stop") is True:
            if type(event.get("truncated")) is not bool:
                raise ValueError("Missing or invalid truncation status")
            if event["truncated"]:
                raise ValueError("Context truncated")
            if first is None:
                raise ValueError("No streamed token IDs")
            timings = event.get("timings")
            if not isinstance(timings, dict):
                raise ValueError("Missing or invalid completion timings")
            rate = timings.get("predicted_per_second")
            if type(rate) not in (int, float) or not 0 < rate <= sys.float_info.max:
                raise ValueError("Invalid decode rate")
            count = positive(timings.get("predicted_n"), "output count")
            if count != OPTIONS["n_predict"] or streamed != count:
                raise ValueError(f"Expected {OPTIONS['n_predict']} output tokens, "
                                 f"received {streamed}, server reported {count}")
            prompt = positive(event.get("tokens_evaluated"), "prompt count")
            if prompt + count > CONTEXT:
                raise ValueError(f"Context budget exceeded: {prompt} prompt + {count} output "
                                 f"tokens exceed the {CONTEXT}-token limit")
            return dict(prompt_tokens=prompt, output_tokens=count,
                        ttft_ms=round(first / 1e6, 3), output_tokens_s=round(rate, 3))
        tokens = event.get("tokens", [])
        if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("Invalid streamed token IDs")
        streamed += len(tokens)
        if first is None and tokens:
            first = elapsed
    raise ValueError("Incomplete completion stream")


def stream(port, prompt):
    body = json.dumps(dict(OPTIONS, prompt=prompt))
    client = http.client.HTTPConnection(HOST, port, timeout=300)
    try:
        start = time.perf_counter_ns()
        client.request("POST", "/completion", body, {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"Completion HTTP {response.status}")
        for line in response:
            elapsed = time.perf_counter_ns() - start
            if line.startswith(b"data:"):
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                yield elapsed, json.loads(payload)
    finally:
        client.close()


def proc_field(path, field):
    for line in Path(path).read_text().splitlines():
        key, _, value = line.partition(":")
        if key.strip() == field:
            return value.strip()
    raise ValueError(f"Missing {field} in {path}")


def memory_mib(path, field):
    amount, unit = proc_field(path, field).split()
    if unit != "kB":
        raise ValueError("Unexpected procfs memory units")
    return round(positive(int(amount), field) / 1024, 2)


@contextmanager
def server(args, label):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cmd = [args.server, "-m", str(args.model.resolve()), "--host", HOST,
           "--port", str(port), "-c", str(CONTEXT), "-t", str(args.threads),
           "-ngl", "0", "-np", "1", "--device", "none"]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(cmd, env=SERVER_ENV, stdout=log, stderr=log)
        try:
            message = (f"{label} server readiness timed out after {args.readiness_timeout}s "
                       "(adjust --readiness-timeout)")
            with deadline(args.readiness_timeout, message):
                while True:
                    if process.poll() is not None:
                        log.seek(max(0, log.tell() - 1200))
                        raise ValueError("Server exited. " + log.read().decode(errors="replace"))
                    client = http.client.HTTPConnection(HOST, port, timeout=2)
                    try:
                        client.request("GET", "/health")
                        if client.getresponse().status == 200:
                            break
                    except (OSError, http.client.HTTPException):
                        pass
                    finally:
                        client.close()
                    time.sleep(0.2)
            yield port, process.pid
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@contextmanager
def deadline(seconds, message):
    # Live runs are Linux CLI only. Interrupt even a blocking partial line read.
    def expired(signum, frame):
        raise ValueError(message)

    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise ValueError("Cannot start deadline with an active real-time timer")
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        end = time.monotonic() + seconds
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
        if time.monotonic() >= end:
            raise ValueError(message)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def live_case(args, prompt, label):
    with server(args, label) as (port, pid):
        message = (f"{label} exceeded the {args.completion_timeout}s completion deadline "
                   "(adjust --completion-timeout)")
        with closing(stream(port, prompt)) as events:
            try:
                with deadline(args.completion_timeout, message):
                    result = measure(events)
            except TimeoutError as exc:
                raise ValueError(f"{label} completion socket timed out") from exc
        result["peak_rss_mib"] = memory_mib(f"/proc/{pid}/status", "VmHWM")
        return result


def mock_stream(delay, size, rate):
    yield 0, {"tokens": [], "stop": False}
    for i in range(64):
        yield delay * 1000000 + round(i * 1e9 / rate), {"tokens": [i], "stop": False}
    yield delay * 1000000 + round(64e9 / rate), {
        "stop": True, "tokens_evaluated": size, "truncated": False,
        "timings": {"predicted_n": 64, "predicted_per_second": rate}}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_libraries(directory, runtime):
    """Check only the adjacent archive entries, without following library links."""
    hashes = runtime["library_sha256"]
    links = runtime["library_symlinks"]
    for name in (*hashes, *links):
        if Path(name).name != name or ".so" not in name:
            raise ValueError("Invalid bundled library name")
        path = directory / name
        try:
            if name in links:
                if not path.is_symlink() or os.readlink(path) != links[name]:
                    raise ValueError(f"Missing or incorrect bundled link: {name}")
            elif path.is_symlink() or not path.is_file() or sha256(path) != hashes[name]:
                raise ValueError(f"Missing or modified bundled library: {name}")
        except OSError:
            raise ValueError(f"Cannot read bundled library: {name}") from None


def verify_smoke(reference, executable_hash, model_hash, quant):
    if executable_hash != reference["runtime"]["executable_sha256"]:
        raise ValueError("Smoke llama-server SHA-256 mismatch")
    if model_hash != reference["model"]["sha256"]:
        raise ValueError("Smoke GGUF SHA-256 mismatch")
    if quant != reference["model"]["quantization"]:
        raise ValueError("Smoke quantization label mismatch")


def effective_cpu_max(chain):
    """Return the tightest visible bandwidth pair, keeping the first on ties."""
    if not isinstance(chain, list) or not chain:
        raise ValueError("Invalid cpu_max_chain")
    best, bandwidth = chain[0], None
    for index, pair in enumerate(chain):
        if not isinstance(pair, str) or not re.fullmatch(r"(max|[1-9][0-9]*) [1-9][0-9]*", pair):
            raise ValueError(f"Invalid hardware.cpu_max_chain[{index}]")
        quota, period = pair.split()
        if quota != "max":
            ratio = Fraction(int(quota), int(period))
            if bandwidth is None or ratio < bandwidth:
                best, bandwidth = pair, ratio
    return best


def cpu_max_chain(root, membership):
    """Read only canonical v2 paths, retaining values without group names."""
    lines = membership.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or not lines[0].startswith("0::/"):
        raise ValueError("Ambiguous cgroup membership")
    path = lines[0][4:]
    parts = path.split("/") if path else []
    chain = []
    group = root
    for part in [None, *parts]:
        if part is not None:
            if part in ("", ".", "..") or part.endswith(" (deleted)"):
                raise ValueError("Invalid cgroup membership")
            group = group / part
        limit = group / "cpu.max"
        if group.is_symlink() or limit.is_symlink() or not limit.is_file():
            raise ValueError("Missing or ambiguous cpu.max")
        chain.append(limit.read_text(encoding="ascii").removesuffix("\n"))
    return chain


def cpu_limits(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    try:
        affinity = len(os.sched_getaffinity(0))
    except OSError:
        affinity = None
    try:
        chain = cpu_max_chain(root, membership)
        quota = effective_cpu_max(chain)
    except (OSError, ValueError):
        chain = quota = None
    return dict(affinity_cpus=affinity, cpu_max=quota, cpu_max_chain=chain)


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def benchmark(args):
    provenance = {}
    if args.mock:
        hardware = dict(cpu="fictional CPU", logical_cpus=8, ram_mib=8192, os="fixture")
        model = dict(file="synthetic.gguf", quantization="fictional")
        version = "mock transport"
    else:
        if sys.platform != "linux":
            raise ValueError("Real measurements require Linux procfs")
        executable = shutil.which(args.server, path=SERVER_ENV.get("PATH"))
        if not executable:
            raise ValueError(f"Server executable unavailable: {args.server}")
        args.server = os.path.abspath(executable)
        server_hash = sha256(Path(args.server))
        if args.verify_smoke:
            digest = sha256(args.model)
            reference = json.loads(Path(__file__).with_name("smoke-provenance.json").read_text())
            verify_smoke(reference, server_hash, digest, args.quant)
            verify_libraries(Path(args.server).resolve().parent, reference["runtime"])
        provenance = dict(server_sha256=server_hash, smoke_inputs_verified=args.verify_smoke)
        version = subprocess.check_output(
            [args.server, "--version"], env=SERVER_ENV, stderr=subprocess.STDOUT,
            timeout=15).decode().strip()
        if not args.verify_smoke:
            digest = sha256(args.model)
        model = dict(file=args.model.name, sha256=digest, quantization=args.quant)
        hardware = dict(**cpu_limits(), cpu=proc_field("/proc/cpuinfo", "model name"),
                        logical_cpus=os.cpu_count(), ram_mib=memory_mib("/proc/meminfo", "MemTotal"),
                        os=f"Linux {platform.release()} {platform.machine()}")
    rows = []
    mode = "MOCK - synthetic data only" if args.mock else "live"
    for run in range(1, args.runs + 1):
        for case, prompt in PROMPTS.items():
            if args.mock:
                delay, size, rate, rss = {"short": (50, 14, 32, 1024),
                                          "long": (640, 1514, 25, 1184)}[case]
                result = measure(mock_stream(delay, size, rate))
                result["peak_rss_mib"] = rss
            else:
                result = live_case(args, prompt, f"Run {run}, {case} prompt")
                result["prompt_sha256"] = prompt_hash(prompt)
            rows.append(dict(run=run, mode=mode, case=case, prompt_chars=len(prompt), **result))
    return dict(mode=mode, **provenance,
                runtime="llama.cpp llama-server", version=version, hardware=hardware,
                model=model, settings=dict(device="CPU", gpu_layers=0, parallel=1,
                                           threads=args.threads, context=CONTEXT, **OPTIONS),
                results=rows, summary=summarize(rows, mode))


def summarize(rows, mode):
    summary = []
    for case in PROMPTS:
        group = [row for row in rows if row["case"] == case]
        summary.append(dict(
            mode=mode, case=case, runs=len(group),
            median_ttft_ms=median(row["ttft_ms"] for row in group),
            median_output_tokens_s=median(row["output_tokens_s"] for row in group),
            max_peak_rss_mib=max(row["peak_rss_mib"] for row in group)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="synthetic offline sample")
    mode.add_argument("--model", type=Path, help="local GGUF file")
    parser.add_argument("--quant", help="model quantization label, required for live runs")
    parser.add_argument("--server", default="llama-server", help="llama-server executable")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=1,
                        help="number of short/long pairs (default 1)")
    parser.add_argument("--verify-smoke", action="store_true",
                        help="require the documented CPU smoke binaries and quantization")
    parser.add_argument("--readiness-timeout", type=int, default=300, metavar="SECONDS",
                        help="total time for each server to become ready (default 300 seconds)")
    parser.add_argument("--completion-timeout", type=int, default=900, metavar="SECONDS",
                        help="total time allowed per live completion (default 900 seconds)")
    args = parser.parse_args()
    if not 1 <= args.readiness_timeout <= 2147483647:
        parser.error("--readiness-timeout must be a positive 32-bit integer")
    if not 1 <= args.completion_timeout <= 2147483647:
        parser.error("--completion-timeout must be a positive 32-bit integer")
    if args.verify_smoke and args.mock:
        parser.error("--verify-smoke requires --model")
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.threads < 1 or (args.model and not (args.quant or "").strip()):
        parser.error("Use positive --threads and provide --quant for live runs")
    try:
        print(json.dumps(benchmark(args), indent=2, allow_nan=False))
    except (OSError, ValueError, subprocess.SubprocessError, http.client.HTTPException) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
