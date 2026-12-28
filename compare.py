"""Check recorded inputs of two verified smoke reports without running inference."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import fit


def check(condition, field):
    if not condition:
        raise ValueError(f"Missing, invalid or inconsistent {field}")


def read_report(path):
    """Prevent duplicate measurements from silently replacing earlier ones."""
    def unique_object(pairs):
        fields = dict(pairs)
        check(len(fields) == len(pairs), "JSON object (duplicate key)")
        return fields

    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except RecursionError as exc:
        raise ValueError("Excessive report nesting") from exc


def live_workload(report):
    """Validate a single measured workload, including locally chosen models."""
    check(report["mode"] == "live", "live mode")
    pinned = report["smoke_inputs_verified"]
    check(type(pinned) is bool, "smoke verification flag")
    model = report["model"]
    for digest in (report["server_sha256"], model["sha256"]):
        check(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest), "SHA-256")
    check(isinstance(model["quantization"], str) and model["quantization"].strip(), "quantization")
    if pinned:
        reference = json.loads(Path(fit.__file__).with_name("smoke-provenance.json").read_text())
        fit.verify_smoke(reference, report["server_sha256"], model["sha256"], model["quantization"])
    settings = report["settings"]
    threads = fit.positive(settings["threads"], "threads")
    expected = dict(device="CPU", gpu_layers=0, parallel=1, threads=threads,
                    context=fit.CONTEXT, **fit.OPTIONS)
    check(json.dumps(settings, sort_keys=True) == json.dumps(expected, sort_keys=True), "settings")
    check(report["runtime"] == "llama.cpp llama-server", "runtime")
    check(isinstance(report["version"], str) and report["version"].strip(), "version")
    fields = {"version": report["version"], "settings.threads": threads}
    rows = report["results"]
    check(isinstance(rows, list) and rows and len(rows) % len(fit.PROMPTS) == 0, "run pairs")
    fields["runs"] = len(rows) // len(fit.PROMPTS)
    cases = list(fit.PROMPTS)
    for index, row in enumerate(rows):
        pair, offset = divmod(index, len(cases))
        case = cases[offset]
        prompt = fit.PROMPTS[case]
        label = f"run {pair + 1} {case}"
        check(row["mode"] == "live" and row["case"] == case and
              fit.positive(row["run"], "run") == pair + 1, label)
        check(row["prompt_sha256"] == fit.prompt_hash(prompt) and
              row["prompt_chars"] == len(prompt), f"{label} prompt identity")
        count = fit.positive(row["prompt_tokens"], "prompt_tokens")
        key = f"{case}.prompt_tokens"
        check(count == fields.setdefault(key, count), f"{label} prompt_tokens")
        check(row["output_tokens"] == settings["n_predict"] and
              count + row["output_tokens"] <= fit.CONTEXT, f"{label} token budget")
        for metric in ("ttft_ms", "output_tokens_s", "peak_rss_mib"):
            value = row[metric]
            check(type(value) in (int, float) and 0 < value <= sys.float_info.max, metric)
    check(report["summary"] == fit.summarize(rows, "live"), "summary")
    for row in report["summary"]:
        for key in ("runs", "median_ttft_ms", "median_output_tokens_s", "max_peak_rss_mib"):
            check(type(row[key]) in (int, float) and 0 < row[key] <= sys.float_info.max, key)
    return fields


def metadata(report):
    """Comparison additionally requires pinned smoke inputs and CPU constraints."""
    if report["mode"] == "MOCK - synthetic data only":
        raise ValueError("MOCK timings are simulated. Use cmp sample.json mock.json "
                         "to check the quickstart output.")
    check(report["mode"] == "live", "live mode")
    if report["smoke_inputs_verified"] is False:
        raise ValueError("Unverified live report. Comparison requires live smoke verification. "
                         "Collect both reports with fit.py --verify-smoke using the pinned files.")
    check(report["smoke_inputs_verified"] is True, "smoke verification flag")
    return device_metadata(report)


def device_metadata(report):
    """Validate the live workload and recorded CPU constraints."""
    fields = live_workload(report)
    hw = report["hardware"]
    for key in ("cpu", "os", "cpu_max"):
        fields[f"hardware.{key}"] = hw[key]
        check(isinstance(hw[key], str) and hw[key].strip(), key)
    # Earlier reports only recorded a non-null quota for root membership.
    chain = hw.get("cpu_max_chain", [hw["cpu_max"]])
    check(fit.effective_cpu_max(chain) == hw["cpu_max"], "cpu_max_chain")
    fields["hardware.cpu_max_chain"] = chain
    for key in ("logical_cpus", "affinity_cpus"):
        fields[f"hardware.{key}"] = fit.positive(hw[key], key)
    check(type(hw["ram_mib"]) in (int, float) and 0 < hw["ram_mib"] <= sys.float_info.max, "RAM")
    fields["hardware.ram_mib"] = hw["ram_mib"]

    return fields


def observed_range(rows, case, metric):
    values = [row[metric] for row in rows if row["case"] == case]
    return f"[{min(values):.4f}, {max(values):.4f}]"


def delta_table(before, after, *, samples=None):
    """Format only validated summaries. Build all rows before emitting output."""
    lines = [f"Median per prompt. Runs per report: {before[0]['runs']}. Delta = after - before.",
             f"{'Prompt':<8}{'Metric':<13}{'Before':>13}{'After':>13}{'Delta':>13}{'Change':>11}"]
    for baseline, candidate in zip(before, after, strict=True):
        for key, unit in (("median_output_tokens_s", "tokens/s"), ("median_ttft_ms", "TTFT (ms)")):
            old, new = baseline[key], candidate[key]
            change = new - old
            percent = change / old * 100
            check(math.isfinite(percent), f"{key} percentage")
            lines.append(f"{baseline['case']:<8}{unit:<13}{old:13.4f}{new:13.4f}"
                         f"{change:+13.4f}{percent:+10.2f}%")
            if samples and baseline["runs"] > 1:
                metric = key.removeprefix("median_")
                low_high = [observed_range(rows, baseline["case"], metric) for rows in samples]
                lines.append(f"  [min, max]  Before {low_high[0]}  After {low_high[1]}")
    if samples:
        if before[0]["runs"] == 1:
            lines.append("Ranges unavailable: one observation per prompt in each report.")
        else:
            lines.append("Observed ranges alone cannot establish a repeatable performance change.")
    lines.append("Higher tokens/s and lower time to first token (TTFT) are favorable.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, type=Path, metavar="REPORT")
    parser.add_argument("--deltas", action="store_true",
                        help="show changes in median tokens/s and TTFT from first report to second")
    parser.add_argument("--ranges", action="store_true",
                        help="include the delta table and observed min/max per prompt and report")
    args = parser.parse_args()
    records = []
    summaries = []
    samples = [] if args.ranges else None
    for number, path in enumerate(args.reports, 1):
        try:
            report = read_report(path)
            records.append(metadata(report))
            summaries.append(report["summary"])
            if samples is not None:
                samples.append(report["results"])
        except KeyError as exc:
            parser.exit(2, f"Cannot check report {number}: missing field {exc}\n")
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            parser.exit(2, f"Cannot check report {number}: {exc}\n")
    left, right = records
    differences = [key for key in left if left[key] != right[key]]
    if differences:
        parser.exit(1, "Recorded fields differ: " + ", ".join(differences) + "\n")
    message = ("Recorded inputs match. Live CPU measurements with pinned smoke inputs. "
               "Confirm the same machine and similar load before comparing.")
    if args.deltas or args.ranges:
        try:
            message += "\n" + delta_table(*summaries, samples=samples)
        except (ValueError, OverflowError) as exc:
            parser.exit(2, f"Cannot calculate deltas: {exc}\n")
    print(message)


if __name__ == "__main__":
    main()
