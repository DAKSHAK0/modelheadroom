"""Check one live report against peak server RSS and first-token latency ceilings."""
import argparse
import json
import math
from pathlib import Path

from compare import live_workload, read_report


def ceiling(value):
    limit = float(value)
    if not math.isfinite(limit) or limit <= 0:
        raise argparse.ArgumentTypeError("use a positive finite limit")
    return limit


def worst_observations(rows, max_rss_mib, max_ttft_ms):
    for key, label, unit, limit in (
        ("peak_rss_mib", "Peak server RSS", "MiB", max_rss_mib),
        ("ttft_ms", "Worst TTFT", "ms", max_ttft_ms),
    ):
        worst = max(rows, key=lambda row: row[key])
        yield key, label, unit, limit, worst, worst[key] > limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-rss-mib", required=True, type=ceiling, help="peak server RSS in MiB")
    parser.add_argument("--max-ttft-ms", required=True, type=ceiling, help="time to first token in ms")
    parser.add_argument("--json", action="store_true",
                        help="write one JSON verdict to stdout, including insufficient data")
    args = parser.parse_args()
    report = None
    try:
        report = read_report(args.report)
        fields = live_workload(report)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        if not args.json:
            parser.exit(2, f"INSUFFICIENT DATA: {exc}\n")
        # Do not echo exception text, report contents or local filenames into CI artifacts.
        mock = isinstance(report, dict) and report.get("mode") == "MOCK - synthetic data only"
        reason = "unreadable_input" if isinstance(exc, OSError) else "invalid_report"
        print(json.dumps(dict(schema_version=1, verdict="insufficient_data", exit_code=2,
                              mode="mock" if mock else None, smoke_inputs_verified=None,
                              runs=None, metrics={}, reason="mock_report" if mock else reason)))
        return 2

    metrics = {}
    exceeded = False
    lines = []
    for key, label, unit, limit, worst, over in worst_observations(
            report["results"], args.max_rss_mib, args.max_ttft_ms):
        observed = worst[key]
        metrics[key] = dict(observed=observed, limit=limit, exceeded=over,
                            run=worst["run"], case=worst["case"])
        exceeded |= over
        status = "OVER" if over else "OK"
        lines.append(f"{label}: {observed} {unit} / {limit} {unit} [{status}] "
                     f"(run {worst['run']}, {worst['case']})")
    if args.json:
        print(json.dumps(dict(schema_version=1, verdict="over_budget" if exceeded else "within_budget",
                              exit_code=int(exceeded), mode="live", runs=fields["runs"],
                              smoke_inputs_verified=report["smoke_inputs_verified"],
                              metrics=metrics, reason=None), allow_nan=False))
        return int(exceeded)

    verdict = "OVER BUDGET" if exceeded else "WITHIN BUDGET"
    source = "pinned smoke inputs" if report["smoke_inputs_verified"] else "local inputs, unverified"
    print(f"{verdict} | observed short/long pairs: {fields['runs']} | {source}")
    print(*lines, sep="\n")
    print("Observed runs only. RSS excludes other processes. TTFT excludes server startup.")
    return int(exceeded)


if __name__ == "__main__":
    raise SystemExit(main())
