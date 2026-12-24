"""Check one live report against peak server RSS and first-token latency ceilings."""
import argparse
import math
from pathlib import Path

from compare import live_workload, read_report


def ceiling(value):
    limit = float(value)
    if not math.isfinite(limit) or limit <= 0:
        raise argparse.ArgumentTypeError("use a positive finite limit")
    return limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-rss-mib", required=True, type=ceiling, help="peak server RSS in MiB")
    parser.add_argument("--max-ttft-ms", required=True, type=ceiling, help="time to first token in ms")
    args = parser.parse_args()
    try:
        report = read_report(args.report)
        fields = live_workload(report)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.exit(2, f"INSUFFICIENT DATA: {exc}\n")

    exceeded = False
    lines = []
    for key, label, unit, limit in (
        ("peak_rss_mib", "Peak server RSS", "MiB", args.max_rss_mib),
        ("ttft_ms", "Worst TTFT", "ms", args.max_ttft_ms),
    ):
        worst = max(report["results"], key=lambda row: row[key])
        observed = worst[key]
        exceeded |= observed > limit
        status = "OVER" if observed > limit else "OK"
        lines.append(f"{label}: {observed} {unit} / {limit} {unit} [{status}] "
                     f"(run {worst['run']}, {worst['case']})")
    verdict = "OVER BUDGET" if exceeded else "WITHIN BUDGET"
    source = "pinned smoke inputs" if report["smoke_inputs_verified"] else "local inputs, unverified"
    print(f"{verdict} | observed short/long pairs: {fields['runs']} | {source}")
    print(*lines, sep="\n")
    print("Observed runs only. RSS excludes other processes. TTFT excludes server startup.")
    return int(exceeded)


if __name__ == "__main__":
    raise SystemExit(main())
