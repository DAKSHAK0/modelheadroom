"""Screen saved CPU configurations against shared server RSS and first-token limits."""
import argparse
from pathlib import Path
import sys

from budget import ceiling, worst_observations
from compare import device_metadata, read_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--max-rss-mib", required=True, type=ceiling)
    parser.add_argument("--max-ttft-ms", required=True, type=ceiling)
    args = parser.parse_args()

    reference = None
    groups = {}
    rejected = False
    for index, path in enumerate(args.reports, 1):
        try:
            report = read_report(path)
            if isinstance(report, dict) and report.get("mode") == "MOCK - synthetic data only":
                print(f"#{index} MOCK", file=sys.stderr)
                rejected = True
                continue
            fields = device_metadata(report)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            print(f"#{index} INSUFFICIENT DATA", file=sys.stderr)
            rejected = True
            continue

        threads = fields.pop("settings.threads")
        fields["server_sha256"] = report["server_sha256"]
        if reference is None:
            reference = fields
            first = index
        differences = [key for key in fields if fields[key] != reference[key]]
        if differences:
            print(f"#{index} INCOMPATIBLE with #{first}: {', '.join(differences)}", file=sys.stderr)
            rejected = True
            continue
        key = (report["model"]["sha256"], threads)
        groups.setdefault(key, []).append((index, report))

    # Never drop a potentially slower repeat and silently approve the remaining inputs.
    if rejected or len(args.reports) < 2:
        parser.exit(2, "No shortlist. Supply at least two compatible live reports.\n")

    print(f"Limits: {args.max_rss_mib} MiB server RSS | {args.max_ttft_ms} ms TTFT")
    matches = 0
    for (digest, threads), reports in groups.items():
        rows = [dict(row, source=index) for index, report in reports for row in report["results"]]
        observations = list(worst_observations(rows, args.max_rss_mib, args.max_ttft_ms))
        fits = not any(over for *_, over in observations)
        matches += fits
        sources = ", ".join(f"#{index}" for index, _ in reports)
        pinned = all(report["smoke_inputs_verified"] for _, report in reports)
        provenance = "pinned smoke inputs" if pinned else "includes unverified inputs"
        print(f"{'WITHIN BUDGET' if fits else 'OVER BUDGET'} | reports {sources} | "
              f"threads={threads} | {provenance} | model SHA-256={digest}")
        for key, label, unit, _, row, over in observations:
            print(f"  {label}: {row[key]} {unit} [{'OVER' if over else 'OK'}] "
                  f"(#{row['source']}, run {row['run']}, {row['case']})")
    print(f"{matches}/{len(groups)} configurations within both limits on observed requests.")
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
