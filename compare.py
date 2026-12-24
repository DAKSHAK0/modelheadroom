"""Check recorded inputs of two verified smoke reports without running inference."""
import argparse
import json
from pathlib import Path
import sys

import fit


def check(condition, field):
    if not condition:
        raise ValueError(f"Missing, invalid or inconsistent {field}")


def metadata(report):
    """Accept complete pairs from the current smoke workload only."""
    check(report["mode"] == "live" and report["smoke_inputs_verified"] is True,
          "live smoke verification")
    model = report["model"]
    reference = json.loads(Path(fit.__file__).with_name("smoke-provenance.json").read_text())
    fit.verify_smoke(reference, report["server_sha256"], model["sha256"], model["quantization"])
    settings = report["settings"]
    threads = fit.positive(settings["threads"], "threads")
    expected = dict(device="CPU", gpu_layers=0, parallel=1, threads=threads,
                    context=fit.CONTEXT, **fit.OPTIONS)
    check(json.dumps(settings, sort_keys=True) == json.dumps(expected, sort_keys=True), "settings")
    check(report["runtime"] == "llama.cpp llama-server", "runtime")
    fields = {"version": report["version"]}
    hw = report["hardware"]
    for key in ("cpu", "os", "cpu_max"):
        fields[f"hardware.{key}"] = hw[key]
    for key, value in fields.items():
        check(isinstance(value, str) and value.strip(), key)
    fields["settings.threads"] = threads
    # Earlier reports only recorded a non-null quota for root membership.
    chain = hw.get("cpu_max_chain", [hw["cpu_max"]])
    check(fit.effective_cpu_max(chain) == hw["cpu_max"], "cpu_max_chain")
    fields["hardware.cpu_max_chain"] = chain
    for key in ("logical_cpus", "affinity_cpus"):
        fields[f"hardware.{key}"] = fit.positive(hw[key], key)
    check(type(hw["ram_mib"]) in (int, float) and 0 < hw["ram_mib"] <= sys.float_info.max, "RAM")
    fields["hardware.ram_mib"] = hw["ram_mib"]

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
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, type=Path, metavar="REPORT")
    records = []
    for number, path in enumerate(parser.parse_args().reports, 1):
        try:
            records.append(metadata(json.loads(path.read_text(encoding="utf-8"))))
        except KeyError as exc:
            parser.exit(2, f"Cannot check report {number}: missing field {exc}\n")
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            parser.exit(2, f"Cannot check report {number}: {exc}\n")
    left, right = records
    differences = [key for key in left if left[key] != right[key]]
    if differences:
        parser.exit(1, "Recorded fields differ: " + ", ".join(differences) + "\n")
    print("Recorded inputs match. Confirm the same machine and similar load before comparing.")


if __name__ == "__main__":
    main()
