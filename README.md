# Modelheadroom · Local Model Fit Check

Check whether a local GGUF stayed within your memory and first-token latency
budgets on short and long prompts, then compare matching CPU runs.

[llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)
reports throughput for workloads such as prompt processing and token generation.
Modelheadroom asks a laptop-specific question using the llama.cpp CPU server.
[Which GGUF and thread settings](#shortlist-saved-cpu-configurations) stayed
within both my server memory and first-token limits on every measured request?
The Python tools use the standard library and never download a model.

## Quickstart

Start in the repository root with Python 3.11+ and a POSIX shell.

```sh
python3 fit.py --mock > mock.json
cmp sample.json mock.json
python3 fit.py --mock --runs 3
python3 -m unittest -v
```

A successful `cmp` is silent. It checks that the simulated output matches the
sample byte for byte. Expect the test suite to finish with `OK` on Linux.
The process test uses a temporary loopback HTTP fixture and skips on other systems.
The mock command uses an in-memory transport and needs no network or server.

**MOCK ONLY** — these numbers and the sample hardware are fictional.
The full [sample](sample.json) carries the same warning in its mode field.

| Case | Prompt tokens | Output tokens | TTFT (ms) | Output tokens/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 14 | 64 | 50 | 32 | 1024 |
| long | 1514 | 64 | 640 | 25 | 1184 |

The second command using `--mock` prints six numbered results and two summary
rows. Every row carries its mode. With `--runs 3`, each summary reports the
median TTFT, median decode rate and largest peak RSS across three runs of
that prompt. The synthetic inputs repeat exactly. Omit `--runs` for one pair.

## Opt in to a real run

Use Linux x86-64 with readable procfs, a trusted local llama-server build on
PATH, and a single local text GGUF you have permission to use. Use a model
supporting 4096 context tokens. See the upstream
[server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
for the native streaming completion API. No running server is needed.

From the project directory, replace the example file path and quantization
label below with your own. The label is recorded as supplied.

```sh
MODEL=/absolute/path/to/model-Q4_K_M.gguf
QUANT=Q4_K_M
llama-server --version
python3 fit.py --model "$MODEL" --quant "$QUANT" --threads 4 --runs 3 > live.json &&
  python3 -m json.tool live.json
```

Use `--server /absolute/path/to/llama-server` for a build outside PATH.
Success gives mode `live`, hardware, runtime version, model basename and SHA-256,
settings and six live result rows plus two summaries. This starts six servers in sequence. Failure exits nonzero with a diagnostic on stderr.
Check RAM, model compatibility and server flags if startup fails.

Each server has 300 seconds after launch to become ready, including time
spent waiting for health responses and retrying. Use `--readiness-timeout 600`
to allow a slower model load. This deadline ends before completion timing begins.

Each live prompt also has a 900-second total deadline from request start
through the final event. Heartbeats and partial lines cannot extend it.
A separate 300-second socket inactivity timeout applies during completion.
Use `--completion-timeout 1800` for a slower CPU. This changes only the
total completion deadline. On timeout the CLI stops the local server,
reports the failure on stderr and emits no JSON, even if earlier prompts
succeeded. Shutdown allows 10 seconds before forced termination. Shell
redirection may leave an empty file.

## Verified CPU smoke test

One live pair on a shared Linux x86-64 Xeon Platinum 8573C VM with a four-CPU
quota and 16 GiB memory limit produced these results. Both streams delivered
64 token IDs. This checks compatibility only. Host load and page cache affect
timing, and this tiny model cannot predict how a larger model will fit.

| Live case | Prompt tokens | TTFT (ms) | Output tokens/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| short | 13 | 163.995 | 14.498 | 242.74 |
| long | 1803 | 11132.716 | 8.205 | 255.97 |

To reproduce, download the [official llama.cpp b13700 Linux x64 archive](https://github.com/ggml-org/llama.cpp/releases/download/b13700/llama-b13700-bin-ubuntu-x64.tar.gz)
(build commit `2f0d9de96`) and [bartowski's Apache-2.0 SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf)
into a fresh sibling directory named `smoke`. Save them as `runtime.tar.gz`
and `model.gguf` respectively. From the repository root, verify both upstream
SHA-256 digests before extracting or running anything.

```sh
(
  set -e
  cd ../smoke
  echo 'fbc3ed5fdf0f7711aeb2b8efbc4fe08faa739e2bf02c063515bae3f80c86b49b  runtime.tar.gz' | sha256sum -c -
  echo '2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d  model.gguf' | sha256sum -c -
  tar xzf runtime.tar.gz
) && python3 fit.py --model ../smoke/model.gguf --quant Q4_K_M --threads 4 \
  --server ../smoke/llama-b13700/llama-server --verify-smoke
```

[smoke-provenance.json](smoke-provenance.json) records the pinned files,
reference settings and original VM limits separately from OS-visible resources.
The shell checks the archive before extraction. `--verify-smoke` checks the
GGUF, quantization label and executable before launch. It also verifies SHA-256
for all 28 bundled shared libraries beside the executable and checks the exact
targets of all 10 library symlinks. The manifest comes from the pinned archive.
Keep the full extraction together, including CPU variants unused on your host.
A missing or changed entry stops the run before even the server version check.

This checks the listed files on disk. It does not inspect system libraries,
extra files, loader overrides or which code the process actually loads.
Use a fresh extraction. Host configuration, settings and speed can differ.

Every live report includes `server_sha256` for the executable, `model.sha256`
for the weights and `smoke_inputs_verified`. A false value means the optional
check was skipped. The mock sample contains no live fingerprints.

## Compare two saved smoke reports

After verifying and extracting the files above, collect two reports on the
same machine under similar load. Skip the loop if you already have matching
reports. Only the loop runs inference.

```sh
(
set -e
for name in before after; do
  python3 fit.py --model ../smoke/model.gguf --quant Q4_K_M --threads 4 \
    --server ../smoke/llama-b13700/llama-server --verify-smoke --runs 3 \
    > "$name.json"
done
python3 compare.py before.json after.json
python3 compare.py --deltas before.json after.json
python3 compare.py --ranges before.json after.json
)
```

Use `compare.py` for two live reports collected with `--verify-smoke`.
It identifies simulated timings and unverified live inputs separately on
stderr and exits 2 without printing measurements for either.

The default checks compatibility only. `--deltas` adds a table for matching
reports. Each short and long row compares the two medians, with the first
file as baseline. Delta is after minus before. Percent change is 100 times
delta divided by before. For example, 20 to 25 tokens/s is +25%, while
100 to 80 ms TTFT is −20%. Both are favorable. These numbers illustrate
the calculation. A difference alone does not establish a regression.

Use `--ranges` to include the same median table plus each metric’s observed
minimum and maximum, grouped by prompt and report. The checker reads the
original repetitions, so compatible older reports need no new summary fields.
With one observation it prints “Ranges unavailable”. Summary-only reports
cannot pass the existing input checks and exit 2 without a table.

For example, two three-run smoke reports on the same shared CPU showed
long-prompt medians of 7.659 and 7.106 tokens/s (−7.22%). Observed ranges
were 7.481–11.579 and 6.094–7.913 tokens/s. These bounds describe only
those samples. Neither overlap nor separation establishes a repeatable
change. Equal endpoints can reflect measurement precision. Repeat under
similar load before drawing conclusions.

- **Exit 0** means recorded inputs match. Compare the short and long summary
  rows separately after confirming similar load on the same machine.
- **Exit 1** lists differing fields such as thread count, CPU quota, prompt
  token count or repetition count.
- **Exit 2** means the check cannot establish a match. Examples include mock
  or unverified data, different pinned hashes, incomplete repetitions,
  inconsistent summaries and older reports missing required fields.

The check uses this checkout’s smoke manifest, settings and UTF-8 prompt
hashes. It checks every repetition. Live reports record CPU affinity count
separately from cgroup v2 bandwidth. `hardware.cpu_max_chain` lists the
visible `cpu.max` pairs from the mounted root to the process, without names
or paths. `cpu_max` retains the pair with the smallest quota divided by period
(both in microseconds), taking the first on ties. For example, a parent
with `50000 100000` caps an unlimited child at half a CPU on average.
If every level says `max`, there is no visible bandwidth cap.

The checker compares the whole chain, including periods. Older reports
with a known root quota count as a single level. Ambiguous membership or a
missing, unreadable or invalid level yields `null` and prevents a match.
This includes systems where the hierarchy root has no `cpu.max` file.
Hidden ancestors, shared parent budgets and competing workloads can reduce
available CPU time further.

JSON is editable. This checks recorded metadata only. It cannot authenticate
a run, measure contention, identify a machine or establish cross-host
comparability. No performance thresholds are applied.

## Check a laptop budget

Use one saved live report, either `live.json` from your own GGUF or a verified
smoke report. For example, after the before/after demo, check the candidate
against a 512 MiB server budget and a 12-second first-token limit.

```sh
python3 budget.py after.json --max-rss-mib 512 --max-ttft-ms 12000
```

Both limits are required, positive and inclusive. The command reads the file
without running inference. It shows which run and prompt had the highest
server RSS and which had the slowest first token. These can be different
requests. A single slow request can exceed the budget even if the median passes.

| Exit | Verdict | Meaning |
| --- | --- | --- |
| 0 | WITHIN BUDGET | Every measured request was within both limits. |
| 1 | OVER BUDGET | At least one measured value exceeded its limit. |
| 2 | INSUFFICIENT DATA | Mock, incomplete, invalid or inconsistent report. See stderr. |

Local inputs are labeled unverified unless checked against the smoke pins.
A single report can be assessed with unknown CPU quota because this verdict
uses observed measurements only. The two-report checker still requires pinned
inputs and known CPU constraints. Reserve memory for the OS and other apps.
Server RSS excludes other processes, and TTFT excludes server startup. These
thresholds do not enforce resource limits or predict performance on other hardware.

### Use the budget check in local CI

After the before/after demo, save a JSON verdict and preserve the command’s
exit status. Substitute `sample.json` for `after.json` to exercise the mock
refusal offline. It should return 2, even with generous limits.

```sh
(
  status=0
  python3 budget.py --json after.json --max-rss-mib 512 --max-ttft-ms 12000 \
    > budget.json || status=$?
  cat budget.json
  exit "$status"
)
```

With valid arguments, `--json` writes one object to stdout. Schema version 1
uses `exit_code` and `verdict` together.

| Exit | JSON verdict | Data |
| --- | --- | --- |
| 0 | `within_budget` | Both measured maxima meet their ceilings. |
| 1 | `over_budget` | At least one measured maximum exceeds its ceiling. |
| 2 | `insufficient_data` | Empty `metrics` and reason `mock_report`, `invalid_report` or `unreadable_input`. |

For validated live reports, `metrics.peak_rss_mib` and `metrics.ttft_ms`
each contain `observed`, `limit`, `exceeded`, `run` and `case`.
`smoke_inputs_verified` records whether pinned inputs were checked.
A local unpinned run has `mode: live` and a false verification flag.
Mock reports have `mode: mock`. Other rejected reports have null mode.
No JSON file can authenticate a measurement. Only use trusted reports.
Invalid command arguments still exit 2 with usage on stderr and no JSON.

## Shortlist saved CPU configurations

**One-minute demo with saved reports.** Use the `before.json` and `after.json`
from the comparison above, or any two matching live reports. Start with one
budget check, then include the second observation. Neither command runs inference.

```sh
python3 budget.py before.json --max-rss-mib 512 --max-ttft-ms 12000
python3 shortlist.py before.json after.json --max-rss-mib 512 --max-ttft-ms 12000
```

In two saved SmolLM2 Q4_K_M CPU smoke reports (four threads, one short/long
pair each), the first report passed at 256.04 MiB and 10384.138 ms. Adding
the second changed the decision to **OVER BUDGET**. Peak RSS still fit, but
the second long prompt took 12355.815 ms to return its first token. Your
observations will vary. Without saved reports, run
`python3 -m unittest -v test_shortlist` for synthetic multi-configuration checks.

Append more report paths to screen different GGUFs or thread counts. The
command numbers files in argument order and groups them by model SHA-256 and
thread count. A group passes only when **every** request meets both inclusive
limits. Each maximum names its source file number, run and prompt. A group
with any unverified local input carries that label.

Use the same machine under similar load. Recorded CPU, OS, RAM, affinity and
quota constraints must match, as must the server executable digest, version,
run count, prompts, token counts and fixed settings. Different tokenizers can
therefore prevent a match. Metadata cannot establish machine identity or
load. The results cover observed CPU server RSS and latency only, with no
estimate of available GPU memory.

Exit 0 means at least one configuration fit, 1 means all exceeded a limit.
Exit 2 withholds the entire shortlist for fewer than two reports or any
mock, insufficient or incompatible input. Check stderr for the file number
and category. This prevents a rejected repeat from silently changing a verdict.

## Reading the measurements

- Each case starts a fresh single-slot server on IPv4 loopback and shuts it
  down afterward. The short prompt asks for Python memory tips. The long one
  prepends 100 numbered observations. Both are raw text in `fit.py`. Input
  token counts come from the server. The final event must explicitly report
  `truncated: false`. A missing or invalid flag fails the run because the full
  prompt length cannot be confirmed.
- The benchmark reserves 64 of 4,096 tokens for output. After generation it
  rejects reported prompt counts above 4,032 even if the server reports no
  truncation. This budget keeps runs comparable. It cannot establish a model’s
  maximum context or detect silent truncation with plausible counts.
- TTFT starts just before the HTTP request and ends at receipt of the first
  streamed token ID, including connection and prompt processing. Model loading,
  startup warmup and hashing are excluded.
- Output tokens/s is the server's decode rate from `timings.predicted_per_second`.
  The CLI requires 64 streamed IDs and a matching final count. It rejects
  incomplete runs before summarizing them. Greedy generation requests 64
  tokens with EOS ignored, so generated text may be unnatural. Text is discarded.
- Peak RSS is the server process's Linux VmHWM at completion, including
  loading, warmup and resident mapped pages. It excludes other processes,
  GPU memory and swapped pages. Host RAM and CPU counts can exceed container
  limits. Leave headroom for the OS and other workloads.
- One observation per case cannot establish sustained throughput or guarantee
  fit. Hashing can warm the filesystem cache. Repeat under comparable load,
  using the same runtime build, model hash and settings. Runtime defaults
  beyond the explicit options can vary. Older servers without streamed IDs
  or final timing fields may fail. The offline sample remains synthetic.

## License

MIT covers the original code and fixtures here. No runtime or model is
redistributed. Retain the applicable upstream licenses and notices for any
runtime or weights you distribute separately.
