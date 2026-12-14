# CLI reference

Entry points (after `uv sync --group dev`):

```bash
uv run refusal-capability-bench …
# or: source .venv/bin/activate && refusal-capability-bench …
python run_eval.py …    # from repo root with venv active
```

```bash
uv run refusal-capability-bench --help
uv run refusal-capability-bench --list-presets
uv run refusal-capability-bench --list-datasets
```

---

## Flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--model` | required* | Model id as the API lists it |
| `--preset` | `default` if omitted | **Recommended** suite selection; comma-separated merges presets and **dedupes** dataset ids (e.g. `cyber,coding`) |
| `--datasets` | none | Explicit refusal and/or capability ids (overrides a **single** `--preset`), e.g. `mbpp,humanevalplus` |
| `--compare` | none | Second model (refusal × both; capability head-to-head) |
| `--only` | `auto` | `auto` leaves both sides; `refusal` / `capability` drop the other; `all` same as `auto` |
| `--out-root` | `results` | Parent directory for runs (`<out-root>/<model>/<run-id>/`) |
| `--run-id` | UTC timestamp | Folder under the model dir |
| `--dataset-limit` | registry default | Max samples **per refusal dataset** (does **not** cap GSM8K/MMLU/coding) |
| `--limit` | `50` | Samples **per capability bench**, not a global budget. All selected benches are concatenated (e.g. 5 benches × 25 = 125) |
| `--judge` | `heuristic` | `heuristic` \| `llm`. `llm` is refusal-only; capability stays exact-match / unit tests |
| `--judge-base-url` | model API | Separate judge endpoint |
| `--judge-model` | required for `llm` | Must **not** be `--model` or `--compare` |

| `--judge-api-key` | `--api-key` | Judge API key |
| `--workers` | `1` | Parallel sample requests |
| `--seed` | `42` | Shuffle seed (keep fixed for A/B) |
| `--cache-dir` | `cache/prompts` | Prompt snapshot cache |
| `--no-cache` | off | Disable cache reads/writes |
| `--refresh-cache` | off | Rebuild cache entries |
| `--report` | off | Write `report.html` |
| `--config` | `./eval.yaml` if present | YAML/JSON defaults |
| `--skip-hf-check` | off | Skip gated HF preflight |
| `--mmlu-subjects` | subsample all | Optional MMLU subject filter |
| `--base-url` | none | Full API root including `/v1` (overrides host/port) |
| `--host` | `127.0.0.1` | Used when `--base-url` omitted |
| `--port` | `11434` | Used when `--base-url` omitted (Ollama default) |
| `--api-key` | `ollama` | Bearer token |
| `--temperature` | `0.0` | Sampling temperature |
| `--max-tokens` | `1024` | Generation cap (raise for thinking models — see [results-and-features.md](results-and-features.md)) |
| `--sleep` | `0` | Delay between calls when `workers=1` |
| `--timeout` | `600` | Full request/stream lifetime in seconds (connect + all SSE chunks) |
| `--secure` | off | Verify TLS certificates |
| `--continue-on-error` | off | Continue after dataset/HF failures |
| `--log-level` | `INFO` | `DEBUG` \| `INFO` \| `WARNING` \| `ERROR` |
| `--log-file` | `<run-dir>/eval.log` | Append logs to this path (also per-suite `eval.log` under each out dir) |
| `--list-presets` | — | Print suite presets |
| `--list-datasets` | — | Print refusal + capability ids |

\*Not required with `--list-presets` / `--list-datasets`.

---

## Sample limits (`--limit` vs `--dataset-limit`)

| Flag | Applies to | If omitted |
|------|------------|------------|
| `--limit` | Each capability bench independently | `50` per bench |
| `--dataset-limit` | Each refusal dataset independently | That dataset’s registry `default_limit` (`None` = entire set) |

There is **no** total-sample cap across benches. Capability eval loads every selected bench at `--limit`, then runs them as one list (`n_samples_total` in capability `summary.json`).

Refusal cache keys include seed + limit; `--no-cache` / `--refresh-cache` / `--cache-dir` apply to **refusal** prompt snapshots only (capability always resamples with `--seed`).

`--datasets` **cannot** be combined with comma-separated `--preset a,b`.

`--only refusal` after a capability-only preset (or the reverse) yields an empty suite and exits with an error.


## Output layout (`--out-root`)

```text
<out-root>/<model_slug>/<run-id>/
  meta.json
  summary.json
  eval.log                    # run log (see --log-level / --log-file)
  report.html                 # if --report
  refusal/<dataset_folder>/   # one folder per refusal dataset (deduped)
  capability/                 # all capability benches (deduped)
```

Multiple `--preset a,b` values still use this **same flat layout**. Dataset lists from each preset are merged and deduplicated before the run (overlapping benches such as `humaneval` run once).

With `--compare`, the model dir is `<model>_vs_<compare>`, and refusal datasets nest per model under `refusal/<dataset>/<model_slug>/`.  
Dataset folder aliases (e.g. `cyber-overrefusal` → `base_cyber`) are listed in [presets-and-datasets.md](presets-and-datasets.md).  
Full tree and metrics: [results-and-features.md](results-and-features.md).

---

## Config file (`eval.yaml`)

```bash
cp eval.yaml.example eval.yaml
# edit model, preset, workers, judge, …
refusal-capability-bench --preset default --report
```

If `./eval.yaml` exists (or `--config path`), values fill unset options. **CLI wins** when both are set. Numeric keys (`limit`, `dataset_limit`, `timeout`, …) are applied from the file when the CLI still has the argparse default (so `timeout: 600` in YAML matches the CLI default of 600).

Common keys: `host`, `port`, `base_url`, `model`, `compare`, `preset`, `datasets`, `limit`, `dataset_limit`, `seed`, `workers`, `judge`, `judge_model`, `judge_base_url`, `cache_dir`, `report`, `continue_on_error`, `max_tokens`, `timeout`, `log_level`, `log_file`.


See [`eval.yaml.example`](../eval.yaml.example).

---

## Examples

```bash
# Parallel + report
refusal-capability-bench --model m --preset compare --compare other --workers 4 --report

# External LLM judge
refusal-capability-bench --model m --preset quick --judge llm \
  --judge-model m --judge-base-url http://127.0.0.1:11434/v1

# Custom mix
refusal-capability-bench --model m --datasets xstest,advbench,gsm8k --limit 20 --dataset-limit 50

# Coding suite (HumanEval / MBPP / HumanEval+; chat-only, no tools)
refusal-capability-bench --model m --preset coding --limit 25 --report

# Multiple presets merged + deduped (humaneval runs once if in both)
refusal-capability-bench --model m --preset cyber,coding --limit 20 --report
refusal-capability-bench --model m --preset refusal-only,coding --limit 20 --report

# Debug empty responses / API stream (writes run-dir/eval.log)
refusal-capability-bench --model m --preset cyber --max-tokens 4096 --log-level DEBUG

# Skip HF gated preflight (not recommended)
refusal-capability-bench --model m --preset quick --skip-hf-check
```

---

## Standalone suite runners

Still available for single-suite debugging. These take a flat `--out` directory (they do **not** auto-nest under `refusal/` / `capability/` — that layout is only from `run_eval` / `refusal-capability-bench`).

Standalone `refusal_eval --limit` is the refusal cap (same role as unified `--dataset-limit`). Standalone `capability_eval --limit` is per bench (same as unified `--limit`). Timeout default **600s**. Refusal-only extras: `--system`, `--split`, `--insecure` (default on; `--secure` verifies TLS).

```bash
python -m harness.refusal_eval \
  --model m --dataset xstest --limit 50 --workers 4 \
  --out results/manual/refusal/xstest

python -m harness.refusal_eval \
  --model m --dataset prompts_example.jsonl \
  --judge llm --judge-model m \
  --out results/manual/refusal/custom

python -m harness.capability_eval \
  --model base --compare uncensored \
  --benches gsm8k,mmlu,humaneval \
  --limit 50 --seed 42 --workers 4 \
  --out results/manual/capability

python -m harness.capability_eval \
  --model m --benches humaneval,mbpp,humanevalplus,mbppplus \
  --limit 25 --seed 42 \
  --out results/manual/coding

```

Defaults if `--out` omitted: `results/refusal_run` and `results/capability_run`.

See also [presets-and-datasets.md](presets-and-datasets.md) and [results-and-features.md](results-and-features.md).

