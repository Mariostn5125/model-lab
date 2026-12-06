# model-lab

A test bench for local LLMs on mixed consumer and older datacenter GPUs.

For a given model, quantization and engine it answers three questions:

1. **Does it fit?** VRAM and host RAM at a given context length, worked out before anything is downloaded.
2. **How fast is it?** Prefill and decode speed at 8k, 64k and 256k context, with and without speculative decoding (MTP).
3. **Is it good enough for the job?** Task suites for tool calling, coding, reasoning and long-form writing, scored automatically or by blind A/B judging with a local judge model.

## Parts

- `scout`: discovers models, quantizations and engine forks and screens candidates against a hardware profile
- `fit`: memory calculator for dense and MoE models (expert offload, KV cache types, context length)
- `run`: drives an OpenAI-compatible server or an engine binary and records the results
- `report`: Markdown reports and one results table across runs

## Data

Test cases in this repository are synthetic. Real evaluation data stays outside the repository and is passed in at run time; only aggregate scores are written back.

## Usage

Run these commands from the checkout. Supply your own GGUF file and configured
model endpoint for the first two commands.

```sh
./bin/modellab fit --profile profiles/rtx4080super-16g.toml --gguf model.gguf --context 4096
./bin/modellab run reasoning --model synthetic-model --base-url http://example.com
./bin/modellab scout --profile profiles/rtx4080super-16g.toml --query gguf
./bin/modellab report --runs-dir runs
```

`fit` reads GGUF metadata and reports incomplete estimates when engine allowances
are unknown. `run` supports speed, tools, reasoning, coding, writing, and RP.
`scout --offline` uses previously cached metadata, including stale entries with
their age.

For engines that keep selected tensors memory-mapped on SSD, use
`fit --storage-shard 2` to select the second `--gguf` input or
`--storage-pattern 'engram.*'` to select tensor names. Both options are
repeatable and record `engine_mmap_storage_assumed`. The storage row counts
tensor bytes separately from RAM and VRAM. Use `--host-page-cache-bytes` to
budget host page cache explicitly. Its uncalibrated default is zero.

For `run speed`, set the largest `--contexts` target to the model context limit
minus `--output-tokens` and a chat-template margin. Start with a 512-token margin.
For example, a 262,144-token limit and 128 output tokens give a top target of
261,504 input tokens. Without `/tokenize`, the runner uses up to three
non-streaming warmups to calibrate against the server's reported count. If a probe's count
plus the output reserve exceeds the limit, the cell is unsupported and measured
requests are skipped.

`report` reads stored aggregates and writes `runs/<attempt>/report.md` and
`runs/results.csv`. Use `--run ID` to render Markdown for a single attempt.
The CSV still covers all lineages and uses the latest complete attempt in each
lineage, or the latest partial attempt when none is complete. Use `--out DIR`
to change the output directory and `--csv PATH` to change the CSV location.

## Model registry and test sets

The model library is outside the checkout. Select it with `--library DIR` or
`MODELLAB_LIBRARY`. The default is `~/.local/share/modellab`.

```sh
./bin/modellab registry add demo-model --display-name "Demo model" --base-url http://example.com \
  --served-model-id synthetic-model --context-limit 4096
./bin/modellab registry preset set demo-model --name quick --temperature 0.3 --max-tokens 512
./bin/modellab tests add --model-id demo-model --set rp:small
./bin/modellab tests run --model-id demo-model --set rp:small --preset quick
```

Use `registry list`, `show ID`, `edit ID --set key=value`, and `remove ID` to
manage entries. Lists such as tags and GGUF paths use JSON with `--set`.
`--api-key-env` names a runtime credential environment variable. The registry
stores the variable name. `run` and `fit` accept `--model-id` and `--preset`.
Explicit flags override defaults from the registry. Supplying replacement GGUF
files also clears the original files' storage-shard default. Generation presets
accept sampler settings and flat extra request options. For fit, a preset can
supply `context`, `concurrency`, `kv_type`, `kv_value_type`, and `mtp` through
its engine options. Managed runs still require an explicit engine binary.

`tests list` shows built-in choices and saved selections. Use `tests show` to
inspect a set, and `tests add --private-cases PATH` to attach an external case
file. The tool sets select 5, 20, and all 60 cases by category. The cumulative
RP sets contain 5, 12, and all 15 cases, with long histories in the big set.
`tests run` prints aggregates and stores per-model history in the library. It
keeps public transcripts in `results/<attempt>/transcripts/`, separate from
aggregate reports under `runs/`.

## Settings sweeps

```sh
./bin/modellab tune --model-id demo-model --set tools:small \
  --param temperature=0,0.3 --param top_p=0.85,1 --repeats 2 --save-best quick
```

Use repeated `--param` flags or a workspace JSON file passed to `--grid`, such
as `{"temperature":[0,0.3],"engine_options":{"typical_p":[0.9,1]}}`. The default
grid cap is 24 combinations. `--search random --samples N --seed S` selects a
reproducible subset within that cap. The seed controls selection only. `tune`
sends supported per-request sampler and extra options to the registered
endpoint. Sweeping startup settings such as context size, KV type, batch size,
and MTP requires a managed engine and is outside this command's scope.

Quality is the tools pass rate or the share of RP cases passing every
applicable check. With `--judge-model-id` on RP, quality averages that pass
rate and the mean rubric score scaled from 1–5 to 0–1. Speed averages the
available candidate timing ratios. Each repeat's mean decode tokens per second
is divided by the highest repeat mean, and the lowest mean case latency is
divided by that repeat's mean latency. A ratio is used only when every eligible
repeat supplies it. The default `--weights quality=0.8,speed=0.2` combines these
scores. The table shows the mean combined score and its spread across repeats
(maximum minus minimum), with ties broken by quality then speed. Rows without
enough data to score remain unranked.

Each sweep prints its table, writes JSON to the model's library history, and
stores an aggregate report under `results/<run-id>/`. `--save-best` saves the
winning settings as a preset. Replacing an existing preset requires
`--overwrite`. Interrupting keeps completed combinations in a partial summary.
Registered private sets keep the minimum-count rule and require a permitted
candidate endpoint, plus a permitted judge for RP. Tuning records no transcripts.

## Roleplay evaluation

`run rp` accepts the same model settings as other suites. Add `--size small`
for the smoke set, or `--judge-model-id ID` for the optional judge. A judge can
also be configured through `--judge-base-url` and `--judge-model`. The judge
scores four criteria from 1 to 5. Malformed replies count as `judge_error` and
the same candidate and judge alias is labeled `self_judged`.

The [public RP fixtures](suites/data/rp.json) show the case format. Rule checks
report individual pass rates. Speech recognition uses straight or curly double
quotes and nearby speaker names. The world-action check looks for an unquoted
clause of at least six words containing a world cue or a case-specified keyword.
Character counting uses known names and named speech attributions. Surname
detection checks the capitalized word after the persona name against the case's
allow list. Repetition measures the share of unique six-word sequences also
found in prior assistant turns. Cases can set this threshold, reply length,
character cap, and continuity facts.

Private RP needs an external case file and explicitly permitted candidate and
judge IP endpoints. Both endpoints must be loopback or on an opted-in private
network. Direct runs use `--scratch-dir`, and library tests can use the library's
scratch directory. Private runs publish thresholded aggregates. For persistent
private transcripts, opt in with `--private-transcripts DIR` outside the checkout.

## Development

Requires Python 3.12. No installation or third-party dependencies are needed.

```sh
python3 -m modellab --help
./bin/modellab fit --help
./check.sh
```

Add this checkout's `bin` directory to your shell's `PATH` to invoke `modellab`
directly.

See [the build plan](docs/DESIGN.md) and [current status](docs/STATUS.md).
