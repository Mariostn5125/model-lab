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
are unknown. `run` supports speed, tools, reasoning, coding, and writing.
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
