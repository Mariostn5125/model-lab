# model-lab

A test bench for local LLMs on mixed consumer and older datacenter GPUs.

For a given model, quantization and engine it answers three questions:

1. **Does it fit?** VRAM and host RAM at a given context length, worked out before anything is downloaded.
2. **How fast is it?** Prefill and decode speed at 8k, 64k and 256k context, with and without speculative decoding (MTP).
3. **Is it good enough for the job?** Task suites for tool calling, coding, reasoning and long-form writing, scored automatically or by blind A/B judging with a local judge model.

## Parts

- `scout`: finds new models, quantizations and engine forks that fit the configured GPUs
- `fit`: memory calculator for dense and MoE models (expert offload, KV cache types, context length)
- `run`: drives an OpenAI-compatible server or an engine binary and records the results
- `report`: Markdown reports and one results table across runs

## Data

Test cases in this repository are synthetic. Real evaluation data stays outside the repository and is passed in at run time; only aggregate scores are written back.

## Development

Requires Python 3.12. No installation or third-party dependencies are needed.

```sh
python3 -m modellab --help
./bin/modellab fit --help
./check.sh
```

Add this checkout's `bin` directory to your shell's `PATH` to invoke `modellab`
directly. The four subcommands currently provide help and exit with an explicit
not-implemented error when invoked; they do not perform model work yet.

See [the build plan](docs/DESIGN.md) and [current status](docs/STATUS.md).
