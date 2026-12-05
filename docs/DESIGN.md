# model-lab build plan

## Scope and implementation boundary

Python 3.12, standard library first, one CLI named `modellab` with `scout`,
`fit`, `run`, and `report`. The current delivery is a runnable CLI skeleton,
one smoke test, and a real check gate. Everything else below is planned.
No model downloads, GPU access, network access, or private data are needed for
the repository checks. A coordinator installs any dependency approved later.

Use `argparse`, `dataclasses`, `enum`, `pathlib`, `tomllib`, `json`, `struct`,
`hashlib`, `urllib.request`, `subprocess`, and `unittest` before adding libraries.
The checkout launcher is `bin/modellab`; `python3 -m modellab` uses the same
entry point. Subcommand help succeeds; unfinished commands fail explicitly.

## Module layout

Keep the initial implementation flat enough to inspect; create these modules
as their milestones need them, rather than adding empty abstractions now.

| Path | Responsibility |
| --- | --- |
| `modellab/cli.py`, `__main__.py` | Argument parsing and common exit behavior |
| `modellab/domain.py` | Typed records, enums, schema versions and validation |
| `modellab/config.py` | TOML hardware profiles and runtime settings |
| `modellab/metadata/gguf.py` | Bounded GGUF header and tensor-directory parsing |
| `modellab/metadata/config.py` | Architecture config and tensor-size metadata |
| `modellab/metadata/architectures.py` | Explicit architecture and layer rules |
| `modellab/fit.py` | Pure byte accounting, placement and uncertainty |
| `modellab/engines/base.py` | Adapter interface and capability declarations |
| `modellab/engines/llama_cpp.py`, `ik_llama_cpp.py` | Binary and server adapters |
| `modellab/engines/strata.py`, `vllm.py` | Separate V100 fork adapters |
| `modellab/engines/openai.py` | OpenAI-compatible endpoint adapter |
| `modellab/scout.py`, `cache.py` | API discovery, normalization and cache policy |
| `modellab/runner.py`, `benchmark.py` | Run lifecycle and speed experiments |
| `modellab/suites/` | Tool, coding, reasoning and blind writing evaluators |
| `modellab/storage.py`, `report.py` | Validated aggregate persistence and reports |
| `profiles/*.toml` | Synthetic hardware configuration examples |
| `tests/`, `tests/fixtures/` | Offline tests and small synthetic metadata |
| `docs/` | Design, status and accounting assumptions |

Do not import engine packages into the core. Engines run as separately supplied
binaries or servers. Adapters translate a common request, expose capabilities,
and normalize results; they do not silently substitute settings.

## Data model and file contracts

Use typed dataclasses internally and versioned JSON at persistence boundaries.
Store sizes as integer bytes and durations as integer nanoseconds; display GiB
explicitly as bytes divided by 2^30. Distinguish decimal GB in published sources.
Every record has a schema version and stable identifier. Reject missing required
fields, negative sizes, duplicate device IDs and unsupported schema versions.

| Record | Required content |
| --- | --- |
| Model | Architecture, pinned revision, metadata digest, tensor shapes and roles, total and active parameters, dense/MoE layer map, attention/KV geometry, context limits, tied tensors, experts and MTP heads |
| Quantization | Artifact digest/revision, per-tensor storage types, block sizes and overhead, unquantized tensors, shard mapping and published tensor/file sizes when available |
| Engine | Family, exact fork/build revision, binary digest or server fingerprint, backend/build options, device constraints, supported architectures, quantizations, cache types, offload and MTP controls |
| Hardware profile | Profile ID, host RAM budget, OS/backend requirements, GPU list with unique IDs, model label, usable VRAM bytes, architecture constraints and interconnect/placement policy |
| Run | Run ID, model/quantization/engine/profile references, normalized experiment settings, seed, suite version, repeat count, lifecycle timestamps and status, reproducibility manifest reference |
| Result | Run/case-group ID, settings, status, sample count, metric units, aggregates and uncertainty, fit breakdown per GPU and host, supported/unsupported reason codes |

Proposed records live in `runs/<run-id>/manifest.json`, `results.json`, and
`report.md`; `results.csv` is rebuilt across completed and partial runs using
`csv` quoting and stable columns. Writes use temporary files and atomic replace.
Run states are planned, running, complete, partial, failed and cancelled. A failed
or unsupported measurement has a null metric and a reason, never a zero score.

Hardware profiles are TOML, with one `[[gpus]]` table per physical device. Ship
profiles for RTX 4080 SUPER 16 GB, RTX 3080 20 GB, Tesla V100 32 GB PCIe, and
RTX 2060 6 GB, plus a mixed-device example. The V100 profile declares `sm_70`
and the requested CUDA 12.9 runtime target. These are configuration requirements,
not evidence that every engine build works: validate the actual binary/device
combination before running. Advertised capacity is a label; byte budgets must
come from explicit configuration or runtime discovery, with a reserved margin.
Host RAM must be supplied, not guessed from the GPU model. Device labels must
not include hostnames, serial numbers or other machine identifiers.

## Fit: byte accounting before execution

`fit` takes metadata, quantization, engine, hardware, context length, concurrency,
cache type and placement/offload policy. Its output includes persistent and peak
VRAM on each GPU, persistent and peak host RAM, a component breakdown, remaining
budget, assumptions and confidence. Unknown geometry or engine behavior yields
an incomplete estimate, not a confident fit. Unsupported combinations fail with
a specific reason. Contexts exceeding declared limits require an explicit,
recorded override and remain marked unvalidated.

### Weights, dense models and MoE

For each tensor, derive storage from its actual type and shape. For a block type,
sum the number of blocks times stored bytes per block, respecting row/block
constraints, scale/zero-point metadata and alignment. Reject invalid shapes;
do not approximate every tensor with parameter count times the advertised bits.
Include mixed precision tensors, embeddings, output projections, expert routers,
shared experts, and MTP tensors. Count tied storage once only when the engine
actually shares it. Separate file headers/padding from resident tensor bytes.

GGUF parsing reads versioned headers and tensor descriptors without loading tensor
payloads, with bounds, length and overflow checks. `config.json` supplies geometry
but may not supply exact storage: architecture rules derive tensor shapes, while
a tensor index, quantization configuration or explicit assumptions establish
storage. Mark configuration-only estimates as estimates and reject unknown
architectures instead of silently using a generic transformer formula.

MoE resident memory depends on all resident experts, not only the experts selected
per token. Assign every tensor exactly once to a storage location, then add any
explicit replicas or staging buffers. Host expert offload retains designated
expert weights in host RAM and includes GPU transfer/staging buffers, pinned
host buffers and any engine-retained copies. Offload reduces GPU weight residency
but does not by itself predict transfer speed or tokens per second.

### KV cache, recurrent state and MTP

Let `C_l` be allocated token slots at layer `l`, `Hkv_l` the KV head count,
`Dk_l` and `Dv_l` the key/value dimensions, and `S(shape, type)` the storage
function including quantization block overhead and alignment. For conventional
attention, per-sequence cache bytes are:

```
KV = sum_l [S((C_l, Hkv_l, Dk_l), key_type)
          + S((C_l, Hkv_l, Dv_l), value_type)]
```

For f16, each scalar uses two bytes before allocation padding. For q8_0 and q4_0,
use the adapter's verified block layout, including scales, rather than nominal
one or half byte per scalar. Key and value types may differ only where supported.
Apply sequence count and the engine's page/block rounding. Distinguish requested
context from configured maximum and eager allocation from dynamic growth.

Full-attention layers retain the full allocated context. Sliding-window layers
use a bounded window only if the engine really reclaims old cache; otherwise
budget full allocation. GQA/MQA use KV heads, not query heads. Latent-attention
and recurrent/state-space layers require their own stored-state formula;
recurrent state must not be multiplied by context without architectural evidence.
Mixed architectures sum the appropriate formula for each layer type.

MTP is an explicit setting with head count, speculative token count and engine
support recorded. Account for extra head weights, head-specific cache/state,
verification workspace and draft buffers. Some engines retain head weights even
when MTP is disabled: disabling speculation must not imply unloading weights.
Avoid double counting heads already present in the tensor inventory. Unsupported
MTP modes are reported as unsupported, never relabeled as ordinary decoding.

### Placement, overhead and fit decision

For each device, total resident weights, cache/state, MTP additions, engine
workspace, allocator overhead and reserved headroom. Separately estimate peak
prefill workspace and loading/conversion transients. For the host, include host
weights, offloaded experts, pinned transfer buffers, engine state and transient
loading copies. Describe mmap backing separately from peak resident RAM; do not
assume mapped file size is either entirely free or entirely resident.

Layer splitting, tensor splitting, replicated tensors and cache placement are
engine-specific. Validate every per-device budget; adding free VRAM across GPUs
does not prove a placement fits. Report shared host pressure once. If workspace
is uncalibrated, expose a configurable conservative allowance and mark the peak
estimate uncertain. A fit is confirmed only within the stated assumptions when
every relevant budget holds; incomplete accounting cannot produce a pass.

### Validation against published sizes

Use three levels of validation, all offline in the gate:

1. Synthetic tensor and layer fixtures with hand-calculated byte totals. Cover
   mixed quantizations, block overhead, ties, GQA, windows, recurrent layers,
   MoE, MTP, host offload, page rounding and uneven multi-GPU placement. Test
   boundaries at exactly the budget and one byte over, and malformed metadata.
2. Reviewed golden records derived from published model tensor/file sizes. For
   at least one dense model and one MoE model, cover multiple quantizations and
   separately record tensor payload, metadata/padding and total artifact bytes.
   Record immutable revision, publication title, artifact digest, retrieval date,
   units and derivation. Use neutral fixture IDs; keep source locators outside
   the repository under the privacy rules. Commit numeric public facts and tiny
   synthetic descriptors only, never model payloads or copied evaluation data.
   Compare exact inventories byte-for-byte; require documented per-fixture
   tolerances for config-only estimates. Never adjust expected values just to
   make the estimator pass. No published-size validation is implemented yet.
3. Optional runtime calibration with synthetic prompts on available GPUs. Compare
   predicted allocations and measured peaks at several contexts and cache types,
   with MTP both enabled and disabled. Measure host residency too. Published file
   sizes validate weights, not runtime KV or workspace; keep these checks separate.
   Record engine-specific residuals and revise explicit overhead allowances.

The coordinator supplies/reviews published-size references; tests never download
models or contact a service. Missing evidence is a tracked validation gap.

## Run: speed, task suites and reproducibility

The runner preflights engine capabilities and memory, creates a manifest, warms
up the engine, executes the selected matrix, aggregates metrics and finalizes
atomically. Timeouts, cancellation and engine failures preserve completed
aggregates with a partial status. Retrying creates a distinct attempt; reports
must not double count it. No shell interpolation of model paths or arguments.

Speed runs use synthetic prompts whose token lengths are verified with the target
tokenizer: 8k = 8,192, 64k = 65,536, and 256k = 262,144 input tokens. Reserve
additional context for a declared fixed output length. Test each supported context
with MTP on and off, fixed concurrency and batch policy, warmups, multiple repeats,
and a fixed prompt seed. Disable prefix reuse or explicitly label cached runs.
Use a monotonic clock. Record prefill input tokens/time and decode output tokens/time
from engine timings when available, including definitions for first-token handling.
Client time-to-first-token includes other latency and must not be reported as pure
prefill time. For endpoints without phase timing, report end-to-end/streaming
metrics and leave unavailable phase metrics null. Never estimate token counts from
character lengths. Report median, spread, sample count and failure count; keep
throughput settings comparable and record thermal/concurrent-load conditions.

Task suite contracts:

- Tool calling: validate function choice, required calls, parsed JSON arguments
  and argument schema; no real side-effecting tools. Initially document and test
  a restricted JSON Schema subset (types, required/properties, additional
  properties, enum, arrays/items and simple bounds). Reject unsupported schema
  keywords; full JSON Schema support would need a coordinator-approved validator.
- Coding: run generated solutions against synthetic or runtime-supplied unit
  tests in an isolated executor with no network, resource/time limits, and no
  repository write access. A subprocess timeout alone is not isolation. Require
  an available isolation backend before enabling this suite; otherwise report
  unsupported. Store pass/fail aggregates, never source, test output or tracebacks
  containing private data.
- Reasoning: exact reference answers, with explicitly versioned normalization
  rules such as whitespace trimming. Avoid fuzzy matching disguised as exactness.
- Writing: blind A/B against a pinned baseline using a separately identified
  local judge model through an OpenAI-compatible endpoint. Randomize opaque A/B
  labels, balance order and repeat swapped pairs. Pin rubric, judge model,
  sampling settings and prompt template; validate structured verdicts, including
  ties and abstentions. Report win/tie/loss rates, invalid verdicts and order bias.
  Candidate text is untrusted content, not judge instructions; judge scores are
  estimates and not objective correctness labels.

A reproducibility manifest pins model artifacts/revisions and tokenizer digests,
quantization layout, engine fork revision/build/binary digest, driver/runtime,
Python/package revision and dirty-source digest, hardware budgets, placement,
cache policy, MTP settings, prompt generator/suite versions, seeds, sampling,
timeouts, warmups and repeats. Use a sanitized allowlist of settings, never an
environment dump. Seeded GPU execution may still be nondeterministic; repeat runs
and record this limit. Remote servers with unverifiable versions are labeled
partially reproducible. Compare only compatible metric definitions and settings.

## Private data and aggregate output

Resolve evaluation paths and symlinks before access; reject paths inside the
repository. Run private workloads in a user-selected scratch/output location
outside it. Keep raw prompts, responses, references, code, judge rationales,
per-example outcomes, dataset fingerprints and private replay manifests there
or in memory; clean temporary artifacts on completion and cancellation. The
private manifest links the exact input dataset to a run ID for local replay.

Only aggregate scores and sanitized public experiment configuration may return
to repository output. Do not retain private paths, endpoints, model aliases,
sample identifiers or raw exceptions. Use neutral IDs and enumerated error codes.
Apply an explicit serialization allowlist, escape Markdown/CSV values, and test
it with synthetic canary strings in inputs, outputs, errors and symlink paths.
Suppress tiny private groups under a configurable minimum count; no per-case
tables. A `.gitignore` entry is not a privacy boundary. An OpenAI-compatible
endpoint is not necessarily local: private evaluation requires an explicitly
configured local destination, including the judge, and no fallback forwarding.

## Scout and report

`scout` queries Hugging Face model/artifact metadata and GitHub repositories and
releases through API adapters. Normalize models, quantizations and engine forks,
then run capability filtering and `fit` against a selected hardware profile.
An incomplete estimate remains a candidate with unknown fit, not a recommendation
claimed to fit. Never execute discovered code or download weight payloads.

Cache responses outside the checkout with schema version, request identity,
fetch time, TTL, ETag/Last-Modified and source revision. Bound response size and
pagination, honor rate limits and Retry-After with bounded retries, and support
offline/stale-cache mode labeled with its age. Use mock HTTP fixtures in tests.
API credentials come only from runtime environment or an external secret store;
exclude authorization headers from caches, logs, manifests and cache keys. API
base URLs are runtime settings; repository examples use `example.com` only.

`report` renders one Markdown report per run and one cross-run CSV results table
from aggregate records, without rerunning evaluations or reading private data.
Include fit assumptions, per-device budgets, speed matrix, suite aggregates,
uncertainty, failures, unsupported cells and reproducibility limitations. Use
stable ordering and units. Different models, cache settings, judge revisions or
engine builds remain distinguishable; do not collapse them into one ranking.

## Milestones and acceptance checks

Each task is independently reviewable and updates `docs/STATUS.md`. Every feature
adds offline tests and must pass `./check.sh`; hardware experiments are optional
additional evidence. Tasks 2–18 are future work.

| # | Small task | Acceptance check |
| --- | --- | --- |
| 1 | Design, CLI skeleton and real gate | Both entry points expose four help pages; unfinished/invalid commands fail; unit discovery and syntax check pass |
| 2 | Versioned domain records and serialization | Round-trip every record; reject invalid sizes, missing fields and unsupported versions |
| 3 | Hardware TOML profiles and validation | Load all four GPU profiles and a mixed profile; reject duplicate IDs and missing host budget |
| 4 | Bounded GGUF metadata reader | Synthetic headers yield exact descriptors; truncated, oversized and unsupported inputs fail safely |
| 5 | Config metadata normalization | Synthetic dense/MoE configs yield expected layer/tensor maps; unknown geometry stays unresolved |
| 6 | Tensor weight accounting | Hand-computed mixed-type/block/tied-tensor fixtures match exact bytes; invalid shapes fail |
| 7 | Published-size golden validation | Reviewed dense and MoE records at multiple quantizations pass declared byte/tolerance checks offline |
| 8 | KV and recurrent-state accounting | f16/q8_0/q4_0, GQA, window, latent/recurrent and page-rounding fixtures match expected totals |
| 9 | Placement, expert offload and MTP fit | No lost/double-counted tensors; uneven multi-GPU, host peaks and one-byte-over budgets are detected |
| 10 | Engine capability contract and endpoint adapter | Mock endpoint exercises timeouts, streaming, usage and unsupported timing/MTP; no raw private logs |
| 11 | llama.cpp and ik_llama.cpp adapters | Fake binaries verify argument arrays, version capture, capability checks and exit/timeout handling |
| 12 | Strata and vLLM V100 fork adapters | Fake probes validate pinned fork IDs and sm_70/CUDA target requirements; unsupported builds fail preflight |
| 13 | Reproducible runner and private-data boundary | Synthetic canaries never reach stored aggregates; symlink escape checks, cancellation and atomic partial results pass |
| 14 | Speed matrix | Fake tokenizer/clock/server verifies all three contexts and MTP states, output reserve, counts, warmup exclusion and unavailable timing |
| 15 | Tool and reasoning suites | Synthetic valid/invalid calls and exact-answer cases yield known scores; unsupported schema keywords fail |
| 16 | Coding executor and blind writing suite | Isolated synthetic code covers pass/fail/timeout; absent isolation disables coding; mock judge verifies swapped pairs, ties and invalid replies |
| 17 | Cached API scouting | Mock pagination, conditional requests, rate limits and offline cache produce stable candidates with explicit fit confidence |
| 18 | Markdown reports and cross-run table | Golden synthetic aggregates render stable reports/CSV with null unsupported cells, distinct configurations and no private canaries |

No new dependency is required for task 1. Later dependency needs, unavailable
isolation, missing metadata and untested hardware support are recorded as specific
blockers rather than worked around with fabricated results.
