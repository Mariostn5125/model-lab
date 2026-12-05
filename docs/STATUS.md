## Done

- Repository started.
- Added `docs/DESIGN.md`: module layout, data contracts, fit accounting and
  validation strategy, reproducibility/privacy rules, and 18 acceptance-based
  milestones.
- Added the standard-library `modellab` package and CLI stubs for `scout`, `fit`,
  `run`, and `report`, available through `python3 -m modellab` and `bin/modellab`.
- Added one smoke test covering both entry points, help, unfinished commands and
  invalid arguments. Replaced the placeholder gate with unit discovery and a
  syntax check.
- Milestone 2: added versioned `Model`, `Quantization`, `Engine`,
  `HardwareProfile`, `Run` and `Result` dataclasses, typed nested metadata and
  enums, and deterministic JSON serialization that preserves caller-supplied
  IDs and integer byte/nanosecond values. Validation rejects missing/unknown
  fields, invalid types, negative sizes, duplicate GPU IDs and unsupported
  schema versions. Failed/unsupported results require null metrics and a reason.
- Milestone 3: added strict TOML profile loading and five synthetic examples:
  `rtx4080super-16g`, `rtx3080-20g`, `v100-32g-pcie`, `rtx2060-6g`, and
  `mixed-v100-rtx4080super`. The V100 entries declare `sm_70` and CUDA `12.9`.
  Host RAM and VRAM budgets are explicitly marked as placeholders. Each GPU's
  usable VRAM includes its reserved margin; subtract the margin once to obtain
  the workload budget. GPU IDs identify logical slots within a profile only.
- Milestone 4: added `read_gguf`/`load_gguf` for little-endian GGUF v2/v3 headers,
  scalar/array metadata and tensor descriptors. Names, shapes, GGML types and
  relative offsets are preserved; parsing stops before padding and payloads.
  Limits cover metadata bytes, counts, strings, arrays, dimensions, element/byte
  overflow, alignment and file ranges. Duplicate names/keys, overlapping tensor
  ranges, malformed metadata, truncation and unsupported formats fail clearly.
  Initial tensor storage types are F32, F16, Q4_0 and Q8_0.
- Milestone 5: added `normalize_config`/`load_config` with explicit Llama dense
  and Qwen2-MoE rules for attention, GQA dimensions, dense/routed/shared expert
  tensors, sparse-layer schedules, sliding windows, biases and embedding ties.
  Config normalization produces `Model`; `normalize_gguf` produces `Model` and
  `Quantization` from observed tensors and caller-supplied artifact identity.
  Parameter counts are logical geometry, not runtime memory estimates. A GGUF
  metadata-prefix digest is never substituted for a full artifact digest.
- Unknown architectures and missing geometry raise `UnresolvedMetadata` with a
  reason. Nonzero MTP counts are recognized but remain unresolved because the
  supported base rules do not define fork-specific MTP tensor layouts. GGUF
  multi-shard assembly, per-layer window rules, additional storage types and
  big-endian files are outside the initial supported subset. No invented
  geometry, quantization or published-size references are produced.
- Verified `./check.sh`: all 47 tests pass, including generated GGUF fixtures,
  guarded no-payload reads, adversarial bounds/truncation checks, dense/MoE layer
  and tensor maps, unresolved inputs, record round trips and hardware profiles;
  syntax compilation passes. Domain records and CLI behavior remain unchanged.
  No new dependencies were added or installed; no downloads were performed.

## Next

- Implement tensor weight accounting, published-size validation, KV/state math
  and placement/offload fit (milestones 6–9). Milestones 2–5 are complete for the
  documented initial metadata subset. Add explicit rules and synthetic fixtures
  before supporting more architectures, storage types or MTP layouts.
- Implement engine adapters, reproducible evaluation, cached scouting and reports
  following milestones 10–18. Commands currently fail explicitly after parsing;
  no discovery, fit calculation, evaluation or report generation is implemented.
- Add reviewed published-size golden records before claiming validated fit math.

## Blocked

Nothing for milestones 4–5's supported subset. Later work needs reviewed public size references and
hardware calibration; coding evaluation requires an isolation backend. No new
dependencies were added or installed.
