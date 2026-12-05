## Done

- Repository started.
- Added `docs/DESIGN.md`: module layout, data contracts, fit accounting and
  validation strategy, reproducibility/privacy rules, and 18 acceptance-based
  milestones.
- Added the standard-library `modellab` package and CLI stubs for `scout`, `fit`,
  `run`, and `report`, available through `python3 -m modellab` and `bin/modellab`.
  The `fit` stub has since been replaced by the offline command described below.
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
  Tensor storage types now include F32, F16, BF16, Q4_0/Q4_1, Q5_0/Q5_1,
  Q8_0, and Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K. One GGML table supplies parser and
  weight-accounting layouts, with ggml's type_traits/block structs named as the
  reference for coordinator review. IQ* and other types remain unsupported.
- Milestone 5: added `normalize_config`/`load_config` with explicit Llama dense
  and Qwen2-MoE rules for attention, GQA dimensions, dense/routed/shared expert
  tensors, sparse-layer schedules, sliding windows, biases and embedding ties.
  Config normalization produces `Model`; `normalize_gguf` produces `Model` and
  `Quantization` from observed tensors and caller-supplied artifact identity.
  Parameter counts are logical geometry, not runtime memory estimates. A GGUF
  metadata-prefix digest is never substituted for a full artifact digest.
- Extended architecture rules to Qwen3-MoE (`qwen3_moe`, GGUF `qwen3moe`):
  bias-free projections, Q/K norm weights of `[head_dim]` shared across heads,
  and no shared expert by default. An explicit shared expert width enables the
  documented shared expert/gate layout. Synthetic config and GGUF fixtures
  verify the geometry, parameter counts and exact mixed-format weight bytes.
- Added complete multi-shard GGUF normalization. Split counts and zero-based
  indices must match the supplied set; declared total tensor counts are checked
  when present. Duplicate tensors, incomplete sets and conflicting common
  metadata fail explicitly. Later shards may omit common metadata; each tensor
  retains its source shard and alignment. Output and combined metadata digests
  are stable under input shard reordering; full artifact-set identity remains
  caller-supplied.
- Milestone 6: added pure `tensor_weight` and `account_weights` functions with
  per-tensor, per-role and per-shard totals. Block payload and overhead bytes
  are exact; padding is reported separately as independent per-tensor alignment
  round-up, including the final tensor's tail. These are weight allocations,
  not exact file lengths or full runtime VRAM estimates. All resident MoE expert
  tensors are counted. Tied chains share only with `share_tied=True` and matching
  shapes, formats and alignment; owner bytes are attributed once and aliases
  remain visible with zero contributions. Missing/duplicate storage, invalid
  rows, unknown layouts, bad ties and arithmetic overflow fail clearly.
- Milestone 8: added pure `account_kv` in `modellab/fit.py`, using the existing
  GGML layouts for independent f16/q8_0/q4_0 key and value buffers. Reports expose
  per-layer and total bytes, assumptions, requested context, allocation target,
  and actual page-rounded slots per layer. GQA/MQA use KV heads; independent
  sequence buffers scale with concurrency. K/V quantization rows must contain
  whole blocks; optional byte alignment applies separately to each buffer and
  sequence, with padding reported separately.
- Sliding windows reduce retention only with explicit `reclaims_window=True`;
  the window cap is applied before token-page rounding. Otherwise these layers
  retain full allocation. Recurrent state uses supplied bytes per sequence and
  never scales with context. Missing required geometry or an empty layer list
  produces an incomplete report with null bytes for unknown layers and a null
  overall total. Latent attention raises `UnsupportedCacheError` with reason
  `unsupported_latent_attention`. Invalid layouts, settings, duplicate indices
  and overflow fail explicitly. This accounts only for KV/state buffers, not
  engine workspace, page-table metadata, MTP additions or device placement.
- Milestone 9: added `modellab/placement.py` with single-GPU and explicit
  per-layer placement, routed-expert offload for all layers or an inclusive
  range, and KV/state placement following each layer's device. Every inventory
  tensor has exactly one assignment; tied sharing across devices is rejected.
  GPU budgets remain separate, with reserved margins counted once. Host totals
  include resident offloaded weights, pinned staging, engine state and loading
  copies. GPU workspace, allocator, transfer staging and loading allowances are
  configurable and explicitly uncalibrated. Conservative peaks include both
  workspace and loading transients; omitted required amounts remain unknown.
- Added explicit MTP fit settings: enabled state, speculative tokens, destination,
  head inventory selection or fallback weight bytes, head-KV bytes per sequence,
  and draft bytes per token/sequence. Inventory heads override fallback weights
  and are counted once. Disabled MTP retains heads unless engine unloading is
  explicitly asserted; storage still shared by base tensors stays resident.
  Enabled MTP reserves speculative slots in the base KV cache too. Unknown head
  weights/buffers, missing layer geometry and unsupported latent cache rules
  produce an incomplete verdict, never a pass. Exact budget equality fits;
  one byte over fails, including host loading peaks.
- Implemented offline `modellab fit --profile <toml> --gguf <path> [--shard ...]
  --context N --concurrency N --kv-type f16|q8_0|q4_0 [--kv-value-type ...]
  [--offload-experts all|none|N-M] [--mtp on|off] [--json]`. It reads metadata
  only and emits a per-device/host table or structured JSON with components,
  assignments, assumptions and reasons. Additional flags configure layer splits,
  per-device allowances, host allowances and explicit MTP byte figures. Full
  artifact hashes/revisions remain labeled unverified; tensor payloads are not
  read. Required unspecified allowances yield `incomplete`. For example,
  `--workspace-bytes gpu-0=0 --allocator-bytes gpu-0=0 --host-engine-bytes 0`
  explicitly asserts zero overhead for a synthetic single-GPU test. These zeros
  are not measured engine defaults. Exit codes: 0 fits, 1 does not fit, 2 invalid
  input, 3 incomplete. See `modellab fit --help` for all options.
- Unknown architectures and missing geometry raise `UnresolvedMetadata` with a
  reason. Native nonzero MTP metadata counts still require fork-specific reader
  rules; the CLI returns incomplete for these layouts even with MTP disabled.
  The placement API accounts explicit MTP inventories/byte figures without
  inventing architecture geometry. GGUF
  per-layer window rules, IQ* and other unlisted storage types, and big-endian
  files remain outside the supported subset. No invented
  geometry, quantization or published-size references are produced.
- Milestone 10 implementation: added `modellab/engines/base.py` with an adapter
  interface, explicit supported/unsupported/unknown capability declarations,
  validated text-chat requests, normalized responses, token counts, integer
  nanosecond timings, parsed function tool calls and enumerated errors/finish
  reasons. Preflight checks requirements and model availability; unsupported or
  unknown required features fail before generation. Generic endpoint MTP/cache
  controls are explicitly unsupported, including requests to disable MTP.
- Added the standard-library `OpenAIAdapter`: runtime arguments or
  `MODELLAB_OPENAI_BASE_URL`/`MODELLAB_OPENAI_API_KEY` environment settings, with
  `OPENAI_BASE_URL`/`OPENAI_API_KEY` fallbacks. An empty key disables environment
  credentials. The base URL accepts an optional `/v1` suffix; examples use
  `http://example.com`. It uses `/v1/models` and `/v1/chat/completions`, supports
  bounded JSON and SSE responses, merges tool-call fragments and parses usage.
  SSE is consumed into one response, without live callbacks. Server usage and
  phase support default to unknown and can be declared explicitly; streaming
  usage is requested only when declared supported. Missing optional metrics stay
  null, while required missing metrics fail with `missing_metrics`.
- Maps llama.cpp `prompt_n`/`prompt_ms` and `predicted_n`/`predicted_ms` to separate
  server phase counts/timings. Client end-to-end, first-output latency and
  first-to-last output-event duration never substitute for prefill/decode.
  Timeouts apply per socket operation, not as a whole-generation deadline.
  HTTP/connection/timeout, malformed JSON/schema, truncated stream and size-limit
  failures return sanitized codes; partial output is discarded on failure.
  Redirects, automatic retries and environment proxy forwarding are disabled.
  Close is idempotent and response handles close on success/failure. Raw text and
  parsed tool arguments remain transient in memory, excluded from response repr
  and the `metrics()` allowlist. No URLs, credentials, raw error bodies or raw
  exception messages enter normalized diagnostics. Aggregation/persistence and
  private-run destination validation remain runner responsibilities.
- Verified `./check.sh`: 160 tests discovered, 134 passed and 26 explicitly
  skipped because this execution environment prohibits loopback socket creation
  (`PermissionError`). Syntax compilation passes. The 30 new tests that ran use
  in-memory transport or contract checks; the same endpoint cases also exist as
  threaded `http.server` integration tests and run when loopback is permitted.
  They cover streaming/non-streaming, phase timings present/absent, missing/zero
  usage, fragmented tools, timeouts, HTTP 500, malformed JSON, unsupported
  controls, bounds and synthetic privacy canaries. Actual HTTP integration is
  **not verified here**; milestone 10 acceptance remains pending that check.
  The existing 104 tests pass, including hand-computed mixed-type
  weights (K-quants and BF16), shared/unshared ties, split GGUF inventories,
  Qwen3-MoE geometry, exact KV cache types/mixed types, GQA/MQA, window reclamation,
  recurrent state, allocation/page rounding, concurrency and byte alignment.
  Tests also cover incomplete/unsupported cache geometry, generated no-payload
  reads, adversarial bounds, record round trips and hardware profiles. New cases
  cover tensor conservation, uneven GPU placement, host offload peaks, MTP
  on/off/unloading, exact and one-byte-over budgets, incomplete verdicts, and
  generated-GGUF CLI runs through both entry points.
  Domain records and CLI behavior remain unchanged by milestone 10.
  No new dependencies were added or installed; no downloads were performed.

## Next

- Implement published-size validation (milestone 7). Milestones 2–6, 8 and 9
  are complete for the documented metadata and explicit engine-assumption
  subset. Cross-check the expanded GGML table against upstream during coordinator
  review. Add explicit rules and synthetic fixtures
  before supporting more architectures, storage types or MTP layouts.
- Run `./check.sh` where loopback sockets are permitted and require no skipped
  endpoint cases to finish milestone 10 acceptance. No external server or network
  access is needed; the integration server binds only to loopback with synthetic
  data, as explicitly requested for this milestone.
- Implement binary/fork adapters, reproducible evaluation, cached scouting and
  reports following milestones 11–18. `fit` is available; scout/run/report still fail
  explicitly after parsing and do not perform discovery, evaluation or reporting.
- Add reviewed published-size golden records before claiming validated fit math.

## Blocked

Milestone 10 HTTP integration verification is blocked by this environment's
socket restriction; the tests report explicit skips rather than claiming HTTP
coverage from in-memory tests. Later work needs reviewed public size references
and hardware calibration; coding evaluation requires an isolation backend.
No new dependencies were added or installed; no downloads were performed.
