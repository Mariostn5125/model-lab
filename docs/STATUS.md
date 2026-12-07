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
  reference for coordinator review. Later additions are listed below.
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
  per-layer window rules, unlisted storage types, and big-endian
  files remain outside the supported subset. No invented
  geometry, quantization or published-size references are produced.
- Milestone 10 implementation: added `modellab/engines/base.py` with an adapter
  interface, explicit supported/unsupported/unknown capability declarations,
  validated text-chat requests, normalized responses, token counts, integer
  nanosecond timings, parsed function tool calls and enumerated errors/finish
  reasons. Preflight checks requirements and model availability; unsupported or
  unknown required features fail before generation. Generic endpoint MTP/cache
  controls are explicitly unsupported, including requests to disable MTP.
- Added the standard-library `OpenAIAdapter`: runtime arguments or only
  `MODELLAB_OPENAI_BASE_URL`/`MODELLAB_OPENAI_API_KEY` environment settings.
  Removed the global `OPENAI_BASE_URL`/`OPENAI_API_KEY` fallbacks; regression
  tests prove a global URL cannot configure the adapter and a global key cannot
  accompany an explicit endpoint. An empty key disables environment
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
- Milestone 14 implementation: added `benchmark.py` with the default 8,192 /
  65,536 / 262,144 input-token matrix and explicit MTP off/on modes. Contexts,
  output cap, warmups, repeat count, prompt seed and streaming are configurable;
  concurrency is fixed at one and temperature at zero. Each cell reserves input
  plus output tokens against a required caller-asserted model context limit.
  Excess contexts are unsupported before any probe or generation. MTP settings
  pass through the adapter contract: the generic endpoint rejects both on and
  off, rather than silently running a different mode. Optional `uncontrolled`
  mode measures the server default and is labeled separately in cell IDs and
  engine options. The cache policy fix below now uses distinct prompts for every
  warmup/repeat and explicitly disables caching for selected llama.cpp endpoints.
- Synthetic prompts use a versioned seeded word generator and bounded prefix
  search with a tokenizer callback. Exact length requires a tokenizer equality
  check, never character-count estimation. `SpeedEndpoint` uses the configured
  server's `/tokenize`; optional `/apply-template` includes chat-template tokens
  in verification. Content-only tokenization, unavailable/invalid tokenizers and
  unsuccessful exact-length searches remain explicitly unverified. Usage counts
  cross-check verified input lengths and output reserve. Generation requests
  send a fixed `seed`, with server compliance labeled unverified. `max_tokens`
  reserves/caps the fixed output length; known shorter/longer outputs fail that
  measurement, while missing usage leaves output length unverified.
- Added per-cell median and max-minus-min spread, separate per-metric sample
  counts, successful measurement count, failure count and warmup failure count.
  Warmups never enter measured samples, latency or throughput aggregates.
  Prefill/decode rates use only their own server token counts and nanosecond
  durations. Missing/zero phase durations leave rates null. Client end-to-end,
  first-output and stream-event durations remain distinct; output/end-to-end
  throughput requires actual output usage. Phase counts/times are also retained
  as aggregates. Nanosecond/count medians round half up to integer units.
  Failed/unsupported domain Results have null metric values; failure totals are
  additionally retained in engine options so they survive that schema rule.
- Added a minimal synthetic-only `runner.py`: neutral generated run IDs,
  allowlisted manifest settings/capabilities and domain `Result` records under
  `runs/<run-id>/manifest.json` and `results.json`. Each file is written through
  a temporary file, fsync and atomic replacement. Measured repeats checkpoint
  aggregates, preserving the last durable results on interruption/write failure;
  failures or unsupported cells produce a partial run. Files are individually
  atomic, not a multi-file transaction; a process kill may leave a running
  manifest and valid result checkpoints. Model aliases, endpoint addresses,
  keys, raw prompts/responses and raw exceptions are never persisted.
- Added `modellab run speed --model <runtime-alias> --model-context-limit N
  [--base-url http://example.com] [--contexts 8192 65536 262144]
  [--output-tokens 128] [--warmups 1] [--repeats 3] [--seed 0]
  [--mtp off on] [--non-streaming] [--stream-usage] [--timeout 30]
  [--runs-dir <workspace-path>] [--engine-style openai|llamacpp]`.
  `--mtp uncontrolled` explicitly enables
  measurements on a generic endpoint without pretending to control MTP.
  `--stream-usage` declares support for `stream_options.include_usage`.
  Credentials use the scoped environment or explicit `--api-key` argument.
  Exit codes: 0 complete, 2 invalid settings/storage setup, 3 partial/unsupported.
  The speed-specific endpoint wrapper lives in `benchmark.py`.
- Domain records are unchanged. Their required cache-type enum fields have no
  unknown member: speed results use schema placeholders marked explicitly by
  `engine_options.cache_types=uncontrolled_schema_placeholders`. They do not
  assert f16 engine cache settings. For uncontrolled MTP, the required boolean
  is likewise qualified by `engine_options.mtp_mode=uncontrolled`. Full engine,
  artifact, tokenizer and hardware identities remain unverified; this minimal
  manifest does not claim milestone 13's full reproducibility/private-data runner.
- Fixed prefill contamination from repeated prompt prefixes. Generator version
  `synthetic-words-v2-distinct-prefix` assigns a unique leading word and seeded
  body to every cell/warmup/repeat. Each prompt is tokenized independently before
  timing; the bounded length search retains its distinguishing leading word.
  Unknown tokenization remains labeled unverified. Common chat-template tokens
  may still be shared, so distinct prompts do not claim server cache disabling.
- Added the endpoint-specific `disable_prompt_cache` capability. Selecting
  `--engine-style llamacpp` declares support and sends `cache_prompt: false` on
  every generation, including warmups. Generic endpoints declare it unsupported
  and receive no llama.cpp extension. Final speed manifests and cell settings
  record `disabled` or `distinct_prompts`; non-speed callers without either
  policy use `uncontrolled`. `benchmark.run_speed` wraps the existing minimal
  runner and atomically finalizes this benchmark provenance on complete or
  partial return. Until finalization, the shared runner's provisional manifest
  conservatively retains its older uncontrolled-cache label. The shared
  `engines/base.py`, `runner.py` and domain records were not changed.
- Milestone 15 implementation: added `modellab/suites/schema.py`, `tools.py`,
  `reasoning.py` and aggregate suite execution in `__init__.py`. Shipped 12
  synthetic cases each in `suites/data/tools.json` and `reasoning.json`.
  Top-level case files require `schema_version: 1`, the suite name and a nonempty
  `cases` list; loading is bounded to 4 MiB / 1,000 cases, with strict duplicate
  key, field, identifier and schema checks. All cases validate before requests
  or result-directory creation. No real tools are executed.
- Tool cases declare definitions and exact expected calls, including no-tool
  and multi-call cases. Evaluation checks function choice, required multiplicity,
  JSON-object arguments against each tool schema, and exact expected arguments
  independently of call order. Extra or duplicate calls cannot pass. No-tool
  cases use `tool_choice: auto` so success is measured rather than forced.
  Restricted schema support: one `type`, `required`, `properties`, boolean
  `additionalProperties`, `enum`, `items`, `minimum`/`maximum`, and
  `minLength`/`maxLength`. Unsupported keywords, incompatible keyword/type pairs,
  malformed bounds and invalid reference arguments fail at load time. Booleans
  never count as numbers; integral JSON numbers satisfy integer schemas.
- Reasoning cases declare an exact reference answer and normalization version:
  `trim-v1` strips surrounding whitespace only; `casefold-v1` also case-folds;
  `numeric-v1` compares finite decimal/scientific-notation values exactly using
  Decimal. There is no fuzzy matching, answer extraction, tolerance, unit removal
  or fraction parsing. Malformed numeric output, empty output and unexpected
  tool calls are invalid outputs; valid but unequal answers are wrong answers.
- Added `modellab run tools` and `modellab run reasoning`, each with `--model`,
  optional `--base-url`/`--api-key`, `--cases <runtime-json-path>`, `--output-tokens`,
  `--timeout` and `--runs-dir`. Omitted cases use the synthetic built-ins; external
  files are read at runtime and never copied. Both commands use the existing
  OpenAI-compatible adapter, non-streaming generation, and temperature zero.
  Complete evaluation exits 0 even when answers are wrong; invalid cases/settings
  exit 2, and partial/interrupted or unsupported evaluation exits 3.
- Suite output is one aggregate domain Result plus a sanitized manifest, written
  atomically under a neutral run ID. It contains pass rate, evaluated/passed/wrong
  counts, invalid outputs, transport failures, unsupported/unattempted counts,
  and tool-component pass counts. Pass rate uses evaluated outputs, including
  invalid outputs, and excludes transport/unsupported cases; zero evaluated
  outputs produce a null rate. Transport failures and interruption produce a
  partial run. No case IDs, prompts, references, responses, tool definitions or
  arguments, case-file paths/digests, endpoint URLs or model aliases are written.
  Required domain context/cache/MTP fields are explicitly labeled placeholders
  or uncontrolled in engine options. Full private-run replay and isolation remain
  milestone 13/16 work; this delivery adds only the requested aggregate suites.
- Milestone 11 implementation: added separate `LlamaCppAdapter` and
  `IkLlamaCppAdapter` classes, with shared managed-process lifecycle and explicit
  per-family option tables. Both probe the supplied executable with `--version`
  and `--help`, hash its bytes with SHA-256, and check the digest again before
  launch. Probe output is bounded and stays in memory. Only recognized numeric
  version/build and hexadecimal revision fields enter provenance; other version
  formats remain unrecognized rather than copying arbitrary output.
- Server launch uses argument arrays with `shell=False`, an explicit model path,
  configured context, a neutral model alias, and a free loopback port bound to
  `127.0.0.1`. GPU-layer count, tensor fractions, independent K/V cache types,
  flash attention and expert offload are passed only using advertised spellings.
  All-expert placement uses `--cpu-moe` where present, otherwise an explicit routed
  GGUF expert regex through `--override-tensor`/`-ot`; inclusive layer ranges
  require tensor overrides. Router/shared-expert tensors are not selected by
  that regex. Unknown formats/flags or requested modes fail explicitly.
- llama.cpp flash-attention rules accept advertised on/off/auto values;
  ik_llama.cpp has a separate unary `-fa`/`--flash-attn` rule and requires an
  advertised `--no-flash-attn` to request off. It never silently uses upstream
  value-taking syntax. Native MTP is supported only when help advertises both
  `none` and `mtp` for `--spec-type` plus the family's known draft-count flag.
  llama.cpp accepts `--spec-draft-n-max` or `--draft-max`; ik uses its own
  `--draft-max` rule. Other speculation dialects, external draft models and
  undocumented flags remain unsupported until explicit rules are added.
- Readiness polls `/health` for HTTP 200 with a configured startup deadline and
  a bounded status-line reader. Each probe uses an absolute deadline, including
  trickling responses; nonzero exit, timeout, unavailable ports and launch failures have
  sanitized error codes. Once ready, the adapter reuses `SpeedEndpoint` and the
  existing OpenAI-compatible parsing/tokenization, with prompt caching disabled.
  Process-level MTP settings are applied before removing them from HTTP requests;
  a speed matrix mode change restarts the server during preflight, outside timed
  generation. Explicit request cache types must match launch configuration.
  Help determines launch-control support; phase timings/usage remain unknown
  unless observed or explicitly declared, and tool calls require advertised
  Jinja support. Model/template compatibility is still a runtime concern.
- Owned processes run in separate sessions, with stdin and server output sent
  to the null device and an allowlisted child environment. API credentials and
  implicit server-option environment overrides are excluded. Completion, startup
  failure, KeyboardInterrupt and managed-context SIGTERM terminate and reap the
  process; a bounded grace period escalates to kill. POSIX session descendants
  are also terminated, and the previous SIGTERM handler is restored on close.
  Close is idempotent. Cleanup/probe errors never contain raw command arrays,
  model paths, server bodies or binary logs.
- All three run commands now accept `--engine openai|llamacpp|ik_llamacpp`.
  Managed engines require `--binary <local-executable>` and interpret `--model`
  as a local model path. Options include `--server-context`, `--n-gpu-layers`,
  `--tensor-split`, `--expert-offload none|all|N-M`, `--kv-type`,
  `--kv-value-type`, `--flash-attn`, `--speculative-tokens`, `--probe-timeout`
  and `--ready-timeout`. Managed mode rejects endpoint URLs/credentials; endpoint
  mode rejects managed launch options. Speed context defaults to the largest
  supported input-plus-output cell; suite context defaults to at least 4,096.
  Final complete/partial CLI manifests record binary SHA-256, parsed version,
  revision, family, sanitized launch settings/capabilities, launch count and MTP
  modes used. Paths, loopback addresses and raw argv are omitted. Model artifact
  identity, dynamic libraries and real hardware calibration remain unverified.
  No shared base/domain/runner changes were needed; Python API callers can obtain
  the same allowlisted engine data with `adapter.provenance()`.
- Milestone 12 implementation: added `StrataAdapter` and `OneCatVLLMAdapter`,
  selectable through `--engine strata|onecat_vllm` for speed, tools and reasoning.
  Both require a supplied local `--binary`, local `--model`, and `--fork-config`
  TOML file. Strata reuses the llama-server lifecycle with its own advertised
  option map. The 1Cat launcher probes root help and `serve --help` independently;
  argument arrays use only advertised model/context/host/port/alias options.
  `--gpu-memory-utilization`, `--tensor-parallel-size`, `--kv-cache-dtype` and
  `--tool-call-parser` require matching serve flags; dtype/parser values must
  also appear in their help. Tool calls require automatic tool choice support.
  Requested llama-only options fail explicitly for the serve launcher.
- Fork configuration is strict TOML with `schema_version = 1` and a neutral
  pinned identifier such as `fork_id = "synthetic-fork@abcdef12"`. Optional
  `expected_binary_sha256` pins the executable bytes. The recognized version
  output labels are `fork_id:`, `build_architectures:` (for example `sm_70`),
  and `build_cuda_target:` (`12.9`); conflicting values reject the build. When
  a build does not report these labels, a matching digest pin can bind explicit
  configuration fields `build_architectures = ["sm_70"]` and
  `build_cuda_target = "12.9"`. Unpinned assertions cannot supply missing build
  evidence. Unknown evidence stays unverified and prevents launch; mismatched
  fork IDs, digests, architectures or targets reject preflight. This verifies
  reported or digest-bound declarations, not the contents of compiled kernels.
- Added bounded `gpu_probe.py`: configurable `--nvidia-smi` queries logical
  ordinals, product names, compute capability, memory MiB and driver version,
  plus the CUDA compatibility ceiling from `--version`. Memory is normalized
  to integer bytes. Numeric `CUDA_VISIBLE_DEVICES` masks are respected; unknown
  UUID/MIG masks stay unverified. The V100 gate requires a visible `sm_70` GPU,
  declared build support for `sm_70` with target `12.9`, and driver CUDA support
  at least `12.9`. Optional `--profile` must declare matching V100 constraints.
  Missing, failing, malformed or timed-out probes produce unverified preflight,
  never a pass. Driver capability is not an installed CUDA runtime measurement;
  device placement and actual kernel execution still require calibration.
- 1Cat MTP on/off is supported only when help advertises the speculative JSON
  fields `method`, `mtp`, `num_speculative_tokens` and `null` for disabling it;
  otherwise both requests are unsupported. No llama.cpp cache types, cache flag
  or tokenizer protocol are substituted. Speed input length uses the server-count
  calibration described below, and caching is labeled distinct-prompts.
  Local model paths and offline Hub/Transformers environment settings avoid
  implicit model downloads; these settings are not a network sandbox.
- Both adapters retain bounded `/health` readiness and terminate/reap owned
  processes on failure, completion and cancellation. Manifests include family,
  binary SHA-256, pinned fork ID, parsed version/build declarations, a version
  output digest, declared capabilities and structured V100 verification reasons.
  Raw build output, product names, probe/model paths and command arrays remain
  excluded. CLI output also shows the V100 verification status and reasons.
  Sixteen new synthetic tests cover both fork contracts, GPU/profile checks,
  identity failures, unsupported flags, missing probes, timeouts, binary changes,
  nonzero exits, cleanup and all three CLI suites with real fake child processes
  and in-memory HTTP transport. One additional HTTP test is explicitly skipped
  here; no real fork binary or GPU was used. No domain or shared lifecycle changes
  were needed; no scratch captures or new dependencies were retained.
- Verified `./check.sh`: 247 tests discovered, 205 passed and 42 explicitly
  skipped because this execution environment prohibits loopback socket creation
  (`PermissionError`). Syntax compilation passes. New speed tests cover all six
  context/MTP cells with fake adapters/tokenizers, a fake clock, output reserve,
  medians/spread, warmup exclusion, missing metrics, Result round trips, canaries,
  partial results and atomic checkpoint failures. In-memory transport tests
  exercise the CLI, endpoint tokenization and all three uncontrolled contexts.
  New checks verify per-sample prompt prefixes/token counts, cache flag and final
  manifest policy, all built-in cases, exact known suite scores, malformed JSON,
  missing/wrong calls, schema violations, unsupported keywords, numeric/case-fold
  rules, privacy canaries and interrupted aggregate writes. Fourteen new managed
  tests run real synthetic executable probes/child processes, with mocked health
  or HTTP transport where needed. They verify argument arrays, separate dialects,
  hashes/version fields, help-gated capabilities, probe timeout/output bounds,
  early exit, readiness timeout/trickling responses, cancellation, kill escalation, reaping and CLI
  manifest provenance. Four new managed HTTP tests plus eleven speed/suite
  HTTP tests join the 26 existing loopback tests; they are skipped
  only when socket creation is forbidden. The endpoint cases also exist as
  threaded `http.server` integration tests and run when loopback is permitted.
  They cover streaming/non-streaming, phase timings present/absent, missing/zero
  usage, fragmented tools, timeouts, HTTP 500, malformed JSON, unsupported
  controls, bounds and synthetic privacy canaries. Actual HTTP integration is
  **not verified here**; milestones 10, 11, 12, 14 and 15 acceptance remain pending that check.
  The existing 104 tests pass, including hand-computed mixed-type
  weights (K-quants and BF16), shared/unshared ties, split GGUF inventories,
  Qwen3-MoE geometry, exact KV cache types/mixed types, GQA/MQA, window reclamation,
  recurrent state, allocation/page rounding, concurrency and byte alignment.
  Tests also cover incomplete/unsupported cache geometry, generated no-payload
  reads, adversarial bounds, record round trips and hardware profiles. New cases
  cover tensor conservation, uneven GPU placement, host offload peaks, MTP
  on/off/unloading, exact and one-byte-over budgets, incomplete verdicts, and
  generated-GGUF CLI runs through both entry points.
  Domain records and fit/scout/report behavior remain unchanged by milestone 11.
  No new dependencies were added or installed; no downloads were performed.

- Milestone 13: speed, tools and reasoning now share a single allowlisted
  run writer. Manifests carry engine versions and binary digests when available,
  optional caller-declared model, quantization and tokenizer SHA-256 digests,
  hardware profile IDs and budgets, experiment settings, seeds, suite versions,
  Python version, Git revision and a digest of the working package sources and
  built-in cases. Custom profile IDs are represented by stable digest-backed
  IDs. Remote engine identities and runtime determinism remain unverified.
- Task suites accept `--private-cases PATH --scratch-dir DIR` with resolved
  paths outside the checkout. Use a managed local engine or an explicit HTTP(S)
  literal loopback address. Private endpoint runs require explicit credentials
  if authentication is needed. The input, responses and per-case outcomes stay
  in memory. An owner-only replay record links the dataset digest and attempt in
  scratch during execution and is removed on completion, failure and cancellation.
  `--cases` remains available for synthetic fixtures inside the checkout.
- Private aggregates require at least five evaluated cases by default.
  `--min-count` changes the threshold. Smaller groups publish a suppression
  code with no sample total or scores. Public checkpoints use atomic replacement.
  Failures and cancellation preserve completed aggregates with a partial status.
  `--retry-of` records a distinct attempt in the same run lineage, and the report
  selector uses the latest complete attempt or the latest partial attempt per
  lineage. Markdown/CSV escaping helpers are available for the report renderer.
- Milestone 13 acceptance uses synthetic canaries, in-memory transport, and a
  fixture checkout staged inside the workspace to exercise both sides of the
  path boundary. Tests cover private completion and failure, cancellation and
  scratch cleanup, symlink rejection, group suppression, source changes,
  result allowlisting, atomic checkpoints and retry selection.
  `./check.sh` passed with 257 tests discovered, 215 passed and the 42 existing
  loopback-dependent tests skipped. Syntax compilation passed.

- Private task runs now accept repeatable `--private-endpoint-network CIDR`
  options. A literal LAN address requires a matching explicit RFC 1918 or
  RFC 4193 subnet. Literal loopback remains the default. Each supplied CIDR must
  be entirely within one of those private ranges or loopback. The manifest
  records only the destination class, `loopback` or `private_network`.
- Milestone 16 evaluation modules expose `run_coding` and `run_writing` with
  versioned, aggregate-only result serialization and eight synthetic cases
  each. Coding probes bubblewrap before generation and runs Python function
  tests in an isolated network and PID namespace with read-only runtime mounts,
  a bounded tmpfs work directory, and CPU, address space, process, file-size,
  and wall-time limits. Submitted source is passed through stdin. The parent
  compares bounded JSON returns with expected values. Results retain pass,
  fail, and timeout totals. Unavailable isolation returns `isolation_unavailable`.
- Writing generates the candidate and baseline once per case and judges the
  same pair in both orders. The seeded schedule balances the first presentation.
  The fixed rubric, JSON prompt template and sampling settings are versioned.
  The baseline and judge default to the configured model. Optional SHA-256 pins
  record artifact identity when available. Matching candidate and judge aliases
  are labeled `self_judged`. Counts and rates cover wins, ties and losses, plus
  abstentions and invalid verdicts. Order bias compares the candidate's win rates
  in each position over pairs with two scorable verdicts. A cancelled half-pair
  is excluded from the aggregate.
- `./check.sh` passed with 269 tests run and 43 skips: the 42 existing
  loopback-dependent tests and the live bubblewrap test class. Syntax
  compilation passed.
- Made all synthetic endpoint addresses explicit and annotated the required
  private range and address fixtures for the privacy gate.

- Coding and writing now run through `modellab run coding` and
  `modellab run writing`. They share the run journal, atomic aggregate files,
  retry lineage, private-case path and endpoint checks, group suppression,
  and scratch cleanup used by the earlier suites. Writing accepts explicit
  baseline and judge endpoints, aliases, and artifact digests. Both aliases
  default to the candidate alias, which records `self_judged`. Every separate
  endpoint in a private run must satisfy the same destination policy.
- Milestone 17 adds `modellab scout --profile PROFILE` with Hugging Face model
  and GGUF listings and GitHub engine repository and release metadata. Search,
  fork repositories, and API roots are configurable. Only the scoped HF and
  GitHub environment tokens are used. The cache defaults to the user cache
  directory outside the checkout, keys entries without credentials, and
  supports TTL, conditional revalidation, bounded pagination and retries, and
  offline reads with cache age and staleness.
- Scout returns a ranked table or JSON. File sizes provide a storage lower
  bound when tensor metadata is unavailable. Opt-in GGUF header requests are
  bounded to a 2 MiB range and the parser consumes only the header and tensor
  directory. The profile screen excludes confirmed weight and known KV
  overages under GPU-only placement. Candidate runtime fit remains unknown
  while engine overhead and exact placement are unverified. Multi-GPU
  screening uses the combined budget only as an exclusion condition.
- `./check.sh` passed with 288 tests discovered, 244 passed and 44 skipped.
  The skips cover loopback HTTP and live bubblewrap testing in this environment.
  The synthetic scout transport, cache, CLI, and private-run checks passed.

- Milestone 18 adds `modellab report --runs-dir DIR` to render per-attempt
  Markdown and one cross-run CSV from stored manifests and aggregate results.
  Reports show fit assumptions and budgets when available, speed medians with
  spread and sample counts, suite scores, suppression, failures, and runtime
  limitations. The CSV keeps distinct configurations and uses the latest
  complete attempt per retry lineage, with a latest-partial fallback. Missing
  and unsupported metrics use blank CSV cells and `n/a` in Markdown.
- The report reader validates recognized aggregate records, ignores extra
  fields and unrelated files, and rejects linked aggregate files. Markdown
  and CSV writes use atomic replacement. `--run` scopes only Markdown.
  Golden synthetic fixtures cover byte stability, retry selection, nulls,
  hardware budgets, and suppression of canary strings.
  `./check.sh` passed with 297 tests discovered, 253 passed, and 44 existing
  environment-dependent loopback HTTP and live bubblewrap skips.

- Milestone 7 adds bounded GGUF prefix reads with a caller-declared full size
  and `modellab golden extract`. Five compact tensor inventories cover three
  Llama dense and two Qwen3-MoE public artifacts. Offline tests normalize all
  five inventories, check aligned nonoverlapping tensor ranges, and reconcile
  `account_weights` totals exactly with the published sizes. The reference
  identities and byte breakdown are in [VALIDATION.md](VALIDATION.md).
- The public headers exposed separate general and routed-expert feed-forward
  widths in Qwen3-MoE. Normalization now uses the explicit routed width when
  supplied and checks the corresponding tensor dimensions. All five artifacts
  use existing GGML layouts. The fixtures omit tokenizer arrays and other
  metadata values, and the raw prefixes remain in the ignored private area.
  The five fixtures total 314,272 bytes. `./check.sh` passed with 257 tests
  passing and 44 existing environment-dependent skips.

- Added seeded defensive fuzz coverage in `tests/fuzz/` for GGUF, domain
  JSON, hardware TOML, CLI dispatch, fit completeness, SSE, tool schemas,
  reports, and private path handling. The tests use workspace-local synthetic
  data and rebuilt golden directories, with per-case time and memory limits.
  `MODELLAB_FUZZ_ITERATIONS` enables a longer pass. Nine parser, fit,
  performance, and privacy issues have regression tests and fixes recorded
  in [TESTING.md](TESTING.md).
- `./check.sh` passed in 18.6 seconds with 326 tests discovered, 282 passed,
  and 44 environment-dependent skips. The 128-iteration fuzz pass also
  passed all 25 tests.

- GGUF parsing and weight accounting support IQ4_NL, IQ4_XS, MXFP4, NVFP4,
  and seven Strata / Gyro trellis layouts in a separate fork table. Fork block
  totals are exact, with the full block size attributed to payload because
  the overhead split is unknown.
- `fit` and `golden extract` accept repeated inputs and reconcile each
  supplied `--file-bytes` against its own aligned tensor span. Golden extraction
  accepts individual split members or a complete split set and works with
  unfamiliar architectures. Fit reports directory-derived stored bytes per
  shard when geometry is unresolved. Unknown KV and recurrent-state geometry
  keeps the verdict `incomplete` with `unsupported_architecture_kv`.
  All six local reference prefixes reconciled exactly through the extraction CLI.
  Regression tests use synthetic inputs only. `./check.sh` passed with 286
  tests passing and 44 existing environment-dependent skips.

- `modellab run tools` now defaults to 60 original synthetic v2 cases across
  11 categories. `--cases suites/data/tools-v1.json` runs the archived
  12-case comparison. Manifests and reports distinguish `tools-v1` and
  `tools-v2`, and retry compatibility includes the version.
- V2 scores exact call counts and function names, validates arguments against
  the declared schema, and matches calls independently of their order. Numeric
  tolerances apply only at explicitly declared argument paths and preserve
  schema types and bounds. Multi-turn cases send prewritten assistant calls
  and linked tool results as conversation history. The suite never executes
  a tool.
- V2 reports publish evaluated, passed, invalid, and pass-rate aggregates by
  category, with fixed CSV column order. If any private category falls below the
  minimum evaluated count, the whole breakdown is withheld so a small group's
  score cannot be recovered from the suite totals. Mock endpoint tests exercise
  passing and failing outputs for every category.
- `./check.sh` passed with 292 tests passing and 45 skips due to loopback and
  Bubblewrap restrictions. The in-memory endpoint tests passed.

- Markdown report tables render numeric values directly and continue to escape
  text cells. Reports use the manifest's case source to show stored aggregates
  for synthetic runs even when a suppression marker is present. Private runs
  and older records without a recognized source retain recorded suppression.
  Regression tests cover small categories in partial built-in runs and private
  suppression in Markdown and CSV. `./check.sh` passed with 295 tests passing
  and 45 environment-dependent skips.

- Speed cells without a tokenizer calibrate prompt length with up to three
  non-streaming warmups. The count comes from `usage.prompt_tokens`, with
  `timings.prompt_n` as a fallback. The runner targets within 0.5%, counts
  calibration requests as warmups, and aggregates only the measured repeats.
  Results record the verification method and separate the calibration count
  from the measured input-token median. Cells that miss the target are partial
  with `input_length_unreached`. A probe above the limit after reserving output
  marks the cell unsupported with `context_exceeds_limit_with_template` before
  any measured generation. The README documents a 512-token starting margin
  for selecting the highest target. `./check.sh` passed with 301 tests passing
  and 45 environment-dependent skips.

- Speed prompt generator v3 starts user content with an eight-character nonce
  derived from the run ID and sample index. Calibration, warmup, and measured
  prompts use separate indices and retain their nonce when resized.
- When the server supplies processed prompt counts, a sample below 98% of
  its calibrated or tokenizer-verified input length is excluded with
  `prefix_cache_reuse_detected`. The cell is partial even if every repeat is
  excluded. CLI, Markdown, and CSV show requested and calibrated input counts,
  the processed-token median for accepted samples, and the minimum processed
  count among rejected cache-hit samples. A synthetic prefix cache that ignores
  `cache_prompt` verifies nonce coverage, rejection, and aggregate exclusion.
  `./check.sh` passed with 305 tests passing and 45 environment-dependent skips.

- Fit placement plans can send selected tensor weights to the storage tier by
  shard ID, case-sensitive name glob, or exact role. CLI storage placement is
  opt-in through `--storage-shard` and `--storage-pattern`. Shard positions refer
  to the 1-based command-line input order. The result records
  `engine_mmap_storage_assumed` and reports stored tensor bytes separately from
  GPU and host memory budgets. Storage totals cover tensor payload and block
  overhead. Disk capacity is unassessed.
- `--host-page-cache-bytes` charges the uncalibrated page-cache allowance to
  host RAM and defaults to zero. KV and recurrent state retain their GPU or
  host placement. Unresolved geometry still yields an incomplete verdict, with
  storage bytes reported when the tensor directory is complete. `./check.sh`
  passed with 309 tests passing and 45 environment-dependent skips.

- B1 adds an external model registry with validated entries, named presets,
  atomic edits, and environment variable names for credentials. Fit and run
  accept model and preset IDs. Explicit settings override registry defaults.
- The per-model test library records selected tools and RP sets and aggregate
  run history. The public sets contain 5/20/60 tool cases and 5/12/15 RP
  cases. Public RP fixtures cover all 13 turn types and include long-history
  cases. Deterministic checks have individual pass rates. The optional fixed
  judge reports four rubric scores, judge errors, and self-judged runs.
- Public transcripts are stored separately from neutral run aggregates. Private
  RP requires explicit permitted endpoints for both candidate and judge.
  Private aggregates retain the minimum-count boundary and transcripts require
  an explicit external directory. Private judge rationales remain transient.
  `./check.sh` passed with 320 tests passing and 46 environment-dependent skips.

- B2 adds `tune` for capped sampler grids and seeded random subsets over saved
  tools and RP sets. Repeats report mean quality and candidate timing, plus
  the mean and spread of the combined score. Private runs retain the existing
  endpoint checks and count thresholds. The sweep writes aggregate reports and
  per-model history, keeps completed combinations on interruption, and can save
  a winning preset with explicit overwrite protection. `./check.sh` passed
  with 329 tests passing and 47 environment-dependent skips.

- RP smoke-run follow-up accepts first replies attributed through narration and
  pronouns. The judge defaults to 2,048 output tokens and accepts
  `--judge-max-tokens`. It selects the last complete verdict that matches the
  rubric schema and reports `truncated`, `no_json`, and `schema` counts. Raw
  judge content is retained only in public transcripts, with credential
  redaction. Registered endpoints use remote transport when no binary is
  supplied and retain the engine label. The CLI shows safe validation messages,
  and Git ignores generated `results/run-*/` directories. `./check.sh` passed
  with 334 tests passing and 47 environment-dependent skips.

## Next

- Compare strong local models on v2 to measure how well the new cases separate
  their tool-calling performance.
- Cross-check the GGML table and reviewed reference identities during
  coordinator review. Add explicit rules and synthetic fixtures before
  supporting additional architectures, storage types or MTP layouts.
- Run `./check.sh` where loopback sockets are permitted and require no skipped
  endpoint cases to finish milestones 10, 11, 12, 14 and 15 acceptance. No external server or network
  access is needed; the integration server binds only to loopback with synthetic
  data, as explicitly requested for this milestone.

## Blocked

Socket restrictions block loopback HTTP integration verification for milestones
10, 11, 12, 14, 15 and 17 and the B2 sweep. In-memory transport tests and
synthetic API fixtures run in this environment. Runtime allocation validation still needs hardware
calibration. Bubblewrap is installed here, but the environment
denies the socket needed to initialize its isolated network namespace. The live
executor tests are skipped until that namespace is usable. The fail-closed
probe and aggregate coding paths are covered offline.
No new dependencies were added or installed; no downloads were performed.
