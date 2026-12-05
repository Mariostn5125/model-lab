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
- Verified `./check.sh`: all 24 tests pass, including all six record round trips,
  all five profile loads and required rejection cases; syntax compilation passes.
  CLI behavior remains unchanged. No new dependencies were added or installed.

## Next

- Implement metadata readers and fit accounting (milestones 4–9); milestones
  2–3 are complete. Published-size and runtime calibration are still future work.
- Implement engine adapters, reproducible evaluation, cached scouting and reports
  following milestones 10–18. Commands currently fail explicitly after parsing;
  no discovery, fit calculation, evaluation or report generation is implemented.
- Add reviewed published-size golden records before claiming validated fit math.

## Blocked

Nothing for milestones 2–3. Later work needs reviewed public size references and
hardware calibration; coding evaluation requires an isolation backend. No new
dependencies were added or installed.
