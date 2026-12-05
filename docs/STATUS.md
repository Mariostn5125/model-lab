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
- Verified `./check.sh` on Python 3.12.3: one smoke test passed, including its
  subcases, and all package, test and launcher files passed syntax compilation.

## Next

- Implement versioned records and validated hardware TOML profiles (milestones
  2–3), followed by metadata readers and fit accounting (milestones 4–9).
- Implement engine adapters, reproducible evaluation, cached scouting and reports
  following milestones 10–18. Commands currently fail explicitly after parsing;
  no discovery, fit calculation, evaluation or report generation is implemented.
- Add reviewed published-size golden records before claiming validated fit math.

## Blocked

Nothing for the skeleton. Later work needs reviewed public size references and
hardware calibration; coding evaluation requires an isolation backend. No new
dependencies were added or installed.
