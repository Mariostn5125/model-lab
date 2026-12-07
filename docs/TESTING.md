# Deterministic fuzz testing

`./check.sh` includes the standard-library tests in `tests/fuzz/`. Each target
uses a fixed seed and defaults to 24 randomized iterations. Exhaustive boundary
checks run in addition to those iterations. For a longer local pass, run

```sh
MODELLAB_FUZZ_ITERATIONS=128 python3 -m unittest discover -s tests/fuzz
```

Each fuzz case has a one-second deadline. Fuzz classes cap the process address
space at 512 MiB or retain a lower inherited cap, then restore it. Test inputs
are bounded. Workspace-local temporary directories hold synthetic inputs and
outputs, and the HTTP adapters use in-memory transports. Golden mutations
rebuild synthetic GGUF headers using the committed tensor inventories. The suite
does not open private references.

The tests cover every byte boundary in a small GGUF prefix and every delivery
split in a representative SSE stream, including multibyte UTF-8. Seeded cases
mutate GGUF directory fields, domain JSON, hardware TOML, CLI arguments, tool
schemas, completion metadata, and report inputs. Targeted cases check response
read budgets, unavailable fit evidence, CSV formulas, Markdown punctuation,
and symlink, traversal, and filename handling.

## Bugs found and fixed

| Where | Finding | Fix and regression |
| --- | --- | --- |
| `domain.Data.from_json` | Invalid encoding and oversized integer conversion could escape as decoder exceptions. | Normalize decoder failures to `ValidationError`. Test bad UTF-8, numeric literals, and nested input. |
| `domain.Data.from_json` | JSON was passed to the decoder without an input size limit. | Check the length first. Test that oversize input gets a size diagnostic before parsing. |
| `config.load_profile` | Invalid UTF-8, oversized integers, and deep TOML arrays escaped validation. | Normalize parser failures to `ValidationError`. Test the loader and confirm `fit` exits cleanly on a deeply nested profile. |
| `config.load_profile` | The TOML loader read the entire file into memory. | Read at most 1 MiB plus one sentinel byte. Test rejection before parsing. |
| `placement.estimate_fit` | Removing a tensor and its matching storage entry could produce `fits` even with a larger declared parameter total. | Mark an inventory with fewer elements than declared incomplete. Test the missing pair with otherwise complete allowances. |
| `engines.openai.OpenAIAdapter._stream` | A UTF-8 BOM caused the first SSE data line to be ignored. | Strip the BOM from the first line only. Test a BOM split across deliveries before the first text event. |
| `suites.schema.check_schema` | Enum duplicate detection compared every pair of values. | Use hashable JSON equality keys. Test the comparison count and preserve integer/float equivalence and boolean distinction. |
| `report._read_json` | Duplicate JSON fields could override a group suppression code. | Reject ambiguous objects before projection. Test a repeated suppression field and verify that no report is produced. |
| Private case loading in `suites.schema` | A hard link outside the checkout could reference a case file inside it. | Require a single link on the opened private case file before reading. Test rejection before any model request. |
| Addressed answers in `suites.rp` | The first quote could be attributed to the addressed character by narration and a pronoun, but the check required an explicit speech tag. | Resolve the first quote against the preceding narration and reject a competing named speaker. Test pronoun, untagged, and competing-name replies. |
| RP judge in `suites.rp` | A 384-token cap truncated reasoning-model replies, and the parser rejected verdicts with surrounding text. Failures lacked a breakdown. | Default to 2,048 tokens with an override. Read the last complete verdict that matches the schema, and count length stops, missing JSON, and schema failures separately. Test the counts and budgets through the mock endpoint. Public transcripts preserve returned judge content with credential redaction. |
| `tests run` diagnostics | Expected validation failures were hidden behind the generic library message. | Show diagnostics marked safe by modellab and keep unexpected exception text private. Test a managed-engine validation failure and an unexpected exception containing a synthetic canary. |
| Registry run resolution in `library_cli` | A Strata registry entry with a configured endpoint triggered managed launch without a binary. | Use the registered endpoint and retain the engine label in the manifest. An explicit binary selects managed validation. Test both paths. |
| Public run artifacts | `results/run-*/transcripts/` appeared as untracked files. | Ignore generated run directories and verify `git status` for `results/` after a synthetic run in a temporary checkout. |

GGUF mutations produced only checked failures or bounded directories. CLI
argument mutations found no independent dispatch crash. The table covers the
TOML failure that surfaced through `fit`. Symlink loops, parent traversal,
long path components, and Markdown/CSV escaping required no additional fixes.
