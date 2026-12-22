# mini-antemortem-cli

[![CI](https://github.com/hibou04-ops/mini-antemortem-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/hibou04-ops/mini-antemortem-cli/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mini-antemortem-cli.svg)](https://pypi.org/project/mini-antemortem-cli/)

[English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.md) · [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md) · [English easy](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README.md) · [한국어 쉬운 설명](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README_KR.md)

**Check a calibration run before spending tokens on it.** This local Python linter reads your datasets, rubric and prompt variants. It returns 11 structured findings about risks such as evaluation leakage, judge bias and too little held-out data. Provider names are inputs to rules. The checks need no keys and make no model or network calls.

Use it when reviewing an evaluation design or gating configuration changes in CI. If a translated ticket enters the test set with a fresh ID, an ID check alone misses it. **0.12.0** can keep the ticket and its derivatives together using declared sources. Measuring answer quality, actual provider behavior or generalization still requires a separate experiment.

[Release notes for v0.12.0](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/releases/v0.12.0.md) · [Source at the target tag](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0) · [Report an issue](https://github.com/hibou04-ops/mini-antemortem-cli/issues)

<!-- QUICKSTART_DEMO_START -->
## Quickstart · reproduce a leakage gate

Use Python 3.11+ in an active environment. For a local candidate, run `python -m pip install .` at the repository root in place of the first line. The PyPI pin applies once that version is available.

```bash
python -m pip install mini-antemortem-cli==0.12.0
mini-antemortem-cli --version
python -m mini_antemortem_cli.quickstart_demo
```

```diff
$ python -m mini_antemortem_cli.quickstart_demo
- [FAIL] overlapping train/test IDs: gate exit 1
+ [PASS] disjoint train/test IDs: gate exit 0
+ [PASS] checked 11 local traps per fixture
```

The first failure is intentional. The installed demo checks CLI JSON and exit codes on two synthetic fixtures, then prints those three lines. Exit 0 from the demo means both behaved as expected. For help without a persistent install, the version-pinned form of `uvx mini-antemortem-cli --help` is `uvx --from mini-antemortem-cli==0.12.0 mini-antemortem-cli --help`. Installation and uvx may download packages.
<!-- QUICKSTART_DEMO_END -->

## 0.12.0 · choose what to count

A two-row budget can be spent entirely on copies. If you care about coverage of different prose inputs, choose `size_unit="unique_text"`. If evaluation cost follows the number of records processed, keep `size_unit="rows"` and inspect the achieved size. Neither unit imposes a hard ceiling.

From the root of the [v0.12.0 source tree](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0), with the package installed, run `python examples/source_split.py`. The [example](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/examples/source_split.py) checks its results with assertions.

```text
rows: ['copy', 'q']
unique_text: 3 rows, ['again', 'link']
refused: No nonempty disjoint split is possible.
```

The default selects a question and its copy. The second call picks two distinct texts. One occurs in a guide and a mirror, so all three physical rows come along. The final call adds a card built from the FAQ and guide. That joins the last two groups. A nonempty train/test split would now separate related records, so the function raises `ValueError`. Add independent material or reconsider the card before splitting.

### Build a holdout and check it in Python

This runs after installation, including from a wheel. Pass **all rows** to preflight. Representatives are for counting and lookup.

```python
from mini_antemortem_cli import analytical_preflight
from mini_antemortem_cli._vendor import Dataset, JudgeRubric, PromptVariants
from mini_antemortem_cli.catalog_split import split_catalog

catalog = [
    {"source_id": "faq", "rows": [{"id": "q", "input": "Reset password"}]},
    {"source_id": "guide", "rows": [
        {"id": "step", "input": "Open inbox"},
        {"id": "link", "input": "Follow link"},
    ]},
    {"source_id": "mirror", "rows": [{"id": "again", "input": " Open\tinbox "}]},
]
plans = [{"child_id": "copy", "parent_ids": ["q"], "separator": ""}]
split = split_catalog(catalog, plans, test_size=2, size_unit="unique_text")
assert split["test_representatives"] == ["again", "link"]
assert (len(split["test"]), split["gap"], split["component_count"]) == (3, 0, 2)

findings = analytical_preflight(
    target_provider="local", target_model=None,
    judge_provider="offline", judge_model=None,
    train_dataset=Dataset.from_items(split["train"]),
    test_dataset=Dataset.from_items(split["test"]),
    rubric=JudgeRubric(dimensions=[{"name": "clarity", "description": "Clear", "weight": 1}]),
    variants=PromptVariants(system_prompts=["Give the next step."]),
    input_kind="text", validation_mode="disjoint", require_source_disjoint=True,
)
check = next(f for f in findings if f.trap_id == "train_test_id_overlap")
assert (check.label, check.severity.value) == ("GHOST", "low")
print(check.label, check.severity.value)
```

`GHOST low` describes this one finding. The test set still contains just three rows, and two share the same normalized text. The sample-size rule uses physical rows. It cannot estimate the number of independent observations.

### Catalog input and guarantees

- Provide a nonempty list of documents with exactly `source_id` and nonempty `rows`. Each document has a unique source code. Each root has exactly `id` and `input`. Use plain UTF-8 JSON-compatible strings, lists and dictionaries. IDs and inputs need a non-whitespace character. IDs are unique across roots and children and compared literally.
- `plans` can be empty. Each plan has exactly `child_id`, ordered `parent_ids` and `separator`. Supply at least one distinct parent, with no repeats. Forward references are valid. Separators are `""`, `" "`, `"\n"` or `"\n\n"`. Missing parents, cycles, conflicting IDs and extra fields fail. Register headings as roots to track their origins.
- Each child inherits the sorted union of parent source groups. A shared group **or** equal normalized text connects rows transitively, including intermediate children and copies. A duplicate can connect two documents without rewriting either declaration.
- `test_size` is a plain integer from 1 to one less than the total in the chosen unit. The splitter considers reachable sums of whole components, excludes both empty sides and minimizes `(abs(size - target), size)`. Equidistant sizes favor the smaller one. Components enter in minimum-ID order and the first way to reach each size wins. Changing listing order is harmless. Reordering parents can change the text.
- Both modes return ID-sorted `train` and `test`, `target`, absolute `gap` and `component_count`. Only `unique_text` adds `size_unit`, `train_representatives` and `test_representatives`. Each sorted list uses the lexicographically smallest unmodified ID per text across originals and derivatives. A copy can win. Inspect labels and references separately.
- Limits apply before deduplication. At most 10,000 physical rows, 20,000 direct parent references and 1,000,000 derived Unicode code points including intermediate results. Oversize or infeasible requests raise `ValueError` without a partial split. Root text and accumulated source lists can still consume considerable memory.

### Carry provenance during generation

Use `source_batch.carry_sources(child, parents)` for one derivative, or `source_batch.carry_batch(roots, children, links)` with recorded `child_id` and `parent_ids` links. A conflicting child declaration fails. `source_generation.generate_batch(roots, plans, transform)` passes copies of the actual parents to a **trusted local** callback. `source_recipe.derive_text(roots, plans)` takes literal `prefix`, `separator` and `suffix` alongside the two link fields. Keep external content out of these literals. Callers supply and verify origins. The library cannot detect omitted sources or undo callback side effects.

## Compare a split by format

Set one `--input-kind` for both slices, or pass `input_kind` in Python. This changes the split check only. Explicit comparisons include `split-v1` in the note.

| Input kind | Comparison and safe use |
|---|---|
| `legacy` (default) | Preserves existing prose matching and legacy treatment of blank inputs. |
| `text` | Unicode NFC, then `" ".join(text.split())`, preserving case. A blank comparison needs review. |
| `fixed` / `tsv` | Preserve spaces, tabs and empty fields. Remove at most one final CRLF, LF or CR. Supply a single unquoted record and validate widths or column counts upstream. |
| `python-expr` | Compare syntax trees of Python expressions up to 256 characters, without evaluating them. Spaces or tabs at the very start and blank lines around the expression are allowed. An expression that starts on a later line must not be indented there, or it needs review. Use the same Python version. Statements and full programs are outside this mode. |

**Text equality is a choice of equivalence.** Canonically equivalent accents and runs of Unicode whitespace often reflect formatting in prose. Equality of the resulting keys groups those spellings consistently. It also merges `E\t\t42` with `E\t42\t` despite the different empty column, and `len('a  b')` with `len('a b')` despite the different lengths. Folding indentation can change a program's meaning.

Both catalog units use that prose key. **Switching to rows does not disable folding.** For whitespace-sensitive data, partition upstream by origin with a format-aware comparator and check the result using `tsv`, `fixed` or `python-expr` as appropriate. For whole programs, use a language-aware tool. Few-shot comparison always uses the prose rule, so review those matches separately.

## CLI / Python / MCP

### Check an existing split

Run this Bash command at the source root. The [demo configuration](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0/examples/demo_config) has no source declarations.

```bash
mini-antemortem-cli check \
  --target-provider openai --target-model gpt-4o \
  --judge-provider anthropic --judge-model claude-opus-4-7 \
  --train examples/demo_config/train.jsonl \
  --test examples/demo_config/test.jsonl \
  --rubric examples/demo_config/rubric.json \
  --variants examples/demo_config/variants.json \
  --validation-mode disjoint --input-kind text --require-source-disjoint \
  --judge-output-budget small --fail-on-severity high --json
```

**Expected exit 1.** The JSON summary is `HOLD` with `2 REAL`, `8 GHOST`, `0 NEW` and `1 UNRESOLVED`. The split finding reports `overlap_test_rows=0 incomplete_rows=20`. Zero known overlaps with missing declarations leaves the question open. The eight test items also trigger a high-severity sample warning. Fixing metadata alone will not clear this gate.

### Input and policy contracts

- `--train` and optional `--test` are UTF-8 JSONL. Each supplied file needs at least one record. Use nonempty string `id` and `input`, optional string or null `reference` and an optional `metadata` object. Keep IDs unique per file. Source-aware and non-legacy format checks reject duplicate JSON keys and non-finite numbers (`NaN`, `Infinity` or an overflowing literal such as `1e999`), even inside nested objects. They also reject control characters and special spaces outside JSON strings, where only ordinary spaces, tabs and line breaks are allowed. This also covers the rubric, variants and policy files. For strict Python file loading use `Dataset.from_jsonl(path, reject_duplicate_keys=True)` before preflight. `TrapPolicy.from_json_file` takes the same option.
- `--rubric` takes JSON such as `{"dimensions":[{"name":"clarity","description":"Easy to follow","weight":1}]}`. Use unique names, nonnegative weights and a positive total. Optional `hard_gates` use `name`, `description` and `evaluator` (`judge`, `rule` or `post`).
- `--variants` takes JSON such as `{"system_prompts":["Explain","Summarize"],"few_shot_examples":[]}`. Use nonblank prompts and string `input`/`output` pairs. Without `--selected-few-shot-indices` the whole pool represents potential exposure. Supply zero-based indices for the actual selection, or the flag alone for none. Shared output labels alone do not establish input exposure.
- Provider names are required. Models are optional. Judge output budget defaults to `small`. `--policy` loads a JSON object matching `TrapPolicy`. Defaults include test/total thresholds 10/20, near-duplicate Jaccard 0.70, length-uniformity floor 0.30, concentration 0.70 and a small-budget limit of five axes. Missing-test and few-shot checks default on. Malformed or too deeply nested JSON, unknown keys, invalid types and out-of-range thresholds are configuration errors.

A source-aware row looks like this.

```json
{"id":"edit-1","input":"Where is my parcel?","metadata":{"source_groups":["ticket/42","faq/2"],"input_kind":"text"}}
```

Use a nonempty list of literal, case-sensitive codes matching `[A-Za-z0-9][A-Za-z0-9._/-]{0,127}` in full. Use the same code for every derivative of an origin. Codes are opaque identifiers. Do not invent a distinct code for each row to clear a gate.

### Decisions and exit codes

`--validation-mode auto` is the default. With `auto` or `disjoint`, add `--require-source-disjoint` to check declared origins. The `source-v1` note counts overlapping test rows once each, counts incomplete rows on both sides and samples up to five one-based dataset positions per category. It withholds IDs in the split finding. Other findings and file diagnostics can contain identifying information.

| Split evidence | Decision | Action |
|---|---|---|
| Shared ID, matching input or shared declared source | `REAL/blocker` | Regroup the data. A valid shared group still counts in a partially malformed list. |
| Missing or invalid source list, missing side in source mode, or inconclusive explicit comparison including conflicting `metadata.input_kind` | `UNRESOLVED/high` unless direct evidence blocks | Repair the declaration or input, then retry. |
| Complete disjoint declarations and no ID or input hit | `GHOST/low` | Check the truth of the declarations and the remaining findings. |
| Explicit `paired` with matching unique ID sets, inputs and references | `UNRESOLVED/medium` | Interpret as repeat measurement. Explicit formats require exact references. Partial ID overlap or contradictory pairs block. |

`paired` and source disjointness are incompatible. The API raises `ValueError` and the CLI returns 2. A malformed or too deeply nested file, repeated conflicting split modes in an explicit check or invalid active source gate also returns 2. Within-slice duplicate IDs are rejected by the file loader. A directly constructed in-memory dataset can instead produce a medium finding. With source checks on, an empty in-memory test dataset counts as missing.

Read `status`, `highest_severity`, `counts` and `findings` in JSON. `REAL` means a rule fired, `GHOST` no detected issue under that rule, `NEW` a signal to inspect and `UNRESOLVED` insufficient evidence. Summary precedence is `BLOCK` (real or unresolved blocker), `HOLD` (real high), `NEEDS_MORE_EVIDENCE` (remaining unresolved), `ADVISORY` (other real), then `PASS`.

**Exit 0 means reporting completed or no gate matched.** Use `--fail-on-severity high` to exit 1 on `high` or `blocker` for the default labels `REAL,UNRESOLVED`. `--fail-on-label` narrows or expands that list. It needs a severity gate. A blocker-only gate misses incomplete declarations. Treat exit 2 as a configuration failure. [Exit code reference](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/cli_exit_codes.md)

## Trap registry

`mini-antemortem-cli list-traps --json` and `analytical_traps()` expose the registry. [The classifier](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/src/mini_antemortem_cli/traps.py) maps the IDs below to `OMG001` through `OMG011`. `get_canonical_trap_code()` raises `KeyError` for unknown names.

| Trap ID | Question to resolve |
|---|---|
| `self_agreement_bias` | Do the target and judge share a model or vendor family? |
| `small_sample_kc4_power` | Are the held-out or combined sample counts below policy thresholds? |
| `variants_homogeneous` | Are prompts too similar to test different approaches? |
| `rubric_weight_concentration` | Does one score dominate the rubric? |
| `judge_budget_too_small` | Can the small judge budget cover the dimensions and judge gates? |
| `empty_reference_with_strict_rubric` | Does a reference-dependent rubric have the answers it needs? |
| `no_held_out_slice` | Is a test dataset missing? |
| `train_test_id_overlap` | Do IDs, inputs or declared origins connect the slices? |
| `routed_provider_opaque_family` | Does a router obscure the actual model family? |
| `few_shot_leakage_into_test` | Do pool or selected examples expose evaluation inputs? |
| `rubric_dead_weight_dimension` | Is a zero-weight dimension consuming judge attention? |

## Migration and optional integrations

The distribution and CLI are `mini-antemortem-cli`, the import is `mini_antemortem_cli` and the repository is `hibou04-ops/mini-antemortem-cli`. Core requires only `pydantic>=2.6.0`. Existing callers can keep `legacy`, `auto` and source checking off. To migrate, record origins at ingestion, run the new checks without a gate, inspect unresolved rows, then set a CI threshold. Existing finding fields and trap IDs remain stable.

- **MCP** · Install `python -m pip install "mini-antemortem-cli[mcp]==0.12.0"` and run `mini-antemortem-cli-mcp`. SDK support is `>=1.0.0,<2.0.0`. Tools are `analytical_preflight` and `list_traps`. File paths stay under `MINI_ANTEMORTEM_WORKSPACE_ROOT` or the current directory. Inline rubric and variant objects avoid those file reads. Use Python or the CLI for the new source and format controls. Catalog construction is Python-only.
- **Bridge** · Install `python -m pip install "mini-antemortem-cli[bridge]==0.12.0"` for `omegaprompt>=1.1.0`. Convert local `AnalyticalFinding` objects with `mini_antemortem_cli.bridge.to_omegaprompt_findings(findings)` before supplying them to the parent's `PreflightReport`. The bridge validates JSON fields against the installed models.

## Local verification

From the repository root, use a fresh environment. CI is configured for Python 3.11 and 3.12 on Ubuntu and Windows. Keep the interpreter, dependencies, original data, parent order, selected indices and policy fixed when replaying. Local checks use CPU and memory. Comparing many distinct prompt variants can require pairwise work. No external accuracy, speedup, balanced classes, chronology or statistical independence follows from these checks.

```bash
python -m pip install -e ".[dev,mcp]"
python -m pytest
python scripts/generate_readme_claims.py --check
python scripts/check_repo_consistency.py
python examples/demo_replay.py
python scripts/run_golden_cases.py --check
python scripts/run_false_positive_audit.py --check
python scripts/verify_fixture_integrity.py
```

### Optional bridge contract checks

```bash
python -m pip install ".[dev,mcp,bridge]"
python -m pytest -m bridge tests/test_bridge_contracts.py
```

These compare schemas, enum values, JSON round trips and validation errors. Absence of the parent skips the optional integration file. A broken installed parent fails the checks. PyPI publication requires a separate manual workflow dispatch with an existing `release_tag`. Neither CI nor a tag push publishes the package.

## Evidence and documentation

- Generated claims · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims_kr.md)
- Trust model · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model_kr.md)
- Toolkit positioning · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning_kr.md)
- Claim ledger · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger_kr.md)
- Examples · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples_kr.md)
- [Release checklist](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/release_checklist.md) · [Changelog](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/CHANGELOG.md)

[README.ko.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md) is the canonical Korean guide. [README_KR.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README_KR.md) is its byte-identical compatibility copy.

Apache 2.0 · [LICENSE](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/LICENSE) · [NOTICE](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/NOTICE) · [Vendored contract attribution](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/src/mini_antemortem_cli/_vendor/NOTICE)
