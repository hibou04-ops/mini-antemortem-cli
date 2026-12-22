# CLI Exit Codes

`mini-antemortem-cli check` is advisory by default.

| Situation | Exit code | Notes |
|---|---:|---|
| Normal success | 0 | Findings are printed, including `REAL` findings, unless a fail-on gate is configured. |
| Policy gate failure | 1 | Triggered by `--fail-on-severity LEVEL` when selected labels meet or exceed `LEVEL`. Default labels are `REAL,UNRESOLVED`. |
| Usage/configuration error | 2 | Raised by `argparse` for missing required arguments or invalid flag values. As of 0.9.0, input-file load failures (missing file, malformed JSON, schema mismatch) are caught and reported as a one-line stderr message naming the file and error class, then exit `2` — distinct from the policy-gate exit `1`. Any input file nested too deeply to decode is reported the same way, with or without a gate. |
| Deprecated `--fail-on-blocker` | 0 or 1, or 2 on conflict | Alias for blocker-level gating. Shared IDs, inputs or declared sources can trigger it. Use `--fail-on-severity high` to include incomplete source evidence. With `--require-source-disjoint`, combining the alias with `low`, `medium` or `high` returns 2. |
| JSON output | Same as policy result | `--json` changes output format only; it does not disable fail-on behavior. |

For a source-aware CI check, run the following from the source root after
installation. The included files lack source declarations. This command
intentionally returns 1 with `UNRESOLVED/high` on the split finding.

```bash
mini-antemortem-cli check \
  --target-provider openai \
  --judge-provider anthropic \
  --train examples/demo_config/train.jsonl \
  --test examples/demo_config/test.jsonl \
  --rubric examples/demo_config/rubric.json \
  --variants examples/demo_config/variants.json \
  --input-kind text --require-source-disjoint \
  --json \
  --fail-on-severity high
```

`--require-source-disjoint` accepts `auto` or `disjoint`. Pairing it with
`--validation-mode paired` returns 2. Source-aware and non-legacy format
checks reject conflicting repeated mode options. In every input file they also
reject duplicate JSON keys and non-finite numbers, which are `NaN`, `Infinity`
and overflowing literals such as `1e999`. Outside JSON strings they accept only
spaces, tabs and line breaks as whitespace. Default runs keep the earlier
decoding, which trims other Unicode whitespace around dataset rows. With a
source gate enabled, use a single severity and a
nonempty selection from `REAL,GHOST,NEW,UNRESOLVED`. Unknown labels or
contradictory filters return 2. Without a severity gate, a label filter alone
has no effect. See the [split examples](releases/v0.12.0.md).

In a source check, `--fail-on-blocker` counts as `--fail-on-severity blocker`.
Repeating that same level in either form is accepted. A different explicit
level returns 2 before any dataset is read or report printed, in either flag
order. Without `--require-source-disjoint`, an explicit severity still takes
precedence over the alias.

