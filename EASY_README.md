# mini-antemortem-cli — Easy Start

[English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.md) · [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md) · [English easy](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README.md) · [한국어 쉬운 설명](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README_KR.md)

Before paying for a calibration run, check whether the test questions have already appeared in training. This tool inspects local files. It makes no model requests and needs no API key. It cannot tell you which prompt will produce better answers.

## 0.12.0 · try the offline demo

Use Python 3.11 or later. When this version is available on PyPI, run the commands below. To use the local source, replace the install line with `python -m pip install .` at the repository root. Package installation may use the network.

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

Seeing `[FAIL]` first is correct. The demo tries a bad split, then a control. It checks what the CLI returned before printing the summary. To see the full list of rules, run `mini-antemortem-cli list-traps --json`.

## Check your first files

Run this from the [v0.12.0 source root](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0) in Bash. These sample files ship with the source distribution. A wheel alone provides the demo above.

```bash
mini-antemortem-cli check \
  --target-provider openai --judge-provider anthropic \
  --train examples/demo_config/train.jsonl --test examples/demo_config/test.jsonl \
  --rubric examples/demo_config/rubric.json --variants examples/demo_config/variants.json \
  --input-kind text --require-source-disjoint
```

The first line reads `Summary: HOLD [high] - 2 REAL, 8 GHOST, 0 NEW, 1 UNRESOLVED`. There are only eight test rows. The split check also lacks origin information on all 20 rows. Look for `train_test_id_overlap` and `incomplete_rows=20`.

1. Make separate training and evaluation JSONL files using one object per line. Start with a unique ID and the input. For source checks, record the same code on every row derived from one document. Example row · `{"id":"q1","input":"When can I cancel?","metadata":{"source_groups":["faq/3"]}}`.
2. Use the [rubric](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/examples/demo_config/rubric.json) for scoring criteria and [variants](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/examples/demo_config/variants.json) for candidate prompts as templates. Replace the four paths with yours. The provider names describe the run you intend to make.
3. Read the split finding. `REAL/blocker` means a shared ID, input or declared origin needs attention. `UNRESOLVED/high` means the check lacks usable evidence. `GHOST/low` means this check found no overlap in the supplied data. It cannot verify the source labels.
4. By default the command reports and exits 0 even on serious findings. Add `--fail-on-severity high --json` in CI to exit 1 on high or blocker findings labeled `REAL` or `UNRESOLVED`. Exit 2 means fix the command or input files first. `NEW` marks a signal to review. `medium` and `low` are below this threshold.

## When copies matter

From the same directory run `python examples/source_split.py`. The example requests two rows, then two distinct texts. The latter needs three rows because a document repeats another's sentence. Joining the two remaining source families makes a split impossible. The example checks that refusal too.

`split_catalog` keeps copies on the same side in both modes. It treats Unicode NFC and folded whitespace as equivalent for prose. Tabs can encode empty columns and spaces can change code. For those inputs, split by source with a format-aware tool first, then check with `--input-kind tsv`, `fixed` or `python-expr` for short expressions. [Full input rules and Python example](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.md) · [Release and migration guide](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/releases/v0.12.0.md)

## Trap registry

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

## Optional bridge contract checks

The repository is `hibou04-ops/mini-antemortem-cli`. The CLI and distribution are `mini-antemortem-cli`. Python imports `mini_antemortem_cli`. Only `pydantic>=2.6.0` is required. For MCP use `mini-antemortem-cli[mcp]==0.12.0` and `mini-antemortem-cli-mcp`. For conversion to the separate omegaprompt models use `mini-antemortem-cli[bridge]==0.12.0`. Maintainers can compare schemas and JSON round trips at the source root.

```bash
python -m pip install ".[dev,mcp,bridge]"
python -m pytest -m bridge tests/test_bridge_contracts.py
```

Only an absent parent skips this optional integration file. A broken installed parent fails it.

## Evidence and documentation

- Generated claims · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims_kr.md)
- Trust model · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model_kr.md)
- Toolkit positioning · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning_kr.md)
- Claim ledger · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger_kr.md)
- Examples · [English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples_kr.md)
- [Release checklist](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/release_checklist.md) · [Changelog](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/CHANGELOG.md)

[README.ko.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md) is the canonical Korean guide. [README_KR.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README_KR.md) is its byte-identical compatibility copy.

Apache 2.0 · [LICENSE](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/LICENSE) · [NOTICE](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/NOTICE) · [Vendored contract attribution](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/src/mini_antemortem_cli/_vendor/NOTICE)
