# Trust Model

`mini-antemortem-cli` verifies structural properties of an `omegaprompt`
calibration configuration. It does not verify model quality.

## What It Verifies

- The source-backed built-in trap registry exposed by `analytical_traps()`.
- Deterministic classification of local dataset/rubric/variant inputs.
- Explicit trap IDs on every `AnalyticalFinding`.
- Config-referenced citations (`cite` field), as of 0.9.0, on the
  high-signal traps: the computed value the trap fired on (overlapping
  ids, dominant rubric dimension and weight, max pairwise variant
  Jaccard, undersized test slice). These reference the supplied
  calibration config, not on-disk source files.
- Severity assignment according to local classifier rules.
- CLI policy gates via `--fail-on-severity` and `--fail-on-label`.
- MCP path boundaries for filesystem inputs.
- Compatibility shape with `omegaprompt.preflight.PreflightReport` and `derive_adaptation_plan`.

Current trap IDs:

- `self_agreement_bias`
- `small_sample_kc4_power`
- `variants_homogeneous`
- `rubric_weight_concentration`
- `judge_budget_too_small`
- `empty_reference_with_strict_rubric`
- `no_held_out_slice`
- `train_test_id_overlap`
- `routed_provider_opaque_family`
- `few_shot_leakage_into_test`
- `rubric_dead_weight_dimension`

## What It Does Not Verify

- Provider/model superiority.
- Statistical validity of a calibration result.
- Production adoption or external validation.
- Live endpoint reliability.
- Disk-verified source file citations. (The 0.9.0 `cite` field references
  the supplied calibration config, not on-disk source files.)
- Append-only audit trails.

## Deterministic / No-Network Boundary

The classifier, literal text recipes and catalog splitter run locally. A custom
generation callback runs with the caller's privileges. Use a trusted function
without external inputs or side effects. Building and installing distributions
may download dependencies, including during publish readiness.

## Trap Policy Threshold Boundary

`TrapPolicy` controls thresholds such as minimum held-out size, near-duplicate
Jaccard, rubric concentration, and small-budget axis limit. A policy override
changes classification thresholds; it does not change the trap registry.

## Train/Test Split Caveats

The split check compares IDs and inputs. With `require_source_disjoint=True`
it also checks declared `metadata.source_groups`. Positive overlap blocks
even amid incomplete declarations. Incomplete evidence alone requires review.
The split finding withholds IDs in source mode. Other findings and file
diagnostics may still contain supplied names or IDs.

The [catalog example](../examples/source_split.py) keeps all physical rows.
Both sizing units group prose by NFC and folded Unicode whitespace. For TSV,
fixed-width records and code, use a format-aware partition upstream. The
splitter cannot verify the origin labels, stratification, effective sample size
or independence. See [0.12.0](releases/v0.12.0.md) for comparison modes.

## Same-Vendor And Routed-Provider Limitations

Same-family target/judge pairs are flagged as self-agreement risk. Routed
providers are flagged as `UNRESOLVED` because the served-model family is not
visible to a static config pass.

## Severity Semantics

Severity is a local policy signal:

- `blocker`: strongest finding, enforced only by a matching CLI gate.
- `high`: strong enough for CI gates and adaptation-plan discipline.
- `medium`: actionable warning.
- `low`: informational or clean-path evidence.

## CLI Fail-On Policy

By default, `check` exits `0` after reporting findings. `--fail-on-severity`
turns the CLI into a policy gate for labels selected by `--fail-on-label`
(`REAL,UNRESOLVED` by default).

## MCP Boundary

The MCP server exposes `analytical_preflight` and `list_traps`. Path inputs are
restricted to `MINI_ANTEMORTEM_WORKSPACE_ROOT` or the current working directory.
Inline dict/list inputs bypass filesystem reads.

## Adaptation-Plan Compatibility

Findings use local `AnalyticalFinding` models. The optional bridge validates
their JSON fields against the installed omegaprompt models through
`mini_antemortem_cli.bridge.to_omegaprompt_findings`. This package does not
mutate an `AdaptationPlan`.

## 0.11.0 scope clarification

The [0.11.0 upgrade notes](upgrade-0.11.0.md) distinguish potential exposure
in the example pool from selected inputs. Shared output labels alone do not
establish input exposure. Paired remeasurement cannot establish generalization
or excuse conflicting content or partial ID overlap.
