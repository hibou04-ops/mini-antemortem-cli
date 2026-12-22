# Changelog

## [0.12.0] - 2026-12-22

[Release notes and migration](docs/releases/v0.12.0.md) · [Offline example](examples/source_split.py)

- Add opt-in split comparison via `check --input-kind` and `analytical_preflight(input_kind=...)`. Keep legacy defaults and few-shot behavior.
- Surface unsupported comparisons as unresolved, with a versioned note. Explicit paired runs compare references exactly.
- Check declared origins with `--require-source-disjoint` or `require_source_disjoint=True`. A shared group blocks independent evaluation even when the text changed. Incomplete declarations require review. Paired mode conflicts with this check.
- Carry source groups through linked batches, local transforms and literal text recipes. Keep inherited metadata separate from other fields that reuse the same dictionary.
- Add `catalog_split.split_catalog` for prose. Keep source families, derivatives and normalized duplicates together. Target the closest nonempty proper split by physical rows or `unique_text`, with deterministic representative IDs and all rows retained.
- Reject duplicate JSON keys, non-finite numbers and conflicting mode declarations in format-aware or source-aware CLI checks. The JSON rules cover the datasets, rubric, variants and policy. Reject conflicting source gate filters, including the deprecated `--fail-on-blocker` combined with a different explicit severity. Report unreadable files and oversized policy thresholds as configuration errors.
- In the same checks, reject control characters and special spaces around dataset rows instead of trimming them. JSON allows only ordinary spaces, tabs and line breaks there. Default runs still trim them.
- Compare `python-expr` inputs without printing compiler warnings about their text. A valid expression such as `x is 0` stays comparable when Python treats warnings as errors.
- Require review when a `python-expr` input starts its expression on a later line and indents it there, which Python rejects. Spaces or tabs at the very start, blank lines around the expression and line breaks inside brackets remain valid.
- Report any input file nested too deeply to decode as a one-line configuration error with exit 2, including in default runs. State that zero examples were selected when the selection is empty but the pool is not.
- Treat an empty in-memory test dataset as missing when source checks are on. The holdout and sample-size findings no longer describe it as usable evidence.
- Include the publish workflow used by the packaged tests alongside the changelog in the source distribution. Keep standalone dependencies, optional integrations and manual publication unchanged.
- Pass the manual release tag to the publish workflow as data, reject anything other than an exact `v1.2.3` form, and check out the full `refs/tags/` name.
- 분할 입력의 형식을 지정할 수 있습니다. 판독 불가 사례는 보류하고 기본 동작과 예시 노출 규칙은 유지합니다.
- 출처가 같은 원문과 파생문을 함께 묶습니다. 평가 크기를 실제 행 수와 정규화한 본문 수 중에서 선택할 수 있으며, 대표 ID를 반환해도 중복 행을 삭제하지 않습니다.
- 출처 검사에서 구 별칭 `--fail-on-blocker`와 다른 `--fail-on-severity` 값을 함께 쓰면 데이터를 읽기 전에 종료 코드 2로 거부합니다. 출처 검사를 쓰지 않을 때는 기존처럼 명시한 심각도가 우선합니다.
- `python-expr` 비교 중 입력 내용 때문에 생기는 컴파일러 경고를 출력하지 않습니다. 경고를 오류로 처리하는 환경에서도 `x is 0` 같은 올바른 표현식을 비교할 수 있습니다.
- `python-expr` 입력에서 표현식이 둘째 줄 이후에 시작하면서 들여쓰기되어 있으면 Python 문법에 맞지 않으므로 검토 대상으로 분류합니다. 입력 맨 앞의 공백과 탭, 표현식 앞뒤의 빈 줄, 괄호 안의 줄바꿈은 그대로 허용합니다.
- 지나치게 깊이 중첩된 입력 파일은 기본 실행에서도 한 줄짜리 설정 오류로 알리고 종료 코드 2를 반환합니다. 예시 후보가 있어도 선택 목록이 비어 있으면 선택한 예시가 0개라고 표시합니다.
- 출처 검사나 기본값 외 형식을 쓰면 데이터셋, 평가 기준, 프롬프트 후보, 정책 파일 모두에서 중복 JSON 키와 `NaN`, `Infinity`, `1e999`처럼 유한하지 않은 숫자를 거부합니다.
- 같은 검사에서 데이터셋 행 앞뒤에 일반 공백, 탭, 줄바꿈이 아닌 제어 문자나 특수 공백이 있으면 지우지 않고 거부합니다. 기본 실행에서는 기존처럼 제거합니다.
- 출처 검사를 켜면 메모리에서 만든 빈 평가용 데이터셋은 데이터가 없는 것으로 봅니다. 평가 데이터 누락과 표본 크기 판정에서도 쓸 수 있는 근거로 설명하지 않습니다.
- 배포 워크플로는 입력한 태그를 명령이 아닌 데이터로 다룹니다. `v1.2.3` 형식과 정확히 일치하지 않으면 거부하며, 이름이 같은 브랜치와 혼동하지 않도록 `refs/tags/` 전체 경로로 체크아웃합니다.

## [0.11.3] - 2026-11-03 - PyPI packaging alignment

- Align distribution and runtime versions with the requested v0.11.3 publication target.
- Preserve changes from the earlier 0.11.4 source snapshot and the optional bridge regression suite.
- Add an installed, offline quickstart demo exercising real CLI failure and healthy-control fixtures.
- Require standard PyPI/uvx quickstarts and check built metadata with twine before publication.

### Retained source snapshot documentation changes

- Clarify public documentation and examples for general AI/ML verification and software quality engineering.
- Preserve the verification contracts, SDK interfaces and license notices.

### Initial 0.11.3 source snapshot - 2026-11-02

- Add optional real-omegaprompt integration tests for vendored model schemas, JSON roundtrips, Enum values and validation errors.
- Skip the optional integration file only when the parent package is absent; retain the standalone dependency boundary.
- The initial snapshot used source-release instructions; the packaging alignment above replaces them with the standard PyPI installation contract.

## [0.11.2] - 2026-11-02

- Remove the required omegaprompt dependency; retain it only in optional `[bridge]`.
- Ship the local contract support needed for standalone imports, CLI and offline fixtures; preserve vendored attribution.
- Make parent integration explicit through JSON-boundary conversion.
- Synchronize English and canonical Korean READMEs; retain the identical legacy Korean copy.

## [0.11.1] - 2026-11-01

Adds `mini_antemortem_cli.traps.CANONICAL_TRAP_CODES` and `get_canonical_trap_code()`: the 11 built-in trap identifiers have explicit stable codes `OMG001` through `OMG011`. Unknown names raise `KeyError`. The existing trap identifiers, findings, and classifier behavior are preserved.

Includes an MCP 1.x/2.x import-layout compatibility shim (`FastMCP` / `MCPServer`). Local verification used SDK 1.30.0; SDK 2.x runtime behavior is not verified, and the declared supported dependency remains `mcp>=1.0.0,<2.0.0`.

## 0.11.0 - 2026-10-28

few-shot 공유 출력 라벨·대소문자 식별자의 오탐을 교정하고 후보 pool과 실제 선택의 입력 노출을 구분합니다. 정책의 타입·범위·미지 키를 검증하고 missing-test 정책을 적용합니다. paired 재측정은 ID와 내용을 함께 확인합니다. 정확한 Jaccard 최대값이 확정되면 중복 비교를 종료하며 Windows fixture 재생성은 LF로 고정합니다.

검증 범위와 호환성: [upgrade 0.11.0](docs/upgrade-0.11.0.md). 유료 provider/model 품질 검증과 전체 실행시간 배속은 주장하지 않습니다.

## 0.10.1 - 2026-10-08

Bound FastMCP to SDK >=1,<2. Add an installed offline trap registry path and analytical findings handoff. Align README and release checklist with the existing manual workflow_dispatch/release_tag publish path.

Compatibility: no renamed imports, CLI/MCP identifiers, schemas or relaxed gates.
Upgrade with the same PyPI distribution name; MCP users reinstall its [mcp] extra.


All notable changes to `mini-antemortem-cli` are documented here. This
project adheres to [Semantic Versioning](https://semver.org/).

## [0.10.0] - 2026-06-12

This release adds two new trap rules (taking the source-backed count to
**eleven**), corrects a long-standing claim-drift in the package's own trap
count, makes the publish workflow version-agnostic, and ships a distribution
README overhaul.

### Added

- **`few_shot_leakage_into_test` trap.** Few-shot examples are baked into every
  prompt variant, so they are part of what the model sees at inference. When a
  few-shot example's `input` or `output` text matches a held-out test (or
  train) dataset item, the model has effectively been handed the answer — the
  score reflects memorisation, not generalisation. Fires `REAL`/`HIGH` on test
  overlap, `REAL`/`MEDIUM` on train-only overlap, and carries the leaked item
  ids in `cite`. This is distinct from `train_test_id_overlap`, which only
  compares item *ids* and never inspects few-shot content. Gated by the new
  `TrapPolicy.check_few_shot_leakage` flag (default `True`).
- **`rubric_dead_weight_dimension` trap.** `JudgeRubric` only requires the
  *sum* of dimension weights to be positive, so an individual dimension may
  legally carry `weight == 0.0`. Such a dimension is still serialised into the
  judge prompt verbatim (spending tokens and attention) but contributes nothing
  to the fitness `normalized_weights()` produces. Fires `REAL`/`MEDIUM` when a
  zero-weight dimension coexists with a weighted one; the dead dimension names
  are surfaced in `cite`.
- **`TrapPolicy.check_few_shot_leakage`.** New tuneable flag (default `True`)
  to disable the few-shot-leakage check for tasks where few-shot inputs are
  intentionally drawn from the eval distribution.

### Changed

- **Source-backed trap count: 9 → 11.** Both new traps are deterministic and
  reachable through the real `omegaprompt` domain objects. The false-positive
  corpus grew to 53 cases (0/53, 0.00%) with ≥3 benign cases per new trap, and
  golden cases cover the REAL and GHOST classification of each.

### Fixed

- **Claim-drift in the package's own trap count.** The package described its
  trap count inconsistently — `pyproject.toml` said "nine" while the GitHub
  repository description said "seven". The single source of truth is
  `analytical_traps()`; every reference (`pyproject`, all four READMEs, the
  `__init__` docstring, the MCP server instructions, and the generated claim
  docs) is now derived from it, the count is correct everywhere (11), and
  `scripts/check_repo_consistency.py` was hardened to also enforce trap-ID
  presence in `docs/trust_model.*` (which previously could drift silently).
- **Version-agnostic publish workflow.** `.github/workflows/publish.yml`
  previously used a hard-coded `v0.4.0` example tag while pyproject had drifted
  ahead. The workflow now adds a "Verify version agreement" step that reads the
  version from `pyproject.toml` via `tomllib`, parses `__init__.__version__`,
  strips the leading `v` from the release tag, and fails the build unless all
  three match — so a tag/metadata mismatch fails fast instead of silently
  publishing the wrong version.

## [0.9.1] - 2026-06-08

### Fixed

- **Config-load `ValueError` stderr is now a single line.** `Dataset.from_jsonl`
  re-raises a bad-schema row as a plain `ValueError` whose string is a multi-line
  pydantic report, so a bad-schema `--train` / `--test` file emitted a multi-line
  stderr — contradicting the documented one-line guarantee (the other loader
  branches were already terse). Only the first line is now emitted. The exit code
  is unchanged (still `2`); a regression test locks the single-line behavior.

## [0.9.0] - 2026-06-08

This release makes the verdict visible, makes findings self-contained, and
fails cleanly — then settles the one outstanding severity-contract question
and moves the project to Beta.

### Added

- **Text-mode verdict line (C1).** `check` text output now leads with one
  grep-friendly `Summary:` line surfacing the existing native 5-level status
  (`PASS` / `ADVISORY` / `HOLD` / `BLOCK` / `NEEDS_MORE_EVIDENCE`), label
  counts, and highest severity. The core verdict, previously visible only to
  `--json` consumers, is now visible to the default (text) user.
- **Config-referenced citations (C2).** High-signal findings now populate the
  existing optional `cite` field with the computed value the trap fired on:
  `train_test_id_overlap` (overlapping ids), `rubric_weight_concentration`
  (dominant dimension and weight), `variants_homogeneous` (max pairwise
  Jaccard), and `small_sample_kc4_power` (test slice size vs threshold).
  These reference the supplied calibration config, not on-disk source files;
  the `AnalyticalFinding` schema is unchanged.
- **`list-traps --json` (H1).** The `list-traps` subcommand accepts `--json`
  and emits a `[{"id", "hypothesis"}, ...]` array. Text remains the default.

### Changed

- **Exact train/test ID overlap is now `BLOCKER` (H2) — behavior change.**
  The `train_test_id_overlap` trap emits `blocker` severity (was `high`) on
  exact train/test ID overlap: the held-out set is not held out, a hard leak.
  Within-slice duplicates remain `medium`. This is a public severity-contract
  change. `--fail-on-severity high` still catches `blocker` (4 ≥ 3 in the
  severity order), so no CI gate regresses; the false-positive audit stays
  0/45 (the benign corpus has no overlap cases by construction). The
  `summarize_findings` roll-up now reports `BLOCK` status for an overlap.
- **Input-file load failures now exit cleanly (C3).** Missing files, malformed
  JSON, and schema mismatches in `--train` / `--test` / `--rubric` /
  `--variants` / `--policy` are caught and reported as a one-line stderr
  message naming the file (as the user supplied it) and the error class, then
  the CLI exits `2` (configuration error — distinct from the policy-gate exit
  `1`). Previously these propagated as raw Python tracebacks.
- **Development status: `3 - Alpha` -> `4 - Beta`.** Going forward, changes to
  the CLI / JSON / MCP surface are committed to be additive-only.
- Documentation: the README/`trust_model` "Disk-verified file:line citations:
  No" row now distinguishes disk citations (still No) from the new
  config-referenced citations (Yes, via C2). The `--fail-on-blocker` help text
  and exit-code docs reflect that overlap now emits `BLOCKER`.

[0.10.0]: https://github.com/hibou04-ops/mini-antemortem-cli/releases/tag/v0.10.0
[0.9.1]: https://github.com/hibou04-ops/mini-antemortem-cli/releases/tag/v0.9.1
[0.9.0]: https://github.com/hibou04-ops/mini-antemortem-cli/releases/tag/v0.9.0
