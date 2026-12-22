# Public Claim Ledger

Status marker: `generated`, `source-backed`, `command-backed`, `artifact-backed`, `qualitative`, `not-claimed`.

| Public claim | Location | Source of truth | Verification command | Status |
|---|---|---|---|---|
| Repository는 `hibou04-ops/mini-antemortem-cli`. | README, generated claims | `pyproject.toml` project URLs | `python scripts/generate_readme_claims.py --check` | generated |
| PyPI distribution은 `mini-antemortem-cli`. | README, generated claims | `pyproject.toml` `[project].name` | `python scripts/check_repo_consistency.py` | generated |
| Import package는 `mini_antemortem_cli`. | README, generated claims | Hatch wheel package path | `python scripts/generate_readme_claims.py --check` | generated |
| Package version은 local metadata에서 생성. | generated claims | `pyproject.toml`, `__init__.__version__` | `python scripts/check_repo_consistency.py` | generated |
| CLI command는 `mini-antemortem-cli`. | README, generated claims | `pyproject.toml` `[project.scripts]` | `python scripts/check_repo_consistency.py` | generated |
| CLI subcommands는 `check`, `list-traps`. | generated claims, CLI docs | `src/mini_antemortem_cli/cli.py` AST | `python scripts/check_repo_consistency.py` | generated |
| MCP extra는 `[mcp]`, command는 `mini-antemortem-cli-mcp`. | README, generated claims | `pyproject.toml` optional extras/scripts | `python scripts/check_repo_consistency.py` | generated |
| Built-in trap count와 IDs는 source-backed. | README, generated claims | `CALIBRATION_TRAPS` / `analytical_traps()` | `python scripts/generate_readme_claims.py --check` | generated |
| Default check는 deterministic/no-network. | README, trust model | Source implementation과 no provider-call tests | `python scripts/release_audit.py --no-network` | command-backed |
| Demo replay는 deterministic. | README, examples docs | `examples/_demo_output.txt` | `python examples/demo_replay.py` | artifact-backed |
| Golden cases는 trap registry를 cover. | README, generated claims | `benchmarks/golden_cases/expected_cases.json` | `python scripts/run_golden_cases.py --check` | artifact-backed |
| Fixture integrity는 SHA-256으로 check. | README, release docs | `benchmarks/golden_cases/manifest.sha256` | `python scripts/verify_fixture_integrity.py` | artifact-backed |
| Disk-verified file:line citation 지원. | README | 이 package에는 없음 | None | not-claimed |
| Provider/model superiority 증명. | README | 구현하지 않음 | None | not-claimed |
| 출처가 일부 누락돼도 확인된 공통 출처는 차단합니다. | 0.12.0 안내 | `traps.py` | `python -m pytest -q tests/test_source_disjoint.py tests/test_split_guards.py` | source-backed |
| 두 크기 단위 모두 묶음을 통째로 배정하고 모든 행을 보존합니다. | README | `catalog_split.py` | `python -m pytest -q tests/test_catalog_split.py tests/test_catalog_objectives.py` | source-backed |
| 모든 문서가 연결되면 예제의 분할 요청을 거부합니다. | 0.12.0 안내 | `examples/source_split.py` | `python examples/source_split.py` | command-backed |
| 기록된 출처의 진위를 독립적으로 확인합니다. | 검증 범위 | 호출자가 제공한 정보 | 해당 없음 | not-claimed |

## 0.11.0 검증된 추가 계약

| 주장 | 근거 | 재현 | 상태 |
|---|---|---|---|
| 개발 사례 7개에서 label/식별자 오탐 4개 교정, 실제 입력 노출 2개 유지 | `benchmarks/upgrade-0.11.0/*.json` | `python benchmarks/precision_cost.py` | artifact-backed |
| 1,000개 같은 prompt의 최대값1 유지, 정규화1회·union/intersection0회 | `benchmarks/precision_cost.py` | `python benchmarks/precision_cost.py` | command-backed |
| 정책 오류·missing test·paired 내용 확인·선택된 입력 노출 | `tests/test_precision_contracts.py` | `python -m pytest -q tests/test_precision_contracts.py` | source-backed |
| 일반 오탐률/실제 모델 품질 개선 | 확립되지 않음 | 해당 없음 | not-claimed |
