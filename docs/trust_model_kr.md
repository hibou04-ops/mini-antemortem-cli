# Trust Model

`mini-antemortem-cli`는 `omegaprompt` calibration config의 구조적 속성을 검증합니다. Model quality 자체를 검증하지는 않습니다.

## 검증하는 것

- `analytical_traps()`가 노출하는 source-backed built-in trap registry.
- 로컬 dataset/rubric/variant 입력에 대한 deterministic classification.
- 모든 `AnalyticalFinding`의 explicit trap ID.
- 0.9.0부터, high-signal trap에 대한 config-referenced citation(`cite` 필드):
  trap이 발화한 계산값(겹치는 id, 지배적 rubric dimension과 weight,
  variant의 최대 pairwise Jaccard, 너무 작은 test slice). 이는 사용자가
  제공한 calibration config를 가리키며, 디스크상의 소스 파일이 아닙니다.
- 로컬 classifier rule에 따른 severity assignment.
- `--fail-on-severity`, `--fail-on-label` 기반 CLI policy gate.
- MCP filesystem input의 workspace boundary.
- `omegaprompt.preflight.PreflightReport`, `derive_adaptation_plan`과의 shape compatibility.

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

## 검증하지 않는 것

- Provider/model superiority.
- Calibration result의 statistical validity.
- Production adoption 또는 external validation.
- Live endpoint reliability.
- Disk-verified source file citation. (0.9.0의 `cite` 필드는 디스크상의 소스
  파일이 아니라 제공된 calibration config를 가리킵니다.)
- Append-only audit trail.

## Deterministic / No-Network 경계

검사와 문자열 조합, 원문 목록 분할은 로컬에서 수행합니다. 사용자가 지정한 생성 함수는 호출자의 권한으로 실행되므로 외부 입력이나 부수 효과가 없는 신뢰할 수 있는 함수를 쓰세요. 배포 준비 단계에서 패키지를 빌드하거나 설치할 때 의존성을 내려받을 수 있습니다.

## Trap Policy Threshold 경계

`TrapPolicy`는 minimum held-out size, near-duplicate Jaccard, rubric concentration, small-budget axis limit 같은 threshold를 조정합니다. Policy override는 classification threshold를 바꾸지만 trap registry 자체를 바꾸지 않습니다.

## Train/Test Split Caveat

분할 검사는 ID와 입력을 비교합니다. `require_source_disjoint=True`이면 `metadata.source_groups`에 기록한 출처도 확인합니다. 출처가 불완전해도 확인된 겹침은 차단하고, 근거만 부족하면 검토를 요청합니다. 출처 검사에서는 분할 판정에 ID를 표시하지 않지만 다른 판정과 파일 오류에는 이름이나 ID가 포함될 수 있습니다.

[분할 예제](../examples/source_split.py)는 모든 행을 보존합니다. 어떤 크기 단위를 선택해도 유니코드 NFC를 적용하고 공백을 합쳐 같은 본문을 묶습니다. TSV, 고정 폭 레코드, 코드는 먼저 해당 형식을 이해하는 도구로 나누세요. 출처 기록의 정확성, 표본 구성, 유효 표본 수나 통계적 독립성은 보장하지 않습니다. 형식별 비교 방법은 [0.12.0 안내](releases/v0.12.0.md)를 참고하세요.

## Same-Vendor / Routed-Provider 한계

같은 family의 target/judge pair는 self-agreement risk로 flag됩니다. Routed provider는 served-model family가 static config pass에서 보이지 않으므로 `UNRESOLVED`로 flag됩니다.

## Severity 의미

- `blocker`는 가장 높은 심각도입니다. CLI에서는 지정한 차단 조건이 일치할 때만 실패로 처리합니다.
- `high`: CI gate와 adaptation-plan discipline에 충분히 강한 signal.
- `medium`: actionable warning.
- `low`: informational 또는 clean-path evidence.

## CLI Fail-On Policy

기본 `check`는 finding을 출력하고 exit `0`입니다. `--fail-on-severity`를 주면 `--fail-on-label`로 선택한 label에 대해 policy gate가 됩니다. 기본 label은 `REAL,UNRESOLVED`입니다.

## MCP Boundary

MCP server는 `analytical_preflight`, `list_traps`를 노출합니다. Path input은 `MINI_ANTEMORTEM_WORKSPACE_ROOT` 또는 현재 working directory 안으로 제한됩니다. Inline dict/list input은 filesystem을 읽지 않습니다.

## Adaptation-Plan Compatibility

판정은 로컬 `AnalyticalFinding` 객체로 반환합니다. 선택 기능인 `mini_antemortem_cli.bridge.to_omegaprompt_findings`는 설치된 omegaprompt 모델로 JSON 필드를 검증해 변환합니다. 이 패키지가 `AdaptationPlan`을 직접 변경하지는 않습니다.

## 0.11.0 범위 정정

[0.11.0 전환 안내](upgrade-0.11.0.md)는 전체 후보에서의 노출 가능성과 선택한 예시의 입력 노출을 구분합니다. 출력 라벨만 같아서는 입력 노출을 입증할 수 없습니다. 같은 사례의 재측정으로 독립 표본에 대한 일반화 성능을 입증할 수 없으며, 내용이 충돌하거나 ID가 일부만 겹치면 차단합니다.
