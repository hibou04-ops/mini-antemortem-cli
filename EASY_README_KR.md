# mini-antemortem-cli — 빠른 시작

[English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.md) · [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md) · [English easy](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README.md) · [한국어 쉬운 설명](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README_KR.md)

모델을 호출하기 전에 평가 문제가 이미 학습 자료에 들어가 있는지 확인하세요. 이 도구는 내 컴퓨터에 있는 파일만 검사합니다. API 키가 필요 없고 모델 호출 비용도 들지 않습니다. 어떤 프롬프트가 더 나은 답변을 내는지는 별도 실험으로 확인하세요.

## 0.12.0 · 오프라인 데모 실행하기

Python 3.11 이상을 사용하세요. PyPI에서 이 버전을 받을 수 있으면 다음 명령을 실행합니다. 로컬 소스로 확인하려면 저장소 최상위에서 첫 줄을 `python -m pip install .`로 바꾸세요. 설치하는 동안에는 인터넷이 필요할 수 있습니다.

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

처음에 `[FAIL]`이 나오는 게 정상입니다. 데모는 일부러 ID가 겹치는 데이터를 먼저 검사하고, 다음으로 분리된 데이터를 검사합니다. 실제 CLI의 판정과 종료 코드를 확인한 뒤 세 줄을 출력합니다. 검사 목록은 `mini-antemortem-cli list-traps --json`으로 볼 수 있습니다.

## 예제 파일로 검사하기

[v0.12.0 소스](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0) 최상위에서 Bash로 실행하세요. 이 명령에는 소스 배포본에 들어 있는 예제 파일이 필요합니다. 휠만 설치한 환경에서는 위 데모를 실행할 수 있습니다.

```bash
mini-antemortem-cli check \
  --target-provider openai --judge-provider anthropic \
  --train examples/demo_config/train.jsonl --test examples/demo_config/test.jsonl \
  --rubric examples/demo_config/rubric.json --variants examples/demo_config/variants.json \
  --input-kind text --require-source-disjoint
```

첫 줄에는 `Summary: HOLD [high] - 2 REAL, 8 GHOST, 0 NEW, 1 UNRESOLVED`가 나옵니다. 평가용 표본이 8행밖에 되지 않고 전체 20행에 출처가 빠져 있습니다. `train_test_id_overlap` 항목의 `incomplete_rows=20`을 확인하세요.

1. 학습용과 평가용 JSONL 파일을 따로 만드세요. 각 줄에 고유한 ID와 입력 문장을 담은 객체를 하나씩 적습니다. 출처를 검사하려면 같은 문서에서 만든 모든 행에 같은 출처 코드를 넣으세요. 한 행의 예는 `{"id":"q1","input":"언제까지 취소할 수 있나요?","metadata":{"source_groups":["faq/3"]}}`입니다.
2. [평가 기준표](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/examples/demo_config/rubric.json)와 [프롬프트 후보](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/examples/demo_config/variants.json)의 형식에 맞춰 내 파일을 준비하세요. 위 명령의 네 경로를 바꾸고 평가 대상과 채점 모델의 제공사 이름을 적습니다.
3. 분할 판정을 읽으세요. `REAL/blocker`이면 공통 ID, 입력, 출처가 있는지 확인합니다. `UNRESOLVED/high`이면 판단할 정보가 부족합니다. `GHOST/low`이면 입력한 자료에서 겹침을 발견하지 못한 것입니다. 출처 코드가 실제로 맞는지까지 검증해 주지는 않습니다.
4. 기본 설정은 심각한 문제가 있어도 결과를 출력하고 0으로 끝납니다. CI에서 `--fail-on-severity high --json`을 추가하면 `REAL` 또는 `UNRESOLVED` 중 심각도가 `high`나 `blocker`인 항목이 있을 때 1로 끝납니다. 2가 나오면 명령이나 입력 파일을 먼저 고치세요. `NEW`는 추가로 살필 신호이며 `medium`과 `low`는 이 차단 기준보다 낮은 심각도입니다.

## 복사본이 많다면

같은 위치에서 `python examples/source_split.py`를 실행하세요. 두 행을 요청할 때와 서로 다른 본문 두 개를 요청할 때를 비교합니다. 두 번째 경우에는 같은 문장이 다른 문서에도 있어 세 행을 함께 골라야 합니다. 마지막 두 출처 묶음까지 연결하면 분할할 수 없으므로 예제는 이때 거부되는지도 확인합니다.

`split_catalog`는 어떤 단위로 세든 같은 본문을 한쪽에 모읍니다. 일반 문장에 맞춰 유니코드 NFC를 적용하고 여러 공백을 하나로 합칩니다. 표의 빈 열이나 코드 속 공백이 중요하면 해당 형식을 이해하는 도구로 출처에 따라 먼저 나누세요. 그런 뒤 `--input-kind tsv`, `fixed` 또는 짧은 Python 표현식에 한해 `python-expr`로 확인하세요. [상세 입력 규칙과 Python 예제](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md) · [버전 전환 안내](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/releases/v0.12.0.md)

## 검사 항목 목록

| 검사 ID | 확인할 질문 |
|---|---|
| `self_agreement_bias` | 평가 대상과 채점 모델이 같거나 같은 제공사 계열인가요? |
| `small_sample_kc4_power` | 평가용 표본이나 전체 표본이 설정한 기준보다 적은가요? |
| `variants_homogeneous` | 프롬프트들이 서로 다른 접근을 시험하기 어려울 만큼 비슷한가요? |
| `rubric_weight_concentration` | 한 항목에 가중치가 쏠려 있나요? |
| `judge_budget_too_small` | 채점 출력 예산에 비해 평가 항목과 필수 조건이 많나요? |
| `empty_reference_with_strict_rubric` | 정답과 비교해야 하는데 정답이 빠져 있나요? |
| `no_held_out_slice` | 별도 평가용 데이터가 없나요? |
| `train_test_id_overlap` | 학습용과 평가용에 ID, 입력 또는 출처가 겹치나요? |
| `routed_provider_opaque_family` | 중개 서비스를 거쳐 실제 모델 계열을 확인하기 어렵나요? |
| `few_shot_leakage_into_test` | 후보 예시나 실제 선택한 예시에서 평가 입력이 노출되나요? |
| `rubric_dead_weight_dimension` | 가중치가 0인 항목도 채점 모델에 전달되나요? |

## 선택 항목인 bridge의 계약 검증

저장소는 `hibou04-ops/mini-antemortem-cli`, 배포 패키지와 CLI는 `mini-antemortem-cli`, Python 모듈은 `mini_antemortem_cli`입니다. 필수 의존성은 `pydantic>=2.6.0` 하나입니다. MCP가 필요하면 `mini-antemortem-cli[mcp]==0.12.0`을 설치하고 `mini-antemortem-cli-mcp`를 실행하세요. 별도 패키지인 omegaprompt의 객체로 변환할 때는 `mini-antemortem-cli[bridge]==0.12.0`을 설치합니다. 개발자는 저장소 최상위에서 스키마와 양방향 JSON 변환을 확인할 수 있습니다.

```bash
python -m pip install ".[dev,mcp,bridge]"
python -m pytest -m bridge tests/test_bridge_contracts.py
```

상위 패키지가 없으면 이 선택 검사만 건너뜁니다. 설치한 패키지를 불러오지 못하거나 계약이 달라지면 실패합니다.

## 근거와 문서

- 자동 생성한 명세 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims_kr.md)
- 검증 범위와 한계 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model_kr.md)
- 도구별 용도 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning_kr.md)
- 주장별 검증 근거 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger_kr.md)
- 실행 예제 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples_kr.md)
- [릴리스 점검표](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/release_checklist.md) · [변경 이력](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/CHANGELOG.md)

한국어 기준 문서는 [README.ko.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md)입니다. [README_KR.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README_KR.md)는 호환성을 위해 같은 내용으로 유지합니다.

Apache 2.0 · [라이선스](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/LICENSE) · [저작권 고지](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/NOTICE) · [포함된 외부 코드의 출처](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/src/mini_antemortem_cli/_vendor/NOTICE)
