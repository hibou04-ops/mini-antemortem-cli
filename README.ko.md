# mini-antemortem-cli

[![CI](https://github.com/hibou04-ops/mini-antemortem-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/hibou04-ops/mini-antemortem-cli/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mini-antemortem-cli.svg)](https://pypi.org/project/mini-antemortem-cli/)

[English](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.md) · [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md) · [English easy](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README.md) · [한국어 쉬운 설명](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/EASY_README_KR.md)

**모델 호출에 비용을 쓰기 전에 평가 설계부터 점검하세요.** 데이터셋, 평가 기준표, 프롬프트 후보를 읽어 평가 데이터 유출, 채점 편향, 표본 부족 등 11가지 위험을 검사하는 Python 도구입니다. 제공사와 모델 이름은 비교에만 씁니다. 검사에는 API 키나 인터넷 연결이 필요 없습니다.

예를 들어 고객 문의를 번역한 뒤 새 ID를 붙여 평가용으로 돌리면 ID만 비교해서는 원문과의 관계를 놓칩니다. **0.12.0**에서는 원문과 번역문에 같은 출처를 기록해 두면 둘이 학습용과 평가용으로 갈라졌을 때 이를 찾아냅니다. 평가 설계를 검토하거나 CI에서 설정 변경을 검사할 때 유용합니다. 답변 품질, 실제 서비스 동작, 새 데이터에 대한 일반화 성능은 별도로 측정해야 합니다.

[v0.12.0 릴리스 노트](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/releases/v0.12.0.md) · [대상 태그의 소스](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0) · [문제 제보](https://github.com/hibou04-ops/mini-antemortem-cli/issues)

<!-- QUICKSTART_DEMO_START -->
## 빠른 시작 · 데이터가 겹칠 때 차단되는지 확인하기

Python 3.11 이상 환경을 활성화하세요. 아래 첫 줄은 PyPI에서 해당 버전을 받을 수 있을 때 사용합니다. 로컬 소스로 확인하려면 저장소 최상위에서 첫 줄을 `python -m pip install .`로 바꾸세요.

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

첫 줄의 `[FAIL]`은 의도한 결과입니다. 설치된 데모는 합성 데이터 두 쌍으로 CLI를 실행한 뒤 JSON 판정과 종료 코드를 확인하고 위 세 줄을 출력합니다. 데모 자체가 0으로 끝나면 두 경우 모두 예상대로 동작한 것입니다. 설치 없이 도움말을 보는 `uvx mini-antemortem-cli --help`도 버전을 고정하려면 `uvx --from mini-antemortem-cli==0.12.0 mini-antemortem-cli --help`로 실행하세요. 설치나 uvx 실행 중에는 패키지를 내려받을 수 있습니다.
<!-- QUICKSTART_DEMO_END -->

## 0.12.0 · 평가 크기의 기준 정하기

평가용으로 두 행을 요청했는데 질문 하나와 그 복사본이 뽑힐 수 있습니다. 서로 다른 질문을 얼마나 다루는지가 중요하면 `size_unit="unique_text"`를 쓰세요. 행마다 처리 비용이 들면 기본값인 `size_unit="rows"`를 쓰고 결과의 행 수를 확인하세요. 두 방식 모두 요청한 크기를 초과할 수 있습니다.

패키지를 설치한 뒤 [v0.12.0 소스](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0) 최상위에서 `python examples/source_split.py`를 실행하세요. [예제 코드](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/examples/source_split.py)가 각 결과를 직접 검증합니다.

```text
rows: ['copy', 'q']
unique_text: 3 rows, ['again', 'link']
refused: No nonempty disjoint split is possible.
```

첫 분할에서는 원래 질문과 복사본만으로 두 행을 채웁니다. 두 번째 분할은 서로 다른 본문 두 개를 고릅니다. 그중 한 문장이 안내서와 복제 문서에 모두 있어 실제로는 세 행이 따라옵니다. 마지막에는 자주 묻는 질문과 안내서의 내용을 합쳐 카드 한 장을 만듭니다. 이 카드가 남은 두 묶음을 연결하므로, 어느 쪽도 비우지 않고 나눌 방법이 없어 `ValueError`가 발생합니다. 독립된 자료를 추가하거나 해당 카드가 꼭 필요한지 검토하세요.

### Python에서 평가용 데이터를 나누고 검사하기

패키지만 설치한 환경에서도 아래 코드를 실행할 수 있습니다. 검사에는 **모든 행**을 넘기세요. 대표 ID는 본문 수를 세거나 원래 행을 찾을 때 씁니다.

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

`GHOST low`는 이 분할 검사에서 겹친 근거를 찾지 못했다는 뜻입니다. 평가용 세 행 가운데 두 행은 정규화하면 같은 문장입니다. 표본 크기 검사는 실제 행 수를 세므로, 통계적으로 독립인 관측치가 몇 개인지는 이 결과로 알 수 없습니다.

### 원문 목록과 파생 계획의 입력 규칙

- `catalog`에는 문서를 하나 이상 넣습니다. 문서에는 고유한 출처 코드 `source_id`와 비어 있지 않은 `rows`만, 원문 행에는 `id`와 `input`만 둡니다. UTF-8 JSON으로 표현할 수 있는 기본형 문자열, 목록, 사전을 쓰세요. ID와 본문에는 공백 외 문자가 필요합니다. ID는 원문과 파생문 전체에서 고유해야 하며 정규화하지 않습니다.
- `plans`는 빈 목록이어도 됩니다. 각 계획에는 `child_id`, 순서가 있는 `parent_ids`, `separator`만 둡니다. 부모는 한 개 이상 필요하고 같은 부모를 두 번 지정할 수 없습니다. 뒤에 선언한 자식도 부모가 될 수 있습니다. 구분자는 `""`, `" "`, `"\n"`, `"\n\n"` 중 하나입니다. 없는 부모, 순환 참조, 중복 ID, 추가 필드는 거부합니다. 제목도 출처를 남겨야 한다면 원문 행으로 등록하세요.
- 자식은 부모들의 출처를 합쳐 중복을 없애고 정렬한 목록을 물려받습니다. 출처를 하나라도 공유하거나 정규화한 본문이 같으면 같은 묶음에 넣습니다. 복사본과 중간 결과도 포함합니다. 본문이 겹쳐 두 문서가 연결되더라도 각 행에 기록된 출처는 그대로 유지합니다.
- `test_size`는 1 이상, 선택한 단위의 총합 미만인 기본형 정수입니다. 묶음을 통째로 옮겨 만들 수 있는 크기 중 양쪽 모두 비어 있지 않은 경우만 비교합니다. 목표와의 절댓값 차이가 작을수록 우선하며, 차이가 같으면 작은 크기를 택합니다. 묶음별 최소 ID 순으로 살펴보고 같은 크기를 먼저 만든 조합을 유지합니다. 문서·행·계획의 나열 순서는 바꿔도 됩니다. 부모 순서를 바꾸면 본문이 달라질 수 있습니다.
- 공통 반환값은 ID순으로 정렬한 `train`과 `test`, 요청값 `target`, 절대 오차 `gap`, 묶음 수 `component_count`입니다. `unique_text`일 때만 `size_unit`, `train_representatives`, `test_representatives`가 추가됩니다. 본문마다 원문과 파생문을 통틀어 사전순으로 가장 앞선 ID를 골라 정렬합니다. 복사본이 대표일 수도 있으므로 정답과 라벨은 별도로 확인하세요.
- 원문과 파생문은 합계 10,000행, 직접 부모 참조는 20,000개까지 허용합니다. 중간 결과를 포함한 파생 본문은 총 1,000,000 유니코드 코드 포인트까지입니다. 중복 행도 한도에 포함합니다. 한도를 넘거나 나눌 수 없으면 부분 결과 없이 `ValueError`가 발생합니다. 긴 원문과 여러 세대에 걸쳐 누적된 출처 목록은 메모리를 많이 쓸 수 있습니다.

### 데이터를 만들 때부터 출처 남기기

파생문 하나에는 `source_batch.carry_sources(child, parents)`를 씁니다. 이미 만든 행과 `child_id`, `parent_ids` 관계가 있다면 `source_batch.carry_batch(roots, children, links)`로 일괄 처리하세요. 자식에 미리 적힌 출처가 실제 상속 목록과 다르면 거부합니다.

`source_generation.generate_batch(roots, plans, transform)`은 지정한 부모 행의 사본을 **신뢰할 수 있는 로컬 함수**에 전달합니다. 단순히 문장을 붙이는 작업이라면 `source_recipe.derive_text(roots, plans)`에서 두 관계 필드와 함께 `prefix`, `separator`, `suffix`를 문자열로 지정하세요. 여기에 별도 자료를 끼워 넣으면 그 출처를 추적할 수 없습니다. 누락된 출처를 찾아내거나 사용자가 제공한 함수의 부수 효과를 취소하는 기능은 없습니다.

## 평가용 분할의 입력 형식 지정하기

두 데이터셋에 같은 `--input-kind`를 적용합니다. Python에서는 `input_kind`를 지정하세요. 기본값 외의 형식을 고르면 분할 판정의 설명에 `split-v1`이 표시됩니다. 이 설정은 분할 검사에만 적용됩니다.

| 입력 형식 | 비교 방법과 용도 |
|---|---|
| `legacy` (기본값) | 기존 문장 비교 방식과 공백뿐인 입력의 처리 규칙을 유지합니다. |
| `text` | 유니코드 NFC 정규화 후 `" ".join(text.split())`을 적용합니다. 대소문자를 구별하며 공백만 있으면 검토가 필요합니다. |
| `fixed` / `tsv` | 공백, 탭, 빈 열을 보존하고 마지막 CRLF, LF, CR 중 하나만 제거합니다. 인용 처리가 필요 없는 한 행씩 넣고 폭이나 열 수는 미리 확인하세요. |
| `python-expr` | Python 표현식을 최대 256자까지 받아 실행하지 않고 구문 트리를 비교합니다. 입력 맨 앞의 공백과 탭, 표현식 앞뒤의 빈 줄은 허용합니다. 표현식이 둘째 줄 이후에 시작하면서 들여쓰기되어 있으면 검토가 필요합니다. 같은 Python 버전을 쓰세요. 문장이나 프로그램 전체를 비교하는 용도로는 맞지 않습니다. |

**여기서 같은 본문이란 정규화한 결과가 같다는 뜻입니다.** 일반 문장에서는 악센트를 표현하는 방식이나 줄바꿈과 공백의 차이가 편집 과정에서 생기기 쉽습니다. 이 차이를 무시하면 표기가 달라도 같은 문장으로 일관되게 묶을 수 있습니다. 하지만 `E\t\t42`와 `E\t42\t`는 빈 열의 위치가 다르고, `len('a  b')`와 `len('a b')`는 실행 결과가 다릅니다. 들여쓰기에 따라 코드의 실행 범위도 달라집니다. 이 비교 규칙은 그런 차이를 지웁니다.

**`rows`로 바꿔도 본문을 묶는 규칙은 같습니다.** 공백에 의미가 있다면 해당 형식을 이해하는 도구로 출처를 보존하며 먼저 나누고, 결과를 `tsv`, `fixed` 또는 `python-expr`로 검사하세요. 프로그램 전체는 언어별 도구를 쓰세요. 프롬프트에 넣는 예시와의 중복 검사는 항상 문장 정규화를 사용하므로 별도로 검토해야 합니다.

## CLI / Python / MCP

### 기존 분할 검사하기

저장소 최상위에서 Bash로 다음 명령을 실행합니다. [데모 데이터](https://github.com/hibou04-ops/mini-antemortem-cli/tree/v0.12.0/examples/demo_config)에는 출처 정보가 없습니다.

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

**예상 종료 코드는 1입니다.** JSON 요약은 `HOLD`이며 `REAL` 2건, `GHOST` 8건, `NEW` 0건, `UNRESOLVED` 1건입니다. 분할 판정에 `overlap_test_rows=0 incomplete_rows=20`이 표시됩니다. 출처 정보가 20행 모두 빠졌으므로 겹침이 0건이어도 출처가 분리됐다고 판단할 수 없습니다. 평가용 데이터가 8행뿐이라 표본 부족 경고도 나옵니다. 출처 정보만 채워서는 이 검사 기준을 통과하지 못합니다.

### 입력·정책 계약

- `--train`과 선택 항목인 `--test`는 UTF-8 JSONL 파일입니다. 제출한 파일마다 한 행 이상 필요합니다. 행에는 비어 있지 않은 문자열 `id`와 `input`을 넣습니다. `reference`는 문자열 또는 null, `metadata`는 객체이며 둘 다 생략할 수 있습니다. 각 파일 안에서 ID를 중복 사용할 수 없습니다. 출처 검사나 기본값 외 형식을 쓰면 중첩 객체까지 살펴 중복 JSON 키와 유한하지 않은 숫자(`NaN`, `Infinity`, `1e999`처럼 표현 범위를 넘는 값)를 거부합니다. JSON 문자열 밖에는 일반 공백, 탭, 줄바꿈만 쓸 수 있으며 다른 제어 문자나 특수 공백이 있으면 거부합니다. 평가 기준, 프롬프트 후보, 정책 파일에도 똑같이 적용합니다. Python에서 파일을 읽을 때는 `Dataset.from_jsonl(path, reject_duplicate_keys=True)`로 같은 검사를 적용하세요. `TrapPolicy.from_json_file`에도 같은 옵션이 있습니다.
- `--rubric`에는 `{"dimensions":[{"name":"명료성","description":"이해하기 쉬움","weight":1}]}` 같은 JSON을 지정합니다. 항목 이름은 고유해야 하며 가중치는 0 이상, 합계는 양수여야 합니다. 선택 항목인 `hard_gates`에는 `name`, `description`, `evaluator`(`judge`, `rule`, `post`)를 씁니다.
- `--variants`에는 `{"system_prompts":["쉽게 설명하세요","요약하세요"],"few_shot_examples":[]}`처럼 프롬프트 후보를 넣습니다. 빈 문장은 허용하지 않습니다. 예시는 문자열 `input`과 `output` 쌍입니다. `--selected-few-shot-indices`를 생략하면 전체 후보에서 입력이 노출될 가능성을 살핍니다. 실제 사용한 예시만 검사하려면 0부터 시작하는 번호를 적고, 사용한 예시가 없다면 옵션만 적습니다. 출력 라벨이 같다는 이유만으로 입력이 노출됐다고 판정하지 않습니다.
- 두 제공사 이름은 필수이고 모델명은 선택입니다. 채점 출력 예산은 기본 `small`입니다. `--policy`에는 `TrapPolicy`에 맞는 JSON 객체를 지정합니다. 기본값은 평가용·전체 표본 기준 10행과 20행, 유사도 Jaccard 0.70, 길이가 비슷할 때 적용하는 유사도 하한 0.30, 가중치 집중도 0.70, 소형 예산 기준 5개 평가 축입니다. 평가 데이터 누락 검사와 예시 중복 검사는 기본으로 켜집니다. 형식이 잘못됐거나 지나치게 깊이 중첩된 JSON, 알 수 없는 키, 잘못된 타입과 범위 밖의 값은 설정 오류입니다.

출처를 적은 한 행의 예입니다.

```json
{"id":"edit-1","input":"택배가 어디쯤 왔나요?","metadata":{"source_groups":["ticket/42","faq/2"],"input_kind":"text"}}
```

`source_groups`에는 `[A-Za-z0-9][A-Za-z0-9._/-]{0,127}`에 전체가 일치하는 코드를 하나 이상 넣으세요. 대소문자를 구분하고 경로처럼 해석하지 않습니다. 같은 자료에서 파생한 행마다 같은 출처 코드를 남겨야 합니다. 행마다 새 코드를 발급하면 관련 자료가 흩어진 사실을 놓칠 수 있습니다.

### 판정과 종료 코드 읽기

`--validation-mode`의 기본값은 `auto`입니다. `auto` 또는 `disjoint`에서 `--require-source-disjoint`를 추가하면 출처도 검사합니다. `source-v1` 설명은 여러 출처가 겹쳐도 평가 행 하나를 한 번만 세고, 출처가 불완전한 행은 양쪽에서 셉니다. 위치는 데이터셋에서 1부터 시작하며 범주별로 최대 다섯 개만 보여 줍니다. 분할 판정의 ID는 가리지만 다른 판정이나 파일 오류에는 식별 정보가 포함될 수 있습니다.

| 확인한 근거 | 판정 | 다음 조치 |
|---|---|---|
| 공통 ID, 같은 입력 또는 공유한 출처 | `REAL/blocker` | 관련 행을 한쪽으로 모으세요. 목록의 일부가 잘못됐어도 유효한 공통 출처는 차단 근거입니다. |
| 출처 누락·오류, 출처 검사 중 한쪽 데이터 부재, 명시한 형식과 `metadata.input_kind`의 충돌 등으로 비교 불가 | 직접적인 차단 근거가 없으면 `UNRESOLVED/high` | 출처나 형식을 확인하고 다시 검사하세요. |
| 출처가 모두 기재됐고 출처·ID·입력의 일치가 없음 | `GHOST/low` | 출처가 실제로 맞는지와 나머지 판정을 확인하세요. |
| `paired`를 지정했고 고유 ID 집합, 입력, 정답이 일치함 | `UNRESOLVED/medium` | 같은 사례를 다시 잰 결과로 해석하세요. 명시한 형식에서는 정답이 정확히 같아야 합니다. ID가 일부만 겹치거나 짝이 맞지 않으면 차단합니다. |

`paired`와 출처 분리 검사를 함께 요청하면 Python은 `ValueError`, CLI는 종료 코드 2를 반환합니다. 파일 형식이 잘못됐거나 지나치게 깊이 중첩된 경우, 명시적 검사에서 서로 다른 분할 방식을 중복 지정한 경우, 출처 검사에서 잘못된 차단 조건을 설정한 경우도 2입니다. 파일 로더는 한쪽 안에서 중복된 ID를 거부합니다. 메모리에서 데이터셋 객체를 직접 만들었다면 중간 심각도의 경고가 나올 수 있습니다. 출처 검사를 켜면 메모리에서 만든 빈 평가용 데이터셋은 데이터가 없는 것으로 봅니다.

JSON의 `findings`에는 규칙에 걸린 `REAL`, 해당 위험을 찾지 못한 `GHOST`, 추가로 살필 신호인 `NEW`, 근거가 부족한 `UNRESOLVED`가 있습니다. `counts`는 각 판정의 개수이고 `highest_severity`는 가장 높은 심각도입니다. `status`는 `BLOCK`(`REAL` 또는 `UNRESOLVED` 중 차단급), `HOLD`(높은 심각도의 `REAL`), `NEEDS_MORE_EVIDENCE`(남은 `UNRESOLVED`), `ADVISORY`(그 밖의 `REAL`), `PASS` 순으로 결정합니다.

**종료 코드 0은 보고를 마쳤거나 지정한 차단 조건에 걸리지 않았다는 뜻입니다.** `--fail-on-severity high`를 주면 기본 라벨 `REAL,UNRESOLVED` 중 `high` 또는 `blocker`가 있을 때 1로 끝납니다. `--fail-on-label`은 심각도 조건과 함께 쓸 때만 적용합니다. `blocker`만 차단하면 출처가 빠진 경우를 놓칩니다. 2는 설정 오류로 구분하세요. [종료 코드 안내](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/cli_exit_codes.md)

## 검사 항목 목록

`mini-antemortem-cli list-traps --json` 또는 `analytical_traps()`로 목록을 볼 수 있습니다. [검사 코드](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/src/mini_antemortem_cli/traps.py)에서 아래 순서대로 `OMG001`부터 `OMG011`까지 대응합니다. `get_canonical_trap_code()`에 없는 이름을 주면 `KeyError`가 발생합니다.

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

## 기존 설정에서 전환하기와 선택 연동

저장소는 `hibou04-ops/mini-antemortem-cli`, 배포 패키지와 CLI는 `mini-antemortem-cli`, Python 모듈은 `mini_antemortem_cli`입니다. 필수 의존성은 `pydantic>=2.6.0` 하나입니다. 기존 호출은 `legacy`, `auto`, 출처 검사 끄기라는 기본값으로 계속 실행할 수 있습니다. 전환하려면 수집 시점에 출처를 기록하고 차단 조건 없이 먼저 검사하세요. 보류된 행을 정리한 뒤 CI 기준을 적용하세요. 기존 판정 필드와 검사 ID는 그대로입니다.

- **MCP** · `python -m pip install "mini-antemortem-cli[mcp]==0.12.0"`로 설치하고 `mini-antemortem-cli-mcp`를 실행하세요. 지원 SDK는 `>=1.0.0,<2.0.0`입니다. 제공 도구는 `analytical_preflight`와 `list_traps`입니다. 파일 경로는 `MINI_ANTEMORTEM_WORKSPACE_ROOT` 또는 현재 디렉터리 안으로 제한됩니다. 평가 기준과 후보를 객체로 직접 넘기면 해당 파일을 읽지 않습니다. 새 출처·형식 검사는 Python이나 CLI에서, 원문 목록 분할은 Python에서 사용하세요.
- **Bridge** · `python -m pip install "mini-antemortem-cli[bridge]==0.12.0"`로 `omegaprompt>=1.1.0`을 연동합니다. 로컬 `AnalyticalFinding` 객체를 `mini_antemortem_cli.bridge.to_omegaprompt_findings(findings)`로 변환한 뒤 상위 패키지의 `PreflightReport`에 넣으세요. 설치된 모델의 규칙으로 JSON 필드를 검증합니다.

## 로컬 검증

새 환경에서 저장소 최상위로 이동해 실행하세요. CI는 Ubuntu와 Windows의 Python 3.11, 3.12 조합으로 설정돼 있습니다. 재현할 때는 Python과 의존성 버전, 원본 데이터, 부모 순서, 선택한 예시 번호, 정책을 고정하세요. 로컬 검사는 CPU와 메모리를 사용합니다. 서로 다른 프롬프트가 많으면 쌍별 비교 비용이 커질 수 있습니다. 검사 통과로 외부 데이터에서의 정확도, 속도 향상, 범주별 균형, 시간 순서나 통계적 독립성을 입증할 수는 없습니다.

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

### 선택 항목인 bridge의 계약 검증

```bash
python -m pip install ".[dev,mcp,bridge]"
python -m pytest -m bridge tests/test_bridge_contracts.py
```

스키마, 열거형 값, 양방향 JSON 변환과 검증 오류를 비교합니다. 상위 패키지가 없을 때만 이 선택 검사를 건너뜁니다. 설치된 패키지를 불러오지 못하거나 계약이 달라지면 실패합니다. PyPI 배포는 기존 태그를 `release_tag`로 지정해 수동으로 실행해야 합니다. CI나 태그 푸시만으로는 배포되지 않습니다.

## 근거와 문서

- 자동 생성한 명세 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/generated/claims_kr.md)
- 검증 범위와 한계 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/trust_model_kr.md)
- 도구별 용도 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/toolkit_positioning_kr.md)
- 주장별 검증 근거 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/claim_ledger_kr.md)
- 실행 예제 · [영어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples.md) / [한국어](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/examples_kr.md)
- [릴리스 점검표](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/docs/release_checklist.md) · [변경 이력](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/CHANGELOG.md)

한국어 기준 문서는 [README.ko.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README.ko.md)입니다. [README_KR.md](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/README_KR.md)는 호환성을 위해 같은 내용으로 유지합니다.

Apache 2.0 · [라이선스](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/LICENSE) · [저작권 고지](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/NOTICE) · [포함된 외부 코드의 출처](https://github.com/hibou04-ops/mini-antemortem-cli/blob/v0.12.0/src/mini_antemortem_cli/_vendor/NOTICE)
