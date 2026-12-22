# Examples

## 출처별로 평가 데이터 나누기

패키지 설치 후 소스 최상위에서 `python examples/source_split.py`를 실행하세요.
[예제 코드](../examples/source_split.py)는 두 가지 크기 단위로 분할한 결과를 비교하고,
마지막 두 묶음까지 연결하면 분할이 거부되는지 확인합니다.
[0.12.0 안내](releases/v0.12.0.md)에서는 문장을 고친 뒤 기존 분할을 검사하는 방법도 볼 수 있습니다.

## Deterministic Demo Replay

```bash
python examples/demo_replay.py
```

Replay가 사용하는 fixture:

- `examples/demo_config/train.jsonl`
- `examples/demo_config/test.jsonl`
- `examples/demo_config/rubric.json`
- `examples/demo_config/variants.json`
- `examples/_demo_output.txt`

Script는 package CLI entrypoint를 통해 `mini-antemortem-cli check`를 text mode와 JSON mode로 실행합니다. Output은 deterministic이며 committed fixture와 비교됩니다.

## Direct CLI

```bash
mini-antemortem-cli check \
  --target-provider openai \
  --target-model gpt-4o \
  --judge-provider openai \
  --judge-model gpt-4o \
  --train examples/demo_config/train.jsonl \
  --test examples/demo_config/test.jsonl \
  --rubric examples/demo_config/rubric.json \
  --variants examples/demo_config/variants.json \
  --judge-output-budget small \
  --json
```

Expected behavior: 최소 하나의 `REAL` finding과 최소 하나의 `GHOST` finding이 나옵니다. API key와 network access는 사용하지 않습니다.

