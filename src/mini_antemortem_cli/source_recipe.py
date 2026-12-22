# SPDX-License-Identifier: Apache-2.0
"""Local, literal text edits with inherited source groups."""

from mini_antemortem_cli import source_generation


_LITERALS = ("separator", "prefix", "suffix")
_PLAN_KEYS = frozenset({"child_id", "parent_ids", *_LITERALS})
_MAX_CODEPOINTS = 1_000_000


def _prepare_edits(roots, plans):
    if type(plans) is not list or not plans:
        raise ValueError("Expected a nonempty plan list.")
    # Validate even unused literals, such as a single parent's separator.
    source_generation._validate_json(plans)
    links = []
    for plan in plans:
        if type(plan) is not dict or plan.keys() != _PLAN_KEYS:
            raise ValueError("Expected exactly the five text recipe fields.")
        if any(type(plan[field]) is not str for field in _LITERALS):
            raise ValueError("Expected literal strings for all edits.")
        links.append({"child_id": plan["child_id"], "parent_ids": plan["parent_ids"]})

    # Reuse the generator's graph validation and order for a length-only pass.
    try:
        rows, graph, order = source_generation._prepare(roots, links)
    except RecursionError:
        raise ValueError("Unsupported root nesting.") from None
    edits = {plan["child_id"]: plan for plan in plans}
    lengths = {key: len(row["input"]) for key, row in rows.items()}
    total = 0
    for key in order:
        if key not in graph:
            continue
        parents = graph[key]
        edit = edits[key]
        lengths[key] = (
            len(edit["prefix"])
            + sum(lengths[parent] for parent in parents)
            + (len(parents) - 1) * len(edit["separator"])
            + len(edit["suffix"])
        )
        total += lengths[key]
        if total > _MAX_CODEPOINTS:
            raise ValueError("Derived inputs exceed 1,000,000 Unicode code points.")
    return links, edits


def _render(edit, parents):
    body = edit["separator"].join(parent["input"] for parent in parents)
    return edit["prefix"] + body + edit["suffix"]


def derive_text(roots: list[dict], plans: list[dict]) -> list[dict]:
    """선언한 부모의 입력에 리터럴 문자열만 붙이고 출처를 상속한다.

    >>> from mini_antemortem_cli.source_recipe import derive_text
    >>> roots = [{"id": "q", "input": "Why?", "metadata": {"source_groups": ["faq/2"]}}]
    >>> plans = [{"child_id": "card", "parent_ids": ["q"],
    ...           "separator": "", "prefix": "[", "suffix": "]"}]
    >>> derive_text(roots, plans)
    [{'input': '[Why?]', 'id': 'card', 'metadata': {'source_groups': ['faq/2']}}]

    roots와 plans는 비어 있지 않은 내장 list다. 모든 데이터는 UTF-8 JSON으로
    표현할 수 있어야 하며 숫자는 유한해야 한다. 사용하지 않는 루트도
    generate_batch의 DatasetItem 검증을 통과하는 dict여야 한다. 루트의 id와
    input은 각각 공백 외 문자를 포함하는 문자열이어야 한다. 모든 루트에
    비어 있지 않은 목록 metadata.source_groups가 필요하며 각 그룹 코드 전체가
    정규식 [A-Za-z0-9][A-Za-z0-9._/-]{0,127}에 일치해야 한다.

    각 계획은 예시의 다섯 필드만 가진 내장 dict다. child_id는 공백 외 문자를
    포함하는 문자열이며 모든 루트와 자식의 ID는 고유해야 한다. parent_ids는
    부모 ID를 순서대로 담은 비어 있지 않은 내장 list다. 같은 계획에서 한
    부모를 두 번 선택할 수 없다. 뒤에 나오는 자식을 참조하거나 여러 단계로
    편집할 수 있다. separator, prefix, suffix는 빈 문자열을 포함한 내장 str만
    허용한다. 부모의 input을 지정한 순서대로 나열한 inputs를 사용해
    prefix + separator.join(inputs) + suffix 식으로 본문을 만든다. 템플릿
    해석, 코드 실행, 사용자 콜백, 파일 및 네트워크 접근은 없다.

    원본을 변경하지 않고 계획 순서대로 id, input, metadata만 반환한다.
    metadata에는 부모들의 source_groups를 정렬하고 중복을 제거한 목록만
    담는다. 중간 결과를 포함한 모든 파생 input의 Python len 합계는
    1,000,000 Unicode 코드 포인트까지 허용한다. 루트 자체는 합산하지 않는다.
    문자열 생성 전에 전체 길이를 검사한다. 형식 오류, 알 수 없는 ID, 순환,
    공백뿐인 입력, 한도 초과 등은 부분 결과 없이 ValueError를 발생시킨다.

    일반적인 크기의 비순환 JSON 객체를 가정한다. 매우 큰 메타데이터, 그래프,
    입력의 메모리 사용량과 처리 시간은 보장하지 않는다. 이 API는 선택한 본문의
    임의 대체를 막는다. 출처를 추론하거나 출처 표시의 진위를 확인하지 않는다.
    루트의 출처 표시, 의도한 ID 선택, 구분자와 접두·접미사의 출처는 호출자의
    책임이다.
    """
    links, edits = _prepare_edits(roots, plans)

    def transform(child_id, parents):
        return {"input": _render(edits[child_id], parents)}

    return source_generation.generate_batch(roots, links, transform)
