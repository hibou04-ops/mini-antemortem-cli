# SPDX-License-Identifier: Apache-2.0
"""원문과 모든 파생문을 함께 보존하는 선택적 텍스트 홀드아웃 분할."""

from collections import Counter

from mini_antemortem_cli import source_recipe, traps


_MAX_ROWS = 10_000
_MAX_REFERENCES = 20_000


def _check_fields(obj, fields: set[str]) -> None:
    # Check key types before any lookup or comparison could invoke user code.
    if (
        type(obj) is not dict
        or len(obj) != len(fields)
        or any(type(key) is not str for key in obj)
        or obj.keys() != fields
    ):
        raise ValueError("Invalid catalog or plan fields.")


def _text(value) -> str:
    if type(value) is not str or not value or value.isspace():
        raise ValueError("Expected a nonblank string.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Expected UTF-8 text.") from None
    return value


def _root_rows(catalog: list[dict], child_count: int) -> list[dict]:
    roots = []
    sources = set()
    ids = set()
    for document in catalog:
        _check_fields(document, {"source_id", "rows"})
        source = document["source_id"]
        if (
            type(source) is not str
            or not traps._SOURCE_GROUP.fullmatch(source)
            or source in sources
        ):
            raise ValueError("Invalid or duplicate document source.")
        sources.add(source)
        rows = document["rows"]
        if type(rows) is not list or not rows:
            raise ValueError("Expected a nonempty document row list.")
        if len(roots) + len(rows) + child_count > _MAX_ROWS:
            raise ValueError("Too many catalog and derived rows.")
        for row in rows:
            _check_fields(row, {"id", "input"})
            key = _text(row["id"])
            if key in ids:
                raise ValueError("Duplicate root ID.")
            ids.add(key)
            roots.append(
                {
                    "id": key,
                    "input": _text(row["input"]),
                    "metadata": {"source_groups": [source]},
                }
            )
    return roots


def _recipes(plans: list[dict]) -> list[dict]:
    recipes = []
    references = 0
    for plan in plans:
        _check_fields(plan, {"child_id", "parent_ids", "separator"})
        parents = plan["parent_ids"]
        if type(parents) is not list or not parents:
            raise ValueError("Expected a nonempty parent list.")
        references += len(parents)
        if references > _MAX_REFERENCES:
            raise ValueError("Too many parent references.")
        separator = plan["separator"]
        if type(separator) is not str or separator not in ("", " ", "\n", "\n\n"):
            raise ValueError("Invalid separator.")
        # Leave graph checks, length accounting and provenance to derive_text.
        if type(plan["child_id"]) is not str or any(
            type(p) is not str for p in parents
        ):
            raise ValueError("Expected string IDs.")
        recipes.append({**plan, "prefix": "", "suffix": ""})
    return recipes


def _component_labels(
    rows: list[dict], *, representatives: list[int] | None = None
) -> list[int]:
    """Union every occurrence and optionally collect first indices by text."""
    parent = list(range(len(rows)))
    size = [1] * len(rows)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a == b:
            return
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    by_source = {}
    by_text = {}
    for i, row in enumerate(rows):
        for group in row["metadata"]["source_groups"]:
            union(i, by_source.setdefault(group, i))
        key = traps._split_key(row["input"], "text")
        union(i, by_text.setdefault(key, i))
    if representatives is not None:
        # Rows arrive in ID order. The first index of each text is its minimum ID.
        representatives.extend(by_text.values())
    return [find(i) for i in range(len(rows))]


def _test_components(sizes: Counter[int], target: int) -> set[int]:
    """Bit s denotes a reachable size. Store just its first witness."""
    total = sizes.total()
    witness = [-1] * (total + 1)
    reachable = 1  # Empty subset.
    for component, weight in sizes.items():
        shifted = reachable << weight
        new = shifted & ~reachable
        reachable |= shifted
        # Each new sum comes from an earlier prefix. Never overwrite a witness,
        # so walking backwards cannot select the same component twice.
        while new:
            bit = new & -new
            witness[bit.bit_length() - 1] = component
            new ^= bit
        if witness[target] != -1:
            break

    remaining = min(
        (s for s in range(1, total) if witness[s] != -1),
        key=lambda s: (abs(s - target), s),
    )
    selected = set()
    while remaining:
        component = witness[remaining]
        selected.add(component)
        remaining -= sizes[component]
    return selected


def split_catalog(
    catalog: list[dict], plans: list[dict], *, test_size: int, size_unit: str = "rows"
) -> dict:
    """원문과 파생문을 빠짐없이 학습용과 평가용으로 나눈다.

    >>> from mini_antemortem_cli.catalog_split import split_catalog
    >>> catalog = [
    ...     {"source_id": "doc/1", "rows": [
    ...         {"id": "title", "input": "환불"}, {"id": "body", "input": "절차"}]},
    ...     {"source_id": "doc/2", "rows": [{"id": "other", "input": "배송"}]},
    ... ]
    >>> plans = [
    ...     {"child_id": "card", "parent_ids": ["title", "body"], "separator": " "}
    ... ]
    >>> result = split_catalog(catalog, plans, test_size=2)
    >>> [row["id"] for row in result["test"]], result["gap"]
    (['other'], 1)

    예시의 필드만 가진 UTF-8 JSON 내장 list, dict, str을 사용한다. 문서와
    문서별 행 목록은 비어 있을 수 없다. 문서마다 고유한 source_id는
    [A-Za-z0-9][A-Za-z0-9._/-]{0,127} 전체 일치가 필요하다. 모든 행 ID는
    원문과 파생문을 통틀어 고유하며 정규화하지 않는다. ID와 본문에는
    공백 외 문자가 필요하다. plans는 빈 목록이어도 된다. 각 계획은 서로
    다른 부모를 하나 이상 지정한 순서로 이어 붙인다. 구분자는 빈 문자열,
    ASCII 공백 하나, LF 하나 또는 둘이다. 제목도 원문 행으로 등록한다.
    뒤에 선언한 자식이나 여러 세대의 파생문도 부모가 될 수 있다.

    같은 출처를 물려받거나 본문을 NFC로 정규화한 뒤 str.split()으로
    나누고 공백 하나로 이은 결과가 같은 행을 전이적으로 묶는다.
    대소문자는 구별한다. component_count는 전체 묶음
    수다. 양쪽에 최소 한 행을 남기면서 test 크기와 target(요청한 test_size)
    사이의 절댓값 차이인 gap을 최소화한다. 동률이면 작은 크기를 택한다.
    train과 test는 각각 ID순이며 Dataset.from_items에 바로 전달할 수 있다.

    size_unit은 내장 str "rows"(기본값) 또는 "unique_text"다. 기본값은
    실제 행 수를 센다. "unique_text"는 정규화 후 서로 다른 본문 수로
    목표와 오차를 계산한다. 중복 행도 출처를 연결하므로 모두 보존한다.
    예를 들어 본문 18개를 선택하면 실제 평가 행은 26개 이상일 수 있다.

    "unique_text"일 때만 size_unit, train_representatives, test_representatives를
    추가한다. 각 목록은 해당 쪽에서 본문마다 원문과 파생문을 통틀어
    사전순으로 가장 작은 ID를 골라 정렬한 것이다. ID로 대표 행을 조회한다.

    >>> copies = [{"child_id": "copy", "parent_ids": ["other"], "separator": ""}]
    >>> split_catalog(catalog, copies, test_size=1)["gap"]
    1
    >>> result = split_catalog(catalog, copies, test_size=1, size_unit="unique_text")
    >>> by_id = {row["id"]: row for row in result["test"]}
    >>> view = [by_id[key] for key in result["test_representatives"]]
    >>> len(result["test"]), [row["id"] for row in view], result["gap"]
    (2, ['copy'], 0)

    대표 ID는 집계용이다. 이 API는 참조 데이터를 받지 않는다. 대표 행을
    신뢰할 수 있는 대체물로 간주하거나 답변, 참조 자료, 메타데이터, 라벨이
    같다고 가정하면 안 된다. 두 단위 모두 들여쓰기, 문자열 안의 연속 공백,
    TSV의 빈 열을 구별하지 못한다. 이런 데이터는 형식에 맞게 따로 나눈 뒤
    analytical_preflight에서 적절한 input_kind로 검사한다.

    원문과 파생문 합계 10,000행, 직접 부모 참조 20,000개, 중간 결과를 포함한
    파생 본문 합계 1,000,000 코드 포인트까지 허용한다. test_size는 1 이상
    선택한 단위의 전체 크기 미만인 내장 int다. 잘못된 입력, 순환, 한도 초과 또는 분할
    불가 시 ValueError를 발생시킨다. 입력은 변경하지 않는다.

    문서의 출처 표시는 호출자를 신뢰한다. 이 분할은 통계적 독립성, 계층별
    비율, 시간 순서나 일반화 성능을 보장하지 않는다. 일반적인 메모리 내
    데이터를 가정하며 큰 본문이나 출처가 많이 누적되는 그래프의 메모리
    사용량에는 고정 상한이 없다.
    """
    if type(catalog) is not list or not catalog or type(plans) is not list:
        raise ValueError("Expected a nonempty catalog and a plan list.")
    if type(size_unit) is not str or size_unit not in ("rows", "unique_text"):
        raise ValueError("Invalid size unit.")
    if type(test_size) is not int or not 1 <= test_size < _MAX_ROWS:
        raise ValueError("Invalid test size.")
    # Every document contributes at least one root.
    if len(catalog) + len(plans) > _MAX_ROWS:
        raise ValueError("Too many catalog and derived rows.")
    roots = _root_rows(catalog, len(plans))
    if test_size >= len(roots) + len(plans):
        raise ValueError("Invalid test size.")
    children = source_recipe.derive_text(roots, _recipes(plans)) if plans else []

    # First occurrence in ID order also fixes the component order for the DP.
    rows = sorted(roots + children, key=lambda row: row["id"])
    representatives = [] if size_unit == "unique_text" else None
    labels = _component_labels(rows, representatives=representatives)
    if representatives is None:
        sizes = Counter(labels)
    else:
        if test_size >= len(representatives):
            raise ValueError("Invalid test size.")
        # All occurrences of a text have the same final component label.
        sizes = Counter(labels[i] for i in representatives)
    if len(sizes) < 2:
        raise ValueError("No nonempty disjoint split is possible.")
    selected = _test_components(sizes, test_size)
    train, test = [], []
    for row, component in zip(rows, labels, strict=True):
        (test if component in selected else train).append(row)
    result = {
        "train": train,
        "test": test,
        "target": test_size,
        "gap": abs(sum(sizes[c] for c in selected) - test_size),
        "component_count": len(sizes),
    }
    if representatives is not None:
        train_reps, test_reps = [], []
        for i in representatives:
            (test_reps if labels[i] in selected else train_reps).append(rows[i]["id"])
        result.update(
            size_unit=size_unit,
            train_representatives=train_reps,
            test_representatives=test_reps,
        )
    return result
