# SPDX-License-Identifier: Apache-2.0
"""Check both budgets against legal partitions of physical rows."""

from itertools import combinations

import pytest

from mini_antemortem_cli.catalog_split import split_catalog


@pytest.mark.parametrize("unit", ["rows", "unique_text"])
def test_closest_legal_size_with_a_generated_duplicate_and_a_second_generation(unit):
    catalog = [
        {"source_id": "a", "rows": [{"id": "q", "input": "Café"}]},
        {"source_id": "b", "rows": [{"id": "r", "input": "menu"}]},
        {"source_id": "c", "rows": [
            {"id": "s", "input": " Cafe\u0301\u00a0menu "},
            {"id": "t", "input": "dessert"},
        ]},
        {"source_id": "d", "rows": [
            {"id": "u", "input": "tea"}, {"id": "v", "input": " tea"},
        ]},
        {"source_id": "e", "rows": [
            {"id": "w", "input": "water"}, {"id": "x", "input": "juice"},
        ]},
    ]
    plans = [
        {"child_id": "0", "parent_ids": ["join"], "separator": ""},
        {"child_id": "join", "parent_ids": ["q", "r"], "separator": "\n"},
    ]
    # Independent constraints: each document stays intact, as do each
    # parent-child edge and each known class of equivalent text.
    together = [{"s", "t"}, {"u", "v"}, {"w", "x"}, {"join", "q", "r"}, {"0", "join"}]
    classes = [{"0", "join", "s"}, {"u", "v"}, *({k} for k in "qrtwx")]
    ids = set.union(*classes)

    def reps(side):
        return sorted(min(group) for group in classes if group & side)

    def weight(side):
        return len(side) if unit == "rows" else len(reps(side))

    legal = [
        side for n in range(1, len(ids)) for side in map(set, combinations(ids, n))
        if all(not group & side or group <= side for group in together + classes)
    ]
    for target in range(1, weight(ids)):
        options = {"test_size": target, "size_unit": unit}
        result = split_catalog(catalog, plans, **options)
        reverse = [d | {"rows": d["rows"][::-1]} for d in catalog[::-1]]
        assert result == split_catalog(reverse, plans[::-1], **options)
        test = {row["id"] for row in result["test"]}
        assert test in legal
        assert result["component_count"] == 3
        assert (result["gap"], weight(test)) == min(
            (abs(weight(side) - target), weight(side)) for side in legal
        )
        for name, side in (("test", test), ("train", ids - test)):
            assert [r["id"] for r in result[name]] == sorted(side)
            if unit == "unique_text":
                assert result[name + "_representatives"] == reps(side)
        rows = {r["id"]: r for r in result["train"] + result["test"]}
        assert rows["0"]["metadata"]["source_groups"] == ["a", "b"]
        assert rows["s"]["metadata"]["source_groups"] == ["c"]


@pytest.mark.parametrize("left,right", [
    ("E\t\t42", "E\t42\t"),
    ("len('a  b')", "len('a b')"),
])
def test_text_equivalence_can_join_semantically_distinct_records(left, right):
    catalog = [
        {"source_id": k, "rows": [{"id": k, "input": v}]}
        for k, v in (("a", left), ("b", right), ("c", "other"))
    ]
    result = split_catalog(catalog, [], test_size=1, size_unit="unique_text")
    assert result["test_representatives"] == ["a"]
    assert [r["input"] for r in result["test"]] == [left, right]
    assert result["component_count"] == 2
