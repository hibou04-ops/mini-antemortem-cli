# SPDX-License-Identifier: Apache-2.0
"""원문과 파생문의 홀드아웃 분할을 오프라인으로 검증한다."""

from copy import deepcopy
from itertools import combinations
from unittest.mock import patch

import pytest

from mini_antemortem_cli import analytical_preflight, source_generation, source_recipe
from mini_antemortem_cli._vendor.contracts import PreflightSeverity
from mini_antemortem_cli._vendor.dataset import Dataset
from mini_antemortem_cli._vendor.judge import Dimension, JudgeRubric
from mini_antemortem_cli._vendor.params import PromptVariants
from mini_antemortem_cli.catalog_split import split_catalog


def doc(source, *pairs):
    return {
        "source_id": source,
        "rows": [{"id": key, "input": text} for key, text in pairs],
    }


def plan(child, *parents, separator=""):
    return {"child_id": child, "parent_ids": list(parents), "separator": separator}


def item(key, text, *groups):
    return {"id": key, "input": text, "metadata": {"source_groups": list(groups)}}


def ids(rows):
    return [row["id"] for row in rows]


def test_forward_recipes_preserve_order_all_rows_and_only_inherited_sources():
    catalog = [
        doc("z/2", ("z", " 답 "), ("title", "제목")),
        doc("unused", ("U", "독립 문서")),
        doc("A-1", ("a", "질문")),
    ]
    plans = [
        plan("final", "title", "draft", "z", separator="\n\n"),
        plan("draft", "z", "a", separator="\n"),
    ]
    original = deepcopy((catalog, plans))
    with patch.object(
        source_recipe, "derive_text", wraps=source_recipe.derive_text
    ) as derive:
        result = split_catalog(catalog, plans, test_size=5)
        derive.assert_called_once()
        roots, translated = derive.call_args.args
        assert sorted(ids(roots)) == ["U", "a", "title", "z"]
        assert translated == [p | {"prefix": "", "suffix": ""} for p in plans]
    assert type(result) is dict
    assert result == {
        "train": [item("U", "독립 문서", "unused")],
        "test": [
            item("a", "질문", "A-1"),
            item("draft", " 답 \n질문", "A-1", "z/2"),
            item("final", "제목\n\n 답 \n질문\n\n 답 ", "A-1", "z/2"),
            item("title", "제목", "z/2"),
            item("z", " 답 ", "z/2"),
        ],
        "target": 5,
        "gap": 0,
        "component_count": 2,
    }
    for name in ("target", "gap", "component_count"):
        assert type(result[name]) is int
    for side in ("train", "test"):
        assert type(result[side]) is list
        assert all(type(row) is dict for row in result[side])
    result["test"][1]["metadata"]["source_groups"].clear()
    result["test"][-1]["input"] = "changed"
    assert result["test"][2]["metadata"]["source_groups"] == ["A-1", "z/2"]
    assert (catalog, plans) == original


def test_normalized_root_and_derived_matches_join_sources_transitively():
    catalog = [
        doc("A", ("a", "e\u0301\tBook\r\n"), ("s", "sibling")),
        doc("B", ("b", " é\u2003 Book"), ("p", "First")),
        doc("C", ("q", "Last")),
        doc("D", ("d", " First\nLast "), ("t", "other sibling")),
        doc("d", ("case", "first Last")),
    ]
    result = split_catalog(catalog, [plan("j", "p", "q", separator=" ")], test_size=2)
    assert result["component_count"] == 2
    assert result["test"] == [item("case", "first Last", "d")]
    assert ids(result["train"]) == ["a", "b", "d", "j", "p", "q", "s", "t"]
    assert item("j", "First Last", "B", "C") in result["train"]
    assert item("a", "e\u0301\tBook\r\n", "A") in result["train"]
    assert result["gap"] == 1


@pytest.mark.parametrize(
    "catalog,plans",
    [
        ([doc("A", ("a", "one"), ("b", "two"))], []),
        ([doc("A", ("a", "é")), doc("B", ("b", " e\u0301 "))], []),
        ([doc("A", ("a", "one")), doc("B", ("b", "two"))], [plan("c", "a", "b")]),
        (
            [doc("A", ("a", "ab"), ("b", "c")), doc("B", ("c", "a"), ("d", "bc"))],
            [plan("left", "a", "b"), plan("right", "c", "d")],
        ),
    ],
)
def test_one_component_is_impossible(catalog, plans):
    with pytest.raises(ValueError):
        split_catalog(catalog, plans, test_size=1)


def test_identifiers_are_not_normalized_and_source_names_are_separate():
    group = "Z._/" + "x" * 124
    catalog = [
        doc(group, ("A", "upper"), (" A ", "padded"), ("é", "NFC"), ("e\u0301", "NFD")),
        doc("A", ("a", "lower")),
    ]
    result = split_catalog(
        catalog, [plan("copy", "e\u0301", "é", " A ", "A", separator=" ")], test_size=1
    )
    assert result["test"] == [item("a", "lower", "A")]
    assert ids(result["train"]) == [" A ", "A", "copy", "e\u0301", "é"]
    assert result["train"][2] == item("copy", "NFD NFC padded upper", group)


def test_equal_size_choice_is_independent_of_all_listing_orders():
    catalog = [doc(s, (s + "2", s + "!"), (s + "1", s + "?")) for s in "zba"]
    plans = [plan(s + "3", s + "2", s + "1") for s in "azb"]
    expected = split_catalog(catalog, plans, test_size=3)
    assert len(expected["test"]) == 3
    assert expected["component_count"] == 3
    for side in ("train", "test"):
        assert ids(expected[side]) == sorted(ids(expected[side]))
    reversed_rows = [d | {"rows": d["rows"][::-1]} for d in catalog]
    for docs in (catalog[::-1], reversed_rows, reversed_rows[::-1]):
        for edits in (plans, plans[::-1]):
            assert split_catalog(docs, edits, test_size=3) == expected


@pytest.mark.parametrize(
    "weights", [(14, 11, 8, 5), (8, 7, 6, 5), (4, 4, 6), (2, 3, 5, 9, 12)]
)
def test_nearest_proper_subset_and_recovered_members_for_every_target(weights):
    # Independent small oracle, including targets nearer to zero or the full set,
    # equidistant sizes, repeated weights and sums reachable in several ways.
    components = [[f"{i}-{j}" for j in range(n)] for i, n in enumerate(weights)]
    catalog = [
        doc(str(i), *((k, k) for k in keys)) for i, keys in enumerate(components)
    ]
    possible = {
        sum(subset)
        for count in range(1, len(weights))
        for subset in combinations(weights, count)
    }
    for target in range(1, sum(weights)):
        best = min((abs(n - target), n) for n in possible)
        result = split_catalog(catalog, [], test_size=target)
        train, test = ids(result["train"]), ids(result["test"])
        assert result["component_count"] == len(weights)
        assert result["target"] == target
        assert (result["gap"], len(test)) == best
        assert sorted(train + test) == sorted(k for group in components for k in group)
        assert train == sorted(train) and test == sorted(test)
        for group in components:
            assert set(group).issubset(train) or set(group).issubset(test)


def split_finding(train, test):
    report = analytical_preflight(
        target_provider="local",
        target_model=None,
        judge_provider="offline",
        judge_model=None,
        train_dataset=Dataset.from_items(train),
        test_dataset=Dataset.from_items(test),
        rubric=JudgeRubric(
            dimensions=[Dimension(name="quality", description="accurate", weight=1)]
        ),
        variants=PromptVariants(system_prompts=["Answer the request."]),
        input_kind="text",
        validation_mode="disjoint",
        require_source_disjoint=True,
    )
    return next(f for f in report if f.trap_id == "train_test_id_overlap")


def test_preflight_accepts_split_and_blocks_moving_one_distinct_derivative():
    catalog = [
        doc("ticket", ("case", "Broken parcel.")),
        doc("manual", ("policy", "Keep packaging.")),
        doc("other", ("control", "Track order.")),
    ]
    plans = [plan("exam", "policy", "case", separator=" ")]
    result = split_catalog(catalog, plans, test_size=1)
    train, test = result["train"], result["test"]
    assert ids(test) == ["control"]
    clean = split_finding(train, test)
    assert clean.label == "GHOST"
    assert "overlap_test_rows=0 incomplete_rows=0" in clean.note

    case, exam, policy = train
    assert exam["id"] == "exam"
    overlap = split_finding([case, policy], test + [exam])
    assert overlap.label == "REAL"
    assert overlap.severity == PreflightSeverity.BLOCKER
    assert "overlap_test_rows=1 incomplete_rows=0" in overlap.note
    assert "overlap_test_positions=[2]" in overlap.note


def test_aggregate_codepoint_boundary_before_batch_generation():
    # Intermediate copy plus final join totals 1,000,000 with one LF.
    text = "🦉" * 499_999
    catalog = [doc("A", ("a", text), ("b", "b")), doc("Z", ("z", "unused"))]
    copy = plan("copy", "a")
    with patch.object(
        source_generation, "generate_batch", wraps=source_generation.generate_batch
    ) as batch:
        excessive = [copy, plan("last", "copy", "b", separator="\n\n")]
        with pytest.raises(ValueError):
            split_catalog(catalog, excessive, test_size=1)
        batch.assert_not_called()
        allowed = [copy, plan("last", "copy", "b", separator="\n")]
        result = split_catalog(catalog, allowed, test_size=1)
        batch.assert_called_once()
        assert result["train"][-1] == item("last", text + "\nb", "A")
        assert result["test"] == [item("z", "unused", "Z")]


def test_row_and_reference_limits_are_inclusive_and_checked_before_deriving():
    catalog = [doc(f"d{i}", (f"r{i}", f"text{i}")) for i in range(5_000)]
    plans = [plan(f"c{i}", "r0", "r1", "r2", "r3") for i in range(5_000)]
    extra_row = doc("d0", ("r0", "text0"), ("extra", "extra"))
    extra_ref = plan("c0", "r0", "r1", "r2", "r3", "r4")
    with patch.object(
        source_recipe, "derive_text", wraps=source_recipe.derive_text
    ) as derive:
        with pytest.raises(ValueError):
            split_catalog([extra_row, *catalog[1:]], plans, test_size=1)
        with pytest.raises(ValueError):
            split_catalog(catalog, [extra_ref, *plans[1:]], test_size=1)
        derive.assert_not_called()
        result = split_catalog(catalog, plans, test_size=5_004)
        derive.assert_called_once()
    assert result["component_count"] == 4_997
    assert result["gap"] == 0
    assert len(result["train"]) == 4_996
    assert len(result["test"]) == 5_004
    expected = {p["child_id"] for p in plans} | {"r0", "r1", "r2", "r3"}
    assert set(ids(result["test"])) == expected


def test_ten_thousand_singletons_and_no_recipes():
    catalog = [doc(str(i), (str(i), str(i))) for i in range(10_000)]
    with patch.object(source_recipe, "derive_text") as derive:
        result = split_catalog(catalog, [], test_size=9_999)
        derive.assert_not_called()
    assert result["component_count"] == 10_000
    assert len(result["train"]) == 1 and len(result["test"]) == 9_999
    assert set(ids(result["train"] + result["test"])) == {str(i) for i in range(10_000)}


def test_long_forward_chain_is_indivisible():
    catalog = [doc("A", ("0", "body")), doc("B", ("other", "independent"))]
    plans = [plan(str(i), str(i - 1)) for i in range(1_100, 0, -1)]
    result = split_catalog(catalog, plans, test_size=1_000)
    assert result["train"] == [item("other", "independent", "B")]
    keys = sorted(map(str, range(1_101)))
    assert result["test"] == [item(k, "body", "A") for k in keys]
    assert result["gap"] == 101


class CustomInt(int):
    pass


class CustomList(list):
    def __iter__(self):
        pytest.fail("Caller iteration ran")


class CustomDict(dict):
    def __getitem__(self, key):
        pytest.fail("Caller lookup ran")


class CustomString(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        pytest.fail("Caller comparison ran")

    def join(self, values):
        pytest.fail("Caller join ran")


def callback(*args):
    pytest.fail("Caller callback ran")


def two_docs():
    return [doc("A", ("a", "one")), doc("B", ("b", "two"))]


@pytest.mark.parametrize(
    "size", [None, False, True, "1", 1.0, CustomInt(1), -1, 0, 2, 3]
)
def test_test_size_requires_exact_int_in_range(size):
    with pytest.raises(ValueError):
        split_catalog(two_docs(), [], test_size=size)


@pytest.mark.parametrize(
    "catalog",
    [
        None,
        [],
        tuple(two_docs()),
        CustomList(two_docs()),
        [*two_docs(), None],
        [*two_docs(), CustomDict(doc("C", ("c", "other")))],
        [*two_docs(), {"rows": [{"id": "c", "input": "other"}]}],
        [*two_docs(), {"source_id": "C"}],
        [*two_docs(), doc("C", ("c", "other")) | {"metadata": None}],
        [
            *two_docs(),
            {CustomString("source_id"): "C", "rows": [{"id": "c", "input": "3"}]},
        ],
        [*two_docs(), doc("C")],
        [*two_docs(), {"source_id": "C", "rows": ({"id": "c", "input": "3"},)}],
        [
            *two_docs(),
            {"source_id": "C", "rows": CustomList([{"id": "c", "input": "3"}])},
        ],
        [*two_docs(), doc("A", ("c", "other"))],
        [*two_docs(), doc("C", ("a", "other"))],
        [*two_docs(), doc("C", ("c", "other"), ("c", "more"))],
    ],
)
def test_invalid_catalog_even_for_unused_document(catalog):
    with pytest.raises(ValueError):
        split_catalog(catalog, [], test_size=1)


@pytest.mark.parametrize(
    "source",
    [
        None,
        1,
        "",
        "/private",
        "private group",
        "A\n",
        "한글",
        "x" * 129,
        "private\udfff",
        CustomString("C"),
    ],
)
def test_invalid_source(source):
    with pytest.raises(ValueError) as exc:
        split_catalog([*two_docs(), doc(source, ("c", "text"))], [], test_size=1)
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "row",
    [
        None,
        ["c", "three"],
        CustomDict(id="c", input="three"),
        {"id": "c"},
        {"input": "three"},
        {CustomString("id"): "c", "input": "three"},
        {"id": "c", 1: "three"},
        {"id": "c", "input": "three", "metadata": {"source_groups": ["A"]}},
        {"id": "c", "input": "three", "source_id": "A"},
        {"id": "c", "input": "three", "reference": None},
        {"id": "c", "input": "three", "\udfff": 1},
    ],
)
def test_only_plain_root_id_and_input_allowed(row):
    with pytest.raises(ValueError):
        split_catalog([*two_docs(), {"source_id": "C", "rows": [row]}], [], test_size=1)


@pytest.mark.parametrize("field", ["id", "input"])
@pytest.mark.parametrize(
    "value",
    [
        None,
        False,
        1,
        float("inf"),
        [],
        b"bytes",
        callback,
        "",
        " \t\u3000\n",
        CustomString("text"),
        "private\ud800",
    ],
)
def test_invalid_root_string_without_recipe(field, value):
    catalog = two_docs()
    catalog[0]["rows"][0][field] = value
    with pytest.raises(ValueError) as exc:
        split_catalog(catalog, [], test_size=1)
    assert "private" not in str(exc.value)
    assert "ud800" not in str(exc.value)


@pytest.mark.parametrize(
    "plans",
    [
        None,
        {},
        (),
        CustomList([plan("c", "a")]),
        [None],
        [CustomDict(plan("c", "a"))],
        [{CustomString(k): v for k, v in plan("c", "a").items()}],
        [{"parent_ids": ["a"], "separator": ""}],
        [{"child_id": "c", "separator": ""}],
        [{"child_id": "c", "parent_ids": ["a"]}],
        [plan("c", "a") | {"prefix": ""}],
        [plan("c", "a") | {"suffix": "private"}],
        [plan("c", "a") | {"input": "private"}],
        [plan("c", "a") | {"transform": callback}],
        [plan("c", "a") | {0: True}],
        [plan(None, "a")],
        [plan(CustomString("c"), "a")],
        [plan("\t", "a")],
        [plan("private\udfff", "a")],
        [plan("c")],
        [plan("c") | {"parent_ids": "a"}],
        [plan("c") | {"parent_ids": ("a",)}],
        [plan("c") | {"parent_ids": CustomList(["a"])}],
        [plan("c", CustomString("a"))],
        [plan("c", True)],
        [plan("c", ["a"])],
        [plan("c", " ")],
        [plan("c", "private\ud800")],
        [plan("c", "a", "a")],
        [plan("a", "b")],
        [plan("c", "a"), plan("c", "b")],
        [plan("c", "private-missing")],
        [plan("c", "c")],
        [plan("valid", "b"), plan("c", "d"), plan("d", "a", "c")],
    ],
)
def test_invalid_plans_rejected_without_echoing_values(plans):
    with pytest.raises(ValueError) as exc:
        split_catalog(two_docs(), plans, test_size=1)
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "separator",
    [
        None,
        False,
        [],
        callback,
        CustomString(" "),
        "  ",
        "\t",
        "\r\n",
        "\n\n\n",
        "\u00a0",
        "private",
        "\udfff",
    ],
)
def test_even_an_unused_separator_is_restricted(separator):
    with pytest.raises(ValueError) as exc:
        split_catalog(two_docs(), [plan("c", "a", separator=separator)], test_size=1)
    assert "private" not in str(exc.value)


def test_recursive_containers_and_failed_graph_do_not_produce_partial_results():
    catalog = two_docs()
    catalog[0]["rows"] = catalog
    with pytest.raises(ValueError):
        split_catalog(catalog, [], test_size=1)
    plans = [plan("c", "a")]
    plans[0]["parent_ids"] = plans
    with pytest.raises(ValueError):
        split_catalog(two_docs(), plans, test_size=1)
    catalog = two_docs()[::-1]
    plans = [plan("copy", "a"), plan("bad", "copy", "bad")]
    before = deepcopy((catalog, plans))
    with pytest.raises(ValueError):
        split_catalog(catalog, plans, test_size=1)
    assert (catalog, plans) == before


def test_rows_default_and_unique_text_eighteen_have_different_physical_sizes():
    def batch(prefix, distinct):
        return doc(
            prefix,
            *((f"{prefix}{i:02}", f"{prefix} {i % distinct}") for i in range(distinct + 8)),
        )

    catalog = [batch("A", 10), batch("B", 18)]
    default = split_catalog(catalog, [], test_size=18)
    assert split_catalog(catalog, [], test_size=18, size_unit="rows") == default
    assert set(default) == {"train", "test", "target", "gap", "component_count"}
    assert len(default["test"]) == 18
    assert len({row["input"] for row in default["test"]}) == 10
    unique = split_catalog(catalog, [], test_size=18, size_unit="unique_text")
    assert len(unique["test"]) == 26
    assert unique == {
        "train": default["test"],
        "test": default["train"],
        "target": 18,
        "gap": 0,
        "component_count": 2,
        "size_unit": "unique_text",
        "train_representatives": [f"A{i:02}" for i in range(10)],
        "test_representatives": [f"B{i:02}" for i in range(18)],
    }


def test_unique_text_preserves_duplicate_parent_and_derived_bridges():
    # Only the non-representative b links A to B. D joins via two independently
    # generated spellings of the same text. Case keeps E separate.
    catalog = [
        doc("A", ("s", "Start"), ("a", "é")),
        doc("B", ("b", " e\u0301 ")),
        doc("C", ("c", "Book")),
        doc("D", ("d", "é B"), ("e", "ook")),
        doc("E", ("é", " É\tBook "), ("e\u0301", "É Book")),
    ]
    plans = [
        plan("00", "02"),
        plan("01", "d", "e"),
        plan("02", "b", "c", separator="\n"),
    ]
    before = deepcopy((catalog, plans))
    result = split_catalog(catalog, plans, test_size=6, size_unit="unique_text")
    assert (catalog, plans) == before
    assert result == {
        "train": [item("e\u0301", "É Book", "E"), item("é", " É\tBook ", "E")],
        "test": [
            item("00", " e\u0301 \nBook", "B", "C"),
            item("01", "é Book", "D"),
            item("02", " e\u0301 \nBook", "B", "C"),
            item("a", "é", "A"),
            item("b", " e\u0301 ", "B"),
            item("c", "Book", "C"),
            item("d", "é B", "D"),
            item("e", "ook", "D"),
            item("s", "Start", "A"),
        ],
        "target": 6,
        "gap": 0,
        "component_count": 2,
        "size_unit": "unique_text",
        "train_representatives": ["e\u0301"],
        "test_representatives": ["00", "a", "c", "d", "e", "s"],
    }
    assert split_finding(result["train"], result["test"]).label == "GHOST"
    reordered = [d | {"rows": d["rows"][::-1]} for d in catalog[::-1]]
    assert split_catalog(
        reordered, plans[::-1], test_size=6, size_unit="unique_text"
    ) == result


def test_unique_text_smaller_tie_and_stable_equal_weight_choice():
    catalog = [
        doc(s, *((s + str(i), s + str(i)) for i in range(n)))
        for s, n in [("z", 4), ("a", 4), ("b", 2)]
    ]
    plans = [plan("0" + s, s + "0") for s in "zab"]
    tied = split_catalog(catalog, plans, test_size=3, size_unit="unique_text")
    assert tied["test_representatives"] == ["0b", "b1"]
    assert len(tied["test"]) == 3 and tied["gap"] == 1
    result = split_catalog(catalog, plans, test_size=4, size_unit="unique_text")
    assert len(result["test_representatives"]) == 4
    assert split_catalog(
        catalog[::-1], plans[::-1], test_size=4, size_unit="unique_text"
    ) == result
    for kwargs in ({}, {"size_unit": "rows"}):
        rows = split_catalog(catalog, plans, test_size=5, **kwargs)
        assert ids(rows["test"]) == ["0a", "a0", "a1", "a2", "a3"]


@pytest.mark.parametrize("weights", [(14, 11, 8, 5), (4, 4, 6), (2, 3, 5, 9, 12)])
def test_unique_text_optimum_and_witness_for_every_target(weights):
    # The distinct texts in each document are known before adding duplicates.
    groups = [[f"{i}-{j}" for j in range(w)] for i, w in enumerate(weights)]
    catalog = [
        doc(str(i), *((k, k) for k in group), (f"dup{i}", " " + group[0]))
        for i, group in enumerate(groups)
    ]
    possible = [
        sum(subset)
        for n in range(1, len(weights))
        for subset in combinations(weights, n)
    ]
    for target in range(1, sum(weights)):
        result = split_catalog(catalog, [], test_size=target, size_unit="unique_text")
        assert result["target"] == target and result["component_count"] == len(groups)
        for side in ("train", "test"):
            keys = ids(result[side])
            reps = [k for group in groups if group[0] in keys for k in group]
            duplicates = [f"dup{i}" for i, g in enumerate(groups) if g[0] in keys]
            assert keys == sorted(reps + duplicates)
            assert result[side + "_representatives"] == sorted(reps)
        assert sorted(ids(result["test"] + result["train"])) == sorted(
            k for d in catalog for k in ids(d["rows"])
        )
        assert (result["gap"], len(result["test_representatives"])) == min(
            (abs(n - target), n) for n in possible
        )


@pytest.mark.parametrize(
    "unit",
    [
        None, True, [], b"rows", "Rows", "unique_text ", "private", "private\ud800",
        CustomString("rows"), CustomString("unique_text"),
    ],
)
def test_size_unit_requires_exact_choice_without_callbacks_or_echo(unit):
    with pytest.raises(ValueError) as exc:
        split_catalog(two_docs(), [], test_size=1, size_unit=unit)
    assert "private" not in str(exc.value)


@pytest.mark.parametrize("size", [True, CustomInt(1), 1.0, -1, 0, 2, 3, 4])
def test_unique_text_size_must_be_below_distinct_count(size):
    plans = [plan("c", "a"), plan("d", "b")]
    with pytest.raises(ValueError):
        split_catalog(two_docs(), plans, test_size=size, size_unit="unique_text")


def test_unique_text_cannot_split_one_component_even_with_multiple_texts():
    with pytest.raises(ValueError):
        split_catalog(
            two_docs(), [plan("c", "a", "b")], test_size=1, size_unit="unique_text"
        )


def test_unique_text_still_enforces_physical_limits_on_duplicates():
    catalog = [
        doc("A", *((str(i), str(i)) for i in range(4))),
        doc("B", *((f"r{i}", "same") for i in range(4_996))),
    ]
    plans = [plan(f"c{i}", "0", "1", "2", "3") for i in range(5_000)]
    extra_ref = plan("c0", "0", "1", "2", "3", "r0")
    with patch.object(source_recipe, "derive_text") as derive:
        with pytest.raises(ValueError):
            split_catalog(
                [*catalog, doc("C", ("x", "same"))], plans,
                test_size=5, size_unit="unique_text",
            )
        with pytest.raises(ValueError):
            split_catalog(
                catalog, [extra_ref, *plans[1:]], test_size=5, size_unit="unique_text"
            )
        derive.assert_not_called()
    result = split_catalog(catalog, plans, test_size=5, size_unit="unique_text")
    assert len(result["test"]) == 5_004 and len(result["train"]) == 4_996
    assert result["test_representatives"] == ["0", "1", "2", "3", "c0"]
    assert result["train_representatives"] == ["r0"]

    long = [doc("A", ("a", "🦉" * 500_001)), doc("B", ("b", "other"))]
    with pytest.raises(ValueError):
        split_catalog(
            long, [plan("c", "a"), plan("d", "a")], test_size=1, size_unit="unique_text"
        )


def test_impossible_counts_and_invalid_sizes_fail_before_parsing_roots():
    catalog = [doc(str(i), (str(i), "x")) for i in range(10_000)]
    with patch("mini_antemortem_cli.catalog_split._root_rows", side_effect=AssertionError):
        for docs, plans, size in [
            ([*catalog, doc("extra", ("extra", "x"))], [], 1),
            (catalog, [plan("child", "0")], 1),
            (catalog, [], 0),
            (catalog, [], True),
        ]:
            with pytest.raises(ValueError):
                split_catalog(docs, plans, test_size=size)
