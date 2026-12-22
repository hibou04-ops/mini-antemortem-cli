# SPDX-License-Identifier: Apache-2.0
"""Offline checks for literal editing and declared-source inheritance."""

from copy import deepcopy

import pytest

from mini_antemortem_cli import analytical_preflight, source_recipe
from mini_antemortem_cli._vendor.contracts import PreflightSeverity
from mini_antemortem_cli._vendor.dataset import Dataset
from mini_antemortem_cli._vendor.judge import Dimension, JudgeRubric
from mini_antemortem_cli._vendor.params import PromptVariants
from mini_antemortem_cli.source_recipe import derive_text


def root(key="a", text="A", group="doc/1"):
    return {"id": key, "input": text, "metadata": {"source_groups": [group]}}


def plan(key, *parents, separator="", prefix="", suffix=""):
    return {
        "child_id": key,
        "parent_ids": list(parents),
        "separator": separator,
        "prefix": prefix,
        "suffix": suffix,
    }


def test_forward_edits_use_only_declared_inputs_in_declared_order():
    question = root("q", "  반품? ", "ticket/42")
    question["metadata"].update(source_groups=["ticket/42", "faq/2"], tags=["sale"])
    question.update(reference="private answer", notes="do not include")
    roots = [
        question,
        root("reply", "Yes.\n", "faq/2"),
        root("title", "Returns", "index"),
        root("unused", "Other case", "ticket/99"),
    ]
    plans = [
        plan("card", "title", "quote", "reply", separator=" | ", suffix="!"),
        plan("quote", "draft", prefix="<", suffix=">"),
        plan("draft", "reply", "q", separator="→"),
    ]
    expected = [
        {
            "id": "card",
            "input": "Returns | <Yes.\n→  반품? > | Yes.\n!",
            "metadata": {"source_groups": ["faq/2", "index", "ticket/42"]},
        },
        {
            "id": "quote",
            "input": "<Yes.\n→  반품? >",
            "metadata": {"source_groups": ["faq/2", "ticket/42"]},
        },
        {
            "id": "draft",
            "input": "Yes.\n→  반품? ",
            "metadata": {"source_groups": ["faq/2", "ticket/42"]},
        },
    ]
    original = deepcopy((roots, plans))
    rows = derive_text(roots, plans)
    assert rows == expected
    assert derive_text(roots[::-1], plans[::-1]) == expected[::-1]
    rows[2]["metadata"]["source_groups"].clear()
    assert rows[:2] == expected[:2]
    assert (roots, plans) == original


def test_empty_edits_and_template_syntax_are_literal():
    roots = [root("a", "{input}\x00"), root("b", "e\u0301", "doc/2")]
    plans = [
        plan("copy", "a"),
        plan("both", "a", "b"),
        plan("raw", "b", "a", prefix="{q}", separator="%s", suffix=r"\n{{id}}"),
    ]
    assert [r["input"] for r in derive_text(roots, plans)] == [
        "{input}\x00",
        "{input}\x00e\u0301",
        "{q}e\u0301%s{input}\x00\\n{{id}}",
    ]


def test_provenance_of_valid_ids_labels_and_literals_is_up_to_the_caller():
    roots = [root("a", "Original", "declared"), root("b", "Aside", "unselected")]
    assert derive_text(roots, [plan("x", "a", prefix="Aside ")]) == [
        root("x", "Aside Original", "declared")
    ]


class CustomList(list):
    pass


class CustomDict(dict):
    pass


class CustomString(str):
    def join(self, values):
        pytest.fail("A caller-supplied join must never run")


def callback(*args):
    pytest.fail("A caller-supplied callback must never run")


@pytest.mark.parametrize(
    "bad_plans",
    [
        None,
        [],
        plan("x", "a"),
        (plan("x", "a"),),
        CustomList([plan("x", "a")]),
        [None],
        [CustomDict(plan("x", "a"))],
        [{CustomString(k): v for k, v in plan("x", "a").items()}],
    ],
)
def test_plain_nonempty_plan_array_and_objects_required(bad_plans):
    with pytest.raises(ValueError):
        derive_text([root()], bad_plans)


@pytest.mark.parametrize(
    "field", ["child_id", "parent_ids", "separator", "prefix", "suffix"]
)
def test_every_field_required_even_for_one_parent(field):
    edit = plan("x", "a")
    del edit[field]
    with pytest.raises(ValueError):
        derive_text([root()], [edit])


@pytest.mark.parametrize(
    "patch",
    [
        {"input": "replace body"},
        {"metadata": {"source_groups": ["other"]}},
        {"transform": callback},
        {"reference": "extra"},
        {"other": None},
        {"child_id": " \t"},
        {"child_id": []},
        {"child_id": "\ud800"},
        {"parent_ids": []},
        {"parent_ids": "a"},
        {"parent_ids": ("a",)},
        {"parent_ids": CustomList(["a"])},
        {"parent_ids": [["a"]]},
        {"parent_ids": [True]},
        {"parent_ids": [" "]},
        {"parent_ids": ["a", "a"]},
        {"prefix": ["literal"]},
        {"prefix": CustomString("text")},
        {"prefix": callback},
        {"separator": None},
        {"separator": "\udfff"},
        {"suffix": 0},
        {"suffix": b"bytes"},
        {"suffix": "\ud800"},
    ],
)
def test_invalid_recipe_fields(patch):
    with pytest.raises(ValueError):
        derive_text([root()], [plan("x", "a") | patch])


def test_separator_cannot_override_join():
    edit = plan("x", "a", "b", separator=CustomString(" "))
    with pytest.raises(ValueError):
        derive_text([root(), root("b", "B")], [edit])


@pytest.mark.parametrize(
    "extra",
    [
        [plan("a", "b")],
        [plan("x", "b")],
        [plan("y", "missing")],
        [plan("y", "y")],
        [plan("y", "z"), plan("z", "x", "y")],
    ],
)
def test_invalid_graph_rejects_whole_batch_without_mutating_inputs(extra):
    roots = [root(), root("b", "B")]
    plans = [plan("x", "a")] + extra
    original = deepcopy((roots, plans))
    with pytest.raises(ValueError):
        derive_text(roots, plans)
    assert (roots, plans) == original


@pytest.mark.parametrize(
    "roots",
    [
        None,
        [],
        (root(),),
        CustomList([root()]),
        [root(), root("a", "Duplicate")],
        [root(text="")],
        [root(text="\t\u3000\n")],
        [root(text=False)],
        [root(text="\ud800")],
        [{"id": "a", "metadata": {"source_groups": ["doc"]}}],
        [root(), "stray"],
        [root(), root(" ")],
        [root(), {"id": "b", "input": "Unused"}],
        [root(), root("b", group="bad code")],
        [root(), root("b") | {"metadata": {"source_groups": []}}],
        [root(), root("b") | {"metadata": {"source_groups": ["doc", None]}}],
        [root(), root("b") | {"reference": ["invalid"]}],
        [root(), root("b") | {"extra": {"nested": float("inf")}}],
        [root(), root("b") | {"extra": [float("nan")]}],
        [root(), root("b") | {"extra": {1: False}}],
        [root(), root("b") | {"extra": {"\udfff": "invalid key"}}],
        [root(), root("b") | {"extra": callback}],
    ],
)
def test_invalid_roots_even_if_unused(roots):
    with pytest.raises(ValueError):
        derive_text(roots, [plan("x", "a")])


def test_affix_cannot_hide_a_blank_root():
    with pytest.raises(ValueError):
        derive_text([root(text="  ")], [plan("x", "a", prefix="Title")])


def test_recursive_input_containers_raise_value_error():
    roots = [root()]
    roots[0]["metadata"]["loop"] = roots
    with pytest.raises(ValueError):
        derive_text(roots, [plan("x", "a")])
    plans = [plan("x", "a")]
    plans[0]["parent_ids"] = plans
    with pytest.raises(ValueError):
        derive_text([root()], plans)


def test_inclusive_code_point_limit_counts_intermediate_rows_and_each_literal():
    # 250,000 in the intermediate row and 750,000 in the final row. A single
    # emoji counts as one code point, a decomposed accented letter as two.
    a = "🦉" * 249_998
    b = "e\u0301" * 124_999
    roots = [root("a", a), root("b", b)]
    plans = [
        plan("final", "wrap", "b", "a", separator="🌱", prefix="+", suffix="!"),
        plan("wrap", "a", separator="unused", prefix="<", suffix=">"),
    ]
    final, wrap = derive_text(roots, plans)
    assert wrap["input"] == f"<{a}>"
    assert final["input"] == f"+<{a}>🌱{b}🌱{a}!"
    assert len(wrap["input"]) + len(final["input"]) == 1_000_000

    plans[0]["suffix"] = "!!"
    with pytest.raises(ValueError):
        derive_text(roots, plans)


def test_oversize_join_rejected_before_rendering_even_the_first_row(monkeypatch):
    def unexpected_render(*args):
        pytest.fail("Rendering began before the complete length check")

    monkeypatch.setattr(source_recipe, "_render", unexpected_render)
    roots = [root(), root("b", "B"), root("c", "C")]
    plans = [
        plan("first", "a"),
        plan("last", "b", "first", "c", separator="-" * 500_000),
    ]
    with pytest.raises(ValueError):
        derive_text(roots, plans)


def test_small_graph_with_reused_ancestors_exceeds_aggregate_limit():
    # Only two initial characters. Each level doubles each child's length.
    # All rows individually fit, but together they contain 1,048,572 characters.
    pair = ["a", "b"]
    plans = []
    for level in range(18):
        left, right = f"L{level}", f"R{level}"
        plans.extend([plan(left, *pair), plan(right, *reversed(pair))])
        pair = [left, right]
    with pytest.raises(ValueError):
        derive_text([root(), root("b", "B")], plans[::-1])


def test_long_forward_chain_preserves_ids_and_all_intermediate_rows():
    roots = [root("0", "A"), root(" 0 ", "B", "doc/2")]
    plans = [
        plan(str(i), str(i - 1) if i > 1 else " 0 ", suffix=".")
        for i in range(1_100, 0, -1)
    ]
    rows = derive_text(roots, plans)
    assert len(rows) == 1_100
    for length, row in enumerate(reversed(rows), 1):
        assert row == root(str(length), "B" + "." * length, "doc/2")


def test_preflight_finds_shared_source_despite_distinct_ids_and_inputs():
    roots = [
        root("case", "Parcel arrived damaged.", "ticket/42"),
        root("policy", "Retain packaging.", "manual/7"),
    ]
    train, exam, control, _ = derive_text(
        roots,
        [
            plan("train", "case", prefix="Classify: "),
            plan("exam", "policy", "quoted", separator="\n", prefix="Advise: "),
            plan("control", "policy", prefix="Summarize: "),
            plan("quoted", "case", prefix="Customer: "),
        ],
    )

    def split_finding(check_sources):
        findings = analytical_preflight(
            target_provider="local",
            target_model=None,
            judge_provider="offline",
            judge_model=None,
            train_dataset=Dataset.from_items([train]),
            test_dataset=Dataset.from_items([control, exam]),
            rubric=JudgeRubric(
                dimensions=[
                    Dimension(name="accuracy", description="Follows policy", weight=1)
                ]
            ),
            variants=PromptVariants(system_prompts=["Answer the support request."]),
            validation_mode="disjoint",
            require_source_disjoint=check_sources,
        )
        return next(f for f in findings if f.trap_id == "train_test_id_overlap")

    assert split_finding(False).label == "GHOST"
    overlap = split_finding(True)
    assert overlap.label == "REAL"
    assert overlap.severity == PreflightSeverity.BLOCKER
    assert "overlap_test_rows=1 incomplete_rows=0" in overlap.note
    assert "overlap_test_positions=[2]" in overlap.note
