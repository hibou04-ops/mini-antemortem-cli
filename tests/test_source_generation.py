# SPDX-License-Identifier: Apache-2.0
"""Verify source capture against actual transform inputs, not a second link table."""

from copy import deepcopy

import pytest
from mini_antemortem_cli._vendor.dataset import Dataset
from mini_antemortem_cli.source_generation import generate_batch


def root(key, group):
    return {"id": key, "input": key.upper(), "metadata": {"source_groups": [group]}}


def plan(key, *parents):
    return {"child_id": key, "parent_ids": list(parents)}


def join(key, parents):
    return {"input": key + ":" + "+".join(p["input"] for p in parents)}


def test_sources_come_from_same_rows_as_content():
    roots = [root("a", "book/2"), root("b", "book/1"), root("c", "book/1")]
    plans = [plan("out", "y", "x"), plan("x", "a", "b"), plan("y", "c")]
    expected = [
        {
            "id": "out",
            "input": "out:y:C+x:A+B",
            "metadata": {"source_groups": ["book/1", "book/2"]},
        },
        {
            "id": "x",
            "input": "x:A+B",
            "metadata": {"source_groups": ["book/1", "book/2"]},
        },
        {"id": "y", "input": "y:C", "metadata": {"source_groups": ["book/1"]}},
    ]
    assert generate_batch(roots, plans, join) == expected
    assert generate_batch(roots[::-1], plans[::-1], join) == expected[::-1]
    assert len(Dataset.from_items(expected)) == 3


def test_transform_views_and_returned_rows_are_detached():
    roots = [root("a", "real")]
    plans = [plan("x", "a"), plan("y", "a"), plan("z", "x")]
    original = deepcopy((roots, plans))
    captured = []

    def edit(key, parents):
        (p,) = parents
        assert p["metadata"]["source_groups"] == ["real"]
        p["metadata"]["source_groups"].clear()
        row = {
            "id": key,
            "input": p["input"] + "!",
            "reference": "r",
            "metadata": {"kind": [1]},
        }
        captured.append(row)
        return row

    first, second, last = generate_batch(roots, plans, edit)
    assert last["input"] == "A!!"
    for row in (first, second, last):
        assert row["metadata"] == {"source_groups": ["real"], "kind": [1]}
        assert row["reference"] == "r"
    first["metadata"]["source_groups"].clear()
    first["metadata"]["kind"].clear()
    assert (
        second["metadata"]
        == last["metadata"]
        == {"source_groups": ["real"], "kind": [1]}
    )
    assert all(r["metadata"] == {"kind": [1]} for r in captured)
    assert (roots, plans) == original


@pytest.mark.parametrize(
    "error",
    [
        "cycle",
        "duplicate-root",
        "duplicate-child",
        "collide",
        "unknown",
        "repeated",
        "empty",
        "unused-undeclared",
        "reserved",
        "no-input",
        "no-id",
        "surrogate",
        "unserializable",
        "empty-roots",
        "empty-plans",
        "nested",
    ],
)
def test_reject_whole_plan_before_calling_transform(error):
    roots = [root("a", "book/1"), root("b", "book/2")]
    plans = [plan("first", "a"), plan("last", "first")]
    if error == "cycle":
        plans += [plan("x", "y"), plan("y", "x")]
    elif error == "duplicate-root":
        roots += [root("b", "book/3")]
    elif error == "duplicate-child":
        plans += [plan("first", "b")]
    elif error == "collide":
        plans += [plan("a", "b")]
    elif error == "unknown":
        plans += [plan("x", "missing-private")]
    elif error == "repeated":
        plans += [plan("x", "a", "a")]
    elif error == "empty":
        plans += [plan("x")]
    elif error == "unused-undeclared":
        del roots[-1]["metadata"]
    elif error == "reserved":
        plans[-1]["extra"] = "ignored?"
    elif error == "no-input":
        roots[0]["input"] = "  "
    elif error == "no-id":
        roots[0]["id"] = " "
    elif error == "surrogate":
        roots[0]["reference"] = "\udfff"
    elif error == "unserializable":
        roots[0]["metadata"]["private"] = float("nan")
    elif error == "empty-roots":
        roots.clear()
    elif error == "empty-plans":
        plans.clear()
    elif error == "nested":
        roots[0]["metadata"]["cycle"] = roots
    with pytest.raises(ValueError) as exc:
        generate_batch(roots, plans, lambda *_: pytest.fail("transform ran"))
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        {},
        {"id": "other"},
        {"input": 0},
        {"input": " "},
        {"reference": []},
        {"metadata": None},
        {"metadata": {"source_groups": ["wrong"]}},
        {"metadata": {"source_groups": ["book", None]}},
        {"n": float("inf")},
        {"extra": (1, 2)},
    ],
)
def test_reject_invalid_intermediate(invalid):
    roots = [root("a", "book")]
    plans = [plan("first", "a"), plan("second", "first"), plan("last", "second")]

    def edit(key, parents):
        if key == "first":
            return join(key, parents)
        assert key == "second"
        if type(invalid) is dict and invalid:
            return {"input": "private", **invalid}
        return invalid

    with pytest.raises(ValueError) as exc:
        generate_batch(roots, plans, edit)
    assert "private" not in str(exc.value)


def test_transform_error_fails_batch():
    def fail(key, parents):
        raise RuntimeError("transform failed")

    with pytest.raises(RuntimeError, match="transform failed"):
        generate_batch([root("a", "book")], [plan("edit", "a")], fail)


def test_no_claim_about_unobserved_inputs_or_truth_of_source_labels():
    roots = [root("a", "declared-only")]
    plans = [plan("x", "a")]
    (row,) = generate_batch(roots, plans, lambda *_: {"input": "untracked material"})
    assert row["metadata"] == {"source_groups": ["declared-only"]}


def test_field_alias_does_not_copy_sources_to_unrelated_fields():
    def transform(key, parents):
        data = {"name": "example"}
        return {"input": "response", "metadata": data, "other": data}

    (out,) = generate_batch([root("a", "real")], [plan("b", "a")], transform)
    assert out["other"] == {"name": "example"}
    assert out["metadata"] == {"name": "example", "source_groups": ["real"]}
