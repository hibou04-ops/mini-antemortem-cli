"""Cross-check the public lineage API with a small, independently specified tree."""

from copy import deepcopy
import pytest
from mini_antemortem_cli.source_batch import carry_batch


def records():
    roots = [{"id": k, "metadata": {"source_groups": [k]}} for k in ("A", "B")]
    rows = [{"id": "last", "metadata": {"other": {"value": 3}}}, {"id": "translation"}]
    edges = [
        {"child_id": "last", "parent_ids": ["translation", "B"]},
        {"child_id": "translation", "parent_ids": ["A"]},
    ]
    return roots, rows, edges


def test_grandchild_first():
    r, c, e = records()
    snap = deepcopy([r, c, e])
    final, translation = carry_batch(r, c, e)
    assert final["metadata"]["source_groups"] == ["A", "B"]
    assert translation["metadata"]["source_groups"] == ["A"]
    final["metadata"]["other"]["value"] = 0
    assert [r, c, e] == snap


@pytest.mark.parametrize(
    "mode", ["stale", "cycle", "missing", "conflict", "ambiguous", "nested"]
)
def test_incomplete_link_or_label(mode):
    r, c, e = records()
    if mode == "stale":
        e[0]["parent_ids"].append("bad-id")
    if mode == "cycle":
        e[1]["parent_ids"] = ["last"]
    if mode == "missing":
        r[1]["metadata"] = {}
    if mode == "conflict":
        c[0]["metadata"]["source_groups"] = ["A"]
    if mode == "ambiguous":
        c[0]["id"] = "A"
    if mode == "nested":
        c[0]["metadata"]["other"]["value"] = float("inf")
    with pytest.raises(ValueError) as exc:
        carry_batch(r, c, e)
    assert "bad-id" not in str(exc.value)
