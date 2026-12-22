"""Public controls for format-aware train/test comparison."""
import json

import pytest

from mini_antemortem_cli import analytical_preflight
from mini_antemortem_cli._vendor.dataset import Dataset
from mini_antemortem_cli._vendor.judge import Dimension, JudgeRubric
from mini_antemortem_cli._vendor.params import PromptVariants
from mini_antemortem_cli.cli import main


def check(kind, left, right, *, same_id=False, paired=False, answer="A", metadata=None):
    train = Dataset.from_items([dict(id="a", input=left, reference="A")])
    test = Dataset.from_items([dict(id="a" if same_id else "b", input=right,
                                    reference=answer, metadata=metadata or {})])
    results = analytical_preflight(
        target_provider="openai", target_model="a", judge_provider="anthropic", judge_model="b",
        train_dataset=train, test_dataset=test, input_kind=kind,
        validation_mode="paired" if paired else "disjoint",
        variants=PromptVariants(system_prompts=["Compute", "Explain"]),
        rubric=JudgeRubric(dimensions=[Dimension(name="quality", description="Correct", weight=1)]),
    )
    f, = [r for r in results if r.trap_id == "train_test_id_overlap"]
    assert len(results) == 11 and f"split-v1 input_kind={kind}" in f.note
    return f.label, f.severity.value


BLOCK = ("REAL", "blocker")
CLEAR = ("GHOST", "low")
REVIEW = ("UNRESOLVED", "high")


@pytest.mark.parametrize("kind,left,right,expected", [
    ("text", "café   ici", "cafe\u0301 ici", BLOCK),
    ("text", "Yes", "yes", CLEAR),
    ("fixed", " X", "X ", CLEAR),
    ("fixed", "  ", "   ", CLEAR),
    ("fixed", " X\r\n", " X", BLOCK),
    ("tsv", "1\t2\t", "1\t\t2", CLEAR),
    ("tsv", "\t\t", "\t\t\n", BLOCK),
    ("python-expr", "len('a  b')", "len('a b')", CLEAR),
    ("python-expr", "len( 'a  b')", 'len("a  b")', BLOCK),
    ("python-expr", r"'\x20'", "' '", BLOCK),
    ("python-expr", "print(", "print(", BLOCK),
    ("python-expr", "(", "0", REVIEW),
    ("python-expr", "x" * 257, "x", REVIEW),
    ("tsv", "a\nb", "a", REVIEW),
    ("fixed", "x\n\n", "x", REVIEW),
    ("text", "   ", "x", REVIEW),
])
def test_split_controls(kind, left, right, expected):
    assert check(kind, left, right) == expected


def test_type_conflict_and_id_precedence():
    assert check("text", "a", "b", metadata={"input_kind": "tsv"}) == REVIEW
    assert check("fixed", "a", "a", metadata={"input_kind": None}) == BLOCK
    assert check("tsv", "x", "y", same_id=True) == BLOCK
    assert check("python-expr", "(", ")", same_id=True, paired=True) == BLOCK
    with pytest.raises(ValueError, match="input_kind"):
        check("unknown", "x", "y")


def test_paired_remeasurement_requires_equivalent_content_and_exact_answer():
    assert check("python-expr", "f(1)", "f( 1)", same_id=True, paired=True) == ("UNRESOLVED", "medium")
    assert check("fixed", " A", "A ", same_id=True, paired=True) == BLOCK
    assert check("fixed", "A", "A", same_id=True, paired=True, answer="A ") == BLOCK


def test_python_input_is_never_executed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert check("python-expr", "open('marker','w')", "1") == CLEAR
    assert not (tmp_path / "marker").exists()


@pytest.mark.parametrize("kind,left,right,expected", [
    ("tsv", "A\t\t9", "A\t9\t", CLEAR),
    ("fixed", "A   BC", "A  B C", CLEAR),
    ("python-expr", "len('e f')", "len('e  f')", CLEAR),
    ("python-expr", "len('e f')", "len( 'e f')", BLOCK),
    ("python-expr", "len(", "len('x')", REVIEW),
])
def test_cli_reads_records(tmp_path, capsys, kind, left, right, expected):
    args = ["check", "--input-kind", kind, "--target-provider", "openai",
            "--judge-provider", "anthropic", "--json"]
    for key, data in [
        ("train", {"id": "x", "input": left}),
        ("test", {"id": "y", "input": right}),
        ("rubric", {"dimensions": [{"name": "quality", "description": "ok", "weight": 1}]}),
        ("variants", {"system_prompts": ["run", "answer"]}),
    ]:
        path = tmp_path / key
        path.write_text(json.dumps(data) + "\n", encoding="utf-8")
        args.extend(["--" + key, str(path)])
    assert main(args) == 0
    rows = json.loads(capsys.readouterr().out)["findings"]
    f, = [r for r in rows if r["trap_id"] == "train_test_id_overlap"]
    assert (f["label"], f["severity"]) == expected
