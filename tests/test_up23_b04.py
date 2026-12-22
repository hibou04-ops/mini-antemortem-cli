"""B04 regression pairs at the split and exit-code boundaries."""

import json

import pytest

from mini_antemortem_cli import analytical_preflight
from mini_antemortem_cli._vendor.dataset import Dataset
from mini_antemortem_cli._vendor.judge import JudgeRubric
from mini_antemortem_cli._vendor.params import PromptVariants
from mini_antemortem_cli.cli import main

RUBRIC = {"dimensions": [{"name": "quality", "description": "accurate", "weight": 1}]}
VARIANTS = {"system_prompts": ["Describe", "Explain"]}
SPLIT = "train_test_id_overlap"


def _row(key, text, group):
    return dict(id=key, input=text, metadata={"source_groups": [group]})


@pytest.mark.parametrize("kind", ["legacy", "text", "fixed", "tsv", "python-expr"])
@pytest.mark.parametrize("side", ["train", "test"])
@pytest.mark.parametrize(
    "edge", ["incomplete", "shared_id", "shared_input", "later_group"]
)
def test_invalidated_metadata_preserves_evidence(kind, side, edge):
    left = [_row("a", "x", "p")]
    right = [
        _row(
            "a" if edge == "shared_id" else "b",
            "x" if edge == "shared_input" else "y",
            "q",
        )
    ]
    if edge == "later_group":
        left.append(_row("c", "w", "shared/private"))
        right.append(_row("d", "z", "shared/private"))
    train, test = Dataset.from_items(left), Dataset.from_items(right)
    # Pydantic does not validate a later assignment or model_copy(update=...).
    item = (train if side == "train" else test).items[0]
    item.metadata = None if side == "train" else []
    report = analytical_preflight(
        target_provider="openai",
        target_model="a",
        judge_provider="anthropic",
        judge_model="b",
        rubric=JudgeRubric(**RUBRIC),
        variants=PromptVariants(**VARIANTS),
        train_dataset=train,
        test_dataset=test,
        input_kind=kind,
        require_source_disjoint=True,
    )
    (finding,) = [f for f in report if f.trap_id == SPLIT]
    expected = ("UNRESOLVED", "high") if edge == "incomplete" else ("REAL", "blocker")
    assert (finding.label, finding.severity.value) == expected
    assert "incomplete_rows=1" in finding.note
    assert f"incomplete_{side}_positions=[1]" in finding.note
    assert "private" not in finding.model_dump_json()
    assert item.metadata == (None if side == "train" else [])
    if edge == "later_group":
        assert "overlap_test_positions=[2]" in finding.note


@pytest.fixture
def check_args(tmp_path):
    args = [
        "check",
        "--target-provider",
        "openai",
        "--judge-provider",
        "anthropic",
        "--json",
    ]
    for key, data in (
        ("train", _row("a", "apple", "shared/private")),
        ("test", _row("b", "orange", "shared/private")),
        ("rubric", RUBRIC),
        ("variants", VARIANTS),
    ):
        file = tmp_path / key
        file.write_text(json.dumps(data) + "\n", encoding="utf8")
        args.extend(["--" + key, str(file)])
    return args


@pytest.mark.parametrize(
    "value", ["", " , ", "RAEL", "UNRESOLVED,RAEL", "REAL;UNRESOLVED"]
)
@pytest.mark.parametrize(
    "gate", [["--fail-on-severity", "blocker"], ["--fail-on-blocker"]]
)
def test_invalid_source_gate_returns_config_error(check_args, capsys, value, gate):
    assert (
        main(
            check_args + ["--require-source-disjoint", *gate, "--fail-on-label", value]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "--fail-on-label" in captured.err and not captured.out
    assert "private" not in captured.err


@pytest.mark.parametrize(
    "switches,expected",
    [
        ([], 0),
        (["--fail-on-severity", "blocker"], 1),
        (["--fail-on-blocker", "--fail-on-label", " Real , unresolved "], 1),
        (
            [
                "--fail-on-severity",
                "blocker",
                "--fail-on-label",
                "NEW,GHOST,UNRESOLVED",
            ],
            0,
        ),
    ],
)
def test_valid_filters_keep_user_choices(check_args, capsys, switches, expected):
    assert main(check_args + ["--require-source-disjoint", *switches]) == expected
    captured = capsys.readouterr()
    (split,) = [
        x for x in json.loads(captured.out)["findings"] if x["trap_id"] == SPLIT
    ]
    assert (split["label"], split["severity"]) == ("REAL", "blocker")
    assert "private" not in captured.out


def test_disabled_source_mode_preserves_legacy_filter(check_args, capsys):
    assert (
        main(check_args + ["--fail-on-severity", "blocker", "--fail-on-label", "RAEL"])
        == 0
    )
    assert "source-v1" not in capsys.readouterr().out
