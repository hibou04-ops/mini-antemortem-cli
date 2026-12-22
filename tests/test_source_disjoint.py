"""Source declarations through the public preflight and the local CLI."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from mini_antemortem_cli import analytical_preflight
from mini_antemortem_cli._vendor.dataset import Dataset
from mini_antemortem_cli._vendor.judge import JudgeRubric
from mini_antemortem_cli._vendor.params import PromptVariants


SPLIT = "train_test_id_overlap"
RUBRIC = {"dimensions": [{"name": "quality", "description": "Clear", "weight": 1}]}
VARIANTS = {"system_prompts": ["Summarize", "List steps"]}
BLOCK = ("REAL", "blocker")
REVIEW = ("UNRESOLVED", "high")
CLEAR = ("GHOST", "low")


def row(key, text, groups=None):
    item = {"id": key, "input": text}
    if groups is not None:
        item["metadata"] = {"source_groups": groups}
    return item


def run(train, test, **options):
    return analytical_preflight(
        train_dataset=train, test_dataset=test, target_provider="openai", target_model="a",
        judge_provider="anthropic", judge_model="b", rubric=JudgeRubric(**RUBRIC),
        variants=PromptVariants(**VARIANTS), **options,
    )


def check(left, right, **options):
    train = Dataset(items=left)
    test = Dataset(items=right) if right is not None else None
    findings = run(train, test, require_source_disjoint=True, **options)
    finding, = [f for f in findings if f.trap_id == SPLIT]
    assert "source-v1" in finding.note and "declared" in finding.note
    return (finding.label, finding.severity.value), finding.note


def test_opt_in_only_changes_split_and_preserves_input_objects():
    train = Dataset.from_items([row("a", "private original", ["private/source"])])
    test = Dataset.from_items([row("b", "private translation", ["private/source"])])
    initial = train.model_dump(), test.model_dump()
    default = run(train, test)
    assert len(default) == 11 and default == run(train, test, require_source_disjoint=False)
    enabled = run(train, test, require_source_disjoint=True)
    for old, new in zip(default, enabled, strict=True):
        if old.trap_id == SPLIT:
            assert old.label == "GHOST" and new.label == "REAL"
            assert "private" not in new.model_dump_json()
            assert "No overlap" not in new.note
        else:
            assert old == new
    assert initial == (train.model_dump(), test.model_dump())


@pytest.mark.parametrize("bad", [0, 1, None, "true", "false", []])
def test_option_is_strictly_boolean(bad):
    with pytest.raises(ValueError, match="require_source_disjoint"):
        run(Dataset(items=[]), None, require_source_disjoint=bad)


def test_paired_is_unchanged_unless_source_check_requested():
    data = Dataset.from_items([row("a", "same")])
    paired = run(data, data, validation_mode="paired")
    assert paired == run(data, data, validation_mode="paired", require_source_disjoint=False)
    with pytest.raises(ValueError, match="paired"):
        run(data, data, validation_mode="paired", require_source_disjoint=True)


@pytest.mark.parametrize("groups", [
    None, [], "xy", ("x",), ["a" * 129], [0], ["x ", " x"], ["x\n"], ["한글"],
    ["_bad"], ["ok", {}], [True, ["x"]],
])
def test_incomplete_is_one_row_and_scalar_strings_are_not_iterated(groups):
    result, note = check([row("a", "one", groups)], [row("b", "two", ["x"])])
    assert result == REVIEW and "incomplete_rows=1" in note
    assert "overlap_test_rows=0" in note


def test_exact_identifiers_and_length_boundary():
    limit = "0" + "a" * 127
    left = [row("a", "one", [limit, "Org/a.b_-1", "doc/../chapter"])]
    for name, expected in (
        (limit, BLOCK), (limit + "a", REVIEW), ("org/a.b_-1", CLEAR),
        ("chapter", CLEAR), ("Org/a.b_-1", BLOCK),
    ):
        assert check(left, [row("b", "two", [name])])[0] == expected


def test_partial_rows_retain_positive_evidence_and_count_rows_once():
    left = [row("a", "one"), row("b", "two", [None, "p", "q", "q"])]
    for groups in ([{}, "p", "q", "p"], ["p", "p", "q", {}]):
        right = [row("c", "three", []), row("d", "four", ["q"]), row("e", "five", groups)]
        result, note = check(left, right, input_kind="text", validation_mode="disjoint")
        assert result == BLOCK
        assert "overlap_test_rows=2" in note and "incomplete_rows=4" in note
        assert "split-v1 input_kind=text" in note


def test_missing_or_empty_splits_are_not_counted_as_rows():
    complete = [row("one", "x", ["source"])]
    for train, test in ((complete, None), (complete, []), ([], complete)):
        result, note = check(train, test)
        assert result == REVIEW and "incomplete_rows=0" in note
        assert "empty" in note.lower()


def test_input_evidence_survives_source_decisions():
    left = [row("a", "len('x')", ["p"])]
    for right, expected, detail in (
        (row("b", "len( 'x' )"), BLOCK, "duplicate train content"),
        (row("a", "other", ["q"]), BLOCK, "item id(s)"),
        (row("b", "(", ["q"]), REVIEW, "cannot be compared"),
        (row("b", "(", ["p"]), BLOCK, "cannot be compared"),
        (row("b", "len('y')", ["q"]), CLEAR, "supplied declarations"),
    ):
        result, note = check(left, [right], input_kind="python-expr")
        assert result == expected and detail in note
        assert "split-v1 input_kind=python-expr" in note


def test_source_mode_does_not_echo_sources_reused_as_ids_in_note_or_citation():
    shared = [f"private/source{i}" for i in range(6)]
    train = Dataset.from_items([row(k, "original", [k]) for k in shared])
    test = Dataset.from_items([row(k, "translation", [k]) for k in shared])
    for enabled in (False, True):
        findings = run(train, test, require_source_disjoint=enabled)
        split, = [f for f in findings if f.trap_id == SPLIT]
        assert (split.label, split.severity.value) == BLOCK
        if enabled:
            assert "private" not in split.model_dump_json()
            assert "overlap_test_rows=6" in split.note
        else:
            assert split.cite == "overlapping ids: " + ", ".join(shared[:5]) + " (+1 more)"


def test_within_slice_duplicate_keeps_medium_unless_source_evidence_changes_it():
    train = [row("a", "one", ["p"]), row("a", "two", ["q"])]
    for groups, expected in ((["r"], ("REAL", "medium")), (None, REVIEW), (["p"], BLOCK)):
        decision, note = check(train, [row("b", "three", groups)])
        assert decision == expected and "Duplicate item id" in note


def test_cli_files_exit_codes_and_private_evidence():
    # Isolated Python ignores PYTHONPATH. Insert this checkout before package imports.
    src = Path(__file__).resolve().parents[1] / "src"
    command = [
        sys.executable, "-I", "-B", "-X", "utf8", "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        "runpy.run_module('mini_antemortem_cli.cli', run_name='__main__')",
        str(src), "check", "--target-provider", "openai", "--judge-provider", "anthropic",
        "--input-kind", "text", "--json",
    ]
    with TemporaryDirectory() as directory:
        def write(name, *rows):
            path = Path(directory) / name
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            return str(path)

        def invoke(args, code, expected=None):
            proc = subprocess.run(command + args, cwd=directory, capture_output=True,
                                  encoding="utf-8", timeout=30)
            assert proc.returncode == code, proc.stderr
            assert "private" not in proc.stdout + proc.stderr
            if expected is None:
                assert "paired" in proc.stderr and not proc.stdout
                return
            report = json.loads(proc.stdout)
            assert len(report["findings"]) == 11
            split, = [f for f in report["findings"] if f["trap_id"] == SPLIT]
            assert (split["label"], split["severity"]) == expected
            assert ("source-v1" in split["note"]) == ("--require-source-disjoint" in args)
            return split["note"]

        name = "private/" + "s" * 120
        train = write("train.jsonl", row("a", "private original", [name]))
        command.extend(["--train", train, "--rubric", write("rubric.json", RUBRIC),
                        "--variants", write("variants.json", VARIANTS)])
        source = ["--require-source-disjoint"]
        gate = ["--fail-on-severity", "blocker"]
        invoke(source, 0, REVIEW)
        test = write("test.jsonl", row("b", "private translation", [name + "x"]))
        command.extend(["--test", test])
        invoke(source + gate, 0, REVIEW)
        invoke(source + ["--fail-on-severity", "high", "--fail-on-label", "UNRESOLVED"], 1, REVIEW)
        write("test.jsonl", row("b", "private translation", ["separate"]))
        invoke(source + gate, 0, CLEAR)
        write("test.jsonl", row("b", "private translation"), row("c", "private edit", [name, name]))
        invoke(gate, 0, CLEAR)
        invoke(source, 0, BLOCK)
        note = invoke(source + gate, 1, BLOCK)
        assert "overlap_test_rows=1" in note and "incomplete_rows=1" in note
        invoke(source + ["--validation-mode", "paired"], 2)


@pytest.mark.parametrize("train_text,test_text,want", [
    (" ", " ", BLOCK), (" ", "two", REVIEW), ("one", "\t", REVIEW),
    ("one", "two", CLEAR),
])
def test_legacy_source_mode_requires_comparable_inputs(train_text, test_text, want):
    left = [row("a", train_text, ["p"])]
    right = [row("b", test_text, ["q"])]
    original = run(Dataset(items=left), Dataset(items=right))
    split, = [f for f in original if f.trap_id == SPLIT]
    assert (split.label, split.severity.value) == CLEAR
    assert check(left, right)[0] == want


def test_source_positions_are_bounded_and_one_based_with_independent_counts():
    train = [row("privateA", "one", ["private/group"])]
    train += [row(f"private{i}", f"train {i}") for i in range(7)]
    test = [row("privateB", "unrelated", ["other"])]
    test += [row(f"privateC{i}", f"test {i}", ["private/group", "private/group", None]) for i in range(8)]
    result, note = check(train, test)
    assert result == BLOCK and "private" not in note
    assert "overlap_test_rows=8 incomplete_rows=15" in note
    for field in ("overlap_test_positions", "incomplete_train_positions", "incomplete_test_positions"):
        assert f"{field}=[2, 3, 4, 5, 6]" in note


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("fields", [
    '"input":"private1","input":"private2"',
    '"input":"private","metadata":{},"metadata":{"source_groups":["q"]}',
    '"input":"private","metadata":{"source_groups":["p"],"source_groups":["q"]}',
    '"input":"private","metadata":{"source_groups":["q"],"source_groups":["p"]}',
    r'"input":"private","metadata":{"source_groups":["p"],"source_\u0067roups":["q"]}',
    '"input":"private","metadata":{"extra":[{"private-key":0,"private-key":1}]}',
])
def test_strict_cli_rejects_duplicate_keys_without_echo(split, fields, tmp_path, capsys):
    from mini_antemortem_cli.cli import main

    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    rubric = tmp_path / "rubric.json"
    variants = tmp_path / "variants.json"
    train.write_text(json.dumps(row("a", "text", ["p"])), encoding="utf8")
    test.write_text(json.dumps(row("b", "other", ["q"])), encoding="utf8")
    rubric.write_text(json.dumps(RUBRIC), encoding="utf8")
    variants.write_text(json.dumps(VARIANTS), encoding="utf8")
    path = train if split == "train" else test
    path.write_text('\n{"id":"c",' + fields + '}\n', encoding="utf8")
    args = [
        "check", "--target-provider", "openai", "--judge-provider", "anthropic",
        "--train", str(train), "--test", str(test), "--r", str(rubric),
        "--variants", str(variants), "--json",
    ]
    # --r and the previous JSON decoder still work in legacy CLI runs.
    assert main(args) == 0
    assert len(json.loads(capsys.readouterr().out)["findings"]) == 11
    assert main(args + ["--require-source-disjoint"]) == 2
    report = capsys.readouterr()
    assert not report.out
    assert f"{split} dataset" in report.err and "line 2 - duplicate JSON key" in report.err
    assert "private" not in report.err.replace(str(path), "") and "Traceback" not in report.err
