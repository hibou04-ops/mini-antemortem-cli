# SPDX-License-Identifier: Apache-2.0
"""The deprecated blocker alias must not disagree silently with a source gate."""

import json

import pytest

from mini_antemortem_cli.cli import main

ALIAS = ["--fail-on-blocker"]
SOURCE = ["--require-source-disjoint"]
CONFLICT = "error: conflicting --fail-on-severity or --fail-on-blocker values.\n"


def level(name):
    return ["--fail-on-severity", name]


@pytest.fixture
def files(tmp_path):
    """One shared source, distinct IDs and text: a blocker only in source mode."""
    contents = {
        "train": {"id": "a", "input": "apple", "metadata": {"source_groups": ["shared"]}},
        "test": {"id": "b", "input": "orange", "metadata": {"source_groups": ["shared"]}},
        "rubric": {"dimensions": [{"name": "quality", "description": "Clear", "weight": 1}]},
        "variants": {"system_prompts": ["Summarize", "List steps"]},
    }
    paths = {}
    for name, data in contents.items():
        paths[name] = tmp_path / name
        paths[name].write_text(json.dumps(data) + "\n", encoding="utf-8")
    return paths


@pytest.fixture
def check(files, capsys):
    def invoke(*options):
        args = ["check", "--target-provider", "openai", "--judge-provider", "anthropic", "--json"]
        for name, path in files.items():
            args += ["--" + name, str(path)]
        for option in options:
            args += option
        code = main(args)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return invoke


@pytest.mark.parametrize("name", ["low", "medium", "high"])
@pytest.mark.parametrize("alias_first", [True, False])
def test_source_gate_rejects_a_different_level_in_either_order(check, name, alias_first):
    gate = [ALIAS, level(name)] if alias_first else [level(name), ALIAS]
    assert check(SOURCE, *gate) == (2, "", CONFLICT)
    assert check(*gate, SOURCE) == (2, "", CONFLICT)


@pytest.mark.parametrize("gate", [
    [level("blocker"), ALIAS, level("high")],
    [level("high"), ALIAS, level("blocker")],
    [level("high"), level("blocker")],
])
def test_an_agreeing_level_does_not_hide_a_conflicting_one(check, gate):
    assert check(SOURCE, *gate) == (2, "", CONFLICT)


@pytest.mark.parametrize("gate", [
    [ALIAS],
    [ALIAS, ALIAS],
    [ALIAS, level("blocker")],
    [level("blocker"), ALIAS],
    [level("blocker"), ALIAS, level("blocker")],
])
def test_repeating_the_blocker_level_keeps_the_gate(check, files, gate):
    expected = check(SOURCE, level("blocker"))
    assert expected[0] == 1 and json.loads(expected[1])["status"] == "BLOCK"
    assert check(SOURCE, *gate) == expected

    row = {"id": "b", "input": "orange", "metadata": {"source_groups": ["other"]}}
    files["test"].write_text(json.dumps(row), encoding="utf-8")
    code, out, err = check(SOURCE, *gate)
    assert code == 0 and not err and len(json.loads(out)["findings"]) == 11


@pytest.mark.parametrize("scope", [[], ["--input-kind", "text"], ["--validation-mode", "disjoint"]])
@pytest.mark.parametrize("name", ["low", "medium", "high"])
def test_without_a_source_check_the_explicit_level_still_wins(check, scope, name):
    # The small test slice is a high finding, so the two gates differ here.
    assert check(scope, ALIAS)[0] == 0
    explicit = check(scope, level(name))
    assert explicit[0] == 1 and not explicit[2]
    assert check(scope, ALIAS, level(name)) == explicit
    assert check(scope, level(name), ALIAS) == explicit


def test_label_filter_without_a_gate_stays_inactive(check):
    plain = check(SOURCE)
    assert plain[0] == 0 and json.loads(plain[1])["status"] == "BLOCK"
    assert check(SOURCE, ["--fail-on-label", "RAEL"]) == plain


@pytest.mark.parametrize("name", ["train", "test", "rubric", "variants"])
@pytest.mark.parametrize("damage", ["missing", "malformed"])
def test_gate_conflict_is_reported_before_any_input_file(check, files, name, damage):
    if damage == "missing":
        files[name].unlink()
    else:
        files[name].write_text("{", encoding="utf-8")
    assert check(SOURCE, ALIAS, level("high")) == (2, "", CONFLICT)

    # A consistent gate still reaches the file and reports it.
    code, out, err = check(SOURCE, ALIAS, level("blocker"))
    assert code == 2 and not out
    assert err.startswith(f"error: {name}") and "Traceback" not in err


def test_order_among_configuration_errors(check):
    gate = [SOURCE, ALIAS, level("high")]
    modes = ["--input-kind", "tsv", "--input-kind", "text"]
    code, out, err = check(*gate, modes)
    assert code == 2 and not out and "--input-kind" in err and "--fail-on" not in err

    assert check(*gate, ["--fail-on-label", "RAEL"]) == (2, "", CONFLICT)
    assert check(*gate, ["--validation-mode", "paired"]) == (2, "", CONFLICT)

    code, out, err = check(SOURCE, ALIAS, level("blocker"), ["--validation-mode", "paired"])
    assert code == 2 and not out and "paired" in err and "conflicting" not in err


def test_unknown_level_remains_a_usage_error(check, capsys):
    with pytest.raises(SystemExit) as stopped:
        check(SOURCE, ALIAS, level("critical"))
    captured = capsys.readouterr()
    assert stopped.value.code == 2
    assert not captured.out and "--fail-on-severity" in captured.err
