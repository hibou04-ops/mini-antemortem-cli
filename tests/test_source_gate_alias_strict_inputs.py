# SPDX-License-Identifier: Apache-2.0
"""Undecodable files, ambiguous JSON and an empty holdout must not pass as evidence."""

import json

import pytest

from mini_antemortem_cli import analytical_preflight
from mini_antemortem_cli._vendor import Dataset, JudgeRubric, PromptVariants
from mini_antemortem_cli.cli import main
from mini_antemortem_cli.traps import TrapPolicy

DEPTH = 100_000
DEEP = "[" * DEPTH + "]" * DEPTH
TOO_DEEP = "JSON nesting too deep"
DUPLICATE = "duplicate JSON key"
NONFINITE = "non-finite JSON number"

SOURCE = ["--require-source-disjoint"]
TYPED = ["--input-kind", "text"]
GATE = ["--fail-on-severity", "high"]

RUBRIC = {"dimensions": [{"name": "quality", "description": "Clear", "weight": 1}]}
VARIANTS = {"system_prompts": ["Summarize", "List steps"]}

HOLDOUT = "no_held_out_slice"
POWER = "small_sample_kc4_power"
SPLIT = "train_test_id_overlap"
PROVIDED = "Held-out slice provided; walk-forward will run."


@pytest.fixture
def files(tmp_path):
    """A small configuration that passes the high gate in every mode used here."""
    contents = {
        "train": {"id": "a", "input": "apple", "metadata": {"source_groups": ["p"]}},
        "test": {"id": "b", "input": "orange", "metadata": {"source_groups": ["q"]}},
        "rubric": RUBRIC,
        "variants": VARIANTS,
        "policy": {"min_test_items_high": 1, "min_total_items_medium": 2},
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
        code = main([*args, *options])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return invoke


def assert_input_error(result, name, path, detail):
    code, out, err = result
    assert (code, out) == (2, "")
    assert err.startswith(f"error: {name}") and str(path) in err and detail in err
    assert err.count("\n") == 1 and err.endswith("\n")
    assert "private" not in err.replace(str(path), "")


@pytest.mark.parametrize("mode", [[], SOURCE, TYPED], ids=["default", "source", "typed"])
@pytest.mark.parametrize("name", ["train", "test", "rubric", "variants", "policy"])
def test_source_gate_alias_deep_file_is_a_usage_error(check, files, name, mode):
    assert check(*mode, *GATE)[0] == 0
    files[name].write_text(DEEP, encoding="utf-8")
    # The default variants loader has its own depth limit and error class.
    detail = "ValidationError" if name == "variants" and not mode else TOO_DEEP
    assert_input_error(check(*mode, *GATE), name, files[name], detail)


@pytest.mark.parametrize("mode", [[], SOURCE], ids=["default", "source"])
@pytest.mark.parametrize("name", ["train", "test", "rubric", "policy"])
def test_source_gate_alias_decoder_recursion_is_not_a_gate_result(
    check, files, monkeypatch, name, mode
):
    decode = json.loads

    def loads(text, **options):
        if "too-deep" in text:
            raise RecursionError("maximum recursion depth exceeded")
        return decode(text, **options)

    files[name].write_text('"too-deep"', encoding="utf-8")
    monkeypatch.setattr(json, "loads", loads)
    assert_input_error(check(*mode, *GATE), name, files[name], TOO_DEEP)


def test_source_gate_alias_python_loaders_keep_their_recursion_errors(files):
    for name in ("train", "rubric"):
        files[name].write_text(DEEP, encoding="utf-8")
    with pytest.raises(RecursionError):
        Dataset.from_jsonl(files["train"])
    with pytest.raises(RecursionError):
        JudgeRubric.from_json(files["rubric"])
    with pytest.raises(ValueError, match=TOO_DEEP):
        Dataset.from_jsonl(files["train"], reject_duplicate_keys=True)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
@pytest.mark.parametrize("fields", [
    '"metadata":{"source_groups":["s"],"score":%s}',
    '"metadata":{"source_groups":["s"],"private":[{"scores":[0,%s]}]}',
    '"metadata":{"source_groups":["s"]},"private":%s',
], ids=["metadata", "nested", "extra-field"])
@pytest.mark.parametrize("name", ["train", "test"])
def test_source_gate_alias_strict_rows_reject_nonfinite_numbers(
    check, files, name, fields, token
):
    row = '{"id":"private","input":"pear",' + fields % token + "}"
    files[name].write_text(f"\n{row}\n", encoding="utf-8")
    assert check(*GATE)[0] == 0  # Default decoding is unchanged.
    for mode in (SOURCE, TYPED):
        result = check(*mode, *GATE)
        assert_input_error(result, f"{name} dataset", files[name], f"line 2 - {NONFINITE}")
    assert len(Dataset.from_jsonl(files[name])) == 1
    with pytest.raises(ValueError, match=NONFINITE):
        Dataset.from_jsonl(files[name], reject_duplicate_keys=True)


def test_source_gate_alias_strict_rows_accept_finite_numbers_and_quoted_names(check, files):
    values = '["NaN","Infinity",-0.5,1e308,1e-999,1000000000000000000000000000000]'
    files["train"].write_text(
        '{"id":"a","input":"NaN","metadata":{"source_groups":["p"],"values":' + values + "}}",
        encoding="utf-8",
    )
    code, out, err = check(*SOURCE, *GATE)
    assert code == 0 and not err and len(json.loads(out)["findings"]) == 11


@pytest.mark.parametrize("name,text,detail", [
    ("rubric", '{"dimensions":[{"name":"a","description":"A","weight":Infinity},'
               '{"name":"b","description":"B","weight":1}]}', NONFINITE),
    ("rubric", '{"dimensions":[{"name":"a","description":"A","weight":1e999},'
               '{"name":"b","description":"B","weight":1}]}', NONFINITE),
    ("rubric", '{"dimensions":[{"name":"a","description":"A","weight":0,"weight":1}]}', DUPLICATE),
    ("variants", '{"system_prompts":["Summarize","List steps"],"few_shot_examples":'
                 '[{"input":"orange","input":"private","output":"fruit"}]}', DUPLICATE),
    ("policy", '{"min_test_items_high":50,"min_test_items_high":1,'
               '"min_total_items_medium":2}', DUPLICATE),
    ("policy", '{"near_duplicate_jaccard":NaN,"near_duplicate_jaccard":0.7,'
               '"min_test_items_high":1,"min_total_items_medium":2}', NONFINITE),
], ids=["infinite-weight", "overflowing-weight", "repeated-weight", "repeated-shot-input",
        "repeated-threshold", "replaced-nan"])
def test_source_gate_alias_strict_configuration_uses_the_dataset_rules(
    check, files, name, text, detail
):
    files[name].write_text(text, encoding="utf-8")
    assert check(*GATE)[0] == 0  # Default decoding is unchanged.
    for mode in (SOURCE, TYPED):
        assert_input_error(check(*mode, *GATE), name, files[name], detail)


def test_source_gate_alias_policy_loader_strictness_is_opt_in(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text('{"fail_on_missing_test":true,"fail_on_missing_test":false}', encoding="utf-8")
    assert TrapPolicy.from_json_file(path) == TrapPolicy(fail_on_missing_test=False)
    with pytest.raises(ValueError, match=DUPLICATE):
        TrapPolicy.from_json_file(path, reject_duplicate_keys=True)


def preflight(test_items, *, sources, policy=None):
    """Use 20 training rows so that only the test slice limits the sample size."""
    train = [{"id": f"t{i}", "input": f"train {i}", "metadata": {"source_groups": ["p"]}}
             for i in range(20)]
    findings = analytical_preflight(
        target_provider="openai", target_model="a", judge_provider="anthropic", judge_model="b",
        train_dataset=Dataset(items=train),
        test_dataset=None if test_items is None else Dataset(items=test_items),
        rubric=JudgeRubric(**RUBRIC), variants=PromptVariants(**VARIANTS),
        require_source_disjoint=sources, policy=policy,
    )
    assert len(findings) == 11
    return {f.trap_id: f for f in findings}


def decision(finding):
    return finding.label, finding.severity.value


def test_source_gate_alias_empty_holdout_counts_as_missing():
    empty = preflight([], sources=True)
    missing = preflight(None, sources=True)
    for report in (empty, missing):
        assert decision(report[HOLDOUT]) == ("REAL", "high")
        assert "Walk-forward validation will not run" in report[HOLDOUT].note
        assert decision(report[SPLIT]) == ("UNRESOLVED", "high")
        assert "Missing or empty test split." in report[SPLIT].note
    assert empty[HOLDOUT].note.startswith("The supplied test slice is empty.")
    assert missing[HOLDOUT].note.startswith("No --test slice was provided.")
    assert decision(empty[POWER]) == ("REAL", "high")


def test_source_gate_alias_relaxed_policy_does_not_describe_an_empty_holdout_as_usable():
    policy = TrapPolicy(fail_on_missing_test=False, min_test_items_high=0)
    empty = preflight([], sources=True, policy=policy)
    assert empty[HOLDOUT] == preflight(None, sources=True, policy=policy)[HOLDOUT]
    assert decision(empty[HOLDOUT]) == ("GHOST", "low") and "unmeasured" in empty[HOLDOUT].note
    assert decision(empty[POWER]) == ("GHOST", "low")
    assert "will not execute" in empty[POWER].note and "adequate" not in empty[POWER].note
    assert decision(empty[SPLIT]) == ("UNRESOLVED", "high")


def test_source_gate_alias_other_holdouts_keep_their_findings():
    row = {"id": "e", "input": "evaluation", "metadata": {"source_groups": ["q"]}}
    policy = TrapPolicy(min_test_items_high=0)
    for items, sources, total in (([row], True, 21), ([row], False, 21), ([], False, 20)):
        report = preflight(items, sources=sources, policy=policy)
        assert decision(report[HOLDOUT]) == ("GHOST", "low")
        assert report[HOLDOUT].note == PROVIDED
        assert report[POWER].note == f"Dataset size {total} adequate for Pearson power."
