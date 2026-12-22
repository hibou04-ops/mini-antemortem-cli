# SPDX-License-Identifier: Apache-2.0
"""Unusual but valid inputs must not leak warnings, tracebacks or wrong notes."""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from mini_antemortem_cli.cli import main
from mini_antemortem_cli.traps import TrapPolicy, _split_key

DEPTH = 100_000


@pytest.fixture
def files(tmp_path):
    contents = {
        "train": {"id": "a", "input": "apple"},
        "test": {"id": "b", "input": "orange"},
        "rubric": {"dimensions": [{"name": "quality", "description": "Clear", "weight": 1}]},
        "variants": {"system_prompts": ["Summarize", "List steps"]},
    }
    paths = {}
    for name, data in contents.items():
        paths[name] = tmp_path / name
        paths[name].write_text(json.dumps(data) + "\n", encoding="utf-8")
    return paths


def arguments(files, *options):
    args = ["check", "--target-provider", "openai", "--judge-provider", "anthropic", "--json"]
    for name, path in files.items():
        args += ["--" + name, str(path)]
    return [*args, *options]


def finding(output, trap_id):
    result, = [f for f in json.loads(output)["findings"] if f["trap_id"] == trap_id]
    return result


@pytest.mark.parametrize("left,right", [
    ("x is 0", "x  is 0"),
    ("1()", "1( )"),
    (r"'\d'", r"'\\d'"),
    ("1if x else y", "1 if x else y"),
])
def test_source_gate_alias_warning_expression_stays_comparable(left, right):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        key = _split_key(left, "python-expr")
        assert key is not None and key == _split_key(right, "python-expr")
        # The caller's own filter still applies to the same text afterwards.
        with pytest.raises(SyntaxError):
            compile(left, "<own>", "eval")


@pytest.mark.parametrize("action", ["default", "error"])
def test_source_gate_alias_expression_warnings_never_reach_stderr(files, tmp_path, action):
    # Pytest intercepts warnings in this process, so inspect a real child's stderr.
    for name, inputs in (("train", ["x is 0", r"'\d'"]), ("test", ["x  is 0", r"'\\d'"])):
        rows = [{"id": f"{name}-{i}", "input": text} for i, text in enumerate(inputs)]
        files[name].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    src = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys, warnings; sys.path.insert(0, sys.argv[1]); "
        "from mini_antemortem_cli.cli import main; "
        "warnings.simplefilter(sys.argv[2]); sys.exit(main(sys.argv[3:]))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", code, str(src), action,
         *arguments(files, "--input-kind", "python-expr")],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=60,
    )
    assert (result.returncode, result.stderr) == (0, "")
    split = finding(result.stdout, "train_test_id_overlap")
    assert (split["label"], split["severity"]) == ("REAL", "blocker")
    assert split["note"].startswith("2 test input(s)")


@pytest.mark.parametrize("content,detail", [
    (b"", "JSONDecodeError"),
    (b"{", "JSONDecodeError"),
    (b"\xff", "utf-8"),
    (b'{"min_test_items_high":' + b"[" * 50 + b"]" * 50 + b"}", "non-negative integer"),
    (b"[" * DEPTH + b"]" * DEPTH, "JSON nesting too deep"),
    (b'{"a":' * DEPTH + b"1" + b"}" * DEPTH, "JSON nesting too deep"),
], ids=["empty", "malformed", "encoding", "nested-value", "deep-array", "deep-object"])
def test_source_gate_alias_bad_policy_is_one_line_usage_error(
    files, tmp_path, capsys, content, detail
):
    policy = tmp_path / "policy.json"
    policy.write_bytes(content)
    # An active gate must not turn a configuration error into exit 1.
    options = ["--policy", str(policy), "--fail-on-severity", "high"]
    assert main(arguments(files, *options)) == 2
    captured = capsys.readouterr()
    assert not captured.out and "Traceback" not in captured.err
    assert captured.err.startswith("error: policy file") and detail in captured.err
    assert captured.err.count("\n") == 1 and captured.err.endswith("\n")


def test_source_gate_alias_deep_policy_is_a_value_error_in_python(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text("[" * DEPTH + "]" * DEPTH, encoding="utf-8")
    with pytest.raises(ValueError, match="JSON nesting too deep"):
        TrapPolicy.from_json_file(policy)


def test_source_gate_alias_empty_selection_reports_zero_selected(files, capsys):
    def leakage(*options):
        assert main(arguments(files, *options)) == 0
        result = finding(capsys.readouterr().out, "few_shot_leakage_into_test")
        return (result["label"], result["severity"]), result["note"]

    none_selected = "--selected-few-shot-indices"
    no_pool = (("GHOST", "low"), "No few-shot examples in variants; no leakage path.")
    assert leakage() == leakage(none_selected) == no_pool

    variants = json.loads(files["variants"].read_text(encoding="utf-8"))
    variants["few_shot_examples"] = [
        {"input": "orange", "output": "fruit"}, {"input": "chair", "output": "object"},
    ]
    files["variants"].write_text(json.dumps(variants), encoding="utf-8")
    assert leakage()[0] == leakage(none_selected, "0")[0] == ("REAL", "high")
    decision, note = leakage(none_selected)
    assert decision == ("GHOST", "low")
    assert note.startswith("0 of 2 few-shot example(s) selected")
    assert "No few-shot examples in variants" not in note
