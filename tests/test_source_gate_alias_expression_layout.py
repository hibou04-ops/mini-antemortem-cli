# SPDX-License-Identifier: Apache-2.0
"""Whitespace trimming must not turn an invalid Python expression into a valid one."""

import json
import warnings

import pytest

from mini_antemortem_cli.cli import main
from mini_antemortem_cli.traps import _split_key

SPLIT = "train_test_id_overlap"
SOURCE = ["--require-source-disjoint"]
GATE = ["--fail-on-severity", "high"]
BLOCK = ("REAL", "blocker")
REVIEW = ("UNRESOLVED", "high")
CLEAR = ("GHOST", "low")

# The expression starts on a later line and is indented there.
INDENTED = [
    "\n    2", "\n 2", "\n\t2", "\r\n    2", "\r    2", "\n\n    2\n",
    "  \n    2", "    \n    2", "# note\n    2", "\n    (\n2\n)",
]
# Spaces and tabs at the outer edges, blank lines and comments do not affect the value.
EQUIVALENT = [
    "    2", "\t2", " \t2\t ", "\n2", "\r\n2\r\n", "\r2\r", "\n\n2\n\n", "  \n\t\n2",
    "2\n    ", "2\n \t\n", "    \n2\n    ", "# note\n2", "2  # note\n", "\n(\n    2\n)\n",
]


def key(text):
    return _split_key(text, "python-expr")


@pytest.mark.parametrize("text", INDENTED, ids=repr)
def test_indented_later_line_has_no_key(text):
    assert key(text) is None


@pytest.mark.parametrize("text", EQUIVALENT, ids=repr)
def test_harmless_layout_keeps_the_same_key(text):
    assert key("2") is not None
    assert key(text) == key("2")


@pytest.mark.parametrize("left,right", [
    ("(1 +\n    2)", "1 + 2"),
    ("f(\n    1,\n\t2\n)", "f(1, 2)"),
    ("[\r\n  1,\r\n  2]\r\n", "[1, 2]"),
    ("'''\n    2'''", r"'\n    2'"),
    (" '  a  ' ", "'  a  '"),
], ids=repr)
def test_multiline_brackets_and_exact_strings_stay_comparable(left, right):
    assert key(left) is not None
    assert key(left) == key(right)


@pytest.mark.parametrize("left,right", [
    ("'  a  '", "'a'"),
    ("'\\n2'", "'2'"),
    ("'''\n    2'''", "'''\n2'''"),
    ("'''2\n'''", "'''2'''"),
], ids=repr)
def test_whitespace_inside_a_string_still_distinguishes_inputs(left, right):
    assert None not in (key(left), key(right))
    assert key(left) != key(right)


@pytest.mark.parametrize("text", [
    "", " \t", "\n", "\n    ", "(", "1\n2", "1\n    + 2", "x = 1", "\nimport os\n",
], ids=repr)
def test_blank_incomplete_and_statement_inputs_have_no_key(text):
    assert key(text) is None


@pytest.mark.parametrize("padding", [" ", "\n"], ids=repr)
def test_length_limit_counts_the_untrimmed_text(padding):
    assert key(padding * 255 + "2") == key("2" + padding * 255) == key("2") is not None
    assert key(padding * 256 + "2") is None
    assert key("2" + padding * 256) is None


@pytest.mark.parametrize("action", ["always", "error"])
def test_multiline_expression_warnings_stay_silent(action):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(action)
        assert key("\nx is 0\n") == key("(x\n    is 0)") == key("x is 0") is not None
        assert key("\n    x is 0") is None
    assert not caught


def test_other_kinds_keep_their_line_rules():
    for kind in ("legacy", "text"):
        assert _split_key("\n    2", kind) == _split_key("2", kind) is not None
    for kind in ("fixed", "tsv"):
        assert _split_key("\n    2", kind) is None
        assert _split_key("    2\n", kind) == "    2"


@pytest.fixture
def check(tmp_path, capsys):
    """Run the real CLI on two rows in a configuration that otherwise passes the gate."""
    def invoke(train, test, *options, kind="python-expr", ids=("a", "b"), groups=("p", "q")):
        contents = {
            "rubric": {"dimensions": [{"name": "quality", "description": "Clear", "weight": 1}]},
            "variants": {"system_prompts": ["Summarize", "List steps"]},
            "policy": {"min_test_items_high": 1, "min_total_items_medium": 2},
        }
        for name, text, row_id, group in zip(("train", "test"), (train, test), ids, groups):
            contents[name] = {"id": row_id, "input": text, "metadata": {"source_groups": [group]}}
        args = ["check", "--target-provider", "openai", "--judge-provider", "anthropic",
                "--input-kind", kind, "--json"]
        for name, data in contents.items():
            path = tmp_path / name
            path.write_text(json.dumps(data) + "\n", encoding="utf-8")
            args += ["--" + name, str(path)]
        code = main([*args, *options])
        captured = capsys.readouterr()
        assert not captured.err
        findings = json.loads(captured.out)["findings"]
        assert len(findings) == 11
        split, = [f for f in findings if f["trap_id"] == SPLIT]
        return code, (split["label"], split["severity"]), split["note"]

    return invoke


@pytest.mark.parametrize("text", INDENTED, ids=repr)
def test_cli_gate_holds_an_indented_later_line(check, text):
    for train, test in (("1", text), (text, "1")):
        for mode in (SOURCE, []):
            code, decision, note = check(train, test, *mode, *GATE)
            assert (code, decision) == (1, REVIEW)
            assert "cannot be compared" in note
    assert check("1", text, *SOURCE)[:2] == (0, REVIEW)


@pytest.mark.parametrize("text", EQUIVALENT, ids=repr)
def test_cli_gate_compares_harmless_layout(check, text):
    assert check("1", text, *SOURCE, *GATE)[:2] == (0, CLEAR)
    assert check("2", text, *SOURCE, *GATE)[:2] == (1, BLOCK)


def test_cli_direct_evidence_still_blocks_an_invalid_expression(check):
    text = "\n    2"
    assert check(text, text, *SOURCE, *GATE)[:2] == (1, BLOCK)
    assert check("1", text, *SOURCE, *GATE, groups=("p", "p"))[:2] == (1, BLOCK)
    assert check("1", text, *SOURCE, *GATE, ids=("a", "a"))[:2] == (1, BLOCK)


def test_cli_paired_mode_needs_a_valid_expression(check):
    paired = ["--validation-mode", "paired"]
    assert check("2", "\n2\n", *paired, ids=("a", "a"))[1] == ("UNRESOLVED", "medium")
    assert check("\n    2", "\n    2", *paired, ids=("a", "a"))[1] == BLOCK


def test_cli_multiline_expression_is_never_executed(check, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = "\n(\n    open('marker', 'w')\n)\n"
    assert check("1", text, *SOURCE, *GATE)[:2] == (0, CLEAR)
    assert not (tmp_path / "marker").exists()


@pytest.mark.parametrize("kind,expected", [
    ("legacy", (0, CLEAR)), ("text", (0, CLEAR)), ("fixed", (1, REVIEW)), ("tsv", (1, REVIEW)),
])
def test_cli_other_kinds_keep_their_decisions(check, kind, expected):
    assert check("1", "\n    2", *SOURCE, *GATE, kind=kind)[:2] == expected
