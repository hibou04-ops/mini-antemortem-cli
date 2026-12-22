# SPDX-License-Identifier: Apache-2.0
"""Strict files may use only JSON whitespace outside a value."""

import json

import pytest

from mini_antemortem_cli._vendor import Dataset
from mini_antemortem_cli.cli import main

# str.strip() removes every one of these. JSON allows none of them between tokens.
SEPARATORS = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x1f", "\x85", "\xa0", "\u2028", "\u3000"]
SOURCE = ["--require-source-disjoint"]
TYPED = ["--input-kind", "text"]
GATE = ["--fail-on-severity", "high"]

each_separator = pytest.mark.parametrize("sep", SEPARATORS, ids=lambda sep: f"U+{ord(sep):04X}")

CONTENTS = {
    "train": {"id": "a", "input": "apple", "metadata": {"source_groups": ["p"]}},
    "test": {"id": "b", "input": "orange", "metadata": {"source_groups": ["q"]}},
    "rubric": {"dimensions": [{"name": "quality", "description": "Clear", "weight": 1}]},
    "variants": {"system_prompts": ["Summarize", "List steps"]},
    "policy": {"min_test_items_high": 1, "min_total_items_medium": 2},
}


def write(path, text):
    path.write_bytes(text.encode("utf-8"))  # Keep the line endings exactly as given.


@pytest.fixture
def files(tmp_path):
    paths = {name: tmp_path / name for name in CONTENTS}
    for name, path in paths.items():
        write(path, json.dumps(CONTENTS[name]))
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


@each_separator
@pytest.mark.parametrize("layout", [
    "\n{sep}{row}\n", "\n{row}{sep}\n", "{row}\n{sep}\n", "\n \t{sep} {row}\n",
], ids=["leading", "trailing", "standalone", "inside-json-whitespace"])
@pytest.mark.parametrize("name", ["train", "test"])
def test_strict_rows_refuse_other_separators(check, files, name, layout, sep):
    path = files[name]
    plain = Dataset.from_jsonl(path)
    expected = check(*GATE)
    assert expected[0] == 0

    write(path, layout.format(sep=sep, row=json.dumps(CONTENTS[name])))
    for mode in (SOURCE, TYPED):
        code, out, err = check(*mode, *GATE)
        assert (code, out) == (2, "")
        assert err.startswith(f"error: {name} dataset") and f"{path}:2 - not valid JSON" in err
        assert err.count("\n") == 1 and sep not in err
    with pytest.raises(ValueError, match="not valid JSON"):
        Dataset.from_jsonl(path, reject_duplicate_keys=True)

    # The default loader still trims them.
    assert check(*GATE) == expected
    assert Dataset.from_jsonl(path) == plain


@each_separator
@pytest.mark.parametrize("name", ["rubric", "variants", "policy"])
def test_strict_configuration_refuses_other_separators(check, files, name, sep):
    body = json.dumps(CONTENTS[name])
    for text in (sep + body, body + sep):
        write(files[name], text)
        for mode in (SOURCE, TYPED):
            code, out, err = check(*mode, *GATE)
            assert (code, out) == (2, "")
            assert err.startswith(f"error: {name}") and "JSONDecodeError" in err


@pytest.mark.parametrize("mode", [[], SOURCE, TYPED], ids=["default", "source", "typed"])
def test_json_whitespace_and_blank_lines_are_accepted(check, files, mode):
    expected = check(*mode, *GATE)
    assert expected[0] == 0
    for name, path in files.items():
        write(path, "\n \t \r\n\r\t " + json.dumps(CONTENTS[name]) + " \t\r\n\r\n \t")
    assert check(*mode, *GATE) == expected


@pytest.mark.parametrize("strict", [False, True], ids=["default", "strict"])
def test_whitespace_inside_a_string_is_preserved(check, files, strict):
    edge = "".join(SEPARATORS) + " \t"
    value = f"{edge}pear{edge}plum{edge}"
    # Control characters are escaped here. The other separators stay literal.
    row = json.dumps({**CONTENTS["train"], "input": value}, ensure_ascii=False)
    assert "\u2028" in row and "\x1e" not in row
    write(files["train"], row + "\n")
    dataset = Dataset.from_jsonl(files["train"], reject_duplicate_keys=strict)
    assert [item.input for item in dataset] == [value]
    code, out, err = check(*(SOURCE if strict else []), *GATE)
    assert code == 0 and not err and len(json.loads(out)["findings"]) == 11
