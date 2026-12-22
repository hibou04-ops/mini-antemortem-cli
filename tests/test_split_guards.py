# SPDX-License-Identifier: Apache-2.0
"""Data and option conflicts must not silently erase split evidence."""

import json
from pathlib import Path

import pytest

from mini_antemortem_cli.cli import main
from mini_antemortem_cli.source_batch import carry_batch, carry_sources


def test_inheritance_is_local_to_metadata_even_with_shared_containers():
    root = {"id": "a", "metadata": {"source_groups": ["guide"]}}
    shared = {"tags": ["example"]}
    child = {"id": "b", "metadata": shared, "display": shared}
    link = {"child_id": "b", "parent_ids": ["a"]}
    for row in (carry_sources(child, [root]), *carry_batch([root], [child], [link])):
        assert row["metadata"]["source_groups"] == ["guide"]
        row["metadata"]["tags"].clear()
        assert row["display"] == shared == {"tags": ["example"]}


def test_join_cannot_drop_one_inherited_source():
    roots = [{"id": k, "metadata": {"source_groups": [k]}} for k in ("a", "b")]
    child = {"id": "c", "metadata": {"source_groups": ["a"]}}
    with pytest.raises(ValueError, match="conflicting child declaration"):
        carry_batch(roots, [child], [{"child_id": "c", "parent_ids": ["a", "b"]}])


@pytest.fixture
def command(tmp_path):
    config = Path(__file__).resolve().parents[1] / "examples" / "demo_config"
    args = ["check", "--target-provider", "local", "--judge-provider", "offline", "--json"]
    for side, text in (("train", "first"), ("test", "second")):
        path = tmp_path / side
        row = {"id": side, "input": text, "metadata": {"source_groups": ["shared"]}}
        path.write_text(json.dumps(row), encoding="utf-8")
        args.extend(["--" + side, str(path)])
    return args + ["--rubric", str(config / "rubric.json"),
                   "--variants", str(config / "variants.json")]


@pytest.mark.parametrize("side", ["train", "test"])
def test_typed_split_cannot_hide_a_match_behind_a_duplicate_key(
    command, side, tmp_path, capsys
):
    match = "second" if side == "train" else "first"
    (tmp_path / side).write_text(
        '{"id":"new","input":"' + match + r'","in\u0070ut":"replacement"}',
        encoding="utf-8",
    )
    assert main(command) == 0  # Historical decoder remains available.
    capsys.readouterr()
    assert main(command + ["--input-kind", "text"]) == 2
    output = capsys.readouterr()
    assert not output.out and "line 1 - duplicate JSON key" in output.err
    assert "replacement" not in output.err


@pytest.mark.parametrize("options", [
    ["--validation-mode", "paired", "--validation-mode", "auto"],
    ["--input-kind", "tsv", "--input-kind", "legacy"],
    ["--fail-on-severity", "high", "--fail-on-severity", "blocker"],
    ["--fail-on-label", "REAL", "--fail-on-label", "NEW", "--fail-on-blocker"],
])
def test_contradictory_source_options_fail_before_reporting(command, capsys, options):
    assert main(command + options + ["--require-source-disjoint"]) == 2
    result = capsys.readouterr()
    assert not result.out and options[0] in result.err


def test_equivalent_source_options_keep_the_gate(command, capsys):
    options = ["--require-source-disjoint", "--validation-mode", "disjoint",
               "--fail-on-severity", "blocker", "--input-kind", "text"]
    assert main(command + options * 2 + [
        "--fail-on-label", "REAL,UNRESOLVED", "--fail-on-label", " unresolved,real",
    ]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCK"


@pytest.mark.parametrize("directory", [True, False])
def test_unreadable_file_or_oversized_policy_number_is_configuration_error(
    command, tmp_path, capsys, directory
):
    path = tmp_path if directory else tmp_path / "policy.json"
    if not directory:
        path.write_text(json.dumps({"near_duplicate_jaccard": 10**400}), encoding="utf-8")
    assert main(command + ["--policy", str(path)]) == 2
    result = capsys.readouterr()
    assert not result.out and "policy" in result.err and "Traceback" not in result.err
