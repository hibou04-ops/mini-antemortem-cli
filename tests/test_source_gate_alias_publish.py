# SPDX-License-Identifier: Apache-2.0
"""The publish workflow must handle its release tag as data and build that tag."""

import re
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "publish.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")


def run_scripts():
    """Return every shell body, including inline Python, without a YAML dependency."""
    lines = TEXT.splitlines()
    scripts = []
    for index, line in enumerate(lines):
        if not re.match(r" *(?:- )?run:", line):
            continue
        column = line.index("run:")
        body = [line[column:]]
        for following in lines[index + 1:]:
            if following.strip() and len(following) - len(following.lstrip()) <= column:
                break
            body.append(following)
        scripts.append("\n".join(body))
    return scripts


def test_source_gate_alias_publish_scripts_contain_no_expressions():
    scripts = run_scripts()
    assert any("GITHUB_OUTPUT" in s for s in scripts)
    assert any("VERSION_AGREEMENT_OK" in s for s in scripts)
    assert [s for s in scripts if "${{" in s] == []


def test_source_gate_alias_publish_event_data_enters_only_through_env():
    uses = re.findall(r"^ *(\S.*\$\{\{ *(?:inputs|github)\b.*)$", TEXT, re.M)
    assert uses == [
        "EVENT_NAME: ${{ github.event_name }}",
        "EVENT_REF: ${{ github.ref }}",
        "INPUT_TAG: ${{ inputs.release_tag }}",
    ]
    step = TEXT.split("- name: Resolve release ref\n", 1)[1].split("\n\n", 1)[0]
    env, script = step.split("        run: |\n", 1)
    assert "        env:\n" in env and all(use in env for use in uses)
    assert 'release_tag="${INPUT_TAG}"' in script
    assert 'release_tag="${EVENT_REF#refs/tags/}"' in script
    # Nothing is exported before the shape check can stop the job.
    assert script.index("=~") < script.index("exit 1") < script.index("GITHUB_OUTPUT")


@pytest.mark.parametrize("tag,accepted", [
    ("v1.2.3", True),
    ("v0.12.0", True),
    ("v10.20.30", True),
    ('"v1.2.3"', False),
    ("'v1.2.3'", False),
    (" v1.2.3", False),
    ("v1.2.3 ", False),
    ("v1.2.3\n", False),
    ("v1.2.3\nrelease_tag=v9.9.9", False),
    ("v1.2.3$(id)", False),
    ("v1.2.3-rc1", False),
    ("v1.2.3.4", False),
    ("v1.2", False),
    ("1.2.3", False),
    ("refs/tags/v1.2.3", False),
    ("refs/heads/v1.2.3", False),
    ("", False),
])
def test_source_gate_alias_publish_tag_shape_is_exact(tag, accepted):
    pattern, = re.findall(r'"\$\{release_tag\}" =~ (\S+) \]\]', TEXT)
    # Bash matches $ only at the very end, which fullmatch reproduces.
    assert bool(re.fullmatch(pattern, tag)) is accepted


def test_source_gate_alias_publish_checkout_uses_the_full_tag_ref():
    assert TEXT.count("actions/checkout@") == 1
    assert re.findall(r"^ +ref: (.+)$", TEXT, re.M) == [
        "refs/tags/${{ steps.release-ref.outputs.release_tag }}"
    ]


def test_source_gate_alias_publish_trigger_stays_manual():
    triggers = TEXT.split("\non:\n", 1)[1].split("\npermissions:\n", 1)[0]
    assert re.findall(r"^  (\w+):", triggers, re.M) == ["workflow_dispatch"]
