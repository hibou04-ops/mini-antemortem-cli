# SPDX-License-Identifier: Apache-2.0
"""Check the source distribution inputs without needing a build frontend."""

from scripts.repo_facts import ROOT, project_facts, read_pyproject


def test_sdist_carries_the_changelog_and_files_used_by_packaged_checks():
    manifest = read_pyproject()["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    version = project_facts().version
    for name in (
        "CHANGELOG.md",
        f"docs/releases/v{version}.md",
        "examples/source_split.py",
        ".github/workflows/publish.yml",
    ):
        path = ROOT / name
        assert path.is_file()
        assert any(path.is_relative_to(ROOT / entry) for entry in manifest), name


def test_release_notes_and_generated_install_use_the_project_version():
    facts = project_facts()
    tag = f"v{facts.version}"
    notes = f"docs/releases/{tag}.md"
    url = read_pyproject()["project"]["urls"]["Release notes"]
    assert url == f"https://github.com/{facts.repository_name}/blob/{tag}/{notes}"
    assert facts.install_command == f"pip install {facts.distribution_name}=={facts.version}"
    assert facts.install_command in (ROOT / notes).read_text(encoding="utf-8")
