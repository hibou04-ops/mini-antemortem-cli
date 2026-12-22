# SPDX-License-Identifier: Apache-2.0
"""Run with python examples/source_split.py from an installed source checkout."""

from mini_antemortem_cli.catalog_split import split_catalog


def main() -> None:
    catalog = [
        {"source_id": "faq", "rows": [{"id": "q", "input": "Reset password"}]},
        {"source_id": "guide", "rows": [
            {"id": "step", "input": "Open inbox"},
            {"id": "link", "input": "Follow link"},
        ]},
        {"source_id": "mirror", "rows": [{"id": "again", "input": " Open\tinbox "}]},
    ]
    copy = {"child_id": "copy", "parent_ids": ["q"], "separator": ""}
    rows = split_catalog(catalog, [copy], test_size=2)
    texts = split_catalog(catalog, [copy], test_size=2, size_unit="unique_text")

    # The copy fills a two-row budget but adds no new text.
    assert [r["id"] for r in rows["test"]] == ["copy", "q"]
    assert [r["id"] for r in texts["test"]] == ["again", "link", "step"]
    assert texts["test_representatives"] == ["again", "link"]
    assert texts["train_representatives"] == ["copy"]
    assert rows["gap"] == texts["gap"] == 0
    assert len(texts["train"]) + len(texts["test"]) == 5
    print("rows:", [r["id"] for r in rows["test"]])
    print("unique_text:", len(texts["test"]), "rows,", texts["test_representatives"])

    # The mirror already matches the guide. Joining FAQ and guide now
    # connects the entire catalog, leaving no independent side to return.
    card = {"child_id": "card", "parent_ids": ["q", "link"], "separator": " "}
    try:
        split_catalog(catalog, [copy, card], test_size=2, size_unit="unique_text")
    except ValueError as exc:
        assert str(exc) == "No nonempty disjoint split is possible."
        print("refused:", exc)
    else:
        raise AssertionError("The connected catalog was split")


if __name__ == "__main__":
    main()
