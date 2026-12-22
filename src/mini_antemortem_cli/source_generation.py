# SPDX-License-Identifier: Apache-2.0
"""Construct dataset derivatives and inherit declared sources in one operation."""

import json
from collections.abc import Callable
from copy import deepcopy
from graphlib import CycleError, TopologicalSorter

from mini_antemortem_cli._vendor.dataset import DatasetItem
from mini_antemortem_cli.source_batch import _check_json, _id, _index, carry_sources


def _validate_json(value):
    try:
        _check_json(value)
        # The dataset will be written as UTF-8 JSONL. Reject unpaired surrogates.
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Expected finite, UTF-8 JSON data.") from None


def _validate_item(row):
    try:
        item = DatasetItem.model_validate(row, strict=True)
    except ValueError:
        raise ValueError("Invalid dataset item.") from None
    if not item.input.strip():
        raise ValueError("Expected nonblank input.")


def _prepare(roots, plans):
    if type(roots) is not list or not roots or type(plans) is not list or not plans:
        raise ValueError("Expected nonempty root and plan lists.")
    _validate_json([roots, plans])
    resolved = _index(deepcopy(roots))
    for root in resolved.values():
        _validate_item(root)
        carry_sources({}, [root])
    graph = {}
    for plan in plans:
        if type(plan) is not dict or set(plan) != {"child_id", "parent_ids"}:
            raise ValueError("Expected one child ID and a list of parent IDs.")
        key = _id(plan["child_id"])
        if key in resolved or key in graph:
            raise ValueError("Duplicate child or root ID.")
        refs = plan["parent_ids"]
        if type(refs) is not list or not refs:
            raise ValueError("Expected at least one parent.")
        parents = tuple(_id(ref) for ref in refs)
        if len(set(parents)) != len(parents):
            raise ValueError("Repeated parent reference.")
        graph[key] = parents
    for parents in graph.values():
        if any(p not in resolved and p not in graph for p in parents):
            raise ValueError("Unknown parent.")
    try:
        order = list(TopologicalSorter(graph).static_order())
    except CycleError:
        raise ValueError("Cyclic source links.") from None
    return resolved, graph, order


def generate_batch(
    roots: list[dict],
    plans: list[dict],
    transform: Callable[[str, list[dict]], dict],
) -> list[dict]:
    """Generate derivatives in dependency order and return them in plan order.

    Each plan is {"child_id": "c", "parent_ids": ["p", "q"]}. A parent may
    be another planned child. Roots require complete metadata.source_groups.
    The trusted local transform(child_id, parents) receives copies of exactly
    those rows in the requested order. Return a dict with nonblank input and
    optional matching id, reference, metadata or other JSON fields.

    Sources are inherited from the selected rows before any callback edits.
    No partial batch is returned on error. Callback exceptions propagate, so
    use a pure transform without external inputs, side effects or private errors.
    This records declared ancestry, not whether each row was actually used or
    whether the roots were correctly labelled.
    """
    if not callable(transform):
        raise TypeError("Expected a callable transform.")
    try:
        resolved, graph, order = _prepare(roots, plans)
    except RecursionError:
        raise ValueError("Unsupported root nesting.") from None
    for key in order:
        if key not in graph:
            continue
        parents = [resolved[p] for p in graph[key]]
        try:
            copies = deepcopy(parents)
        except RecursionError:
            raise ValueError("Unsupported parent nesting.") from None
        fields = transform(key, copies)
        _validate_json(fields)
        if type(fields) is not dict or fields.get("id", key) != key:
            raise ValueError("Expected a row with the requested child ID.")
        try:
            row = carry_sources({**fields, "id": key}, parents)
        except RecursionError:
            raise ValueError("Unsupported child nesting.") from None
        _validate_item(row)
        resolved[key] = row
    return [resolved[key] for key in graph]
