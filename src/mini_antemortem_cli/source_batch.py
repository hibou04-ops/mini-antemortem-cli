"""Attach declared groups while generating a batch of derivatives. No I/O."""

from graphlib import CycleError, TopologicalSorter

from copy import deepcopy
import math

from mini_antemortem_cli.traps import _SOURCE_GROUP


def _check_json(value):
    if type(value) is dict:
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError("non-string key")
            _check_json(v)
    elif type(value) is list:
        for v in value:
            _check_json(v)
    elif value is not None and type(value) not in (str, int, bool):
        if type(value) is not float or not math.isfinite(value):
            raise ValueError("expected finite JSON data")


def _codes(values):
    if (
        type(values) is not list
        or not values
        or any(type(v) is not str or not _SOURCE_GROUP.fullmatch(v) for v in values)
    ):
        raise ValueError("source declaration incomplete")
    return set(values)


def carry_sources(child, parents):
    """Copy a new row, retaining all declared parent groups. Never infer an unknown origin."""
    if type(child) is not dict or type(parents) is not list or not parents:
        raise ValueError("require a row and known parents")
    union = set()
    for row in parents:
        if type(row) is not dict or type(row.get("metadata")) is not dict:
            raise ValueError("missing parent metadata")
        union.update(_codes(row["metadata"].get("source_groups")))
    meta = child.get("metadata", {})
    if type(meta) is not dict:
        raise ValueError("invalid child metadata")
    if "source_groups" in meta and _codes(meta["source_groups"]) != union:
        raise ValueError("conflicting child declaration")
    # A Python caller can reuse the metadata dict in another field. Copy it
    # separately so inherited groups and later edits stay local to metadata.
    row = deepcopy({**child, "metadata": None})
    row["metadata"] = deepcopy(meta)
    row["metadata"]["source_groups"] = sorted(union)
    return row


def _id(value):
    if type(value) is not str or not value.strip():
        raise ValueError("Expected a nonblank row ID.")
    return value


def _index(rows):
    result = {}
    for row in rows:
        if type(row) is not dict:
            raise ValueError("Expected a row object.")
        key = _id(row.get("id"))
        if key in result:
            raise ValueError("Duplicate row ID.")
        result[key] = row
    return result


def carry_batch(roots, children, links):
    """Return copies in child order, or raise ValueError without returning a partial batch.

    Supply three nonempty JSON arrays. Every root has an id and declared
    metadata.source_groups. Each link is {"child_id": "c", "parent_ids": ["p"]}.
    IDs are unique across roots and children. Parents may be other children.
    Links must come from the generation process. A wrong but valid parent ID
    or an omitted parent cannot be detected from the ID graph alone.
    """
    if any(type(v) is not list or not v for v in (roots, children, links)):
        raise ValueError("Expected nonempty roots, children and links.")
    try:
        _check_json([roots, children, links])
        resolved = _index(roots)
        targets = _index(children)
        if resolved.keys() & targets.keys():
            raise ValueError("Root and child IDs overlap.")
        for root in roots:
            carry_sources({}, [root])  # Reject undeclared roots, even when unused.
        graph = {}
        for link in links:
            if type(link) is not dict or set(link) != {"child_id", "parent_ids"}:
                raise ValueError("Expected one child and a list of parents.")
            key = _id(link["child_id"])
            parents = link["parent_ids"]
            if key not in targets or key in graph:
                raise ValueError("Unknown or repeated child link.")
            if type(parents) is not list or not parents:
                raise ValueError("Expected at least one parent.")
            for ref in parents:
                if _id(ref) not in resolved and ref not in targets:
                    raise ValueError("Unknown parent.")
            if len(set(parents)) != len(parents):
                raise ValueError("Repeated parent reference.")
            graph[key] = parents
        if graph.keys() != targets.keys():
            raise ValueError("Missing child link.")
        for key in TopologicalSorter(graph).static_order():
            if key in targets:
                resolved[key] = carry_sources(
                    targets[key], [resolved[ref] for ref in graph[key]]
                )
        return [resolved[key] for key in targets]
    except CycleError:
        raise ValueError("Cyclic source links.") from None
    except RecursionError:
        raise ValueError("Unsupported row nesting.") from None
