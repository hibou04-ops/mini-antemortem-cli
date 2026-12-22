# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Kyunghoon Gwak
# Vendored from omegaprompt 27e23788990a1ea951525a401a1cb6a880e83948.
# Retained local contracts only; see NOTICE for source and modifications.
# Local addition: opt-in strict decoding, which rejects duplicate keys and
# non-finite numbers. Other local loaders share it through strict_json.
"""Dataset contract.

A dataset is a list of items, each with a stable ``id``, an ``input`` the
target model sees, an optional ``reference`` the judge may consult, and
free-form ``metadata``. The file format is JSON Lines: one item per line.

v1.0 change: ``input`` is still a string (most prompt calibrations are
text-in / text-out), but ``metadata`` gains a conventional ``modality`` key
that reporters and rule-judges may consult (``text`` / ``code`` / ``tool_call``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class _StrictJSONError(ValueError):
    """Strict decoding refused the document. The message never quotes its content."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject repeated keys before the JSON decoder discards earlier evidence."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _StrictJSONError("duplicate JSON key")
        result[key] = value
    return result


def _finite_number(token: str) -> float:
    """Reject NaN and Infinity, and literals such as 1e999 that overflow to them."""
    value = float(token)
    if not math.isfinite(value):
        raise _StrictJSONError("non-finite JSON number")
    return value


def strict_json(text: str) -> object:
    """Decode JSON, rejecting duplicate keys and non-finite numbers at any depth."""
    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_finite_number,
        parse_float=_finite_number,
    )


class DatasetItem(BaseModel):
    """A single calibration example."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1, description="Input given to the target model.")
    reference: str | None = Field(
        default=None,
        description="Optional reference / expected output for the judge.",
    )
    metadata: dict = Field(default_factory=dict)


class Dataset(BaseModel):
    """A set of ``DatasetItem`` s loaded from a JSONL file."""

    items: list[DatasetItem]

    @classmethod
    def from_jsonl(cls, path: str | Path, *, reject_duplicate_keys: bool = False) -> Dataset:
        """Read JSONL once.

        ``reject_duplicate_keys=True`` selects strict decoding, which also
        rejects non-finite numbers. Both rules apply at any depth. Around a row
        it accepts JSON whitespace only. The default also trims other Unicode
        whitespace.
        """
        decode = strict_json if reject_duplicate_keys else json.loads
        whitespace = " \t\r\n" if reject_duplicate_keys else None
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found: {p}")
        items: list[DatasetItem] = []
        with p.open("r", encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip(whitespace)
                if not line:
                    continue
                try:
                    payload = decode(line)
                except _StrictJSONError as exc:
                    raise ValueError(f"line {lineno} - {exc}") from exc
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{p}:{lineno} - not valid JSON: {exc.msg}") from exc
                except RecursionError as exc:
                    if not reject_duplicate_keys:
                        raise
                    raise ValueError(f"line {lineno} - JSON nesting too deep") from exc
                try:
                    items.append(DatasetItem.model_validate(payload))
                except Exception as exc:
                    raise ValueError(f"{p}:{lineno} - schema invalid: {exc}") from exc
        if not items:
            raise ValueError(f"{p} contained zero items (empty or blank-only lines).")
        ids = [it.id for it in items]
        if len(set(ids)) != len(ids):
            if reject_duplicate_keys:
                raise ValueError("Dataset has duplicate ids (values withheld)")
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"{p} has duplicate ids: {dupes}")
        return cls(items=items)

    @classmethod
    def from_items(cls, items: Iterable[DatasetItem | dict]) -> Dataset:
        """Build a Dataset from in-memory items.

        Mirrors ``from_jsonl`` invariants: duplicate ids and empty input
        are rejected here, not silently accepted. Reviewer P1 #9 — the
        downstream walk-forward path keys per-item scores by id, so a
        duplicate would silently overwrite the earlier item's score and
        bias KC-4 / the gap calculation.
        """
        parsed: list[DatasetItem] = []
        for it in items:
            if isinstance(it, DatasetItem):
                parsed.append(it)
            else:
                parsed.append(DatasetItem.model_validate(it))
        if not parsed:
            raise ValueError("Dataset.from_items received zero items.")
        ids = [it.id for it in parsed]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"Dataset has duplicate ids: {dupes}")
        return cls(items=parsed)

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)
