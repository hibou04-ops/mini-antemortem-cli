# SPDX-License-Identifier: Apache-2.0
"""Analytical preflight (mini-antemortem adapter).

Reads the run configuration and emits classifications over a fixed set
of calibration-specific trap patterns. No API calls; all reasoning is
deterministic given the config.

The full antemortem-cli ``--domain calibration`` integration is a separate
project that uses an LLM to reason over the trap list against richer
evidence (vendor docs, prior-run artifacts, model cards). The in-process
version below covers the highest-signal traps with deterministic rules so
the core pipeline can stand alone.
"""

from __future__ import annotations

import ast
import json
import math
import re
import unicodedata
import warnings
from typing import Literal, Sequence
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from mini_antemortem_cli._vendor.dataset import Dataset, DatasetItem, strict_json
from mini_antemortem_cli._vendor.judge import JudgeRubric
from mini_antemortem_cli._vendor.params import PromptVariants
from mini_antemortem_cli._vendor.contracts import (
    AnalyticalFinding,
    PreflightSeverity,
)


# ---------------------------------------------------------------------------
# Reviewer P1 — TrapPolicy: extract previously-hardcoded thresholds.
#
# All policy fields are tuneable per call site. The defaults below match
# the pre-policy hardcoded values, so existing callers see identical
# behaviour. Pass a ``TrapPolicy(...)`` to ``analytical_preflight`` (or
# ``--policy policy.json`` on the CLI) to override per-domain.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrapPolicy:
    """Tuneable thresholds for the deterministic classifiers.

    Field-by-field meaning:

    - ``min_test_items_high``: test slice size below which Pearson power
      is too weak to trust (REAL/HIGH on small_sample_kc4_power).
    - ``min_total_items_medium``: total dataset size below which noise
      absorption is limited (REAL/MEDIUM on small_sample_kc4_power).
    - ``near_duplicate_jaccard``: max pairwise prompt Jaccard above
      which variants are flagged as near-duplicates.
    - ``length_uniform_min_jaccard``: when prompts have near-identical
      length (``length_span_small`` branch fires), additionally require
      pairwise Jaccard at or above this floor before emitting NEW.
      Below this floor the prompts are vocabulary-diverse enough that
      length uniformity alone is treated as benign. Default 0.30 keeps
      the historical behaviour for the existing flag-NEW tests
      (Jaccard ≈ 0.33 on "You are an assistant." vs "You are a helper.")
      while silencing the short-distinct-vocab false positive uncovered
      by ``benchmarks/false_positive/benign_cases.json`` (2026-05-28).
    - ``rubric_concentration_threshold``: per-dimension weight above
      which the rubric is judged single-axis-dominated.
    - ``small_budget_axis_limit``: number of rubric axes beyond which a
      SMALL judge output budget is at risk of truncation.
    - ``fail_on_missing_test``: whether the no-held-out-slice trap fires
      when ``test_dataset`` is None, or empty in a source check
      (defaults to True).
    - ``check_few_shot_leakage``: whether the few-shot-leakage trap compares
      few-shot example text against held-out dataset items (defaults to
      True). Disable for tasks where few-shot inputs are intentionally
      drawn from the eval distribution and that is acceptable.
    """

    min_test_items_high: int = 10
    min_total_items_medium: int = 20
    near_duplicate_jaccard: float = 0.70
    length_uniform_min_jaccard: float = 0.30
    rubric_concentration_threshold: float = 0.70
    small_budget_axis_limit: int = 5
    fail_on_missing_test: bool = True
    check_few_shot_leakage: bool = True

    def __post_init__(self) -> None:
        for name in ("min_test_items_high", "min_total_items_medium", "small_budget_axis_limit"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("near_duplicate_jaccard", "length_uniform_min_jaccard", "rubric_concentration_threshold"):
            value = getattr(self, name)
            # Bound arbitrary-size JSON integers before converting to float.
            if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number in [0, 1]")
        for name in ("fail_on_missing_test", "check_few_shot_leakage"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")

    @classmethod
    def from_json_file(
        cls, path: str | Path, *, reject_duplicate_keys: bool = False
    ) -> "TrapPolicy":
        """Read a policy object. The option matches ``Dataset.from_jsonl``."""
        decode = strict_json if reject_duplicate_keys else json.loads
        try:
            body = decode(Path(path).read_text(encoding="utf-8"))
        except RecursionError as exc:
            raise ValueError("JSON nesting too deep") from exc
        if not isinstance(body, dict):
            raise ValueError("policy must be a JSON object")
        unknown = sorted(set(body) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown policy field(s): {', '.join(unknown)}")
        return cls(**body)


_DEFAULT_POLICY = TrapPolicy()


# ----- Reviewer 4순위: canonicalization helpers -----


def _canonical_provider(name: str | None) -> str:
    """Lower-case, trim, normalize separators.

    Without this, ``OpenAI`` vs ``openai`` and ``azure_openai`` vs
    ``azure-openai`` would be different vendors to the self-agreement
    check, masking bias overlap.
    """
    if not name:
        return ""
    return str(name).strip().lower().replace("_", "-")


# Vendor families: providers that share underlying model weights or
# training data, so a self-agreement bias check should treat them as
# the same vendor for the purpose of "do they likely flatter each
# other's responses?". Conservative: only families where the public
# evidence is strong (azure-openai literally serves OpenAI models).
_PROVIDER_FAMILY: dict[str, str] = {
    "openai": "openai",
    "azure-openai": "openai",
    "azure": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "google": "google",
    "gemini": "google",
    "vertex": "google",
    "vertex-ai": "google",
}


# Reviewer P1 #6: routed / aggregator providers forward to a backend
# model that the user picked, but the family-collapse logic above can't
# tell which family the *served* model belongs to. Treating
# ``openrouter`` (etc.) as its own family hides self-agreement bias when
# the underlying served model is OpenAI on both sides.
#
# Conservative list: only aggregators where the public docs explicitly
# describe themselves as a router/proxy/gateway across multiple
# vendors. A dedicated single-vendor host (e.g. anthropic.com) is NOT
# in here; only multi-vendor routers.
_ROUTED_PROVIDERS: frozenset[str] = frozenset({
    "openrouter",
    "together",
    "together-ai",
    "fireworks",
    "fireworks-ai",
    "groq",
    "bedrock",  # AWS Bedrock fronts Anthropic/Cohere/Meta/etc.
    "perplexity",
    "deepinfra",
    "replicate",
    "litellm",
    "openllm",
})


def _provider_family(name: str | None) -> str:
    """Return the canonical family or the canonicalized name as-is."""
    canon = _canonical_provider(name)
    return _PROVIDER_FAMILY.get(canon, canon)


def _is_routed_provider(name: str | None) -> bool:
    """Did the user name a multi-vendor routing aggregator (OpenRouter et al.)?"""
    return _canonical_provider(name) in _ROUTED_PROVIDERS


def _canonical_budget(budget: object) -> str:
    """Reduce any reasonable budget representation to ``small | medium | large``.

    Pre-fix: ``judge_output_budget == "small"`` only matched lowercase
    string literals. ``OutputBudgetBucket.SMALL`` (enum), ``"SMALL"``,
    ``"OutputBudgetBucket.SMALL"`` all silently passed the check
    because none of them equalled ``"small"``.
    """
    if budget is None:
        return ""
    raw = str(getattr(budget, "value", budget)).strip().lower()
    # Handle ``OutputBudgetBucket.SMALL`` -> ``small``.
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw


# Reference-implying keywords (multi-language). When a rubric dimension
# description hits one of these, we treat the rubric as ground-truth-
# dependent — empty references then become a real trap rather than a
# benign self-contained rubric.
_REFERENCE_KEYWORDS: tuple[str, ...] = (
    "reference",
    "ground truth",
    "ground-truth",
    "expected output",
    "expected answer",
    "correct answer",
    "matches the",
    "compare to",
    "compared to",
    "정답",
    "기준답안",
    "참조",
)


def _rubric_implies_ground_truth(rubric: JudgeRubric) -> bool:
    """True when rubric text hints at a reference comparison.

    Scans both dimension descriptions/names AND hard gate
    descriptions/names. A rubric whose dimensions look self-contained
    but whose hard gate says "must match the reference exactly" is
    still ground-truth-dependent — an empty reference invalidates the
    rubric. Pre-fix this only checked dimensions and missed that case.
    """
    blobs: list[str] = []
    for dim in rubric.dimensions:
        blobs.append((dim.description or "").lower())
        blobs.append((getattr(dim, "name", "") or "").lower())
    for gate in rubric.hard_gates:
        blobs.append((getattr(gate, "description", "") or "").lower())
        blobs.append((getattr(gate, "name", "") or "").lower())
    haystack = " ".join(blobs)
    return any(kw in haystack for kw in _REFERENCE_KEYWORDS)


@dataclass(frozen=True)
class TrapPattern:
    """One reusable calibration trap pattern."""

    id: str
    hypothesis: str


CALIBRATION_TRAPS: tuple[TrapPattern, ...] = (
    TrapPattern(
        id="self_agreement_bias",
        hypothesis=(
            "Target and judge share a vendor; judge's biases overlap with the "
            "target, flattering same-vendor responses."
        ),
    ),
    TrapPattern(
        id="small_sample_kc4_power",
        hypothesis=(
            "Dataset is small enough that Pearson KC-4 has no statistical power; "
            "correlation threshold becomes a random pass/fail."
        ),
    ),
    TrapPattern(
        id="variants_homogeneous",
        hypothesis=(
            "System prompt variants are too similar; sensitivity on the "
            "system_prompt_variant axis will be artificially low."
        ),
    ),
    TrapPattern(
        id="rubric_weight_concentration",
        hypothesis=(
            "A single rubric dimension carries the majority of the weight; "
            "judge noise on that one dimension dominates the fitness."
        ),
    ),
    TrapPattern(
        id="judge_budget_too_small",
        hypothesis=(
            "Judge output budget is SMALL but rubric has many dimensions + "
            "gates; judge response may be truncated before scoring all axes."
        ),
    ),
    TrapPattern(
        id="empty_reference_with_strict_rubric",
        hypothesis=(
            "Dataset items have no reference text while the rubric's "
            "dimension descriptions imply comparison to a ground truth."
        ),
    ),
    TrapPattern(
        id="no_held_out_slice",
        hypothesis=(
            "User did not pass --test; walk-forward cannot run; ship "
            "decision has no generalisation evidence."
        ),
    ),
    TrapPattern(
        id="train_test_id_overlap",
        hypothesis=(
            "Shared ids or input content do not establish independent holdout "
            "evidence. Identical-case paired remeasurement describes repeat "
            "agreement only; duplicate ids also make observation identity "
            "ambiguous. Check the declared evaluation mode and content."
        ),
    ),
    TrapPattern(
        id="routed_provider_opaque_family",
        hypothesis=(
            "Target or judge is named as a multi-vendor routing aggregator "
            "(OpenRouter / Together / Fireworks / Groq / Bedrock / etc.); "
            "the underlying served model's family is not visible to the "
            "self-agreement-bias check, so the bias signal is unreliable."
        ),
    ),
    TrapPattern(
        id="few_shot_leakage_into_test",
        hypothesis=(
            "A few-shot input matches an evaluation input. The candidate pool "
            "has potential exposure; explicitly selected examples establish "
            "actual input exposure. A shared output label alone is not evidence "
            "that the evaluation input or its answer was disclosed."
        ),
    ),
    TrapPattern(
        id="rubric_dead_weight_dimension",
        hypothesis=(
            "A rubric dimension carries zero weight while another dimension "
            "is weighted; the dead dimension is still sent to the judge "
            "verbatim (spending tokens and judge attention) but contributes "
            "nothing to fitness, so it dilutes the judge without affecting "
            "the score it is optimised against."
        ),
    ),
)


CANONICAL_TRAP_CODES: dict[str, str] = {
    "self_agreement_bias": "OMG001",
    "small_sample_kc4_power": "OMG002",
    "variants_homogeneous": "OMG003",
    "rubric_weight_concentration": "OMG004",
    "judge_budget_too_small": "OMG005",
    "empty_reference_with_strict_rubric": "OMG006",
    "no_held_out_slice": "OMG007",
    "train_test_id_overlap": "OMG008",
    "routed_provider_opaque_family": "OMG009",
    "few_shot_leakage_into_test": "OMG010",
    "rubric_dead_weight_dimension": "OMG011",
}


def get_canonical_trap_code(trap_name: str) -> str:
    """Return a built-in trap's stable code; raise KeyError for unknown names."""
    return CANONICAL_TRAP_CODES[trap_name]


def analytical_traps() -> tuple[TrapPattern, ...]:
    """Return the built-in calibration trap patterns."""
    return CALIBRATION_TRAPS


def _finding(
    trap: TrapPattern,
    *,
    label: str,
    severity: PreflightSeverity = PreflightSeverity.MEDIUM,
    note: str = "",
    remediation: str = "",
    cite: str | None = None,
) -> AnalyticalFinding:
    return AnalyticalFinding(
        trap_id=trap.id,
        label=label,
        hypothesis=trap.hypothesis,
        severity=severity,
        note=note,
        remediation=remediation,
        cite=cite,
    )


def _check_self_agreement(
    target_provider: str,
    target_model: str | None,
    judge_provider: str,
    judge_model: str | None,
) -> AnalyticalFinding:
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "self_agreement_bias")

    # Canonicalize both names and pull them through the family map so
    # ``Azure-OpenAI`` and ``openai`` collapse to the same vendor for
    # bias purposes. Models compare canonically (lowercased + trimmed).
    target_family = _provider_family(target_provider)
    judge_family = _provider_family(judge_provider)
    target_model_norm = (target_model or "").strip().lower() or None
    judge_model_norm = (judge_model or "").strip().lower() or None

    if (
        target_family == judge_family
        and target_family != ""
        and target_model_norm == judge_model_norm
    ):
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.HIGH,
            note=(
                f"Target and judge are identical: {target_provider}/{target_model or 'default'}. "
                "Judge will share the target's distributional biases."
            ),
            remediation="Use a different vendor or stronger model for --judge-*.",
        )
    if target_family == judge_family and target_family != "":
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"Target and judge share vendor family ({target_family}); "
                "some bias overlap. Inputs were "
                f"target={target_provider!r}, judge={judge_provider!r}."
            ),
            remediation="Consider a cross-vendor judge to break self-agreement bias.",
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=f"Target on {target_provider}, judge on {judge_provider} - different vendors.",
    )


def _check_sample_power(
    train_size: int,
    test_size: int | None,
    policy: TrapPolicy = _DEFAULT_POLICY,
    *,
    empty_test: bool = False,
) -> AnalyticalFinding:
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "small_sample_kc4_power")
    total = train_size + (test_size or 0)
    if test_size is None:
        # KC-4 won't run; separate trap handles that.
        return _finding(
            trap,
            label="GHOST",
            severity=PreflightSeverity.LOW,
            note="No --test slice provided; Pearson check will not execute.",
        )
    if test_size < policy.min_test_items_high:
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.HIGH,
            note=(
                f"Test slice has {test_size} items "
                f"(threshold {policy.min_test_items_high}). Pearson correlation "
                f"at n={test_size} has weak statistical power; KC-4 pass/fail may be random."
            ),
            remediation=(
                "Expand test set to at least 20 items, or raise --min-kc4 adaptively "
                "(handled by AdaptationPlan)."
            ),
            cite=f"test size: {test_size} (threshold {policy.min_test_items_high})",
        )
    if total < policy.min_total_items_medium:
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"Total dataset is {total} items "
                f"(threshold {policy.min_total_items_medium}); noise absorption limited."
            ),
            remediation="Larger datasets yield more reliable calibration gradients.",
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=(
            "The supplied test slice is empty; Pearson check will not execute."
            if empty_test
            else f"Dataset size {total} adequate for Pearson power."
        ),
    )


def _tokenize_for_jaccard(text: str) -> set[str]:
    """Lowercased word-level token set used for Jaccard similarity.

    Whitespace split with light punctuation stripping. Deliberately simple:
    we only need a Pareto signal that two prompts share most of their
    vocabulary, not a real NLP tokenizer.
    """
    if not text:
        return set()
    cleaned = text.lower()
    for ch in ".,;:!?\"'`()[]{}<>":
        cleaned = cleaned.replace(ch, " ")
    return {tok for tok in cleaned.split() if tok}


def _max_pairwise_jaccard(prompts: list[str]) -> float:
    """Highest pairwise Jaccard similarity over the prompt list.

    Returns 0.0 for fewer than 2 prompts. The max (rather than mean) is
    used so a single near-duplicate pair flags the trap even when other
    variants are diverse.
    """
    if len(prompts) < 2:
        return 0.0
    # A repeated nonempty token set fixes the exact maximum at 1.0.
    # Normalize each distinct prompt once; do not approximate the maximum.
    token_sets: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for prompt, count in Counter(prompts).items():
        tokens = frozenset(_tokenize_for_jaccard(prompt))
        if tokens and (count > 1 or tokens in seen):
            return 1.0
        seen.add(tokens)
        token_sets.append(tokens)
    best = 0.0
    for i, a in enumerate(token_sets):
        for j in range(i + 1, len(token_sets)):
            b = token_sets[j]
            intersection = len(a & b)
            union_size = len(a) + len(b) - intersection
            if union_size:
                best = max(best, intersection / union_size)
                if best == 1.0:
                    return best
    return best


# Threshold above which variants are considered semantic near-duplicates.
# 0.7 is permissive — variants legitimately share role/system framing
# tokens. Above this they're mostly the same prompt with cosmetic edits.
_JACCARD_NEAR_DUPLICATE = 0.70


def _check_variants_homogeneity(
    variants: PromptVariants,
    policy: TrapPolicy = _DEFAULT_POLICY,
) -> AnalyticalFinding:
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "variants_homogeneous")
    prompts = variants.system_prompts
    if len(prompts) < 2:
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note="Only one system-prompt variant; axis contributes zero search signal.",
            remediation="Provide at least 3 genuinely distinct system prompts.",
        )
    lengths = [len(p) for p in prompts]
    length_span_small = max(lengths) - min(lengths) < 20 and len(prompts) <= 3
    max_jaccard = _max_pairwise_jaccard(list(prompts))
    high_token_overlap = max_jaccard >= policy.near_duplicate_jaccard

    # Trap fires when EITHER signal triggers — length compactness OR
    # token overlap. Reviewer 4순위 last sub-item: length alone misses
    # cases where two prompts of very different lengths share most of
    # their vocabulary (e.g. one prompt is the other plus a closing
    # sentence), and length-different but semantically-identical
    # variants don't produce meaningful sensitivity.
    if high_token_overlap:
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"System-prompt variants share {max_jaccard:.0%} of vocabulary "
                f"(token Jaccard) at their most-similar pair; even with "
                f"{min(lengths)}-{max(lengths)} char span, variants are likely "
                "near-duplicates and will not produce meaningful sensitivity."
            ),
            remediation=(
                "Author variants that differ in role framing, instruction style, "
                "or task decomposition — not just wording. Aim for max pairwise "
                f"Jaccard below {policy.near_duplicate_jaccard:.0%}."
            ),
            cite=f"max pairwise Jaccard: {max_jaccard:.0%} (threshold {policy.near_duplicate_jaccard:.0%})",
        )
    if length_span_small and max_jaccard >= policy.length_uniform_min_jaccard:
        # FP guard (2026-05-28): length uniformity alone is too aggressive —
        # short prompts with disjoint vocabulary (e.g., "Translate to French."
        # / "Outline the argument." / "Refactor the code.") get flagged
        # despite max Jaccard = 0.0. Require enough vocabulary overlap to
        # signal "these are minor edits of the same prompt" before NEW fires.
        return _finding(
            trap,
            label="NEW",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"All {len(prompts)} system prompts have near-identical length "
                f"({min(lengths)}-{max(lengths)} chars, max Jaccard "
                f"{max_jaccard:.0%}); they may be too similar to produce "
                "meaningful sensitivity."
            ),
            remediation=(
                "Author variants that differ in role framing, not just wording; "
                "vary length by at least 2x where possible."
            ),
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=(
            f"System-prompt variants span {min(lengths)}-{max(lengths)} chars "
            f"(max pairwise Jaccard {max_jaccard:.0%}); sufficient diversity "
            "expected."
        ),
    )


def _check_rubric_concentration(
    rubric: JudgeRubric,
    policy: TrapPolicy = _DEFAULT_POLICY,
) -> AnalyticalFinding:
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "rubric_weight_concentration")
    weights = rubric.normalized_weights()
    if not weights:
        return _finding(trap, label="UNRESOLVED")
    max_w = max(weights.values())
    max_name = max(weights, key=weights.get)  # type: ignore[arg-type]
    if max_w > policy.rubric_concentration_threshold:
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"Dimension '{max_name}' carries {max_w:.0%} of the rubric weight; "
                "judge noise on that single dimension will dominate fitness."
            ),
            remediation=(
                "Rebalance rubric so no single dimension exceeds ~50% weight, "
                "or explicitly declare this concentration is intentional."
            ),
            cite=f"dimension: {max_name} ({max_w:.0%} of weight)",
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=f"Max dimension weight is {max_w:.0%}; no single-dim dominance.",
    )


def _check_judge_budget(
    rubric: JudgeRubric,
    judge_output_budget: object,
    policy: TrapPolicy = _DEFAULT_POLICY,
) -> AnalyticalFinding:
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "judge_budget_too_small")
    n_dims = len(rubric.dimensions)
    n_gates = len([g for g in rubric.hard_gates if g.evaluator == "judge"])
    total_axes = n_dims + n_gates
    # Accept ``"small"``, ``"SMALL"``, ``OutputBudgetBucket.SMALL``,
    # and ``"OutputBudgetBucket.SMALL"`` — anything that resolves to
    # ``small`` after canonicalization. Pre-fix this only matched the
    # exact lowercase string literal and silently let enum / mixed-case
    # callers slip through.
    canon = _canonical_budget(judge_output_budget)
    if canon == "small" and total_axes > policy.small_budget_axis_limit:
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"Judge budget SMALL (1024 tokens) vs {total_axes} rubric axes "
                f"({n_dims} dims + {n_gates} gates). JudgeResult response may be truncated."
            ),
            remediation="Raise LLMJudge output_budget to MEDIUM or reduce rubric surface.",
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=f"Judge budget {canon or judge_output_budget!r} adequate for {total_axes} axes.",
    )


def _check_empty_reference(dataset: Dataset, rubric: JudgeRubric) -> AnalyticalFinding:
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "empty_reference_with_strict_rubric")
    has_ref = sum(1 for it in dataset.items if it.reference)
    total = len(dataset.items)
    rubric_needs_reference = _rubric_implies_ground_truth(rubric)
    # Trap only fires when the rubric's descriptions actually imply a
    # ground-truth comparison AND the dataset has no references. A
    # self-contained rubric (\"is the response polite?\") with no
    # references is fine — pre-fix that case got flagged as NEW.
    if has_ref == 0 and total > 0 and rubric_needs_reference:
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                "No dataset item has a reference field, yet the rubric's dimension "
                "descriptions imply comparison to a ground truth. Judge will score "
                "without the anchor the rubric expects."
            ),
            remediation=(
                "Add reference fields, or reword the rubric so each dimension is "
                "self-contained (no \"compare to expected output\" language)."
            ),
        )
    if has_ref == 0 and total > 0:
        return _finding(
            trap,
            label="GHOST",
            severity=PreflightSeverity.LOW,
            note=(
                "No references in dataset, but rubric dimensions appear "
                "self-contained — no ground-truth anchor required."
            ),
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=f"{has_ref}/{total} items carry reference text.",
    )


InputKind = Literal["legacy", "text", "fixed", "tsv", "python-expr"]
INPUT_KINDS = ("legacy", "text", "fixed", "tsv", "python-expr")


def _split_key(value: str, kind: InputKind) -> str | None:
    """Compare one declared input. None means that comparison is inconclusive."""
    if kind in ("legacy", "text"):
        return _normalize_example_field(value) or None
    if kind in ("fixed", "tsv"):
        for ending in ("\r\n", "\n", "\r"):
            if value.endswith(ending):
                value = value[:-len(ending)]
                break
        if not value or "\r" in value or "\n" in value:
            return None
        return value
    if kind != "python-expr" or len(value) > 256:
        return None
    try:
        # Valid text such as ``x is 0`` can warn here. Printing that, or letting
        # an "error" filter reject it, would change the comparison.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            # Like eval(), allow spaces and tabs at the outer edges. Keep line
            # breaks: removing one would hide invalid indentation after it.
            tree = ast.parse(value.strip(" \t"), mode="eval")
            # Parse and check the expression context, never evaluate it.
            compile(tree, "<split>", "eval", dont_inherit=True)
        return ast.dump(tree, include_attributes=False)
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return None


_SOURCE_GROUP = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
_POSITION_LIMIT = 5


def _source_metadata(item: DatasetItem) -> Mapping:
    # A DatasetItem can be updated after validation. Keep scanning for positive
    # evidence even if a row has lost its metadata container.
    meta = getattr(item, "metadata", None)
    return meta if type(meta) is dict or isinstance(meta, Mapping) else {}


def _source_groups(item: DatasetItem) -> tuple[set[str], bool]:
    """Keep valid evidence even if another element makes this row incomplete."""
    values = _source_metadata(item).get("source_groups")
    if type(values) is not list or not values:
        return set(), False
    groups: set[str] = set()
    complete = True
    for value in values:
        if type(value) is str and _SOURCE_GROUP.fullmatch(value):
            groups.add(value)
        else:
            complete = False
    return groups, complete


def _with_source_evidence(
    finding: AnalyticalFinding, train: Dataset, test: Dataset | None
) -> AnalyticalFinding:
    train_groups: set[str] = set()
    incomplete = overlaps = 0
    incomplete_train: list[int] = []
    incomplete_test: list[int] = []
    shared_test: list[int] = []
    for position, item in enumerate(train.items, 1):
        groups, complete = _source_groups(item)
        train_groups.update(groups)
        if not complete:
            incomplete += 1
            if len(incomplete_train) < _POSITION_LIMIT:
                incomplete_train.append(position)
    test_items = test.items if test is not None else []
    for position, item in enumerate(test_items, 1):
        groups, complete = _source_groups(item)
        if not complete:
            incomplete += 1
            if len(incomplete_test) < _POSITION_LIMIT:
                incomplete_test.append(position)
        if not train_groups.isdisjoint(groups):
            overlaps += 1
            if len(shared_test) < _POSITION_LIMIT:
                shared_test.append(position)

    note = (
        f"{finding.note} [source-v1 scope=declared metadata.source_groups only "
        f"overlap_test_rows={overlaps} incomplete_rows={incomplete}]"
    )
    if overlaps or incomplete:
        note += (
            f" [1-based dataset positions, first {_POSITION_LIMIT} per category"
            f" overlap_test_positions={shared_test}"
            f" incomplete_train_positions={incomplete_train}"
            f" incomplete_test_positions={incomplete_test}]"
        )
    if incomplete:
        note += " Some source declarations are missing or invalid."
    if not train:
        note += " Empty train split."
    if not test:
        note += " Missing or empty test split."

    label, severity = finding.label, finding.severity
    remedy = finding.remediation
    if overlaps:
        label, severity = "REAL", PreflightSeverity.BLOCKER
        note += " Train and test share declared source groups."
        remedy = (remedy + " Keep all derivatives of each source in one split.").strip()
    elif (incomplete or not train or not test) and severity != PreflightSeverity.BLOCKER:
        label, severity = "UNRESOLVED", PreflightSeverity.HIGH
        remedy = (remedy + " Supply valid source groups for every row in both splits.").strip()
    elif label == "GHOST":
        note += " No shared group found in the supplied declarations."
    return finding.model_copy(update={
        "label": label, "severity": severity, "note": note, "remediation": remedy,
    })


def _check_dataset_leakage(
    train_dataset: Dataset, test_dataset: Dataset | None,
    validation_mode: str = "auto",
    input_kind: InputKind = "legacy",
    *,
    require_source_disjoint: bool = False,
) -> AnalyticalFinding:
    """Detect train/test ID overlap and duplicate IDs within either slice.

    Independent holdout claims require previously unused evaluation inputs.
    Paired correlation instead describes repeated observations of the same
    cases. Check ids and content to distinguish those purposes; overlap alone
    does not establish memorisation or make repeated-observation correlation
    mathematically invalid.
    """
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "train_test_id_overlap")
    train_ids = [item.id for item in train_dataset.items]
    test_ids = [item.id for item in test_dataset.items] if test_dataset is not None else []

    train_dupes = sorted({i for i, c in Counter(train_ids).items() if c > 1})
    test_dupes = sorted({i for i, c in Counter(test_ids).items() if c > 1})
    overlap = sorted(set(train_ids) & set(test_ids))

    test_items = test_dataset.items if test_dataset is not None else []
    typed = input_kind != "legacy"

    def split_finding(*, note: str, **kwargs) -> AnalyticalFinding:
        if require_source_disjoint and kwargs["label"] == "GHOST":
            note = "ID and input checks found no match among the supplied rows."
        if typed:
            note += f" [split-v1 input_kind={input_kind}]"
        finding = _finding(trap, note=note, **kwargs)
        if require_source_disjoint:
            return _with_source_evidence(finding, train_dataset, test_dataset)
        return finding

    def sample_ids(ids: list[str], *, show_more: bool = True) -> str:
        # An ID may itself be a source name or input. Keep only counts in source mode.
        if require_source_disjoint:
            return f"{len(ids)} ID(s) withheld"
        sample = ", ".join(ids[:5])
        if show_more and len(ids) > 5:
            sample += f" (+{len(ids) - 5} more)"
        return sample

    def key(item: DatasetItem) -> str | None:
        if typed:
            metadata = _source_metadata(item) if require_source_disjoint else item.metadata
            if metadata.get("input_kind", input_kind) != input_kind:
                return None
        return _split_key(item.input, input_kind)

    paired = (validation_mode == "paired" and bool(overlap) and not train_dupes and not test_dupes
              and set(train_ids) == set(test_ids))
    # An overlapping ID always blocks unless the whole dataset can be paired.
    if paired:
        def content(items):
            return {i.id: (key(i), i.reference if typed else _normalize_example_field(i.reference))
                    for i in items}

        train_content = content(train_dataset.items)
        test_content = content(test_items)
        complete = not typed or all(k is not None for k, _ in train_content.values())
        if complete and train_content == test_content:
            return split_finding(label="UNRESOLVED", severity=PreflightSeverity.MEDIUM,
                note="Paired remeasurement uses the same ids and content. This measures repeated-observation agreement; independent holdout generalisation is not established.",
                remediation="Use a separate, unused dataset for independent holdout claims.")
    if overlap:
        sample = sample_ids(overlap)
        # H2 (0.9.0): exact train/test ID overlap is the strongest leak —
        # the held-out set is not held out, so KC-4 / per-item correlation
        # reads on a memorised dataset. Emit BLOCKER (was HIGH). Within-slice
        # duplicates below stay MEDIUM. Public severity change; --fail-on-
        # severity high still trips on blocker, so no CI gate regresses.
        return split_finding(
            label="REAL",
            severity=PreflightSeverity.BLOCKER,
            note=(
                f"{len(overlap)} item id(s) appear in both train and test: "
                f"{sample}. These ids do not establish independent "
                "holdout observations; inspect content and prior use."
            ),
            remediation=(
                "Remove the overlapping ids from the test slice (or from "
                "train) for independent holdout evaluation. Use explicit paired "
                "mode only for identical-case remeasurement."
            ),
            cite=f"overlapping ids: {sample}",
        )
    # Renaming an id cannot make a seen evaluation input independent.
    # References alone are excluded: shared classification labels are benign.
    train_inputs = {key(i) for i in train_dataset.items}
    # Also check raw equality in source mode. Blank legacy inputs collapse to
    # None and must not silently count as evidence of independent examples.
    check_raw = typed or require_source_disjoint
    unresolved = check_raw and None in train_inputs
    train_inputs.discard(None)
    raw_inputs = {i.input for i in train_dataset.items} if check_raw else set()
    content_hits = []
    for item in test_items:
        normalized = key(item)
        if normalized in train_inputs or item.input in raw_inputs:
            content_hits.append(item.id)
        elif check_raw and normalized is None:
            unresolved = True
    if content_hits:
        sample = sample_ids(content_hits, show_more=False)
        return split_finding(label="REAL", severity=PreflightSeverity.BLOCKER,
            note=f"{len(content_hits)} test input(s) duplicate train content despite disjoint ids: {sample}. Independent holdout is not established.",
            remediation="Use evaluation inputs unused during training or selection; changing ids is insufficient.",
            cite=f"content-overlap test ids: {sample}")
    if unresolved:
        return split_finding(
            label="UNRESOLVED", severity=PreflightSeverity.HIGH,
            note="Input cannot be compared under the declared format or its metadata conflicts.",
            remediation="Check input_kind and record boundaries before claiming a disjoint split.",
        )
    if train_dupes or test_dupes:
        all_dupes = (train_dupes or []) + (test_dupes or [])
        sample = sample_ids(all_dupes)
        return split_finding(
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"Duplicate item id(s) within slices: {sample}. "
                "Pearson assumes distinct observations; weights duplicates "
                "twice."
            ),
            remediation="Deduplicate dataset ids before re-running.",
        )
    return split_finding(
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note="No matching IDs or inputs under the declared comparison. Lineage is unknown." if typed else (
            f"No overlap or duplicates across {len(train_ids)} train + "
            f"{len(test_ids)} test ids."
        ),
    )


def _check_routed_provider(
    target_provider: str,
    judge_provider: str,
) -> AnalyticalFinding:
    """Reviewer P1 #6: routed-aggregator providers obscure family.

    OpenRouter / Together / Fireworks / Groq / Bedrock / etc. forward
    the request to a backend model the user picked at provider config
    time. The self-agreement-bias check upstream collapses
    ``Azure-OpenAI`` and ``openai`` correctly because the family map
    knows they share weights — but it has no way to tell whether
    ``openrouter/<some-model>`` is OpenAI-served or Anthropic-served
    or self-hosted.

    Surface this as UNRESOLVED so callers know the bias signal is
    incomplete; the user can then either pin the underlying provider
    explicitly or rely on the recon protocol to evidence which family
    each call landed on.
    """
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "routed_provider_opaque_family")
    target_routed = _is_routed_provider(target_provider)
    judge_routed = _is_routed_provider(judge_provider)
    if not (target_routed or judge_routed):
        return _finding(
            trap,
            label="GHOST",
            severity=PreflightSeverity.LOW,
            note=(
                "Neither side names a known multi-vendor router; "
                "self-agreement-bias check operates on the declared families."
            ),
        )
    sides = []
    if target_routed:
        sides.append(f"target={target_provider}")
    if judge_routed:
        sides.append(f"judge={judge_provider}")
    return _finding(
        trap,
        label="UNRESOLVED",
        severity=PreflightSeverity.MEDIUM,
        note=(
            f"Routed provider in use ({', '.join(sides)}); the underlying "
            "served-model family is not visible to the analytical pass, "
            "so the self-agreement-bias signal may be wrong in either "
            "direction. Resolve by either pinning the upstream provider "
            "name (e.g. ``openai`` instead of ``openrouter`` when you "
            "know the model is OpenAI-served) or by surfacing the "
            "vendor-family decision in the recon protocol of the full "
            "antemortem run."
        ),
        remediation=(
            "Pin upstream provider name when known, or document the "
            "served-model family in the run's recon protocol."
        ),
    )


def _normalize_example_field(value: object) -> str:
    """Typed canonical form: NFC/whitespace strings, case preserved.

    JSON objects compare independently of key order; scalar types remain
    distinct. A string containing JSON does not equal the JSON object.
    """
    if value is None:
        return ""
    def canonical(v):
        if isinstance(v, str):
            return ["str", " ".join(unicodedata.normalize("NFC", v).split())]
        if isinstance(v, dict):
            return ["dict", sorted((str(k), canonical(x)) for k, x in v.items())]
        if isinstance(v, (list, tuple)):
            return ["list", [canonical(x) for x in v]]
        if v is None:
            return ["null"]
        if type(v) in (bool, int, float):
            return [type(v).__name__, v]
        raise ValueError(f"unsupported few-shot value type: {type(v).__name__}")
    if isinstance(value, str) and not value.strip():
        return ""
    return json.dumps(canonical(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _check_few_shot_leakage(
    variants: PromptVariants,
    train_dataset: Dataset,
    test_dataset: Dataset | None,
    policy: TrapPolicy = _DEFAULT_POLICY,
    selected_few_shot_indices: Sequence[int] | None = None,
) -> AnalyticalFinding:
    """Detect few-shot examples whose text overlaps the eval dataset.

    Exact normalized input overlap establishes potential input exposure
    in the candidate pool. Explicit selected indices narrow this to the
    execution's selected examples. Output labels alone do not establish
    leakage; no semantic or answer-only leakage detector is claimed.

    Severity: overlap with the held-out *test* slice is HIGH (it directly
    corrupts the generalisation read); overlap with *train* only is MEDIUM
    (still inflates training fitness, but train is expected to be seen).
    """
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "few_shot_leakage_into_test")
    if not policy.check_few_shot_leakage:
        return _finding(
            trap,
            label="GHOST",
            severity=PreflightSeverity.LOW,
            note="Few-shot leakage check disabled via policy.",
        )

    examples = list(variants.few_shot_examples or [])
    empty_note = "No few-shot examples in variants; no leakage path."
    if examples:
        empty_note = f"0 of {len(examples)} few-shot example(s) selected; no selected input to compare."
    scope ="candidate pool (selection not supplied; potential exposure)"
    if selected_few_shot_indices is not None:
        if any(type(i) is not int or i < 0 or i >= len(examples) for i in selected_few_shot_indices):
            raise ValueError("selected_few_shot_indices must contain valid non-negative pool indices")
        examples = [examples[i] for i in dict.fromkeys(selected_few_shot_indices)]
        scope = "explicitly selected examples (actual input exposure)"
    if not examples:
        return _finding(
            trap,
            label="GHOST",
            severity=PreflightSeverity.LOW,
            note=empty_note,
        )

    # Input exposure is evidence of leakage risk. A shared output label
    # (yes/positive/0) alone says nothing about which input was exposed.
    shot_inputs = {_normalize_example_field(ex.get("input")) for ex in examples if isinstance(ex, dict)}
    shot_inputs.discard("")

    def _hits(dataset: Dataset | None) -> list[str]:
        if dataset is None:
            return []
        return [item.id for item in dataset.items
                if _normalize_example_field(item.input) in shot_inputs]

    test_hits = _hits(test_dataset)
    if test_hits:
        sample = ", ".join(test_hits[:5])
        more = f" (+{len(test_hits) - 5} more)" if len(test_hits) > 5 else ""
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.HIGH,
            note=(
                f"{len(test_hits)} held-out test item(s) match a few-shot "
                f"input in {scope}: {sample}{more}. This is input exposure; "
                "whether an answer was supplied and used must be checked separately."
            ),
            remediation=(
                "Remove the overlapping items from the test slice, or draw "
                "few-shot examples from a disjoint pool that never appears in "
                "the eval set."
            ),
            cite=f"leaked test ids: {sample}{more}",
        )

    train_hits = _hits(train_dataset)
    if train_hits:
        sample = ", ".join(train_hits[:5])
        more = f" (+{len(train_hits) - 5} more)" if len(train_hits) > 5 else ""
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"{len(train_hits)} train item(s) match a baked-in few-shot "
                f"input in {scope}: {sample}{more}. Check the selected execution "
                "before interpreting training fitness as independent evidence."
            ),
            remediation=(
                "Draw few-shot examples from a pool disjoint from the train "
                "slice so fitness reflects reasoning, not recall."
            ),
            cite=f"leaked train ids: {sample}{more}",
        )

    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=(
            f"None of {len(shot_inputs)} few-shot input(s) match any train or "
            "test item; no leakage path."
        ),
    )


def _check_rubric_dead_weight(rubric: JudgeRubric) -> AnalyticalFinding:
    """Detect rubric dimensions that carry zero weight.

    ``JudgeRubric`` only requires that the *sum* of dimension weights is
    positive, so an individual ``Dimension`` may legally have
    ``weight == 0.0``. Such a dimension is still serialised into the judge
    prompt verbatim (``Dimension.description`` is "fed verbatim to the
    judge prompt"), so it spends judge tokens and attention — but
    ``normalized_weights()`` gives it 0.0, so it contributes nothing to the
    fitness the calibration optimises against. The usual cause is a typo or
    a half-finished edit where the author meant the dimension to count.

    Only fires when at least one *other* dimension is weighted (otherwise
    the rubric would be all-zero and ``JudgeRubric`` rejects it at
    construction). Deterministic; reads only the supplied rubric.
    """
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "rubric_dead_weight_dimension")
    dead = [dim.name for dim in rubric.dimensions if dim.weight == 0.0]
    weighted = [dim.name for dim in rubric.dimensions if dim.weight > 0.0]
    if dead and weighted:
        sample = ", ".join(dead[:5])
        more = f" (+{len(dead) - 5} more)" if len(dead) > 5 else ""
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.MEDIUM,
            note=(
                f"{len(dead)} rubric dimension(s) carry zero weight while "
                f"{len(weighted)} are weighted: {sample}{more}. The dead "
                "dimension is still sent to the judge (spending tokens and "
                "attention) but does not affect the fitness score."
            ),
            remediation=(
                "Give the dimension a non-zero weight if it should count, or "
                "remove it from the rubric so the judge is not asked to score "
                "an axis that is thrown away."
            ),
            cite=f"zero-weight dimensions: {sample}{more}",
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note=(
            f"All {len(rubric.dimensions)} rubric dimension(s) carry "
            "non-zero weight; none are dead."
        ),
    )


def _check_no_held_out(
    has_test_slice: bool,
    policy: TrapPolicy = _DEFAULT_POLICY,
    *,
    empty_test: bool = False,
) -> AnalyticalFinding:
    trap = next(t for t in CALIBRATION_TRAPS if t.id == "no_held_out_slice")
    missing = empty_test or not has_test_slice
    if missing and not policy.fail_on_missing_test:
        return _finding(trap, label="GHOST", severity=PreflightSeverity.LOW,
            note="Missing-test check disabled via policy; independent holdout remains unmeasured.")
    if missing:
        reason = "The supplied test slice is empty." if empty_test else "No --test slice was provided."
        return _finding(
            trap,
            label="REAL",
            severity=PreflightSeverity.HIGH,
            note=(
                f"{reason} Walk-forward validation will not run "
                "and the artifact's ship recommendation will be HOLD regardless of "
                "training fitness."
            ),
            remediation="Provide --test <held_out.jsonl> for walk-forward validation.",
        )
    return _finding(
        trap,
        label="GHOST",
        severity=PreflightSeverity.LOW,
        note="Held-out slice provided; walk-forward will run.",
    )


def analytical_preflight(
    *,
    target_provider: str,
    target_model: str | None,
    judge_provider: str,
    judge_model: str | None,
    train_dataset: Dataset,
    test_dataset: Dataset | None,
    rubric: JudgeRubric,
    variants: PromptVariants,
    judge_output_budget: str = "small",
    policy: TrapPolicy | None = None,
    validation_mode: Literal["auto", "paired", "disjoint"] = "auto",
    input_kind: InputKind = "legacy",
    selected_few_shot_indices: Sequence[int] | None = None,
    require_source_disjoint: bool = False,
) -> list[AnalyticalFinding]:
    """Run analytical preflight checks and return one finding per trap.

    All checks are deterministic given the inputs. The ordering of the
    returned list is stable (same order as :data:`CALIBRATION_TRAPS`).

    Args:
        input_kind: Split comparison for both datasets. The default retains
            the original whitespace folding. This never changes few-shot matching.
        require_source_disjoint: In auto or disjoint mode, also check declared
            metadata.source_groups. Missing evidence requires review, and an
            empty test dataset counts as missing.
        policy: Optional :class:`TrapPolicy` overriding default thresholds
            (test size cutoffs, near-duplicate Jaccard, rubric concentration
            limit, etc.). When ``None`` the package defaults are used.
            Pass a domain-specific policy when classification thresholds
            need to differ from generic defaults — e.g. open-ended writing
            tasks may want a higher ``near_duplicate_jaccard``.
    """
    if validation_mode not in ("auto", "paired", "disjoint"):
        raise ValueError("validation_mode must be auto, paired, or disjoint")
    if type(require_source_disjoint) is not bool:
        raise ValueError("require_source_disjoint must be a boolean")
    if require_source_disjoint and validation_mode == "paired":
        raise ValueError("require_source_disjoint is incompatible with paired validation")
    if input_kind not in INPUT_KINDS:
        raise ValueError(f"input_kind must be one of {INPUT_KINDS}")
    pol = policy or _DEFAULT_POLICY
    test_size = len(test_dataset) if test_dataset is not None else None
    # Without a source check, an empty in-memory dataset keeps its earlier findings.
    empty_test = require_source_disjoint and test_size == 0
    findings: list[AnalyticalFinding] = [
        _check_self_agreement(target_provider, target_model, judge_provider, judge_model),
        _check_sample_power(
            train_size=len(train_dataset),
            test_size=test_size,
            policy=pol,
            empty_test=empty_test,
        ),
        _check_variants_homogeneity(variants, policy=pol),
        _check_rubric_concentration(rubric, policy=pol),
        _check_judge_budget(rubric, judge_output_budget, policy=pol),
        _check_empty_reference(train_dataset, rubric),
        _check_no_held_out(
            has_test_slice=test_dataset is not None, policy=pol, empty_test=empty_test
        ),
        _check_dataset_leakage(
            train_dataset, test_dataset, validation_mode, input_kind,
            require_source_disjoint=require_source_disjoint,
        ),
        _check_routed_provider(target_provider, judge_provider),
        _check_few_shot_leakage(variants, train_dataset, test_dataset, policy=pol, selected_few_shot_indices=selected_few_shot_indices),
        _check_rubric_dead_weight(rubric),
    ]
    return findings


# ---------------------------------------------------------------------------
# Reviewer P2 — summary output for CI / agent integration.
# ---------------------------------------------------------------------------


_SEVERITY_RANK: dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "blocker": 4,
}


def _sev_str(s: object) -> str:
    return str(getattr(s, "value", s)).lower()


def summarize_findings(findings: list[AnalyticalFinding]) -> dict:
    """Roll-up status / counts / max-severity over a finding list.

    Status rules:

    - ``BLOCK``     — any REAL/UNRESOLVED finding at severity BLOCKER
    - ``HOLD``      — any REAL finding at severity HIGH
    - ``ADVISORY``  — REAL/MEDIUM or REAL/LOW only
    - ``NEEDS_MORE_EVIDENCE`` — UNRESOLVED present, no REAL/HIGH+
    - ``PASS``      — all GHOST or NEW

    Useful for CI integration where a single ``status`` field can drive
    pipeline behaviour without re-implementing the rubric in shell.
    """
    counts: dict[str, int] = {"REAL": 0, "GHOST": 0, "NEW": 0, "UNRESOLVED": 0}
    highest_sev = "low"
    has_real_blocker = False
    has_unresolved_blocker = False
    has_real_high = False
    has_real = False
    has_unresolved = False

    for f in findings:
        label = f.label
        counts[label] = counts.get(label, 0) + 1
        sev = _sev_str(f.severity)
        if _SEVERITY_RANK.get(sev, 0) > _SEVERITY_RANK.get(highest_sev, 0):
            highest_sev = sev
        if label == "REAL":
            has_real = True
            if sev == "blocker":
                has_real_blocker = True
            if sev == "high":
                has_real_high = True
        if label == "UNRESOLVED":
            has_unresolved = True
            if sev == "blocker":
                has_unresolved_blocker = True

    if has_real_blocker or has_unresolved_blocker:
        status = "BLOCK"
    elif has_real_high:
        status = "HOLD"
    elif has_unresolved:
        status = "NEEDS_MORE_EVIDENCE"
    elif has_real:
        status = "ADVISORY"
    else:
        status = "PASS"

    return {
        "status": status,
        "highest_severity": highest_sev,
        "counts": counts,
    }
