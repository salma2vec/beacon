"""Finite-pool allocation under actual rendered cost, with explicit search limits."""
from __future__ import annotations
import math
import time
from ..tokens import TokenCounter
from .model import Allocation
from .render import materialize, objective


def _key(context):
    return (-context["objective"], context["tokens"], len(context["selected"]), tuple(context["selected"]))


def _upper(instance):
    features = set().union(*(c.features for c in instance.candidates)) if instance.candidates else set()
    return sum(w for f, w in instance.weights if f in features)


def _result(instance, context, status, examined):
    return {"protocol": "context-selection-v1", "instance_sha256": instance.fingerprint,
            "status": status, "examined_subsets": examined, "context": context,
            "objective_upper_bound": context["objective"] if status == "optimal" else _upper(instance)}


def solve_exact(instance: Allocation, *, max_subsets: int = 65536,
                max_seconds: float | None = None) -> dict:
    if type(max_subsets) is not int or not 1 <= max_subsets <= 1048576:
        raise ValueError("Search budget must be1-1048576 subsets")
    if max_seconds is not None and (type(max_seconds) not in (int, float)
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 300):
        raise ValueError("Time budget must be finite in(0,300]")
    instance = Allocation.from_dict(instance.to_dict())
    counter = TokenCounter()
    best = materialize(instance, (), counter)
    names = [c.id for c in instance.candidates]
    total, examined, started = 1 << len(names), 0, time.monotonic()
    for mask in range(total):
        if examined >= max_subsets or (max_seconds is not None and time.monotonic()-started >= max_seconds):
            break
        examined += 1
        selected = tuple(name for bit, name in enumerate(names) if mask & (1 << bit))
        if objective(instance, selected) < best["objective"]:
            continue
        context = materialize(instance, selected, counter)
        if context["tokens"] <= instance.budget and _key(context) < _key(best):
            best = context
        # Do not prune supersets of an overbudget set. Merging disjoint intervals
        # can remove headers, and BPE rendered cost need not be monotone.
    return _result(instance, best, "optimal" if examined == total else "budget_limited", examined)


def solve_greedy(instance: Allocation) -> dict:
    instance = Allocation.from_dict(instance.to_dict())
    counter = TokenCounter()
    current = materialize(instance, (), counter)
    selected, examined = set(), 0
    while True:
        options = []
        for candidate in instance.candidates:
            if candidate.id in selected:
                continue
            trial = materialize(instance, selected | {candidate.id}, counter)
            examined += 1
            gain = trial["objective"]-current["objective"]
            if trial["tokens"] <= instance.budget and gain > 0:
                cost = max(1, trial["tokens"]-current["tokens"])
                # Exact cross-products compare ratios without float rounding.
                options.append((gain, cost, candidate.id, trial))
        if not options:
            break
        best = options[0]
        for option in options[1:]:
            left, right = option[0]*best[1], best[0]*option[1]
            if left > right or (left == right and _key(option[3]) < _key(best[3])):
                best = option
        selected.add(best[2])
        current = best[3]
    return _result(instance, current, "heuristic", examined)
