"""Independent line-cell reconstruction and finite optimality checks.

No production renderer or optimizer is imported. The declared tokenizer is shared;
token budget validity is tied to its concrete encoding, not a surrogate length.
"""
from __future__ import annotations
import itertools
from ..tokens import TokenCounter
from .model import Allocation, canonical


def _reconstruct(instance, selected, counter):
    selected = tuple(selected)
    lookup = {c.id: c for c in instance.candidates}
    if len(set(selected)) != len(selected) or any(name not in lookup for name in selected):
        raise ValueError("Invalid selected IDs")
    lines, requested, features = {}, 0, set()
    for name in selected:
        candidate = lookup[name]
        features.update(candidate.features)
        for span in candidate.spans:
            bucket = lines.setdefault(span.path, set())
            bucket.update(range(span.start, span.end+1))
            requested += span.end-span.start+1
    sources = {s.path: s for s in instance.sources}
    source_lines = {path: source.lines for path, source in sources.items()}
    segments, blocks = [], []
    for path, positions in sorted(lines.items()):
        groups = []
        for pos in sorted(positions):
            if groups and pos == groups[-1][-1]+1:
                groups[-1].append(pos)
            else:
                groups.append([pos])
        for group in groups:
            start, end = group[0], group[-1]
            text = "".join(source_lines[path][i-1] for i in group)
            segments.append({"path": path, "start": start, "end": end,
                             "source_sha256": sources[path].sha256, "text": text})
            blocks.append(f"# {path}:{start}-{end}\n{text}")
    rendered = "\n\n".join(blocks)
    physical = sum(len(v) for v in lines.values())
    score = sum(weight for feature, weight in instance.weights if feature in features)
    return {"selected": sorted(selected), "segments": segments, "rendered": rendered,
            "tokenizer": "cl100k_base", "tokens": counter.count(rendered), "objective": score,
            "unique_source_lines": physical, "duplicate_lines_removed": requested-physical}


def _rank(context):
    return (-context["objective"], context["tokens"], len(context["selected"]), tuple(context["selected"]))


def verify_selection(instance: Allocation, certificate: dict, *, max_subsets: int = 65536) -> dict:
    try:
        if type(max_subsets) is not int or not 1 <= max_subsets <= 1048576:
            raise ValueError("Invalid verifier budget")
        instance = Allocation.from_dict(instance.to_dict())
        if not isinstance(certificate, dict) or set(certificate) != {
                "protocol", "instance_sha256", "status", "examined_subsets", "context", "objective_upper_bound"}:
            raise ValueError("Invalid certificate fields")
        if certificate["protocol"] != "context-selection-v1" or certificate["instance_sha256"] != instance.fingerprint:
            raise ValueError("Certificate does not match source-bound instance")
        status = certificate["status"]
        if status not in ("optimal", "budget_limited", "heuristic"):
            raise ValueError("Unknown search status")
        examined = certificate["examined_subsets"]
        if type(examined) is not int or not 0 <= examined <= 1048576:
            raise ValueError("Invalid search count")
        counter = TokenCounter()
        context = _reconstruct(instance, certificate["context"]["selected"], counter)
        if canonical(context) != canonical(certificate["context"]):
            raise ValueError("Context fields do not independently reconstruct")
        if context["tokens"] > instance.budget:
            raise ValueError("Rendered context exceeds token budget")
        all_features = set().union(*(c.features for c in instance.candidates)) if instance.candidates else set()
        upper = sum(w for f, w in instance.weights if f in all_features)
        expected_upper = context["objective"] if status == "optimal" else upper
        if type(certificate["objective_upper_bound"]) is not int or certificate["objective_upper_bound"] != expected_upper:
            raise ValueError("Incorrect objective bound")
        if status == "optimal":
            total = 1 << len(instance.candidates)
            if examined != total:
                raise ValueError("Optimal status lacks complete search accounting")
            if total > max_subsets:
                return {"valid": None, "status": "unknown", "witness_valid": True,
                        "reason": "Optimality enumeration exceeds verifier budget"}
            names = [c.id for c in instance.candidates]
            for size in range(len(names)+1):
                for chosen in itertools.combinations(names, size):
                    rival = _reconstruct(instance, chosen, counter)
                    if rival["tokens"] <= instance.budget and _rank(rival) < _rank(context):
                        return {"valid": False, "status": "invalid", "reason": "Better feasible selection exists",
                                "better_selection": list(chosen)}
        elif status == "budget_limited" and examined >= 1 << len(instance.candidates):
            raise ValueError("Incomplete status has complete search count")
        return {"valid": True, "status": "verified", "witness_valid": True,
                "optimality": "verified" if status == "optimal" else "not_claimed",
                "tokens": context["tokens"], "objective": context["objective"]}
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
        return {"valid": False, "status": "invalid", "reason": str(error)}
