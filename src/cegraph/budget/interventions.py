"""Diagnostic corpus interventions keep query weights and remaining candidates fixed."""
from dataclasses import replace
from .model import Allocation
from .tasks import corpus_fingerprint, validate_tasks


def remove_gold_sources(instance, task):
    validate_tasks((task,), instance.sources)
    removed = {s.path for s in task.gold}
    if not removed:
        raise ValueError("Removal control requires a positive task")
    sources = tuple(s for s in instance.sources if s.path not in removed)
    if not sources:
        raise ValueError("Removal must leave a nonempty distractor corpus")
    candidates = tuple(c for c in instance.candidates if all(s.path not in removed for s in c.spans))
    changed = Allocation(sources, candidates, instance.weights, instance.budget)
    no_gold = replace(task, id=task.id+"-removed", corpus_sha256=corpus_fingerprint(sources),
                      gold=(), no_gold_reason="Relevant source files deliberately removed from this diagnostic corpus")
    return changed, no_gold, {"intervention": "remove_gold_sources", "removed": sorted(removed),
                             "original_sha256": instance.fingerprint, "changed_sha256": changed.fingerprint,
                             "weights_refit": False}
