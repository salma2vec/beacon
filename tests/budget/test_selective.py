from copy import deepcopy
from dataclasses import replace
import pytest
from cegraph.budget.model import Allocation, Candidate, Source, Span
from cegraph.budget.solve import solve_exact
from cegraph.budget.tasks import RetrievalTask, corpus_fingerprint
from cegraph.budget.selective import fit_calibration, apply_calibration, require_heldout
from cegraph.budget.interventions import remove_gold_sources
from cegraph.budget.metrics import retrieval_metrics


def instance():
    a = Allocation((Source("a.py", "alpha\n"), Source("b.py", "beta\n")),
        (Candidate("a", (Span("a.py", 1, 1),), frozenset({"a"})),
         Candidate("b", (Span("b.py", 1, 1),), frozenset({"b"}))), (("a", 4), ("b", 1)), 100)
    return a


def rows(a):
    return [{"task_id": str(i), "group": "calibration", "query_sha256": str(i)*64,
             "corpus_sha256": corpus_fingerprint(a.sources), "confidence": score,
             "has_context": True, "has_gold": gold, "recovered": gold}
            for i, (score, gold) in enumerate((("4/5", True), ("3/5", True), ("2/5", False), ("1/5", False)))]


def test_threshold_fits_once_and_rejects_artifact_and_split_leakage():
    a = instance()
    calibration = fit_calibration(rows(a), method="exact")
    assert calibration["threshold"] == "3/5"
    assert calibration["calibration_counts"]["false_retrievals"] == 0
    assert apply_calibration(a, solve_exact(a), calibration, method="exact")["accepted"]
    forged = deepcopy(calibration)
    forged["threshold"] = "0"
    with pytest.raises(ValueError):
        apply_calibration(a, solve_exact(a), forged, method="exact")
    task = RetrievalTask("q", "calibration", "fresh query", corpus_fingerprint(a.sources), (Span("a.py", 1, 1),))
    with pytest.raises(ValueError, match="group"):
        require_heldout(calibration, [task])
    require_heldout(calibration, [replace(task, group="test")])


def test_context_removal_changes_availability_without_refitting_weights():
    a = instance()
    task = RetrievalTask("q", "test", "alpha", corpus_fingerprint(a.sources), (Span("a.py", 1, 1),))
    changed, no_gold, manifest = remove_gold_sources(a, task)
    assert [s.path for s in changed.sources] == ["b.py"]
    assert changed.weights == a.weights and not manifest["weights_refit"]
    assert no_gold.gold == ()
    assert retrieval_metrics(changed, solve_exact(changed), no_gold)["false_retrieval_no_gold"]


def test_low_confidence_abstention_still_has_a_valid_empty_witness():
    a = instance()
    calibration = fit_calibration(rows(a), method="exact")
    only_b = replace(a, candidates=(a.candidates[1],))
    decision = apply_calibration(only_b, solve_exact(only_b), calibration, method="exact")
    assert not decision["accepted"] and decision["selection"]["context"]["selected"] == []
