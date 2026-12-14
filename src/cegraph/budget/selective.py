"""Frozen empirical abstention calibration; no distribution-free risk claim."""
from __future__ import annotations
from fractions import Fraction
from .metrics import retrieval_metrics
from .model import canonical, digest
from .render import materialize
from .tasks import corpus_fingerprint
from .verify import verify_selection


def confidence(instance, certificate):
    checked = verify_selection(instance, certificate)
    if checked["valid"] is not True:
        raise ValueError("Confidence requires a verified selection")
    total = sum(w for _, w in instance.weights)
    return Fraction(certificate["context"]["objective"], total) if total else Fraction(0)


def observation(instance, certificate, task):
    metrics = retrieval_metrics(instance, certificate, task)
    return {"task_id": task.id, "group": task.group, "query_sha256": digest(task.query.casefold().split()),
            "corpus_sha256": task.corpus_sha256, "confidence": str(confidence(instance, certificate)),
            "has_context": not metrics["abstained"], "has_gold": metrics["has_gold"],
            "recovered": bool(metrics["complete_gold_recovered"])}


def fit_calibration(rows, *, method: str, allowed_false_retrievals: int = 0):
    rows = tuple(rows)
    if not isinstance(method, str) or not method or not 2 <= len(rows) <= 1024:
        raise ValueError("Calibration needs a named method and2-1024 observations")
    if type(allowed_false_retrievals) is not int or allowed_false_retrievals < 0:
        raise ValueError("Invalid false-retrieval allowance")
    keys = {"task_id", "group", "query_sha256", "corpus_sha256", "confidence", "has_context", "has_gold", "recovered"}
    if any(not isinstance(row, dict) or set(row) != keys for row in rows):
        raise ValueError("Invalid calibration observation")
    if len({r["task_id"] for r in rows}) != len(rows) or len({r["corpus_sha256"] for r in rows}) != 1:
        raise ValueError("Calibration must have unique tasks from one fixed corpus")
    scores = []
    for row in rows:
        if any(type(row[k]) is not bool for k in ("has_context", "has_gold", "recovered")):
            raise ValueError("Calibration labels must be booleans")
        if row["recovered"] and (not row["has_gold"] or not row["has_context"]):
            raise ValueError("Impossible recovered observation")
        score = Fraction(row["confidence"])
        if not 0 <= score <= 1:
            raise ValueError("Coverage confidence must be in[0,1]")
        scores.append(score)
    if not any(r["has_gold"] for r in rows) or all(r["has_gold"] for r in rows):
        raise ValueError("Calibration requires positive and explicit no-gold controls")
    candidates = sorted({Fraction(0), Fraction(2), *scores})
    options = []
    for threshold in candidates:
        selected = [row for row, score in zip(rows, scores) if row["has_context"] and score >= threshold]
        false = sum(not row["has_gold"] for row in selected)
        recovered = sum(row["recovered"] for row in selected)
        if false <= allowed_false_retrievals:
            options.append((recovered, -false, threshold, len(selected)))
    recovered, negative_false, threshold, selected = max(options)
    artifact = {"protocol": "empirical-abstention-v1", "method": method,
                "corpus_sha256": rows[0]["corpus_sha256"], "threshold": str(threshold),
                "groups": sorted({r["group"] for r in rows}),
                "queries": sorted({r["query_sha256"] for r in rows}),
                "observations": list(rows), "allowed_false_retrievals": allowed_false_retrievals,
                "calibration_counts": {"observations": len(rows), "selected": selected,
                                       "recovered_positive": recovered, "false_retrievals": -negative_false},
                "scope": "Empirical calibration on supplied groups; no out-of-distribution guarantee."}
    artifact["sha256"] = digest(artifact)
    return artifact


def apply_calibration(instance, certificate, calibration, *, method: str):
    # Refit the frozen observations to reject altered thresholds/counts; no test labels.
    expected = fit_calibration(calibration["observations"], method=calibration["method"],
                               allowed_false_retrievals=calibration["allowed_false_retrievals"])
    if canonical(calibration) != canonical(expected) or method != calibration["method"]:
        raise ValueError("Invalid calibration artifact or method mismatch")
    if corpus_fingerprint(instance.sources) != calibration["corpus_sha256"]:
        raise ValueError("Calibration belongs to another source snapshot")
    score = confidence(instance, certificate)
    accept = bool(certificate["context"]["selected"]) and score >= Fraction(calibration["threshold"])
    selected = certificate
    if not accept:
        features = set().union(*(c.features for c in instance.candidates)) if instance.candidates else set()
        selected = {"protocol": "context-selection-v1", "instance_sha256": instance.fingerprint,
                    "status": "heuristic", "examined_subsets": 0, "context": materialize(instance, ()),
                    "objective_upper_bound": sum(w for f, w in instance.weights if f in features)}
    return {"accepted": accept, "confidence": str(score), "threshold": calibration["threshold"],
            "calibration_sha256": calibration["sha256"], "original_selection_sha256": digest(certificate),
            "selection": selected}


def require_heldout(calibration, tasks):
    if {t.group for t in tasks} & set(calibration["groups"]):
        raise ValueError("Evaluation group appeared in calibration")
    if {digest(t.query.casefold().split()) for t in tasks} & set(calibration["queries"]):
        raise ValueError("Evaluation query appeared in calibration")
