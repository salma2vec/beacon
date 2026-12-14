"""Paired allocation/retrieval controls over pinned, real pre-extension source files."""
from __future__ import annotations
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import tempfile
from ..graph import CodebaseGraph
from .candidates import build_allocation
from .interventions import remove_gold_sources
from .metrics import retrieval_metrics
from .model import Source, Span, canonical, digest
from .selective import observation, fit_calibration, apply_calibration, require_heldout
from .solve import solve_exact, solve_greedy
from .tasks import RetrievalTask, corpus_fingerprint, assert_group_disjoint
from .verify import verify_selection

SOURCE_FILES = ("graph.py", "index.py", "parser.py", "models.py", "tokens.py",
    "budget/model.py", "budget/render.py", "budget/candidates.py", "budget/solve.py",
    "budget/verify.py", "budget/tasks.py", "budget/metrics.py", "budget/selective.py",
    "budget/interventions.py", "budget/experiments.py")


def source_hashes():
    root = Path(__file__).parent.parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def fixture_graph():
    folder = Path(__file__).parent/"fixtures"
    manifest = json.loads((folder/"manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix="beacon-retrieval-") as work:
        root = Path(work)
        for name, spec in manifest["files"].items():
            data = (folder/(name+".txt")).read_bytes()
            if hashlib.sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError("Pinned source fixture changed")
            (root/name).write_bytes(data)
        graph = CodebaseGraph.from_repo(root)
    return graph, manifest


def fixture_tasks(graph):
    sources = tuple(Source(p, graph.source_for_file(p)) for p in sorted({n.file_path for n in graph.nodes.values()}))
    fingerprint = corpus_fingerprint(sources)
    specifications = [
        ("cal-bm25", "index", "LexicalIndex bm25 query frequency document length", "index.py::LexicalIndex.bm25"),
        ("cal-embedding", "index", "EmbeddingIndex embed_text normalize a token vector", "index.py::EmbeddingIndex.embed_text"),
        ("cal-auth", "external-cal", "Configure authentication tokens for the lexical search service", None),
        ("cal-database", "external-cal", "Rotate a database password used by the search service", None),
        ("test-source-natural", "parser", "Extract source using UTF-8 byte column offsets across several lines", "parser.py::ModuleParser._source_segment"),
        ("test-source-symbol", "parser", "ModuleParser _source_segment source decode", "parser.py::ModuleParser._source_segment"),
        ("test-edit-natural", "edits", "Reject replacement outside the visible line range and reject boolean line numbers", "edits.py::compile_line_span_edit"),
        ("test-edit-symbol", "edits", "compile_line_span_edit replacement visible_spans", "edits.py::compile_line_span_edit"),
        ("test-network", "external-test", "Set HTTP retry timeout for a failed remote source download", None),
        ("test-rotation", "external-test", "Configure production API credential rotation and audit retention", None),
    ]
    tasks = []
    for name, group, query, node_id in specifications:
        node = graph.nodes[node_id] if node_id else None
        gold = (Span(node.file_path, node.lineno, node.end_lineno),) if node else ()
        tasks.append(RetrievalTask(name, group, query, fingerprint, gold,
                                  "The requested external service/configuration is absent from these source files" if node is None else ""))
    calibration, evaluation = tuple(tasks[:4]), tuple(tasks[4:])
    assert_group_disjoint(calibration, evaluation)
    return calibration, evaluation


def summarize(rows):
    table = {}
    paired = {}
    for row in rows:
        key = f"{row['split']}/{row['method']}"
        item = table.setdefault(key, {"trials": 0, "positive_trials": 0, "complete_recovery": 0,
                                      "no_gold_trials": 0, "false_retrievals": 0, "abstained": 0,
                                      "total_tokens": 0, "optimal": 0})
        m = row["metrics"]
        item["trials"] += 1
        item["positive_trials"] += int(m["has_gold"])
        item["complete_recovery"] += int(bool(m["complete_gold_recovered"]))
        item["no_gold_trials"] += int(not m["has_gold"])
        item["false_retrievals"] += int(m["false_retrieval_no_gold"])
        item["abstained"] += int(m["abstained"])
        item["total_tokens"] += m["rendered_tokens"]
        item["optimal"] += int(row["certificate"]["status"] == "optimal")
        if row["split"] == "evaluation" and row["method"] in ("exact", "greedy"):
            paired.setdefault((row["task_id"], row["budget"]), {})[row["method"]] = row
    differences = []
    for (task, budget), pair in sorted(paired.items()):
        exact, greedy = pair["exact"], pair["greedy"]
        differences.append({"task_id": task, "budget": budget,
            "coverage_objective_gain": exact["certificate"]["context"]["objective"]-greedy["certificate"]["context"]["objective"],
            "relevant_line_gain": exact["metrics"]["relevant_lines"]-greedy["metrics"]["relevant_lines"],
            "token_change": exact["metrics"]["rendered_tokens"]-greedy["metrics"]["rendered_tokens"]})
    return {"by_split_method": table, "paired_evaluation": differences,
            "scope": "Pinned source and hand-authored retrieval controls; no model calls or repair-success estimate."}


def run_suite(budgets=(96, 192, 384), *, max_candidates=10):
    budgets = tuple(budgets)
    if not 1 <= len(budgets) <= 8 or len(set(budgets)) != len(budgets) or any(
            type(b) is not int or not 0 <= b <= 4096 for b in budgets):
        raise ValueError("Expected1-8 distinct bounded token budgets")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 12:
        raise ValueError("Benchmark candidate cap must be1-12")
    graph, manifest = fixture_graph()
    calibration_tasks, evaluation_tasks = fixture_tasks(graph)
    rows, calibrations = [], []
    solvers = {"greedy": solve_greedy, "exact": solve_exact}
    for budget in budgets:
        cache = {}
        for task in calibration_tasks+evaluation_tasks:
            instance = build_allocation(graph, task.query, budget, max_candidates=max_candidates)
            for method, solver in solvers.items():
                certificate = solver(instance)
                if verify_selection(instance, certificate)["valid"] is not True:
                    raise RuntimeError("Selection did not independently verify")
                cache[(task.id, method)] = (instance, certificate)
                metrics = retrieval_metrics(instance, certificate, task)
                rows.append({"task_id": task.id, "group": task.group, "budget": budget, "method": method,
                             "split": "calibration" if task in calibration_tasks else "evaluation",
                             "allocation_sha256": instance.fingerprint, "certificate": certificate, "metrics": metrics})
        for method in solvers:
            observations = [observation(*cache[(task.id, method)], task) for task in calibration_tasks]
            calibration = fit_calibration(observations, method=method)
            require_heldout(calibration, evaluation_tasks)
            calibrations.append({"budget": budget, "artifact": calibration})
            for task in evaluation_tasks:
                instance, certificate = cache[(task.id, method)]
                decision = apply_calibration(instance, certificate, calibration, method=method)
                rows.append({"task_id": task.id, "group": task.group, "budget": budget, "method": method+"_selective",
                             "split": "evaluation", "allocation_sha256": instance.fingerprint,
                             "certificate": decision["selection"],
                             "metrics": retrieval_metrics(instance, decision["selection"], task),
                             "decision": {k: v for k, v in decision.items() if k != "selection"}})
                if task.gold:
                    changed, no_gold, intervention = remove_gold_sources(instance, task)
                    removed = solvers[method](changed)
                    rows.append({"task_id": no_gold.id, "group": no_gold.group, "budget": budget,
                                 "method": method, "split": "source_removed", "allocation_sha256": changed.fingerprint,
                                 "certificate": removed, "metrics": retrieval_metrics(changed, removed, no_gold),
                                 "intervention": intervention})
    report = {"protocol": "source-budget-retrieval-v1", "budgets": list(budgets),
              "max_candidates": max_candidates, "fixture": manifest, "source_sha256": source_hashes(),
              "calibration_tasks": [t.to_dict() for t in calibration_tasks],
              "evaluation_tasks": [t.to_dict() for t in evaluation_tasks],
              "calibrations": calibrations, "rows": rows, "summary": summarize(rows)}
    report["sha256"] = digest(report)
    return report


def replay_suite(report):
    try:
        if report["source_sha256"] != source_hashes():
            raise ValueError("Source implementation changed")
        expected = run_suite(report["budgets"], max_candidates=report["max_candidates"])
        if canonical(report) != canonical(expected):
            raise ValueError("Retained experiment does not exactly replay")
        return {"valid": True, "rows": len(report["rows"]), "summary": report["summary"]}
    except (ValueError, KeyError, TypeError, RuntimeError) as error:
        return {"valid": False, "error": str(error)}
