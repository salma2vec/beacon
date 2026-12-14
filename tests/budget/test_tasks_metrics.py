from dataclasses import replace
import pytest
from cegraph.budget.model import Source, Span, Candidate, Allocation
from cegraph.budget.solve import solve_exact
from cegraph.budget.tasks import RetrievalTask, corpus_fingerprint, validate_tasks, assert_group_disjoint
from cegraph.budget.metrics import retrieval_metrics


def setup():
    a = Allocation((Source("a.py", "a\nb\nc\n"),),
                   (Candidate("a", (Span("a.py", 1, 2),), frozenset({"a"})),), (("a", 1),), 100)
    t = RetrievalTask("q", "source_a", "where is a handled?", corpus_fingerprint(a.sources),
                      (Span("a.py", 2, 3),))
    return a, t


def test_exact_span_metrics_and_empty_gold_are_distinct():
    a, task = setup()
    metrics = retrieval_metrics(a, solve_exact(a), task)
    assert metrics["relevant_lines"] == 1 and metrics["gold_line_recall"] == .5
    assert metrics["relevant_line_fraction"] == .5 and not metrics["complete_gold_recovered"]
    no_gold = replace(task, gold=(), no_gold_reason="External deployment setting")
    metrics = retrieval_metrics(a, solve_exact(a), no_gold)
    assert metrics["gold_line_recall"] is None and metrics["false_retrieval_no_gold"]
    assert set(task.public_query()) == {"id", "query"}


def test_split_prevents_group_and_text_leakage_and_labels_bind_to_snapshot():
    a, task = setup()
    with pytest.raises(ValueError, match="group"):
        assert_group_disjoint([task], [replace(task, id="other", query="different")])
    with pytest.raises(ValueError, match="query"):
        assert_group_disjoint([task], [replace(task, id="other", group="other", query="WHERE  is A handled?")])
    assert_group_disjoint([task], [replace(task, id="other", group="other", query="Different question")])
    with pytest.raises(ValueError, match="corpus"):
        validate_tasks([task], [Source("a.py", "changed\n")])
    with pytest.raises(ValueError):
        replace(task, gold=())
