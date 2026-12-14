from dataclasses import replace
import pytest
from cegraph.budget.model import Source, Span, Candidate, Allocation
from cegraph.budget.render import materialize
from cegraph.budget.solve import solve_exact, solve_greedy


def fixture():
    return Allocation((Source("a.py", "one\ntwo\nthree\n"),),
        (Candidate("a", (Span("a.py", 1, 1),), frozenset({"a"})),
         Candidate("b", (Span("a.py", 2, 2),), frozenset({"b"})),
         Candidate("c", (Span("a.py", 3, 3),), frozenset({"a", "c"}))),
        (("a", 2), ("b", 4), ("c", 3)), 100)


def test_exact_objective_and_explicit_incomplete_search():
    a = fixture()
    result = solve_exact(a)
    assert result["status"] == "optimal" and result["context"]["objective"] == 9
    assert result["context"]["selected"] == ["b", "c"]
    limited = solve_exact(a, max_subsets=1)
    assert limited["status"] == "budget_limited"
    assert limited["context"]["tokens"] == 0 and limited["objective_upper_bound"] == 9
    assert solve_greedy(a)["status"] == "heuristic"
    assert solve_exact(replace(a, budget=0))["context"]["selected"] == []


def test_overbudget_subset_does_not_make_its_superset_infeasible():
    path = "long_"*15+"file.py"
    a = Allocation((Source(path, "x\ny\nz\n"),),
        (Candidate("disjoint", (Span(path, 1, 1), Span(path, 3, 3)), frozenset({"a"})),
         Candidate("bridge", (Span(path, 2, 2),), frozenset({"b"}))), (("a", 3), ("b", 2)), 1000)
    union = materialize(a, ["disjoint", "bridge"])
    assert materialize(a, ["disjoint"])["tokens"] > union["tokens"]
    result = solve_exact(replace(a, budget=union["tokens"]))
    assert result["context"]["selected"] == ["bridge", "disjoint"]
    assert result["context"]["objective"] == 5


@pytest.mark.parametrize("budget", [0, True, 1048577])
def test_invalid_state_budgets_rejected(budget):
    with pytest.raises(ValueError):
        solve_exact(fixture(), max_subsets=budget)


def test_time_limit_is_unknown_not_an_optimal_empty_selection(monkeypatch):
    times = iter([0.0, 2.0])
    monkeypatch.setattr("cegraph.budget.solve.time.monotonic", lambda: next(times))
    result = solve_exact(fixture(), max_seconds=1)
    assert result["status"] == "budget_limited" and result["examined_subsets"] == 0
