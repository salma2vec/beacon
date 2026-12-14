from copy import deepcopy
from dataclasses import replace
import random
import pytest
from cegraph.budget.model import Source, Span, Candidate, Allocation
from cegraph.budget.solve import solve_exact, solve_greedy
from cegraph.budget.verify import verify_selection


def instance():
    return Allocation((Source("x.py", "alpha\nbeta\ngamma\n"),),
        (Candidate("a", (Span("x.py", 1, 1),), frozenset({"alpha"})),
         Candidate("b", (Span("x.py", 2, 3),), frozenset({"beta"}))),
        (("alpha", 2), ("beta", 5)), 100)


def test_checker_is_independent_of_renderer_and_solver(monkeypatch):
    a = instance()
    certificate = solve_exact(a)
    def blocked(*args, **kwargs):
        raise AssertionError("Forbidden production helper")
    monkeypatch.setattr("cegraph.budget.render.materialize", blocked)
    monkeypatch.setattr("cegraph.budget.solve.solve_exact", blocked)
    assert verify_selection(a, certificate)["valid"]


@pytest.mark.parametrize("mutate", [
    lambda c: c["context"].update(tokens=0),
    lambda c: c["context"].update(objective=True),
    lambda c: c["context"].update(rendered="fabricated"),
    lambda c: c.update(instance_sha256="0"*64),
    lambda c: c.update(objective_upper_bound=100),
    lambda c: c["context"]["segments"][0].update(source_sha256="0"*64),
])
def test_forged_source_cost_score_and_evidence_rejected(mutate):
    a = instance()
    cert = solve_exact(a)
    mutate(cert)
    assert verify_selection(a, cert)["valid"] is False


def test_unproved_optimality_returns_unknown_and_false_optimum_is_rejected():
    a = instance()
    assert verify_selection(a, solve_exact(a), max_subsets=1)["valid"] is None
    cert = solve_exact(a, max_subsets=1)
    cert.update(status="optimal", examined_subsets=4, objective_upper_bound=0)
    checked = verify_selection(a, cert)
    assert checked["valid"] is False and checked["better_selection"]
    assert verify_selection(a, solve_greedy(a))["optimality"] == "not_claimed"


def test_seeded_tiny_instances_have_independently_verified_optima():
    rng = random.Random(741)
    for _ in range(16):
        source = Source("x.py", "".join(f"value_{i} = {i}\n" for i in range(6)))
        cs = []
        for i in range(5):
            lo = rng.randint(1, 6)
            hi = rng.randint(lo, 6)
            cs.append(Candidate(str(i), (Span("x.py", lo, hi),), frozenset(rng.sample(["a", "b", "c"], rng.randint(0, 3)))))
        a = Allocation((source,), tuple(cs), (("a", 2), ("b", 3), ("c", 7)), rng.randint(0, 70))
        cert = solve_exact(a)
        assert verify_selection(a, cert)["valid"] is True
