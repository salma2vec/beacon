from cegraph import CodebaseGraph
from cegraph.budget.candidates import build_allocation


def test_candidate_builder_uses_query_source_only_and_retains_snapshot(tmp_path):
    (tmp_path/"app.py").write_text('def expiry(seconds):\n    """Convert seconds to expiry time."""\n    return seconds+1\n\ndef unrelated():\n    return 0\n')
    graph = CodebaseGraph.from_repo(tmp_path)
    a = build_allocation(graph, "expiry seconds", 100)
    assert all(c.features <= {"expiry", "seconds"} for c in a.candidates)
    assert any("expiry" in c.id for c in a.candidates)
    assert all("unrelated" not in c.id for c in a.candidates)
    (tmp_path/"app.py").write_text("changed on disk")
    assert build_allocation(graph, "expiry seconds", 100).fingerprint == a.fingerprint
    assert len(build_allocation(graph, "expiry seconds", 100, max_candidates=1).candidates) == 1


def test_unmatched_query_returns_empty_pool_without_oracle_target_injection(tmp_path):
    (tmp_path/"app.py").write_text("def f():\n    return 1\n")
    graph = CodebaseGraph.from_repo(tmp_path)
    assert build_allocation(graph, "external deployment configuration", 100).candidates == ()
