from cegraph import CodebaseGraph, assemble_context
from cegraph.budget.candidates import build_allocation
from cegraph.budget.solve import solve_exact


def test_checked_span_methods_preserve_original_node_ids_and_ignore_privileged_location(tmp_path):
    (tmp_path/"app.py").write_text('def clock(seconds):\n    return seconds+1\n\ndef unrelated():\n    return 0\n')
    graph = CodebaseGraph.from_repo(tmp_path)
    for method in ("span_budgeted", "span_exact"):
        result = assemble_context(graph, "clock seconds", method, 50, bug_location="app.py:5")
        assert result.metadata["oracle_location_used"] is False
        assert all(name in graph.nodes for name in result.selected_node_ids)
        assert result.context.total_tokens == graph.token_counter.count(result.context.render())
        assert result.context.total_tokens <= 50 and result.metadata["verification"]["valid"]


def test_unicode_line_separators_inside_literals_do_not_move_physical_spans(tmp_path):
    source = 'label = "one\u2028two"\n\ndef wanted():\n    return label\n'
    (tmp_path/"app.py").write_text(source)
    graph = CodebaseGraph.from_repo(tmp_path)
    instance = build_allocation(graph, "wanted", 100)
    assert len(instance.sources[0].lines) == 4
    result = solve_exact(instance)
    assert "def wanted():" in result["context"]["rendered"]
    assert result["context"]["segments"][0]["start"] == 3
