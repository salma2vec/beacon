import pytest
from cegraph.budget.model import Source, Span, Candidate, Allocation
from cegraph.budget.render import materialize
from cegraph.tokens import TokenCounter


def test_nested_and_adjacent_spans_emit_each_source_line_once():
    source = Source("a.py", "one\ntwo\nthree\nfour\nfive\n")
    candidates = (Candidate("parent", (Span("a.py", 1, 4),), frozenset({"one"})),
                  Candidate("child", (Span("a.py", 2, 3),), frozenset({"two"})),
                  Candidate("tail", (Span("a.py", 5, 5),), frozenset()))
    a = Allocation((source,), candidates, (("one", 2), ("two", 3)), 100)
    result = materialize(a, ["tail", "child", "parent"])
    assert result["rendered"] == "# a.py:1-5\none\ntwo\nthree\nfour\nfive\n"
    assert result["tokens"] == TokenCounter().count(result["rendered"])
    assert result["unique_source_lines"] == 5 and result["duplicate_lines_removed"] == 2
    assert result["objective"] == 5
    assert result == materialize(a, ["parent", "tail", "child"])


def test_gaps_remain_explicit_and_special_token_strings_are_literal():
    a = Allocation((Source("a.py", "<|endoftext|>\nhidden\nvisible"),),
        (Candidate("a", (Span("a.py", 1, 1), Span("a.py", 3, 3)), frozenset()),), (), 200)
    result = materialize(a, ["a"])
    assert "hidden" not in result["rendered"]
    assert len(result["segments"]) == 2
    assert materialize(a, [])["tokens"] == 0
    with pytest.raises(ValueError):
        materialize(a, ["a", "a"])
    with pytest.raises(ValueError):
        materialize(a, ["unknown"])
