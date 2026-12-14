"""Build a finite allocation pool using only the query and indexed source."""
from __future__ import annotations
from ..graph import CodebaseGraph
from ..index import tokenize
from .model import Allocation, Candidate, Source, Span

STOPWORDS = frozenset("a an the this that is are be to of in on for from with and or when should please fix bug error".split())


def build_allocation(graph: CodebaseGraph, query: str, budget: int, *, max_candidates: int = 16) -> Allocation:
    if not isinstance(query, str) or len(query.encode()) > 8192:
        raise ValueError("Query must be at most8192 bytes")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 20:
        raise ValueError("Candidate limit must be1-20")
    terms = frozenset(t for t in tokenize(query) if t not in STOPWORDS and len(t) <= 96)
    if len(terms) > 128:
        raise ValueError("Query contains too many distinct features")
    paths = sorted({node.file_path for node in graph.nodes.values()})
    if not paths:
        raise ValueError("Repository contains no indexed source")
    sources = tuple(Source(path, graph.source_for_file(path)) for path in paths)
    source_map = {s.path: s for s in sources}
    features = {name: frozenset(tokenize(node.source)) & terms
                for name, node in graph.nodes.items()}
    n = max(1, len(features))
    # Integer inverse-document-frequency weights avoid floating objective ties.
    weights = tuple((term, 1+(n+1)//(1+sum(term in fs for fs in features.values())))
                    for term in sorted(terms))
    weight_map = dict(weights)
    rank = sorted((name for name, fs in features.items() if fs),
                  key=lambda name: (-sum(weight_map[f] for f in features[name]),
                                    graph.nodes[name].end_lineno-graph.nodes[name].lineno+1, name))
    candidates = tuple(Candidate(name,
        (Span(graph.nodes[name].file_path, graph.nodes[name].lineno,
              len(source_map[graph.nodes[name].file_path].lines)
              if graph.nodes[name].kind.value == "module" else graph.nodes[name].end_lineno),),
        features[name]) for name in rank[:max_candidates])
    return Allocation(sources, candidates, weights, budget)
