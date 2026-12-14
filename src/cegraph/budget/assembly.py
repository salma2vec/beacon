"""Connect checked span allocation to Beacon's existing context-assembly API."""
from ..models import AssembledContext, ContextChunk, MethodResult
from .candidates import build_allocation
from .solve import solve_exact, solve_greedy
from .verify import verify_selection


def assemble_span_context(graph, query, budget, *, exact=False):
    instance = build_allocation(graph, query, budget)
    certificate = solve_exact(instance) if exact else solve_greedy(instance)
    verified = verify_selection(instance, certificate)
    if verified["valid"] is not True:
        raise RuntimeError("Allocation failed independent validation")
    material = certificate["context"]
    method = "span_exact" if exact else "span_budgeted"
    chunks = [ContextChunk(f"{s['path']}:{s['start']}-{s['end']}", s["text"],
                           graph.token_counter.count(s["text"]), 0.0,
                           {k: s[k] for k in ("path", "start", "end", "source_sha256")})
              for s in material["segments"]]
    context = AssembledContext(method, budget, chunks, material["tokens"],
                               metadata={"render_format": "source_spans_v1"})
    if context.render() != material["rendered"]:
        raise RuntimeError("Public rendering diverged from checked context")
    return MethodResult(method, context, material["selected"], metadata={
        "selection_policy": "query_feature_coverage_after_span_union",
        "allocation_sha256": instance.fingerprint, "certificate": certificate,
        "verification": verified, "query_anchor_node_ids": [],
        "oracle_location_used": False})
