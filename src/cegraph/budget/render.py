"""Union source intervals before exact cl100k_base counting, including headers."""
from __future__ import annotations
from collections import defaultdict
from ..tokens import TokenCounter
from .model import Allocation, Span


def selected_candidates(instance: Allocation, selected):
    selected = tuple(selected)
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate selected candidate")
    lookup = {c.id: c for c in instance.candidates}
    if any(name not in lookup for name in selected):
        raise ValueError("Unknown selected candidate")
    return tuple(lookup[name] for name in sorted(selected))


def merged_spans(instance: Allocation, selected) -> tuple[Span, ...]:
    intervals = defaultdict(list)
    for candidate in selected_candidates(instance, selected):
        for span in candidate.spans:
            intervals[span.path].append((span.start, span.end))
    merged = []
    for path, ranges in sorted(intervals.items()):
        start, end = None, None
        for lo, hi in sorted(ranges):
            if start is None:
                start, end = lo, hi
            elif lo <= end+1:
                end = max(end, hi)
            else:
                merged.append(Span(path, start, end))
                start, end = lo, hi
        if start is not None:
            merged.append(Span(path, start, end))
    return tuple(merged)


def objective(instance: Allocation, selected) -> int:
    covered = set()
    for candidate in selected_candidates(instance, selected):
        covered.update(candidate.features)
    return sum(weight for feature, weight in instance.weights if feature in covered)


def materialize(instance: Allocation, selected, counter: TokenCounter | None = None) -> dict:
    chosen = selected_candidates(instance, selected)
    sources = {s.path: s for s in instance.sources}
    segments, blocks = [], []
    for span in merged_spans(instance, selected):
        source = sources[span.path]
        text = "".join(source.lines[span.start-1:span.end])
        segment = {**span.to_dict(), "source_sha256": source.sha256, "text": text}
        segments.append(segment)
        blocks.append(f"# {span.path}:{span.start}-{span.end}\n{text}")
    rendered = "\n\n".join(blocks)
    count = (counter or TokenCounter()).count(rendered)
    physical = sum(s["end"]-s["start"]+1 for s in segments)
    requested = sum(s.end-s.start+1 for c in chosen for s in c.spans)
    return {"selected": [c.id for c in chosen], "segments": segments, "rendered": rendered,
            "tokenizer": "cl100k_base", "tokens": count, "objective": objective(instance, selected),
            "unique_source_lines": physical, "duplicate_lines_removed": requested-physical}
