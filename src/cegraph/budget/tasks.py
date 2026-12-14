"""Retrieval labels are separated from inference inputs and bound to a source snapshot."""
from __future__ import annotations
from dataclasses import dataclass
import re
from .model import Source, Span, digest


def corpus_fingerprint(sources):
    return digest({s.path: s.sha256 for s in sorted(sources, key=lambda s: s.path)})


@dataclass(frozen=True)
class RetrievalTask:
    id: str
    group: str
    query: str
    corpus_sha256: str
    gold: tuple[Span, ...]
    no_gold_reason: str = ""

    def __post_init__(self):
        if any(not isinstance(x, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,96}", x) for x in (self.id, self.group)):
            raise ValueError("Invalid task/group identifier")
        if not isinstance(self.query, str) or not self.query.strip() or len(self.query.encode()) > 8192:
            raise ValueError("Invalid task query")
        if not isinstance(self.corpus_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.corpus_sha256):
            raise ValueError("Invalid corpus fingerprint")
        object.__setattr__(self, "gold", tuple(sorted(set(self.gold))))
        if len(self.gold) > 16 or any(not isinstance(s, Span) for s in self.gold):
            raise ValueError("Invalid gold spans")
        if not isinstance(self.no_gold_reason, str) or len(self.no_gold_reason) > 2048:
            raise ValueError("Invalid no-gold explanation")
        if bool(self.gold) == bool(self.no_gold_reason):
            raise ValueError("Provide gold spans or an explicit no-gold reason")

    def public_query(self):
        return {"id": self.id, "query": self.query}

    def to_dict(self):
        return {"id": self.id, "group": self.group, "query": self.query,
                "corpus_sha256": self.corpus_sha256, "gold": [s.to_dict() for s in self.gold],
                "no_gold_reason": self.no_gold_reason}


def validate_tasks(tasks, sources):
    tasks, sources = tuple(tasks), tuple(sources)
    if not 1 <= len(tasks) <= 1024 or len({t.id for t in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique and bounded")
    lookup = {s.path: s for s in sources}
    fingerprint = corpus_fingerprint(sources)
    for task in tasks:
        if task.corpus_sha256 != fingerprint:
            raise ValueError("Task labels belong to a different corpus")
        for span in task.gold:
            if span.path not in lookup or span.end > len(lookup[span.path].lines):
                raise ValueError("Gold span is outside the source snapshot")


def assert_group_disjoint(calibration, evaluation):
    left, right = tuple(calibration), tuple(evaluation)
    if not left or not right:
        raise ValueError("Both calibration and evaluation sets must be nonempty")
    if {t.group for t in left} & {t.group for t in right}:
        raise ValueError("Calibration and evaluation share a source/question group")
    normalized = lambda t: " ".join(t.query.casefold().split())
    if {normalized(t) for t in left} & {normalized(t) for t in right}:
        raise ValueError("Duplicate query crosses the split")
    if {t.id for t in left} & {t.id for t in right}:
        raise ValueError("Task ID crosses the split")
