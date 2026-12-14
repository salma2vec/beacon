"""Immutable bounded allocation instances with recoverable source-line spans."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import PurePosixPath
import re


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def path_name(path):
    if not isinstance(path, str) or not path or len(path) > 256 or any(ord(c) < 32 for c in path):
        raise ValueError("Invalid source path")
    p = PurePosixPath(path)
    if p.is_absolute() or p.as_posix() != path or ".." in p.parts or "\\" in path:
        raise ValueError("Source paths must be canonical repository-relative POSIX paths")
    return path


@dataclass(frozen=True)
class Source:
    path: str
    text: str

    def __post_init__(self):
        path_name(self.path)
        if not isinstance(self.text, str) or len(self.text.encode()) > 1048576 or "\0" in self.text:
            raise ValueError("Source exceeds bounded UTF-8 contract")

    @property
    def lines(self):
        # Indexed Python files use normalized physical LF lines. Unicode line
        # separators inside strings must not shift AST source coordinates.
        parts = self.text.split("\n")
        return tuple([part+"\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else []))

    @property
    def sha256(self):
        return hashlib.sha256(self.text.encode()).hexdigest()

    def to_dict(self):
        return {"path": self.path, "text": self.text}


@dataclass(frozen=True, order=True)
class Span:
    path: str
    start: int
    end: int

    def __post_init__(self):
        path_name(self.path)
        if type(self.start) is not int or type(self.end) is not int or not 1 <= self.start <= self.end:
            raise ValueError("Span lines must be positive ordered integers")

    def to_dict(self):
        return {"path": self.path, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class Candidate:
    id: str
    spans: tuple[Span, ...]
    features: frozenset[str]

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[A-Za-z0-9_./:@-]{1,256}", self.id):
            raise ValueError("Invalid candidate identifier")
        object.__setattr__(self, "spans", tuple(sorted(set(self.spans))))
        object.__setattr__(self, "features", frozenset(self.features))
        if not 1 <= len(self.spans) <= 16 or not all(isinstance(s, Span) for s in self.spans):
            raise ValueError("Candidate requires one to16 source spans")
        if any(not isinstance(f, str) or not re.fullmatch(r"[a-z_][a-z0-9_]{0,95}", f) for f in self.features):
            raise ValueError("Invalid lexical feature")

    def to_dict(self):
        return {"id": self.id, "spans": [s.to_dict() for s in self.spans],
                "features": sorted(self.features)}


@dataclass(frozen=True)
class Allocation:
    sources: tuple[Source, ...]
    candidates: tuple[Candidate, ...]
    weights: tuple[tuple[str, int], ...]
    budget: int

    def __post_init__(self):
        object.__setattr__(self, "sources", tuple(sorted(self.sources, key=lambda s: s.path)))
        object.__setattr__(self, "candidates", tuple(sorted(self.candidates, key=lambda c: c.id)))
        object.__setattr__(self, "weights", tuple(sorted(tuple(x) for x in self.weights)))
        if not 1 <= len(self.sources) <= 256 or len(self.candidates) > 20:
            raise ValueError("Expected1-256 sources and at most20 candidates")
        if sum(len(s.text.encode()) for s in self.sources) > 2097152:
            raise ValueError("Total source text exceeds2MiB")
        if type(self.budget) is not int or not 0 <= self.budget <= 1000000:
            raise ValueError("Invalid token budget")
        source_map = {s.path: s for s in self.sources}
        if len(source_map) != len(self.sources) or len({c.id for c in self.candidates}) != len(self.candidates):
            raise ValueError("Duplicate source path or candidate ID")
        weights = dict(self.weights)
        if len(weights) != len(self.weights) or len(weights) > 128 or any(
                not isinstance(k, str) or not re.fullmatch(r"[a-z_][a-z0-9_]{0,95}", k)
                or type(v) is not int or not 1 <= v <= 1000000 for k, v in self.weights):
            raise ValueError("Invalid positive integer feature weights")
        for candidate in self.candidates:
            if candidate.features - weights.keys():
                raise ValueError("Candidate contains unweighted features")
            for span in candidate.spans:
                if span.path not in source_map or span.end > len(source_map[span.path].lines):
                    raise ValueError("Candidate span is outside the immutable source")

    def to_dict(self):
        return {"schema_version": 1, "sources": [s.to_dict() for s in self.sources],
                "candidates": [c.to_dict() for c in self.candidates],
                "weights": dict(self.weights), "budget": self.budget}

    @property
    def fingerprint(self):
        return digest(self.to_dict())

    @classmethod
    def from_dict(cls, obj):
        if not isinstance(obj, dict) or set(obj) != {"schema_version", "sources", "candidates", "weights", "budget"}:
            raise ValueError("Invalid allocation fields")
        if type(obj["schema_version"]) is not int or obj["schema_version"] != 1:
            raise ValueError("Unsupported schema")
        if not isinstance(obj["sources"], list) or not isinstance(obj["candidates"], list) or not isinstance(obj["weights"], dict):
            raise ValueError("Invalid allocation containers")
        sources = []
        for s in obj["sources"]:
            if not isinstance(s, dict) or set(s) != {"path", "text"}:
                raise ValueError("Invalid source fields")
            sources.append(Source(**s))
        candidates = []
        for c in obj["candidates"]:
            if not isinstance(c, dict) or set(c) != {"id", "spans", "features"}:
                raise ValueError("Invalid candidate fields")
            spans = []
            for s in c["spans"]:
                if not isinstance(s, dict) or set(s) != {"path", "start", "end"}:
                    raise ValueError("Invalid span fields")
                spans.append(Span(**s))
            candidates.append(Candidate(c["id"], tuple(spans), frozenset(c["features"])))
        return cls(tuple(sources), tuple(candidates), tuple(obj["weights"].items()), obj["budget"])
