"""Offline source-bound retrieval, allocation and independent artifact verification."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import tempfile
from ..graph import CodebaseGraph
from .candidates import build_allocation
from .experiments import run_suite, replay_suite
from .model import Allocation
from .solve import solve_exact, solve_greedy
from .verify import verify_selection


def _read(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(16*1024*1024+1)
    if len(raw) > 16*1024*1024:
        raise ValueError("Artifact exceeds16MiB")
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON field")
            obj[key] = value
        return obj
    def reject(value):
        raise ValueError("Nonfinite JSON value")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def _write(value, path):
    data = json.dumps(value, indent=2, allow_nan=False)+"\n"
    if path is None:
        print(data, end="")
        return
    output = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".beacon-", dir=output.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(data)
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve")
    solve.add_argument("instance")
    retrieve = commands.add_parser("retrieve")
    retrieve.add_argument("repository")
    retrieve.add_argument("query")
    retrieve.add_argument("--budget", type=int, required=True)
    retrieve.add_argument("--max-candidates", type=int, default=16)
    for sub in (solve, retrieve):
        sub.add_argument("--method", choices=("exact", "greedy"), default="exact")
        sub.add_argument("--max-subsets", type=int, default=65536)
        sub.add_argument("--max-seconds", type=float)
    verify = commands.add_parser("verify")
    verify.add_argument("artifact")
    verify.add_argument("--max-subsets", type=int, default=65536)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--budgets", default="96,192,384")
    benchmark.add_argument("--max-candidates", type=int, default=10)
    replay = commands.add_parser("replay")
    replay.add_argument("artifact")
    for sub in (solve, retrieve, verify, benchmark, replay):
        sub.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        if args.command in ("solve", "retrieve"):
            if args.command == "solve":
                instance = Allocation.from_dict(_read(args.instance))
            else:
                graph = CodebaseGraph.from_repo(Path(args.repository))
                instance = build_allocation(graph, args.query, args.budget, max_candidates=args.max_candidates)
            certificate = (solve_exact(instance, max_subsets=args.max_subsets, max_seconds=args.max_seconds)
                           if args.method == "exact" else solve_greedy(instance))
            checked = verify_selection(instance, certificate, max_subsets=args.max_subsets)
            result = {"instance": instance.to_dict(), "certificate": certificate, "verification": checked}
        elif args.command == "verify":
            artifact = _read(args.artifact)
            if not isinstance(artifact, dict) or set(artifact) != {"instance", "certificate", "verification"}:
                raise ValueError("Invalid allocation artifact fields")
            result = verify_selection(Allocation.from_dict(artifact["instance"]), artifact["certificate"],
                                      max_subsets=args.max_subsets)
        elif args.command == "benchmark":
            result = run_suite(tuple(int(x) for x in args.budgets.split(",")), max_candidates=args.max_candidates)
        else:
            result = replay_suite(_read(args.artifact))
        _write(result, args.output)
        return 2 if result.get("status") == "unknown" else 1 if result.get("valid") is False else 0
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, RecursionError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
