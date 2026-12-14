# Beacon

Beacon assembles Python code context under a strict token budget and measures whether that context supports a working repair. It builds a symbol graph, compares lexical BM25 and graph-based retrieval variants, and renders each candidate context before recounting its tokens.

The repair harness evaluates pinned mutations in temporary working copies. Before testing a model, it verifies that the original program passes, the mutation fails and a known repair restores the tests. Patch targets are restricted. Reports retain task, source, prompt and response hashes alongside raw model output and test results.

## Run

Requires Python 3.11+. The offline benchmark creates a tiny local Git repository and exercises the repair checks without model calls. Run target-code tests only on trusted repositories.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m examples.offline_benchmark --output /tmp/beacon-control
```

## Evidence and scope

The retained [Boltons pilot](examples/results/boltons-pilot/README.md) contains three pinned single-line mutations and **18 passing known-repair controls**. The [edit-format pilot](examples/results/edit-format-pilot/README.md) preserves the model responses, patch failures and behavioral probes needed to inspect each attempt.

These are exposed synthetic tasks. The current evidence validates parts of the evaluation harness; it does not establish reliable autonomous repair or a retrieval advantage on unseen natural issues. The vector baseline uses hashed token features. CI runs unit tests and builds the package.

Related work: [Agent Retrieval Bench (Qin & Xie, 2026)](https://arxiv.org/abs/2607.24882) and [SWE-bench (Jimenez et al.)](https://arxiv.org/abs/2310.06770).

[MIT license](LICENSE) / [Boltons attribution](examples/results/boltons-pilot/BOLTONS-LICENSE).
