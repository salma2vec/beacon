# Beacon

Beacon assembles Python code context under a strict token budget and measures whether that context supports a working repair. It builds a symbol graph, compares lexical BM25 and graph-based retrieval variants, and renders each candidate context before recounting its tokens.

The source-budget workbench merges overlapping source lines before rendering. It provides deterministic greedy selection, bounded exact search, and an independent checker that reconstructs source spans and verifies finite-pool optima. Query-only candidate construction, group-disjoint abstention calibration and source-removal controls make allocation claims separately inspectable from retrieval usefulness.

The repair harness evaluates pinned mutations in temporary working copies. Before testing a model, it verifies that the original program passes, the mutation fails and a known repair restores the tests. Patch targets are restricted. Reports retain task, source, prompt and response hashes alongside raw model output and test results.

## Run

Requires Python 3.11+. The offline benchmark creates a tiny local Git repository and exercises the repair checks without model calls. Run target-code tests only on trusted repositories.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m examples.offline_benchmark --output /tmp/beacon-control
beacon-budget retrieve ./src "render context token budget" --budget 256 --output /tmp/context.json
beacon-budget verify /tmp/context.json
beacon-budget replay examples/results/source-budget-retrieval-v1.json
```

## Evidence and scope

The retained [Boltons pilot](examples/results/boltons-pilot/README.md) contains three pinned single-line mutations and **18 passing known-repair controls**. The [edit-format pilot](examples/results/edit-format-pilot/README.md) preserves the model responses, patch failures and behavioral probes needed to inspect each attempt.

The [source-budget experiment](examples/results/source-budget-retrieval-v1.json) retains 120 paired rows over three pinned source files, ten maintenance questions and three budgets. On the heldout positive questions, exact coverage optimization fully recovered the annotated source in 1/12 trials versus 2/12 for greedy selection. Both retrieved irrelevant context on 3/6 no-gold trials. Frozen abstention thresholds removed those false retrievals while abstaining on 16/18 heldout trials each. The result exposes an objective mismatch; optimal lexical coverage does not establish useful context.

These are exposed, hand-authored controls. The current evidence validates the allocation and evaluation machinery; it does not establish autonomous repair or superiority on unseen natural issues. The vector baseline uses hashed token features. CI runs the full suite, archived replay and installed-wheel checks on Python 3.11/3.12.

Related work: [Agent Retrieval Bench (Qin & Xie, 2026)](https://arxiv.org/abs/2607.24882) and [SWE-bench (Jimenez et al.)](https://arxiv.org/abs/2310.06770).

[MIT license](LICENSE) / [Boltons attribution](examples/results/boltons-pilot/BOLTONS-LICENSE).

[Allocation mathematics, protocol and limitations](paper/BUDGETED_RETRIEVAL.md).
