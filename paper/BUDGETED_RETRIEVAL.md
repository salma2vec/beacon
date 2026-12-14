# Source-bound context allocation

This extension separates a checkable allocation objective from downstream repair.
It merges overlapping source spans before counting the exact rendered token cost,
optimizes declared query-feature coverage on a bounded candidate pool, and retains
retrieval controls without claiming an improvement in generated patches.

Primary research informing the protocol:

- [CodeRAG-Bench (NAACL 2025)](https://aclanthology.org/2025.findings-naacl.176/) separates retrieval evaluation from end-to-end code generation.
- [Agent Retrieval Bench (2026)](https://arxiv.org/html/2607.24882v1) uses frozen pre-change repositories, workflow queries and selective no-gold controls.
- [CounterMem (EMNLP 2026)](https://aclanthology.org/2026.findings-emnlp.1054/) motivates holding a system fixed while intervening on available evidence.

The implementation is a small allocation and diagnostics workbench, not a new
general theorem or a claim that lexical coverage equals semantic usefulness.

## Declared optimization problem

An allocation instance contains immutable UTF-8 source files, candidate source
spans, positive integer feature weights and a token budget. A candidate contributes
query tokens found in its indexed source. For selected candidates `S`, the objective
is `sum(weight[f] for f in union(features[c] for c in S))`.

The renderer takes the union of source-line intervals, merges adjacent intervals,
and emits each selected physical LF line once with a `path:start-end` header. The
cost is the exact `cl100k_base` count of this complete string, including headers
and separators. Source SHA-256 values bind recovered excerpts to their snapshot.
Unicode separators inside Python strings do not change physical line coordinates.

The feasible set is not assumed downward closed. Adding a span can bridge two
intervals and remove a repeated header; BPE boundaries also invalidate naive
additive costs. The exhaustive solver therefore never prunes a superset merely
because one subset exceeded its budget. It enumerates at most the caller's
subset/time allowance. `optimal` requires a complete search; otherwise
`budget_limited` retains the best feasible witness and a valid, possibly loose,
global coverage upper bound. Ties prefer fewer rendered tokens, fewer candidates,
then sorted identifiers. Greedy selection is explicitly a heuristic.

`verify_selection` does not import the production renderer or optimizer. It
reconstructs individual line cells, regroups consecutive cells, re-encodes the
rendered text and independently enumerates subsets for an optimality claim.
It shares the immutable schema and tokenizer. If its own budget is insufficient,
it returns `valid: null, status: unknown` even when the selected context is valid.
Exactness applies only to the declared objective and finite candidate pool.

## Scope and resource bounds

Instances contain at most 20 candidates, 256 source files, 2 MiB total source text
and 128 query features. Exact searches and independent checks accept at most
1,048,576 subsets. The default query builder keeps at most 16 candidates. It uses
only the query and immutable index, with integer inverse-frequency feature weights;
gold locations and repair diffs are unavailable to that API. Candidate truncation
can discard relevant source before optimization begins.

The `span_budgeted` and `span_exact` methods integrate with `assemble_context`.
They preserve original graph node IDs for edit-contract construction while
rendering deduplicated spans. Edit-contract formatting has its own token cost;
the context budget here applies to the context artifact, not an entire model
prompt, transport envelope or later numbered-line edit prompt.

## Retrieval evaluation and locked abstention

Retrieval tasks bind gold line spans and no-gold explanations to one corpus hash.
Only the public query enters retrieval. Metrics report recovered gold lines,
complete gold recovery, relevant-line fraction and tokens per recovered line.
No-gold tasks have null recall, not artificial perfect recall for an empty set.
Calibration and evaluation must have disjoint source/question groups and query
texts. This guards this declared split; it is not evidence of unseen-repository
generalization.

The confidence proxy is covered query-feature weight divided by all query-feature
weight. Calibration chooses a rational threshold satisfying the supplied empirical
false-retrieval allowance and maximizing recovered positive controls. It freezes
method, source fingerprint, observations, groups and threshold. Applying it does
not access evaluation labels. A source change requires new calibration; the
finite calibration observation is not a distribution-free risk guarantee.

The source-removal intervention deletes all files containing a task's annotated
evidence and every candidate that touches those files. Remaining query weights
and candidates stay fixed. This is a diagnostic intervention on retrieval
availability, not a measurement of a generator's causal use of context. Calibrated
thresholds are not transferred to the changed corpus.

## Retained experiment

The bundled fixtures are exact copies of `index.py`, `parser.py` and `edits.py`
from [Beacon commit 79cb2e3](https://github.com/salma2vec/beacon/tree/79cb2e39252ffb5b5a91f61d49915170f4627644),
under the repository's MIT license. The manifest records the original paths and
SHA-256 values. They are parsed as text; no fixture code is executed.

Four calibration questions concern indexing or absent external configuration.
Six heldout questions concern source extraction, edit validation or absent
external configuration. Naturalistic descriptions and explicit-symbol questions
are hand-authored controls, not historical issue resolutions. Budgets 96, 192 and 384
and a ten-candidate cap were fixed for the retained run. All 120 rows retain their
selected context, certificate, source fingerprints, metrics and intervention or
calibration provenance. Full replay regenerates the panel and checks every proof.

| Heldout method | Complete positive recovery | False retrieval on no-gold | Abstained |
| --- | ---: | ---: | ---: |
| Greedy | 2/12 | 3/6 | 4/18 |
| Exact coverage | 1/12 | 3/6 | 4/18 |
| Greedy with frozen threshold | 1/12 | 0/6 | 16/18 |
| Exact with frozen threshold | 1/12 | 0/6 | 16/18 |

The exact solver achieved the same coverage objective as greedy on every heldout
pair and reduced aggregate tokens from 2108 to 1976. In one pair, its lower-cost tie
choice lost 22 annotated lines. This is a useful negative result: optimizing a
proxy more precisely can worsen the task metric. The conservative thresholds
removed false retrievals at a substantial coverage cost. After source removal,
both raw methods still returned irrelevant context in 5/12 controls.

These small, correlated controls do not support population confidence intervals
or a benchmark leaderboard claim. No model, paid API, generated patch or unseen
natural issue was evaluated. Earlier negative repair pilot results are preserved.

```bash
beacon-budget benchmark --output /tmp/retrieval.json
beacon-budget replay /tmp/retrieval.json
beacon-budget retrieve ./src "source spans token budget" --budget 256 --output /tmp/context.json
beacon-budget verify /tmp/context.json
```

`solve` accepts a canonical allocation JSON instance. `retrieve` parses a chosen
Python repository without executing it. `verify` ignores caller-supplied
verification summaries and recomputes claims. It exits 2 for an unresolved
optimality check, 1 for invalid evidence and 0 for verified evidence.
