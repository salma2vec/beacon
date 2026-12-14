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
