# RAG retrieval quality gate

[![CI](https://github.com/rxlee123/rag-eval-action/actions/workflows/ci.yml/badge.svg)](https://github.com/rxlee123/rag-eval-action/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/rxlee123/rag-eval-action)](https://github.com/rxlee123/rag-eval-action/releases/tag/v1.0.0) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Check how well your retriever ranks the documents you expect. Compare chunking strategies by running each against the same labeled queries and inspecting missed documents, chunk sizes and latency. The evaluator runs locally on the runner using only Python 3.12’s standard library. It makes no model calls and requires no API key.

## Add a workflow

Save this as `.github/workflows/retrieval.yml`. Commit [the sample file](examples/rag-eval.jsonl) at `examples/rag-eval.jsonl` for a smoke test. For a live regression check, have your pipeline regenerate the ranked IDs from the current retriever before this step.

```yaml
name: Retrieval quality
on: [push, pull_request]
permissions:
  contents: read
jobs:
  retrieval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: rxlee123/rag-eval-action@v1
        id: retrieval
        with:
          eval-file: examples/rag-eval.jsonl
          top-k: '5'
          min-recall-at-k: '0.80'
          min-mrr: '0.70'
          min-ndcg-at-k: '0.75'
          max-p95-latency-ms: '0'
          fail-on-regression: 'true'
```

Only `eval-file` is required. The remaining inputs show their defaults. The composite action sets up Python 3.12 using `actions/setup-python`.

## Input

Use a UTF-8 JSON array, a single object, or one object per line.

```json
{"query_id":"refunds","expected_doc_ids":["policy"],"retrieved_doc_ids":["faq","policy"],"chunk_tokens":[160,240],"latency_ms":48}
```

Use nonempty string IDs and a unique `query_id` per case. Supply at least one relevant ID and order retrieved IDs best first. Empty retrievals score zero. Optional `chunk_tokens` accepts a nonnegative integer or list of such integers. Optional `latency_ms` accepts a nonnegative number. Query IDs appear in the report and Job Summary, so use public-safe labels.

## Example Job Summary

### RAG evaluation — PASS

2 queries · 0 zero hits

| Metric | Score | Minimum |
|---|---:|---:|
| Recall@5 | 1.0000 | 0.8000 |
| Precision@5 | 0.3000 | — |
| Hit rate@5 | 1.0000 | — |
| MRR | 0.7500 | 0.7000 |
| nDCG@5 | 0.8155 | 0.7500 |

**chunk_tokens** · n=4 · mean 200.00 · p95 240.00

**latency_ms** · n=2 · mean 42.00 · p95 48.00

### Lowest recall

| Query | Recall | nDCG |
|---|---:|---:|
| `refunds` | 1.0000 | 0.6309 |
| `shipping` | 1.0000 | 1.0000 |

## Scoring and outputs

Each query has equal weight. Expected IDs form a set. Repeated retrieved IDs occupy ranks and earn credit only once.

- Recall divides distinct hits in the first *k* ranks by the number of relevant IDs. Precision divides by *k*, even for a short list. Hit rate counts the fraction of queries with any top-*k* hit.
- MRR averages the reciprocal rank of the first hit across the full ranking. A miss contributes zero.
- Binary nDCG divides the sum of `1/log2(rank+1)` for top-*k* hits by the ideal sum for that query.
- p95 uses nearest rank. A positive latency limit requires latency on every query. Zero disables the latency gate. Chunk statistics pool all supplied sizes.

The gate compares unrounded scores to inclusive thresholds. Set `fail-on-regression: 'false'` for an advisory run. A breach still sets `status` to `fail`. Invalid input always fails the step.

Step outputs are `status` (`pass` or `fail`), `recall-at-k`, `mrr`, `ndcg-at-k`, `hit-rate-at-k` and `report-path`. The workspace file `rag-eval-report.json` includes precision, all per-query scores, zero-hit IDs, the five lowest-ranked cases by recall, thresholds, failures and descriptive statistics. Copy the file between runs if evaluating multiple configurations in one job.

## Run locally

```sh
EVAL_FILE=examples/rag-eval.jsonl python3.12 src/rag_eval_action.py
# For development, install pytest in a virtual environment and run
python3.12 -m pytest -q
```

## Optional resources

The action is free under the [MIT license](LICENSE). For more evaluation workflows, see the [RAG & Chunking Eval Pro Kit ($19)](https://rxlee3.gumroad.com/l/svysul) for retrieval, chunking, faithfulness and CI templates, or the [RannyX Complete 5-in-1 AI Agent & MCP Engineering Suite ($39)](https://rxlee3.gumroad.com/l/qklfjg) with 521 tests and $52 in bundle savings. [Browse the storefront](https://rxlee123.github.io/).

The [7-in-1 All-Access Suite ($49)](https://rxlee3.gumroad.com/l/memccg) saves $80 compared with buying all seven kits separately.

## Related RannyX Actions & Engineering Guides

- Sibling Actions: [AgentEval CI](https://github.com/rxlee123/agent-eval-action) · [LLM Cost Gate](https://github.com/rxlee123/llm-cost-gate-action) · [MCP Contract Lint](https://github.com/rxlee123/mcp-contract-lint-action)
- Engineering guides: [rxlee123.github.io/#guides](https://rxlee123.github.io/#guides)
- All CI gates: [rxlee123.github.io/#actions](https://rxlee123.github.io/#actions)

## RannyX tools, servers & services

Preview chunk boundaries and overlap in the [RAG Chunking Visualizer](https://rxlee123.github.io/tools/rag-chunk-visualizer.html), then check retrieval scores in the [RAG Eval Sandbox](https://rxlee123.github.io/tools/rag-eval-sandbox.html). Both are free [browser tools](https://rxlee123.github.io/tools/) with no CDN dependencies.

For a machine-readable overlap report before indexing, run [`rag_chunk_audit.py`](https://gist.github.com/rxlee123/2aab5d272cfcfad0874947cb269df134) with `notes.md --json`.

Estimate index size and monthly embedding costs with [`rag_vector_cost_calc.py`](https://gist.github.com/rxlee123/7abc44ce4a52ed87ae1f016e9a4d05f7).

Compare scenarios in your browser with the [RAG Embedding & Index Cost Calculator](https://rxlee123.github.io/tools/rag-embedding-index-cost-calculator.html).

Related live Official MCP Registry / GHCR Docker servers: [agent-ci-mcp-server](https://github.com/rxlee123/agent-ci-mcp-server) (`io.github.rxlee123/agent-ci-mcp-server`, `ghcr.io/rxlee123/agent-ci-mcp-server`), [mcp-guard-mcp-server](https://github.com/rxlee123/mcp-guard-mcp-server) (`io.github.rxlee123/mcp-guard-mcp-server`, `ghcr.io/rxlee123/mcp-guard-mcp-server`), and [rag-eval-mcp-server](https://github.com/rxlee123/rag-eval-mcp-server) (`io.github.rxlee123/rag-eval-mcp-server`, `ghcr.io/rxlee123/rag-eval-mcp-server`).

[RannyX Engineering Studio fixed-scope services](https://rxlee123.github.io/#services) · [RAG & Chunking Eval Pro Kit ($19)](https://rxlee3.gumroad.com/l/svysul) · [Complete 5-in-1 Suite ($39)](https://rxlee3.gumroad.com/l/qklfjg).

<!-- RannyX ecosystem links -->

Tool #20: [LLM Context-Window Packer](https://rxlee123.github.io/tools/llm-context-window-packer.html) — fit prompts, RAG context, and tool output to a model budget.
