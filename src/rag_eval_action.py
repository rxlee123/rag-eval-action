"""Offline retrieval quality gate. Python 3.12 standard library only."""

import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

REPORT = Path("rag-eval-report.json")
METRICS = {
    "recall-at-k": "Recall@{k}",
    "precision-at-k": "Precision@{k}",
    "hit-rate-at-k": "Hit rate@{k}",
    "mrr": "MRR",
    "ndcg-at-k": "nDCG@{k}",
}


def valid_id(value):
    return isinstance(value, str) and value.strip() and value.isprintable()


def load_cases(path):
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
        rows = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        rows = []
        for number, line in enumerate(text.split("\n"), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    raise ValueError(f"Invalid JSON at line {number}") from None
    if not rows:
        raise ValueError("No evaluation cases")
    seen = set()
    for i, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or not valid_id(row.get("query_id"))
            or row["query_id"] in seen
        ):
            raise ValueError(f"Case {i}: expected unique, nonempty query_id")
        seen.add(row["query_id"])
        for key in ("expected_doc_ids", "retrieved_doc_ids"):
            ids = row.get(key)
            if (
                not isinstance(ids, list)
                or not all(map(valid_id, ids))
                or (key == "expected_doc_ids" and not ids)
            ):
                raise ValueError(f"Case {i}: invalid {key}")
        if "latency_ms" in row:
            ms = row["latency_ms"]
            if type(ms) not in (float, int) or not math.isfinite(ms) or ms < 0:
                raise ValueError(f"Case {i}: invalid latency_ms")
        tokens = row.get("chunk_tokens", [])
        if not isinstance(tokens, list):
            tokens = [tokens]
        if any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError(f"Case {i}: invalid chunk_tokens")
        row["chunk_tokens"] = tokens
    return rows


def score(row, k):
    relevant = set(row["expected_doc_ids"])
    ranks = []
    for rank, doc in enumerate(row["retrieved_doc_ids"], 1):
        if doc in relevant:
            ranks.append(rank)
            relevant.remove(doc)  # Repeated hits consume rank but earn no extra credit.
    hits = [rank for rank in ranks if rank <= k]
    ideal = min(k, len(relevant) + len(ranks))

    def dcg(positions):
        return math.fsum(1 / math.log2(rank + 1) for rank in positions)

    return {
        "query_id": row["query_id"],
        "recall-at-k": len(hits) / (len(relevant) + len(ranks)),
        "precision-at-k": len(hits) / k,
        "hit-rate-at-k": int(bool(hits)),
        "mrr": 1 / ranks[0] if ranks else 0,
        "ndcg-at-k": dcg(hits) / dcg(range(1, ideal + 1)),
    }


def stats(values):
    if not values:
        return None
    values.sort()
    return {
        "count": len(values),
        "min": values[0],
        "mean": mean(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "max": values[-1],
    }


def evaluate(rows, k, minimums, limit):
    queries = [score(row, k) for row in rows]
    metrics = {key: mean(q[key] for q in queries) for key in METRICS}
    latency = stats([r["latency_ms"] for r in rows if "latency_ms" in r])
    chunks = stats([t for r in rows for t in r["chunk_tokens"]])
    failures = [key for key, value in minimums.items() if metrics[key] < value]
    if limit and (
        not latency or latency["count"] != len(rows) or latency["p95"] > limit
    ):
        failures.append("p95-latency-ms")
    worst = sorted(queries, key=lambda q: (q["recall-at-k"], q["ndcg-at-k"], q["mrr"]))[
        :5
    ]
    return {
        "status": "fail" if failures else "pass",
        "failures": failures,
        "top_k": k,
        "minimums": minimums,
        "max_p95_latency_ms": limit,
        "metrics": metrics,
        "latency_ms": latency,
        "chunk_tokens": chunks,
        "queries": queries,
        "zero_hits": [q["query_id"] for q in queries if not q["hit-rate-at-k"]],
        "worst_queries": worst,
    }


def summary(report):
    lines = [
        f"## RAG evaluation — {report['status'].upper()}",
        f"{len(report['queries'])} queries · {len(report['zero_hits'])} zero hits",
        "",
        "| Metric | Score | Minimum |",
        "|---|---:|---:|",
    ]
    for key, label in METRICS.items():
        floor = report["minimums"].get(key)
        target = "—" if floor is None else f"{floor:.4f}"
        lines.append(
            f"| {label.format(k=report['top_k'])} | {report['metrics'][key]:.4f} | {target} |"
        )
    for key in ("chunk_tokens", "latency_ms"):
        s = report[key]
        if s:
            lines.append(
                f"\n**{key}** · n={s['count']} · mean {s['mean']:.2f} · p95 {s['p95']:.2f}"
            )
    if report["max_p95_latency_ms"]:
        lines.append(
            f"\nLatency budget {report['max_p95_latency_ms']} ms (all queries required)"
        )
    if report["failures"]:
        lines.append("\nFailed gates: " + ", ".join(report["failures"]))
    lines.extend(
        ["", "### Lowest recall", "", "| Query | Recall | nDCG |", "|---|---:|---:|"]
    )
    for q in report["worst_queries"]:
        name = (
            q["query_id"][:100].replace("`", "ˋ").replace("|", "¦").replace("\\", "⧵")
        )
        lines.append(f"| `{name}` | {q['recall-at-k']:.4f} | {q['ndcg-at-k']:.4f} |")
    return "\n".join(lines) + "\n"


def threshold(name, default, maximum=1):
    try:
        value = float(os.getenv(name, default))
        if math.isfinite(value) and 0 <= value <= maximum:
            return value
    except ValueError:
        pass
    raise ValueError(f"Invalid {name}")


def main():
    try:
        path = Path(os.environ.get("EVAL_FILE", ""))
        if path.resolve() == REPORT.resolve():
            raise ValueError("Use a different input filename")
        raw_k = os.getenv("TOP_K", "5")
        if not raw_k.isdecimal() or int(raw_k) < 1:
            raise ValueError("TOP_K must be a positive integer")
        strict = os.getenv("FAIL_ON_REGRESSION", "true").lower()
        if strict not in ("true", "false"):
            raise ValueError("FAIL_ON_REGRESSION must be true or false")
        floors = {
            "recall-at-k": threshold("MIN_RECALL_AT_K", 0.8),
            "mrr": threshold("MIN_MRR", 0.7),
            "ndcg-at-k": threshold("MIN_NDCG_AT_K", 0.75),
        }
        limit = threshold("MAX_P95_LATENCY_MS", 0, math.inf)
        report = evaluate(load_cases(path), int(raw_k), floors, limit)
        with NamedTemporaryFile("w", dir=".", delete=False, encoding="utf-8") as tmp:
            json.dump(report, tmp, indent=2, allow_nan=False)
        Path(tmp.name).replace(REPORT)
        outputs = {
            "status": report["status"],
            **{k: v for k, v in report["metrics"].items() if k != "precision-at-k"},
            "report-path": str(REPORT),
        }
        for variable, text in [
            ("GITHUB_OUTPUT", "".join(f"{k}={v}\n" for k, v in outputs.items())),
            ("GITHUB_STEP_SUMMARY", summary(report)),
        ]:
            if os.getenv(variable):
                with open(os.environ[variable], "a", encoding="utf-8") as stream:
                    stream.write(text)
        print(json.dumps(outputs))
        return int(strict == "true" and report["status"] == "fail")
    except OSError as error:
        print(f"Evaluation file I/O error: {error.strerror}", file=sys.stderr)
    except (ValueError, OverflowError, RecursionError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
