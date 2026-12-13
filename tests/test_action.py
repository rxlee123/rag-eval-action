import json
import math
from pathlib import Path

import pytest

from src import rag_eval_action as app

BASE = {"query_id": "one", "expected_doc_ids": ["a"], "retrieved_doc_ids": ["a"]}
D = 1 / math.log2(3)


@pytest.mark.parametrize(
    "expected,retrieved,k,scores",
    [
        ("a", "a", 1, (1, 1, 1, 1, 1)),
        ("a", "a", 5, (1, 0.2, 1, 1, 1)),
        ("a", "", 5, (0, 0, 0, 0, 0)),
        ("a", "bc", 2, (0, 0, 0, 0, 0)),
        ("a", "ba", 1, (0, 0, 0, 0.5, 0)),
        ("a", "ba", 2, (1, 0.5, 1, 0.5, D)),
        ("a", "bca", 3, (1, 1 / 3, 1, 1 / 3, 0.5)),
        ("ab", "a", 1, (0.5, 1, 1, 1, 1)),
        ("ab", "a", 2, (0.5, 0.5, 1, 1, 1 / (1 + D))),
        ("ab", "ab", 2, (1, 1, 1, 1, 1)),
        ("aa", "aa", 2, (1, 0.5, 1, 1, 1)),
        ("ab", "aab", 3, (1, 2 / 3, 1, 1, 1.5 / (1 + D))),
        ("ab", "xxa", 2, (0, 0, 0, 1 / 3, 0)),
        ("ab", "xab", 3, (1, 2 / 3, 1, 0.5, (D + 0.5) / (1 + D))),
        ("abc", "ba", 2, (2 / 3, 1, 1, 1, 1)),
    ],
)
def test_ranking(expected, retrieved, k, scores):
    result = app.score(
        dict(BASE, expected_doc_ids=list(expected), retrieved_doc_ids=list(retrieved)),
        k,
    )
    assert [
        result[key]
        for key in (
            "recall-at-k",
            "precision-at-k",
            "hit-rate-at-k",
            "mrr",
            "ndcg-at-k",
        )
    ] == pytest.approx(scores)


@pytest.mark.parametrize("format_name", ["array", "pretty", "object", "bom", "lines"])
def test_load(tmp_path, format_name):
    path = tmp_path / "cases"
    data = json.dumps(BASE)
    path.write_text(
        {
            "array": json.dumps([BASE]),
            "pretty": json.dumps([BASE], indent=2),
            "object": data,
            "bom": "\ufeff" + data,
            "lines": data + "\n\n" + json.dumps(dict(BASE, query_id="two")),
        }[format_name],
        encoding="utf-8",
    )
    rows = app.load_cases(path)
    assert rows[0] == dict(BASE, chunk_tokens=[])
    assert len(rows) == (2 if format_name == "lines" else 1)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  ",
        "[]",
        "null",
        "{}",
        "[1]",
        "[{}]",
        "[",
        "{bad}",
        json.dumps(BASE) + "\n!",
        json.dumps([BASE, BASE]),
    ],
)
def test_bad_json(tmp_path, text):
    path = tmp_path / "cases"
    path.write_text(text)
    with pytest.raises(ValueError):
        app.load_cases(path)


@pytest.mark.parametrize(
    "field,bad",
    [
        (key, value)
        for key, values in {
            "query_id": ["", None, "  ", 1, "x\ny"],
            "expected_doc_ids": [[], None, "a", [1], [""]],
            "retrieved_doc_ids": [None, False, "a", [" "], [[1]]],
            "latency_ms": [-1, False, None, "1", float("inf"), float("nan")],
            "chunk_tokens": [-1, False, None, 1.5, [-1], ["a"], {}],
        }.items()
        for value in values
    ],
)
def test_invalid_fields(tmp_path, field, bad):
    path = tmp_path / "cases"
    path.write_text(json.dumps(dict(BASE, **{field: bad})))
    with pytest.raises(ValueError, match=field):
        app.load_cases(path)


@pytest.mark.parametrize(
    "n,p95", [(1, 1), (2, 2), (19, 19), (20, 19), (21, 20), (100, 95)]
)
def test_nearest_rank(n, p95):
    assert app.stats(list(range(n, 0, -1))) == {
        "count": n,
        "min": 1,
        "max": n,
        "mean": (1 + n) / 2,
        "p95": p95,
    }


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in (
        "TOP_K",
        "MIN_RECALL_AT_K",
        "MIN_MRR",
        "MIN_NDCG_AT_K",
        "MAX_P95_LATENCY_MS",
        "FAIL_ON_REGRESSION",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in [
        ("EVAL_FILE", "data"),
        ("GITHUB_STEP_SUMMARY", "summary"),
        ("GITHUB_OUTPUT", "outputs"),
    ]:
        monkeypatch.setenv(key, value)
    path = Path("data")
    path.write_text(json.dumps(BASE))
    return path


@pytest.mark.parametrize(
    "key,value",
    [
        ("TOP_K", "0"),
        ("TOP_K", "-1"),
        ("TOP_K", "2.5"),
        ("TOP_K", ""),
        ("MIN_RECALL_AT_K", "1.1"),
        ("MIN_MRR", "NaN"),
        ("MIN_NDCG_AT_K", "-1"),
        ("MAX_P95_LATENCY_MS", "inf"),
        ("MAX_P95_LATENCY_MS", "-1"),
        ("FAIL_ON_REGRESSION", "no"),
        ("MIN_MRR", "bad"),
    ],
)
def test_config(files, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    assert app.main() == 2
    assert not app.REPORT.exists()


@pytest.mark.parametrize("key", ["MIN_RECALL_AT_K", "MIN_MRR", "MIN_NDCG_AT_K"])
@pytest.mark.parametrize(
    "floor,strict,code", [(0.5, "true", 0), (0.51, "true", 1), (0.51, "false", 0)]
)
def test_gate(files, monkeypatch, key, floor, strict, code):
    files.write_text(
        json.dumps([BASE, dict(BASE, query_id="miss", retrieved_doc_ids=[])])
    )
    for name in ("MIN_RECALL_AT_K", "MIN_MRR", "MIN_NDCG_AT_K"):
        monkeypatch.setenv(name, str(floor if key == name else 0))
    monkeypatch.setenv("FAIL_ON_REGRESSION", strict)
    assert app.main() == code
    report = json.loads(app.REPORT.read_text())
    assert report["metrics"] == {
        "recall-at-k": 0.5,
        "precision-at-k": 0.1,
        "mrr": 0.5,
        "ndcg-at-k": 0.5,
        "hit-rate-at-k": 0.5,
    }
    assert report["zero_hits"] == ["miss"]
    assert report["worst_queries"][0]["query_id"] == "miss"
    status = "pass" if floor == 0.5 else "fail"
    assert report["status"] == status
    assert f"status={status}" in Path("outputs").read_text()
    assert status.upper() in Path("summary").read_text()


@pytest.mark.parametrize(
    "times,limit,code",
    [
        ([], 0, 0),
        ([], 1, 1),
        ([10], 10, 1),
        ([10], 0, 0),
        ([10, 20], 20, 0),
        ([10, 20], 19, 1),
    ],
)
def test_latency(files, monkeypatch, times, limit, code):
    rows = [BASE.copy(), dict(BASE, query_id="two")]
    for row, ms in zip(rows, times):
        row["latency_ms"] = ms
    files.write_text(json.dumps(rows))
    monkeypatch.setenv("MAX_P95_LATENCY_MS", str(limit))
    assert app.main() == code
    assert json.loads(app.REPORT.read_text())["latency_ms"] == app.stats(times)


def test_outputs(files):
    files.write_text(
        json.dumps(
            [
                dict(BASE, query_id="a|`b", chunk_tokens=10),
                dict(BASE, query_id="two", chunk_tokens=[20, 30]),
            ]
        )
    )
    Path("outputs").write_text("prior=yes\n")
    assert app.main() == 0
    values = dict(
        line.split("=", 1) for line in Path("outputs").read_text().splitlines()
    )
    assert values == {
        "prior": "yes",
        "status": "pass",
        "recall-at-k": "1.0",
        "mrr": "1.0",
        "ndcg-at-k": "1.0",
        "hit-rate-at-k": "1",
        "report-path": "rag-eval-report.json",
    }
    assert json.loads(app.REPORT.read_text())["chunk_tokens"] == {
        "count": 3,
        "min": 10,
        "max": 30,
        "mean": 20,
        "p95": 30,
    }
    summary = Path("summary").read_text()
    assert "| Recall@5 | 1.0000 | 0.8000 |" in summary and "a¦ˋb" in summary


@pytest.mark.parametrize("kind", ["missing", "bad encoding", "malformed", "overwrite"])
def test_io(files, monkeypatch, kind):
    monkeypatch.setenv("FAIL_ON_REGRESSION", "false")
    if kind == "missing":
        files.unlink()
    if kind == "bad encoding":
        files.write_bytes(b"\xff")
    if kind == "malformed":
        files.write_text("broken")
    if kind == "overwrite":
        monkeypatch.setenv("EVAL_FILE", str(app.REPORT))
    assert app.main() == 2
    assert not app.REPORT.exists()
