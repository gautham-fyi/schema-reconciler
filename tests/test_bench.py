import httpx
import pytest

from schema_reconciler.bench import stats as st
from schema_reconciler.bench.analyze import analyze
from schema_reconciler.bench.dataset import fingerprint, generate, schemas
from schema_reconciler.bench.report import render_html, render_markdown
from schema_reconciler.bench.runner import Arm, run_benchmark
from schema_reconciler.bench.simulate import mock_transport
from schema_reconciler.config import Settings


def test_stats_primitives():
    lo, hi = st.wilson(50, 100)
    assert lo < 0.5 < hi
    assert st.mcnemar_exact(0, 0) == 1.0
    assert st.mcnemar_exact(0, 10) < 0.01
    assert st.mcnemar_exact(5, 5) == 1.0
    adj = st.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["c"] == 0.5
    assert st.percentile([1, 2, 3, 4], 50) == 2.5
    cal = st.calibration([(0.9, True), (0.9, False)])
    assert cal["ece"] == pytest.approx(0.4)


def test_dataset_is_reproducible():
    assert fingerprint(generate(2, 10, 1)) == fingerprint(generate(2, 10, 1))
    assert fingerprint(generate(2, 10, 1)) != fingerprint(generate(2, 10, 2))


def test_simulated_benchmark_end_to_end(tmp_path):
    src = generate(n_per_schema=2, rows=12, seed=3)
    http = httpx.Client(transport=mock_transport(src, time_scale=0.0))
    arms = [
        Arm("rules", "rules"),
        Arm.from_model("typesafe/jev-1.13"),
        Arm.from_model("sim/llm-small"),
        Arm.from_model("missing/model"),
    ]
    res = run_benchmark(
        arms,
        src,
        schemas(),
        Settings(api_key="sim", cache_dir=tmp_path),
        repeats=2,
        concurrency=4,
        http=http,
        meta={"simulated": True, "dataset": {"fingerprint": "x"}},
    )
    assert next(a for a in res["arms"] if a["name"] == "missing/model")["skipped"]
    m = analyze(res)
    cols = m["tasks"]["columns"]["arms"]
    assert set(cols) == {"rules", "typesafe/jev-1.13", "sim/llm-small"}
    assert cols["typesafe/jev-1.13"]["determinism"]["agreement"] == 1.0
    assert cols["typesafe/jev-1.13"]["cost"]["total_usd"] > 0
    assert cols["rules"]["cost"]["total_usd"] == 0
    assert all(0 <= cols[a]["accuracy"] <= 1 for a in cols)
    html = render_html(m)
    assert "Simulated run" in html and "<title>Schema Matching Benchmark</title>" in html
    assert "class=diag/>" not in html
    assert "jev-1.13 |" in render_markdown(m)


def test_decisions_client_parses_typed_choice(tmp_path):
    import json

    from schema_reconciler.llm import DecisionsClient
    from schema_reconciler.resolvers import UNMAPPED, DecisionsResolver
    from schema_reconciler.schema import FieldSpec

    seen = {}

    def handler(req):
        body = json.loads(req.content)
        seen["url"], seen["body"] = str(req.url), body
        q = body["questions"]
        answers = {
            k: {
                "type": "choice",
                "choice": "unknown_or_none" if "Gone" in v["instructions"] else "churned",
                "probabilities": {"churned": 0.8},
                "confidence": 0.8,
            }
            for k, v in q.items()
        }
        return httpx.Response(
            200,
            json={
                "id": "gen-dec-1",
                "model": "typesafe/jev-1.13",
                "answers": answers,
                "usage": {"input_tokens": 100, "output_tokens": 0, "cost": 4.2e-6},
            },
        )

    c = DecisionsClient(
        Settings(api_key="k", cache_dir=tmp_path),
        model="typesafe/jev-1.13",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    f = FieldSpec(name="status", type="enum", values=["active", "churned"])
    out = DecisionsResolver(c).resolve_labels(f, ["Cancelled", "Gone"])
    assert seen["url"].endswith("/api/alpha/decisions")
    assert all(q["type"] == "choice" for q in seen["body"]["questions"].values())
    assert out["Cancelled"].value == "churned" and out["Gone"].value == "__null__"
    assert c.records[0].cost_usd == pytest.approx(4.2e-6)
    assert UNMAPPED == "__unmapped__"
