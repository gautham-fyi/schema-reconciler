"""Turn raw benchmark records into metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

from ..resolvers import NULL_VALUE, UNMAPPED
from . import stats as st
from .runner import ABSTAIN

NON_FIELD = {UNMAPPED, ABSTAIN, NULL_VALUE, None}
TASKS = ("columns", "labels", "pipeline")


def _cost_of(call: dict, pricing: dict) -> float | None:
    if call.get("cost_usd") is not None:
        return call["cost_usd"]
    if call.get("cache_hit") or call.get("error"):
        return 0.0
    p, c = pricing.get("prompt"), pricing.get("completion")
    if p is None or call.get("input_tokens") is None:
        return None
    return call["input_tokens"] * p + (call.get("output_tokens") or 0) * (c or 0) + (pricing.get("request") or 0)


def analyze(results: dict) -> dict:
    arms = [a for a in results["arms"] if not a.get("skipped")]
    order = [a["name"] for a in arms]
    pricing = {a["name"]: (a.get("meta") or {}).get("pricing") or {} for a in arms}
    jobs = results["jobs"]
    by = defaultdict(list)
    for j in jobs:
        by[(j["arm"], j["task"])].append(j)

    out: dict = {"arms": arms, "order": order, "tasks": {}, "meta": results["meta"]}
    for task in TASKS:
        tdata = {}
        for arm in order:
            js = by.get((arm, task), [])
            if not js:
                continue
            tdata[arm] = _arm_task(arm, task, js, pricing[arm])
        if tdata:
            out["tasks"][task] = {"arms": tdata, "pairwise": _pairwise(by, task, list(tdata))}
    out["headline"] = _headline(out)
    return out


def _arm_task(arm: str, task: str, js: list[dict], pricing: dict) -> dict:
    rep0 = [j for j in js if j["repeat"] == 0]
    d0 = [(j["source"], d) for j in rep0 for d in j["decisions"]]
    n = len(d0)
    k = sum(1 for _, d in d0 if d["correct"])
    acc = k / n if n else float("nan")
    ci = st.cluster_bootstrap_accuracy([(s, d["correct"]) for s, d in d0], seed=11)
    wil = st.wilson(k, n)
    harmful = sum(1 for _, d in d0 if not d["correct"] and d["pred"] not in NON_FIELD) / n if n else float("nan")
    abstain = sum(1 for _, d in d0 if d["pred"] == ABSTAIN or d.get("abstained")) / n if n else float("nan")
    unmapped_pred = [(s, d) for s, d in d0 if d["truth"] == UNMAPPED]
    distractor_recall = (
        sum(1 for _, d in unmapped_pred if d["pred"] == UNMAPPED) / len(unmapped_pred)
        if unmapped_pred
        else float("nan")
    )
    mapped = [d for _, d in d0 if d["pred"] not in NON_FIELD]
    precision = sum(1 for d in mapped if d["correct"]) / len(mapped) if mapped else float("nan")

    tiers = defaultdict(lambda: [0, 0])
    for _, d in d0:
        tiers[d["tier"]][0] += d["correct"]
        tiers[d["tier"]][1] += 1
    by_tier = {t: {"k": a, "n": b, "acc": a / b, "ci": st.wilson(a, b)} for t, (a, b) in tiers.items()}

    # determinism across repeats (items never hit by an API error)
    reps = defaultdict(dict)
    for j in js:
        for d in j["decisions"]:
            if not d.get("error"):
                reps[(j["source"], d["item"])][j["repeat"]] = (d["pred"], d.get("confidence"))
    n_rep = max((j["repeat"] for j in js), default=0) + 1
    multi = [v for v in reps.values() if len(v) == n_rep and n_rep > 1]
    agree = sum(1 for v in multi if len({p for p, _ in v.values()}) == 1)
    conf_spread = [
        max(c for _, c in v.values()) - min(c for _, c in v.values())
        for v in multi
        if all(c is not None for _, c in v.values())
    ]
    determinism = {
        "items": len(multi),
        "repeats": n_rep,
        "agreement": agree / len(multi) if multi else float("nan"),
        "agreement_ci": st.wilson(agree, len(multi)) if multi else (float("nan"),) * 2,
        "conf_spread_mean": st.mean(conf_spread) if conf_spread else float("nan"),
        "conf_spread_max": max(conf_spread) if conf_spread else float("nan"),
    }

    # latency & cost
    calls = [c for j in js for c in j["calls"] if not c.get("cache_hit")]
    ok_calls = [c for c in calls if not c.get("error")]
    req_lat = [c["latency_s"] for c in ok_calls]
    per_dec = []
    for j in js:
        if j["error"] or not j["n_decisions"]:
            continue
        per_dec.append(j["wall_s"] / j["n_decisions"])
    job_wall = [j["wall_s"] for j in js if not j["error"]]
    costs, unknown_cost = [], 0
    job_costs = []
    for j in js:
        jc = 0.0
        for c in j["calls"]:
            v = _cost_of(c, pricing)
            if v is None:
                unknown_cost += 1
                continue
            jc += v
        job_costs.append((jc, j["n_decisions"]))
        costs.append(jc)
    total_cost = sum(costs)
    total_dec = sum(j["n_decisions"] for j in js)
    in_tok = sum(c.get("input_tokens") or 0 for c in ok_calls)
    out_tok = sum(c.get("output_tokens") or 0 for c in ok_calls)
    cpk_ci = st.bootstrap_ci(job_costs, lambda xs: 1000 * sum(c for c, _ in xs) / max(1, sum(n for _, n in xs)), seed=5)
    lat = {
        "n_requests": len(req_lat),
        "p50": st.percentile(req_lat, 50),
        "p90": st.percentile(req_lat, 90),
        "p95": st.percentile(req_lat, 95),
        "p99": st.percentile(req_lat, 99),
        "mean": st.mean(req_lat),
        "min": min(req_lat, default=float("nan")),
        "max": max(req_lat, default=float("nan")),
        "p50_ci": st.bootstrap_ci(req_lat, lambda xs: st.percentile(xs, 50), seed=3)
        if req_lat
        else (float("nan"),) * 2,
        "per_decision_p50": st.percentile(per_dec, 50),
        "per_decision_mean": st.mean(per_dec),
        "job_wall_p50": st.percentile(job_wall, 50),
        "samples": sorted(req_lat),
        "retries": sum(max(0, (c.get("attempts") or 1) - 1) for c in calls),
    }
    cost = {
        "total_usd": total_cost,
        "per_1k_decisions": 1000 * total_cost / total_dec if total_dec else float("nan"),
        "per_1k_ci": cpk_ci,
        "per_request_mean": total_cost / len(ok_calls) if ok_calls else 0.0,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "tokens_per_decision": (in_tok + out_tok) / total_dec if total_dec else float("nan"),
        "unknown_cost_calls": unknown_cost,
    }
    cal = st.calibration(
        [(min(1.0, max(0.0, d["confidence"] or 0.0)), d["correct"]) for _, d in d0 if d["pred"] != ABSTAIN]
    )
    confusions = Counter((d["truth"], d["pred"]) for _, d in d0 if not d["correct"]).most_common(8)

    res = {
        "n": n,
        "k": k,
        "accuracy": acc,
        "ci": ci,
        "wilson": wil,
        "macro_f1": st.macro_f1([(d["truth"], d["pred"]) for _, d in d0]),
        "harmful_error_rate": harmful,
        "abstain_rate": abstain,
        "precision_when_mapped": precision,
        "distractor_recall": distractor_recall,
        "by_tier": by_tier,
        "determinism": determinism,
        "latency": lat,
        "cost": cost,
        "calibration": cal,
        "confusions": [{"truth": t, "pred": p, "count": c} for (t, p), c in confusions],
        "jobs": len(js),
        "failed_jobs": sum(1 for j in js if j["error"]),
        "errors": Counter(j["error"][:120] for j in js if j["error"]).most_common(3),
        "n_calls": len(calls),
    }
    if task == "pipeline":
        methods = Counter(d.get("method") for _, d in d0)
        res["methods"] = {m: methods.get(m, 0) / n for m in ("rules", "llm", "needs_review", "unmapped")}
        model_calls = [c for c in ok_calls if c.get("endpoint") != "local"]
        res["model_calls_per_source"] = len(model_calls) / len(rep0) if rep0 else 0.0
    return res


def _pairwise(by, task: str, arms: list[str]) -> list[dict]:
    keyed = {}
    for arm in arms:
        keyed[arm] = {
            (j["source"], d["item"]): d["correct"] for j in by[(arm, task)] if j["repeat"] == 0 for d in j["decisions"]
        }
    raw = {}
    rows = {}
    for a, b in combinations(arms, 2):
        common = keyed[a].keys() & keyed[b].keys()
        b_ = sum(1 for x in common if keyed[a][x] and not keyed[b][x])
        c_ = sum(1 for x in common if keyed[b][x] and not keyed[a][x])
        acc_a = sum(keyed[a][x] for x in common) / len(common) if common else float("nan")
        acc_b = sum(keyed[b][x] for x in common) / len(common) if common else float("nan")
        p = st.mcnemar_exact(b_, c_)
        raw[(a, b)] = p
        rows[(a, b)] = {"a": a, "b": b, "n": len(common), "a_only": b_, "b_only": c_, "diff": acc_a - acc_b, "p": p}
    adj = st.holm(raw) if raw else {}
    for key, r in rows.items():
        r["p_holm"] = adj[key]
    return list(rows.values())


def _headline(out: dict) -> dict:
    t = out["tasks"].get("columns")
    if not t:
        return {}
    arms = t["arms"]
    best = max(arms, key=lambda a: arms[a]["accuracy"])
    fastest = min((a for a in arms if a != "rules"), key=lambda a: arms[a]["latency"]["p50"], default=None)
    cheapest = min((a for a in arms if a != "rules"), key=lambda a: arms[a]["cost"]["per_1k_decisions"], default=None)
    return {"best_accuracy": best, "fastest_model": fastest, "cheapest_model": cheapest}
