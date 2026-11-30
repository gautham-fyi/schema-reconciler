"""Simulated OpenRouter, for testing the harness and report without spending credits.

Answers come from the ground truth with a per-model error rate, latencies from a log-normal,
costs from token counts. Reports built from this are watermarked SIMULATED.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import threading
import time
from dataclasses import dataclass

import httpx

from ..resolvers import NULL_VALUE, UNMAPPED
from .dataset import Source


@dataclass
class SimModel:
    p_correct: float
    latency_median_s: float
    latency_sigma: float
    price_in: float  # USD per token
    price_out: float
    flip_rate: float = 0.0  # chance an answer changes between identical calls
    out_tokens_per_decision: int = 30


DEFAULT_SIM = {
    "typesafe/jev-1.13": SimModel(0.90, 0.35, 0.35, 0.042e-6, 0.0, 0.0, 0),
    "sim/llm-small": SimModel(0.86, 1.6, 0.45, 0.40e-6, 1.60e-6, 0.03),
    "sim/llm-large": SimModel(0.93, 4.0, 0.50, 3.0e-6, 15.0e-6, 0.02),
}


def mock_transport(
    sources: list[Source], models: dict[str, SimModel] | None = None, time_scale: float = 1.0, seed: int = 0
) -> httpx.MockTransport:
    models = models or DEFAULT_SIM
    col_truth: dict[tuple[str, str], str] = {}
    lab_truth: dict[tuple[str, str], str] = {}
    from .dataset import SCHEMAS

    entity = {k: v["entity"] for k, v in SCHEMAS.items()}
    for s in sources:
        for c, t in s.truth.items():
            col_truth[(entity[s.schema], c)] = t
        for c, labs in s.labels.items():
            for raw, canon in labs.items():
                lab_truth[(s.truth[c], raw)] = canon if canon is not None else NULL_VALUE
    counter = {"n": 0}
    lock = threading.Lock()

    def rng_for(payload: dict) -> tuple[random.Random, random.Random]:
        h = int(hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12], 16)
        with lock:
            counter["n"] += 1
            n = counter["n"]
        return random.Random(h ^ seed), random.Random(h ^ seed ^ (n * 7919))

    def pick(r_stable, r_noise, m: SimModel, truth: str | None, options: list[str]) -> tuple[str, float]:
        ok = r_stable.random() < m.p_correct
        if r_noise.random() < m.flip_rate:
            ok = not ok
        wrong = [o for o in options if o != truth] or options
        choice = truth if (ok and truth in options) else r_stable.choice(wrong)
        conf = min(0.99, max(0.34, r_stable.gauss(0.88 if ok else 0.62, 0.1)))
        return choice, conf

    def sleep(m: SimModel, r: random.Random) -> None:
        time.sleep(m.latency_median_s * math.exp(r.gauss(0, m.latency_sigma)) * time_scale)

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if req.method == "GET" and path.endswith("/endpoints"):
            model = path.split("/models/")[1].rsplit("/endpoints", 1)[0]
            m = models.get(model)
            if m is None:
                return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})
            params = [] if "jev" in model else ["seed", "temperature", "top_p", "response_format", "structured_outputs"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": model,
                        "name": f"SIMULATED {model}",
                        "description": "Simulated model",
                        "architecture": {"modality": "text->decisions" if "jev" in model else "text->text"},
                        "endpoints": [
                            {
                                "name": f"sim | {model}",
                                "provider_name": "Simulator",
                                "context_length": 131072,
                                "pricing": {"prompt": str(m.price_in), "completion": str(m.price_out)},
                                "supported_parameters": params,
                            }
                        ],
                    }
                },
            )
        payload = json.loads(req.content)
        model = payload["model"]
        m = models[model]
        r_stable, r_noise = rng_for(payload)
        sleep(m, r_noise)
        in_tok = len(json.dumps(payload)) // 4

        if path.endswith("/alpha/decisions"):
            state = payload["state"]
            st = json.loads(state) if isinstance(state, str) else state
            answers = {}
            for qk, q in payload["questions"].items():
                keys = list(q["criteria"])
                if "source_columns" in st:
                    col = next(c for c in st["source_columns"] if c["key"] == qk)
                    t = col_truth.get((st["entity"], col["name"]))
                    tkey = "none_of_these" if t == UNMAPPED else t
                else:
                    raw = ast.literal_eval(re.search(r"raw label (.+) mean\?$", q["instructions"]).group(1))
                    t = lab_truth.get((st["field"]["name"], raw))
                    tkey = "unknown_or_none" if t == NULL_VALUE else t
                choice, conf = pick(r_stable, r_noise, m, tkey, keys)
                rest = (1 - conf) / max(1, len(keys) - 1)
                answers[qk] = {
                    "type": "choice",
                    "choice": choice,
                    "confidence": conf,
                    "probabilities": {k: (conf if k == choice else rest) for k in keys},
                }
            return httpx.Response(
                200,
                json={
                    "id": f"gen-dec-sim{r_noise.randrange(10**9)}",
                    "model": model,
                    "provider": "Simulator",
                    "answers": answers,
                    "usage": {"input_tokens": in_tok, "output_tokens": 0, "cost": in_tok * m.price_in},
                },
            )

        # chat completions
        schema = payload["response_format"]["json_schema"]
        user = json.loads(payload["messages"][1]["content"])
        props = schema["schema"]["properties"]
        out = {}
        if schema["name"] == "column_mapping":
            for col in user["source_columns"]:
                t = col_truth.get((user["entity"], col["name"]))
                choice, conf = pick(r_stable, r_noise, m, t, col["allowed_targets"])
                out[col["key"]] = {"target": choice, "confidence": round(conf, 2), "rationale": "simulated"}
        else:
            fname = user["field"]["name"]
            for lab in user["raw_labels"]:
                t = lab_truth.get((fname, lab["label"]))
                choice, _ = pick(r_stable, r_noise, m, t, props[lab["key"]]["enum"])
                out[lab["key"]] = choice
        out_tok = m.out_tokens_per_decision * len(out)
        return httpx.Response(
            200,
            json={
                "id": f"gen-sim{r_noise.randrange(10**9)}",
                "model": model,
                "provider": "Simulator",
                "choices": [{"message": {"content": json.dumps(out)}}],
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "cost": in_tok * m.price_in + out_tok * m.price_out,
                },
            },
        )

    return httpx.MockTransport(handler)
