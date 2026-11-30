"""Pre-run cost estimate: build every request exactly as the run would, send nothing, price it."""

from __future__ import annotations

import json
import random

from ..config import Settings
from ..llm import DecisionsClient, OpenRouterClient
from .dataset import Source
from .runner import Arm, build_jobs, run_job

CHARS_PER_TOKEN = 3.2  # conservative: real tokenisers average ~3.5-4 chars/token on this JSON
CHAT_OUT_TOKENS = {"columns": 85, "pipeline": 85, "labels": 14}  # per decision, fitted on the synthetic live run


class _DryMixin:
    sent_chars = 0
    n_decisions = 0

    def _post(self, url, payload):  # noqa: D401 - replaces the network call
        self.sent_chars += len(json.dumps(payload, ensure_ascii=False))
        if "questions" in payload:
            self.n_decisions += len(payload["questions"])
            answers = {
                k: {"type": "choice", "choice": next(iter(q["criteria"])), "confidence": 0.9}
                for k, q in payload["questions"].items()
            }
            return {"answers": answers, "usage": {}}, 1
        schema = payload["response_format"]["json_schema"]["schema"]
        out = {}
        for k, v in schema["properties"].items():
            if v.get("type") == "object":
                out[k] = {"target": v["properties"]["target"]["enum"][0], "confidence": 0.9, "rationale": ""}
            else:
                out[k] = v["enum"][0]
        self.n_decisions += len(out)
        return {"choices": [{"message": {"content": json.dumps(out)}}], "usage": {}}, 1


class DryChat(_DryMixin, OpenRouterClient):
    pass


class DryDecisions(_DryMixin, DecisionsClient):
    pass


def estimate_jobs(
    arms: list[Arm], sources: list[Source], schemas, settings: Settings, tasks: list[str]
) -> dict[tuple[str, str, str], float]:
    """USD per (arm, task, source) for one execution of that job."""
    s = Settings(**{**settings.__dict__, "api_key": "dry-run", "offline": False})
    out: dict[tuple[str, str, str], float] = {}
    for job in build_jobs(arms, sources, tasks, 1):
        if job.arm.kind == "rules":
            continue
        made = []

        def factory(arm, settings_, http, made=made):
            cls = DryDecisions if arm.kind == "decisions" else DryChat
            c = cls(settings_, model=arm.model, use_cache=False)
            if arm.kind == "chat":
                c.send_seed = arm.meta.get("seed_supported", True)
                c.supported_params = set(arm.meta.get("supported_parameters") or []) or None
            made.append(c)
            return c

        run_job(job, schemas, s, None, client_factory=factory)
        pr = (job.arm.meta or {}).get("pricing") or {}
        cost = 0.0
        for c in made:
            tin = c.sent_chars / CHARS_PER_TOKEN
            tout = CHAT_OUT_TOKENS[job.task] * c.n_decisions if job.arm.kind == "chat" else 0
            cost += (
                tin * (pr.get("prompt") or 0) + tout * (pr.get("completion") or 0) + (pr.get("request") or 0) * c.calls
            )
        key = (job.arm.name, job.task, job.source.id)
        out[key] = out.get(key, 0.0) + cost
    return out


def plan_repeats(
    estimates: dict,
    arms: list[Arm],
    sources: list[Source],
    tasks: list[str],
    repeats: int,
    budget: float,
    safety: float = 0.85,
    seed: int = 7,
) -> tuple[set[str], float, float]:
    """Pick the largest seeded subset of sources that gets extra repeats while staying under budget*safety.

    Returns (repeat_sources, estimated_total, estimated_base)."""
    base = sum(v for (a, t, s), v in estimates.items())
    per_source = {}
    for src in sources:
        per_source[src.id] = (repeats - 1) * sum(
            v for (a, t, s), v in estimates.items() if s == src.id and t in ("columns", "labels")
        )
    order = [s.id for s in sources]
    random.Random(seed).shuffle(order)
    chosen: set[str] = set()
    total = base
    for sid in order:
        if total + per_source[sid] > budget * safety:
            continue
        chosen.add(sid)
        total += per_source[sid]
    return chosen, total, base
