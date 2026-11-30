"""Benchmark runner.

Arms are compared on three tasks, all closed-set decisions with exact ground truth:

  columns   every column of every source, model-only: options are ALL canonical fields plus
            "__unmapped__", in schema order, with no rule hints. Measures the model itself.
  labels    every distinct categorical label of every enum column, model-only.
  pipeline  the real schema-reconciler pipeline (rules first, the arm's model for what is left).

Every job is run `repeats` times with the response cache disabled, in one seeded random
order that interleaves arms, so network drift over the run affects all arms equally.
"""

from __future__ import annotations

import json
import platform
import random
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx

from ..config import Settings
from ..llm import CallRecord, DecisionsClient, LLMError, OpenRouterClient, is_decisions_model
from ..matchers import rank
from ..profile import profile_frame
from ..reconcile import alias_lookup, build_plan
from ..resolvers import NULL_VALUE, UNMAPPED, ColumnQuestion, make_resolver
from ..schema import CanonicalSchema
from ..transforms import clean_str, is_null, norm_key
from .dataset import Source

ABSTAIN = "__abstain__"
Kind = Literal["rules", "chat", "decisions"]


@dataclass
class Arm:
    name: str
    kind: Kind
    model: str | None = None
    meta: dict = field(default_factory=dict)
    skipped: str | None = None

    @classmethod
    def from_model(cls, model: str) -> Arm:
        return cls(model, "decisions" if is_decisions_model(model) else "chat", model)


@dataclass
class Job:
    arm: Arm
    task: str  # columns | labels | pipeline
    source: Source
    repeat: int
    column: str | None = None  # labels task: which enum column


@dataclass
class JobResult:
    arm: str
    task: str
    source: str
    schema: str
    repeat: int
    wall_s: float
    n_decisions: int
    calls: list[dict]
    decisions: list[dict]
    error: str | None = None
    order: int = 0
    started_at: float = 0.0


# --------------------------------------------------------------------------- preflight


def preflight(arms: list[Arm], settings: Settings, http: httpx.Client) -> None:
    """Fetch each model's endpoint metadata (pricing, supported parameters); skip unknown models."""
    for arm in arms:
        if arm.kind == "rules":
            arm.meta = {"pricing": {"prompt": 0, "completion": 0, "request": 0}, "provider": "local CPU"}
            continue
        url = f"{settings.base_url}/models/{arm.model}/endpoints"
        try:
            r = http.get(url, headers={"Authorization": f"Bearer {settings.api_key}"})
            if r.status_code == 404:
                arm.skipped = "model not found on OpenRouter"
                continue
            r.raise_for_status()
            data = r.json().get("data", {})
        except Exception as e:  # noqa: BLE001 - metadata is best effort
            arm.meta = {"preflight_error": str(e)[:200]}
            continue
        eps = data.get("endpoints") or []
        params = sorted({p for ep in eps for p in (ep.get("supported_parameters") or [])})
        ep0 = eps[0] if eps else {}
        pricing = ep0.get("pricing") or {}
        arm.meta = {
            "display_name": data.get("name"),
            "description": (data.get("description") or "")[:400],
            "endpoints": [
                {
                    "name": ep.get("name"),
                    "provider": ep.get("provider_name"),
                    "tag": ep.get("tag"),
                    "context_length": ep.get("context_length"),
                    "pricing": ep.get("pricing"),
                    "quantization": ep.get("quantization"),
                }
                for ep in eps
            ],
            "pricing": {k: _f(pricing.get(k)) for k in ("prompt", "completion", "request")},
            "supported_parameters": params,
            "modality": (data.get("architecture") or {}).get("modality"),
        }
        if arm.kind == "chat":
            if params and "response_format" not in params and "structured_outputs" not in params:
                arm.skipped = "no provider supports structured outputs"
            arm.meta["seed_supported"] = (not params) or "seed" in params
            probe = OpenRouterClient(settings, model=arm.model)
            probe.supported_params = set(params) or None
            arm.meta["pinned"] = probe.pinned_params()


def _f(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- jobs


def _label_items(src: Source, col: str) -> list[str]:
    seen = sorted({clean_str(v) for v in src.df[col].tolist() if not is_null(v)})
    return [v for v in seen if v in src.labels[col]]


def _truth_label(src: Source, col: str, raw: str) -> str:
    canon = src.labels[col][raw]
    return canon if canon is not None else NULL_VALUE


def _client(arm: Arm, settings: Settings, http: httpx.Client):
    if arm.kind == "decisions":
        return DecisionsClient(settings, model=arm.model, http=http, use_cache=False)
    c = OpenRouterClient(settings, model=arm.model, http=http, use_cache=False)
    c.send_seed = arm.meta.get("seed_supported", True)
    c.supported_params = set(arm.meta.get("supported_parameters") or []) or None
    return c


def run_job(
    job: Job, schemas: dict[str, CanonicalSchema], settings: Settings, http: httpx.Client, client_factory=None
) -> JobResult:
    src, arm = job.source, job.arm
    schema = schemas[src.schema]
    client = None if arm.kind == "rules" else (client_factory or _client)(arm, settings, http)
    decisions: list[dict] = []
    error = None
    started = time.time()
    t0 = time.perf_counter()
    cpu0 = time.thread_time()

    def row(item, truth, pred, conf, tier, **extra):
        decisions.append(
            {
                "item": item,
                "truth": truth,
                "pred": pred,
                "confidence": conf,
                "tier": tier,
                "correct": pred == truth,
                **extra,
            }
        )

    try:
        if job.task == "columns":
            profiles = profile_frame(src.df, settings.sample_size)
            if client is None:
                for p in profiles:
                    top = rank(p, schema.fields)[0]
                    pred = top.field if top.score >= settings.suggest else UNMAPPED
                    row(p.name, src.truth[p.name], pred, min(1.0, top.score), src.tier[p.name])
            else:
                opts = [f.name for f in schema.fields] + [UNMAPPED]
                qs = [ColumnQuestion(f"c{i}", p, opts, {}) for i, p in enumerate(profiles)]
                answers = make_resolver(client).resolve_columns(schema, qs, settings.send_samples)
                for q in qs:
                    a = answers.get(q.key)
                    pred = a.value if a is not None and a.value in opts else ABSTAIN
                    row(
                        q.profile.name,
                        src.truth[q.profile.name],
                        pred,
                        a.confidence if a else 0.0,
                        src.tier[q.profile.name],
                        probs=a.probabilities if a else None,
                    )
        elif job.task == "labels":
            col = job.column
            f = schema.field(src.truth[col])
            items = _label_items(src, col)
            if client is None:
                lookup = alias_lookup(f)
                for raw in items:
                    canon = lookup.get(norm_key(raw))
                    row(
                        f"{col}={raw}",
                        _truth_label(src, col, raw),
                        canon or ABSTAIN,
                        1.0 if canon else 0.0,
                        src.label_tier[col][raw],
                    )
            else:
                answers = make_resolver(client).resolve_labels(f, items)
                allowed = set(f.values) | {NULL_VALUE}
                for raw in items:
                    a = answers.get(raw)
                    pred = a.value if a is not None and a.value in allowed else ABSTAIN
                    row(
                        f"{col}={raw}",
                        _truth_label(src, col, raw),
                        pred,
                        a.confidence if a else 0.0,
                        src.label_tier[col][raw],
                        probs=a.probabilities if a else None,
                    )
        elif job.task == "pipeline":
            plan = build_plan(src.df, schema, settings, client, src.id)
            for m in plan.columns:
                pred = m.target_field or UNMAPPED
                row(
                    m.source_column,
                    src.truth[m.source_column],
                    pred,
                    m.confidence,
                    src.tier[m.source_column],
                    method=m.method,
                    abstained=m.method == "needs_review",
                )
        else:
            raise ValueError(job.task)
    except LLMError as e:
        error = str(e)[:300]
    wall = time.perf_counter() - t0
    if client is None:  # CPU-bound: thread CPU time is immune to GIL contention from network threads
        wall = time.thread_time() - cpu0

    if error and not decisions:  # count every expected decision as a failure
        if job.task == "labels":
            for raw in _label_items(src, job.column):
                row(
                    f"{job.column}={raw}",
                    _truth_label(src, job.column, raw),
                    ABSTAIN,
                    0.0,
                    src.label_tier[job.column][raw],
                    error=True,
                )
        else:
            for c in src.df.columns:
                row(c, src.truth[c], ABSTAIN, 0.0, src.tier[c], error=True)

    calls = [asdict(r) for r in (client.records if client else [])]
    if client is None:
        calls = [asdict(CallRecord("local", "rules", wall, cost_usd=0.0))]
    return JobResult(
        arm.name,
        job.task,
        src.id,
        src.schema,
        job.repeat,
        wall,
        len(decisions),
        calls,
        decisions,
        error,
        started_at=started,
    )


def build_jobs(
    arms: list[Arm], sources: list[Source], tasks: list[str], repeats: int, repeat_sources: set[str] | None = None
) -> list[Job]:
    """Repeat 0 of model-only tasks for every source; extra repeats only for `repeat_sources` (None = all)."""
    jobs = []
    for arm in arms:
        if arm.skipped:
            continue
        for src in sources:
            reps = range(repeats) if repeat_sources is None or src.id in repeat_sources else range(1)
            for rep in reps:
                if "columns" in tasks:
                    jobs.append(Job(arm, "columns", src, rep))
                if "labels" in tasks:
                    for col in src.labels:
                        jobs.append(Job(arm, "labels", src, rep, col))
            if "pipeline" in tasks:
                jobs.append(Job(arm, "pipeline", src, 0))
    return jobs


def phase_of(job: Job) -> int:
    """0 = primary accuracy (first repeat), 1 = pipeline, 2 = extra repeats for determinism."""
    if job.task == "pipeline":
        return 1
    return 0 if job.repeat == 0 else 2


PHASE_NAMES = {0: "model-only, first pass", 1: "end-to-end pipeline", 2: "repeat passes (determinism)"}


class BudgetGuard:
    """Hard spending cap. A job only starts if spend so far plus a reserve for in-flight jobs stays under it."""

    def __init__(self, cap_usd: float | None, concurrency: int, pricing: dict[str, dict]):
        self.cap = cap_usd
        self.concurrency = concurrency
        self.pricing = pricing
        self.spent = 0.0
        self.max_job = 0.0
        self.skipped = 0
        self._lock = threading.Lock()
        self._inflight = 0

    def job_cost(self, res: JobResult) -> float:
        pr = self.pricing.get(res.arm, {})
        total = 0.0
        for c in res.calls:
            if c.get("cost_usd") is not None:
                total += c["cost_usd"]
            elif not c.get("error") and c.get("input_tokens"):
                total += c["input_tokens"] * (pr.get("prompt") or 0) + (c.get("output_tokens") or 0) * (
                    pr.get("completion") or 0
                )
        return total

    def try_start(self, est: float) -> bool:
        if self.cap is None:
            return True
        with self._lock:
            reserve = (self._inflight + 1) * max(self.max_job, est)
            if self.spent + reserve > self.cap:
                self.skipped += 1
                return False
            self._inflight += 1
            return True

    def finish(self, res: JobResult) -> None:
        cost = self.job_cost(res)
        with self._lock:
            self.spent += cost
            self.max_job = max(self.max_job, cost)
            if self.cap is not None:
                self._inflight = max(0, self._inflight - 1)


def run_benchmark(
    arms: list[Arm],
    sources: list[Source],
    schemas: dict[str, CanonicalSchema],
    settings: Settings,
    *,
    tasks: list[str] = ("columns", "labels", "pipeline"),
    repeats: int = 3,
    repeat_sources: set[str] | None = None,
    concurrency: int = 4,
    seed: int = 7,
    budget_usd: float | None = None,
    job_estimates: dict[tuple, float] | None = None,
    http: httpx.Client | None = None,
    progress: Callable[[int, int, JobResult, float], None] | None = None,
    meta: dict | None = None,
    skip_preflight: bool = False,
) -> dict:
    own_http = http is None
    http = http or httpx.Client(timeout=180, limits=httpx.Limits(max_connections=concurrency * 2))
    try:
        if settings.api_key and not skip_preflight:
            preflight(arms, settings, http)
        jobs = build_jobs(arms, sources, list(tasks), repeats, repeat_sources)
        random.Random(seed).shuffle(jobs)
        jobs.sort(key=phase_of)  # stable: shuffled order kept within each phase
        guard = BudgetGuard(budget_usd, concurrency, {a.name: (a.meta or {}).get("pricing") or {} for a in arms})
        est = job_estimates or {}
        results: list[JobResult] = []
        budget_skips: list[dict] = []
        started = datetime.now(UTC)
        t0 = time.perf_counter()

        def guarded(i: int, j: Job):
            e_ = est.get((j.arm.name, j.task, j.source.id), 0.0)
            if not guarded_start(j, e_):
                return None
            try:
                return run_job(j, schemas, settings, http)
            except Exception:
                guard.finish(JobResult(j.arm.name, j.task, j.source.id, j.source.schema, j.repeat, 0, 0, [], []))
                raise

        def guarded_start(j: Job, e_: float) -> bool:
            return j.arm.kind == "rules" or guard.try_start(e_)

        for phase in sorted({phase_of(j) for j in jobs}):
            batch = [(i, j) for i, j in enumerate(jobs) if phase_of(j) == phase]
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = {pool.submit(guarded, i, j): (i, j) for i, j in batch}
                for fut in as_completed(futs):
                    i, j = futs[fut]
                    res = fut.result()
                    if res is None:
                        budget_skips.append(
                            {
                                "arm": j.arm.name,
                                "task": j.task,
                                "source": j.source.id,
                                "repeat": j.repeat,
                                "phase": phase,
                            }
                        )
                        continue
                    if j.arm.kind != "rules":
                        guard.finish(res)
                    res.order = i
                    results.append(res)
                    if progress:
                        progress(len(results) + len(budget_skips), len(jobs), res, guard.spent)
        total = time.perf_counter() - t0
    finally:
        if own_http:
            http.close()
    results.sort(key=lambda r: r.order)
    return {
        "meta": {
            "started_at": started.isoformat(timespec="seconds"),
            "duration_s": total,
            "repeats": repeats,
            "repeat_sources": sorted(repeat_sources) if repeat_sources is not None else None,
            "concurrency": concurrency,
            "seed": seed,
            "tasks": list(tasks),
            "n_jobs": len(jobs),
            "budget": {
                "cap_usd": budget_usd,
                "spent_usd": guard.spent,
                "skipped_jobs": len(budget_skips),
                "skipped_by_phase": {
                    PHASE_NAMES[p]: sum(1 for b in budget_skips if b["phase"] == p)
                    for p in sorted({b["phase"] for b in budget_skips})
                },
            },
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "settings": {
                "sample_size": settings.sample_size,
                "send_samples": settings.send_samples,
                "auto_accept": settings.auto_accept,
                "margin": settings.margin,
                "suggest": settings.suggest,
                "top_k": settings.top_k,
                "llm_min_confidence": settings.llm_min_confidence,
                "chat_seed": settings.seed,
                "reasoning_effort": settings.reasoning_effort,
                "base_url": settings.base_url,
            },
            **(meta or {}),
        },
        "arms": [asdict(a) for a in arms],
        "jobs": [asdict(r) for r in results],
        "budget_skips": budget_skips,
    }


def save_results(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, default=str))
