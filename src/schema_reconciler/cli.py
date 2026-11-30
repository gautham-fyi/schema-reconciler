from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from .apply import apply_plan
from .config import Settings
from .llm import DecisionsClient, OpenRouterClient, is_decisions_model
from .profile import profile_frame
from .reconcile import build_plan
from .schema import CanonicalSchema, MappingPlan
from .sources import load_source, source_label

app = typer.Typer(add_completion=False, help="Deterministic semantic reconciliation of messy schemas and data.")


def _load_dotenv() -> None:
    import os

    p = Path(".env")
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _llm(settings: Settings, no_llm: bool):
    if no_llm:
        return None
    if not settings.api_key and not settings.offline:
        typer.secho("OPENROUTER_API_KEY not set: ambiguous columns will be marked needs_review.", fg="yellow", err=True)
        return None
    if is_decisions_model(settings.model):
        return DecisionsClient(settings)
    return OpenRouterClient(settings)


def _summary(plan: MappingPlan) -> None:
    for m in plan.columns:
        tgt = m.target_field or (f"? ({m.suggestion})" if m.suggestion else "-")
        color = {"rules": "green", "llm": "cyan", "needs_review": "yellow", "unmapped": "white"}[m.method]
        typer.secho(f"  {m.source_column:<28} -> {tgt:<24} [{m.method} {m.confidence:.2f}] {m.rationale}", fg=color)
        for w in m.warnings:
            typer.secho(f"      ! {w}", fg="yellow")
    if plan.unmapped_fields:
        typer.echo(f"  canonical fields with no source: {plan.unmapped_fields}")


@app.command()
def profile(source: str, table: str | None = None, query: str | None = None) -> None:
    """Print a profile of every column in SOURCE."""
    df = load_source(source, table, query)
    for p in profile_frame(df):
        typer.echo(json.dumps(p.for_llm(True), ensure_ascii=False))


@app.command()
def plan(
    source: str,
    schema: Path = typer.Option(..., help="Canonical schema YAML"),
    out: Path = typer.Option(None, help="Where to write the mapping plan (default: plans/<source>.yaml)"),
    table: str | None = None,
    query: str | None = None,
    no_llm: bool = typer.Option(False, help="Rules only; never call the LLM"),
) -> None:
    """Infer a mapping plan from SOURCE to the canonical schema."""
    _load_dotenv()
    settings = Settings()
    canon = CanonicalSchema.load(schema)
    df = load_source(source, table, query)
    label = source_label(source, table)
    llm = _llm(settings, no_llm)
    mp = build_plan(df, canon, settings, llm, label)
    out = out or Path("plans") / f"{Path(label.split('#')[-1]).stem}.yaml"
    mp.save(out)
    typer.echo(f"plan for {label} -> {out}")
    _summary(mp)
    if llm:
        typer.echo(f"  llm: {llm.calls} new call(s), {llm.cache_hits} from lock cache ({settings.cache_dir})")


@app.command("apply")
def apply_cmd(
    source: str,
    plan_path: Path = typer.Option(..., "--plan", help="Mapping plan YAML"),
    schema: Path = typer.Option(..., help="Canonical schema YAML"),
    out: Path = typer.Option(..., help="Output file (.csv, .jsonl or .parquet)"),
    rejects: Path | None = typer.Option(None, help="Write rejected values here (.csv)"),
    table: str | None = None,
    query: str | None = None,
) -> None:
    """Apply a reviewed plan to SOURCE. No LLM is involved."""
    canon = CanonicalSchema.load(schema)
    mp = MappingPlan.load(plan_path)
    df = load_source(source, table, query)
    res = apply_plan(df, mp, canon, source_name=source_label(source, table))
    _write(res.data, out)
    for w in res.warnings:
        typer.secho(f"! {w}", fg="yellow")
    if rejects:
        _write(res.rejects, rejects)
    typer.echo(f"{len(res.data)} rows -> {out}; {len(res.rejects)} rejected value(s)")


@app.command()
def run(
    sources: list[str],
    schema: Path = typer.Option(..., help="Canonical schema YAML"),
    out_dir: Path = typer.Option(Path("out"), help="Output directory"),
    no_llm: bool = typer.Option(False, help="Rules only; never call the LLM"),
    reuse_plans: bool = typer.Option(True, help="Reuse existing plans in <out_dir>/plans"),
) -> None:
    """Plan (or reuse plans) and apply for several file sources, merged into one canonical table."""
    _load_dotenv()
    settings = Settings()
    canon = CanonicalSchema.load(schema)
    llm = _llm(settings, no_llm)
    frames, rejects = [], []
    for src in sources:
        df = load_source(src)
        label = source_label(src)
        plan_file = out_dir / "plans" / f"{Path(src).stem}.yaml"
        if reuse_plans and plan_file.exists():
            mp = MappingPlan.load(plan_file)
            typer.echo(f"reusing {plan_file}")
        else:
            mp = build_plan(df, canon, settings, llm, label)
            mp.save(plan_file)
            typer.echo(f"plan for {label} -> {plan_file}")
            _summary(mp)
        res = apply_plan(df, mp, canon, source_name=label)
        for w in res.warnings:
            typer.secho(f"! {w}", fg="yellow")
        frames.append(res.data)
        rejects.append(res.rejects)
    merged = pd.concat(frames, ignore_index=True)
    rej = pd.concat(rejects, ignore_index=True)
    _write(merged, out_dir / f"{canon.entity}.csv")
    _write(rej, out_dir / f"{canon.entity}.rejects.csv")
    typer.echo(f"{len(merged)} rows -> {out_dir / (canon.entity + '.csv')}; {len(rej)} rejected value(s)")


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    elif path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


@app.command()
def bench(
    models: list[str] = typer.Option(
        ["typesafe/jev-1.13"],
        "--model",
        "-m",
        help="OpenRouter model ids to compare (repeat the flag). jev* models use the Decisions API.",
    ),
    dataset: str = typer.Option("synthetic", help="synthetic | t2d (real web tables, T2Dv2 gold standard)"),
    t2d_path: Path = typer.Option(Path("data/t2dv2/raw"), help="Extracted T2Dv2 folder"),
    out_dir: Path = typer.Option(Path("bench_out"), help="Where to write the report and raw data"),
    per_schema: int = typer.Option(20, help="Synthetic only: tables per schema (3 schemas)"),
    rows: int = typer.Option(30, help="Synthetic only: rows per table"),
    repeats: int = typer.Option(3, help="Passes of each model-only job (determinism, latency samples)"),
    budget: float | None = typer.Option(None, help="Hard spending cap in USD; repeat passes are sized to fit"),
    concurrency: int = typer.Option(4, help="Concurrent requests (shared by all methods)"),
    tasks: str = typer.Option("", help="Comma list of tasks (default: all the dataset supports)"),
    seed: int = typer.Option(7, help="Dataset and schedule seed"),
    simulate: bool = typer.Option(False, help="Use the built-in simulator instead of OpenRouter (no cost)"),
    no_samples: bool = typer.Option(False, help="Send no cell values to models"),
    reasoning: str = typer.Option("minimal", help="Chat-LLM reasoning effort (minimal|low|medium|high|default)"),
    yes: bool = typer.Option(False, "--yes", help="Do not ask before spending"),
) -> None:
    """Benchmark rules vs decision models vs chat LLMs: accuracy, latency, cost, determinism."""
    import shlex
    import sys
    from collections import Counter

    import httpx

    from .bench import dataset as ds
    from .bench.estimate import estimate_jobs, plan_repeats
    from .bench.runner import Arm, preflight, run_benchmark, save_results

    _load_dotenv()
    settings = Settings()
    if no_samples:
        settings.send_samples = False
    settings.reasoning_effort = None if reasoning == "default" else reasoning
    if simulate:
        from .bench.simulate import DEFAULT_SIM, mock_transport

        settings.api_key = "simulated"
        if models == ["typesafe/jev-1.13"]:
            models = list(DEFAULT_SIM)
    elif not settings.api_key:
        typer.secho("OPENROUTER_API_KEY is not set (put it in .env), or pass --simulate.", fg="red", err=True)
        raise typer.Exit(2)

    if dataset == "t2d":
        from .bench import t2d

        sources, schemas, ds_stats = t2d.load(t2d_path)
        task_list = [t.strip() for t in tasks.split(",") if t.strip()] or ["columns", "pipeline"]
        ds_meta = {
            "name": "T2Dv2",
            "kind": "real",
            "source": "http://webdatacommons.org/webtables/goldstandardV2.html",
            "fingerprint": ds.fingerprint(sources),
            "n_sources": len(sources),
            "n_columns": ds_stats["columns"],
            "n_mapped": ds_stats["mapped_columns"],
            "n_classes": ds_stats["classes"],
            "n_labels": 0,
            "skipped": {k: v for k, v in ds_stats.items() if k.startswith(("skipped", "no_", "missing"))},
        }
    else:
        sources = ds.generate(per_schema, rows, seed)
        schemas = ds.schemas()
        ds.save(sources, out_dir / "dataset")
        task_list = [t.strip() for t in tasks.split(",") if t.strip()] or ["columns", "labels", "pipeline"]
        ds_meta = {
            "name": "Synthetic",
            "kind": "synthetic",
            "fingerprint": ds.fingerprint(sources),
            "seed": seed,
            "per_schema": per_schema,
            "rows": rows,
            "n_sources": len(sources),
            "n_columns": sum(len(s.truth) for s in sources),
            "n_labels": sum(len(v) for s in sources for v in s.labels.values()),
        }
    ds_meta["tiers"] = dict(Counter(t for s in sources for t in s.tier.values()))

    http = (
        httpx.Client(transport=mock_transport(sources, time_scale=0.05, seed=seed))
        if simulate
        else httpx.Client(timeout=180, limits=httpx.Limits(max_connections=concurrency * 2))
    )
    arms = [Arm("rules", "rules")] + [Arm.from_model(m) for m in models]
    preflight(arms, settings, http)
    for a in arms:
        if a.skipped:
            typer.secho(f"skipping {a.name}: {a.skipped}", fg="yellow")

    typer.echo(
        f"\n{ds_meta['name']} · {len(sources)} tables · {ds_meta['n_columns']} columns · "
        f"tasks: {', '.join(task_list)}" + (" · SIMULATED" if simulate else "")
    )
    repeat_sources = None
    est = estimate_jobs([a for a in arms if not a.skipped], sources, schemas, settings, task_list)
    if budget is not None:
        repeat_sources, est_total, est_base = plan_repeats(est, arms, sources, task_list, repeats, budget, seed=seed)
        if est_base > budget * 0.85:
            typer.secho(
                f"Estimated ${est_base:.2f} for a single pass exceeds 85% of the ${budget:.2f} budget. "
                "Drop a model or use --tasks columns.",
                fg="red",
                err=True,
            )
            raise typer.Exit(2)
    else:
        est_total = sum(v * (repeats if t != "pipeline" else 1) for (a, t, s), v in est.items())
    by_arm = Counter()
    for (a, t, s), v in est.items():
        mult = 1 if t == "pipeline" or (repeat_sources is not None and s not in repeat_sources) else repeats
        by_arm[a] += v * mult
    typer.echo("Estimated spend:")
    for a in arms:
        if not a.skipped:
            typer.echo(f"  {a.name:<34} ${by_arm.get(a.name, 0):>7.3f}")
    rs = len(repeat_sources) if repeat_sources is not None else len(sources)
    typer.echo(f"  {'total':<34} ${est_total:>7.3f}" + (f"   (cap ${budget:.2f}, hard stop)" if budget else ""))
    typer.echo(f"Repeat passes ({repeats}x) on {rs} of {len(sources)} tables.")
    if not simulate and not yes and not typer.confirm("Start the run?", default=True):
        raise typer.Exit(1)

    meta = {
        "simulated": simulate,
        "command": "schema-reconciler " + " ".join(shlex.quote(a) for a in sys.argv[1:]),
        "version": "0.2.0",
        "dataset": ds_meta,
        "estimate_usd": est_total,
    }
    state = {"last": -1.0}

    def progress(done: int, total: int, res, spent: float) -> None:
        pct = done / total
        if pct - state["last"] >= 0.05 or done == total:
            state["last"] = pct
            typer.echo(
                f"  {pct:5.0%}  {done:>5}/{total} jobs   spent ${spent:6.3f}"
                + (f"   ! {res.arm}: {res.error[:70]}" if res.error else "")
            )

    results = run_benchmark(
        arms,
        sources,
        schemas,
        settings,
        tasks=task_list,
        repeats=repeats,
        repeat_sources=repeat_sources,
        concurrency=concurrency,
        seed=seed,
        budget_usd=budget,
        job_estimates=est,
        http=http,
        progress=progress,
        meta=meta,
        skip_preflight=True,
    )
    http.close()
    results["meta"]["served_models"] = sorted(
        {c["served_model"] for j in results["jobs"] for c in j["calls"] if c.get("served_model")}
    )
    save_results(results, out_dir / "results.json")
    b = results["meta"]["budget"]
    typer.echo(
        f"\nDone in {results['meta']['duration_s'] / 60:.1f} min · spent ${b['spent_usd']:.3f}"
        + (f" of ${b['cap_usd']:.2f}" if b["cap_usd"] else "")
        + (f" · {b['skipped_jobs']} jobs skipped by the budget cap" if b["skipped_jobs"] else "")
    )
    _render(out_dir / "results.json")


def _render(*results_paths: Path, out: Path | None = None) -> Path:
    from .bench.analyze import analyze
    from .bench.report import render_html, render_markdown

    sets = []
    for p in results_paths:
        metrics = analyze(json.loads(Path(p).read_text()))
        (Path(p).parent / "metrics.json").write_text(
            json.dumps({k: v for k, v in metrics.items() if k != "arms"}, default=str, indent=1)
        )
        (Path(p).parent / "report.md").write_text(render_markdown(metrics))
        sets.append(metrics)
    out = out or Path(results_paths[0]).parent / "report.html"
    out.write_text(render_html(sets))
    typer.echo(f"report -> {out}")
    return out


@app.command("bench-report")
def bench_report(
    results_paths: list[Path] = typer.Argument(..., help="One or more results.json files; each becomes a tab"),
    out: Path | None = typer.Option(None, help="Output HTML (default: next to the first results file)"),
) -> None:
    """Re-render the report from saved results (no model calls). Several results files become tabs."""
    _render(*results_paths, out=out)


if __name__ == "__main__":
    app()
