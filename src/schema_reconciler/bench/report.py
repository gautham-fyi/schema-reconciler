"""Render benchmark metrics as a self-contained HTML report (inline SVG, one tab per dataset)
and a Markdown summary."""

from __future__ import annotations

import html
import math
import re

from ..resolvers import NULL_VALUE, UNMAPPED
from .runner import ABSTAIN
from .stats import fmt_p

TASK_TITLES = {"columns": "Column mapping", "labels": "Label normalisation", "pipeline": "End-to-end pipeline"}
TIER_ORDER = ["easy", "medium", "hard", "distractor"]
TIER_NAMES = {
    "easy": "Name matches field",
    "medium": "Similar name",
    "hard": "Unrelated name",
    "distractor": "Should stay unmapped",
}
W = 720  # svg viewBox width

_NAMES: dict[str, str] = {}  # arm id -> display name, set per render
_COLOR: dict[str, int] = {}  # arm id -> palette slot, shared across tabs


def e(s) -> str:
    return html.escape(str(s), quote=True)


def nm(arm: str) -> str:
    return _NAMES.get(arm, arm)


def nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def pct(x, d=1) -> str:
    return "–" if nan(x) else f"{100 * x:.{d}f}%"


def ms(x) -> str:
    if nan(x):
        return "–"
    if x < 0.001:
        return f"{x * 1e6:.0f} µs"
    if x < 1:
        return f"{x * 1000:.0f} ms" if x >= 0.01 else f"{x * 1000:.1f} ms"
    return f"{x:.2f} s"


def usd(x) -> str:
    if nan(x):
        return "–"
    if x == 0:
        return "$0"
    if x < 0.01:
        return f"${x:.4f}" if x >= 0.0001 else f"${x:.2e}"
    return f"${x:,.3f}" if x < 10 else f"${x:,.2f}"


def ci_txt(lo, hi, f=pct) -> str:
    return "" if nan(lo) else f"<span class=ci>{f(lo)}–{f(hi)}</span>"


def lab(item: str) -> str:
    return {UNMAPPED: "(no field)", ABSTAIN: "(no answer)", NULL_VALUE: "(null)"}.get(item, item)


def display_name(arm: dict) -> str:
    if arm["kind"] == "rules":
        return "Rules baseline"
    name = (arm.get("meta") or {}).get("display_name") or arm["model"].split("/")[-1]
    name = re.sub(r"^[^:]+:\s*", "", name)  # drop "Vendor: "
    if name.lower().startswith("jev"):
        name = "JEV" + name[3:]
    return name


# --------------------------------------------------------------------------- svg helpers


def _svg(h: float, body: str, label: str) -> str:
    return (
        f'<svg class=chart viewBox="0 0 {W} {h:.0f}" role="img" aria-label="{e(label)}" '
        f'preserveAspectRatio="xMinYMin meet">{body}</svg>'
    )


def col(a: str) -> str:
    return f"var(--s{(_COLOR.get(a, 0) % 8) + 1})"


def legend(arms: list[str]) -> str:
    items = "".join(f'<span class=lg><i style="background:{col(a)}"></i>{e(nm(a))}</span>' for a in arms)
    return f"<div class=legend>{items}</div>"


def hbar_ci(rows: list[dict], label: str, xmax: float = 1.0, fmt=pct, left: int = 170) -> str:
    """rows: arm, value, lo, hi, tip."""
    bh, gap, top = 18, 12, 22
    plot_w = W - left - 70
    h = top + len(rows) * (bh + gap) + 8
    x = lambda v: left + plot_w * max(0.0, min(1.0, v / xmax))  # noqa: E731
    g = []
    for t in [0, 0.25, 0.5, 0.75, 1.0]:
        xv = x(t * xmax)
        g.append(
            f'<line class=grid x1="{xv:.1f}" x2="{xv:.1f}" y1="{top - 6}" y2="{h - 6}"/>'
            f'<text class=tick x="{xv:.1f}" y="{top - 10}" text-anchor="middle">{fmt(t * xmax)}</text>'
        )
    for i, r in enumerate(rows):
        y = top + i * (bh + gap)
        v = 0 if nan(r["value"]) else r["value"]
        g.append(
            f'<text class=rowlab x="{left - 10}" y="{y + bh * 0.72:.1f}" text-anchor="end">{e(nm(r["arm"]))}</text>'
        )
        g.append(
            f'<rect class=mark x="{left}" y="{y}" width="{max(0.0, x(v) - left):.1f}" height="{bh}" rx="3" '
            f'fill="{col(r["arm"])}" data-tip="{e(r["tip"])}"/>'
        )
        end = x(v)
        if not nan(r.get("lo")):
            lo, hi = x(r["lo"]), x(r["hi"])
            cy = y + bh / 2
            g.append(
                f'<g class=whisk><line x1="{lo:.1f}" x2="{hi:.1f}" y1="{cy}" y2="{cy}"/>'
                f'<line x1="{lo:.1f}" x2="{lo:.1f}" y1="{cy - 5}" y2="{cy + 5}"/>'
                f'<line x1="{hi:.1f}" x2="{hi:.1f}" y1="{cy - 5}" y2="{cy + 5}"/></g>'
            )
            end = max(end, hi)
        g.append(f'<text class=val x="{end + 8:.1f}" y="{y + bh * 0.72:.1f}">{fmt(v)}</text>')
    return _svg(h, "".join(g), label)


def grouped_tiers(task: dict, arms: list[str], label: str) -> str:
    tiers = [t for t in TIER_ORDER if any(t in task["arms"][a]["by_tier"] for a in arms)]
    bh, inner, outer, top, left = 9, 2, 18, 22, 150
    plot_w = W - left - 70
    group_h = len(arms) * (bh + inner)
    h = top + len(tiers) * (group_h + outer) + 4
    x = lambda v: left + plot_w * v  # noqa: E731
    g = []
    for t in [0, 0.25, 0.5, 0.75, 1.0]:
        g.append(
            f'<line class=grid x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - 4}"/>'
            f'<text class=tick x="{x(t):.1f}" y="{top - 10}" text-anchor="middle">{pct(t, 0)}</text>'
        )
    for ti, tier in enumerate(tiers):
        y0 = top + ti * (group_h + outer)
        g.append(
            f'<text class=rowlab x="{left - 10}" y="{y0 + group_h / 2 + 4:.1f}" text-anchor="end">'
            f"{e(TIER_NAMES[tier])}</text>"
        )
        for ai, a in enumerate(arms):
            bt = task["arms"][a]["by_tier"].get(tier)
            if not bt:
                continue
            y = y0 + ai * (bh + inner)
            tip = f"{nm(a)} · {TIER_NAMES[tier]}: {pct(bt['acc'])} ({bt['k']}/{bt['n']})"
            g.append(
                f'<rect class=mark x="{left}" y="{y}" width="{max(0.0, x(bt["acc"]) - left):.1f}" height="{bh}" '
                f'rx="2" fill="{col(a)}" data-tip="{e(tip)}"/>'
            )
        n_tier = next((task["arms"][a]["by_tier"][tier]["n"] for a in arms if tier in task["arms"][a]["by_tier"]), "")
        g.append(f'<text class=val x="{x(1) + 8:.1f}" y="{y0 + group_h / 2 + 4:.1f}">n={n_tier}</text>')
    return legend(arms) + _svg(h, "".join(g), label)


def _log_ticks(lo: float, hi: float) -> list[float]:
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    return [10**k for k in range(a, b + 1)]


def latency_box(task: dict, arms: list[str], label: str) -> str:
    rows = [(a, task["arms"][a]["latency"]["samples"]) for a in arms if task["arms"][a]["latency"]["samples"]]
    if not rows:
        return ""
    allv = [v for _, s in rows for v in s if v > 0]
    lo, hi = min(allv) * 0.8, max(allv) * 1.25
    ticks = _log_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    left, top, bh, gap = 170, 22, 26, 16
    plot_w = W - left - 30
    h = top + len(rows) * (bh + gap) + 24
    x = lambda v: left + plot_w * (math.log10(max(v, lo)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))  # noqa: E731
    g = []
    for t in ticks:
        g.append(
            f'<line class=grid x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - 22}"/>'
            f'<text class=tick x="{x(t):.1f}" y="{h - 6}" text-anchor="middle">{ms(t)}</text>'
        )
    for i, (a, s) in enumerate(rows):
        y = top + i * (bh + gap)
        cy = y + bh / 2
        q = lambda p, s=s: s[min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))]  # noqa: E731
        p5, p25, p50, p75, p95 = q(5), q(25), q(50), q(75), q(95)
        c = col(a)
        g.append(f'<text class=rowlab x="{left - 10}" y="{cy + 4:.1f}" text-anchor="end">{e(nm(a))}</text>')
        step = max(1, len(s) // 120)
        for j, v in enumerate(s[::step]):
            jit = ((j * 7919) % 17 - 8) / 8 * (bh / 2 - 3)
            g.append(f'<circle cx="{x(v):.1f}" cy="{cy + jit:.1f}" r="1.8" fill="{c}" opacity="0.22"/>')
        g.append(f'<line class=box x1="{x(p5):.1f}" x2="{x(p95):.1f}" y1="{cy}" y2="{cy}"/>')
        tip = f"{nm(a)}: p5 {ms(p5)} · p25 {ms(p25)} · median {ms(p50)} · p75 {ms(p75)} · p95 {ms(p95)} (n={len(s)})"
        g.append(
            f'<rect class=mark x="{x(p25):.1f}" y="{y + 3}" width="{max(2, x(p75) - x(p25)):.1f}" '
            f'height="{bh - 6}" rx="3" fill="{c}" fill-opacity="0.22" stroke="{c}" data-tip="{e(tip)}"/>'
        )
        g.append(
            f'<line x1="{x(p50):.1f}" x2="{x(p50):.1f}" y1="{y + 1}" y2="{y + bh - 1}" stroke="{c}" stroke-width="3"/>'
        )
    return _svg(h, "".join(g), label)


def cost_bars(task: dict, arms: list[str], label: str) -> str:
    vals = {a: task["arms"][a]["cost"]["per_1k_decisions"] for a in arms}
    pos = [v for v in vals.values() if not nan(v) and v > 0]
    if not pos:
        return ""
    ticks = _log_ticks(min(pos) * 0.7, max(pos) * 1.4)
    lo, hi = ticks[0], ticks[-1]
    left, top, bh, gap = 170, 22, 18, 12
    plot_w = W - left - 80
    h = top + len(arms) * (bh + gap) + 8
    x = lambda v: left + plot_w * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))  # noqa: E731
    g = []
    for t in ticks:
        g.append(
            f'<line class=grid x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - 6}"/>'
            f'<text class=tick x="{x(t):.1f}" y="{top - 10}" text-anchor="middle">{usd(t)}</text>'
        )
    for i, a in enumerate(arms):
        y = top + i * (bh + gap)
        v = vals[a]
        g.append(f'<text class=rowlab x="{left - 10}" y="{y + bh * 0.72:.1f}" text-anchor="end">{e(nm(a))}</text>')
        if nan(v) or v <= 0:
            g.append(f'<text class=val x="{left}" y="{y + bh * 0.72:.1f}">$0 · runs locally</text>')
            continue
        ci = task["arms"][a]["cost"]["per_1k_ci"]
        tip = f"{nm(a)}: {usd(v)} per 1,000 decisions (95% CI {usd(ci[0])}–{usd(ci[1])})"
        g.append(
            f'<rect class=mark x="{left}" y="{y}" width="{max(2, x(v) - left):.1f}" height="{bh}" rx="3" '
            f'fill="{col(a)}" data-tip="{e(tip)}"/>'
        )
        g.append(f'<text class=val x="{x(v) + 8:.1f}" y="{y + bh * 0.72:.1f}">{usd(v)}</text>')
    return _svg(h, "".join(g), label)


def pareto(task: dict, arms: list[str], label: str) -> str:
    pts = [
        (a, task["arms"][a]["cost"]["per_1k_decisions"], task["arms"][a]["accuracy"], task["arms"][a]["ci"])
        for a in arms
    ]
    paid = [p for p in pts if not nan(p[1]) and p[1] > 0]
    if not paid:
        return ""
    ticks = _log_ticks(min(p[1] for p in paid) * 0.5, max(p[1] for p in paid) * 2)
    lo, hi = ticks[0], ticks[-1]
    accs = [p[2] for p in pts] + [p[3][0] for p in pts if not nan(p[3][0])]
    ylo = max(0.0, math.floor((min(accs) - 0.05) * 10) / 10)
    yhi = 1.0
    left, top, ph, free_w = 70, 16, 340, 90
    pw = W - left - 40 - free_w
    h = top + ph + 40
    X = lambda v: left + free_w + pw * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))  # noqa: E731
    Y = lambda v: top + ph * (1 - (v - ylo) / (yhi - ylo))  # noqa: E731
    g = []
    yt = ylo
    while yt <= yhi + 1e-9:
        g.append(
            f'<line class=grid x1="{left}" x2="{W - 40}" y1="{Y(yt):.1f}" y2="{Y(yt):.1f}"/>'
            f'<text class=tick x="{left - 8}" y="{Y(yt) + 4:.1f}" text-anchor="end">{pct(yt, 0)}</text>'
        )
        yt = round(yt + 0.1, 10)
    for t in ticks:
        g.append(
            f'<line class=grid x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{top + ph}"/>'
            f'<text class=tick x="{X(t):.1f}" y="{top + ph + 18}" text-anchor="middle">{usd(t)}</text>'
        )
    g.append(
        f'<line class=grid x1="{left + free_w - 20}" x2="{left + free_w - 20}" y1="{top}" y2="{top + ph}" stroke-dasharray="3 3"/>'
        f'<text class=tick x="{left + free_w / 2 - 10}" y="{top + ph + 18}" text-anchor="middle">$0</text>'
        f'<text class=axt x="{left + free_w + pw / 2}" y="{h - 2}" text-anchor="middle">cost per 1,000 decisions (log scale)</text>'
    )
    frontier = []
    for a, c, acc, _ci in sorted(pts, key=lambda p: p[1] if not nan(p[1]) else 0):
        if not frontier or acc > frontier[-1][2]:
            frontier.append((a, c, acc))
    placed: list[tuple[float, float, str]] = []
    for a, c, acc, ci in pts:
        cx = X(c) if not nan(c) and c > 0 else left + free_w / 2 - 10
        if not nan(ci[0]):
            g.append(
                f'<line class=whiskv x1="{cx:.1f}" x2="{cx:.1f}" y1="{Y(ci[0]):.1f}" y2="{Y(ci[1]):.1f}" stroke="{col(a)}"/>'
            )
        on = any(f[0] == a for f in frontier)
        tip = f"{nm(a)}: accuracy {pct(acc)} (95% CI {pct(ci[0])}–{pct(ci[1])}), {usd(c)} per 1k decisions" + (
            " · on the cost–accuracy frontier" if on else ""
        )
        g.append(
            f'<circle class=mark cx="{cx:.1f}" cy="{Y(acc):.1f}" r="{7 if on else 5}" fill="{col(a)}" '
            f'stroke="var(--paper)" stroke-width="2" data-tip="{e(tip)}"/>'
        )
        placed.append((cx, Y(acc), nm(a)))
    g.extend(_place_labels(placed, (left, 0, W - 4, top + ph)))
    return _svg(h, "".join(g), label)


def _place_labels(points: list[tuple[float, float, str]], bounds: tuple[float, float, float, float]) -> list[str]:
    """Greedy label placement around each point, avoiding other labels and dots; leader lines when moved."""
    x0, y0, x1, y1 = bounds
    boxes: list[tuple[float, float, float, float]] = []
    dots = [(x - 9, y - 9, x + 9, y + 9) for x, y, _ in points]
    out = []

    def hit(b):
        return any(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in boxes + dots)

    for x, y, name in sorted(points, key=lambda p: (p[1], p[0])):
        w = 7.0 * len(name)
        chosen = None
        for k in range(0, 8):
            for side in (1, -1):
                for dy in (-9 - 15 * k, 16 + 15 * k):
                    lx = x + 12 * side
                    bx0, bx1 = (lx, lx + w) if side > 0 else (lx - w, lx)
                    b = (bx0, y + dy - 11, bx1, y + dy + 3)
                    if b[0] < x0 or b[2] > x1 or b[1] < y0 or b[3] > y1 or hit(b):
                        continue
                    chosen = (side, dy, b, lx)
                    break
                if chosen:
                    break
            if chosen:
                break
        if chosen is None:
            chosen = (1, -9, (x + 12, y - 20, x + 12 + w, y - 6), x + 12)
        side, dy, b, lx = chosen
        boxes.append(b)
        if abs(dy) > 20:
            out.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{lx:.1f}" y2="{y + dy - 4:.1f}" class="leader"/>')
        out.append(
            f'<text class=ptlab x="{lx:.1f}" y="{y + dy:.1f}" text-anchor="{"start" if side > 0 else "end"}">'
            f"{e(name)}</text>"
        )
    return out


def reliability(task: dict, arms: list[str], label: str) -> str:
    size, left, top = 300, 60, 14
    h = top + size + 42
    X = lambda v: left + size * v  # noqa: E731
    Y = lambda v: top + size * (1 - v)  # noqa: E731
    g = []
    for t in [0, 0.25, 0.5, 0.75, 1]:
        g.append(
            f'<line class=grid x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{top + size}"/>'
            f'<line class=grid x1="{left}" x2="{left + size}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
            f'<text class=tick x="{X(t):.1f}" y="{top + size + 16}" text-anchor="middle">{pct(t, 0)}</text>'
            f'<text class=tick x="{left - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{pct(t, 0)}</text>'
        )
    g.append(
        f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" class="diag"/>'
        f'<text class=axt x="{left + size / 2}" y="{h - 4}" text-anchor="middle">stated confidence</text>'
        f'<text class=axt transform="translate(14 {top + size / 2}) rotate(-90)" text-anchor="middle">observed accuracy</text>'
    )
    for a in arms:
        bins = [b for b in task["arms"][a]["calibration"]["bins"] if b["n"] >= 5]
        if not bins:
            continue
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(b['conf']):.1f},{Y(b['acc']):.1f}" for i, b in enumerate(bins))
        g.append(f'<path d="{path}" fill="none" stroke="{col(a)}" stroke-width="2"/>')
        for b in bins:
            tip = f"{nm(a)}: confidence {pct(b['lo'], 0)}–{pct(b['hi'], 0)} → accuracy {pct(b['acc'])} (n={b['n']})"
            g.append(
                f'<circle class=mark cx="{X(b["conf"]):.1f}" cy="{Y(b["acc"]):.1f}" r="4" fill="{col(a)}" '
                f'stroke="var(--paper)" stroke-width="2" data-tip="{e(tip)}"/>'
            )
    tx = left + size + 40
    g.append(f'<text class=axt x="{tx}" y="{top + 10}">Expected calibration error</text>')
    for i, a in enumerate(arms):
        c = task["arms"][a]["calibration"]
        y = top + 34 + i * 22
        g.append(
            f'<rect x="{tx}" y="{y - 9}" width="10" height="10" rx="2" fill="{col(a)}"/>'
            f'<text class=rowlab x="{tx + 16}" y="{y}">{e(nm(a))}</text>'
            f'<text class=val x="{W - 10}" y="{y}" text-anchor="end">{pct(c["ece"])}</text>'
        )
    return _svg(h, "".join(g), label)


# --------------------------------------------------------------------------- html bits


def table(head: list[str], rows: list[list[str]], num_from: int = 1) -> str:
    th = "".join(f'<th class="{"num" if i >= num_from else ""}">{h}</th>' for i, h in enumerate(head))
    trs = "".join(
        "<tr>" + "".join(f'<td class="{"num" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return f"<div class=tw><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>"


def sw(a: str) -> str:
    return f'<span class=sw style="background:{col(a)}"></span>{e(nm(a))}'


class Figs:
    def __init__(self):
        self.n = 0

    def __call__(self, body: str, caption: str) -> str:
        if not body:
            return ""
        self.n += 1
        return f"<figure>{body}<figcaption><b>Figure {self.n}.</b> {caption}</figcaption></figure>"


def _kind(m: dict, arm: str) -> str:
    return next((a["kind"] for a in m["arms"] if a["name"] == arm), "?")


def _ratio_range(vals: list[float], up: str, down: str) -> str:
    if not vals:
        return "–"
    lo, hi = min(vals), max(vals)
    if lo >= 1:
        return f"{lo:.0f}–{hi:.0f}× {up}" if hi >= 10 else f"{lo:.1f}–{hi:.1f}× {up}"
    if hi <= 1:
        return f"{1 / hi:.1f}–{1 / lo:.1f}× {down}"
    return f"between {1 / lo:.1f}× {down} and {hi:.1f}× {up}"


# --------------------------------------------------------------------------- narrative


def findings(m: dict, arms: list[str]) -> list[str]:
    T = m["tasks"]
    C = T.get("columns")
    if not C:
        return []
    A = C["arms"]
    out = []
    best = max(A, key=lambda a: A[a]["accuracy"])
    out.append(
        f"<b>{e(nm(best))}</b> was the most accurate at mapping columns: {pct(A[best]['accuracy'])} "
        f"(95% CI {pct(A[best]['ci'][0])}–{pct(A[best]['ci'][1])})."
    )
    chat = [a for a in arms if _kind(m, a) == "chat" and a in A]
    for d in [a for a in arms if _kind(m, a) == "decisions" and a in A]:
        if not chat:
            continue
        lats = [A[c]["latency"]["p50"] / A[d]["latency"]["p50"] for c in chat if A[d]["latency"]["p50"]]
        costs = [
            A[c]["cost"]["per_1k_decisions"] / A[d]["cost"]["per_1k_decisions"]
            for c in chat
            if A[d]["cost"]["per_1k_decisions"]
        ]
        diffs = {c: A[d]["accuracy"] - A[c]["accuracy"] for c in chat}
        sig_w, sig_b = [], []
        for c in chat:
            pw = next((p for p in C["pairwise"] if {p["a"], p["b"]} == {d, c}), None)
            if pw and pw["p_holm"] < 0.05:
                (sig_b if diffs[c] > 0 else sig_w).append(nm(c))
        sig = []
        if sig_w:
            sig.append("significantly behind " + ", ".join(sig_w))
        if sig_b:
            sig.append("significantly ahead of " + ", ".join(sig_b))
        sig_txt = "; " + " and ".join(sig) if sig else "; no accuracy difference was statistically significant"
        out.append(
            f"<b>{e(nm(d))}</b> answered {_ratio_range(lats, 'faster', 'slower')} and cost "
            f"{_ratio_range(costs, 'less', 'more')} per decision than the chat LLMs, at "
            f"{100 * min(diffs.values()):+.1f} to {100 * max(diffs.values()):+.1f} points of their accuracy{sig_txt}."
        )
    if "rules" in A:
        P = T.get("pipeline", {}).get("arms", {})
        bp = max((a for a in P if a != "rules"), key=lambda a: P[a]["accuracy"], default=None)
        txt = f"Rules alone reached {pct(A['rules']['accuracy'])}."
        if bp:
            txt += (
                f" In the full pipeline, rules settled {pct(P[bp]['methods']['rules'])} of columns without a "
                f"model call, and {e(nm(bp))} brought end-to-end accuracy to {pct(P[bp]['accuracy'])}."
            )
        out.append(txt)
    det = {a: A[a]["determinism"]["agreement"] for a in A if a != "rules" and not nan(A[a]["determinism"]["agreement"])}
    if det:
        full = [nm(a) for a, v in det.items() if v == 1.0]
        lo = min(det, key=det.get)
        out.append(
            f"Asked the same question again, models kept the same answer {pct(min(det.values()))}–"
            f"{pct(max(det.values()))} of the time (lowest: {e(nm(lo))})."
            + (f" Fully repeatable: {e(', '.join(full))}." if full else " None was fully repeatable.")
        )
    cal = {a: A[a]["calibration"]["ece"] for a in A if a != "rules" and not nan(A[a]["calibration"]["ece"])}
    if cal:
        b = min(cal, key=cal.get)
        out.append(f"<b>{e(nm(b))}</b> had the most trustworthy confidence scores (calibration error {pct(cal[b])}).")
    return out


# --------------------------------------------------------------------------- page

CSS = """
:root {
  /* Layout: a single 1000px reading column; summary first, figures in framed panels, tabs per dataset. */
  --bg:#f5f6f8; --paper:#ffffff; --ink:#151922; --muted:#5b6374; --rule:#e0e3ea; --accent:#2a63c9; --soft:#eef2f9;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --s5:#e87ba4; --s6:#008300; --s7:#6250d6; --s8:#e34948;
  --f-display:"IBM Plex Sans", ui-sans-serif, system-ui, sans-serif;
  --f-text:"IBM Plex Sans", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --f-mono:"IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#0f1115; --paper:#171a21; --ink:#e8eaef; --muted:#9ba3b3; --rule:#2a2f3a; --accent:#7aa7f0; --soft:#1d2330;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; --s6:#0ca30c; --s7:#9085e9; --s8:#e66767;
  color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg:#0f1115; --paper:#171a21; --ink:#e8eaef; --muted:#9ba3b3; --rule:#2a2f3a; --accent:#7aa7f0; --soft:#1d2330;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; --s6:#0ca30c; --s7:#9085e9; --s8:#e66767;
  color-scheme: dark; }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font: 15px/1.6 var(--f-text); margin: 0;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
.page { max-width: 1000px; margin: 0 auto; padding-block: 44px 96px; }
.prose { max-width: 70ch; }
header.top { display: grid; gap: 12px; margin-bottom: 26px; }
.eyebrow { font: 500 12px/1 var(--f-mono); letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
h1 { font: 600 clamp(28px, 4.6vw, 40px)/1.1 var(--f-display); letter-spacing: -0.015em; margin: 0; text-wrap: balance; }
.sub { font-size: 17px; color: var(--muted); margin: 0; max-width: 62ch; }
.tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--rule); margin: 8px 0 28px; overflow-x: auto; }
.tabs a { padding: 10px 16px; color: var(--muted); text-decoration: none; font-weight: 500; border-bottom: 2px solid transparent;
  margin-bottom: -1px; white-space: nowrap; }
.tabs a[aria-selected="true"] { color: var(--ink); border-color: var(--accent); }
.tabs a:hover { color: var(--ink); }
.tabs a:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.tabs small { color: var(--muted); font-weight: 400; margin-left: 6px; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 20px; font: 12.5px/1.4 var(--f-mono); color: var(--muted); margin-bottom: 18px; }
.meta b { color: var(--ink); font-weight: 500; }
.banner { border: 1px solid var(--s4); padding: 10px 14px; border-radius: 6px; font-weight: 600; margin-bottom: 18px; }
h2 { font: 600 22px/1.25 var(--f-display); margin: 52px 0 12px; letter-spacing: -0.01em; text-wrap: balance; }
h3 { font: 600 16px/1.3 var(--f-display); margin: 28px 0 8px; }
h2 .n { color: var(--muted); font: 500 .72em var(--f-mono); margin-right: 10px; }
p { margin: 0 0 12px; }
.summary { background: var(--paper); border: 1px solid var(--rule); border-radius: 10px; padding: 22px 24px 8px; }
.summary h2 { margin: 0 0 10px; font-size: 13px; font-family: var(--f-mono); font-weight: 500; text-transform: uppercase;
  letter-spacing: .06em; color: var(--muted); }
.summary ul { margin: 0 0 14px; padding-left: 20px; display: grid; gap: 8px; max-width: 80ch; }
.summary .tw { margin: 16px 0 14px; border: 0; border-top: 1px solid var(--rule); border-radius: 0; }
nav.toc { font-size: 13.5px; margin: 18px 0 0; display: flex; flex-wrap: wrap; gap: 6px 16px; }
nav.toc a { color: var(--muted); text-decoration: none; }
nav.toc a:hover, nav.toc a:focus-visible { color: var(--accent); text-decoration: underline; }
a { color: var(--accent); }
figure { margin: 18px 0 26px; background: var(--paper); border: 1px solid var(--rule); border-radius: 10px; padding: 18px 18px 12px; }
figcaption { font-size: 13.5px; color: var(--muted); margin-top: 10px; max-width: 82ch; }
figcaption b { color: var(--ink); font-weight: 600; }
svg.chart { width: 100%; height: auto; display: block; overflow: visible; }
svg text { font-family: var(--f-text); }
.tick { fill: var(--muted); font-size: 11px; font-family: var(--f-mono); }
.rowlab { fill: var(--ink); font-size: 12.5px; }
.val { fill: var(--ink); font-size: 12px; font-family: var(--f-mono); }
.axt { fill: var(--muted); font-size: 12px; }
.ptlab { fill: var(--ink); font-size: 12px; font-weight: 600; paint-order: stroke; stroke: var(--paper); stroke-width: 4px; }
.grid { stroke: var(--rule); stroke-width: 1; }
.diag { stroke: var(--muted); stroke-dasharray: 4 4; }
.leader { stroke: var(--muted); stroke-width: 1; }
.whisk line, .whiskv { stroke: var(--ink); stroke-width: 1.5; opacity: .7; }
.box { stroke: var(--muted); stroke-width: 1.5; }
.mark:hover { filter: brightness(1.1); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 12.5px; margin-bottom: 10px; }
.lg i, .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 7px; vertical-align: -1px; }
.tw { overflow-x: auto; margin: 14px 0 22px; border: 1px solid var(--rule); border-radius: 10px; background: var(--paper); }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid var(--rule); vertical-align: top; }
tbody tr:last-child td { border-bottom: 0; }
th { font: 500 11.5px/1.3 var(--f-mono); text-transform: uppercase; letter-spacing: .04em; color: var(--muted); white-space: nowrap; }
td:first-child { white-space: nowrap; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.num { font-family: var(--f-mono); font-size: 12.5px; }
.ci { color: var(--muted); font-size: 11.5px; margin-left: 6px; }
.best { font-weight: 600; }
.sig { color: var(--accent); font-weight: 600; }
code, pre { font-family: var(--f-mono); font-size: 12.5px; }
pre { background: var(--paper); border: 1px solid var(--rule); border-radius: 8px; padding: 12px 14px; overflow-x: auto; }
dl.defs { display: grid; grid-template-columns: minmax(140px, 190px) 1fr; gap: 8px 18px; margin: 12px 0 20px; }
dl.defs dt { font-weight: 600; }
dl.defs dd { margin: 0; color: var(--muted); min-width: 0; }
ul.tight { padding-left: 20px; margin: 0 0 12px; } ul.tight li { margin-bottom: 6px; }
#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--ink); color: var(--paper); font-size: 12.5px;
  padding: 6px 9px; border-radius: 5px; max-width: 320px; line-height: 1.4; }
@media (max-width: 560px) { dl.defs { grid-template-columns: 1fr; } .page { padding-block: 26px 64px; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

JS = """
(function(){
var t=document.getElementById('tip');
document.addEventListener('mousemove',function(ev){var el=ev.target.closest&&ev.target.closest('[data-tip]');
 if(!el){t.hidden=true;return;} t.textContent=el.getAttribute('data-tip');t.hidden=false;
 var x=ev.clientX+14,y=ev.clientY+14,r=t.getBoundingClientRect();
 if(x+r.width>innerWidth-8)x=ev.clientX-r.width-14; if(y+r.height>innerHeight-8)y=ev.clientY-r.height-14;
 t.style.left=x+'px';t.style.top=y+'px';});
var tabs=[].slice.call(document.querySelectorAll('.tabs a')), panels=[].slice.call(document.querySelectorAll('.panel'));
function show(id){ if(!panels.some(function(p){return p.id===id;})) id=panels[0].id;
 panels.forEach(function(p){p.hidden=p.id!==id;});
 tabs.forEach(function(a){a.setAttribute('aria-selected', a.getAttribute('href')==='#'+id ? 'true':'false');}); }
window.addEventListener('hashchange',function(){show(location.hash.slice(1));});
tabs.forEach(function(a){a.addEventListener('click',function(ev){ev.preventDefault();var id=a.getAttribute('href').slice(1);
 show(id); try{history.replaceState(null,'','#'+id);}catch(_){} window.scrollTo(0,0);});});
show(location.hash.slice(1));
document.addEventListener('click',function(ev){var a=ev.target.closest&&ev.target.closest('[data-goto]');
 if(!a)return; ev.preventDefault(); var el=document.getElementById(a.getAttribute('data-goto'));
 if(el) el.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'});});
})();
"""


def _panel(m: dict, pid: str, figs: Figs) -> str:
    meta = m["meta"]
    arms = m["order"]
    T = m["tasks"]
    ds = dict(meta.get("dataset", {}))
    real = ds.get("kind") == "real"
    ds.setdefault("name", "T2Dv2" if real else "Synthetic")
    out: list[str] = []
    w = out.append
    sid = lambda s: f"{pid}-{s}"  # noqa: E731
    sections: list[tuple[str, str]] = []

    def h2(key: str, title: str) -> None:
        sections.append((key, title))
        w(f'<h2 id="{sid(key)}"><span class=n>{len(sections)}</span>{e(title)}</h2>')

    budget = meta.get("budget") or {}
    spent = budget.get("spent_usd")
    if spent is None:
        spent = sum(T[t]["arms"][a]["cost"]["total_usd"] for t in T for a in T[t]["arms"])
    w(
        f"<div class=meta><span>dataset <b>{e(ds.get('name', '?'))}</b></span>"
        f"<span>tables <b>{ds.get('n_sources', '?')}</b></span><span>columns <b>{ds.get('n_columns', '?')}</b></span>"
        f"<span>run <b>{e(meta.get('started_at', '')[:16].replace('T', ' '))} UTC</b></span>"
        f"<span>duration <b>{meta.get('duration_s', 0) / 60:.0f} min</b></span>"
        f"<span>spent <b>{usd(spent)}</b>"
        + (f" of {usd(budget['cap_usd'])} cap" if budget.get("cap_usd") else "")
        + "</span></div>"
    )
    if meta.get("simulated"):
        w("<div class=banner>Simulated run: answers, latencies and costs come from the built-in simulator.</div>")

    # summary
    C = T.get("columns")
    w("<section class=summary>")
    w("<h2>Summary</h2>")
    fl = findings(m, arms)
    if fl:
        w("<ul>" + "".join(f"<li>{x}</li>" for x in fl) + "</ul>")
    if C:
        A = C["arms"]
        best = max(A[a]["accuracy"] for a in A)
        rows = []
        for a in arms:
            if a not in A:
                continue
            r = A[a]
            rows.append(
                [
                    sw(a),
                    f'<span class="{"best" if r["accuracy"] == best else ""}">{pct(r["accuracy"])}</span>{ci_txt(*r["ci"])}',
                    pct(r["harmful_error_rate"]),
                    ms(r["latency"]["p50"]),
                    usd(r["cost"]["per_1k_decisions"]),
                    pct(r["determinism"]["agreement"]) if r["determinism"]["items"] else "–",
                    pct(r["calibration"]["ece"]) if a != "rules" else "–",
                ]
            )
        w(
            table(
                [
                    "Method",
                    "Accuracy · 95% CI",
                    "Wrong field",
                    "Median latency",
                    "Cost / 1k",
                    "Repeatable",
                    "Calibration error",
                ],
                rows,
            )
        )
    w("</section>")
    toc_at = len(out)

    # method
    h2("method", "Method")
    w("<h3>Data</h3>")
    if real:
        w(
            '<div class=prose><p>Tables come from the <a href="http://webdatacommons.org/webtables/goldstandardV2.html">T2Dv2 '
            "gold standard</a> (Web Data Commons): HTML tables extracted from the Common Crawl, with columns matched by hand "
            "to DBpedia properties. Each table belongs to one DBpedia class (Country, Film, Company and so on). For each class, "
            "the canonical schema is every property annotated for that class anywhere in the gold standard. Field types are "
            "inferred from the annotated values, and descriptions are the property names in plain words. No header text is "
            "copied into the schema. A column with no annotated property should stay unmapped.</p>"
            f"<p>{ds.get('n_sources')} of the gold standard's tables were usable (horizontal layout, header in the first "
            f"row, at least 3 data rows), across {ds.get('n_classes')} classes. They hold {ds.get('n_columns')} columns, of "
            f"which {ds.get('n_mapped')} have a true property. Up to 60 data rows per table are used.</p></div>"
        )
    else:
        w(
            "<div class=prose><p>Tables were generated from a fixed seed for three schemas (customer, order, product), so "
            "every answer is known. Column names range from the field name itself to abbreviations, other languages and "
            "opaque names. Value formats vary per column, and distractor columns such as ETL timestamps and notes should "
            'stay unmapped. Enum columns carry raw labels (synonyms, other languages, "unknown") with known meanings.</p></div>'
        )
    tiers = ds.get("tiers", {})
    w(
        table(
            ["Tables", "Columns"]
            + [TIER_NAMES[t] for t in TIER_ORDER]
            + (["Enum labels"] if ds.get("n_labels") else []),
            [
                [str(ds.get("n_sources", "?")), str(ds.get("n_columns", "?"))]
                + [str(tiers.get(t, 0)) for t in TIER_ORDER]
                + ([str(ds["n_labels"])] if ds.get("n_labels") else [])
            ],
            num_from=0,
        )
    )
    w(
        "<p class=prose>Columns are grouped by how close the header is to the true field name: matching, similar "
        "(abbreviation or partial overlap), or unrelated (only the values give it away).</p>"
    )
    w("<h3>Methods compared</h3>")
    rows = []
    for a in m["arms"]:
        mt = a.get("meta") or {}
        pr = mt.get("pricing") or {}
        if a["kind"] == "rules":
            kind, how, price = "Deterministic rules", "Name tokens, abbreviations and value patterns; no model", "local"
        elif a["kind"] == "decisions":
            kind = "Decision model"
            how = "OpenRouter Decisions API, one typed <code>choice</code> question per column"
            price = f"${(pr.get('prompt') or 0) * 1e6:.3f} / ${(pr.get('completion') or 0) * 1e6:.2f}"
        else:
            kind = "Chat LLM"
            pv = mt.get("pinned") or {}
            bits = [f"{k} {v}" if k != "reasoning" else f"reasoning {v.get('effort')}" for k, v in pv.items()]
            how = ", ".join(bits + ["strict JSON schema"])
            price = f"${(pr.get('prompt') or 0) * 1e6:.2f} / ${(pr.get('completion') or 0) * 1e6:.2f}"
        rows.append(
            [
                sw(a["name"]) if a["name"] in _COLOR else e(display_name(a)),
                f"<code>{e(a['model'] or '–')}</code>",
                kind,
                how,
                price,
            ]
        )
    w(table(["Method", "Model id", "Type", "Configuration", "$ per 1M tokens in / out"], rows, num_from=4))
    w("<h3>Protocol</h3>")
    reps = meta.get("repeats", 1)
    rsrc = meta.get("repeat_sources")
    rep_txt = (
        f"Every model-only job was repeated {reps}× "
        + (f"on a seeded subset of {len(rsrc)} tables" if rsrc is not None else "on every table")
        + ", with caching off, to measure repeatability."
    )
    w(
        "<div class=prose><ul class=tight>"
        "<li><b>Column mapping.</b> One request per table. Every column may take any field of its class or no field. "
        "Fields are listed in schema order and no rule scores are shown, so each model is measured on its own.</li>"
        + (
            "<li><b>Label normalisation.</b> One request per enum column with every raw label; the answer is an allowed "
            "value or null.</li>"
            if "labels" in T
            else ""
        )
        + "<li><b>End-to-end pipeline.</b> The production path: rules accept confident columns, the model sees the "
        f"top {meta['settings']['top_k']} remaining candidates for the rest, and answers below confidence "
        f"{meta['settings']['llm_min_confidence']} go to review.</li>"
        f"<li>{rep_txt} Jobs ran in a seeded random order that interleaves methods, with {meta.get('concurrency')} "
        "concurrent requests, so network conditions affect every method alike.</li>"
        + (
            f"<li>Spending was capped at {usd(budget['cap_usd'])}. Jobs ran in priority order (first pass, pipeline, "
            "repeats) and a job only started if the cap could not be crossed.</li>"
            if budget.get("cap_usd")
            else ""
        )
        + "</ul></div>"
    )
    w("<h3>Metrics and statistics</h3>")
    w(
        '<dl class="defs prose">'
        "<dt>Accuracy</dt><dd>Share of decisions equal to the ground truth, on the first pass. No answer counts as wrong.</dd>"
        "<dt>Wrong field</dt><dd>Share of columns mapped to an incorrect field. These corrupt data; abstaining does not.</dd>"
        "<dt>Latency</dt><dd>Wall-clock time per HTTP request. For rules, CPU time per table.</dd>"
        "<dt>Cost</dt><dd>USD charged by OpenRouter (<code>usage.cost</code>) per 1,000 decisions.</dd>"
        "<dt>Repeatable</dt><dd>Share of decisions answered identically on every repeat.</dd>"
        "<dt>Calibration error</dt><dd>Expected calibration error of the stated confidence, 10 bins.</dd>"
        "<dt>Intervals and tests</dt><dd>Accuracy: 95% bootstrap over tables (2,000 resamples). Rates: Wilson intervals. "
        "Pairs of methods: exact McNemar test on the same decisions, Holm-adjusted.</dd></dl>"
    )
    if real:
        cov = {a: T["columns"]["arms"][a]["n"] for a in arms if "columns" in T and a in T["columns"]["arms"]}
        if cov and len(set(cov.values())) > 1:
            w(
                f"<p class=prose>Not every method answered every table: decisions per method range from {min(cov.values())} "
                f"to {max(cov.values())}.</p>"
            )

    # results
    if C:
        A = C["arms"]
        h2("accuracy", "Accuracy")
        w(
            figs(
                hbar_ci(
                    [
                        {
                            "arm": a,
                            "value": A[a]["accuracy"],
                            "lo": A[a]["ci"][0],
                            "hi": A[a]["ci"][1],
                            "tip": f"{nm(a)}: {pct(A[a]['accuracy'])} ({A[a]['k']}/{A[a]['n']})",
                        }
                        for a in arms
                        if a in A
                    ],
                    "Column-mapping accuracy",
                ),
                f"Column-mapping accuracy with 95% confidence intervals (n = {A[arms[0]]['n'] if arms[0] in A else '?'} "
                "columns per method).",
            )
        )
        w(
            figs(
                grouped_tiers(C, [a for a in arms if a in A], "Accuracy by header difficulty"),
                "Accuracy by how close the column header is to the true field name. Hover a bar for counts.",
            )
        )
        w(
            table(
                ["Method"] + [TIER_NAMES[t] for t in TIER_ORDER] + ["Precision when mapped"],
                [
                    [sw(a)]
                    + [
                        (
                            f"{pct(A[a]['by_tier'][t]['acc'])}{ci_txt(*A[a]['by_tier'][t]['ci'])}"
                            if t in A[a]["by_tier"]
                            else "–"
                        )
                        for t in TIER_ORDER
                    ]
                    + [pct(A[a]["precision_when_mapped"])]
                    for a in arms
                    if a in A
                ],
            )
        )

        h2("speed-cost", "Speed and cost")
        w(
            figs(
                latency_box(C, [a for a in arms if a in A], "Request latency"),
                "Latency per request, log scale. Boxes span the 25th–75th percentile, the thick line is the median, "
                "whiskers run from the 5th to the 95th percentile, and dots are individual requests.",
            )
        )
        w(
            figs(
                pareto(C, [a for a in arms if a in A], "Cost against accuracy"),
                "Cost against accuracy. Larger dots are on the frontier: no other method is both cheaper and more "
                "accurate. Vertical lines are 95% confidence intervals.",
            )
        )
        rows = []
        for a in arms:
            if a not in A:
                continue
            L, Cc = A[a]["latency"], A[a]["cost"]
            rows.append(
                [
                    sw(a),
                    f"{ms(L['p50'])}{ci_txt(*L['p50_ci'], f=ms)}",
                    ms(L["p95"]),
                    ms(L["per_decision_p50"]),
                    usd(Cc["per_1k_decisions"]),
                    f"{Cc['input_tokens']:,}",
                    f"{Cc['output_tokens']:,}",
                ]
            )
        w(table(["Method", "Median latency", "p95", "Per column", "Cost / 1k", "Input tokens", "Output tokens"], rows))

        h2("reliability", "Repeatability and calibration")
        det_rows = [a for a in arms if a in A and A[a]["determinism"]["items"]]
        if det_rows:
            D0 = A[det_rows[0]]["determinism"]
            w(
                figs(
                    hbar_ci(
                        [
                            {
                                "arm": a,
                                "value": A[a]["determinism"]["agreement"],
                                "lo": A[a]["determinism"]["agreement_ci"][0],
                                "hi": A[a]["determinism"]["agreement_ci"][1],
                                "tip": f"{nm(a)}: {pct(A[a]['determinism']['agreement'])} of {A[a]['determinism']['items']} "
                                f"decisions identical",
                            }
                            for a in det_rows
                        ],
                        "Repeatability",
                    ),
                    f"Share of column decisions answered identically on all {D0['repeats']} passes "
                    f"({D0['items']} decisions per method), with 95% Wilson intervals. Caching was off.",
                )
            )
        model_arms = [a for a in arms if a in A and a != "rules"]
        if model_arms:
            w(
                figs(
                    reliability(C, model_arms, "Calibration"),
                    "Stated confidence against observed accuracy. A well-calibrated model follows the dashed diagonal. "
                    "Bins with fewer than 5 decisions are hidden.",
                )
            )

    L_ = T.get("labels")
    if L_:
        LA = L_["arms"]
        h2("labels", "Label normalisation")
        w(
            figs(
                hbar_ci(
                    [
                        {
                            "arm": a,
                            "value": LA[a]["accuracy"],
                            "lo": LA[a]["ci"][0],
                            "hi": LA[a]["ci"][1],
                            "tip": f"{nm(a)}: {pct(LA[a]['accuracy'])} ({LA[a]['k']}/{LA[a]['n']})",
                        }
                        for a in arms
                        if a in LA
                    ],
                    "Label accuracy",
                ),
                "Accuracy at mapping raw categorical labels to canonical values.",
            )
        )
        w(
            table(
                ["Method", "Accuracy · 95% CI", "Labels in aliases", "Other labels", "Median latency", "Cost / 1k"],
                [
                    [
                        sw(a),
                        f"{pct(LA[a]['accuracy'])}{ci_txt(*LA[a]['ci'])}",
                        pct(LA[a]["by_tier"].get("easy", {}).get("acc")),
                        pct(LA[a]["by_tier"].get("hard", {}).get("acc")),
                        ms(LA[a]["latency"]["p50"]),
                        usd(LA[a]["cost"]["per_1k_decisions"]),
                    ]
                    for a in arms
                    if a in LA
                ],
            )
        )

    P = T.get("pipeline")
    if P:
        PA = P["arms"]
        h2("pipeline", "End-to-end pipeline")
        w(
            "<p class=prose>The configuration schema-reconciler runs in practice: rules settle confident columns and the model only "
            "sees the rest.</p>"
        )
        w(
            table(
                [
                    "Method",
                    "Accuracy · 95% CI",
                    "Wrong field",
                    "Sent to review",
                    "Settled by rules",
                    "Settled by model",
                    "Time per table",
                    "Cost / 1k",
                ],
                [
                    [
                        sw(a),
                        f"{pct(PA[a]['accuracy'])}{ci_txt(*PA[a]['ci'])}",
                        pct(PA[a]["harmful_error_rate"]),
                        pct(PA[a]["abstain_rate"]),
                        pct(PA[a]["methods"]["rules"]),
                        pct(PA[a]["methods"]["llm"]),
                        ms(PA[a]["latency"]["job_wall_p50"]),
                        usd(PA[a]["cost"]["per_1k_decisions"]),
                    ]
                    for a in arms
                    if a in PA
                ],
            )
        )

    h2("significance", "Significance tests")
    w(
        "<p class=prose>Exact McNemar tests on decisions both methods answered. “A only” counts decisions A got right and "
        "B got wrong. Holm-adjusted p-values below 0.05 are highlighted.</p>"
    )
    for task in ("columns", "labels", "pipeline"):
        if task not in T or not T[task]["pairwise"]:
            continue
        rows = []
        for p in T[task]["pairwise"]:
            if "rules" in (p["a"], p["b"]):
                continue
            s = "sig" if p["p_holm"] < 0.05 else ""
            rows.append(
                [
                    f"{sw(p['a'])} <span class=ci>vs</span> {sw(p['b'])}",
                    str(p["n"]),
                    f"{100 * p['diff']:+.1f} pts",
                    str(p["a_only"]),
                    str(p["b_only"]),
                    f'<span class="{s}">{fmt_p(p["p_holm"])}</span>',
                ]
            )
        if rows:
            w(f"<h3>{TASK_TITLES[task]}</h3>")
            w(table(["A vs B", "Paired n", "A − B", "A only", "B only", "p (Holm)"], rows))
    w(
        "<p class=prose>Every model was significantly more accurate than the rules baseline (p &lt; 0.001); those rows "
        "are omitted.</p>"
        if all(
            p["p_holm"] < 0.001 for t in T for p in T[t]["pairwise"] if "rules" in (p["a"], p["b"]) and p["diff"] < 0
        )
        else ""
    )

    if C:
        A = C["arms"]
        h2("errors", "Where methods go wrong")
        rows = []
        for a in arms:
            if a not in A:
                continue
            cs = A[a]["confusions"][:4]
            rows.append(
                [
                    sw(a),
                    "<br>".join(
                        f"{e(lab(c['truth']))} → {e(lab(c['pred']))} <span class=ci>×{c['count']}</span>" for c in cs
                    )
                    or "–",
                ]
            )
        w(table(["Method", "Most frequent mistakes (truth → answer)"], rows, num_from=2))

    if budget.get("cap_usd") or meta.get("estimate_usd"):
        h2("budget", "Budget")
        spend_rows = []
        for a in arms:
            tot = sum(T[t]["arms"][a]["cost"]["total_usd"] for t in T if a in T[t]["arms"])
            spend_rows.append([sw(a), usd(tot)])
        spend_rows.append(["<b>Total</b>", f"<b>{usd(spent)}</b>"])
        w(table(["Method", "Spent"], spend_rows))
        txt = []
        if meta.get("estimate_usd"):
            txt.append(f"The pre-run estimate was {usd(meta['estimate_usd'])}.")
        if budget.get("cap_usd"):
            txt.append(f"The hard cap was {usd(budget['cap_usd'])}.")
        if budget.get("skipped_jobs"):
            txt.append(
                f"{budget['skipped_jobs']} jobs were skipped to stay under it: "
                + ", ".join(f"{v} in {k}" for k, v in budget["skipped_by_phase"].items())
                + "."
            )
        elif budget.get("cap_usd"):
            txt.append("No job was skipped.")
        failed = {
            a: (T[t]["arms"][a]["failed_jobs"], T[t]["arms"][a]["errors"])
            for t in T
            for a in T[t]["arms"]
            if T[t]["arms"][a]["failed_jobs"]
        }
        for a, (n_f, errs) in failed.items():
            why = (
                "the OpenRouter account ran short of credit (HTTP 402)"
                if any("402" in x for x, _ in errs)
                else "of provider errors"
            )
            txt.append(
                f"{n_f} {nm(a)} request{'s' if n_f > 1 else ''} failed because {why}; affected decisions "
                "count as wrong on a first pass and are left out of repeatability on later passes."
            )
        w(f"<p class=prose>{' '.join(txt)}</p>")

    h2("limits", "Limitations")
    lim = []
    if real:
        lim += [
            "<b>Gold standard coverage.</b> T2Dv2 marks a column unmapped when no DBpedia property was annotated. Some of "
            "those columns (ranks, notes) could arguably map to a field, so “should stay unmapped” accuracy is a "
            "lower bound.",
            "<b>Derived schemas.</b> Each class schema is built from the gold standard itself, so every true field "
            "exists in the schema. In practice a schema may be missing fields.",
        ]
    else:
        lim += [
            "<b>Synthetic data.</b> Name and label pools were written by the same authors as the rules, which may "
            "favour the rules on easy and similar names."
        ]
    lim += [
        "<b>Ceiling effects.</b> When several methods exceed about 97%, gaps of a point or two rest on a handful of "
        "decisions; check the significance tests before reading them as real.",
        "<b>Network and provider.</b> Latency depends on load and route at run time, from one client location. "
        "Rules latency is local CPU time and not comparable to network round trips.",
        "<b>Confidence.</b> The decision model returns probabilities; chat LLMs state a confidence in their output.",
        "<b>Prices</b> are those charged during the run.",
    ]
    w("<div class=prose><ul class=tight>" + "".join(f"<li>{x}</li>" for x in lim) + "</ul></div>")

    h2("repro", "Reproducibility")
    w(f"<pre>{e(meta.get('command', 'schema-reconciler bench'))}</pre>")
    w(
        table(
            ["Setting", "Value"],
            [
                [e(k), f"<code>{e(v)}</code>"]
                for k, v in [
                    ("dataset fingerprint", ds.get("fingerprint")),
                    ("schedule seed", meta.get("seed")),
                    ("passes", meta.get("repeats")),
                    ("concurrency", meta.get("concurrency")),
                    (
                        "sample values per column",
                        meta["settings"]["sample_size"] if meta["settings"]["send_samples"] else 0,
                    ),
                    ("served model versions", ", ".join(meta.get("served_models", [])) or "–"),
                    ("python", meta.get("python")),
                    ("schema-reconciler", meta.get("version")),
                ]
            ],
            num_from=9,
        )
    )

    toc = (
        '<nav class=toc aria-label="Sections">'
        + "".join(f'<a href="#{pid}" data-goto="{sid(k)}">{i + 1} {e(t)}</a>' for i, (k, t) in enumerate(sections))
        + "</nav>"
    )
    out.insert(toc_at, toc)
    return "\n".join(out)


TAB_LABELS = {"real": ("Real-world tables", "T2Dv2"), "synthetic": ("Synthetic tables", "generated")}


def render_html(sets) -> str:
    if isinstance(sets, dict):
        sets = [sets]
    _NAMES.clear()
    _COLOR.clear()
    for m in sets:
        for a in m["arms"]:
            _NAMES.setdefault(a["name"], display_name(a))
    order = []
    for m in sets:
        for a in m["order"]:
            if a not in order:
                order.append(a)
    for i, a in enumerate(order):
        _COLOR[a] = i
    figs = Figs()
    tabs, panels = [], []
    for m in sets:
        kind = m["meta"].get("dataset", {}).get("kind", "synthetic")
        pid = kind if kind in TAB_LABELS else f"set{len(tabs)}"
        label, small = TAB_LABELS.get(kind, (m["meta"].get("dataset", {}).get("name", "Dataset"), ""))
        tabs.append(f'<a href="#{pid}" role="tab" aria-controls="{pid}">{e(label)}<small>{e(small)}</small></a>')
        panels.append(f'<section class=panel id="{pid}" role="tabpanel">{_panel(m, pid, figs)}</section>')
    head = (
        "<title>Schema Matching Benchmark</title>"
        '<meta name="claude:viewport-fit-sides" content="cover">'
        '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">'
        f"<style>{CSS}</style>"
    )
    header = (
        "<header class=top><div class=eyebrow>schema-reconciler · evaluation report</div>"
        "<h1>Schema Matching Benchmark</h1>"
        "<p class=sub>How accurately, quickly and cheaply rules, a structured decision model and chat LLMs map "
        "unfamiliar columns onto a canonical schema.</p></header>"
    )
    nav = f'<nav class=tabs role="tablist" aria-label="Dataset">{"".join(tabs)}</nav>' if len(sets) > 1 else ""
    return (
        head + "<div class=page>" + header + nav + "".join(panels) + "</div><div id=tip hidden></div>"
        f"<script>{JS}</script>"
    )


def render_markdown(m: dict) -> str:
    _NAMES.clear()
    for a in m["arms"]:
        _NAMES[a["name"]] = display_name(a)
    arms = m["order"]
    T = m["tasks"]
    ds = m["meta"].get("dataset", {})
    lines = [
        f"# Schema Matching Benchmark · {ds.get('name', '')}",
        "",
        f"Run {m['meta'].get('started_at')} · {ds.get('n_sources')} tables · {ds.get('n_columns')} columns",
        "",
    ]
    for task in ("columns", "labels", "pipeline"):
        if task not in T:
            continue
        lines += [
            f"## {TASK_TITLES[task]}",
            "",
            "| Method | Accuracy [95% CI] | Wrong field | Repeatable | Median latency | Cost / 1k |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for a in arms:
            if a not in T[task]["arms"]:
                continue
            r = T[task]["arms"][a]
            lines.append(
                f"| {nm(a)} | {pct(r['accuracy'])} [{pct(r['ci'][0])}, {pct(r['ci'][1])}] | "
                f"{pct(r['harmful_error_rate'])} | {pct(r['determinism']['agreement'])} | "
                f"{ms(r['latency']['p50'])} | {usd(r['cost']['per_1k_decisions'])} |"
            )
        lines.append("")
    return "\n".join(lines)
