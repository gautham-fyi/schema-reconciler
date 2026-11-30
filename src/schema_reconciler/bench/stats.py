"""Small, dependency-free statistics used by the benchmark report."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(
    xs: Sequence[float], stat: Callable[[Sequence[float]], float], b: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    reps = sorted(stat([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(b))
    return reps[int(b * alpha / 2)], reps[int(b * (1 - alpha / 2)) - 1]


def cluster_bootstrap_accuracy(
    rows: Sequence[tuple[str, bool]], b: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """95% CI for accuracy, resampling whole sources (decisions within a table are correlated)."""
    by: dict[str, list[bool]] = defaultdict(list)
    for cluster, ok in rows:
        by[cluster].append(ok)
    clusters = list(by.values())
    if not clusters:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    m = len(clusters)
    reps = []
    for _ in range(b):
        k = n = 0
        for _ in range(m):
            c = clusters[rng.randrange(m)]
            k += sum(c)
            n += len(c)
        reps.append(k / n if n else 0.0)
    reps.sort()
    return reps[int(b * alpha / 2)], reps[int(b * (1 - alpha / 2)) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (A right, B wrong) and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def macro_f1(pairs: Sequence[tuple[str, str | None]]) -> float:
    labels = {t for t, _ in pairs} | {p for _, p in pairs if p is not None}
    f1s = []
    for lab in labels:
        tp = sum(1 for t, p in pairs if t == lab and p == lab)
        fp = sum(1 for t, p in pairs if t != lab and p == lab)
        fn = sum(1 for t, p in pairs if t == lab and p != lab)
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return mean(f1s)


def calibration(conf_ok: Sequence[tuple[float, bool]], bins: int = 10) -> dict:
    """Expected calibration error, Brier score and reliability-diagram bins."""
    if not conf_ok:
        return {"ece": float("nan"), "brier": float("nan"), "bins": []}
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for c, ok in conf_ok:
        buckets[min(bins - 1, int(c * bins))].append((c, ok))
    n = len(conf_ok)
    ece = 0.0
    out_bins = []
    for i, bk in enumerate(buckets):
        if not bk:
            continue
        conf = mean(c for c, _ in bk)
        acc = mean(1.0 if ok else 0.0 for _, ok in bk)
        ece += len(bk) / n * abs(conf - acc)
        out_bins.append({"lo": i / bins, "hi": (i + 1) / bins, "n": len(bk), "conf": conf, "acc": acc})
    brier = mean((c - (1.0 if ok else 0.0)) ** 2 for c, ok in conf_ok)
    return {"ece": ece, "brier": brier, "bins": out_bins}


def fmt_p(p: float) -> str:
    if p != p:
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"
