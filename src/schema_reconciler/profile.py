"""Column profiling: names -> tokens, values -> pattern statistics."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from .transforms import (
    EMAIL_RE,
    FALSE_TOKENS,
    TRUE_TOKENS,
    TransformError,
    clean_str,
    is_null,
    parse_datetime,
    t_number,
)

# --------------------------------------------------------------------------- names

ABBREVIATIONS: dict[str, list[str]] = {
    "amt": ["amount"],
    "qty": ["quantity"],
    "addr": ["address"],
    "tel": ["phone"],
    "telephone": ["phone"],
    "mob": ["mobile"],
    "cell": ["mobile"],
    "dob": ["birth", "date"],
    "num": ["number"],
    "no": ["number"],
    "nbr": ["number"],
    "nr": ["number"],
    "fname": ["first", "name"],
    "lname": ["last", "name"],
    "cust": ["customer"],
    "acct": ["account"],
    "acc": ["account"],
    "ltv": ["lifetime", "value"],
    "clv": ["lifetime", "value"],
    "dt": ["date"],
    "ts": ["timestamp"],
    "desc": ["description"],
    "pct": ["percent"],
    "cnt": ["count"],
    "yr": ["year"],
    "usr": ["user"],
    "msisdn": ["phone"],
    "zip": ["postal", "code"],
    "postcode": ["postal", "code"],
    "org": ["organization"],
    "co": ["company"],
    "ref": ["reference"],
    "e-mail": ["email"],
    "mail": ["email"],
    "optin": ["opt", "in"],
    "signup": ["sign", "up"],
}
STOPWORDS = {"the", "of", "a", "an", "is", "field", "col", "column", "value"}

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def name_tokens(name: str) -> list[str]:
    s = name.replace("#", " number ")
    s = re.sub(r"(?i)\be[\s_\-]?mail\b", "email", s)
    s = _CAMEL.sub(" ", s)
    parts = re.split(r"[^0-9A-Za-z]+", s.lower())
    out: list[str] = []
    for p in parts:
        if not p or p in STOPWORDS:
            continue
        out.extend(ABBREVIATIONS.get(p, [p]))
    return out


# --------------------------------------------------------------------------- values

_PHONE_RE = re.compile(r"^\+?[\d\s().\-/]{7,22}(?:\s*(?:ext\.?|x)\s*\d+)?$", re.I)
_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.I)
_UUID_RE = re.compile(r"^[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}$", re.I)


def _is_phone(s: str) -> bool:
    if not _PHONE_RE.match(s):
        return False
    digits = re.sub(r"\D", "", s)
    if not 7 <= len(digits) <= 15:
        return False
    return s.startswith("+") or bool(re.search(r"[\s().\-/]", s)) or len(digits) in (10, 11)


def _is_date(s: str) -> bool:
    if re.fullmatch(r"-?\d{1,6}(\.\d+)?", s):  # plain small numbers are not dates
        return False
    for dayfirst in (False, True):
        try:
            parse_datetime(s, dayfirst)
            return True
        except TransformError:
            pass
    return False


def _is_number(s: str) -> bool:
    for dec in (".", ","):
        try:
            t_number(s, decimal=dec)
            return bool(re.search(r"\d", s))
        except TransformError:
            pass
    return False


def _is_integer(s: str) -> bool:
    return bool(re.fullmatch(r"[+-]?\d[\d,_ ]*", s))


DETECTORS = {
    "boolean": lambda s: s.casefold() in TRUE_TOKENS | FALSE_TOKENS,
    "uuid": lambda s: bool(_UUID_RE.match(s)),
    "email": lambda s: bool(EMAIL_RE.match(s.lower().removeprefix("mailto:"))),
    "url": lambda s: bool(_URL_RE.match(s)),
    "date": _is_date,
    "phone": _is_phone,
    "integer": _is_integer,
    "number": _is_number,
}
TYPE_PRIORITY = ["boolean", "uuid", "email", "url", "date", "phone", "integer", "number"]


@dataclass
class ColumnProfile:
    name: str
    tokens: list[str]
    n_rows: int
    null_rate: float
    distinct_count: int
    samples: list[str]
    pattern_hits: dict[str, float] = field(default_factory=dict)
    inferred_type: str = "string"
    non_null_values: list[str] = field(default_factory=list, repr=False)

    def for_llm(self, send_samples: bool) -> dict[str, Any]:
        d = asdict(self)
        d.pop("non_null_values")
        d.pop("tokens")
        d["pattern_hits"] = {k: round(v, 2) for k, v in self.pattern_hits.items() if v > 0}
        d["null_rate"] = round(self.null_rate, 3)
        if not send_samples:
            d.pop("samples")
        return d


def profile_column(name: str, values: list[Any], sample_size: int = 8, max_scan: int = 5000) -> ColumnProfile:
    n = len(values)
    non_null = [clean_str(v) for v in values if not is_null(v)]
    counts = Counter(non_null)
    # deterministic samples: most frequent first, ties broken alphabetically
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    samples = [v[:80] for v, _ in ranked[:sample_size]]
    scan = non_null[:max_scan]
    hits = {k: (sum(1 for s in scan if det(s)) / len(scan) if scan else 0.0) for k, det in DETECTORS.items()}
    inferred = next((t for t in TYPE_PRIORITY if hits[t] >= 0.9), None)
    if inferred is None:
        distinct = len(counts)
        inferred = "categorical" if non_null and distinct <= 12 and distinct <= 0.5 * len(non_null) else "string"
    return ColumnProfile(
        name=name,
        tokens=name_tokens(name),
        n_rows=n,
        null_rate=(1 - len(non_null) / n) if n else 1.0,
        distinct_count=len(counts),
        samples=samples,
        pattern_hits=hits,
        inferred_type=inferred,
        non_null_values=non_null,
    )


def profile_frame(df: pd.DataFrame, sample_size: int = 8) -> list[ColumnProfile]:
    return [profile_column(c, df[c].tolist(), sample_size) for c in df.columns]
