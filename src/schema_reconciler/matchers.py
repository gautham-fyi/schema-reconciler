"""Deterministic column -> field scoring (names + value evidence)."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from .profile import ColumnProfile, name_tokens
from .schema import FieldSpec
from .transforms import norm_key

NAME_WEIGHT = 0.6
TYPE_WEIGHT = 0.4


@dataclass(frozen=True)
class Score:
    field: str
    score: float
    name: float
    type: float
    exact: bool


def name_similarity(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    if a == b or "".join(a) == "".join(b):
        return 1.0
    sa, sb = set(a), set(b)
    jaccard = len(sa & sb) / len(sa | sb)
    seq = SequenceMatcher(None, "".join(a), "".join(b)).ratio()
    contain = 0.8 if (sa <= sb or sb <= sa) else 0.0
    return max(jaccard, 0.9 * seq, contain)


def type_compatibility(p: ColumnProfile, f: FieldSpec) -> float:
    if not p.non_null_values:
        return 0.0
    h = p.pattern_hits
    match f.type:
        case "email":
            return h["email"]
        case "phone":
            return h["phone"]
        case "date" | "datetime":
            return h["date"]
        case "integer":
            return h["integer"]
        case "number":
            return max(h["number"], h["integer"])
        case "boolean":
            return h["boolean"]
        case "enum":
            allowed = {norm_key(v) for v in f.values}
            for aliases in f.value_aliases.values():
                allowed |= {norm_key(a) for a in aliases}
            distinct = {norm_key(v) for v in p.non_null_values}
            overlap = len(distinct & allowed) / len(distinct) if distinct else 0.0
            low_cardinality = 0.6 if p.inferred_type in {"categorical", "boolean"} else 0.2
            return max(overlap, low_cardinality)
        case _:  # string: anything fits, but strongly-typed columns are a weaker fit
            return 0.5 if p.inferred_type in {"email", "phone", "date", "boolean", "number", "integer"} else 0.7


def score(p: ColumnProfile, f: FieldSpec) -> Score:
    candidates = [name_tokens(f.name)] + [name_tokens(a) for a in f.aliases]
    name = max(name_similarity(p.tokens, c) for c in candidates)
    exact = name == 1.0
    typ = type_compatibility(p, f)
    total = NAME_WEIGHT * name + TYPE_WEIGHT * typ
    if exact and typ >= 0.5:
        total = max(total, 0.95)
    return Score(f.name, round(total, 4), round(name, 4), round(typ, 4), exact)


def rank(p: ColumnProfile, fields: list[FieldSpec]) -> list[Score]:
    """All fields scored for one column, best first, ties broken by field name."""
    return sorted((score(p, f) for f in fields), key=lambda s: (-s.score, s.field))
