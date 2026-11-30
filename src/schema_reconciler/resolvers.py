"""Resolvers answer the two closed-set questions the pipeline cannot settle by rules:

1. which canonical field (or none) a source column maps to, from a given option list;
2. which allowed enum value (or null) a raw categorical label means.

`LLMResolver` asks a chat LLM through a strict JSON schema; `DecisionsResolver` asks a
decision model (e.g. typesafe/jev-1.13) through typed `choice` questions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Protocol

from .llm import DecisionsClient, LLMClient, LLMError
from .profile import ColumnProfile
from .schema import CanonicalSchema, FieldSpec

UNMAPPED = "__unmapped__"
NULL_VALUE = "__null__"


@dataclass
class ColumnQuestion:
    key: str
    profile: ColumnProfile
    options: list[str]  # field names, plus UNMAPPED
    rule_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class Answer:
    value: str | None  # an allowed option, or None if not answered
    confidence: float = 0.0
    rationale: str = ""
    probabilities: dict[str, float] | None = None


class Resolver(Protocol):
    model: str

    def resolve_columns(
        self, schema: CanonicalSchema, qs: list[ColumnQuestion], send_samples: bool
    ) -> dict[str, Answer]: ...

    def resolve_labels(self, f: FieldSpec, labels: list[str]) -> dict[str, Answer]: ...


def field_brief(f: FieldSpec) -> dict:
    d = {"name": f.name, "type": f.type, "description": f.description}
    if f.aliases:
        d["aliases"] = f.aliases
    if f.values:
        d["values"] = f.values
    return d


def _column_context(schema: CanonicalSchema, qs: list[ColumnQuestion], send_samples: bool) -> dict:
    involved = {o for q in qs for o in q.options}
    return {
        "entity": schema.entity,
        "entity_description": schema.description,
        "canonical_fields": [field_brief(f) for f in schema.fields if f.name in involved],
        "source_columns": [
            {
                "key": q.key,
                **q.profile.for_llm(send_samples),
                "rule_scores": q.rule_scores,
                "allowed_targets": q.options,
            }
            for q in qs
        ],
    }


def _clamp(v) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------- chat LLM

COLUMN_SYSTEM = """You are a schema-reconciliation engine for data integration.
Map each source column to exactly one canonical field, or to "__unmapped__" when no field
truly fits. Use the column name, inferred type, statistics and sample values. Each column
may only use the targets listed in its "allowed_targets". Prefer "__unmapped__" over a
guess: a wrong mapping corrupts data, a missing one is only reported. Two different
columns should not map to the same field unless one is clearly better.
confidence is your probability (0..1) that the mapping is correct. Keep rationale under 25 words."""

ENUM_SYSTEM = """You normalise categorical labels. For each raw label pick the canonical value
with the same meaning, or "__null__" if it means unknown/missing or matches nothing.
Only use the allowed values."""


class LLMResolver:
    def __init__(self, client: LLMClient):
        self.client = client
        self.model = client.model

    def resolve_columns(self, schema, qs, send_samples):
        json_schema = {
            "type": "object",
            "properties": {
                q.key: {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "enum": q.options},
                        "confidence": {"type": "number"},
                        "rationale": {"type": "string"},
                    },
                    "required": ["target", "confidence", "rationale"],
                    "additionalProperties": False,
                }
                for q in qs
            },
            "required": [q.key for q in qs],
            "additionalProperties": False,
        }
        user = json.dumps(_column_context(schema, qs, send_samples), ensure_ascii=False, indent=1)
        res = self.client.complete_json(COLUMN_SYSTEM, user, json_schema, "column_mapping")
        out = {}
        for q in qs:
            a = res.get(q.key) if isinstance(res.get(q.key), dict) else {}
            out[q.key] = Answer(a.get("target"), _clamp(a.get("confidence", 0)), str(a.get("rationale", ""))[:300])
        return out

    def resolve_labels(self, f, labels):
        keys = {f"v{i}": v for i, v in enumerate(labels)}
        allowed = list(f.values) + [NULL_VALUE]
        json_schema = {
            "type": "object",
            "properties": {k: {"type": "string", "enum": allowed} for k in keys},
            "required": list(keys),
            "additionalProperties": False,
        }
        user = json.dumps(
            {"field": field_brief(f), "raw_labels": [{"key": k, "label": v} for k, v in keys.items()]},
            ensure_ascii=False,
            indent=1,
        )
        res = self.client.complete_json(ENUM_SYSTEM, user, json_schema, "enum_mapping")
        return {v: Answer(res.get(k), 1.0 if res.get(k) is not None else 0.0) for k, v in keys.items()}


# --------------------------------------------------------------------------- decision model

_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


def _option_keys(options: list[str], special: dict[str, str]) -> dict[str, str]:
    """option -> API-safe key (1-64 chars of A-Za-z0-9_-), unique and stable."""
    out: dict[str, str] = {}
    used: set[str] = set()
    for o in options:
        k = special.get(o) or (_SAFE.sub("_", o).strip("_")[:60] or "opt")
        base, i = k, 2
        while k in used:
            k = f"{base}_{i}"
            i += 1
        used.add(k)
        out[o] = k
    return out


def _parse_choice(ans: object, back: dict[str, str]) -> Answer:
    if not isinstance(ans, dict) or ans.get("type") != "choice":
        return Answer(None, 0.0, "not answered" if not isinstance(ans, dict) else f"answer type {ans.get('type')!r}")
    choice = ans.get("choice")
    probs = ans.get("probabilities") if isinstance(ans.get("probabilities"), dict) else None
    conf = ans.get("confidence")
    if conf is None and probs:
        conf = probs.get(choice)
    mapped_probs = {back[k]: _clamp(v) for k, v in (probs or {}).items() if k in back} or None
    return Answer(back.get(choice, choice), _clamp(conf), "", mapped_probs)


class DecisionsResolver:
    def __init__(self, client: DecisionsClient):
        self.client = client
        self.model = client.model

    def resolve_columns(self, schema, qs, send_samples):
        state = json.dumps(_column_context(schema, qs, send_samples), ensure_ascii=False, indent=1)
        questions, backs = {}, {}
        for q in qs:
            keys = _option_keys(q.options, {UNMAPPED: "none_of_these"})
            backs[q.key] = {v: k for k, v in keys.items()}
            criteria = {}
            for opt in q.options:
                if opt == UNMAPPED:
                    criteria[keys[opt]] = (
                        "No canonical field fits this column (internal notes, technical "
                        "metadata, or data the schema does not model)."
                    )
                else:
                    f = schema.field(opt)
                    alias = f"; also called {', '.join(f.aliases)}" if f.aliases else ""
                    criteria[keys[opt]] = f"[{f.type}] {f.description or f.name}{alias}"
            questions[q.key] = {
                "type": "choice",
                "instructions": (
                    f"Which canonical '{schema.entity}' field holds the data in source column "
                    f"'{q.profile.name}' (key {q.key} in state.source_columns)? Judge by its name, "
                    f"statistics and sample values. Choose none_of_these if nothing truly fits."
                ),
                "criteria": criteria,
            }
        answers = self.client.decide(state, questions)
        return {q.key: _parse_choice(answers.get(q.key), backs[q.key]) for q in qs}

    def resolve_labels(self, f, labels):
        options = list(f.values) + [NULL_VALUE]
        keys = _option_keys(options, {NULL_VALUE: "unknown_or_none"})
        back = {v: k for k, v in keys.items()}
        criteria = {
            keys[v]: f"The label means '{v}'"
            + (f" (synonyms: {', '.join(f.value_aliases[v])})" if f.value_aliases.get(v) else "")
            for v in f.values
        }
        criteria[keys[NULL_VALUE]] = "The label means unknown or missing, or matches none of the other values."
        state = json.dumps({"field": field_brief(f)}, ensure_ascii=False)
        questions = {
            f"v{i}": {
                "type": "choice",
                "instructions": f"Which canonical value of field '{f.name}' does the raw label {lab!r} mean?",
                "criteria": criteria,
            }
            for i, lab in enumerate(labels)
        }
        answers = self.client.decide(state, questions)
        return {lab: _parse_choice(answers.get(f"v{i}"), back) for i, lab in enumerate(labels)}


def make_resolver(obj) -> Resolver | None:
    """Accept a Resolver, a chat client (anything with complete_json), or a DecisionsClient."""
    if obj is None:
        return None
    if hasattr(obj, "resolve_columns"):
        return obj
    if isinstance(obj, DecisionsClient):
        return DecisionsResolver(obj)
    if hasattr(obj, "complete_json"):
        return LLMResolver(obj)
    raise TypeError(f"cannot build a resolver from {type(obj).__name__}")


__all__ = [
    "Answer",
    "ColumnQuestion",
    "DecisionsResolver",
    "LLMError",
    "LLMResolver",
    "NULL_VALUE",
    "Resolver",
    "UNMAPPED",
    "make_resolver",
]
