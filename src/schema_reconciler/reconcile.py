"""Build a mapping plan: rules first, a closed-set model call only for what rules can't settle."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import Settings
from .llm import LLMError
from .matchers import Score, rank
from .profile import ColumnProfile, profile_frame
from .resolvers import NULL_VALUE, UNMAPPED, ColumnQuestion, Resolver, make_resolver
from .schema import CanonicalSchema, ColumnMapping, FieldSpec, MappingPlan
from .transforms import DEFAULT_TRANSFORM, infer_date_params, infer_number_params, norm_key

__all__ = ["build_plan", "UNMAPPED", "NULL_VALUE"]


@dataclass
class _Ctx:
    schema: CanonicalSchema
    settings: Settings
    resolver: Resolver | None


def build_plan(
    df: pd.DataFrame,
    schema: CanonicalSchema,
    settings: Settings,
    llm,
    source: str,
) -> MappingPlan:
    """`llm` may be None (rules only), a chat client, a DecisionsClient, or a Resolver."""
    resolver = make_resolver(llm)
    ctx = _Ctx(schema, settings, resolver)
    profiles = profile_frame(df, settings.sample_size)
    ranked = {p.name: rank(p, schema.fields) for p in profiles}
    decisions: dict[str, ColumnMapping] = {}
    taken: set[str] = set()

    # 1. empty columns
    for p in profiles:
        if not p.non_null_values:
            decisions[p.name] = ColumnMapping(source_column=p.name, method="unmapped", rationale="column is empty")

    # 2. confident rule matches, strongest first, one column per field
    auto: list[tuple[Score, str]] = []
    for p in profiles:
        if p.name in decisions:
            continue
        r = ranked[p.name]
        top, second = r[0], (r[1].score if len(r) > 1 else 0.0)
        if top.score >= settings.auto_accept and top.score - second >= settings.margin:
            auto.append((top, p.name))
    for top, col in sorted(auto, key=lambda x: (-x[0].score, x[1])):
        if top.field in taken:
            continue
        taken.add(top.field)
        why = "exact name/alias match" if top.exact else f"name {top.name:.2f}, values {top.type:.2f}"
        decisions[col] = ColumnMapping(
            source_column=col, target_field=top.field, method="rules", confidence=top.score, rationale=why
        )

    # 3. everything else -> closed-set model call (or review if no model)
    pending = [p for p in profiles if p.name not in decisions]
    if pending:
        decisions.update(_resolve_pending(ctx, pending, ranked, taken))

    # 4. deterministic transforms + per-column params
    by_name = {p.name: p for p in profiles}
    for col, m in decisions.items():
        if m.target_field:
            _attach_transform(ctx, m, schema.field(m.target_field), by_name[col])

    columns = [decisions[p.name] for p in profiles]
    mapped = {m.target_field for m in columns if m.target_field}
    return MappingPlan(
        entity=schema.entity,
        source=source,
        schema_fingerprint=schema.fingerprint(),
        source_columns=list(df.columns),
        model=resolver.model if resolver else None,
        seed=settings.seed if resolver else None,
        columns=columns,
        unmapped_fields=[f.name for f in schema.fields if f.name not in mapped],
    )


def _review(p: ColumnProfile, r: list[Score], taken: set[str], settings: Settings, why: str) -> ColumnMapping:
    sug = next((s for s in r if s.field not in taken and s.score >= settings.suggest), None)
    return ColumnMapping(
        source_column=p.name,
        method="needs_review",
        confidence=sug.score if sug else 0.0,
        suggestion=sug.field if sug else None,
        rationale=why,
    )


def _resolve_pending(
    ctx: _Ctx, pending: list[ColumnProfile], ranked: dict[str, list[Score]], taken: set[str]
) -> dict[str, ColumnMapping]:
    s = ctx.settings
    out: dict[str, ColumnMapping] = {}
    if ctx.resolver is None:
        for p in pending:
            out[p.name] = _review(p, ranked[p.name], taken, s, "ambiguous for rules; no model configured")
        return out

    proposals: list[tuple[ColumnProfile, str, float, str]] = []
    for start in range(0, len(pending), s.llm_batch):
        chunk = pending[start : start + s.llm_batch]
        qs = []
        for i, p in enumerate(chunk):
            opts = [sc.field for sc in ranked[p.name] if sc.field not in taken][: s.top_k] + [UNMAPPED]
            qs.append(
                ColumnQuestion(f"c{i}", p, opts, {sc.field: sc.score for sc in ranked[p.name] if sc.field in opts})
            )
        try:
            answers = ctx.resolver.resolve_columns(ctx.schema, qs, s.send_samples)
        except LLMError as e:
            for p in chunk:
                out[p.name] = _review(p, ranked[p.name], taken, s, f"model unavailable: {e}")
            continue
        for q in qs:
            p, a = q.profile, answers.get(q.key)
            if a is None or a.value not in q.options:
                got = None if a is None else a.value
                out[p.name] = _review(p, ranked[p.name], taken, s, f"model returned invalid target {got!r}")
            elif a.value == UNMAPPED:
                out[p.name] = ColumnMapping(
                    source_column=p.name,
                    method="unmapped",
                    confidence=a.confidence,
                    rationale=a.rationale or "model: no field fits",
                )
            elif a.confidence < s.llm_min_confidence:
                m = _review(
                    p, ranked[p.name], taken, s, f"model low confidence ({a.confidence:.2f}) {a.rationale}".strip()
                )
                m.suggestion = a.value
                out[p.name] = m
            else:
                proposals.append((p, a.value, a.confidence, a.rationale))

    # one column per field: highest model confidence, then rule score, then column name
    rule = {p.name: {sc.field: sc.score for sc in ranked[p.name]} for p, *_ in proposals}
    proposals.sort(key=lambda x: (-x[2], -rule[x[0].name][x[1]], x[0].name))
    for p, target, conf, why in proposals:
        if target in taken:
            m = _review(p, ranked[p.name], taken, s, f"model chose {target!r} but a better column already has it")
            m.warnings.append("field conflict")
            out[p.name] = m
            continue
        taken.add(target)
        out[p.name] = ColumnMapping(
            source_column=p.name,
            target_field=target,
            method="llm",
            confidence=round(conf, 4),
            rationale=why or "model choice",
        )
    return out


def _attach_transform(ctx: _Ctx, m: ColumnMapping, f: FieldSpec, p: ColumnProfile) -> None:
    m.transform = DEFAULT_TRANSFORM[f.type]
    params = dict(f.params)
    if f.type in {"date", "datetime"}:
        inferred, warns = infer_date_params(p.non_null_values)
        params = {**inferred, **params}
        m.warnings.extend(warns)
    elif f.type in {"number", "integer"}:
        inferred, warns = infer_number_params(p.non_null_values)
        params = {**inferred, **params}
        m.warnings.extend(warns)
    elif f.type == "enum":
        m.value_map, warns = enum_value_map(ctx.resolver, f, p.non_null_values)
        m.warnings.extend(warns)
    m.params = params


def alias_lookup(f: FieldSpec) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canon in f.values:
        lookup[norm_key(canon)] = canon
        for alias in f.value_aliases.get(canon, []):
            lookup[norm_key(alias)] = canon
    return lookup


def enum_value_map(
    resolver: Resolver | None, f: FieldSpec, values: list[str]
) -> tuple[dict[str, str | None], list[str]]:
    lookup = alias_lookup(f)
    vm: dict[str, str | None] = {}
    unknown: list[str] = []
    for v in sorted(set(values)):
        canon = lookup.get(norm_key(v))
        if canon is not None:
            vm[v] = canon
        else:
            unknown.append(v)
    warns: list[str] = []
    if len(unknown) > 200:
        warns.append(f"{len(unknown) - 200} rare labels left unmapped (cap 200)")
        unknown = unknown[:200]
    if unknown and resolver is not None:
        try:
            answers = resolver.resolve_labels(f, unknown)
            for v in unknown:
                a = answers.get(v)
                if a is not None and a.value in f.values:
                    vm[v] = a.value
                elif a is not None and a.value == NULL_VALUE:
                    vm[v] = None
                else:
                    warns.append(f"model gave no valid value for label {v!r}")
            unknown = [v for v in unknown if v not in vm]
        except LLMError as e:
            warns.append(f"model unavailable for enum labels: {e}")
    if unknown:
        warns.append(f"unmapped labels (rows will be rejected): {unknown[:10]}")
    return vm, warns
