"""Apply a reviewed mapping plan. Pure code, no LLM: same input + plan -> same output."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .schema import CanonicalSchema, MappingPlan
from .transforms import TRANSFORMS, TransformError, is_null


class SchemaDriftError(RuntimeError):
    pass


@dataclass
class ApplyResult:
    data: pd.DataFrame
    rejects: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def apply_plan(
    df: pd.DataFrame,
    plan: MappingPlan,
    schema: CanonicalSchema,
    source_name: str | None = None,
    strict_schema: bool = True,
) -> ApplyResult:
    warnings: list[str] = []
    if strict_schema and plan.schema_fingerprint != schema.fingerprint():
        raise SchemaDriftError("canonical schema changed since this plan was built; re-run `plan`")

    mapped = [m for m in plan.columns if m.target_field]
    missing = [m.source_column for m in mapped if m.source_column not in df.columns]
    if missing:
        raise SchemaDriftError(f"source is missing mapped columns: {missing}")
    new_cols = [c for c in df.columns if c not in set(plan.source_columns)]
    if new_cols:
        warnings.append(f"source has new columns not in the plan (ignored): {new_cols}")

    n = len(df)
    out: dict[str, list] = {f.name: [None] * n for f in schema.fields}
    rejects: list[dict] = []
    for m in mapped:
        if m.transform not in TRANSFORMS:
            raise ValueError(f"unknown transform {m.transform!r} for column {m.source_column!r}")
        fn = TRANSFORMS[m.transform]
        params = dict(m.params)
        if m.transform == "enum":
            params["value_map"] = m.value_map
        col = out[m.target_field]
        for i, raw in enumerate(df[m.source_column].tolist()):
            if is_null(raw):
                continue
            try:
                col[i] = fn(raw, **params)
            except TransformError as e:
                rejects.append(
                    {
                        "row": i,
                        "source_column": m.source_column,
                        "target_field": m.target_field,
                        "value": str(raw),
                        "error": str(e),
                    }
                )

    for f in schema.fields:
        if f.required:
            for i, v in enumerate(out[f.name]):
                if v is None:
                    rejects.append(
                        {
                            "row": i,
                            "source_column": None,
                            "target_field": f.name,
                            "value": None,
                            "error": "required field is empty",
                        }
                    )

    data = pd.DataFrame(
        {k: pd.Series(v, dtype=object) for k, v in out.items()}, columns=[f.name for f in schema.fields]
    )
    if source_name is not None:
        data.insert(0, "_source", source_name)
        data.insert(1, "_source_row", range(n))
    rej = pd.DataFrame(rejects, columns=["row", "source_column", "target_field", "value", "error"])
    if source_name is not None and len(rej):
        rej.insert(0, "_source", source_name)
    return ApplyResult(data, rej, warnings)
