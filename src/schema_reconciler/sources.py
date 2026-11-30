"""Load any source (files or SQL databases) as a raw, all-string DataFrame."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def _rawify(v: Any) -> Any:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False)
    return v if isinstance(v, str) else str(v)


def _finalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.astype(object)
    for c in df.columns:
        df[c] = [_rawify(v) for v in df[c].tolist()]
    df.columns = [str(c) for c in df.columns]
    return df.reset_index(drop=True)


def is_database_url(source: str) -> bool:
    return "://" in source and not source.startswith(("http://", "https://", "file://"))


def load_source(source: str, table: str | None = None, query: str | None = None) -> pd.DataFrame:
    """Load a source as strings so profiling sees exactly what is stored.

    - Files: .csv .tsv .json .jsonl/.ndjson .xlsx .parquet (nested JSON is flattened with '.')
    - Databases: any SQLAlchemy URL, e.g. postgresql+psycopg://..., sqlite:///file.db,
      together with --table or --query.
    """
    if is_database_url(source):
        from sqlalchemy import create_engine, text

        if not (table or query):
            raise ValueError("database sources need a table or a query")
        engine = create_engine(source)
        sql = query or f'SELECT * FROM "{table}"'
        with engine.connect() as conn:
            return _finalise(pd.read_sql(text(sql), conn))

    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suffix == ".tsv" else None
        df = pd.read_csv(path, dtype=str, keep_default_na=False, sep=sep, engine="python")
    elif suffix in {".jsonl", ".ndjson"}:
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        df = pd.json_normalize(records, sep=".")
    elif suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            # {"data": [...]} / {"records": [...]} style wrappers
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if len(lists) == 1 else [data]
        df = pd.json_normalize(data, sep=".")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, dtype=str, keep_default_na=False)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"unsupported source type: {source}")
    return _finalise(df)


def source_label(source: str, table: str | None = None) -> str:
    if is_database_url(source):
        # never write credentials into a plan
        from sqlalchemy.engine import make_url

        url = make_url(source).set(password=None, username=None)
        return f"{url.render_as_string(hide_password=True)}#{table or 'query'}"
    return Path(source).name
