"""Real-world benchmark data: the T2Dv2 gold standard (Web Data Commons).

T2Dv2 holds HTML tables extracted from the Common Crawl, with hand-checked correspondences
from table columns to DBpedia properties. We turn it into the same shape as the synthetic
benchmark:

* one canonical schema per DBpedia class (e.g. Country, Film), whose fields are the
  properties annotated for that class anywhere in the gold standard;
* one source table per annotated web table, with each column's true field, or
  "__unmapped__" when the gold standard assigns it no property.

Field types are inferred from the annotated columns' values; field descriptions are the
humanised property names. No aliases are given, so no header text leaks into the schema.

Source: http://webdatacommons.org/webtables/goldstandardV2.html (correspondences Apache 2.0).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from ..matchers import name_similarity
from ..profile import name_tokens, profile_column
from ..resolvers import UNMAPPED
from ..schema import CanonicalSchema
from ..transforms import is_null
from .dataset import Source

LABEL_URI = "http://www.w3.org/2000/01/rdf-schema#label"


def _load_json(p: Path) -> dict:
    b = p.read_bytes()
    try:
        return json.loads(b.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(b.decode("cp1252", errors="replace"))


def _prop_name(uri: str) -> str:
    if uri == LABEL_URI:
        return "name"
    local = re.split(r"[/#]", uri.rstrip("/"))[-1]
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", local).lower()


def _humanise(field: str, cls: str) -> str:
    if field == "name":
        return f"The name or title that identifies the {cls}."
    return f"{field.replace('_', ' ').capitalize()} of the {cls}."


def _class_name(uri: str) -> str:
    local = uri.rstrip("/").split("/")[-1]
    return local[:1].upper() + local[1:]


def _infer_type(values_per_column: list[list[str]]) -> str:
    votes = Counter()
    for vals in values_per_column:
        p = profile_column("x", vals)
        h = p.pattern_hits
        if h["date"] >= 0.8 and h["integer"] < 0.8:
            votes["date"] += 1
        elif h["integer"] >= 0.8:
            votes["integer"] += 1
        elif h["number"] >= 0.8:
            votes["number"] += 1
        else:
            votes["string"] += 1
    t, _ = votes.most_common(1)[0]
    return t


def _clean_header(h: str, i: int, used: set[str]) -> str:
    h = re.sub(r"\s+", " ", (h or "").replace(" ", " ")).strip()
    if not h:
        h = f"column_{i + 1}"
    base, n = h, 2
    while h in used:
        h = f"{base} ({n})"
        n += 1
    used.add(h)
    return h


def load(root: Path, min_rows: int = 3, max_rows: int = 60) -> tuple[list[Source], dict[str, CanonicalSchema], dict]:
    root = Path(root)
    classes: dict[str, str] = {}
    with open(root / "classes_GS.csv", newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            if len(row) >= 3:
                classes[row[0].removesuffix(".tar.gz")] = _class_name(row[2])

    stats = Counter()
    tables = []
    for tid, cls in sorted(classes.items()):
        tp, pp = root / "tables" / f"{tid}.json", root / "property" / f"{tid}.csv"
        if not tp.exists() or not pp.exists():
            stats["missing_files"] += 1
            continue
        t = _load_json(tp)
        if t.get("tableOrientation") not in ("HORIZONTAL", "HORIZONAL") or t.get("headerPosition") != "FIRST_ROW":
            stats["skipped_layout"] += 1
            continue
        cols = t["relation"]
        n_rows = min(len(c) for c in cols) - 1
        if n_rows < min_rows:
            stats["skipped_small"] += 1
            continue
        gold: dict[int, str] = {}
        with open(pp, newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) >= 4 and row[3].strip().isdigit():
                    gold[int(row[3])] = _prop_name(row[0])
        if not gold:
            stats["no_gold"] += 1
            continue
        tables.append((tid, cls, t, cols, gold))

    # canonical schema per class: every property annotated for that class
    prop_values: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    for _tid, cls, _t, cols, gold in tables:
        for ci, prop in gold.items():
            if ci < len(cols):
                prop_values[(cls, prop)].append([v for v in cols[ci][1 : max_rows + 1] if not is_null(v)])
    schemas: dict[str, CanonicalSchema] = {}
    for cls in sorted({c for _, c, *_ in tables}):
        props = sorted({p for (c, p) in prop_values if c == cls}, key=lambda p: (p != "name", p))
        fields = [
            {
                "name": p,
                "type": _infer_type(prop_values[(cls, p)]) if p != "name" else "string",
                "description": _humanise(p, cls),
            }
            for p in props
        ]
        schemas[cls] = CanonicalSchema.model_validate(
            {"entity": cls, "description": f"A {cls} as described in DBpedia.", "fields": fields}
        )

    sources: list[Source] = []
    for tid, cls, _t, cols, gold in tables:
        used: set[str] = set()
        names = [_clean_header(c[0], i, used) for i, c in enumerate(cols)]
        data = {names[i]: [v if v is not None else "" for v in c[1 : max_rows + 1]] for i, c in enumerate(cols)}
        df = pd.DataFrame(data, dtype=object)
        truth = {names[i]: gold.get(i, UNMAPPED) for i in range(len(cols))}
        tier = {}
        for n in names:
            if truth[n] == UNMAPPED:
                tier[n] = "distractor"
                continue
            sim = name_similarity(name_tokens(n), name_tokens(truth[n]))
            tier[n] = "easy" if sim >= 0.95 else "medium" if sim >= 0.5 else "hard"
        sources.append(Source(f"{cls}:{tid[:24]}", cls, df, truth, tier))
        stats["tables"] += 1
    stats["columns"] = sum(len(s.truth) for s in sources)
    stats["mapped_columns"] = sum(1 for s in sources for v in s.truth.values() if v != UNMAPPED)
    stats["classes"] = len(schemas)
    return sources, schemas, dict(stats)
