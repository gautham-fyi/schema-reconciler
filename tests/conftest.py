import json
from pathlib import Path

import pytest

from schema_reconciler.schema import CanonicalSchema

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def schema():
    return CanonicalSchema.load(ROOT / "examples" / "customer.schema.yaml")


class FakeLLM:
    """Answers like a model would, from a fixed lookup. Records every request."""

    model = "fake/model"

    def __init__(self, columns=None, labels=None, confidence=0.9):
        self.columns = columns or {}
        self.labels = labels or {}
        self.confidence = confidence
        self.requests = []

    def complete_json(self, system, user, schema, name):
        self.requests.append((name, json.loads(user), schema))
        body = json.loads(user)
        if name == "column_mapping":
            out = {}
            for c in body["source_columns"]:
                tgt = self.columns.get(c["name"], "__unmapped__")
                out[c["key"]] = {"target": tgt, "confidence": self.confidence, "rationale": "fake"}
            return out
        return {r["key"]: self.labels.get(r["label"], "__null__") for r in body["raw_labels"]}


@pytest.fixture
def fake_llm_cls():
    return FakeLLM
