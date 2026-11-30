"""Canonical (target) schema and the mapping-plan format."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

FieldType = Literal["string", "email", "phone", "date", "datetime", "number", "integer", "boolean", "enum"]


class FieldSpec(BaseModel):
    name: str
    type: FieldType = "string"
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    required: bool = False
    values: list[str] = Field(default_factory=list)  # enum only
    value_aliases: dict[str, list[str]] = Field(default_factory=dict)
    params: dict = Field(default_factory=dict)  # fixed transform params, e.g. default_country_code

    @model_validator(mode="after")
    def _check_enum(self) -> FieldSpec:
        if self.type == "enum" and not self.values:
            raise ValueError(f"enum field {self.name!r} needs 'values'")
        return self


class CanonicalSchema(BaseModel):
    entity: str
    description: str = ""
    fields: list[FieldSpec]

    @model_validator(mode="after")
    def _unique(self) -> CanonicalSchema:
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            raise ValueError("duplicate field names in schema")
        return self

    def field(self, name: str) -> FieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    def fingerprint(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @classmethod
    def load(cls, path: str | Path) -> CanonicalSchema:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


Method = Literal["rules", "llm", "needs_review", "unmapped"]


class ColumnMapping(BaseModel):
    source_column: str
    target_field: str | None = None
    method: Method = "unmapped"
    confidence: float = 0.0
    rationale: str = ""
    suggestion: str | None = None
    transform: str | None = None
    params: dict = Field(default_factory=dict)
    value_map: dict[str, str | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class MappingPlan(BaseModel):
    version: int = 1
    entity: str
    source: str
    schema_fingerprint: str
    source_columns: list[str]
    model: str | None = None
    seed: int | None = None
    columns: list[ColumnMapping]
    unmapped_fields: list[str] = Field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True, width=120)
        )

    @classmethod
    def load(cls, path: str | Path) -> MappingPlan:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
