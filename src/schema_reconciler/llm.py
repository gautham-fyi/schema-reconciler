"""OpenRouter clients built for reproducibility and measurement.

Two endpoint families are supported:

* Chat LLMs  (POST /api/v1/chat/completions) - free-text generators that we pin with
  temperature=0, top_p=1, a fixed seed and a strict JSON schema whose enums contain only
  the allowed answers.
* Decision models (POST /api/alpha/decisions), e.g. typesafe/jev-1.13 - models that
  return a typed choice with a probability per option instead of generated text.

Hosted inference is not bit-exact even at temperature 0, so every response is stored in a
content-addressed lock cache: identical request -> identical stored answer, forever.

Every HTTP call is recorded as a CallRecord (latency, cost, tokens) for benchmarking.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from .config import Settings


class LLMError(RuntimeError):
    pass


@dataclass
class CallRecord:
    endpoint: str  # "chat" | "decisions"
    model: str
    latency_s: float  # client wall-clock incl. retries
    attempts: int = 1
    cache_hit: bool = False
    cost_usd: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    served_model: str | None = None
    provider: str | None = None
    generation_id: str | None = None
    error: str | None = None
    tag: dict = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    def complete_json(self, system: str, user: str, schema: dict, name: str) -> dict: ...


class LockCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, record: dict) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False))
        tmp.replace(p)


def request_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _parse_json(content: str) -> dict:
    content = (content or "").strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.S)
    if fenced:
        content = fenced.group(1)
    try:
        out = json.loads(content)
    except json.JSONDecodeError as e:
        raise LLMError(f"model did not return JSON: {content[:200]!r}") from e
    if not isinstance(out, dict):
        raise LLMError("model returned non-object JSON")
    return out


def _num(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


class _BaseClient:
    endpoint = "base"

    def __init__(
        self, settings: Settings, model: str | None = None, http: httpx.Client | None = None, use_cache: bool = True
    ):
        self.settings = settings
        self.model = model or settings.model
        self.cache = LockCache(settings.cache_dir)
        self.use_cache = use_cache
        self._http = http
        self._lock = threading.Lock()
        self.records: list[CallRecord] = []
        self.calls = 0
        self.cache_hits = 0
        self.tag: dict = {}  # copied onto every record (benchmark bookkeeping)

    def _record(self, rec: CallRecord) -> None:
        rec.tag = dict(self.tag)
        with self._lock:
            self.records.append(rec)
            if rec.cache_hit:
                self.cache_hits += 1
            elif rec.error is None:
                self.calls += 1

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
            "X-Title": "schema-reconciler",
        }

    def _post(self, url: str, payload: dict) -> tuple[dict, int]:
        http = self._http or httpx.Client(timeout=180)
        try:
            delay = 2.0
            for attempt in range(1, 6):
                try:
                    r = http.post(url, json=payload, headers=self._headers())
                except httpx.TransportError as e:
                    if attempt < 5:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    raise LLMError(f"network error: {e}") from e
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(delay)
                    delay *= 2
                    continue
                if r.status_code >= 400:
                    raise LLMError(f"OpenRouter HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                if isinstance(data, dict) and "error" in data and data["error"]:
                    raise LLMError(f"OpenRouter error: {data['error']}")
                return data, attempt
            raise LLMError("OpenRouter: retries exhausted")
        finally:
            if self._http is None:
                http.close()

    def _cached(self, payload: dict) -> tuple[str, dict | None]:
        key = request_key(payload)
        if not self.use_cache:
            return key, None
        return key, self.cache.get(key)

    def _require_network(self, key: str) -> None:
        if self.settings.offline:
            raise LLMError(f"offline mode: no locked answer for request {key[:12]}")
        if not self.settings.api_key:
            raise LLMError("OPENROUTER_API_KEY is not set")


class OpenRouterClient(_BaseClient):
    """Chat-completions LLM, pinned for determinism."""

    endpoint = "chat"
    send_seed = True  # set False for models whose providers reject `seed`
    supported_params: set[str] | None = None  # from model metadata; None = assume all supported

    def _ok(self, param: str) -> bool:
        return self.supported_params is None or param in self.supported_params

    def pinned_params(self) -> dict:
        """Sampling controls actually sent: only those the model's providers accept."""
        out: dict[str, Any] = {}
        if self._ok("temperature"):
            out["temperature"] = 0
        if self._ok("top_p"):
            out["top_p"] = 1
        if self.send_seed and self._ok("seed"):
            out["seed"] = self.settings.seed
        if self.settings.reasoning_effort and self._ok("reasoning"):
            out["reasoning"] = {"effort": self.settings.reasoning_effort}
        return out

    def build_payload(self, system: str, user: str, schema: dict, name: str) -> dict:
        provider: dict[str, Any] = {"require_parameters": True}
        if self.settings.provider_order:
            provider["order"] = self.settings.provider_order
            provider["allow_fallbacks"] = False
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **self.pinned_params(),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            },
            "provider": provider,
        }

    def complete_json(self, system: str, user: str, schema: dict, name: str) -> dict:
        payload = self.build_payload(system, user, schema, name)
        key, cached = self._cached(payload)
        if cached is not None:
            self._record(CallRecord("chat", self.model, 0.0, cache_hit=True))
            return cached["response"]
        self._require_network(key)
        t0 = time.perf_counter()
        try:
            data, attempts = self._post(f"{self.settings.base_url}/chat/completions", payload)
            content = data["choices"][0]["message"]["content"]
            parsed = _parse_json(content)
        except (LLMError, KeyError, IndexError, TypeError) as e:
            err = e if isinstance(e, LLMError) else LLMError(f"unexpected response shape: {e}")
            self._record(CallRecord("chat", self.model, time.perf_counter() - t0, error=str(err)[:300]))
            raise err from None
        dt = time.perf_counter() - t0
        usage = data.get("usage") or {}
        self._record(
            CallRecord(
                "chat",
                self.model,
                dt,
                attempts=attempts,
                cost_usd=_num(usage.get("cost")),
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                served_model=data.get("model"),
                provider=data.get("provider"),
                generation_id=data.get("id"),
            )
        )
        self.cache.put(
            key,
            {
                "key": key,
                "request": payload,
                "response": parsed,
                "served_by": {"model": data.get("model"), "provider": data.get("provider"), "id": data.get("id")},
            },
        )
        return parsed


class DecisionsClient(_BaseClient):
    """OpenRouter Decisions API (typed-choice models such as typesafe/jev-1.13)."""

    endpoint = "decisions"

    @property
    def decisions_url(self) -> str:
        root = self.settings.base_url.rsplit("/v1", 1)[0]
        return f"{root}/alpha/decisions"

    def build_payload(self, state: Any, questions: dict) -> dict:
        payload: dict[str, Any] = {"model": self.model, "state": state, "questions": questions}
        if self.settings.provider_order:
            payload["provider"] = {"order": self.settings.provider_order}
        return payload

    def decide(self, state: Any, questions: dict) -> dict:
        """Returns the raw `answers` object, keyed by question id."""
        payload = self.build_payload(state, questions)
        key, cached = self._cached(payload)
        if cached is not None:
            self._record(CallRecord("decisions", self.model, 0.0, cache_hit=True))
            return cached["response"]
        self._require_network(key)
        t0 = time.perf_counter()
        try:
            data, attempts = self._post(self.decisions_url, payload)
            answers = data["answers"]
            if not isinstance(answers, dict):
                raise LLMError("decisions response has no answers object")
        except (LLMError, KeyError, TypeError) as e:
            err = e if isinstance(e, LLMError) else LLMError(f"unexpected response shape: {e}")
            self._record(CallRecord("decisions", self.model, time.perf_counter() - t0, error=str(err)[:300]))
            raise err from None
        dt = time.perf_counter() - t0
        usage = data.get("usage") or {}
        self._record(
            CallRecord(
                "decisions",
                self.model,
                dt,
                attempts=attempts,
                cost_usd=_num(usage.get("cost")),
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                served_model=data.get("model"),
                provider=data.get("provider"),
                generation_id=data.get("id"),
            )
        )
        self.cache.put(
            key,
            {
                "key": key,
                "request": payload,
                "response": answers,
                "served_by": {"model": data.get("model"), "provider": data.get("provider"), "id": data.get("id")},
            },
        )
        return answers


def is_decisions_model(model: str) -> bool:
    return model.split("/")[-1].startswith("jev") or "/jev" in model
