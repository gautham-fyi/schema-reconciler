import json

import httpx
import pytest

from schema_reconciler.config import Settings
from schema_reconciler.llm import LLMError, OpenRouterClient


def make_client(tmp_path, handler, **kw):
    s = Settings(api_key="test-key", cache_dir=tmp_path, model="some/model", seed=7, **kw)
    return OpenRouterClient(s, http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_payload_is_pinned_and_answers_are_locked(tmp_path):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(
            200, json={"model": "some/model", "provider": "X", "choices": [{"message": {"content": '{"a": "b"}'}}]}
        )

    c = make_client(tmp_path, handler, provider_order=["ProviderA"])
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    assert c.complete_json("sys", "user", schema, "t") == {"a": "b"}
    assert c.complete_json("sys", "user", schema, "t") == {"a": "b"}
    assert len(seen) == 1 and c.cache_hits == 1
    p = seen[0]
    assert p["temperature"] == 0 and p["seed"] == 7 and p["top_p"] == 1
    assert p["response_format"]["json_schema"]["strict"] is True
    assert p["provider"] == {"require_parameters": True, "order": ["ProviderA"], "allow_fallbacks": False}


def test_offline_mode_refuses_network(tmp_path):
    c = make_client(tmp_path, lambda r: pytest.fail("network used"), offline=True)
    with pytest.raises(LLMError):
        c.complete_json("s", "u", {}, "t")
