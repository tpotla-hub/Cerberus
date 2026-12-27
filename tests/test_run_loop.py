import importlib.util
from pathlib import Path

import pytest

from cerberus.agent.llm import CacheOnlyBackend, LLMError, LLMGateway, LLMRequest
from cerberus.config import load_settings
from tests.fake_llm import FakeBackend, gateway, submit

_spec = importlib.util.spec_from_file_location(
    "run_loop", Path(__file__).parents[1] / "scripts" / "run_loop.py"
)
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)

PRICE = load_settings().llm.prices["claude-haiku-5-5"]
REQ = LLMRequest("sys", [{"role": "user", "content": "hi"}], [], 100)


def test_cache_only_backend_answers_from_cache_and_never_calls_out(tmp_path):
    live = FakeBackend([[submit()]], name="anthropic", model="claude-haiku-5-5")
    gateway(live, cache_dir=tmp_path, prompt_version="triage-v2").complete(REQ, "I1", 1)
    offline = CacheOnlyBackend("claude-haiku-5-5")
    g = LLMGateway(offline, PRICE, 1e9, "plan", "triage-v2", tmp_path)
    assert g.complete(REQ, "I1", 1).cache_hit and offline.misses == 0
    other = LLMRequest("sys", [{"role": "user", "content": "new"}], [], 100)
    with pytest.raises(LLMError, match="cache miss"):
        g.complete(other, "I2", 1)
    assert offline.misses == 1 and g.spent_usd == 0.0
