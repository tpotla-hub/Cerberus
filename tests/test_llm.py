import anthropic
import duckdb
import httpx2
import pytest

from cerberus.agent.llm import (
    ApiNotAllowed,
    BudgetExceeded,
    LLMAuthError,
    LLMError,
    LLMRequest,
    LLMResponse,
    call_cost,
    estimate_cost,
    make_backend,
)
from cerberus.config import Price, load_settings
from tests.fake_llm import FakeBackend, gateway, text

HAIKU = Price(input=0.10, output=0.50)
REQ = LLMRequest("system", [{"role": "user", "content": "hi"}], [], max_tokens=1000)


def test_cost_counts_cache_tokens_and_cache_hits_are_free():
    r = LLMResponse(
        [],
        "end_turn",
        "m",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    assert call_cost(r, HAIKU) == pytest.approx(0.10 + 0.50 + 0.01 + 0.125)
    r.cache_hit = True
    assert call_cost(r, HAIKU) == 0.0
    assert call_cost(LLMResponse([], None, "m", input_tokens=5), None) == 0.0


def test_estimate_is_worst_case():
    est = estimate_cost(REQ, HAIKU)
    assert est >= 1000 * 0.50 / 1e6  # all max_tokens counted as output
    assert estimate_cost(REQ, None) == 0.0


def test_budget_guard_stops_before_the_call():
    backend = FakeBackend([[text("x")]])
    llm = gateway(backend, price=HAIKU, budget_usd=0.0001)
    with pytest.raises(BudgetExceeded):
        llm.complete(REQ, "inc", 1)
    assert backend.requests == []  # never sent
    assert llm.calls[-1].error == "budget_stop"


def test_budget_accumulates_actual_spend():
    backend = FakeBackend(
        [LLMResponse([text("x")], "end_turn", "m", input_tokens=10_000, output_tokens=1_000)]
    )
    llm = gateway(backend, price=HAIKU, budget_usd=0.01)
    llm.complete(REQ, "inc", 1)
    assert llm.spent_usd == pytest.approx((10_000 * 0.10 + 1_000 * 0.50) / 1e6)
    with pytest.raises(BudgetExceeded):
        for i in range(100):
            llm.complete(LLMRequest("s", [{"role": "user", "content": str(i)}], [], 1000), "i", 1)
    assert llm.spent_usd <= 0.01


def test_cache_replays_without_calling_the_backend(tmp_path):
    backend = FakeBackend([[text("first")], [text("second")]])
    llm = gateway(backend, price=HAIKU, cache_dir=tmp_path)
    a = llm.complete(REQ, "inc", 1)
    b = llm.complete(REQ, "inc", 1)
    assert len(backend.requests) == 1
    assert b.content == a.content and b.cache_hit and not a.cache_hit
    assert llm.calls[1].cache_hit and llm.calls[1].cost_usd == 0.0
    other = gateway(FakeBackend([[text("x")]]), cache_dir=tmp_path, prompt_version="v2")
    assert not other.complete(REQ, "inc", 1).cache_hit  # prompt version is in the key


def test_calls_are_logged_to_duckdb():
    con = duckdb.connect()
    llm = gateway(FakeBackend([[text("x")]]), con=con)
    llm.complete(REQ, "inc-1", 1)
    rows = con.execute(
        "SELECT incident_id, turn, input_tokens, output_tokens FROM llm_calls"
    ).fetchall()
    assert rows == [("inc-1", 1, 1000, 100)]


def test_backend_errors_become_llm_errors_and_are_logged():
    req = httpx2.Request("POST", "http://localhost:11434/v1/messages")
    backend = FakeBackend([anthropic.APIConnectionError(request=req)])
    llm = gateway(backend)
    with pytest.raises(LLMError):
        llm.complete(REQ, "inc", 1)
    assert llm.calls[-1].error.startswith("APIConnectionError")


def test_local_context_overflow_is_an_error_not_a_result():
    big = LLMResponse([text("x")], "end_turn", "m", input_tokens=15_900)
    llm = gateway(FakeBackend([big]), context_tokens=16_384)
    with pytest.raises(LLMError, match="context_overflow"):
        llm.complete(REQ, "inc", 1)


def test_anthropic_backend_needs_explicit_permission():
    cfg = load_settings().llm.model_copy(
        update={"backend": "anthropic", "model": "claude-haiku-5-5"}
    )
    with pytest.raises(ApiNotAllowed):
        make_backend(cfg, {})
    with pytest.raises(ApiNotAllowed):
        make_backend(cfg, {"CERBERUS_ALLOW_API": "yes"})
    unpriced = cfg.model_copy(update={"model": "claude-opus-5-5"})
    with pytest.raises(ValueError, match="no price"):
        make_backend(unpriced, {"CERBERUS_ALLOW_API": "1", "ANTHROPIC_API_KEY": "x"})


def test_ollama_backend_is_the_default_and_free():
    cfg = load_settings().llm
    backend = make_backend(cfg, {})
    assert backend.name == "ollama" and cfg.backend == "ollama"
    env = cfg.with_env({"CERBERUS_LLM_MODEL": "llama3.2:3b"})
    assert env.model == "llama3.2:3b" and env.backend == "ollama"


def test_messages_backend_caches_system_and_tools_and_sends_no_sampling_params():
    from types import SimpleNamespace

    from cerberus.agent.llm import MessagesBackend

    sent = {}

    def create(**kw):
        sent.update(kw)
        usage = SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        )
        return SimpleNamespace(content=[], stop_reason="end_turn", model="m", usage=usage)

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    backend = MessagesBackend(
        "anthropic", "claude-haiku-5-5", client, {"output_config": {"effort": "low"}}
    )
    tool = {"name": "t", "description": "d", "input_schema": {"type": "object"}}
    backend.complete(LLMRequest("fixed system", [{"role": "user", "content": "x"}], [tool], 100))
    assert sent["system"] == [
        {"type": "text", "text": "fixed system", "cache_control": {"type": "ephemeral"}}
    ]
    assert sent["cache_control"] == {"type": "ephemeral"}  # automatic, conversation prefix
    assert sent["tools"] == [{**tool, "strict": True}]
    assert sent["output_config"] == {"effort": "low"}
    assert not {"temperature", "top_p", "top_k"} & set(sent)


def _status_error(cls, code: int):
    req = httpx2.Request("POST", "https://api.example/v1/messages")
    return cls("rejected", response=httpx2.Response(code, request=req), body=None)


@pytest.mark.parametrize(
    "cls, code",
    [(anthropic.AuthenticationError, 401), (anthropic.PermissionDeniedError, 403)],
)
def test_401_and_403_stop_the_run_instead_of_failing_one_case(cls, code):
    llm = gateway(FakeBackend([_status_error(cls, code)]))
    with pytest.raises(LLMAuthError) as exc:
        llm.complete(REQ, "inc", 1)
    assert not isinstance(exc.value, LLMError)  # the agent loop must not swallow it
    assert llm.calls[-1].error.startswith(cls.__name__)


def test_other_status_errors_stay_per_case_errors():
    llm = gateway(FakeBackend([_status_error(anthropic.InternalServerError, 500)]))
    with pytest.raises(LLMError):
        llm.complete(REQ, "inc", 1)


def test_errored_calls_are_not_cached_so_a_rerun_retries_them(tmp_path):
    first = FakeBackend([_status_error(anthropic.InternalServerError, 500)])
    with pytest.raises(LLMError):
        gateway(first, cache_dir=tmp_path).complete(REQ, "inc", 1)
    second = FakeBackend([[text("ok")]])
    resp = gateway(second, cache_dir=tmp_path).complete(REQ, "inc", 1)
    assert not resp.cache_hit and len(second.requests) == 1
    third = FakeBackend([[text("never")]])
    assert gateway(third, cache_dir=tmp_path).complete(REQ, "inc", 1).cache_hit
    assert third.requests == []
