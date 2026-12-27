"""One small LLM interface with two backends, a disk cache, a budget guard and a call log.

Both backends speak the Anthropic Messages API through the ``anthropic`` SDK:

* ``ollama``: a local model through Ollama's Anthropic-compatible endpoint. Free, the
  default for development.
* ``anthropic``: the Claude API (Haiku 5.5 for real runs, Sonnet 5.5 for the one
  comparison). Refused unless ``CERBERUS_ALLOW_API=1`` is set, so nothing reaches the
  API by accident. The key comes from the environment only and is never logged.

Every call goes through ``LLMGateway``: a cache lookup keyed by the whole request, a
budget check before any paid call, and one row in the DuckDB ``llm_calls`` table.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import anthropic
import duckdb
from pydantic import BaseModel, ConfigDict

from cerberus.config import LLMConfig, Price
from cerberus.db import ensure_table
from cerberus.schema import insert_sql

ALLOW_API_ENV = "CERBERUS_ALLOW_API"
CACHE_WRITE_FACTOR = 1.25  # 5-minute cache writes cost 1.25x base input
CACHE_READ_FACTOR = 0.10  # cache reads cost 0.1x base input
CHARS_PER_TOKEN_ESTIMATE = 3  # conservative: overestimates tokens for the budget check
CONTEXT_GUARD = 0.95  # a local prompt using this share of the context is treated as cut


class LLMError(RuntimeError):
    """The LLM call failed (connection, HTTP error, timeout, or a truncated local prompt)."""


class LLMAuthError(RuntimeError):
    """The API rejected the credentials (401) or the permission (403).

    Deliberately not an LLMError: the agent loop turns LLMError into a per-case
    ``error`` status and moves on, but a bad key fails every case the same way, so this
    stops the whole run instead.
    """


class BudgetExceeded(RuntimeError):
    """The next call could push this run's spend over the configured cap."""


class ApiNotAllowed(RuntimeError):
    """The Anthropic backend was requested without CERBERUS_ALLOW_API=1."""


@dataclass
class LLMRequest:
    system: str
    messages: list[dict]
    tools: list[dict]
    max_tokens: int

    def payload(self) -> dict:
        return {
            "system": self.system,
            "messages": self.messages,
            "tools": self.tools,
            "max_tokens": self.max_tokens,
        }


@dataclass
class LLMResponse:
    content: list[dict]  # content blocks as plain dicts, ready to send back as history
    stop_reason: str | None
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_hit: bool = False

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d.pop("cache_hit")
        return d


class Backend(Protocol):
    name: str
    model: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


class MessagesBackend:
    """A backend over the Anthropic Messages API (Claude API or Ollama's compatible endpoint)."""

    def __init__(self, name: str, model: str, client: anthropic.Anthropic, extra: dict):
        self.name, self.model, self.client, self.extra = name, model, client, extra

    def complete(self, request: LLMRequest) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=request.max_tokens,
            # Breakpoint 1: tools + the fixed system prompt, shared by every incident.
            # Breakpoint 2 (top-level, automatic): the conversation so far, per turn.
            system=[
                {"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}
            ],
            messages=request.messages,
            tools=[{**t, "strict": True} for t in request.tools],
            cache_control={"type": "ephemeral"},
            **self.extra,
        )
        u = resp.usage
        return LLMResponse(
            content=[b.model_dump(mode="json", exclude_none=True) for b in resp.content],
            stop_reason=resp.stop_reason,
            model=resp.model or self.model,
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
        )


class CacheOnlyBackend:
    """For dry runs: answers nothing, so with the gateway's disk cache in front only cached
    calls succeed and every other call fails as an LLMError ("cache miss"). It records the
    size of each request it refused, for cost estimates."""

    name = "anthropic"

    def __init__(self, model: str) -> None:
        self.model = model
        self.misses = 0
        self.missed_chars: list[tuple[int, int]] = []  # (request chars, max_tokens)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.misses += 1
        self.missed_chars.append(
            (len(json.dumps(request.payload(), default=str)), request.max_tokens)
        )
        raise LLMError("cache miss: needs a live call")


def make_backend(cfg: LLMConfig, env: Mapping[str, str]) -> Backend:
    if cfg.backend == "ollama":
        client = anthropic.Anthropic(
            base_url=cfg.ollama_url, api_key="ollama", timeout=cfg.timeout_s, max_retries=0
        )
        return MessagesBackend("ollama", cfg.model, client, {})
    if env.get(ALLOW_API_ENV) != "1":
        raise ApiNotAllowed(
            f"the anthropic backend is off until {ALLOW_API_ENV}=1 is set (no API calls yet)"
        )
    if cfg.model not in cfg.prices:
        raise ValueError(f"no price configured for {cfg.model!r}: the budget guard needs one")
    client = anthropic.Anthropic(timeout=cfg.timeout_s)  # key from the environment
    return MessagesBackend(
        "anthropic", cfg.model, client, {"output_config": {"effort": cfg.effort}}
    )


def price_for(cfg: LLMConfig, backend: Backend) -> Price | None:
    """Per-token prices for paid backends; None means the backend is free (local)."""
    return cfg.prices[backend.model] if backend.name == "anthropic" else None


def call_cost(resp: LLMResponse, price: Price | None) -> float:
    if price is None or resp.cache_hit:
        return 0.0
    usd = (
        resp.input_tokens * price.input
        + resp.cache_write_tokens * price.input * CACHE_WRITE_FACTOR
        + resp.cache_read_tokens * price.input * CACHE_READ_FACTOR
        + resp.output_tokens * price.output
    )
    return usd / 1_000_000


def estimate_prompt_tokens(request: LLMRequest) -> float:
    return len(json.dumps(request.payload(), default=str)) / CHARS_PER_TOKEN_ESTIMATE


def estimate_cost(request: LLMRequest, price: Price | None, scale: float = 1.0) -> float:
    """Worst-case cost of one call: every prompt token uncached, all max_tokens used.

    ``scale`` corrects the character-based token estimate upward once real calls show
    that the tokenizer counts more tokens than the estimate.
    """
    if price is None:
        return 0.0
    tokens_in = estimate_prompt_tokens(request) * max(1.0, scale)
    return (tokens_in * price.input + request.max_tokens * price.output) / 1_000_000


class LLMCall(BaseModel):
    """One row of the ``llm_calls`` table."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    run_id: str
    incident_id: str
    turn: int
    backend: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    estimated_usd: float
    latency_s: float
    cache_hit: bool
    stop_reason: str | None
    error: str | None
    created_at: datetime


@dataclass
class LLMGateway:
    """Cache, budget guard and call log around one backend, for one run."""

    backend: Backend
    price: Price | None
    budget_usd: float
    run_id: str
    prompt_version: str
    cache_dir: Path | None = None
    con: duckdb.DuckDBPyConnection | None = None
    context_tokens: int | None = None  # local backends: the model's context length
    spent_usd: float = 0.0
    token_scale: float = 1.0  # largest actual/estimated prompt-token ratio seen this run
    n_calls: int = 0
    calls: list[LLMCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.con is not None:
            ensure_table(self.con, LLMCall, "llm_calls", "call_id")

    def cache_key(self, request: LLMRequest) -> str:
        blob = json.dumps(
            {
                "backend": self.backend.name,
                "model": self.backend.model,
                "prompt_version": self.prompt_version,
                **request.payload(),
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cached(self, key: str) -> LLMResponse | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / key[:2] / f"{key}.json"
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as f:
            return LLMResponse(**json.load(f), cache_hit=True)

    def _store(self, key: str, resp: LLMResponse) -> None:
        if self.cache_dir is None:
            return
        path = self.cache_dir / key[:2] / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(resp.to_json()), encoding="utf-8")
        tmp.replace(path)

    def _log(self, incident_id: str, turn: int, **kw) -> LLMCall:
        self.n_calls += 1
        row = LLMCall(
            call_id=f"{self.run_id}:{self.n_calls:06d}",
            run_id=self.run_id,
            incident_id=incident_id,
            turn=turn,
            backend=self.backend.name,
            model=self.backend.model,
            prompt_version=self.prompt_version,
            created_at=datetime.now(UTC).replace(tzinfo=None),
            **{
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "cost_usd": 0.0,
                "estimated_usd": 0.0,
                "latency_s": 0.0,
                "cache_hit": False,
                "stop_reason": None,
                "error": None,
                **kw,
            },
        )
        self.calls.append(row)
        if self.con is not None:
            self.con.execute(
                insert_sql(LLMCall, "llm_calls"), [getattr(row, c) for c in LLMCall.model_fields]
            )
        return row

    def complete(self, request: LLMRequest, incident_id: str, turn: int) -> LLMResponse:
        key = self.cache_key(request)
        cached = self._cached(key)
        if cached is not None:
            self._log(
                incident_id,
                turn,
                input_tokens=cached.input_tokens,
                output_tokens=cached.output_tokens,
                cache_read_tokens=cached.cache_read_tokens,
                cache_write_tokens=cached.cache_write_tokens,
                cache_hit=True,
                stop_reason=cached.stop_reason,
            )
            return cached

        estimate = estimate_cost(request, self.price, self.token_scale)
        if self.spent_usd + estimate > self.budget_usd:
            self._log(incident_id, turn, estimated_usd=estimate, error="budget_stop")
            raise BudgetExceeded(
                f"spent ${self.spent_usd:.4f}; the next call could cost up to ${estimate:.4f}, "
                f"over the ${self.budget_usd:.2f} cap"
            )

        t0 = time.monotonic()
        try:
            resp = self.backend.complete(request)
        except anthropic.APIError as e:  # connection, timeout and HTTP status errors
            msg = f"{type(e).__name__}: {getattr(e, 'message', str(e))}"[:300]
            self._log(
                incident_id,
                turn,
                estimated_usd=estimate,
                error=msg,
                latency_s=time.monotonic() - t0,
            )
            if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
                raise LLMAuthError(msg) from e
            raise LLMError(msg) from e
        latency = time.monotonic() - t0
        self.token_scale = max(
            self.token_scale, resp.prompt_tokens / max(1.0, estimate_prompt_tokens(request))
        )
        cost = call_cost(resp, self.price)
        self.spent_usd += cost

        error = None
        if self.context_tokens and resp.prompt_tokens >= CONTEXT_GUARD * self.context_tokens:
            error = f"context_overflow: prompt {resp.prompt_tokens} of {self.context_tokens}"
        self._log(
            incident_id,
            turn,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cache_read_tokens=resp.cache_read_tokens,
            cache_write_tokens=resp.cache_write_tokens,
            cost_usd=cost,
            estimated_usd=estimate,
            latency_s=latency,
            stop_reason=resp.stop_reason,
            error=error,
        )
        if error:
            raise LLMError(error)
        self._store(key, resp)
        return resp
