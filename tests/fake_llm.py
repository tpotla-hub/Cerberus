"""A scripted fake LLM backend for agent tests (no network, no Ollama, no API)."""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable

from cerberus.agent.llm import LLMGateway, LLMRequest, LLMResponse

_ids = itertools.count(1)

Step = list[dict] | LLMResponse | Exception | Callable[[LLMRequest], LLMResponse]


def tool_use(name: str, args: dict | None = None) -> dict:
    return {"type": "tool_use", "id": f"toolu_{next(_ids)}", "name": name, "input": args or {}}


def text(t: str) -> dict:
    return {"type": "text", "text": t}


def submit(verdict="benign", confidence=0.95, techniques=(), reasoning="ok.", cited=()) -> dict:
    return tool_use(
        "submit_verdict",
        {
            "verdict": verdict,
            "confidence": confidence,
            "attack_techniques": list(techniques),
            "reasoning": reasoning,
            "cited_event_ids": list(cited),
        },
    )


class FakeBackend:
    """Plays back a script, one step per call; the last step repeats if it runs out."""

    def __init__(self, script: list[Step], name: str = "fake", model: str = "fake-model"):
        self.script, self.name, self.model = list(script), name, model
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(copy.deepcopy(request))  # as sent; the loop keeps appending
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(request)
        if isinstance(step, LLMResponse):
            return step
        stop = "tool_use" if any(b["type"] == "tool_use" for b in step) else "end_turn"
        return LLMResponse(step, stop, self.model, input_tokens=1000, output_tokens=100)


def gateway(backend: FakeBackend, **kw) -> LLMGateway:
    opts = {"price": None, "budget_usd": 1.0, "run_id": "test", "prompt_version": "test"}
    opts.update(kw)
    return LLMGateway(backend, **opts)
