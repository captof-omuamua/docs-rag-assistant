"""One function, three providers: local vLLM, OpenAI, Anthropic. Every call is logged.

vLLM speaks the OpenAI API, so it uses the `openai` SDK with a different base_url.
Each call appends one JSON line (tokens, latency, cost) to logs/llm_calls.jsonl.
"""

import json
import time
from dataclasses import dataclass

from docs_rag.config import ROOT, settings

# USD per 1M tokens (input, output). Local vLLM costs nothing per call.
PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    # Add the Anthropic model used for the comparison run, with its current list price.
}
LOG = ROOT / "logs" / "llm_calls.jsonl"


@dataclass
class Reply:
    data: dict  # the parsed JSON answer
    input_tokens: int
    output_tokens: int
    seconds: float
    cost_usd: float


def chat(
    system: str,
    user: str,
    schema: dict,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int = 1024,
) -> Reply:
    provider = provider or settings.llm_provider
    model = model or settings.llm_model
    t = time.time()
    if provider in ("vllm", "openai"):
        from openai import OpenAI

        client = (
            OpenAI(base_url=settings.vllm_base_url, api_key="local")
            if provider == "vllm"
            else OpenAI()  # reads OPENAI_API_KEY from the shell
        )
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True},
            },
        )
        data = json.loads(r.choices[0].message.content)
        tin, tout = r.usage.prompt_tokens, r.usage.completion_tokens
    elif provider == "anthropic":
        from anthropic import Anthropic

        # Forcing a single tool call is the simplest way to get schema-shaped JSON back.
        r = Anthropic().messages.create(  # reads ANTHROPIC_API_KEY from the shell
            model=model,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=0,
            tools=[{"name": "answer", "description": "Return the answer", "input_schema": schema}],
            tool_choice={"type": "tool", "name": "answer"},
        )
        data = next(b.input for b in r.content if b.type == "tool_use")
        tin, tout = r.usage.input_tokens, r.usage.output_tokens
    else:
        raise ValueError(provider)

    secs = time.time() - t
    pin, pout = PRICES.get(model, (0.0, 0.0))
    cost = (tin * pin + tout * pout) / 1e6
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(
            json.dumps(
                {
                    "ts": time.time(),
                    "provider": provider,
                    "model": model,
                    "in": tin,
                    "out": tout,
                    "s": round(secs, 2),
                    "usd": round(cost, 6),
                }
            )
            + "\n"
        )
    return Reply(data, tin, tout, secs, cost)
