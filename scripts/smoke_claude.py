"""One tiny call per Claude model, to check the API path works before a real run.

Usage: python scripts/smoke_claude.py [--models claude-haiku-5-5 ...] [--limits]
--limits adds one more minimal call per model and prints this key's rate limits for it.
Exit codes: 0 all ok, 1 a call failed, 2 no ANTHROPIC_API_KEY in the environment,
7 the key, the credits or a model id stopped a call (a real run would stop too).
"""

import argparse
import os
import sys
import time

import anthropic

from docs_rag.llm import LLMError, LLMFatal, chat, log_call, price_usd

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}
SYSTEM = "You write short search queries. Reply as JSON."
USER = "Write two search queries for: what colour was the fictional Zorblax Corp's 2019 logo?"


def limits(model: str) -> str:
    """One minimal call; returns this key's per-minute rate limits, read from the reply headers."""
    client = anthropic.Anthropic(max_retries=0, timeout=60.0)  # reads ANTHROPIC_API_KEY itself
    t = time.time()
    raw = client.messages.with_raw_response.create(
        model=model, max_tokens=64, messages=[{"role": "user", "content": "Reply with: ok"}]
    )
    msg = raw.parse()
    usd = price_usd(model, msg.usage.input_tokens, msg.usage.output_tokens)
    log_call(  # every paid call goes in the call log, this one too
        {
            "step": "limits",
            "provider": "anthropic",
            "model": model,
            "model_answered": msg.model,
            "effort": None,
            "attempt": 1,
            "in": msg.usage.input_tokens,
            "out": msg.usage.output_tokens,
            "cache_read": 0,
            "cache_write": 0,
            "s": round(time.time() - t, 2),
            "usd": round(usd, 6),
            "stop_reason": msg.stop_reason,
            "error": None,
            "request_id": getattr(msg, "_request_id", None),
        }
    )
    found = {}  # only the rate-limit headers are read; nothing else from the reply is printed
    for name, value in raw.headers.items():
        name = name.lower()
        if name.startswith("anthropic-ratelimit-") and name.endswith("-limit"):
            found[name[len("anthropic-ratelimit-") : -len("-limit")]] = value
    return ", ".join(f"{k}={v}" for k, v in sorted(found.items())) or "no rate-limit headers"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, help="which models to call")
    ap.add_argument("--limits", action="store_true", help="also print the key's rate limits")
    args = ap.parse_args(argv)
    if not os.environ.get("ANTHROPIC_API_KEY"):  # only checked for presence, never printed
        print("ANTHROPIC_API_KEY is not set in this shell; no call made.")
        return 2
    failed = stopped = False
    for model in args.models:
        try:
            r = chat(
                SYSTEM,
                USER,
                SCHEMA,
                provider="anthropic",
                model=model,
                max_tokens=2000,
                effort="medium",
            )
            print(
                f"{model}: answered_by={r.model_answered} stop={r.stop_reason} "
                f"in={r.input_tokens} out={r.output_tokens} usd={r.cost_usd:.6f} s={r.seconds:.2f}"
            )
        except LLMError as e:
            failed = True
            print(f"{model}: FAILED kind={e.kind} message={e}")
        except LLMFatal as e:  # key, credits or model id: a real run would stop here
            stopped = True
            print(f"{model}: STOPPED kind={e.kind} message={e}")
        if args.limits:
            try:
                print(f"{model}: limits per minute: {limits(model)}")
            except Exception as e:  # the readout is an extra: say what happened, keep going
                print(f"{model}: limits not read ({type(e).__name__}: {str(e)[:200]})")
    return 7 if stopped else 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
