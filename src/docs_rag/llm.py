"""One function, three providers: local vLLM, OpenAI, Anthropic. Every call is logged.

vLLM speaks the OpenAI API, so it uses the `openai` SDK with a different base_url.
Each call (also a failed one) appends one JSON line to logs/llm_calls_v2.jsonl.
Failures the callers must tell apart are raised as LLMError(kind).
"""

import contextvars
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic
import openai

from docs_rag.config import ROOT, settings

# USD per 1M tokens (input, output). Haiku 5.5 prices apply to prompts up to 100K tokens
# (higher above; not used by the current runs). Local vLLM costs nothing per call.
PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
# USD per 1M cached input tokens read. A cache write costs 1.25x the input price.
CACHE_READ_PRICES = {"claude-haiku-5-5": 0.01, "claude-sonnet-5-5": 0.10, "claude-opus-5-5": 0.20}
# RAG_CALL_LOG overrides the path (AWS Lambda can only write under /tmp).
LOG = Path(os.environ.get("RAG_CALL_LOG") or ROOT / "logs" / "llm_calls_v2.jsonl")
_LOG_LOCK = threading.Lock()  # runs call chat() from several threads

# Set by callers (run, qid, step) so each log line says which question and stage it was for.
call_context: contextvars.ContextVar[dict] = contextvars.ContextVar("call_context", default=None)


def set_context(**kw) -> None:
    # Copy then set: never mutate a dict that another thread's context may share.
    call_context.set({**(call_context.get() or {}), **kw})


class LLMError(Exception):
    """kind: bad_request, refusal, cut_off, invalid_json, rate_limit, api_error, connection."""

    def __init__(
        self,
        kind: str,
        message: str = "",
        request_id: str = "",
        info: dict | None = None,
        status: int | None = None,
    ):
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind
        self.request_id = request_id
        self.status = status  # HTTP status, when there was one
        self.info = info or {}  # real usage, when the API answered but the answer was unusable
        self.usd = 0.0  # set by chat(): cost of this failed call
        self.seconds = 0.0  # set by chat(): time of this failed call
        self.retry_after = None  # seconds the server asked us to wait, if any


@dataclass
class Reply:
    data: dict  # the parsed JSON answer
    input_tokens: int
    output_tokens: int
    seconds: float
    cost_usd: float
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    model_answered: str = ""
    stop_reason: str = ""
    error: str | None = None
    request_id: str = ""


def price_usd(model, in_tokens, out_tokens, cache_read=0, cache_write=0, batch=False) -> float:
    if model not in PRICES:
        return 0.0
    pin, pout = PRICES[model]
    read = CACHE_READ_PRICES.get(model, pin)
    total = (
        in_tokens * pin + out_tokens * pout + cache_read * read + cache_write * pin * 1.25
    ) / 1e6
    return total / 2 if batch else total  # the batch API is half price


def build_anthropic_request(system, user, schema, model, effort, max_tokens) -> dict:
    # No temperature, tools, tool_choice, thinking or fallbacks: the 5.5 models reject them.
    return {
        "model": model,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,  # thinking tokens count toward this limit
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    }


def parse_anthropic_message(msg) -> tuple[dict, dict]:
    """Works for a live reply and for a batch result's message (same shape)."""
    u = msg.usage
    info = {
        "in": u.input_tokens,
        "out": u.output_tokens,
        "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
        "model_answered": msg.model,
        "stop_reason": msg.stop_reason,
        "request_id": getattr(msg, "_request_id", None) or "",
    }
    rid = info["request_id"]
    # Check the stop reason before reading content: a refusal or cut-off has no usable answer.
    if msg.stop_reason == "refusal":
        raise LLMError("refusal", request_id=rid, info=info)
    if msg.stop_reason == "max_tokens":
        raise LLMError("cut_off", "output limit reached (thinking counts too)", rid, info)
    text = next((b.text for b in msg.content if b.type == "text"), None)
    if text is None:
        raise LLMError("invalid_json", "no text block", rid, info)
    try:
        return json.loads(text), info
    except json.JSONDecodeError as e:
        raise LLMError("invalid_json", str(e), rid, info) from e


_client = None  # one shared client: reuses connections, so timed runs pay no per-call TLS setup
_client_lock = threading.Lock()


def _get_client():
    global _client
    with _client_lock:
        if _client is None:  # lazy: a missing key only fails when this path is used
            _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the shell
        return _client


_FATAL_WORDS = ("credit balance", "billing", "spend limit", "usage limit")
_FATAL_HELP = {
    "auth": "the API key was rejected: check ANTHROPIC_API_KEY in this shell",
    "permission": "the key may not use this model: check the key's workspace and permissions",
    "not_found": "model not found: check the model id (exact, no date suffix)",
    "billing": "credits or spend limit: check the credit balance and limits in the Console",
}


class LLMFatal(Exception):
    """The run cannot continue (key, credits, model id). Callers must not catch it."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"fatal {kind}: {_FATAL_HELP[kind]}. API said: {detail}")
        self.kind = kind
        self.usd = 0.0
        self.seconds = 0.0


def _rid(e) -> str:
    return getattr(e, "request_id", None) or ""


def _is_billing(e) -> bool:
    """Billing failures are fatal whatever their wording: status, error type, then words."""
    body = e.body if isinstance(e.body, dict) else {}
    inner = body.get("error")
    types = [getattr(e, "type", None), body.get("type")]
    if isinstance(inner, dict):
        types.append(inner.get("type"))
    return (
        e.status_code == 402
        or "billing_error" in types
        or any(w in str(e).lower() for w in _FATAL_WORDS)
    )


def _retry_after(e) -> float | None:
    resp = getattr(e, "response", None)
    try:
        return float(resp.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None


def _call_anthropic(system, user, schema, model, effort, max_tokens):
    # Retries are done by chat() so every billed attempt is logged: the client never retries.
    client = _get_client().with_options(timeout=settings.llm_timeout_s, max_retries=0)
    kwargs = build_anthropic_request(system, user, schema, model, effort, max_tokens)
    try:
        msg = client.messages.create(**kwargs)
    # Most specific first: all of these are APIStatusError or APIError subclasses.
    except (
        anthropic.AuthenticationError,
        anthropic.PermissionDeniedError,
        anthropic.NotFoundError,
    ) as e:
        kind = {401: "auth", 403: "permission"}.get(e.status_code, "not_found")
        raise LLMFatal(kind, str(e)) from e
    except anthropic.APIStatusError as e:
        if _is_billing(e):
            raise LLMFatal("billing", str(e)) from e
        kind = {400: "bad_request", 429: "rate_limit"}.get(e.status_code, "api_error")
        err = LLMError(kind, str(e), _rid(e), status=e.status_code)
        err.retry_after = _retry_after(e)
        raise err from e
    except anthropic.APIConnectionError as e:  # includes timeouts
        raise LLMError("connection", str(e)) from e
    return parse_anthropic_message(msg)


def _retryable(e: LLMError) -> bool:
    if e.kind in ("rate_limit", "connection"):
        return True
    return e.kind == "api_error" and (e.status in (408, 409) or (e.status or 0) >= 500)


def _wait_seconds(e: LLMError, attempt: int) -> float:
    ra = getattr(e, "retry_after", None)
    return ra if ra is not None and ra <= 60 else (2.0, 8.0)[min(attempt - 1, 1)]


def _call_openai_style(system, user, schema, provider, model, max_tokens):
    client = (
        openai.OpenAI(base_url=settings.vllm_base_url, api_key="local")
        if provider == "vllm"
        else openai.OpenAI()  # reads OPENAI_API_KEY from the shell
    )
    try:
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
    except openai.BadRequestError as e:
        raise LLMError("bad_request", str(e)) from e
    try:
        data = json.loads(r.choices[0].message.content)
    except json.JSONDecodeError as e:
        raise LLMError("invalid_json", str(e)) from e
    info = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
    return data, info


def log_call(row: dict) -> None:
    """Append one line to the call log, adding ts and run/qid/step from the context."""
    ctx = call_context.get() or {}
    row = {
        "ts": time.time(),
        "run": ctx.get("run"),
        "qid": ctx.get("qid"),
        "step": ctx.get("step", "other"),
        **row,
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK, LOG.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _one_attempt(provider, model, effort, attempt, args):
    """One request; always writes its own log line. Returns (data, info, usd) or raises."""
    system, user, schema, max_tokens = args
    t = time.time()
    info: dict = {}
    error = None
    err = None
    try:
        if provider == "anthropic":
            data, info = _call_anthropic(system, user, schema, model, effort, max_tokens)
        else:
            data, info = _call_openai_style(system, user, schema, provider, model, max_tokens)
    except LLMError as e:
        err, error, info = e, e.kind, e.info or {"request_id": e.request_id}
        raise
    except LLMFatal as e:
        err, error = e, f"fatal:{e.kind}"
        raise
    except Exception as e:  # unexpected: still logged, then propagates as before
        error = type(e).__name__
        raise
    finally:
        secs = time.time() - t
        usd = price_usd(
            model,
            info.get("in", 0),
            info.get("out", 0),
            info.get("cache_read", 0),
            info.get("cache_write", 0),
        )
        if err is not None:
            err.usd, err.seconds = usd, secs
        log_call(
            {
                "provider": provider,
                "model": model,
                "model_answered": info.get("model_answered"),
                "effort": effort,
                "attempt": attempt,
                "in": info.get("in", 0),
                "out": info.get("out", 0),
                "cache_read": info.get("cache_read", 0),
                "cache_write": info.get("cache_write", 0),
                "s": round(secs, 2),
                "usd": round(usd, 6),
                "stop_reason": info.get("stop_reason"),
                "error": error,
                "request_id": info.get("request_id") or None,
            }
        )
    return data, info, usd, secs


def chat(
    system: str,
    user: str,
    schema: dict,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int = 1024,
    *,
    effort: str | None = None,
    timed: bool = False,
) -> Reply:
    provider = provider or settings.llm_provider
    model = model or settings.llm_model
    if provider not in ("vllm", "openai", "anthropic"):
        raise ValueError(provider)
    effort = (effort or settings.llm_effort) if provider == "anthropic" else None
    # Only the Anthropic path retries, and never in timed runs (waits would distort timings).
    attempts = 1 + (0 if timed or provider != "anthropic" else settings.llm_retries)
    total_usd = total_s = 0.0
    for attempt in range(1, attempts + 1):
        try:
            data, info, usd, secs = _one_attempt(
                provider, model, effort, attempt, (system, user, schema, max_tokens)
            )
        except (LLMError, LLMFatal) as e:
            total_usd += e.usd
            total_s += e.seconds
            e.usd, e.seconds = total_usd, total_s  # totals over all attempts of this call
            if isinstance(e, LLMFatal) or attempt == attempts or not _retryable(e):
                raise
            time.sleep(_wait_seconds(e, attempt))
            total_s += _wait_seconds(e, attempt)
            continue
        total_usd += usd
        total_s += secs
        return Reply(
            data,
            info["in"],
            info["out"],
            total_s,
            total_usd,
            info.get("cache_read", 0),
            info.get("cache_write", 0),
            info.get("model_answered", ""),
            info.get("stop_reason", ""),
            None,
            info.get("request_id", ""),
        )
