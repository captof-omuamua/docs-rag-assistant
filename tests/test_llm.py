import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import anthropic
import httpx
import openai
import pytest

from docs_rag import llm

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
KEYS = {
    "attempt",
    "ts",
    "run",
    "qid",
    "step",
    "provider",
    "model",
    "model_answered",
    "effort",
    "in",
    "out",
    "cache_read",
    "cache_write",
    "s",
    "usd",
    "stop_reason",
    "error",
    "request_id",
}


def msg(text='{"a": "x"}', stop="end_turn", blocks=None):
    content = blocks if blocks is not None else [NS(type="text", text=text)]
    usage = NS(
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=10,
        cache_creation_input_tokens=20,
    )
    return NS(
        content=content,
        stop_reason=stop,
        usage=usage,
        model="claude-haiku-5-5",
        _request_id="req_1",
    )


class FakeClient:
    def __init__(self, result):
        self.result, self.kwargs, self.options = result, None, {}
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.kwargs = kw
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def with_options(self, **kw):
        self.options = {**self.options, **kw}
        return self


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "llm_calls_v2.jsonl"
    monkeypatch.setattr(llm, "LOG", path)
    monkeypatch.setattr(llm, "_client", None)  # each test starts with no cached client
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)  # retries must not really wait
    return path


def use(monkeypatch, result):
    client = FakeClient(result)
    monkeypatch.setattr(llm, "_client", None)
    client.created = 0

    def make():
        client.created += 1
        return client

    monkeypatch.setattr(anthropic, "Anthropic", make)
    return client


def call(**kw):
    return llm.chat("sys", "user", SCHEMA, provider="anthropic", model="claude-haiku-5-5", **kw)


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_request_shape_and_parsing(monkeypatch, log):
    c = use(monkeypatch, msg())
    r = call(max_tokens=2000, effort="low")
    k = c.kwargs
    assert k["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }
    assert k["max_tokens"] == 2000 and k["messages"] == [{"role": "user", "content": "user"}]
    for banned in ("temperature", "tools", "tool_choice", "thinking", "fallbacks"):
        assert banned not in k
    assert r.data == {"a": "x"} and r.request_id == "req_1" and r.stop_reason == "end_turn"
    assert (r.input_tokens, r.output_tokens, r.cache_read_tokens, r.cache_write_tokens) == (
        100,
        50,
        10,
        20,
    )
    assert c.options == {"timeout": llm.settings.llm_timeout_s, "max_retries": 0}


def test_default_effort_from_settings(monkeypatch, log):
    c = use(monkeypatch, msg())
    call()
    assert c.kwargs["output_config"]["effort"] == llm.settings.llm_effort


def retry_error(cls, code, headers=None):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(code, request=req, headers=headers or {})
    return cls("boom", response=resp, body=None)


class SeqClient(FakeClient):
    """Returns or raises each item of a list in turn."""

    def _create(self, **kw):
        self.kwargs = kw
        self.calls = getattr(self, "calls", 0) + 1
        item = self.result.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def use_seq(monkeypatch, items):
    c = SeqClient(items)
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: c)
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    return c, sleeps


def test_timeout_default():
    assert llm.settings.llm_timeout_s == 600.0 and llm.settings.llm_retries == 2


def test_retry_then_success_logs_every_attempt(monkeypatch, log):
    rl = retry_error(anthropic.RateLimitError, 429)
    c, sleeps = use_seq(monkeypatch, [rl, retry_error(anthropic.RateLimitError, 429), msg()])
    r = call()
    assert r.data == {"a": "x"} and c.calls == 3 and sleeps == [2.0, 8.0]
    rows = lines(log)
    assert [x["attempt"] for x in rows] == [1, 2, 3]
    assert [x["error"] for x in rows] == ["rate_limit", "rate_limit", None]
    assert c.options["max_retries"] == 0  # the SDK itself never retries


def test_retry_after_header_used(monkeypatch, log):
    e = retry_error(anthropic.RateLimitError, 429, {"retry-after": "5"})
    _, sleeps = use_seq(monkeypatch, [e, msg()])
    call()
    assert sleeps == [5.0]


def test_retries_exhausted_totals(monkeypatch, log):
    items = [retry_error(anthropic.InternalServerError, 503) for _ in range(3)]
    c, _ = use_seq(monkeypatch, items)
    with pytest.raises(llm.LLMError) as e:
        call()
    assert e.value.kind == "api_error" and e.value.status == 503 and c.calls == 3
    assert len(lines(log)) == 3


def test_timed_and_bad_request_not_retried(monkeypatch, log):
    c, _ = use_seq(monkeypatch, [retry_error(anthropic.RateLimitError, 429), msg()])
    with pytest.raises(llm.LLMError):
        call(timed=True)
    assert c.calls == 1
    c, _ = use_seq(monkeypatch, [retry_error(anthropic.BadRequestError, 400), msg()])
    with pytest.raises(llm.LLMError) as e:
        call()
    assert c.calls == 1 and e.value.kind == "bad_request"


@pytest.mark.parametrize(
    "exc,kind",
    [
        (retry_error(anthropic.AuthenticationError, 401), "auth"),
        (retry_error(anthropic.NotFoundError, 404), "not_found"),
        (retry_error(anthropic.PermissionDeniedError, 403), "permission"),
    ],
)
def test_fatal_status_errors(monkeypatch, log, exc, kind):
    use_seq(monkeypatch, [exc, msg()])
    with pytest.raises(llm.LLMFatal) as e:
        call()
    assert e.value.kind == kind and not isinstance(e.value, llm.LLMError)
    assert lines(log)[-1]["error"] == f"fatal:{kind}"


def test_fatal_credit_balance(monkeypatch, log):
    req = httpx.Request("POST", "https://x")
    exc = anthropic.BadRequestError(
        "Your credit balance is too low", response=httpx.Response(400, request=req), body=None
    )
    use_seq(monkeypatch, [exc])
    with pytest.raises(llm.LLMFatal) as e:
        call()
    assert e.value.kind == "billing" and lines(log)[-1]["error"] == "fatal:billing"


def test_fatal_billing_by_status_and_body_type(monkeypatch, log):
    req = httpx.Request("POST", "https://x")
    body = {"type": "error", "error": {"type": "billing_error", "message": "nope"}}
    for code, b in [(402, None), (400, body)]:
        exc = anthropic.APIStatusError("denied", response=httpx.Response(code, request=req), body=b)
        use_seq(monkeypatch, [exc])
        with pytest.raises(llm.LLMFatal) as e:
            call()
        assert e.value.kind == "billing"


def test_log_call_public(log):
    llm.call_context.set({"run": "r"})
    llm.log_call({"provider": "x"})
    row = lines(log)[0]
    assert row["run"] == "r" and row["step"] == "other" and row["provider"] == "x"


def test_client_created_once(monkeypatch, log):
    c = use(monkeypatch, msg())
    call()
    call(timed=True)
    assert c.created == 1


def test_timeout_maps_to_connection(monkeypatch, log):
    req = httpx.Request("POST", "https://x")
    use(monkeypatch, anthropic.APITimeoutError(request=req))
    with pytest.raises(llm.LLMError) as e:
        call()
    assert e.value.kind == "connection"


def test_failed_calls_keep_usage(monkeypatch, log):
    for m, kind in [
        (msg(stop="refusal", blocks=[]), "refusal"),
        (msg(stop="max_tokens", blocks=[]), "cut_off"),
    ]:
        use(monkeypatch, m)
        with pytest.raises(llm.LLMError) as e:
            call()
        err = e.value
        assert (
            err.kind == kind and err.info["out"] == 50 and err.info["stop_reason"] == m.stop_reason
        )
        assert err.usd == pytest.approx(llm.price_usd("claude-haiku-5-5", 100, 50, 10, 20))
        assert err.usd > 0
        assert err.seconds >= 0
        row = lines(log)[-1]
        assert (row["in"], row["out"], row["cache_read"], row["cache_write"]) == (100, 50, 10, 20)
        assert row["usd"] > 0 and row["error"] == kind and row["stop_reason"] == m.stop_reason
        assert row["model_answered"] == "claude-haiku-5-5"
    use(monkeypatch, status_error(anthropic.RateLimitError, 429))
    with pytest.raises(llm.LLMError) as e:
        call()
    assert e.value.usd == 0.0 and e.value.info == {}


def test_timed_turns_retries_off(monkeypatch, log):
    c = use(monkeypatch, msg())
    call(timed=True)
    assert c.options == {"timeout": llm.settings.llm_timeout_s, "max_retries": 0}


@pytest.mark.parametrize(
    "m,kind",
    [
        (msg(stop="refusal", blocks=[]), "refusal"),
        (msg(stop="max_tokens", blocks=[NS(type="thinking")]), "cut_off"),
        (msg(text="not json"), "invalid_json"),
        (msg(blocks=[NS(type="thinking")]), "invalid_json"),
    ],
)
def test_bad_replies(monkeypatch, log, m, kind):
    use(monkeypatch, m)
    with pytest.raises(llm.LLMError) as e:
        call()
    assert e.value.kind == kind


def status_error(cls, code):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(code, request=req), body=None)


@pytest.mark.parametrize(
    "exc,kind",
    [
        (status_error(anthropic.BadRequestError, 400), "bad_request"),
        (status_error(anthropic.RateLimitError, 429), "rate_limit"),
        (status_error(anthropic.InternalServerError, 500), "api_error"),
        (anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")), "connection"),
    ],
)
def test_sdk_errors_map(monkeypatch, log, exc, kind):
    use(monkeypatch, exc)
    with pytest.raises(llm.LLMError) as e:
        call()
    assert e.value.kind == kind


def test_one_log_line_per_call_including_failures(monkeypatch, log):
    use(monkeypatch, msg())
    llm.call_context.set({})
    llm.set_context(run="r1", qid="q7", step="plan")
    call()
    use(monkeypatch, status_error(anthropic.RateLimitError, 429))
    with pytest.raises(llm.LLMError):
        call(timed=True)
    ok, bad = lines(log)
    assert set(ok) == KEYS == set(bad)
    assert (ok["run"], ok["qid"], ok["step"], ok["error"]) == ("r1", "q7", "plan", None)
    assert ok["model_answered"] == "claude-haiku-5-5" and ok["request_id"] == "req_1"
    assert ok["usd"] > 0 and ok["effort"] == llm.settings.llm_effort
    assert bad["error"] == "rate_limit"
    llm.call_context.set({})
    use(monkeypatch, msg())
    call()
    assert lines(log)[-1]["step"] == "other" and lines(log)[-1]["run"] is None


def test_price_usd():
    m = "claude-sonnet-5-5"
    assert llm.price_usd(m, 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert llm.price_usd(m, 0, 0, cache_read=1_000_000) == pytest.approx(0.10)
    assert llm.price_usd(m, 0, 0, cache_write=1_000_000) == pytest.approx(2.50)
    assert llm.price_usd(m, 1_000_000, 1_000_000, batch=True) == pytest.approx(6.0)
    assert llm.price_usd("claude-opus-5-5", 0, 0, cache_read=1_000_000) == pytest.approx(0.20)
    assert llm.price_usd("unknown", 5, 5) == 0.0


def test_vllm_request_unchanged(monkeypatch, log):
    seen = {}

    class FakeOpenAI:
        def __init__(self, **kw):
            seen["init"] = kw
            self.chat = NS(completions=NS(create=self.create))

        def create(self, **kw):
            seen["kw"] = kw
            return NS(
                choices=[NS(message=NS(content='{"a": "y"}'))],
                usage=NS(prompt_tokens=3, completion_tokens=2),
            )

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    r = llm.chat("sys", "user", SCHEMA, provider="vllm", model="m", max_tokens=77)
    assert seen["kw"] == {
        "model": "m",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}],
        "temperature": 0,
        "max_tokens": 77,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True},
        },
    }
    assert r.data == {"a": "y"} and r.cost_usd == 0.0 and len(lines(log)) == 1


def test_vllm_bad_json_wrapped(monkeypatch, log):
    class FakeOpenAI:
        def __init__(self, **kw):
            self.chat = NS(
                completions=NS(
                    create=lambda **k: NS(
                        choices=[NS(message=NS(content="{oops"))],
                        usage=NS(prompt_tokens=1, completion_tokens=1),
                    )
                )
            )

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    with pytest.raises(llm.LLMError) as e:
        llm.chat("s", "u", SCHEMA, provider="vllm", model="m")
    assert e.value.kind == "invalid_json" and lines(log)[0]["error"] == "invalid_json"


def test_smoke_script(monkeypatch, log, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import smoke_claude

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert smoke_claude.main([]) == 2
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    use(monkeypatch, msg('{"queries": ["q"]}'))
    assert smoke_claude.main(["--models", "claude-haiku-5-5"]) == 0
    use(monkeypatch, status_error(anthropic.BadRequestError, 400))
    assert smoke_claude.main(["--models", "claude-haiku-5-5"]) == 1
    assert "bad_request" in capsys.readouterr().out
