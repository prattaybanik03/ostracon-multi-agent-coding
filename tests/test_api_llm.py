"""The hosted-model adapter, against a fake OpenAI-compatible server on localhost.

No real model and no network: a tiny HTTP server stands in for the provider so retry, error
and token-accounting behaviour is pinned down before an expensive run depends on it.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import ostracon.llm as llm_mod
from ostracon.llm import OpenAICompatLLM, get_llm

KEY = "sk-test-secret-123"


class Fake:
    """Scripted replies, one per request: (status, body-dict, extra-headers)."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                fake.seen.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                  "body": json.loads(self.rfile.read(length))})
                status, body, headers = fake.replies.pop(0) if fake.replies else (500, {}, {})
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *a):
                pass
        return H


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)    # no real waiting in retries
    started = []

    def start(replies):
        fake = Fake(replies)
        srv = HTTPServer(("127.0.0.1", 0), fake.handler())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return fake, f"http://127.0.0.1:{srv.server_port}/v1"
    yield start
    for srv in started:
        srv.shutdown()


def ok(text="hello", pin=11, pout=7, fp=None):
    body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pin, "completion_tokens": pout}}
    if fp:
        body["system_fingerprint"] = fp
    return 200, body, {}


def make(base, **kw):
    return OpenAICompatLLM(model="big-model", base=base, key=KEY, **kw)


def test_a_reply_is_returned_with_the_providers_token_counts(server):
    fake, base = server([ok("answer", 123, 45)])
    c = make(base).complete("sys", "usr", role="planner")
    assert (c.text, c.tokens_in, c.tokens_out, c.model) == ("answer", 123, 45, "big-model")
    assert c.finish == "stop"
    sent = fake.seen[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == f"Bearer {KEY}"
    assert sent["body"]["temperature"] == 0 and sent["body"]["seed"] == 42
    assert sent["body"]["messages"] == [{"role": "system", "content": "sys"},
                                        {"role": "user", "content": "usr"}]
    assert sent["body"]["max_tokens"] == 16384


def test_a_length_limited_reply_keeps_the_provider_finish_reason(server):
    status, body, headers = ok("incomplete")
    body["choices"][0]["finish_reason"] = "length"
    _, base = server([(status, body, headers)])
    assert make(base).complete("sys", "usr").finish == "length"


def test_rate_limits_and_server_errors_are_retried(server):
    fake, base = server([(429, {"error": "slow down"}, {"Retry-After": "1"}),
                         (503, {}, {}), ok("finally")])
    assert make(base).complete("s", "u").text == "finally"
    assert len(fake.seen) == 3


def test_an_auth_error_fails_at_once_and_never_echoes_the_key(server):
    fake, base = server([(401, {"error": "bad key"}, {})])
    with pytest.raises(RuntimeError) as err:
        make(base).complete("s", "u")
    assert "401" in str(err.value) and KEY not in str(err.value)
    assert len(fake.seen) == 1


def test_retries_give_up_after_the_limit(server):
    fake, base = server([(500, {}, {})] * 5)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        make(base, retries=3).complete("s", "u")
    assert len(fake.seen) == 3


def test_an_empty_or_odd_reply_does_not_crash_token_accounting(server):
    _, base = server([(200, {"choices": [{"message": {"content": None}}]}, {})])
    c = make(base).complete("s", "u")
    assert c.text == "" and c.tokens_in == 0 and c.tokens_out == 0


def test_the_description_names_the_model_and_provider_but_never_the_key(server):
    _, base = server([ok(fp="fp_abc")])
    m = make(base)
    m.complete("s", "u")
    info = m.describe()
    assert info["model"] == "big-model" and info["provider"].startswith("127.0.0.1")
    assert info["system_fingerprints"] == ["fp_abc"]
    assert KEY not in json.dumps(info)


def test_missing_configuration_is_reported_by_name_without_values(monkeypatch):
    for var in ("OSTRACON_API_BASE", "OSTRACON_API_KEY", "OSTRACON_MODEL"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="OSTRACON_API_BASE.*OSTRACON_API_KEY|OSTRACON_MODEL"):
        get_llm("api")


def test_api_mode_builds_the_adapter_from_the_environment(monkeypatch):
    monkeypatch.setenv("OSTRACON_API_BASE", "http://example.invalid/v1/")
    monkeypatch.setenv("OSTRACON_API_KEY", KEY)
    monkeypatch.setenv("OSTRACON_MODEL", "some/model")
    m = get_llm("api")
    assert isinstance(m, OpenAICompatLLM) and m.base == "http://example.invalid/v1"


def test_payment_required_stops_the_run_instead_of_being_a_model_failure(server):
    from ostracon.llm import QuotaExhausted
    fake, base = server([(402, {"error": "not in free usage"}, {})])
    with pytest.raises(QuotaExhausted):
        make(base).complete("s", "u")
    assert len(fake.seen) == 1


def test_a_rate_limit_that_never_clears_also_stops_the_run(server):
    from ostracon.llm import QuotaExhausted
    _, base = server([(429, {}, {})] * 3)
    with pytest.raises(QuotaExhausted):
        make(base, retries=3).complete("s", "u")


def test_quota_exhaustion_is_not_swallowed_by_the_per_run_crash_handler():
    from ostracon.llm import QuotaExhausted
    assert not issubclass(QuotaExhausted, Exception)
