"""Model access, kept behind one interface.

Two reasons this file exists instead of calling Ollama from each agent:

1. Every agent must report tokens and latency. Doing that in
   one place means no agent can forget.
2. The whole system has to run with no model at all, so CI stays green and
   the routing logic can be tested deterministically.
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

log = logging.getLogger("ostracon.llm")


class QuotaExhausted(BaseException):
    """The hosted provider will not serve more calls right now (HTTP 402 or a 429 that does not clear).

    A BaseException on purpose: it must not be caught by the per-run "a crash is a result" handlers,
    because running out of a hosted quota says nothing about the system under test. The harness
    stops, leaves the journal intact, and the run is continued later with --resume.
    """


class ModelServerUnreachable(RuntimeError):
    """The model server could not be reached at all (as opposed to answering badly or slowly).

    A RuntimeError, so every existing handler still sees what it saw before. The evaluation
    harness tells it apart: it is a fault of the machine, not a result, and a run that ends in it
    must not be recorded as a failed task."""


@dataclass
class Completion:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    model: str = ""
    # "stop" when the model finished; "length" when it hit the output cap, so the reply is cut off
    finish: str = ""


class LLM:
    """Interface. Anything with .complete() can be swapped in for evaluation."""

    name = "base"

    def complete(self, system: str, user: str, **kw) -> Completion:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> dict:
        """What the results must state about the model behind a set of results."""
        return {"model": self.name}


class MockLLM(LLM):
    """Deterministic. Returns canned structures so the graph runs end to end.

    Never used for reported results. eval/harness.py refuses to write a results
    file if the model name is 'mock' unless --allow-mock is passed.
    """

    name = "mock"

    def __init__(self, responses: dict[str, str] | None = None):
        self.responses = responses or {}
        self.calls = 0

    def complete(self, system: str, user: str, **kw) -> Completion:
        self.calls += 1
        key = kw.get("role", "")
        text = self.responses.get(key, "{}")
        return Completion(
            text=text,
            tokens_in=len(system.split()) + len(user.split()),
            tokens_out=len(text.split()),
            latency_ms=1,
            model="mock",
        )


class OllamaLLM(LLM):
    """Local inference through Ollama's HTTP API.

    Uses urllib rather than the ollama package so the dependency list stays
    small and the failure mode is a plain connection error we can log.
    """

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ):
        self.model = model or os.getenv("OSTRACON_MODEL", "qwen2.5-coder:7b")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout or int(os.getenv("OSTRACON_TIMEOUT", "600"))
        # Greedy decoding and a fixed seed reduce run-to-run variation, but they did not give
        # identical replies in an earlier development check (2 of 3 prompts differed). Both can
        # be overridden (OSTRACON_TEMPERATURE, OSTRACON_SEED) for deliberate sweeps.
        self.temperature = (temperature if temperature is not None
                            else float(os.getenv("OSTRACON_TEMPERATURE", "0")))
        self.seed = seed if seed is not None else int(os.getenv("OSTRACON_SEED", "42"))
        # Ollama's default context is 4096 tokens. When a prompt plus its reply does not fit,
        # Ollama silently drops the START of the conversation, which is where the system prompt
        # with all the rules is. The window is set
        # explicitly and recorded, so it is a stated condition of every run.
        self.num_ctx = int(os.getenv("OSTRACON_NUM_CTX", "8192"))
        # A cap on the reply. Without it a model that falls into repetition generates until the
        # per-call timeout (10 minutes on this machine) and the run is lost to a timeout.
        self.max_output = int(os.getenv("OSTRACON_MAX_OUTPUT_TOKENS", "3072"))
        # Off by default. A thinking model (qwen3) spends the
        # output cap on its reasoning and can return an empty reply; OSTRACON_THINK=false asks
        # Ollama for its non-thinking mode. Models without a thinking mode are left alone.
        self.think = False if os.getenv("OSTRACON_THINK", "").strip().lower() in ("0", "false", "off") else None
        self.name = self.model

    def _get_json(self, path: str, timeout: float = 5.0) -> dict | None:
        try:
            with urllib.request.urlopen(f"{self.host}{path}", timeout=timeout) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None

    def describe(self) -> dict:
        """Model, exact build (digest), Ollama version and sampling settings.

        Fails soft: an unreachable server gives "unknown", never an exception, so
        recording this can never stop a results file being written.
        """
        digest = version = "unknown"
        tags = self._get_json("/api/tags")
        for m in (tags or {}).get("models", []):
            if self.model in (m.get("name"), m.get("model")):
                digest = m.get("digest", "unknown")
        ver = self._get_json("/api/version")
        if ver:
            version = ver.get("version", "unknown")
        info = {"model": self.model, "digest": digest, "ollama_version": version,
                "temperature": self.temperature, "seed": self.seed,
                "num_ctx": self.num_ctx, "max_output_tokens": self.max_output,
                "timeout_s": self.timeout}
        if self.think is not None:
            info["think"] = self.think
        return info

    def complete(self, system: str, user: str, **kw) -> Completion:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": kw.get("temperature", self.temperature),
                        "seed": kw.get("seed", self.seed),
                        "num_ctx": self.num_ctx, "num_predict": self.max_output},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.think is not None:
            payload["think"] = self.think
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError) as e:
            # A read timeout (the server took the request and is still generating) arrives as a
            # bare TimeoutError; a failure to connect arrives wrapped in URLError.
            timed_out = isinstance(e, TimeoutError) and not isinstance(e, urllib.error.URLError)
            if timed_out:
                # Not a connection problem: the call ran past the per-call limit. Labelled as
                # such, so it is not reported as "Ollama unreachable".
                log.error("model call timed out after %ss (model %s, role %s)",
                          self.timeout, self.model, kw.get("role", "-"))
                raise RuntimeError(f"model call timed out after {self.timeout}s "
                                   f"(role {kw.get('role', '-')})") from e
            log.error("ollama unreachable at %s (model %s, role %s): %s",
                      self.host, self.model, kw.get("role", "-"), e)
            raise ModelServerUnreachable(
                f"Ollama unreachable at {self.host}. Start it with 'ollama serve' "
                f"and pull the model with 'ollama pull {self.model}'. ({e})"
            ) from e
        done = Completion(
            text=data.get("message", {}).get("content", ""),
            tokens_in=data.get("prompt_eval_count", 0),
            tokens_out=data.get("eval_count", 0),
            latency_ms=int((time.time() - t0) * 1000),
            model=self.model,
            finish=data.get("done_reason", ""),
        )
        log.info("ollama %s role=%s in=%d out=%d tokens %d ms finish=%s", self.model,
                 kw.get("role", "-"), done.tokens_in, done.tokens_out, done.latency_ms,
                 done.finish or "-")
        if done.finish == "length":
            log.warning("reply cut off at the %d-token output cap (role %s)",
                        self.max_output, kw.get("role", "-"))
        return done


class OpenAICompatLLM(LLM):
    """A hosted model behind an OpenAI-compatible /chat/completions endpoint.

    The same adapter reaches OpenRouter, Together, Fireworks, DeepSeek,
    Moonshot, Z.ai and Ollama's own cloud endpoint; only the base URL, key and model name differ.

    Configuration is by environment variable so the key is never on a command line, in a
    results file or in a log: OSTRACON_API_BASE, OSTRACON_API_KEY, OSTRACON_MODEL.

    Differences from local runs: hosted models are not
    pinned to a digest, `seed` is best effort, and output length is capped
    (OSTRACON_MAX_OUTPUT_TOKENS) because a runaway generation is billed, not just slow.
    """

    RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(self, model: str | None = None, base: str | None = None, key: str | None = None,
                 timeout: int | None = None, temperature: float | None = None,
                 seed: int | None = None, max_tokens: int | None = None, retries: int = 5):
        self.model = model or os.getenv("OSTRACON_MODEL", "")
        self.base = (base or os.getenv("OSTRACON_API_BASE", "")).rstrip("/")
        self._key = key or os.getenv("OSTRACON_API_KEY", "")
        if not (self.model and self.base and self._key):
            missing = [n for n, v in (("OSTRACON_MODEL", self.model),
                                      ("OSTRACON_API_BASE", self.base),
                                      ("OSTRACON_API_KEY", self._key)) if not v]
            raise RuntimeError("hosted-model mode needs " + ", ".join(missing)
                               + " to be set in the environment")
        self.timeout = timeout or int(os.getenv("OSTRACON_TIMEOUT", "600"))
        self.temperature = (temperature if temperature is not None
                            else float(os.getenv("OSTRACON_TEMPERATURE", "0")))
        self.seed = seed if seed is not None else int(os.getenv("OSTRACON_SEED", "42"))
        self.max_tokens = max_tokens or int(os.getenv("OSTRACON_MAX_OUTPUT_TOKENS", "16384"))
        self.retries = retries
        self.name = self.model
        self.fingerprints: set[str] = set()

    def describe(self) -> dict:
        from urllib.parse import urlparse
        return {"model": self.model, "provider": urlparse(self.base).netloc,
                "digest": "n/a (hosted)", "temperature": self.temperature,
                "seed": self.seed, "max_output_tokens": self.max_tokens,
                "timeout_s": self.timeout,
                "system_fingerprints": sorted(self.fingerprints)}

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base}/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        delay = 2.0
        for attempt in range(1, self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                body = e.read()[:300].decode("utf-8", "replace")
                if e.code == 402 or (e.code == 429 and attempt == self.retries):
                    raise QuotaExhausted(f"hosted model refused further calls (HTTP {e.code}): {body}") from None
                if e.code not in self.RETRY_STATUS or attempt == self.retries:
                    raise RuntimeError(f"hosted model returned HTTP {e.code}: {body}") from None
                wait = float(e.headers.get("Retry-After") or delay)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if attempt == self.retries:
                    raise ModelServerUnreachable(
                        f"hosted model unreachable at {self.base}: {e}") from None
                wait = delay
            log.warning("hosted model call failed (attempt %d of %d), retrying in %.0fs",
                        attempt, self.retries, wait)
            time.sleep(wait)
            delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")  # pragma: no cover

    def complete(self, system: str, user: str, **kw) -> Completion:
        payload = {"model": self.model, "temperature": kw.get("temperature", self.temperature),
                   "seed": self.seed, "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        t0 = time.time()
        data = self._post(payload)
        if data.get("system_fingerprint"):
            self.fingerprints.add(str(data["system_fingerprint"]))
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        done = Completion(
            text=(choice.get("message") or {}).get("content") or "",
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_ms=int((time.time() - t0) * 1000), model=self.model,
            finish=choice.get("finish_reason") or "")
        log.info("hosted %s role=%s in=%d out=%d tokens %d ms finish=%s", self.model,
                 kw.get("role", "-"), done.tokens_in, done.tokens_out, done.latency_ms,
                 choice.get("finish_reason", "-"))
        return done


def get_llm(mode: str = "auto") -> LLM:
    """mode: mock | ollama | api | auto (env OSTRACON_MODE, default mock)."""
    if mode == "auto":
        mode = os.getenv("OSTRACON_MODE", "mock")
    if mode == "mock":
        return MockLLM()
    llm: LLM = OpenAICompatLLM() if mode == "api" else OllamaLLM()
    directory = os.getenv("OSTRACON_LLM_CACHE")      # development only, see llm_cache.py
    if directory:
        from .llm_cache import CachingLLM
        return CachingLLM(llm, directory)
    return llm


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model response.

    Small models wrap JSON in prose and fences roughly half the time. Failing
    loudly here, with the raw text attached, is how prompts get debugged.
    """
    s = text.strip()
    if "```" in s:
        blocks = [b for b in s.split("```") if "{" in b]
        if blocks:
            s = blocks[0]
            if s.lstrip().startswith("json"):
                s = s.lstrip()[4:]
    start = s.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    decoder = json.JSONDecoder(strict=False)
    payload = s[start:]
    try:
        value, _ = decoder.raw_decode(payload)
    except ValueError:
        # Keep the existing tolerance for a model's invalid Python-style \\'
        # escape, but do not alter valid JSON containing escaped backslashes.
        value, _ = decoder.raw_decode(payload.replace("\\'", "'"))
    if not isinstance(value, dict):
        raise ValueError("model response must contain a JSON object")
    return value


def extract_code(text: str) -> str:
    """Strip a markdown fence around raw source, if the model added one.

    The Test Author is told to reply with source only, no fences, and often
    ignores that. Its output is frozen verbatim as the acceptance suite, so an
    un-stripped ```python fence is not cosmetic: it is a SyntaxError baked into
    every subsequent run of the graph.
    """
    s = text.strip()
    if s.startswith("```"):
        s = s[3:]
        first_line, _, rest = s.partition("\n")
        if first_line.strip().isalpha():   # a language tag, e.g. "python"
            s = rest
        s = s.rstrip()
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()
