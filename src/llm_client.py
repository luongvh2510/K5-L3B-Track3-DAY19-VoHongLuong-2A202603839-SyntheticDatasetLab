from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError, URLError
import urllib.request


RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    raw_model: str


def load_dotenv_key(key_name: str, env_path: str = ".env") -> str | None:
    """Return key from os.environ first, falling back to a local .env file."""
    env_val = os.environ.get(key_name)
    if env_val and env_val.strip():
        return env_val.strip()

    path = Path(env_path)
    if not path.is_file():
        return None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() != key_name:
            continue
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if val:
            return val
    return None


class LLMClient:
    """Pure-stdlib OpenAI-compatible chat client for OpenRouter and Ollama."""

    def __init__(
        self,
        provider: str = "openrouter",
        model: str = "meta-llama/llama-3.1-8b-instruct",
        temperature: float = 0.7,
        max_tokens: int = 1500,
        timeout_s: int = 60,
        max_retries: int = 4,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
    ):
        provider_norm = provider.strip().lower()
        if provider_norm not in ("openrouter", "ollama"):
            raise ValueError(f"Unsupported provider: {provider}. Use 'openrouter' or 'ollama'.")

        self.provider = provider_norm
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort

        if base_url:
            self.base_url = base_url.rstrip("/")
        elif self.provider == "openrouter":
            self.base_url = "https://openrouter.ai/api/v1"
        else:
            self.base_url = "http://localhost:11434/v1"

        if self.provider == "openrouter":
            resolved_key = api_key or load_dotenv_key("OPENROUTER_API_KEY")
            if not resolved_key:
                raise ValueError(
                    "Missing OPENROUTER_API_KEY. Set OPENROUTER_API_KEY in your environment "
                    "or add `OPENROUTER_API_KEY=...` to `.env`."
                )
            self._api_key = resolved_key
        else:
            self._api_key = api_key or "ollama"

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/VinUni-AI20k/lab19-order-support-env"
            headers["X-Title"] = "LAB19-OrderSupportEnv"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw_bytes = resp.read()
                latency = time.monotonic() - t0
                data = json.loads(raw_bytes.decode("utf-8"))
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices returned by {self.provider}: {data}")
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                if content is None:
                    content = ""
                usage = data.get("usage") or {}
                prompt_toks = int(usage.get("prompt_tokens") or 0)
                comp_toks = int(usage.get("completion_tokens") or 0)
                total_toks = int(usage.get("total_tokens") or (prompt_toks + comp_toks))
                return LLMResponse(
                    content=str(content),
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    total_tokens=total_toks,
                    latency_s=round(latency, 4),
                    raw_model=str(data.get("model") or self.model),
                )
            except HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_err = RuntimeError(
                    f"HTTP {exc.code} from {self.provider} ({self.model}): {err_body}"
                )
                if exc.code not in RETRYABLE_HTTP_CODES or attempt >= self.max_retries:
                    raise last_err from None
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(2.0 ** attempt, 20.0)
                time.sleep(wait_s)
            except (URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = RuntimeError(f"Network/parse error calling {self.provider}: {exc}")
                if attempt >= self.max_retries:
                    raise last_err from None
                time.sleep(min(2.0 ** attempt, 15.0))

        assert last_err is not None
        raise last_err
