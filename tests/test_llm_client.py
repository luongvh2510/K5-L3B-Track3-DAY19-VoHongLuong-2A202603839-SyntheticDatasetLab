import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from src.llm_client import LLMClient, load_dotenv_key


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestLLMClient(unittest.TestCase):
    def test_missing_openrouter_key_raises_clean_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("src.llm_client.load_dotenv_key", return_value=None):
                with self.assertRaises(ValueError) as ctx:
                    LLMClient(
                        provider="openrouter",
                        model="meta-llama/llama-3.1-8b-instruct",
                    )
                self.assertIn("OPENROUTER_API_KEY", str(ctx.exception))

    def test_load_dotenv_key_reads_file_with_quotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text('OPENROUTER_API_KEY="sk-or-v1-abc123"\n', encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                val = load_dotenv_key("OPENROUTER_API_KEY", str(env_file))
                self.assertEqual(val, "sk-or-v1-abc123")

    def test_chat_retries_on_429_and_parses_usage_and_reasoning_effort(self):
        err429 = HTTPError(
            url="https://openrouter.ai/api/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs={},
            fp=io.BytesIO(b'{"error":"rate limit"}'),
        )
        ok_resp = _FakeHTTPResponse(
            {
                "model": "meta-llama/llama-3.1-8b-instruct",
                "choices": [
                    {
                        "message": {
                            "content": '{"tool":"finish","args":{"message":"Đã xử lý xong cho khách hàng."}}'
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 25,
                    "total_tokens": 145,
                },
            }
        )
        seen_payloads = []

        def _fake_urlopen(req, timeout=60):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            if len(seen_payloads) == 1:
                raise err429
            return ok_resp

        client = LLMClient(
            provider="openrouter",
            model="meta-llama/llama-3.1-8b-instruct",
            api_key="sk-test-secret",
            max_retries=3,
            reasoning_effort="low",
        )
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen), patch("time.sleep"):
            res = client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(len(seen_payloads), 2)
            self.assertEqual(seen_payloads[0]["reasoning"], {"effort": "low"})
            self.assertEqual(seen_payloads[0]["max_tokens"], 1500)
            self.assertEqual(res.prompt_tokens, 120)
            self.assertEqual(res.completion_tokens, 25)
            self.assertIn("finish", res.content)


if __name__ == "__main__":
    unittest.main()
