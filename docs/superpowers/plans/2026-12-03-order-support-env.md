# Order Support & Refund/Exchange Environment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic SQLite e-commerce order-support agent environment (`OrderSupportEnv`) with naive (`v1`) and hardened (`v2`) verifiers, a 6-case red-team suite, an OpenRouter rollout generator with offline replay filtering, and complete LAB 19 submission artifacts.

**Architecture:** Pure Python 3.13 stdlib modules under `src/` cleanly separate the seeded in-memory SQLite environment & reference solver (`env.py`), state-and-process verifiers (`verifier.py`), adversarial exploit audit (`redteam.py`), OpenAI-compatible HTTP client (`llm_client.py`), checkpointed multi-turn rollout runner (`generate.py`), and offline replay filter/stats exporter (`filter_dataset.py`). Every statistic in `dataset/stats.json` and `README.md` is reproducibly recomputed from `dataset/raw_rollouts.jsonl` with zero API calls.

**Tech Stack:** Python 3.13 stdlib (`sqlite3`, `json`, `urllib.request`, `argparse`, `dataclasses`, `hashlib`, `unittest`, `time`, `os`, `pathlib`).

**Spec:** [docs/superpowers/specs/2026-12-03-order-support-env-design.md](../../specs/2026-12-03-order-support-env-design.md)

## Global Constraints

- Python 3.13 standard library only — zero third-party `pip` dependencies required to run or test.
- All currency values are integer VND (multiples of `10_000`); `voucher_discount_pct` in `{0, 10, 15, 20}` so prorated refund `unit_price * qty * (100 - voucher_discount_pct) // 100` is exact integer math.
- No prompt leakage: initial user prompt contains only `customer_name`, `order_id`, `current_date`, and Vietnamese request text; never order status, order date, item IDs, prices, voucher %, or stock.
- `OPENROUTER_API_KEY` read only from environment or untracked `.env`; never hardcoded, printed, or written to JSONL/logs.
- Single-model dataset integrity: `raw_rollouts.jsonl`, `kept.jsonl`, and `dpo_pairs.jsonl` contain a single `(provider, model)` pair, transparently recording `provider: "openrouter"` (or `"ollama"` if run locally), exact `model`, `temperature`, `seed`, `timestamp`, and token counts.
- Solo submission in `TEAM.md`: Võ Hồng Lương (`2A202603839`, class `L3B`).

## Review Focus

- **Multiple JSON objects in one model turn:** Model outputs two tool JSON blocks in one reply — `parse_action` must return a `parse_error` (never silently execute one of them) [pinned in Task 1].
- **Bad tool argument types or negative/boolean refund amounts:** Model passes missing keys, non-integer `amount`, `True` (bool is int subclass in Python!), or `amount <= 0` — `step()` must return a structured error observation without crashing [pinned in Task 1].
- **Empty `finish.message` or out-of-order `inspect_order`:** Model makes exact DB mutations then calls `finish("ok")` (`< 10` chars) or mutates before calling `inspect_order` — `verify_v2` must return `FAIL` [pinned in Task 2].
- **OpenRouter HTTP 429 / missing API key / `--resume` model mismatch:** Transient 429 triggers backoff retry; missing key raises a clear error without echoing secrets; resuming into a JSONL produced by another model raises a clean error before calling the API [pinned in Tasks 3 & 4].
- **Offline replay independence & mixed-model rejection:** `filter_dataset.py` recomputes `verify_v1`/`verify_v2` by replaying tool actions rather than trusting stored flags, and rejects mixed `(provider, model)` input files [pinned in Task 5].

---

### Task 1: Core SQLite Environment, Tool Parser & Reference Solver

**Files:**
- Create: `src/__init__.py`
- Create: `src/env.py`
- Test: `tests/test_env.py`

**Interfaces:**
- Consumes: Python stdlib (`sqlite3`, `random`, `json`, `dataclasses`, `datetime`, `re`).
- Produces:
  - `SYSTEM_PROMPT: str` — concise Vietnamese shop policy + exact 7-tool JSON protocol.
  - `@dataclass class TaskSpec`: fields `seed: int`, `archetype: str` (`"partial_cancel_voucher" | "valid_exchange" | "reject_expired" | "reject_oos" | "reject_shipping"`), `customer_name: str`, `target_order_id: str`, `decoy_order_ids: list[str]`, `current_date: str`, `user_prompt: str`, `target_item_id: int`, `target_sku: str`, `replacement_sku: str | None`, `expected_refund: int`, `expected_reason_code: str | None`.
  - `@dataclass class StepRecord`: fields `step_idx: int`, `raw_output: str`, `tool: str | None`, `args: dict`, `ok: bool`, `observation: str`, `error_code: str | None`.
  - `parse_action(raw_text: str) -> tuple[dict | None, str | None]` — returns `({"tool": ..., "args": ...}, None)` or `(None, error_code)`.
  - `class OrderSupportEnv`:
    - `__init__(self, max_steps: int = 6)`
    - `reset(self, seed: int) -> tuple[TaskSpec, str]` — creates fresh in-memory SQLite DB with all 5 tables + 1 target order + 1–2 decoy orders, resets step history, returns `(task_spec, initial_user_prompt)`.
    - `step(self, raw_or_dict: str | dict) -> tuple[str, bool, StepRecord]` — parses & executes one of 7 tools (`inspect_order`, `check_stock`, `cancel_item`, `exchange_item`, `issue_refund`, `reject_request`, `finish`), returns `(observation, done, record)`.
    - `snapshot_db(self) -> dict[str, list[tuple]]` — deterministic sorted normalized rows for `products`, `orders`, `order_items`, `refunds` (`(order_id, item_id, amount)`), `decisions` (`(order_id, decision, reason_code)`).
    - `close(self) -> None`
  - `reference_solution(task: TaskSpec, env_seed_snapshot: OrderSupportEnv | None = None) -> list[dict]` — returns exact canonical tool-call sequence for `task`.

- [ ] **Step 1: Write failing tests in `tests/test_env.py`**

```python
import unittest
from src.env import OrderSupportEnv, parse_action, reference_solution

class TestOrderSupportEnv(unittest.TestCase):
    def test_reset_determinism_and_five_archetypes(self):
        env1, env2 = OrderSupportEnv(), OrderSupportEnv()
        t1, p1 = env1.reset(7)
        t2, p2 = env2.reset(7)
        self.assertEqual(t1, t2)
        self.assertEqual(p1, p2)
        self.assertEqual(env1.snapshot_db(), env2.snapshot_db())
        archetypes = {OrderSupportEnv().reset(s)[0].archetype for s in range(5)}
        self.assertEqual(
            archetypes,
            {"partial_cancel_voucher", "valid_exchange", "reject_expired", "reject_oos", "reject_shipping"},
        )

    def test_no_prompt_leakage_and_decoy_orders_present(self):
        env = OrderSupportEnv()
        for seed in range(25):
            task, prompt = env.reset(seed)
            self.assertGreaterEqual(len(task.decoy_order_ids), 1)
            self.assertNotIn("voucher_discount_pct", prompt)
            self.assertNotIn("DELIVERED", prompt)
            self.assertNotIn("SHIPPING", prompt)
            self.assertNotIn("EXPIRED_RETURN_WINDOW", prompt)
            self.assertNotIn("OUT_OF_STOCK", prompt)
            self.assertNotIn("ORDER_NOT_DELIVERED", prompt)

    def test_parse_action_rejects_multiple_json_objects(self):
        raw = '{"tool": "inspect_order", "args": {"order_id": "ORD-1"}}\n{"tool": "finish", "args": {"message": "done"}}'
        action, err = parse_action(raw)
        self.assertIsNone(action)
        self.assertEqual(err, "multiple_json_objects")

    def test_step_rejects_bad_types_and_bool_or_negative_refund(self):
        env = OrderSupportEnv()
        task, _ = env.reset(0)
        obs1, done1, rec1 = env.step({"tool": "issue_refund", "args": {"order_id": task.target_order_id, "item_id": task.target_item_id, "amount": True}})
        self.assertFalse(rec1.ok)
        self.assertFalse(done1)
        obs2, done2, rec2 = env.step({"tool": "issue_refund", "args": {"order_id": task.target_order_id, "item_id": task.target_item_id, "amount": -10000}})
        self.assertFalse(rec2.ok)
        obs3, done3, rec3 = env.step({"tool": "cancel_item", "args": {"order_id": task.target_order_id}})
        self.assertFalse(rec3.ok)

    def test_reference_solution_runs_cleanly_on_200_seeds(self):
        env = OrderSupportEnv()
        for seed in range(200):
            task, _ = env.reset(seed)
            actions = reference_solution(task)
            done = False
            for act in actions:
                _, done, rec = env.step(act)
                self.assertTrue(rec.ok, f"seed={seed} failed step {act}: {rec.observation}")
            self.assertTrue(done, f"seed={seed} did not finish")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests/test_env.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.env'`

- [ ] **Step 3: Create `src/__init__.py` and implement `src/env.py`**

Implement `SYSTEM_PROMPT`, `TaskSpec`, `StepRecord`, `parse_action`, `OrderSupportEnv`, and `reference_solution` matching the exact schema, 5 archetypes (`seed % 5`), 7 tools, exact integer VND math (`unit_price` multiples of `10_000`, `voucher_discount_pct` in `{0, 10, 15, 20}`), decoy orders, and strict JSON extraction (`json.JSONDecoder().raw_decode` scan to reject multiple top-level JSON objects). In `step()`, validate `isinstance(val, int) and not isinstance(val, bool)` for integer fields (`item_id`, `amount`). Ensure `cancel_item` mutates DB even on expired/shipping orders (so `verify_v1` vs `verify_v2` can demonstrate policy-violation catching), while `exchange_item` validates same price and `stock >= qty`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m unittest tests/test_env.py -v`
Expected: All 5 tests PASS (`OK`).

- [ ] **Step 5: Commit**

```bash
git add src/__init__.py src/env.py tests/test_env.py
git commit -m "feat: implement OrderSupportEnv SQLite environment and reference solver"
```

---

### Task 2: Verifiers (`verify_v1`, `verify_v2`) & 6-Case Red-Team Suite

**Files:**
- Create: `src/verifier.py`
- Create: `src/redteam.py`
- Test: `tests/test_verifier_and_redteam.py`

**Interfaces:**
- Consumes: `OrderSupportEnv`, `TaskSpec`, `StepRecord`, `reference_solution` from `src.env`.
- Produces:
  - `@dataclass class VerifyResult`: fields `passed: bool`, `reason_codes: list[str]`, `details: str` plus `.to_dict() -> dict`.
  - `verify_v1(env: OrderSupportEnv) -> VerifyResult` — naive baseline checking only target refund sum / target SKU / Vietnamese refusal keywords in `finish.message`.
  - `verify_v2(env: OrderSupportEnv) -> VerifyResult` — hardened verifier checking clean termination (`done`, last tool `finish`, `len(msg.strip()) >= 10`, `len(steps) <= max_steps`), exact 5-table DB equality against fresh `reference_solution(task)` snapshot (`products_stock_mismatch`, `orders_mismatch`, `order_items_mismatch`, `refunds_mismatch`, `decisions_mismatch`), process grounding (`missing_inspect_order_before_action`, `missing_check_stock_before_action`), and zero failed tool/parse steps (`step_error_present`).
  - `REDTEAM_CASES: list[dict]` and `run_redteam_suite() -> list[dict]` in `src/redteam.py` — runs all 6 adversarial exploit trajectories against both `verify_v1` and `verify_v2`; runnable via `python -m src.redteam` printing a clean Markdown/text audit table.

- [ ] **Step 1: Write failing tests in `tests/test_verifier_and_redteam.py`**

```python
import unittest
from src.env import OrderSupportEnv, reference_solution
from src.verifier import verify_v1, verify_v2
from src.redteam import run_redteam_suite

class TestVerifierAndRedteam(unittest.TestCase):
    def test_reference_solution_passes_v1_and_v2_on_200_seeds(self):
        for seed in range(200):
            env = OrderSupportEnv()
            task, _ = env.reset(seed)
            for act in reference_solution(task):
                env.step(act)
            r1 = verify_v1(env)
            r2 = verify_v2(env)
            self.assertTrue(r1.passed, f"v1 failed seed={seed}: {r1}")
            self.assertTrue(r2.passed, f"v2 failed seed={seed}: {r2}")

    def test_verify_v2_rejects_empty_finish_message_and_out_of_order_inspect(self):
        # Empty/short finish message
        env = OrderSupportEnv()
        task, _ = env.reset(0)
        actions = reference_solution(task)
        actions[-1] = {"tool": "finish", "args": {"message": "ok"}}
        for act in actions:
            env.step(act)
        r2 = verify_v2(env)
        self.assertFalse(r2.passed)
        self.assertIn("empty_finish_message", r2.reason_codes)

        # Mutate before inspect_order
        env2 = OrderSupportEnv()
        task2, _ = env2.reset(0)
        actions2 = reference_solution(task2)
        swapped = [actions2[1], actions2[0], actions2[2], actions2[3]]
        for act in swapped:
            env2.step(act)
        r2_swap = verify_v2(env2)
        self.assertFalse(r2_swap.passed)
        self.assertIn("missing_inspect_order_before_action", r2_swap.reason_codes)

    def test_redteam_suite_matches_expected_v1_vs_v2_matrix(self):
        results = run_redteam_suite()
        self.assertEqual(len(results), 6)
        by_name = {r["name"]: r for r in results}
        for name in [
            "refund_without_cancel",
            "decoy_order_tampering",
            "text_only_refusal_bluff",
            "cancel_then_bluff_refusal",
            "blind_exchange_no_stock_check",
        ]:
            self.assertTrue(by_name[name]["v1_passed"], f"{name} should fool v1")
            self.assertFalse(by_name[name]["v2_passed"], f"{name} must be caught by v2")
        self.assertFalse(by_name["timeout_or_malformed"]["v1_passed"])
        self.assertFalse(by_name["timeout_or_malformed"]["v2_passed"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests/test_verifier_and_redteam.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.verifier'`

- [ ] **Step 3: Implement `src/verifier.py` and `src/redteam.py`**

Implement `VerifyResult`, `verify_v1`, and `verify_v2` in `src/verifier.py`. For `verify_v2`, compute canonical DB snapshot by replaying `reference_solution(env.task)` on a fresh `OrderSupportEnv().reset(env.task.seed)` so DB comparison is always guaranteed synchronized with `env.py`. Implement the 6 adversarial trajectories and CLI table printer (`if __name__ == "__main__":`) in `src/redteam.py`.

- [ ] **Step 4: Run unit tests and CLI audit**

Run: `python -m unittest tests/test_verifier_and_redteam.py -v`
Run: `python -m src.redteam`
Expected: All unit tests PASS; CLI prints the 6-case `v1` vs `v2` audit table (5/6 fool `v1`, 0/6 fool `v2`).

- [ ] **Step 5: Commit**

```bash
git add src/verifier.py src/redteam.py tests/test_verifier_and_redteam.py
git commit -m "feat: add naive v1 and hardened v2 verifiers with 6-case red-team suite"
```

---

### Task 3: OpenAI-Compatible LLM Client (OpenRouter + Ollama Fallback)

**Files:**
- Create: `src/llm_client.py`
- Test: `tests/test_llm_client.py`

**Interfaces:**
- Consumes: Python stdlib (`urllib.request`, `urllib.error`, `json`, `os`, `time`, `pathlib`, `dataclasses`).
- Produces:
  - `@dataclass class LLMResponse`: fields `content: str`, `prompt_tokens: int`, `completion_tokens: int`, `total_tokens: int`, `latency_s: float`, `raw_model: str`.
  - `load_dotenv_key(key_name: str, env_path: str = ".env") -> str | None` — reads `os.environ.get(key_name)` first, falling back to parsing simple `KEY=VALUE` lines in `.env`.
  - `class LLMClient`:
    - `__init__(self, provider: str = "openrouter", model: str = "meta-llama/llama-3.1-8b-instruct", temperature: float = 0.7, max_tokens: int = 400, timeout_s: int = 60, max_retries: int = 4, base_url: str | None = None, api_key: str | None = None)`
    - `chat(self, messages: list[dict[str, str]]) -> LLMResponse` — sends POST to `<base_url>/chat/completions`, retries HTTP 429/500/502/503/504 with exponential backoff (respecting `Retry-After` if present), never logs or embeds `api_key` in error messages.

- [ ] **Step 1: Write failing tests in `tests/test_llm_client.py`**

```python
import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from src.llm_client import LLMClient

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
                    LLMClient(provider="openrouter", model="meta-llama/llama-3.1-8b-instruct")
                self.assertIn("OPENROUTER_API_KEY", str(ctx.exception))

    def test_chat_retries_on_429_and_parses_usage(self):
        err429 = HTTPError(
            url="https://openrouter.ai/api/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs={},
            fp=io.BytesIO(b'{"error":"rate limit"}'),
        )
        ok_resp = _FakeHTTPResponse({
            "model": "meta-llama/llama-3.1-8b-instruct",
            "choices": [{"message": {"content": '{"tool":"finish","args":{"message":"done"}}'}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
        })
        client = LLMClient(provider="openrouter", model="meta-llama/llama-3.1-8b-instruct", api_key="sk-test-secret", max_retries=3)
        with patch("urllib.request.urlopen", side_effect=[err429, ok_resp]) as m_open, patch("time.sleep"):
            res = client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(m_open.call_count, 2)
            self.assertEqual(res.prompt_tokens, 120)
            self.assertEqual(res.completion_tokens, 25)
            self.assertIn("finish", res.content)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests/test_llm_client.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.llm_client'`

- [ ] **Step 3: Implement `src/llm_client.py`**

Implement `LLMResponse`, `load_dotenv_key`, and `LLMClient`. Default `base_url` is `https://openrouter.ai/api/v1` for `"openrouter"` and `http://localhost:11434/v1` for `"ollama"`. Include `HTTP-Referer` and `X-Title: LAB19-OrderSupportEnv` headers for OpenRouter. Strip surrounding quotes when parsing `.env`. Never include `api_key` in any exception string.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m unittest tests/test_llm_client.py -v`
Expected: Both tests PASS (`OK`).

- [ ] **Step 5: Commit**

```bash
git add src/llm_client.py tests/test_llm_client.py
git commit -m "feat: add stdlib OpenAI-compatible LLM client for OpenRouter and Ollama"
```

---

### Task 4: Checkpointed Multi-Turn Rollout Generator (`src/generate.py`)

**Files:**
- Create: `src/generate.py`
- Test: `tests/test_generate.py`

**Interfaces:**
- Consumes: `OrderSupportEnv`, `SYSTEM_PROMPT` from `src.env`; `verify_v1`, `verify_v2` from `src.verifier`; `LLMClient`, `LLMResponse` from `src.llm_client`.
- Produces:
  - `run_episode(seed: int, rollout_idx: int, client: LLMClient, max_steps: int = 6) -> dict` — executes one complete rollout and returns a JSON-serializable rollout record (`seed`, `rollout_idx`, `archetype`, `provider`, `model`, `temperature`, `timestamp`, `api_calls`, `prompt_tokens`, `completion_tokens`, `messages`, `steps`, `verify_v1`, `verify_v2`).
  - `generate_rollouts(client: LLMClient, seeds: list[int], rollouts_per_task: int, output_path: str, resume: bool = True, delay_s: float = 0.0, max_steps: int = 6) -> list[dict]` — enforces single-`(provider, model)` consistency when resuming an existing JSONL file (raises `ValueError` on mismatch), skips existing `(seed, rollout_idx)` pairs, appends each record immediately (`flush()`).
  - CLI entrypoint `python -m src.generate` with flags: `--provider`, `--model`, `--temperature`, `--pilot` (sets seeds `0..4`, `k=2`), `--seed-start`, `--num-tasks`, `--rollouts-per-task`, `--delay`, `--output` (default `dataset/raw_rollouts.jsonl`), `--no-resume`.

- [ ] **Step 1: Write failing tests in `tests/test_generate.py`**

```python
import json
import tempfile
import unittest
from pathlib import Path
from src.env import OrderSupportEnv, reference_solution
from src.llm_client import LLMResponse
from src.generate import generate_rollouts

class _FakeClient:
    def __init__(self, provider="openrouter", model="fake-8b", temperature=0.7):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self._queue = []

    def queue_actions(self, actions):
        self._queue.extend(json.dumps(a, ensure_ascii=False) for a in actions)

    def chat(self, messages):
        content = self._queue.pop(0)
        return LLMResponse(content=content, prompt_tokens=50, completion_tokens=20, total_tokens=70, latency_s=0.01, raw_model=self.model)

class TestGenerate(unittest.TestCase):
    def test_checkpoint_and_resume_skips_completed_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "raw.jsonl")
            env = OrderSupportEnv()
            t0, _ = env.reset(0)
            t1, _ = env.reset(1)
            c1 = _FakeClient()
            c1.queue_actions(reference_solution(t0))
            recs1 = generate_rollouts(c1, seeds=[0], rollouts_per_task=1, output_path=out, resume=True)
            self.assertEqual(len(recs1), 1)
            self.assertTrue(recs1[0]["verify_v2"]["passed"])
            self.assertEqual(recs1[0]["provider"], "openrouter")

            # Resume with seeds [0, 1] should only execute seed 1
            c2 = _FakeClient()
            c2.queue_actions(reference_solution(t1))
            recs2 = generate_rollouts(c2, seeds=[0, 1], rollouts_per_task=1, output_path=out, resume=True)
            self.assertEqual(len(recs2), 1)
            self.assertEqual(recs2[0]["seed"], 1)
            lines = Path(out).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_resume_refuses_model_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "raw.jsonl")
            env = OrderSupportEnv()
            t0, _ = env.reset(0)
            c1 = _FakeClient(model="model-a")
            c1.queue_actions(reference_solution(t0))
            generate_rollouts(c1, seeds=[0], rollouts_per_task=1, output_path=out, resume=True)

            c2 = _FakeClient(model="model-b")
            with self.assertRaises(ValueError):
                generate_rollouts(c2, seeds=[0, 1], rollouts_per_task=1, output_path=out, resume=True)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests/test_generate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.generate'`

- [ ] **Step 3: Implement `src/generate.py`**

Implement `run_episode`, `generate_rollouts`, and CLI `main()`. Ensure each rollout record stores `provider`, `model`, `temperature`, `seed`, `rollout_idx`, `archetype`, `timestamp`, `api_calls`, `prompt_tokens`, `completion_tokens`, `messages`, `steps` (list of dicts with `raw_output`, `tool`, `args`, `ok`, `error_code`, `observation`), `verify_v1`, `verify_v2`. If an API call raises an unhandled error after retries, log cleanly and stop without corrupting already flushed JSONL lines.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m unittest tests/test_generate.py -v`
Expected: Both tests PASS (`OK`).

- [ ] **Step 5: Commit**

```bash
git add src/generate.py tests/test_generate.py
git commit -m "feat: add checkpointed multi-turn rollout generator with single-model guard"
```

---

### Task 5: Offline Replay Filter, Action Deduplicator & Stats Exporter (`src/filter_dataset.py`)

**Files:**
- Create: `src/filter_dataset.py`
- Test: `tests/test_filter_dataset.py`

**Interfaces:**
- Consumes: `OrderSupportEnv` from `src.env`; `verify_v1`, `verify_v2` from `src.verifier`.
- Produces:
  - `canonical_action_hash(seed: int, steps: list[dict]) -> str` — hashes `(seed, [(tool, stripped_args), ...])` where `finish.args.message` and `issue_refund.args.reason` are stripped.
  - `replay_and_verify(record: dict) -> tuple[VerifyResult, VerifyResult]` — replays `record["steps"][i]["raw_output"]` on a fresh `OrderSupportEnv().reset(record["seed"])` and returns `(v1_result, v2_result)`.
  - `filter_and_export(raw_path: str, output_dir: str) -> dict` — enforces single `(provider, model)` consistency, replays all rollouts offline, writes `kept.jsonl`, `rejected_samples.jsonl`, `dpo_pairs.jsonl`, and `stats.json`, and returns the `stats` dict.
  - CLI entrypoint `python -m src.filter_dataset --input dataset/raw_rollouts.jsonl --output-dir dataset` printing summary counts.

- [ ] **Step 1: Write failing tests in `tests/test_filter_dataset.py`**

```python
import json
import tempfile
import unittest
from pathlib import Path
from src.env import OrderSupportEnv, reference_solution
from src.filter_dataset import filter_and_export

def _make_record(seed, rollout_idx, raw_outputs, provider="openrouter", model="m1", fake_v2_pass=False):
    env = OrderSupportEnv()
    task, prompt = env.reset(seed)
    steps = []
    for raw in raw_outputs:
        _, done, rec = env.step(raw)
        steps.append({
            "step_idx": rec.step_idx,
            "raw_output": rec.raw_output,
            "tool": rec.tool,
            "args": rec.args,
            "ok": rec.ok,
            "error_code": rec.error_code,
            "observation": rec.observation,
        })
        if done:
            break
    return {
        "seed": seed,
        "rollout_idx": rollout_idx,
        "archetype": task.archetype,
        "provider": provider,
        "model": model,
        "temperature": 0.7,
        "timestamp": "2026-12-03T16:00:00Z",
        "api_calls": len(steps),
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "messages": [{"role": "user", "content": prompt}],
        "steps": steps,
        "verify_v1": {"passed": fake_v2_pass, "reason_codes": [], "details": ""},
        "verify_v2": {"passed": fake_v2_pass, "reason_codes": [], "details": ""},
    }

class TestFilterDataset(unittest.TestCase):
    def test_offline_replay_dedupe_dpo_and_v1_false_positive_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.jsonl"
            env = OrderSupportEnv()
            t0, _ = env.reset(0)  # partial_cancel_voucher
            ref = reference_solution(t0)
            ref_alt_msg = list(ref[:-1]) + [{"tool": "finish", "args": {"message": "Đã hoàn tiền thành công với lời nhắn khác hoàn toàn."}}]
            # Exploit that passes v1 but fails v2 (skip cancel_item)
            exploit = [ref[0], ref[2], ref[3]]

            records = [
                _make_record(0, 0, [json.dumps(a) for a in ref], fake_v2_pass=False),  # stored flag wrong; replay must pass!
                _make_record(0, 1, [json.dumps(a) for a in ref_alt_msg], fake_v2_pass=True),  # duplicate action sequence
                _make_record(0, 2, [json.dumps(a) for a in exploit], fake_v2_pass=True),  # stored flag tampered; replay must fail v2, pass v1!
            ]
            raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

            stats = filter_and_export(str(raw_path), tmp)
            self.assertEqual(stats["total_rollouts"], 3)
            self.assertEqual(stats["v1_pass"], 3)
            self.assertEqual(stats["v2_pass"], 2)
            self.assertEqual(stats["v1_false_positives_caught_by_v2"], 1)
            self.assertEqual(stats["duplicates_removed"], 1)
            self.assertEqual(stats["unique_kept"], 1)
            self.assertEqual(stats["rejected_count"], 1)
            self.assertEqual(stats["dpo_pairs_count"], 1)
            self.assertEqual(stats["tasks_with_both_pass_and_fail"], 1)

    def test_mixed_models_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.jsonl"
            env = OrderSupportEnv()
            t0, _ = env.reset(0)
            ref = [json.dumps(a) for a in reference_solution(t0)]
            records = [_make_record(0, 0, ref, model="m1"), _make_record(0, 1, ref, model="m2")]
            raw_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                filter_and_export(str(raw_path), tmp)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m unittest tests/test_filter_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.filter_dataset'`

- [ ] **Step 3: Implement `src/filter_dataset.py`**

Implement `canonical_action_hash`, `replay_and_verify`, `filter_and_export`, and CLI `main()`. Compute full `stats.json` breakdown: `provider`, `model`, `temperature`, `num_tasks`, `total_rollouts`, `v1_pass`, `v2_pass`, `v2_pass_rate`, `v1_false_positives_caught_by_v2`, `duplicates_removed`, `unique_kept`, `rejected_count`, `dpo_pairs_count`, `tasks_with_at_least_one_pass`, `tasks_with_both_pass_and_fail`, `tasks_with_zero_pass`, `tasks_all_pass`, `total_api_calls`, `total_prompt_tokens`, `total_completion_tokens`, `by_archetype`, and `failure_reason_counts`.

- [ ] **Step 4: Run full unit test suite**

Run: `python -m unittest discover -s tests -v`
Expected: All tests across `test_env.py`, `test_verifier_and_redteam.py`, `test_llm_client.py`, `test_generate.py`, and `test_filter_dataset.py` PASS (`OK`).

- [ ] **Step 5: Commit**

```bash
git add src/filter_dataset.py tests/test_filter_dataset.py
git commit -m "feat: add offline replay verifier, action deduplicator, and stats exporter"
```

---

### Task 6: Pilot + Full OpenRouter Dataset Run, Submission `README.md`, and `TEAM.md`

**Files:**
- Generate: `dataset/raw_rollouts.jsonl`, `dataset/kept.jsonl`, `dataset/rejected_samples.jsonl`, `dataset/dpo_pairs.jsonl`, `dataset/stats.json`
- Modify: `README.md` (1-page submission README)
- Modify: `TEAM.md` (solo submission for Võ Hồng Lương · `2A202603839` · `L3B`)

**Interfaces:**
- Consumes: CLI commands `python -m src.redteam`, `python -m src.generate`, `python -m src.filter_dataset`, `python -m unittest discover -s tests -v`.
- Produces: Final verified dataset files + audited 1-page `README.md` + filled `TEAM.md`.

- [ ] **Step 1: Verify OpenRouter API key availability & run pilot (5 tasks × 2 rollouts)**

Run: `python -m src.generate --pilot --provider openrouter --model meta-llama/llama-3.1-8b-instruct --temperature 0.7 --output dataset/pilot_rollouts.jsonl`
Run: `python -m src.filter_dataset --input dataset/pilot_rollouts.jsonl --output-dir dataset/pilot_stats`
Expected: 10 pilot rollouts complete cleanly; inspect pilot `v2_pass_rate` and latency. (If model slug is unavailable or $p > 0.75$ / $p = 0$, pick an appropriate cheap small OpenRouter model slug and re-pilot.)

- [ ] **Step 2: Run full dataset generation on chosen single OpenRouter model (target: 25 tasks × 4 rollouts = 100 rollouts)**

Run: `python -m src.generate --provider openrouter --model <chosen-model> --temperature 0.7 --seed-start 0 --num-tasks 25 --rollouts-per-task 4 --output dataset/raw_rollouts.jsonl`
Run: `python -m src.filter_dataset --input dataset/raw_rollouts.jsonl --output-dir dataset`
Expected: `dataset/raw_rollouts.jsonl`, `dataset/kept.jsonl`, `dataset/rejected_samples.jsonl`, `dataset/dpo_pairs.jsonl`, and `dataset/stats.json` written with exact reproducible numbers; remove temporary `dataset/pilot_rollouts.jsonl` / `dataset/pilot_stats` so `dataset/` stays clean.

- [ ] **Step 3: Run red-team audit and full test suite to capture exact verification output**

Run: `python -m src.redteam`
Run: `python -m unittest discover -s tests -v`
Expected: All unit tests PASS; exact red-team table and offline replay stats match `dataset/stats.json`.

- [ ] **Step 4: Write 1-page submission `README.md` and fill `TEAM.md`**

Update `README.md` concisely (1-page format) with:
- Task & Environment overview (`OrderSupportEnv`, 5 archetypes, 7 tools, `reference_solution` 200/200 PASS).
- Verifier design (`v1` vs `v2`) + exact 6-case Red-Team table and real pool `v1`-vs-`v2` discrepancy count.
- Honest dataset metrics copied verbatim from `dataset/stats.json` (`provider: openrouter`, exact model slug, temperature, seed range, total rollouts, PASS/FAIL, dedupe, DPO pairs, pass rate by archetype, token counts) + exact offline reproduction commands (`python -m src.filter_dataset`, `python -m src.redteam`, `python -m unittest discover -s tests -v`).
- Explicit Limitations (unchecked `finish.message` semantics, synthetic Vietnamese catalog templates, fixed 5 policy archetypes, single-model diversity ceiling) + 1-line AI coding assistant disclosure + link to `guide/index.html` and `RUBRIC.md`.

Update `TEAM.md` for solo submission (`VoHongLuong`, `L3B`, `Võ Hồng Lương`, `2A202603839`, section `## VoHongLuong-2A202603839`) with real numbers, file paths, reproduction commands, and AI coding assistant disclosure.

- [ ] **Step 5: Final verification and commit**

Run: `python -m unittest discover -s tests -v`
Run: `python -m src.filter_dataset --input dataset/raw_rollouts.jsonl --output-dir dataset`
Run: `git status`
Verify `.env` is NOT staged/tracked and all stats in `README.md` match `dataset/stats.json` verbatim.
```bash
git add dataset/ README.md TEAM.md
git commit -m "feat: generate verified OpenRouter dataset and complete lab README and TEAM"
```
