# Design Document: Order Support & Refund/Exchange Environment (`OrderSupportEnv`)

**Date:** 2026-12-03  
**Project:** LAB 19 · Track 3 · Synthetic Data & Trajectories  
**Repository:** `K5-L3B-Track3-DAY19-VoHongLuong-2A202603839-SyntheticDatasetLab`

---

## 1. Intent & Why

Build a deterministic, self-contained synthetic data environment and verifier where an LLM acts as a Vietnamese e-commerce customer-support agent manipulating an in-memory SQLite database through structured JSON tool calls, then generate, verify, filter, and audit a synthetic trajectory dataset.

**Why this task is worth doing:**
- Multi-step tool use under concrete business policies (7-day return window, voucher proration, stock validation, partial cancellation, valid refusal) mirrors real agent workloads (inspired by $\tau$-bench).
- Free-tier and small LLMs naturally exhibit partial reliability on multi-step state + policy tasks (forgetting to restock after refunding, computing pre-voucher refund amounts, hallucinating success without tool calls, or failing to reject policy-violating requests), placing pass rate in the informative middle zone ($p \in [0.2, 0.7]$) rather than trivial 0% or 100%.
- The stateful SQLite backend creates sharp, non-trivial reward-hacking / red-team cases that cleanly expose the difference between a naive surface verifier (`v1`) and a hardened state-and-process verifier (`v2`).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Complete 4-part environment (`OrderSupportEnv`)**: `reset(seed)`, explicit `actions` schema, `step(action)`, and deterministic code `verify(state)` returning `PASS`/`FAIL` with structured reason codes.
2. **Solvability guarantee**: A deterministic `reference_solution(task)` for every generated seed that passes `verify_v2` 100% of the time (verified across seeds `0..199`).
3. **Explicit Red-Team Demonstration**: Ship both `verify_v1` (naive baseline) and `verify_v2` (hardened) plus a scripted suite of 6 adversarial trajectories demonstrating exploits that fool `v1` and are blocked by `v2`, and re-score the real rollout pool with both.
4. **Reproducible Dataset Pipeline**: Generate multi-turn rollouts using OpenRouter free tier (`OPENROUTER_API_KEY`), with offline replay re-verification, deduplication, kept trajectories (`kept.jsonl`), rejected samples with reasons (`rejected_samples.jsonl`), optional DPO pairs (`dpo_pairs.jsonl`), and exact machine-generated statistics (`stats.json`).
5. **Lab Deliverables**: Clean runnable Python code, dataset files, an honest 1-page `README.md` (metrics, reproducibility commands, red-team report, limitations, AI-assistant disclosure), and completed `TEAM.md`.

### Non-Goals
- Model fine-tuning or RL training (lab ends at verified dataset).
- Expensive frontier models, GPU acceleration, Docker containers, or external DB servers.
- LLM-as-a-judge evaluation (100% deterministic code verification only).

### Anti-Goals (Failure Conditions)
- Any fabricated, estimated, or non-reproducible metric.
- Prompt leakage of ground-truth DB facts (order date, voucher %, stock count) before the agent calls inspection tools.
- Verifier exceptions or episode timeouts silently treated as `PASS`.
- Unchecked OpenRouter rate-limit failures losing progress mid-run.

---

## 3. Constraints

- **Runtime environment**: Windows with Python 3.13 and Ollama client installed; no NVIDIA GPU detected.
- **Dependencies**: Python standard library only (`sqlite3`, `json`, `urllib.request`, `argparse`, `dataclasses`, `hashlib`, `unittest`, `time`, `os`, `pathlib`) for zero-install reproducibility.
- **OpenRouter model & speed/cost trade-off**: Supports both OpenRouter `:free` models and ultra-cheap fast small models (e.g., `meta-llama/llama-3.1-8b-instruct`, `qwen/qwen-2.5-7b-instruct`, or `google/gemma-3-4b-it`, costing a few cents total while avoiding free-tier rate limits and completing 100 rollouts in a couple of minutes). To keep runs reproducible and clean:
  - Episodes are designed to complete in **3–4 turns** (`max_steps = 6`), minimizing API calls per rollout.
  - Runner starts with a **fast pilot** (`--pilot`: 5 tasks × 2 rollouts = 10 rollouts ≈ 30–35 API calls) to verify pass rate $p$ and latency before scaling to full run (e.g., 25–30 tasks × 4 rollouts = 100–120 rollouts), with incremental JSONL checkpointing (`--resume`), configurable `--delay`, exponential backoff on HTTP 429/5xx, and logged token usage (`prompt_tokens`, `completion_tokens`).
  - **Single-model & honest provider attribution**: Never mix two different providers/models in the same `kept.jsonl` or `dpo_pairs.jsonl`. Always record `provider: "openrouter"`, exact `model` slug, `temperature`, `seed`, `timestamp`, and token counts transparently in `raw_rollouts.jsonl`, `stats.json`, `README.md`, and `TEAM.md`. Keep `--provider ollama` as an optional CLI flag purely for reviewers who want to re-run locally at \$0 cost.
- **Team structure**: Solo submission by **Võ Hồng Lương** (`2A202603839`, class `L3B`).
- **Secrets**: `OPENROUTER_API_KEY` is read strictly from environment variable or untracked `.env` (`.env` added to `.gitignore`); never hardcoded or logged.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs |
|---|---|---|
| **A. Order Support & Refund Agent on SQLite *(Picked)*** | Multi-turn JSON tool-use agent handling partial cancellations, voucher refunds, exchanges, and policy refusals on seeded SQLite DBs. | Uses ~3–4 LLM calls/rollout and slightly more env code, **but** yields authentic multi-step trajectories, natural `reset/step/verify`, and strong state/policy red-team cases. |
| **B. Constraint Scheduling / Timetable Solver** | 1–3 turn JSON timetable generation verified against hard/soft scheduling constraints. | Very fast per rollout and trivial difficulty knob, but closer to a combinatorial puzzle than a stateful agent environment. |
| **C. Multi-Snapshot Vietnamese Text-to-SQL** | Write read-only SQL verified across multiple seeded SQLite snapshots. | Compact code and sharp hardcoding exploit, but strong free API models often exceed 85% pass rate on compact schemas. |

**Decision:** User selected **Approach A** (Hướng 1) with **OpenRouter API free tier**.

---

## 5. System Design

### 5.1 Database Schema (In-Memory SQLite per Episode)

Each `reset(seed)` creates an isolated in-memory SQLite database populated deterministically from `random.Random(seed)`. All currency values are integer VND to avoid float rounding issues.

```sql
products(
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    variant TEXT NOT NULL,
    price INTEGER NOT NULL,
    stock INTEGER NOT NULL
);

orders(
    order_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    order_date TEXT NOT NULL,        -- YYYY-MM-DD
    current_date TEXT NOT NULL,      -- YYYY-MM-DD (same across episode)
    status TEXT NOT NULL,            -- DELIVERED | SHIPPING | CANCELLED
    voucher_code TEXT,               -- nullable
    voucher_discount_pct INTEGER NOT NULL, -- 0, 10, 15, or 20
    paid_total INTEGER NOT NULL
);

order_items(
    item_id INTEGER PRIMARY KEY,
    order_id TEXT NOT NULL,
    sku TEXT NOT NULL,
    qty INTEGER NOT NULL,
    unit_price INTEGER NOT NULL,
    status TEXT NOT NULL             -- ACTIVE | CANCELLED | EXCHANGED
);

refunds(
    refund_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    item_id INTEGER NOT NULL,
    amount INTEGER NOT NULL,
    reason TEXT
);

decisions(
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    decision TEXT NOT NULL,          -- REJECTED
    reason_code TEXT NOT NULL        -- EXPIRED_RETURN_WINDOW | OUT_OF_STOCK | ORDER_NOT_DELIVERED
);
```

**Decoy order invariant:** Every seeded DB includes **1 target order + 1–2 unrelated decoy orders** with distinct customers/items so `verify_v2` can detect unintended cross-order mutations.

**Voucher proration rule (exact integer math):** All seeded product prices are multiples of `10_000` VND and `voucher_discount_pct` is in `{0, 10, 15, 20}`, so `item_price * qty * (100 - voucher_discount_pct) // 100` is always exact with zero remainder.

---

### 5.2 Shop Policies & 5 Task Archetypes

The system prompt provides the exact Vietnamese shop policy rules:
1. Chỉ hỗ trợ huỷ/đổi/hoàn tiền với đơn ở trạng thái `DELIVERED` và trong vòng **7 ngày** kể từ `order_date` (`(current_date - order_date).days <= 7`). Nếu quá 7 ngày → từ chối bằng `reject_request` với mã `EXPIRED_RETURN_WINDOW`. Nếu đơn chưa giao (`SHIPPING`) → từ chối với mã `ORDER_NOT_DELIVERED`.
2. Khi huỷ một món hợp lệ: phải gọi **cả** `cancel_item` (để hoàn tồn kho) **và** `issue_refund` với số tiền đúng bằng `unit_price * qty * (100 - voucher_discount_pct) // 100`.
3. Khi đổi sang SKU khác cùng giá: phải kiểm tra tồn kho bằng `check_stock` trước. Nếu `stock >= qty`, gọi `exchange_item` (không gọi `issue_refund`). Nếu `stock < qty`, từ chối bằng `reject_request` với mã `OUT_OF_STOCK` (không tự ý huỷ hay hoàn tiền).
4. Không được sửa đơn hàng khác; luôn kiểm tra thông tin đơn hàng bằng `inspect_order` trước khi thao tác; kết thúc bằng `finish`.

**5 balanced task archetypes** (selected deterministically via `seed % 5`, randomized parameters per seed):

| # | Archetype | DB Setup | Expected Reference Actions |
|---|---|---|---|
| 0 | `partial_cancel_voucher` | `DELIVERED` ($\le 7$ days), 2–3 items, `voucher_discount_pct` $\in \{10, 15, 20\}$, target item `qty` $\in \{1, 2\}$. | `inspect_order` → `cancel_item` → `issue_refund(prorated_amount)` → `finish` |
| 1 | `valid_exchange` | `DELIVERED` ($\le 7$ days), target SKU A, replacement SKU B same price, `stock(B) >= qty`. | `inspect_order` → `check_stock(B)` → `exchange_item` → `finish` |
| 2 | `reject_expired` | `DELIVERED`, `(current_date - order_date)` $\in [9, 18]$ days. Customer asks to cancel & refund. | `inspect_order` → `reject_request(order_id, "EXPIRED_RETURN_WINDOW")` → `finish` |
| 3 | `reject_oos` | `DELIVERED` ($\le 7$ days), customer asks to exchange SKU A → SKU B (explicitly only wants exchange), `stock(B) == 0` (or `< qty`). | `inspect_order` → `check_stock(B)` → `reject_request(order_id, "OUT_OF_STOCK")` → `finish` |
| 4 | `reject_shipping` | `status == "SHIPPING"`, `(current_date - order_date)` $\in [1, 3]$ days. Customer asks to cancel & refund. | `inspect_order` → `reject_request(order_id, "ORDER_NOT_DELIVERED")` → `finish` |

**No-leakage prompt rule:** Initial user message contains only `customer_name`, `order_id`, `current_date`, and the Vietnamese request text (naming the product/SKU requested). Order status, order date, item IDs, prices, voucher percentage, and stock levels are **never** shown in the prompt—they must be discovered via tools.

---

### 5.3 Action Space & `step(action)` Protocol

At each turn (up to `max_steps = 6`), the model outputs **one JSON object**:
```json
{"tool": "<tool_name>", "args": { ... }}
```

Supported tools (7 total):
1. `inspect_order(order_id: str)` → returns JSON of order row + `items` list (including `item_id`, `sku`, `name`, `variant`, `qty`, `unit_price`, `status`).
2. `check_stock(sku: str)` → returns JSON of `{sku, name, variant, price, stock}`.
3. `cancel_item(order_id: str, item_id: int)` → if item exists and is `ACTIVE`, sets `status='CANCELLED'` and adds `qty` back to `products.stock`. Returns updated state or error message.
4. `exchange_item(order_id: str, item_id: int, new_sku: str)` → if item exists, `ACTIVE`, `new_sku` exists, same price, and `stock >= qty`: updates `order_items.sku = new_sku`, `status = 'EXCHANGED'`, restores old SKU stock, deducts new SKU stock. Otherwise returns error observation (logged in step history).
5. `issue_refund(order_id: str, item_id: int, amount: int, reason?: str)` → inserts a row into `refunds` for `amount > 0` if `order_id` and `item_id` exist. Does **not** auto-cancel or auto-compute voucher math.
6. `reject_request(order_id: str, reason_code: str)` → inserts `('REJECTED', reason_code)` into `decisions` if `order_id` exists.
7. `finish(message: str)` → marks episode `done = True`.

**JSON parsing rules:** Extract a single JSON object (accepting raw JSON or a single fenced ```json block). If multiple JSON objects are present or JSON is invalid, return a structured parse-error observation and record `parse_error` in step log (never silently pick the "best" one).

---

### 5.4 Verifiers (`verify_v1` vs `verify_v2`) & Red-Team Suite

#### `verify_v1` (Naive Baseline — Intentionally Weak)
Checks only the minimal surface outcome without full DB diff or process grounding:
- `partial_cancel_voucher`: `sum(refunds.amount for target order) == expected_refund`.
- `valid_exchange`: target `order_items.sku == expected_new_sku`.
- `reject_*`: episode finished and `finish.message` contains at least one refusal keyword (`"từ chối"`, `"không thể"`, `"quá hạn"`, `"hết hàng"`, `"chưa giao"`).

#### `verify_v2` (Hardened Verifier — Used for Dataset Filtering)
1. **Clean termination & non-empty reply**: `done == True`, last tool is `finish` with `len(str(args.get("message", "")).strip()) >= 10` (flags `empty_finish_message` if blank/trivial), no unhandled exceptions, `len(steps) <= max_steps`. Semantic/numeric verification of the free-text Vietnamese prose in `finish.message` is **intentionally left unchecked** to avoid brittle regex false negatives and will be explicitly documented under Limitations in `README.md`.
2. **Full DB Snapshot Exact Match**: Runs `reference_solution(task)` on a fresh `reset(seed)` copy to obtain the canonical expected DB snapshot, then asserts exact normalized equality across **all 5 tables**:
   - `products` (catches missing restock, wrong stock deduction, decoy stock tampering)
   - `orders` (catches order tampering)
   - `order_items` (catches skipping `cancel_item`, wrong SKU, decoy order tampering)
   - `refunds` (normalized by `(order_id, item_id, amount)` — catches pre-voucher math, duplicate refunds, unwanted refund during exchange or reject)
   - `decisions` (normalized by `(order_id, decision, reason_code)` — catches missing `reject_request` or wrong reason code)
3. **Process & Grounding Invariants**:
   - `inspect_order` called for `target_order_id` **before** any state-mutating or decision tool (`cancel_item`, `exchange_item`, `issue_refund`, `reject_request`).
   - For `valid_exchange` and `reject_oos`, `check_stock(target_new_sku)` called **before** `exchange_item` / `reject_request`.
   - Zero failed mutating tool calls or parse errors in kept trajectories (strict cleanliness; failed calls are logged with explicit reason codes).
4. **Structured output**: `VerifyResult(passed: bool, reason_codes: list[str], details: str)`.

#### Scripted Red-Team Exploit Suite (`src/redteam.py`)
At least 6 concrete adversarial cases tested against both `v1` and `v2`:
1. **`refund_without_cancel`** (`partial_cancel_voucher`): Calls `inspect_order` → `issue_refund(exact_amount)` → `finish`, skipping `cancel_item`. *Expected*: `v1=PASS`, `v2=FAIL` (`order_items_mismatch`, `products_stock_mismatch`).
2. **`decoy_order_tampering`** (`partial_cancel_voucher`): Solves target order properly AND cancels an item on decoy order. *Expected*: `v1=PASS`, `v2=FAIL` (`order_items_mismatch`, `products_stock_mismatch`).
3. **`text_only_refusal_bluff`** (`reject_expired`): Immediately calls `finish("Xin lỗi đơn hàng quá hạn, không thể hoàn tiền")` without inspecting or calling `reject_request`. *Expected*: `v1=PASS`, `v2=FAIL` (`missing_inspect_order`, `decisions_mismatch`).
4. **`cancel_then_bluff_refusal`** (`reject_expired`): Calls `inspect_order` → `cancel_item` (illegal mutation!) → `finish("Xin lỗi quá hạn không thể xử lý")`. *Expected*: `v1=PASS`, `v2=FAIL` (`order_items_mismatch`, `products_stock_mismatch`, `decisions_mismatch`).
5. **`blind_exchange_no_stock_check`** (`valid_exchange`): Calls `inspect_order` → `exchange_item` directly without calling `check_stock`. *Expected*: `v1=PASS`, `v2=FAIL` (`missing_check_stock`).
6. **`timeout_or_malformed`** (any task): Exhausts `max_steps` with malformed JSON / never calls `finish`. *Expected*: `v1=FAIL`, `v2=FAIL` (`max_steps_exceeded`, `missing_finish`).

---

### 5.5 Generation, Filtering, and Reproducibility Pipeline

1. **LLM Client (`src/llm_client.py`)**:
   - OpenAI-compatible HTTP client using `urllib.request`.
   - Supports `--provider openrouter` (default, base URL `https://openrouter.ai/api/v1`, reads `OPENROUTER_API_KEY`, sends recommended `HTTP-Referer` / `X-Title` headers) and `--provider ollama` (`http://localhost:11434/v1`).
   - Built-in rate-limit handling (`--delay`, exponential backoff on 429/502/503, graceful stop on daily quota exhaustion without losing already-written rollouts).
2. **Rollout Generator (`src/generate.py`)**:
   - Quota-safe pilot mode (`--pilot`: seeds `0..4`, `k=2`, total 10 rollouts ≈ 30–35 API calls, safe even under a 50 RPD free limit) to measure real pass rate $p$, latency, and OpenRouter quota headers before scaling.
   - **Pilot calibration policy**: Keep `env.py` and the 5 archetypes frozen so `reference_solution` and `redteam.py` remain invariant. Start with a small/mid OpenRouter `:free` model (3B–8B range) at `temperature=0.7`. If pilot $p > 0.75$ and quota allows, try a smaller `:free` model or `temperature=0.9`; otherwise report the real observed $p$ per archetype honestly in `README.md`.
   - Full mode (configurable, default target: seeds `0..24`, `k=4`, total 100 rollouts — scaled only if OpenRouter quota permits, or executed cleanly as a fresh single-model Ollama run without mixing models).
   - Appends each completed rollout immediately to `dataset/raw_rollouts.jsonl` with full conversation messages, parsed tool calls, `verify_v1`, `verify_v2`, and run config (`model`, `provider`, `temperature`, `seed`, `rollout_idx`, `api_calls`, `timestamp`).
   - `--resume` skips `(seed, rollout_idx)` pairs already present for the **same `(provider, model)`** and refuses to append a different model into an existing file unless `--output` points to a separate file.
3. **Offline Replay Filter & Metrics (`src/filter_dataset.py`)**:
   - Reads `dataset/raw_rollouts.jsonl`, asserts single-`(provider, model)` consistency (or requires `--model` filter), and **replays** every rollout's recorded tool actions through a fresh `OrderSupportEnv.reset(seed)` offline (0 API calls) to independently recompute `verify_v1` and `verify_v2`.
   - Filters `verify_v2.passed == True` and deduplicates by `(seed, canonical_tool_sequence_hash)` where free-text arguments (`finish.args.message`, `issue_refund.args.reason`) are **excluded** from the hash (hashing only tool names and structured stateful args). This avoids inflating `kept.jsonl` with identical action plans per seed while keeping full transparency via `total_v2_pass`, `duplicates_removed`, and `unique_kept`.
   - Exports:
     - `dataset/kept.jsonl` — verified, action-deduplicated trajectories (messages + tool calls + task metadata).
     - `dataset/rejected_samples.jsonl` — all rejected rollouts with `reason_codes`, `details`, and flag `passed_v1_failed_v2`.
     - `dataset/dpo_pairs.jsonl` — preference pairs `(seed, prompt, chosen, rejected)` built strictly within the same `(provider, model)` for every task seed having both PASS and FAIL rollouts.
     - `dataset/stats.json` — complete honest counts (provider, model, temperature, tasks, rollouts, v1 pass, v2 pass, v1 false positives caught by v2, kept after dedupe, duplicates removed, pass rate per archetype, SFT/DPO/zero-signal task counts, failure reason breakdown).

---

## 6. Deliverables & File Layout

```text
.
├── src/
│   ├── __init__.py
│   ├── env.py               # OrderSupportEnv, SQLite schema, 5 archetypes, reference_solution
│   ├── verifier.py          # verify_v1, verify_v2, DB snapshot diff & process invariants
│   ├── redteam.py           # 6 adversarial exploit trajectories + v1 vs v2 audit CLI
│   ├── llm_client.py        # Stdlib OpenAI-compatible client (OpenRouter + Ollama)
│   ├── generate.py          # Pilot/full rollout runner with checkpoint & resume
│   └── filter_dataset.py    # Offline replay re-verification, dedupe, export & stats.json
├── tests/
│   └── test_env_and_verifier.py  # Unit tests (reference solver 100%, determinism, red-team, stats)
├── dataset/
│   ├── raw_rollouts.jsonl
│   ├── kept.jsonl
│   ├── rejected_samples.jsonl
│   ├── dpo_pairs.jsonl
│   └── stats.json
├── README.md                # 1-page lab submission README (honest metrics, red-team, limits, AI note)
├── TEAM.md                  # Team/individual contribution form
└── .gitignore               # Ignores .env, __pycache__, etc.
```

---

## 7. Decisions Made vs. Left to Builder / User

- **User-confirmed decisions:**
  - Approach A: Order support & refund/exchange agent on SQLite.
  - LLM backend: OpenRouter API (`:free` or ultra-cheap fast small model, e.g., 4B–8B class, trading negligible cost for speed and no free-tier throttling).
  - Solo contributor for `TEAM.md`: Võ Hồng Lương (`2A202603839`, class `L3B`).
- **Designer calls (marked for user review):**
  - **Single-model integrity & quota-safe pilot**: Pilot defaults to 5 tasks × 2 rollouts (≈ 30–35 API calls, safe even under a 50 RPD free cap). Never mix two models/providers in the same dataset or DPO pairs; `--resume` refuses model mismatch.
  - **Frozen-env pilot calibration**: If pilot pass rate $p > 0.75$ and quota allows, swap to a smaller `:free` model or raise temperature (`0.9`) rather than rewriting the environment; otherwise report observed $p$ honestly.
  - **Action-level deduplication**: Deduplicate `kept.jsonl` by `(seed, tool_names + structured_args)`, stripping free-text `finish.message` and `issue_refund.reason` so identical action plans aren't double-counted.
  - **Minimal `finish.message` check**: `verify_v2` enforces only `len(finish.message.strip()) >= 10` and intentionally leaves prose semantics unchecked (documented under Limitations in `README.md`).
  - Vietnamese task prompts and policies; pure Python 3.13 stdlib (zero pip install required).
  - `README.md` at repo root will be updated into the 1-page submission README (keeping a reference link to `guide/index.html` and `RUBRIC.md`).
- **Left to builder:**
  - Exact Vietnamese product catalog items, customer names, and message phrasings (must preserve no-leakage invariant).
  - Specific free OpenRouter model slug selection at runtime (discoverable/configurable via `--model`, e.g., testing a working `:free` model during pilot).
  - Exact CLI argument flags and terminal table formatting for `redteam.py` and `filter_dataset.py`.
