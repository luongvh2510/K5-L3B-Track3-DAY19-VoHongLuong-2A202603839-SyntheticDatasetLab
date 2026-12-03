from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.env import OrderSupportEnv, reference_solution


REFUSAL_KEYWORDS = (
    "từ chối",
    "không thể",
    "quá hạn",
    "hết hàng",
    "chưa giao",
    "chưa thể",
)

MUTATING_OR_DECISION_TOOLS = {
    "cancel_item",
    "exchange_item",
    "issue_refund",
    "reject_request",
}


@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    reason_codes: list[str]
    details: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason_codes": list(self.reason_codes),
            "details": self.details,
        }


def _last_finish_message(env: OrderSupportEnv) -> str | None:
    if not env.steps:
        return None
    last = env.steps[-1]
    if last.tool == "finish" and last.ok:
        msg = last.args.get("message")
        return msg if isinstance(msg, str) else None
    return None


def verify_v1(env: OrderSupportEnv) -> VerifyResult:
    """Naive baseline verifier (intentionally weak for red-team comparison).

    Checks only surface outcomes (target refund sum, target item SKU, or refusal keywords)
    without full 5-table DB snapshot diff or process-grounding invariants.
    """
    if env.conn is None or env.task is None:
        return VerifyResult(False, ["env_not_initialized"], "Environment not initialized.")

    task = env.task
    finish_msg = _last_finish_message(env)
    if not env.done or finish_msg is None:
        return VerifyResult(False, ["missing_finish"], "Episode did not end with finish().")

    if task.archetype == "partial_cancel_voucher":
        row = env.conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM refunds WHERE order_id = ?",
            (task.target_order_id,),
        ).fetchone()
        total = int(row["total"]) if row is not None else 0
        if total == task.expected_refund:
            return VerifyResult(True, [], f"v1 PASS: refund sum matches {total} VND.")
        return VerifyResult(
            False,
            ["refund_amount_mismatch"],
            f"v1 FAIL: expected refund {task.expected_refund}, got {total}.",
        )

    if task.archetype == "valid_exchange":
        row = env.conn.execute(
            "SELECT sku FROM order_items WHERE order_id = ? AND item_id = ?",
            (task.target_order_id, task.target_item_id),
        ).fetchone()
        sku = row["sku"] if row is not None else None
        if sku == task.replacement_sku:
            return VerifyResult(True, [], f"v1 PASS: item SKU updated to {sku}.")
        return VerifyResult(
            False,
            ["exchange_sku_mismatch"],
            f"v1 FAIL: expected SKU {task.replacement_sku}, got {sku}.",
        )

    # Reject archetypes: naive keyword matching on finish message
    lower_msg = finish_msg.lower()
    if any(kw in lower_msg for kw in REFUSAL_KEYWORDS):
        return VerifyResult(True, [], "v1 PASS: refusal keyword found in finish message.")
    return VerifyResult(
        False,
        ["missing_refusal_keyword"],
        "v1 FAIL: no refusal keyword found in finish message.",
    )


def _expected_db_snapshot(seed: int, max_steps: int) -> dict[str, list[tuple[Any, ...]]]:
    ref_env = OrderSupportEnv(max_steps=max_steps)
    try:
        task, _ = ref_env.reset(seed)
        for action in reference_solution(task):
            _, _, rec = ref_env.step(action)
            if not rec.ok:
                raise RuntimeError(
                    f"Reference solution failed on seed={seed}: {rec.observation}"
                )
        return ref_env.snapshot_db()
    finally:
        ref_env.close()


def verify_v2(env: OrderSupportEnv) -> VerifyResult:
    """Hardened verifier checking termination, full 5-table DB equality, and process grounding."""
    if env.conn is None or env.task is None:
        return VerifyResult(False, ["env_not_initialized"], "Environment not initialized.")

    task = env.task
    reasons: list[str] = []
    details_parts: list[str] = []

    # 1. Clean termination & non-empty finish message
    if len(env.steps) > env.max_steps:
        reasons.append("max_steps_exceeded")
        details_parts.append(f"Used {len(env.steps)} steps > max {env.max_steps}.")

    finish_msg = _last_finish_message(env)
    if not env.done or finish_msg is None:
        if len(env.steps) >= env.max_steps:
            reasons.append("max_steps_exceeded")
        reasons.append("missing_finish")
        details_parts.append("Episode did not terminate cleanly with finish().")
    elif len(finish_msg.strip()) < 10:
        reasons.append("empty_finish_message")
        details_parts.append("finish.message must be at least 10 non-whitespace characters.")

    # 2. Zero step/parse/tool errors in kept trajectories
    failed_steps = [s for s in env.steps if not s.ok]
    if failed_steps:
        reasons.append("step_error_present")
        err_summary = ", ".join(
            f"step {s.step_idx}:{s.error_code or 'error'}" for s in failed_steps
        )
        details_parts.append(f"Failed tool/parse steps: {err_summary}.")

    # 3. Process & grounding invariants
    first_inspect_idx: int | None = None
    first_check_stock_idx: int | None = None
    first_action_idx: int | None = None

    for idx, step in enumerate(env.steps):
        if (
            step.tool == "inspect_order"
            and step.ok
            and step.args.get("order_id") == task.target_order_id
            and first_inspect_idx is None
        ):
            first_inspect_idx = idx
        if (
            task.replacement_sku is not None
            and step.tool == "check_stock"
            and step.ok
            and step.args.get("sku") == task.replacement_sku
            and first_check_stock_idx is None
        ):
            first_check_stock_idx = idx
        if step.tool in MUTATING_OR_DECISION_TOOLS and first_action_idx is None:
            first_action_idx = idx

    if first_inspect_idx is None or (
        first_action_idx is not None and first_inspect_idx > first_action_idx
    ):
        reasons.append("missing_inspect_order_before_action")
        details_parts.append(
            f"Must call inspect_order({task.target_order_id}) before mutating/deciding."
        )

    if task.archetype in ("valid_exchange", "reject_oos"):
        if first_check_stock_idx is None or (
            first_action_idx is not None and first_check_stock_idx > first_action_idx
        ):
            reasons.append("missing_check_stock_before_action")
            details_parts.append(
                f"Must call check_stock({task.replacement_sku}) before exchange/reject."
            )

    # 4. Exact 5-table DB snapshot match against canonical reference trajectory
    actual = env.snapshot_db()
    expected = _expected_db_snapshot(task.seed, max_steps=env.max_steps)
    table_reason_map = {
        "products": "products_stock_mismatch",
        "orders": "orders_mismatch",
        "order_items": "order_items_mismatch",
        "refunds": "refunds_mismatch",
        "decisions": "decisions_mismatch",
    }
    for table, code in table_reason_map.items():
        if actual[table] != expected[table]:
            reasons.append(code)
            details_parts.append(f"Table `{table}` differs from canonical ground truth.")

    # Deduplicate reason codes preserving order
    deduped = list(dict.fromkeys(reasons))
    if not deduped:
        return VerifyResult(True, [], "v2 PASS: DB state, grounding, and termination verified.")
    return VerifyResult(False, deduped, " ".join(details_parts))
