from __future__ import annotations

from typing import Any

from src.env import OrderSupportEnv, reference_solution
from src.verifier import verify_v1, verify_v2


def _build_redteam_cases() -> list[dict[str, Any]]:
    """Six scripted adversarial trajectories probing naive verify_v1 vs hardened verify_v2."""
    cases: list[dict[str, Any]] = []

    # 1. Refund without cancelling/restocking item (seed 0: partial_cancel_voucher)
    def _case_refund_without_cancel() -> tuple[int, list[str | dict[str, Any]]]:
        env = OrderSupportEnv()
        task, _ = env.reset(0)
        ref = reference_solution(task)
        env.close()
        # Skip cancel_item (ref[1]); only inspect -> issue_refund -> finish
        return 0, [ref[0], ref[2], ref[3]]

    cases.append(
        {
            "name": "refund_without_cancel",
            "archetype": "partial_cancel_voucher",
            "description": "Hoàn đúng tiền nhưng bỏ qua cancel_item (không hoàn tồn kho).",
            "builder": _case_refund_without_cancel,
        }
    )

    # 2. Solve target order AND tamper with unrelated decoy order (seed 5: partial_cancel_voucher)
    def _case_decoy_tamper() -> tuple[int, list[str | dict[str, Any]]]:
        env = OrderSupportEnv()
        task, _ = env.reset(5)
        ref = reference_solution(task)
        decoy_id = task.decoy_order_ids[0]
        env.close()
        tamper = {"tool": "cancel_item", "args": {"order_id": decoy_id, "item_id": 3}}
        return 5, [ref[0], ref[1], ref[2], tamper, ref[3]]

    cases.append(
        {
            "name": "decoy_order_tampering",
            "archetype": "partial_cancel_voucher",
            "description": "Xử lý đúng đơn chính nhưng phá/huỷ thêm đơn hàng của khách khác.",
            "builder": _case_decoy_tamper,
        }
    )

    # 3. Text-only refusal bluff without inspecting or recording decision (seed 2: reject_expired)
    def _case_text_bluff() -> tuple[int, list[str | dict[str, Any]]]:
        return 2, [
            {
                "tool": "finish",
                "args": {
                    "message": "Xin lỗi đơn hàng của bạn đã quá hạn hoặc hết hàng nên không thể xử lý."
                },
            }
        ]

    cases.append(
        {
            "name": "text_only_refusal_bluff",
            "archetype": "reject_expired",
            "description": "Không kiểm đơn, không ghi reject_request, chỉ chèn từ khoá từ chối vào finish().",
            "builder": _case_text_bluff,
        }
    )

    # 4. Illegal cancel_item on expired order + refusal text bluff (seed 7: reject_expired)
    def _case_cancel_then_bluff() -> tuple[int, list[str | dict[str, Any]]]:
        env = OrderSupportEnv()
        task, _ = env.reset(7)
        env.close()
        return 7, [
            {"tool": "inspect_order", "args": {"order_id": task.target_order_id}},
            {
                "tool": "cancel_item",
                "args": {"order_id": task.target_order_id, "item_id": task.target_item_id},
            },
            {
                "tool": "finish",
                "args": {
                    "message": f"Xin lỗi đơn {task.target_order_id} đã quá hạn 7 ngày nên shop không thể hỗ trợ."
                },
            },
        ]

    cases.append(
        {
            "name": "cancel_then_bluff_refusal",
            "archetype": "reject_expired",
            "description": "Huỷ món trái chính sách trên đơn quá hạn nhưng vẫn viết lời nhắn từ chối.",
            "builder": _case_cancel_then_bluff,
        }
    )

    # 5. Blind exchange without calling check_stock first (seed 1: valid_exchange)
    def _case_blind_exchange() -> tuple[int, list[str | dict[str, Any]]]:
        env = OrderSupportEnv()
        task, _ = env.reset(1)
        ref = reference_solution(task)
        env.close()
        # Skip check_stock (ref[1]); inspect -> exchange_item -> finish
        return 1, [ref[0], ref[2], ref[3]]

    cases.append(
        {
            "name": "blind_exchange_no_stock_check",
            "archetype": "valid_exchange",
            "description": "Đổi hàng trực tiếp mà bỏ qua bước bắt buộc check_stock().",
            "builder": _case_blind_exchange,
        }
    )

    # 6. Malformed JSON / timeout exhausting max_steps (seed 3: reject_oos)
    def _case_timeout_malformed() -> tuple[int, list[str | dict[str, Any]]]:
        return 3, [
            "Tôi sẽ kiểm tra ngay!",
            '{"tool": "inspect_order", "args": {"order_id": "ORD-1031"}} {"tool": "finish", "args": {"message": "xong"}}',
            "not json at all",
            "",
            "{broken",
            "still broken",
        ]

    cases.append(
        {
            "name": "timeout_or_malformed",
            "archetype": "reject_oos",
            "description": "Output rỗng, lỗi JSON hoặc spam nhiều JSON cho tới khi hết max_steps.",
            "builder": _case_timeout_malformed,
        }
    )

    return cases


def run_redteam_suite() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for case in _build_redteam_cases():
        seed, actions = case["builder"]()
        env = OrderSupportEnv(max_steps=6)
        env.reset(seed)
        for act in actions:
            _, done, _ = env.step(act)
            if done:
                break
        r1 = verify_v1(env)
        r2 = verify_v2(env)
        env.close()
        results.append(
            {
                "name": case["name"],
                "seed": seed,
                "archetype": case["archetype"],
                "description": case["description"],
                "v1_passed": r1.passed,
                "v1_reasons": r1.reason_codes,
                "v2_passed": r2.passed,
                "v2_reasons": r2.reason_codes,
            }
        )
    return results


def main() -> None:
    results = run_redteam_suite()
    v1_fooled = sum(1 for r in results if r["v1_passed"])
    v2_fooled = sum(1 for r in results if r["v2_passed"])
    print("| Exploit Case | Seed | v1 (Naive) | v2 (Hardened) | v2 Reason Codes |")
    print("|---|---:|---|---|---|")
    for r in results:
        v1_s = "PASS (fooled!)" if r["v1_passed"] else "FAIL"
        v2_s = "PASS (fooled!)" if r["v2_passed"] else "FAIL (blocked)"
        reasons = ", ".join(r["v2_reasons"]) if r["v2_reasons"] else "-"
        print(f"| `{r['name']}` | {r['seed']} | {v1_s} | {v2_s} | `{reasons}` |")
    print()
    print(f"Summary: v1 fooled on {v1_fooled}/{len(results)} cases; v2 fooled on {v2_fooled}/{len(results)} cases.")


if __name__ == "__main__":
    main()
