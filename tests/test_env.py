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
            {
                "partial_cancel_voucher",
                "valid_exchange",
                "reject_expired",
                "reject_oos",
                "reject_shipping",
            },
        )
        env1.close()
        env2.close()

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
        env.close()

    def test_parse_action_rejects_multiple_json_objects(self):
        raw = (
            '{"tool": "inspect_order", "args": {"order_id": "ORD-1"}}\n'
            '{"tool": "finish", "args": {"message": "done"}}'
        )
        action, err = parse_action(raw)
        self.assertIsNone(action)
        self.assertEqual(err, "multiple_json_objects")

    def test_step_rejects_bad_types_and_bool_or_negative_refund(self):
        env = OrderSupportEnv()
        task, _ = env.reset(0)
        _, done1, rec1 = env.step(
            {
                "tool": "issue_refund",
                "args": {
                    "order_id": task.target_order_id,
                    "item_id": task.target_item_id,
                    "amount": True,
                },
            }
        )
        self.assertFalse(rec1.ok)
        self.assertFalse(done1)

        _, done2, rec2 = env.step(
            {
                "tool": "issue_refund",
                "args": {
                    "order_id": task.target_order_id,
                    "item_id": task.target_item_id,
                    "amount": -10000,
                },
            }
        )
        self.assertFalse(rec2.ok)
        self.assertFalse(done2)

        _, done3, rec3 = env.step(
            {
                "tool": "cancel_item",
                "args": {"order_id": task.target_order_id},
            }
        )
        self.assertFalse(rec3.ok)
        self.assertFalse(done3)
        env.close()

    def test_reference_solution_runs_cleanly_on_200_seeds(self):
        env = OrderSupportEnv()
        for seed in range(200):
            task, _ = env.reset(seed)
            actions = reference_solution(task)
            done = False
            for act in actions:
                _, done, rec = env.step(act)
                self.assertTrue(
                    rec.ok, f"seed={seed} failed step {act}: {rec.observation}"
                )
            self.assertTrue(done, f"seed={seed} did not finish")
        env.close()


if __name__ == "__main__":
    unittest.main()
