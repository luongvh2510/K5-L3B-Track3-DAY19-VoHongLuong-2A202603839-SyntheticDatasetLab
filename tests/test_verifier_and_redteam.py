import unittest

from src.env import OrderSupportEnv, reference_solution
from src.redteam import run_redteam_suite
from src.verifier import verify_v1, verify_v2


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
            env.close()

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
        env.close()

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
        env2.close()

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


if __name__ == "__main__":
    unittest.main()
