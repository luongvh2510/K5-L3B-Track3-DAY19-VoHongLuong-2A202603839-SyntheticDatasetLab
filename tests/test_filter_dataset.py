import json
import tempfile
import unittest
from pathlib import Path

from src.env import OrderSupportEnv, reference_solution
from src.filter_dataset import filter_and_export


def _make_record(
    seed,
    rollout_idx,
    raw_outputs,
    provider="openrouter",
    model="m1",
    fake_v2_pass=False,
):
    env = OrderSupportEnv()
    task, prompt = env.reset(seed)
    steps = []
    for raw in raw_outputs:
        _, done, rec = env.step(raw)
        steps.append(rec.to_dict())
        if done:
            break
    env.close()
    return {
        "seed": seed,
        "rollout_idx": rollout_idx,
        "archetype": task.archetype,
        "target_order_id": task.target_order_id,
        "provider": provider,
        "model": model,
        "temperature": 0.7,
        "max_steps": 6,
        "timestamp": "2026-12-03T16:00:00Z",
        "api_calls": len(steps),
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "latency_s": 0.5,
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
            env.close()
            ref = reference_solution(t0)
            ref_alt_msg = list(ref[:-1]) + [
                {
                    "tool": "finish",
                    "args": {
                        "message": "Đã hoàn tiền thành công với lời nhắn khác hoàn toàn."
                    },
                }
            ]
            # Exploit that passes v1 but fails v2 (skip cancel_item)
            exploit = [ref[0], ref[2], ref[3]]

            records = [
                _make_record(0, 0, [json.dumps(a, ensure_ascii=False) for a in ref], fake_v2_pass=False),
                _make_record(0, 1, [json.dumps(a, ensure_ascii=False) for a in ref_alt_msg], fake_v2_pass=True),
                _make_record(0, 2, [json.dumps(a, ensure_ascii=False) for a in exploit], fake_v2_pass=True),
            ]
            raw_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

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

            kept_lines = (Path(tmp) / "kept.jsonl").read_text(encoding="utf-8").strip().splitlines()
            rej_lines = (Path(tmp) / "rejected_samples.jsonl").read_text(encoding="utf-8").strip().splitlines()
            dpo_lines = (Path(tmp) / "dpo_pairs.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(kept_lines), 1)
            self.assertEqual(len(rej_lines), 1)
            self.assertEqual(len(dpo_lines), 1)
            self.assertTrue(json.loads(rej_lines[0])["passed_v1_failed_v2"])

    def test_mixed_models_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.jsonl"
            env = OrderSupportEnv()
            t0, _ = env.reset(0)
            env.close()
            ref = [json.dumps(a, ensure_ascii=False) for a in reference_solution(t0)]
            records = [
                _make_record(0, 0, ref, model="m1"),
                _make_record(0, 1, ref, model="m2"),
            ]
            raw_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                filter_and_export(str(raw_path), tmp)


if __name__ == "__main__":
    unittest.main()
