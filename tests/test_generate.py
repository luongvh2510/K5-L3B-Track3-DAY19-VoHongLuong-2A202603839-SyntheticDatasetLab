import json
import tempfile
import unittest
from pathlib import Path

from src.env import OrderSupportEnv, reference_solution
from src.generate import generate_rollouts
from src.llm_client import LLMResponse


class _FakeClient:
    def __init__(self, provider="openrouter", model="fake-8b", temperature=0.7):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self._queue: list[str] = []

    def queue_actions(self, actions):
        self._queue.extend(json.dumps(a, ensure_ascii=False) for a in actions)

    def chat(self, messages):
        content = self._queue.pop(0)
        return LLMResponse(
            content=content,
            prompt_tokens=50,
            completion_tokens=20,
            total_tokens=70,
            latency_s=0.01,
            raw_model=self.model,
        )


class TestGenerate(unittest.TestCase):
    def test_checkpoint_and_resume_skips_completed_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "raw.jsonl")
            env = OrderSupportEnv()
            t0, _ = env.reset(0)
            t1, _ = env.reset(1)
            env.close()

            c1 = _FakeClient()
            c1.queue_actions(reference_solution(t0))
            recs1 = generate_rollouts(
                c1, seeds=[0], rollouts_per_task=1, output_path=out, resume=True
            )
            self.assertEqual(len(recs1), 1)
            self.assertTrue(recs1[0]["verify_v2"]["passed"])
            self.assertEqual(recs1[0]["provider"], "openrouter")

            # Resume with seeds [0, 1] should only execute seed 1
            c2 = _FakeClient()
            c2.queue_actions(reference_solution(t1))
            recs2 = generate_rollouts(
                c2, seeds=[0, 1], rollouts_per_task=1, output_path=out, resume=True
            )
            self.assertEqual(len(recs2), 1)
            self.assertEqual(recs2[0]["seed"], 1)
            lines = Path(out).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_resume_refuses_model_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "raw.jsonl")
            env = OrderSupportEnv()
            t0, _ = env.reset(0)
            env.close()

            c1 = _FakeClient(model="model-a")
            c1.queue_actions(reference_solution(t0))
            generate_rollouts(
                c1, seeds=[0], rollouts_per_task=1, output_path=out, resume=True
            )

            c2 = _FakeClient(model="model-b")
            with self.assertRaises(ValueError):
                generate_rollouts(
                    c2, seeds=[0, 1], rollouts_per_task=1, output_path=out, resume=True
                )


if __name__ == "__main__":
    unittest.main()
