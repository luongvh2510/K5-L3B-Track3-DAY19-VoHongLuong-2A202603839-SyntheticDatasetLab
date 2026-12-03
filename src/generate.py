from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from src.env import OrderSupportEnv, SYSTEM_PROMPT
from src.llm_client import LLMClient
from src.verifier import verify_v1, verify_v2


def run_episode(
    seed: int,
    rollout_idx: int,
    client: Any,
    max_steps: int = 6,
) -> dict[str, Any]:
    """Run one multi-turn rollout on seed and return a JSON-serializable record."""
    env = OrderSupportEnv(max_steps=max_steps)
    try:
        task, user_prompt = env.reset(seed)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        api_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_latency = 0.0

        while not env.done:
            resp = client.chat(messages)
            api_calls += 1
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            total_latency += resp.latency_s

            messages.append({"role": "assistant", "content": resp.content})
            obs, done, _ = env.step(resp.content)
            if not done:
                messages.append(
                    {
                        "role": "user",
                        "content": f"KẾT QUẢ TOOL:\n{obs}\nHãy thực hiện bước tiếp theo (chỉ xuất ĐÚNG MỘT JSON object).",
                    }
                )

        v1 = verify_v1(env)
        v2 = verify_v2(env)
        return {
            "seed": seed,
            "rollout_idx": rollout_idx,
            "archetype": task.archetype,
            "target_order_id": task.target_order_id,
            "provider": client.provider,
            "model": client.model,
            "temperature": client.temperature,
            "max_steps": max_steps,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "api_calls": api_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_s": round(total_latency, 3),
            "messages": messages,
            "steps": [s.to_dict() for s in env.steps],
            "verify_v1": v1.to_dict(),
            "verify_v2": v2.to_dict(),
        }
    finally:
        env.close()


def _load_existing_checkpoint(
    path: Path, expected_provider: str, expected_model: str
) -> set[tuple[int, int]]:
    completed: set[tuple[int, int]] = set()
    if not path.is_file():
        return completed
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        rec = json.loads(line)
        rec_pair = (rec.get("provider"), rec.get("model"))
        if rec_pair != (expected_provider, expected_model):
            raise ValueError(
                f"Cannot resume {path}: line {line_no} belongs to {rec_pair}, "
                f"but current run uses ({expected_provider!r}, {expected_model!r}). "
                f"Use a separate --output file to keep each dataset single-model."
            )
        completed.add((int(rec["seed"]), int(rec["rollout_idx"])))
    return completed


def generate_rollouts(
    client: Any,
    seeds: list[int],
    rollouts_per_task: int,
    output_path: str,
    resume: bool = True,
    delay_s: float = 0.0,
    max_steps: int = 6,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Run rollouts with incremental JSONL checkpointing and single-model guard."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    completed: set[tuple[int, int]] = set()
    if resume:
        completed = _load_existing_checkpoint(out, client.provider, client.model)
    elif out.exists():
        out.unlink()

    new_records: list[dict[str, Any]] = []
    mode = "a" if resume else "w"
    total_planned = len(seeds) * rollouts_per_task
    done_count = len(completed)

    with out.open(mode, encoding="utf-8") as fh:
        for seed in seeds:
            for r_idx in range(rollouts_per_task):
                if (seed, r_idx) in completed:
                    continue
                record = run_episode(
                    seed=seed,
                    rollout_idx=r_idx,
                    client=client,
                    max_steps=max_steps,
                )
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                new_records.append(record)
                done_count += 1
                if verbose:
                    v1_tag = "PASS" if record["verify_v1"]["passed"] else "FAIL"
                    v2_tag = "PASS" if record["verify_v2"]["passed"] else "FAIL"
                    reasons = ",".join(record["verify_v2"]["reason_codes"]) or "-"
                    print(
                        f"[{done_count}/{total_planned}] seed={seed:02d} r={r_idx} "
                        f"({record['archetype']}) v1={v1_tag} v2={v2_tag} "
                        f"calls={record['api_calls']} reasons={reasons}",
                        flush=True,
                    )
                if delay_s > 0:
                    time.sleep(delay_s)

    return new_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate multi-turn OrderSupportEnv rollouts using OpenRouter or Ollama."
    )
    parser.add_argument("--provider", choices=["openrouter", "ollama"], default="openrouter")
    parser.add_argument("--model", default="meta-llama/llama-3.1-8b-instruct")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--pilot", action="store_true", help="Run 5 tasks x 2 rollouts (seeds 0..4).")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=25)
    parser.add_argument("--rollouts-per-task", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument("--output", default="dataset/raw_rollouts.jsonl")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.pilot:
        seeds = list(range(args.seed_start, args.seed_start + 5))
        k = 2
    else:
        seeds = list(range(args.seed_start, args.seed_start + args.num_tasks))
        k = args.rollouts_per_task

    client = LLMClient(
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    print(
        f"Starting generation: provider={client.provider} model={client.model} "
        f"temp={client.temperature} seeds={seeds[0]}..{seeds[-1]} ({len(seeds)} tasks x {k} rollouts) "
        f"-> {args.output}",
        flush=True,
    )
    new_recs = generate_rollouts(
        client=client,
        seeds=seeds,
        rollouts_per_task=k,
        output_path=args.output,
        resume=not args.no_resume,
        delay_s=args.delay,
        max_steps=args.max_steps,
        verbose=True,
    )
    print(f"Done. Wrote {len(new_recs)} new rollouts to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
