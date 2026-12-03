from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

from src.env import OrderSupportEnv
from src.verifier import VerifyResult, verify_v1, verify_v2


def canonical_action_hash(seed: int, steps: list[dict[str, Any]]) -> str:
    """Hash (seed, normalized tool calls) stripping free-text args (finish.message, issue_refund.reason)."""
    normalized: list[dict[str, Any]] = []
    for step in steps:
        tool = step.get("tool")
        args = dict(step.get("args") or {})
        if tool == "finish":
            args.pop("message", None)
        elif tool == "issue_refund":
            args.pop("reason", None)
        normalized.append({"tool": tool, "args": args})
    payload = json.dumps({"seed": seed, "actions": normalized}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def replay_and_verify(record: dict[str, Any]) -> tuple[VerifyResult, VerifyResult, list[dict[str, Any]]]:
    """Deterministically replay recorded raw model outputs on a fresh SQLite environment."""
    max_steps = int(record.get("max_steps") or 6)
    seed = int(record["seed"])
    env = OrderSupportEnv(max_steps=max_steps)
    try:
        env.reset(seed)
        for step in record.get("steps") or []:
            raw = step.get("raw_output", "")
            _, done, _ = env.step(raw)
            if done:
                break
        v1 = verify_v1(env)
        v2 = verify_v2(env)
        replayed_steps = [s.to_dict() for s in env.steps]
        return v1, v2, replayed_steps
    finally:
        env.close()


def filter_and_export(raw_path: str, output_dir: str) -> dict[str, Any]:
    """Offline replay verification, action deduplication, DPO pairing, and stats export."""
    raw_file = Path(raw_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for raw_line in raw_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        records.append(json.loads(line))

    if not records:
        raise ValueError(f"No rollout records found in {raw_file}.")

    # Enforce single-(provider, model) homogeneity
    pairs = {(r.get("provider"), r.get("model")) for r in records}
    if len(pairs) > 1:
        raise ValueError(
            f"Mixed (provider, model) records found in {raw_file}: {sorted(pairs)}. "
            "Each dataset must come from a single provider and model."
        )
    provider, model = next(iter(pairs))
    temperatures = sorted({float(r.get("temperature", 0.0)) for r in records})

    kept_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    v1_pass_count = 0
    v2_pass_count = 0
    v1_fp_caught_by_v2 = 0
    duplicates_removed = 0
    reason_counter: Counter[str] = Counter()

    by_seed_pass: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_seed_fail: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_archetype: dict[str, dict[str, int]] = defaultdict(
        lambda: {"rollouts": 0, "v1_pass": 0, "v2_pass": 0}
    )

    total_api_calls = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for rec in records:
        seed = int(rec["seed"])
        archetype = str(rec.get("archetype", "unknown"))
        v1, v2, replayed_steps = replay_and_verify(rec)

        total_api_calls += int(rec.get("api_calls") or 0)
        total_prompt_tokens += int(rec.get("prompt_tokens") or 0)
        total_completion_tokens += int(rec.get("completion_tokens") or 0)

        arch_stats = by_archetype[archetype]
        arch_stats["rollouts"] += 1
        if v1.passed:
            v1_pass_count += 1
            arch_stats["v1_pass"] += 1
        if v2.passed:
            v2_pass_count += 1
            arch_stats["v2_pass"] += 1

        passed_v1_failed_v2 = v1.passed and not v2.passed
        if passed_v1_failed_v2:
            v1_fp_caught_by_v2 += 1

        action_hash = canonical_action_hash(seed, replayed_steps)
        enriched = {
            "seed": seed,
            "rollout_idx": int(rec["rollout_idx"]),
            "archetype": archetype,
            "target_order_id": rec.get("target_order_id"),
            "provider": provider,
            "model": model,
            "temperature": rec.get("temperature"),
            "action_hash": action_hash,
            "messages": rec.get("messages") or [],
            "steps": replayed_steps,
            "verify_v1": v1.to_dict(),
            "verify_v2": v2.to_dict(),
        }

        if v2.passed:
            by_seed_pass[seed].append(enriched)
            if action_hash in seen_hashes:
                duplicates_removed += 1
            else:
                seen_hashes.add(action_hash)
                kept_records.append(enriched)
        else:
            for code in v2.reason_codes:
                reason_counter[code] += 1
            rej = dict(enriched)
            rej["passed_v1_failed_v2"] = passed_v1_failed_v2
            rejected_records.append(rej)
            by_seed_fail[seed].append(rej)

    # Task-level signal breakdown + DPO pairs (1 pair per seed with both PASS and FAIL)
    all_seeds = sorted({int(r["seed"]) for r in records})
    tasks_ge1_pass = 0
    tasks_both = 0
    tasks_zero_pass = 0
    tasks_all_pass = 0
    dpo_pairs: list[dict[str, Any]] = []

    for seed in all_seeds:
        p_list = by_seed_pass.get(seed, [])
        f_list = by_seed_fail.get(seed, [])
        if p_list:
            tasks_ge1_pass += 1
        if p_list and f_list:
            tasks_both += 1
            chosen = p_list[0]
            rejected = f_list[0]
            prompt_msgs = [m for m in chosen["messages"][:2]]
            dpo_pairs.append(
                {
                    "seed": seed,
                    "archetype": chosen["archetype"],
                    "provider": provider,
                    "model": model,
                    "prompt": prompt_msgs,
                    "chosen_messages": chosen["messages"][2:],
                    "rejected_messages": rejected["messages"][2:],
                    "rejected_reason_codes": rejected["verify_v2"]["reason_codes"],
                }
            )
        elif not p_list:
            tasks_zero_pass += 1
        else:
            tasks_all_pass += 1

    # Write outputs
    (out_dir / "kept.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_records)
        + ("\n" if kept_records else ""),
        encoding="utf-8",
    )
    (out_dir / "rejected_samples.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rejected_records)
        + ("\n" if rejected_records else ""),
        encoding="utf-8",
    )
    (out_dir / "dpo_pairs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_pairs)
        + ("\n" if dpo_pairs else ""),
        encoding="utf-8",
    )

    by_archetype_out: dict[str, dict[str, Any]] = {}
    for arch, d in sorted(by_archetype.items()):
        r_cnt = d["rollouts"]
        by_archetype_out[arch] = {
            "rollouts": r_cnt,
            "v1_pass": d["v1_pass"],
            "v2_pass": d["v2_pass"],
            "v2_pass_rate": round(d["v2_pass"] / r_cnt, 4) if r_cnt else 0.0,
        }

    total_rollouts = len(records)
    stats: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "temperatures": temperatures,
        "seed_range": [min(all_seeds), max(all_seeds)],
        "num_tasks": len(all_seeds),
        "total_rollouts": total_rollouts,
        "v1_pass": v1_pass_count,
        "v1_pass_rate": round(v1_pass_count / total_rollouts, 4),
        "v2_pass": v2_pass_count,
        "v2_pass_rate": round(v2_pass_count / total_rollouts, 4),
        "v1_false_positives_caught_by_v2": v1_fp_caught_by_v2,
        "duplicates_removed": duplicates_removed,
        "unique_kept": len(kept_records),
        "rejected_count": len(rejected_records),
        "dpo_pairs_count": len(dpo_pairs),
        "tasks_with_at_least_one_pass": tasks_ge1_pass,
        "tasks_with_both_pass_and_fail": tasks_both,
        "tasks_with_zero_pass": tasks_zero_pass,
        "tasks_all_pass": tasks_all_pass,
        "total_api_calls": total_api_calls,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "by_archetype": by_archetype_out,
        "failure_reason_counts": dict(reason_counter.most_common()),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay raw rollouts offline, filter with verify_v2, deduplicate, and export stats."
    )
    parser.add_argument("--input", default="dataset/raw_rollouts.jsonl")
    parser.add_argument("--output-dir", default="dataset")
    args = parser.parse_args()

    stats = filter_and_export(args.input, args.output_dir)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
