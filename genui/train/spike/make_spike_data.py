"""Builds the S1 spike datasets from the S0 runs (all outputs under genui/data/runs/spike/, which stays out of git).

- sft_toy.jsonl: 100 rows of SFT v0 train, stratified by kind (ui 50, followup 15, replay 15, toolcall 10, text 10).
- sft_full_train.jsonl / sft_full_validation.jsonl: every SFT v0 row, ``tools`` parsed from JSON text to a list,
  to check that Halo's data pipeline loads and renders the whole set.
- grpo_toy.jsonl: offline GRPO groups (prompt, completions, rewards) from scenarios whose first teacher sample failed
  the S0 filters and whose retry passed; reward = the S0 ui_score, 0 when the sample failed.
- dpo_toy.jsonl: preference pairs from the same scenarios: chosen = the passing retry, rejected = the failing first.
  Both keep to prompts without tool turns (see the note at the selection).
- vllm_throughput_requests.jsonl: 192 train-split scenario chats (no system message; the session adds it), the S3
  sampling shape; vllm_ttft_requests.jsonl: 21 train-split requests without tools, so the system prompt is the only
  thing that differs between TTFT variants.

The prompts are what the student sees (the trigger line as system, the request, the tool call and its results).
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

GENUI = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GENUI / "data"))
from assemble_sft import canonical_messages  # noqa: E402
from sample_responses import build_messages  # noqa: E402

RUNS = GENUI / "data" / "runs"
OUT = RUNS / "spike"
TOY_PLAN = {"ui": 50, "followup": 15, "replay": 15, "toolcall": 10, "text": 10}
N_PREF = 48


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def halo_row(row: dict) -> dict:
    tools = row["tools"]
    return {**row, "tools": json.loads(tools) if isinstance(tools, str) else tools}


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows")


def student_prompt(sc: dict, trigger: str) -> list[dict]:
    return canonical_messages(build_messages(sc, trigger))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    train = load(RUNS / "sft_v0" / "train.jsonl")
    by_kind = defaultdict(list)
    for row in train:
        by_kind[row["kind"]].append(row)
    toy = [halo_row(r) for kind, n in TOY_PLAN.items() for r in rng.sample(by_kind[kind], n)]
    rng.shuffle(toy)
    write("sft_toy.jsonl", toy)
    full = {"train": train, "validation": load(RUNS / "sft_v0" / "validation.jsonl")}
    empty = {}
    for rows in full.values():
        for r in rows:
            for k, v in r.items():
                empty.setdefault(k, type(v)())
    for split, rows in full.items():  # every row with every column, as assemble_sft now writes them
        write(f"sft_full_{split}.jsonl", [halo_row({k: r.get(k, e) for k, e in empty.items()}) for r in rows])

    trigger = (GENUI / "prompt" / "trigger.txt").read_text().strip()
    scenarios = {sc["id"]: sc for sc in load(RUNS / "clean" / "scenarios.jsonl")}
    first = {r["scenario_id"]: r for r in load(RUNS / "samples" / "teacher_v1_low_flex.jsonl")}
    retry = {r["scenario_id"]: r for r in load(RUNS / "samples" / "teacher_v1_retry1_low_flex.jsonl")}
    scores = defaultdict(dict)
    for name, path in (("first", "teacher_v1_low_flex.scored.jsonl"), ("retry", "teacher_v1_retry1_low_flex.scored.jsonl")):
        for r in load(RUNS / "samples" / path):
            scores[r["scenario_id"]][name] = r["metrics"]
    pairs = sorted(
        sid
        for sid, s in scores.items()
        if not s.get("first", {}).get("pass", True)
        and s.get("retry", {}).get("pass")
        and sid in scenarios
        and scenarios[sid]["split"] == "train"
        and not (first[sid].get("tool_calls") or retry[sid].get("tool_calls"))
        # uniform message keys: a prompt holding tool turns types the column List(Json), whose rendered strings the
        # preference scripts read back as lists of characters
        and all(set(m) == {"role", "content"} for m in student_prompt(scenarios[sid], trigger))
    )
    chosen_ids = rng.sample(pairs, N_PREF)
    grpo, dpo = [], []
    for sid in chosen_ids:
        prompt = student_prompt(scenarios[sid], trigger)
        tools = scenarios[sid].get("tools") or []
        good = [{"role": "assistant", "content": retry[sid]["content"].strip()}]
        bad = [{"role": "assistant", "content": first[sid]["content"].strip()}]
        reward_good = float(scores[sid]["retry"].get("ui_score", 1.0))
        grpo.append({"id": sid, "prompt": prompt, "tools": tools, "completions": [good, bad], "rewards": [reward_good, 0.0]})
        dpo.append({"id": sid, "prompt": prompt, "tools": tools, "chosen": good, "rejected": bad})
    write("grpo_toy.jsonl", grpo)
    write("dpo_toy.jsonl", dpo)
    print(f"preference source: {len(pairs)} train scenarios with a failed first sample and a passing retry")

    train_sc = [sc for sc in scenarios.values() if sc["split"] == "train"]
    random.Random(1).shuffle(train_sc)  # its own stream: the request sets do not move with the pair selection
    if (OUT / "vllm_throughput_requests.jsonl").exists():  # the measured sets stay as they were measured
        return
    write("vllm_throughput_requests.jsonl",
          [{"id": sc["id"], "messages": build_messages(sc, ""), "tools": sc.get("tools") or []} for sc in train_sc[:192]])
    no_tool = [sc for sc in train_sc[192:] if not sc.get("tools")][:21]
    write("vllm_ttft_requests.jsonl", [{"id": sc["id"], "messages": build_messages(sc, ""), "tools": []} for sc in no_tool])


if __name__ == "__main__":
    main()
