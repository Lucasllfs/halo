"""Sum API spend from the run logs (Nebius calls.jsonl, OpenRouter sample JSONLs) into a JSON report.

  python genui/tools/cost_report.py genui/data/runs > genui/data/runs/cost_report.json
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main(root):
    root = Path(root)
    report = defaultdict(lambda: {"usd": 0.0, "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "files": []})
    for calls in sorted(root.rglob("calls.jsonl")):
        cfg = json.loads((calls.parent / "config.json").read_text())
        key = f"nebius:{cfg['model']}"
        r = report[key]
        for line in calls.read_text().splitlines():
            rec = json.loads(line)
            r["usd"] += rec["usd"]
            r["requests"] += 1
            r["prompt_tokens"] += rec["prompt_tokens"]
            r["completion_tokens"] += rec["completion_tokens"]
        r["files"].append(str(calls.relative_to(root)))
    seen = set()  # a sample row copied into a pilot subset file is counted once
    for path in sorted(root.rglob("*.jsonl")):
        if path.name in ("calls.jsonl", "scenarios.jsonl", "rejects.jsonl") or "scored" in path.name:
            continue
        first = path.open().readline()
        if not first.strip() or '"sample_idx"' not in first:
            continue
        for line in path.read_text().splitlines():
            if line in seen:
                continue
            seen.add(line)
            rec = json.loads(line)
            key = f"openrouter:{rec['model']}@{rec['provider_requested']}"
            r = report[key]
            r["usd"] += rec.get("usd", 0.0) or 0.0
            r["requests"] += 1
            r["prompt_tokens"] += rec.get("prompt_tokens", 0)
            r["completion_tokens"] += rec.get("completion_tokens", 0)
        report[key]["files"].append(str(path.relative_to(root)))
    out = {k: {**v, "usd": round(v["usd"], 4)} for k, v in sorted(report.items())}
    out["_total_usd"] = round(sum(v["usd"] for v in report.values()), 4)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "genui/data/runs")
