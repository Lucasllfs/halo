"""Write the scenarios that have no passing sample yet (from a scored file), for another sampling round.

  python select_unpassed.py --scenarios runs/clean/scenarios.jsonl --scored runs/samples/x.scored.jsonl --out runs/samples/retry.jsonl
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    scored = [json.loads(l) for l in Path(args.scored).read_text().splitlines() if l.strip()]
    seen = {r["scenario_id"] for r in scored}
    passed = {r["scenario_id"] for r in scored if r["metrics"]["pass"]}
    rows = [l for l in Path(args.scenarios).read_text().splitlines()
            if l.strip() and (sid := json.loads(l)["id"]) in seen and sid not in passed]
    Path(args.out).write_text("".join(r + "\n" for r in rows))
    print(json.dumps({"scored_scenarios": len(seen), "passed": len(passed), "retry": len(rows)}))


if __name__ == "__main__":
    main()
