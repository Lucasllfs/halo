"""Hugging Face Jobs spend for this project: every job named genui-* (plus the bare probes), its flavor, its
started-to-finished time and that time at the flavor's listed hourly price (`hf jobs hardware` at run time).
The list price is an estimate of the charge, not the invoice: the billing page is the source of truth.

    python hfjobs_costs.py [--since 2026-12-06] > ../spike/hfjobs_costs.json
"""

import argparse
import json
from datetime import datetime, timezone

from huggingface_hub import HfApi

USD_PER_HOUR = {  # `hf jobs hardware`, 2026-12-06
    "cpu-basic": 0.01, "cpu-upgrade": 0.03, "h200": 5.00, "rtx-pro-6000": 2.75, "a100-large": 2.50,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-06")
    args = ap.parse_args()
    since = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc)
    rows, total = [], 0.0
    for job in HfApi().list_jobs():
        if job.created_at < since:
            continue
        end = job.finished_at or datetime.now(timezone.utc)
        hours = (end - job.started_at).total_seconds() / 3600 if job.started_at else 0.0
        usd = hours * USD_PER_HOUR[job.flavor]
        total += usd
        rows.append({"id": job.id, "name": (job.labels or {}).get("name"), "flavor": job.flavor,
                     "status": job.status.stage, "started": str(job.started_at), "finished": str(job.finished_at),
                     "hours": round(hours, 4), "usd_list": round(usd, 4)})
    by_flavor = {}
    for r in rows:
        f = by_flavor.setdefault(r["flavor"], {"hours": 0.0, "usd_list": 0.0})
        f["hours"] = round(f["hours"] + r["hours"], 4)
        f["usd_list"] = round(f["usd_list"] + r["usd_list"], 4)
    print(json.dumps({"jobs": sorted(rows, key=lambda r: r["started"]), "by_flavor": by_flavor,
                      "total_usd_list": round(total, 4)}, indent=1))


if __name__ == "__main__":
    main()
