"""Serve a model on vLLM inside the job's container and run a sampling plan against it on localhost, so the
GPU never waits on the network. Every plan entry is one genui/data/sample_responses.py run (resumable: it skips
the (scenario, sample) pairs its output file already holds). Outputs live in --work and are copied to --sync-to
every --sync-every seconds and at the end; at start, whatever --sync-to already holds is copied back, so a job
that hit its timeout resumes where it stopped. A soft deadline stops sampling before the job's hard timeout.

    python serve_and_sample.py --model /mnt/halo/models/... --plan plan.json --work /mnt/halo/samples \
        --sync-to /outputs/<tag> --deadline-min 170
"""

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vllm_session import PORT, tee_output, vllm_command, wait_healthy  # noqa: E402

SAMPLER = HERE.parent / "data" / "sample_responses.py"


def sync(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-name", default="inkling-2-mini")
    ap.add_argument("--plan", required=True, help="JSON list of sampling entries (see genui/train/sampling/*.json)")
    ap.add_argument("--inputs", required=True, help="directory the plan's scenario and system paths are relative to")
    ap.add_argument("--work", required=True)
    ap.add_argument("--sync-to", required=True)
    ap.add_argument("--sync-every", type=float, default=120)
    ap.add_argument("--deadline-min", type=float, required=True)
    args = ap.parse_args()
    t_start = time.time()
    work, dst, inputs = Path(args.work), Path(args.sync_to), Path(args.inputs)
    work.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        sync(dst, work)

    log = open(work / "vllm.log", "a")
    server = subprocess.Popen(vllm_command(args.model, args.served_name, prefix_caching=True),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    threading.Thread(target=tee_output, args=(server.stdout, log), daemon=True).start()
    report = {"model": args.model, "startup_s": round(wait_healthy(server), 1), "entries": []}
    print(f"[genui] vllm healthy after {report['startup_s']} s", flush=True)

    stop = threading.Event()

    def periodic_sync():
        while not stop.wait(args.sync_every):
            sync(work, dst)

    threading.Thread(target=periodic_sync, daemon=True).start()
    deadline = t_start + args.deadline_min * 60
    try:
        for entry in json.loads(Path(args.plan).read_text()):
            out = work / entry["out"]
            cmd = [sys.executable, str(SAMPLER), "--scenarios", str(inputs / entry["scenarios"]),
                   "--out", str(out), "--base-url", f"http://localhost:{PORT}/v1", "--api-key-env", "VLLM_API_KEY",
                   "--model", args.served_name, "--provider", "local-vllm", "--cap-usd", "1",
                   "--system-label", entry["system_label"], "--n-samples", str(entry["n_samples"]),
                   "--reasoning-effort", entry["reasoning_effort"], "--seed", str(entry["seed"]),
                   "--max-tokens", str(entry.get("max_tokens", 8000)), "--timeout", str(entry.get("timeout", 300)),
                   "--concurrency", str(entry.get("concurrency", 64))]
            if entry.get("system"):
                cmd += ["--system", str(inputs / entry["system"])]
            if not entry.get("declare_tools", True):
                cmd += ["--no-tool-declarations"]
            if entry.get("limit"):
                cmd += ["--limit", str(entry["limit"])]
            remaining = deadline - time.time()
            if remaining < 60:
                report["entries"].append({"out": entry["out"], "skipped": "deadline"})
                continue
            t0 = time.time()
            proc = subprocess.Popen(cmd)
            try:
                rc = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.terminate()
                rc = proc.wait(timeout=60)
            rows = sum(1 for _ in open(out)) if out.exists() else 0
            report["entries"].append({"out": entry["out"], "rc": rc, "seconds": round(time.time() - t0, 1),
                                      "rows_in_file": rows})
            print(f"[genui] {json.dumps(report['entries'][-1])}", flush=True)
    finally:
        stop.set()
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
        report["wall_s"] = round(time.time() - t_start, 1)
        (work / f"report_{int(t_start)}.json").write_text(json.dumps(report, indent=1))
        sync(work, dst)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
