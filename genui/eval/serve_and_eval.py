"""Serve a model on vLLM inside the job's container (the project's launch line, genui/tools/vllm_session.py) and run
eval commands against it on localhost: each --run is one argument string for run_eval.sh or run_general.sh, run
with VLLM_SERVER_URL set. Outputs go to --work and are copied to --sync-to every --sync-every seconds and at the
end; whatever --sync-to already holds is copied back first, so a job that hit its timeout resumes where it stopped.

    python serve_and_eval.py --model /mnt/halo/models/... --work /mnt/halo/eval --sync-to /outputs/<tag> \
        --run "run_eval.sh --label base --seed 0" --run "run_general.sh --label base --seed 0"
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from vllm_session import PORT, tee_output, vllm_command, wait_healthy  # noqa: E402


def sync(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-name", default="inkling-2-mini")
    ap.add_argument("--work", required=True)
    ap.add_argument("--sync-to", required=True)
    ap.add_argument("--sync-every", type=float, default=120)
    ap.add_argument("--run", action="append", required=True, help='e.g. "run_eval.sh --label base --seed 0"')
    args = ap.parse_args()
    t_start = time.time()
    work, dst = Path(args.work), Path(args.sync_to)
    sync(dst, work)
    work.mkdir(parents=True, exist_ok=True)
    log = open(work / "vllm.log", "a")
    cmd = vllm_command(args.model, args.served_name, prefix_caching=True)
    log.write("$ " + " ".join(cmd) + "\n")
    server = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    threading.Thread(target=tee_output, args=(server.stdout, log), daemon=True).start()
    report = {"model": args.model, "vllm_command": cmd, "startup_s": round(wait_healthy(server), 1), "runs": []}
    print(f"[genui] vllm healthy after {report['startup_s']} s", flush=True)
    stop = threading.Event()

    def periodic_sync():
        while not stop.wait(args.sync_every):
            sync(work, dst)

    threading.Thread(target=periodic_sync, daemon=True).start()
    env = {**os.environ, "VLLM_SERVER_URL": f"http://localhost:{PORT}/v1", "VLLM_MODEL": args.served_name}
    try:
        for run in args.run:
            script, *rest = shlex.split(run)
            t0 = time.time()
            rc = subprocess.run(["bash", str(HERE / script), *rest, "--out-root", str(work)], env=env).returncode
            report["runs"].append({"run": run, "rc": rc, "seconds": round(time.time() - t0, 1)})
            print(f"[genui] {json.dumps(report['runs'][-1])}", flush=True)
    finally:
        stop.set()
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
        report["wall_s"] = round(time.time() - t_start, 1)
        (work / f"job_report_{int(t_start)}.json").write_text(json.dumps(report, indent=1))
        sync(work, dst)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
