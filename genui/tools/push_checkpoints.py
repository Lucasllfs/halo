"""Runs beside a training job (never inside run_sft.sh): uploads each finished checkpoint of <run dir> to a model repo,
one folder per step, and copies the job's small logs to a bucket folder, so checkpoints can be probed while the run
goes on. A checkpoint is finished once its trainer_state.json exists (Halo writes it last).

    python push_checkpoints.py --run-dir /mnt/halo/genui-sft/run --repo Lucasllfs/inkling-2-mini-openui \
        --prefix sft1 --logs /mnt/halo/genui-sft --sync-to /outputs/<tag> [--once]
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi

LOG_FILES = ("train.log", "config.yaml", "label_check.json", "label_check.log", "dpo_train.log", "dpo_config.yaml",
             "pair_check.json")


def step_of(path: Path) -> int:
    return int(path.name.rsplit("-", 1)[1])


def sweep(api: HfApi, args, pushed: set) -> None:
    for ckpt in sorted(Path(args.run_dir).glob("checkpoint-*"), key=step_of):
        if ckpt.name in pushed or not (ckpt / "trainer_state.json").exists():
            continue
        dest = f"{args.prefix}/{ckpt.name}"
        # PEFT's checkpoint README names the local base path as base_model, which the Hub refuses as card metadata
        api.upload_folder(repo_id=args.repo, folder_path=str(ckpt), path_in_repo=dest, repo_type="model",
                          commit_message=f"{args.prefix}: {ckpt.name}", ignore_patterns=["README.md"])
        pushed.add(ckpt.name)
        print(f"[push] {ckpt} -> {args.repo}/{dest}", flush=True)
    if args.sync_to:
        dst = Path(args.sync_to)
        dst.mkdir(parents=True, exist_ok=True)
        for name in LOG_FILES:
            if (Path(args.logs) / name).exists():
                shutil.copy2(Path(args.logs) / name, dst / name)
        (dst / "pushed.json").write_text(json.dumps(sorted(pushed, key=lambda n: int(n.rsplit("-", 1)[1]))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--sync-to", default=None)
    ap.add_argument("--every", type=float, default=60)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    api = HfApi()
    # a resumed run starts with the checkpoint it resumes from, which the repo already holds
    pushed = {f.split("/")[1] for f in api.list_repo_files(args.repo) if f.startswith(f"{args.prefix}/checkpoint-")}
    while True:
        try:
            sweep(api, args, pushed)
        except Exception as exc:  # a failed upload is retried at the next sweep; the training goes on
            print(f"[push] sweep failed: {type(exc).__name__}: {exc}", flush=True)
            if args.once:
                raise
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
