"""Hugging Face Jobs launcher for the genui GPU work (the same in-container scripts the Modal launchers run).

Stages a minimal copy of genui/ (code, configs, prompts, the spike data) that `hf jobs run` uploads and mounts
read-only at /genui, and mounts the private bucket Lucasllfs/genui-runs at /outputs. Each job works on the local
disk under /mnt/halo (the layout the configs name) and copies its small outputs to /outputs/<tag>/ at the end.
Needs HF_TOKEN in the environment (source the repo .env); the token is passed as a job secret, never printed.

    python hfjobs.py halo --tag halo_spike_1               # Halo pipeline: SFT, merge tests, HF log-probs, DPO, GRPO
    python hfjobs.py vllm --tag vllm_base_1 --spec train/spike/vllm_base_session.json
    python hfjobs.py vllm --tag vllm_merged_1 --spec train/spike/vllm_merged_session.json --adapter halo_spike_1/sft_toy/checkpoint-20
    python hfjobs.py sample --tag samp_pilot --plan train/sampling/s1_pilot.json --flavor rtx-pro-6000 --deadline-min 40
"""

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path

GENUI = Path(__file__).resolve().parents[1]
STAGE = GENUI / "data" / "runs" / "hfjobs_stage"
BUCKET = "hf://buckets/Lucasllfs/genui-runs"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
MODEL_DIR = "/mnt/halo/models/Inkling-2-Mini-fcd43a42"

# The largest local mount (not the bucket, not the staged code) becomes /mnt/halo.
WORKDIR = r"""
W=$(df -P -B1 2>/dev/null | awk 'NR>1 && $6 !~ "^/(proc|sys|dev|etc|outputs|genui)" {print $4" "$6}' | sort -rn | head -1 | cut -d" " -f2)
mkdir -p "$W/genui-work" /mnt && ln -sfn "$W/genui-work" /mnt/halo
echo "[genui] work dir $W/genui-work"; df -h "$W" | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"""
FETCH = f"""
python3 -c "from huggingface_hub import snapshot_download as s; s('{MODEL_ID}', revision='{MODEL_REV}', local_dir='{MODEL_DIR}', max_workers=16)"
"""


def stage() -> Path:
    """Copies what the jobs read into STAGE (outside git: genui/data/runs is ignored)."""
    shutil.rmtree(STAGE, ignore_errors=True)
    files = {
        "train/spike_tasks.py": "train/spike_tasks.py",
        "tools/merge_attn_lora.py": "tools/merge_attn_lora.py",
        "tools/vllm_session.py": "tools/vllm_session.py",
        "tools/inkling2_mini_attn_name_map.json": "tools/inkling2_mini_attn_name_map.json",
    }
    for src, dst in files.items():
        (STAGE / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(GENUI / src, STAGE / dst)
    shutil.copytree(GENUI / "train" / "spike", STAGE / "train" / "spike", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(GENUI / "prompt", STAGE / "prompt")
    spike = GENUI / "data" / "runs" / "spike"
    for name in ("sft_toy", "dpo_toy", "grpo_toy"):
        (STAGE / "data" / "spike" / name).mkdir(parents=True)
        shutil.copy2(spike / f"{name}.jsonl", STAGE / "data" / "spike" / name / "train.jsonl")
    for name in ("logprob_prompts.json", "vllm_throughput_requests.jsonl", "vllm_ttft_requests.jsonl"):
        shutil.copy2(spike / name, STAGE / "data" / "spike" / name)
    shutil.copy2(GENUI / "tools" / "serve_and_sample.py", STAGE / "tools" / "serve_and_sample.py")
    shutil.copy2(GENUI / "data" / "sample_responses.py", STAGE / "data" / "sample_responses.py")
    shutil.copytree(GENUI / "train" / "sampling", STAGE / "train" / "sampling")
    return STAGE


def stage_eval() -> None:
    """The eval code under /genui/eval, with the files it imports from data/, the render probe and the frozen prompts."""
    shutil.copytree(GENUI / "eval", STAGE / "eval", ignore=shutil.ignore_patterns("__pycache__", ".deps", "runs", "results"))
    for name in ("render_probe.py", "render_probe.sh"):
        shutil.copy2(GENUI / "tools" / name, STAGE / "tools" / name)
    for name in ("families.yaml", "sample_responses.py"):
        shutil.copy2(GENUI / "data" / name, STAGE / "data" / name)


def eval_script(tag: str, runs: list[str], model_dir: str) -> str:
    run_args = " ".join(f"--run {shlex.quote(r)}" for r in runs)
    return f"""set -x
{WORKDIR}
cp -r /genui /mnt/halo/genui && export GENUI_EVAL_DEPS=/mnt/halo/eval_deps
{FETCH}
python3 /mnt/halo/genui/eval/serve_and_eval.py --model {model_dir} --work /mnt/halo/eval/{tag} --sync-to /outputs/{tag} {run_args}
"""


def stage_inputs(src: Path) -> None:
    """The sampling plan's scenario files, beside the frozen prompts, under /genui/inputs."""
    (STAGE / "inputs").mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.jsonl"):
        shutil.copy2(f, STAGE / "inputs" / f.name)
    shutil.copytree(GENUI / "prompt", STAGE / "inputs" / "prompt")


def submit(name: str, image: str, script: str, flavor: str, timeout: str, dry_run: bool) -> None:
    cmd = [
        str(GENUI / ".venv" / "bin" / "hf"), "jobs", "run", "--detach", "--name", name, "--flavor", flavor,
        "--timeout", timeout, "--secrets", "HF_TOKEN",
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "-e", "HF_HOME=/mnt/halo/hf",
        "-e", "HF_DATASETS_CACHE=/mnt/halo/hf/datasets", "-e", "HALO_DATA_ROOT=/mnt/halo",
        "-v", f"{STAGE}:/genui:ro", "-v", f"{BUCKET}:/outputs",
        image, "--", "bash", "-c", script,
    ]
    if dry_run:
        cmd.insert(3, "--dry-run")
        cmd.remove("--detach")
    subprocess.run(cmd, check=True)


def halo_script(tag: str, steps: str) -> str:
    return f"""set -x
{WORKDIR}
mkdir -p /mnt/halo/data /mnt/halo/runs/spike /mnt/halo/tmp && export TMPDIR=/mnt/halo/tmp
cp -r /genui/data/spike /mnt/halo/data/spike
cp /genui/data/spike/logprob_prompts.json /mnt/halo/runs/spike/logprob_prompts.json
cd /workspace
GENUI_ROOT=/mnt/halo python /genui/train/spike_tasks.py pipeline --steps {steps} --genui /genui
rc=$?
mkdir -p /outputs/{tag}
cp -r /mnt/halo/runs/spike/. /outputs/{tag}/
cp /mnt/halo/merged/sft_toy/genui_merge.json /outputs/{tag}/merged_genui_merge.json 2>/dev/null
echo "[genui] copied to /outputs/{tag} rc=$rc"
exit $rc
"""


def vllm_script(tag: str, spec: str, adapter: str | None) -> str:
    merge = ""
    if adapter:
        merge = f"""
python3 /genui/tools/merge_attn_lora.py merge --base {MODEL_DIR} --adapter /outputs/{adapter} \\
  --out /mnt/halo/merged/sft_toy --name-map /genui/tools/inkling2_mini_attn_name_map.json --base-revision {MODEL_REV}
sha256sum /mnt/halo/merged/sft_toy/model-00001-of-00001.safetensors | tee /mnt/halo/runs/spike/{tag}/merged_sha256.txt
"""
    return f"""set -x
{WORKDIR}
mkdir -p /mnt/halo/runs/spike/{tag}
python3 -c "import httpx" || pip install -q httpx
{FETCH}
{merge}
python3 /genui/tools/vllm_session.py --spec /genui/{spec} --out-dir /mnt/halo/runs/spike/{tag} --image {VLLM_IMAGE} \\
  --set MODEL_DIR={MODEL_DIR} --set MERGED_DIR=/mnt/halo/merged/sft_toy --set GENUI=/genui --set OUT=/mnt/halo/runs/spike/{tag}
rc=$?
mkdir -p /outputs/{tag} && cp -r /mnt/halo/runs/spike/{tag}/. /outputs/{tag}/
echo "[genui] copied to /outputs/{tag} rc=$rc"
exit $rc
"""


def sample_script(tag: str, plan: str, deadline_min: float) -> str:
    return f"""set -x
{WORKDIR}
{FETCH}
cp -r /genui /mnt/halo/genui  # a later submission re-syncs /genui; this job keeps its own copy
VLLM_API_KEY=EMPTY python3 /mnt/halo/genui/tools/serve_and_sample.py --model {MODEL_DIR} --plan /mnt/halo/genui/{plan} \\
  --inputs /mnt/halo/genui/inputs --work /mnt/halo/samples/{tag} --sync-to /outputs/{tag} --deadline-min {deadline_min}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["halo", "vllm", "sample", "eval", "stage"])
    ap.add_argument("--run", action="append", default=[], help='eval: e.g. "run_eval.sh --label base --seed 0"')
    ap.add_argument("--plan", default="train/sampling/s1_pilot.json")
    ap.add_argument("--inputs", default=str(GENUI / "data" / "runs" / "sampling_s1"))
    ap.add_argument("--deadline-min", type=float, default=50)
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps", default="fetch,names,sft,merge,hf_logprobs,dpo,grpo")
    ap.add_argument("--spec", default="train/spike/vllm_base_session.json")
    ap.add_argument("--adapter", default=None, help="adapter path inside the bucket, e.g. <halo tag>/sft_toy/checkpoint-20")
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--timeout", default="2h")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    stage()
    if args.kind == "stage":
        print(STAGE)
    elif args.kind == "sample":
        stage_inputs(Path(args.inputs))
        submit(f"genui-{args.tag}", VLLM_IMAGE, sample_script(args.tag, args.plan, args.deadline_min), args.flavor,
               args.timeout, args.dry_run)
    elif args.kind == "eval":
        stage_eval()
        submit(f"genui-{args.tag}", VLLM_IMAGE, eval_script(args.tag, args.run, MODEL_DIR), args.flavor, args.timeout,
               args.dry_run)
    elif args.kind == "halo":
        submit(f"genui-{args.tag}", HALO_IMAGE, halo_script(args.tag, args.steps), args.flavor, args.timeout, args.dry_run)
    else:
        submit(f"genui-{args.tag}", VLLM_IMAGE, vllm_script(args.tag, args.spec, args.adapter), args.flavor, args.timeout,
               args.dry_run)


if __name__ == "__main__":
    main()
