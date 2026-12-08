"""Hugging Face Jobs launcher for the genui GPU work (the same in-container scripts the Modal launchers run).

Stages a minimal copy of genui/ (code, configs, prompts, the spike data) that `hf jobs run` uploads and mounts
read-only at /genui, and mounts the private bucket Lucasllfs/genui-runs at /outputs. Each job works on the local
disk under /mnt/halo (the layout the configs name) and copies its small outputs to /outputs/<tag>/ at the end.
Needs HF_TOKEN in the environment (source the repo .env); the token is passed as a job secret, never printed.

    python hfjobs.py halo --tag halo_spike_1               # Halo pipeline: SFT, merge tests, HF log-probs, DPO, GRPO
    python hfjobs.py vllm --tag vllm_base_1 --spec train/spike/vllm_base_session.json
    python hfjobs.py vllm --tag vllm_merged_1 --spec train/spike/vllm_merged_session.json --adapter halo_spike_1/sft_toy/checkpoint-20
    python hfjobs.py sample --tag samp_pilot --plan train/sampling/s1_pilot.json --flavor rtx-pro-6000 --deadline-min 40
    python hfjobs.py labels --tag labels_v1 --flavor cpu-upgrade     # what Halo trains on, every row of data/runs/sft_v1
    python hfjobs.py train --tag smoke_v1 --config train/smoke_v1/sft_v1_smoke.yaml --timeout 30m
    python hfjobs.py eval --tag smoke_v1_vllm --adapter smoke_v1/checkpoint-20 --flavor rtx-pro-6000 --run ../tools/smoke_requests.sh
    python hfjobs.py sft --tag sft1 --commit HEAD --timeout 4h        # run_sft.sh from `git archive <commit>`, H200
    python hfjobs.py probe --tag probe_base --configs trigger,official --flavor rtx-pro-6000     # base model
    python hfjobs.py repro --tag repro_final --commit HEAD --timeout 90m        # 10-step rerun, merge 642, private upload
    python hfjobs.py final --tag final_642 --flavor rtx-pro-6000 --timeout 3h    # final eval and demo recording
    python hfjobs.py probe --tag probe_sft1_108 --adapter-hub sft1/checkpoint-108 --flavor rtx-pro-6000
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
ADAPTER_REPO = "Lucasllfs/inkling-2-mini-openui"  # private model repo: one folder per checkpoint (<run tag>/checkpoint-N)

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


def stage_repo() -> None:
    """This checkout's halo/ and scripts/ under /genui/repo. The image's /workspace holds the 1.3.0 release, and the
    competition branch has fixes on top of it (the reasoning segment of a turn trains with its answer only there), so
    the jobs run this code, as agent-docs/infrastructure/docker.md does by mounting a checkout at /workspace."""
    repo = GENUI.parent
    for name in ("halo", "scripts"):
        shutil.copytree(repo / name, STAGE / "repo" / name, ignore=shutil.ignore_patterns("__pycache__"))
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "halo", "scripts"], capture_output=True,
                           text=True, check=True).stdout
    (STAGE / "repo" / "COMMIT").write_text(head + dirty)


def stage_sft(src: Path) -> None:
    """The SFT rows under /genui/sft, with the code that checks them and the smoke requests."""
    stage_repo()
    (STAGE / "sft").mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "validation.jsonl"):
        shutil.copy2(src / name, STAGE / "sft" / name)
    shutil.copy2(GENUI / "tools" / "check_labels.py", STAGE / "tools" / "check_labels.py")
    shutil.copy2(GENUI / "data" / "render.py", STAGE / "data" / "render.py")
    shutil.copytree(GENUI / "train" / "smoke_v1", STAGE / "train" / "smoke_v1")


def pairs_script(tag: str, n: int) -> str:
    """tools/check_pairs.py on the first ``n`` staged pairs, with Halo from the staged checkout (CPU)."""
    return f"""set -x
python3 -c "from huggingface_hub import snapshot_download as s; s('{MODEL_ID}', revision='{MODEL_REV}', local_dir='/tmp/tok', allow_patterns=['*.json', '*.jinja'])"
cp -r /genui/repo /tmp/repo && cat /tmp/repo/COMMIT && cd /tmp/repo && mkdir -p /tmp/pairs
PYTHONPATH=/tmp/repo python /genui/tools/check_pairs.py --pairs /genui/pairs/train.jsonl --model /tmp/tok --n {n} \
  --out /tmp/pairs/report.json
rc=$?
mkdir -p /outputs/{tag} && cp /tmp/pairs/report.json /outputs/{tag}/
exit $rc
"""


def labels_script(tag: str) -> str:
    return f"""set -x
mkdir -p /mnt/halo
python3 -c "from huggingface_hub import snapshot_download as s; s('{MODEL_ID}', revision='{MODEL_REV}', local_dir='/tmp/tok', allow_patterns=['*.json', '*.jinja'])"
cp -r /genui/repo /tmp/repo && cat /tmp/repo/COMMIT && cd /tmp/repo
PYTHONPATH=/tmp/repo python /genui/tools/check_labels.py --rows /genui/sft/train.jsonl /genui/sft/validation.jsonl \
  --model /tmp/tok --out /tmp/labels/report.json
rc=$?
mkdir -p /outputs/{tag} && cp /tmp/labels/report.json /outputs/{tag}/
exit $rc
"""


def train_script(tag: str, config: str) -> str:
    return f"""set -x
{WORKDIR}
mkdir -p /mnt/halo/data /mnt/halo/runs /mnt/halo/tmp && export TMPDIR=/mnt/halo/tmp
cp -r /genui/sft /mnt/halo/data/sft_v1
cp -r /genui/repo /mnt/halo/repo && cat /mnt/halo/repo/COMMIT
cp /genui/{config} /mnt/halo/config.yaml
{FETCH}
cd /mnt/halo/repo && export PYTHONPATH=/mnt/halo/repo
python -c "import halo; print('[genui] halo from', halo.__file__)"
CUDA_VISIBLE_DEVICES=0 python scripts/training/sft.py /mnt/halo/config.yaml --output_dir=/mnt/halo/runs/{tag} 2>&1 | tee /mnt/halo/train.log
rc=${{PIPESTATUS[0]}}
mkdir -p /outputs/{tag} && cp /mnt/halo/train.log /mnt/halo/config.yaml /outputs/{tag}/ && cp -r /mnt/halo/runs/{tag}/. /outputs/{tag}/
echo "[genui] copied to /outputs/{tag} rc=$rc"
exit $rc
"""


def stage_merge_smoke(requests: Path) -> None:
    (STAGE / "smoke").mkdir(parents=True, exist_ok=True)
    shutil.copy2(requests, STAGE / "smoke" / "requests.jsonl")
    for name in ("smoke_requests.py", "smoke_requests.sh"):
        shutil.copy2(GENUI / "tools" / name, STAGE / "tools" / name)


def eval_script(tag: str, runs: list[str], model_dir: str, adapter: str | None = None) -> str:
    run_args = " ".join(f"--run {shlex.quote(r)}" for r in runs)
    merge = ""
    if adapter:
        model_dir = "/mnt/halo/merged/adapter"
        merge = merge_snippet(f"/outputs/{adapter}", model_dir, f"/outputs/{tag}")
    return f"""set -x
{WORKDIR}
cp -r /genui /mnt/halo/genui && export GENUI_EVAL_DEPS=/mnt/halo/eval_deps
{FETCH}{merge}
python3 /mnt/halo/genui/eval/serve_and_eval.py --model {model_dir} --work /mnt/halo/eval/{tag} --sync-to /outputs/{tag} {run_args}
"""


def stage_checkout(commit: str) -> str:
    """The tree of ``commit`` (``git archive``, never the working copy) as /genui/checkout.tar, one file: the job copies
    it off the mounted bucket in one read and unpacks it on local disk. Returns the full sha."""
    repo = GENUI.parent
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", f"{commit}^{{commit}}"], capture_output=True, text=True,
                         check=True).stdout.strip()
    subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", "-o", str(STAGE / "checkout.tar"), sha], check=True)
    (STAGE / "checkout_COMMIT").write_text(sha + "\n")
    return sha


def unpack_checkout(sha: str) -> str:
    return f"""mkdir -p /mnt/halo/checkout && cp /genui/checkout.tar /mnt/halo/ && tar -xf /mnt/halo/checkout.tar -C /mnt/halo/checkout
cd /mnt/halo/checkout && echo "[genui] checkout of {sha}"
"""


def fetch_adapters(hubs: list[str], dest: str) -> str:
    patterns = [p for h in hubs for p in (f"{h}/adapter_*", f"{h}/trainer_state.json")]
    return f"""python3 -c "from huggingface_hub import snapshot_download as s; s('{ADAPTER_REPO}', \
allow_patterns={patterns!r}, local_dir='{dest}')" || exit 1
"""


def dpo_script(tag: str, sha: str, extra: list[str], sft_hub: str, dpo_rev: str, dpo_file: str) -> str:
    """The SFT checkpoint ``sft_hub`` folded into the release's attention (run_sft.sh's last step), then run_dpo.sh;
    each DPO checkpoint is pushed to ADAPTER_REPO under ``tag``."""
    out = "/mnt/halo/genui-sft"
    push = (f"python genui/tools/push_checkpoints.py --run-dir {out}/dpo_run --repo {ADAPTER_REPO} --prefix {tag} "
            f"--logs {out} --sync-to /outputs/{tag}")
    return f"""set -x
{WORKDIR}
{unpack_checkout(sha)}export GENUI_OUT={out} && mkdir -p {out}/dpo_run
python3 -c "from huggingface_hub import snapshot_download as s; s('{MODEL_ID}', revision='{MODEL_REV}', local_dir='{out}/model', max_workers=16)" || exit 1
{fetch_adapters([sft_hub], "/mnt/halo/adapters")}python genui/tools/merge_attn_lora.py merge --base {out}/model --adapter /mnt/halo/adapters/{sft_hub} --out {out}/merged \
  --name-map genui/tools/inkling2_mini_attn_name_map.json --base-revision {MODEL_REV} || exit 1
{push} &
PUSH=$!
DPO_DATA_REV={dpo_rev} DPO_DATA_FILE={dpo_file} bash genui/train/run_dpo.sh {shlex.join(extra)}
rc=$?
kill $PUSH; {push} --once
mkdir -p /outputs/{tag} && echo "{sha}" > /outputs/{tag}/COMMIT
echo "[genui] run_dpo rc=$rc"
exit $rc
"""


def sft_script(tag: str, sha: str, extra: list[str], resume_hub: str | None) -> str:
    """``resume_hub`` (``<prefix>/checkpoint-N`` in ADAPTER_REPO) is downloaded into the run directory and resumed
    exactly (adapter, optimizer, scheduler, RNG); the new checkpoints go under the same prefix."""
    out = "/mnt/halo/genui-sft"
    prefix, resume = tag, ""
    if resume_hub:
        prefix, ckpt = resume_hub.split("/")
        resume = f"""python3 -c "from huggingface_hub import snapshot_download as s; s('{ADAPTER_REPO}', \
allow_patterns=['{resume_hub}/*'], local_dir='/mnt/halo/resume')" || exit 1
mv /mnt/halo/resume/{resume_hub} {out}/run/{ckpt} && ls -la {out}/run/{ckpt}"""
        extra = [*extra, f"--resume_from_checkpoint={out}/run/{ckpt}"]
    push = (f"python genui/tools/push_checkpoints.py --run-dir {out}/run --repo {ADAPTER_REPO} --prefix {prefix} "
            f"--logs {out} --sync-to /outputs/{tag}")
    return f"""set -x
{WORKDIR}
{unpack_checkout(sha)}export GENUI_OUT={out} && mkdir -p {out}/run
{resume}
{push} &
PUSH=$!
bash genui/train/run_sft.sh {shlex.join(extra)}
rc=$?
kill $PUSH; {push} --once
mkdir -p /outputs/{tag} && cp -r {out}/run/log /outputs/{tag}/run_log 2>/dev/null
echo "{sha}" > /outputs/{tag}/COMMIT
echo "[genui] run_sft rc=$rc"
exit $rc
"""


def merge_snippet(adapter: str, merged: str, log: str, base: str = MODEL_DIR) -> str:
    """Fold ``adapter`` into ``base``'s attention at ``merged`` and verify every other byte is ``base``'s."""
    tools = "/mnt/halo/genui/tools"
    return f"""mkdir -p {Path(log).parent}
python3 {tools}/merge_attn_lora.py merge --base {base} --adapter {adapter} --out {merged} \
  --name-map {tools}/inkling2_mini_attn_name_map.json --base-revision {MODEL_REV} || exit 1
python3 {tools}/merge_attn_lora.py verify --base {base} --adapter {adapter} --merged {merged} \
  --name-map {tools}/inkling2_mini_attn_name_map.json 2>&1 | tee {log}
"""


def probe_script(tag: str, label: str, configs: str, adapter_hubs: list[str], runs: list[str],
                 seeds: list[int]) -> str:
    """The release, or the release with each of ``adapter_hubs`` folded in turn (SFT, then DPO), served and probed."""
    model_dir, merge = MODEL_DIR, ""
    if adapter_hubs:
        merge = fetch_adapters(adapter_hubs, "/mnt/halo/adapters")
        for i, hub in enumerate(adapter_hubs):
            merged = "/mnt/halo/merged/adapter" if i == len(adapter_hubs) - 1 else f"/mnt/halo/merged/stage{i}"
            log = f"/outputs/{tag}/merge_verify.log" if i == len(adapter_hubs) - 1 else f"/outputs/{tag}/merge_verify_{i}.log"
            merge += merge_snippet(f"/mnt/halo/adapters/{hub}", merged, log, base=model_dir)
            model_dir = merged
    run_args = " ".join(f"--run {shlex.quote(r)}" for r in
                        [*(f"../train/probe/run_probe.sh --label {label} --configs {configs} --seed {s}" for s in seeds),
                         *runs])
    return f"""set -x
{WORKDIR}
cp -r /genui /mnt/halo/genui && export GENUI_EVAL_DEPS=/mnt/halo/eval_deps
{FETCH}{merge}
python3 /mnt/halo/genui/eval/serve_and_eval.py --model {model_dir} --work /mnt/halo/eval/{tag} --sync-to /outputs/{tag} {run_args}
"""


def repro_script(tag: str, sha: str) -> str:
    """run_sft.sh at ``sha`` for 10 steps, twice: as is (its merge step folds the hub's checkpoint-642, copied into the
    run directory once training has started, since Halo refuses a non-empty one at start), and with the full run's 22 warm-up steps, whose losses compare with train 1's. The merged model
    of the first run and the adapter then go to the private ADAPTER_REPO (root and adapter/)."""
    out, out2 = "/mnt/halo/genui-sft", "/mnt/halo/genui-sft-warmup"
    ckpt = "sft1/checkpoint-642"
    return f"""set -x
{WORKDIR}
{unpack_checkout(sha)}mkdir -p {out}/run /outputs/{tag}
python3 -c "from huggingface_hub import snapshot_download as s; s('{ADAPTER_REPO}', allow_patterns=['{ckpt}/*'], local_dir='/mnt/halo/hub')" || exit 1
(until [ -f {out}/run/checkpoint-2/trainer_state.json ]; do sleep 10; done; cp -r /mnt/halo/hub/{ckpt} {out}/run/checkpoint-642
 echo "[genui] placed the hub checkpoint-642 beside the run's checkpoints") &
GENUI_OUT={out} SFT_CHECKPOINT=642 bash genui/train/run_sft.sh --max_steps=10
rc=$?
cp {out}/train.log /outputs/{tag}/repro_asis_train.log
[ $rc -eq 0 ] || exit $rc
mkdir -p {out2} && cp -al {out}/model {out2}/model
GENUI_OUT={out2} bash genui/train/run_sft.sh --max_steps=10 --warmup_steps=22 --eval_strategy=no --save_strategy=no \
  2>&1 | tee /outputs/{tag}/repro_warmup22_console.log
cp {out2}/train.log /outputs/{tag}/repro_warmup22_train.log
python genui/tools/merge_attn_lora.py verify --base {out}/model --adapter {out}/run/checkpoint-642 --merged {out}/merged \
  --name-map genui/tools/inkling2_mini_attn_name_map.json 2>&1 | tee /outputs/{tag}/merge_verify.log
sha256sum {out}/merged/*.safetensors {out}/run/checkpoint-642/adapter_model.safetensors | tee /outputs/{tag}/sha256.txt
python genui/tools/upload_final.py --merged {out}/merged --adapter {out}/run/checkpoint-642 --repo {ADAPTER_REPO} \
  --base {MODEL_ID} --base-revision {MODEL_REV} 2>&1 | tee /outputs/{tag}/upload.log
rc=${{PIPESTATUS[0]}}
echo "{sha}" > /outputs/{tag}/COMMIT
exit $rc
"""


def final_script(tag: str, sha: str, seed: int) -> str:
    """The final eval of the commit ``sha``: the uploaded model with ``finetune.eval_command``'s own launch line (one
    --run per seed), then the base model on the new seed; each server also records the demo requests."""
    real = "/mnt/halo/checkout/genui/eval/real/items.jsonl"
    ours = [f"run_eval.sh --label ours --seed {s} --configs trigger" for s in (0, 1, 2)]
    ours += [f"run_eval.sh --label ours_real --seed {s} --configs trigger --items {real}" for s in (0, 1, 2)]
    ours += [f"run_eval.sh --label ours --seed {seed} --configs trigger", "../demo/record.sh --label ours --system trigger"]
    base = [f"run_eval.sh --label base --seed {seed} --configs trigger,official",
            "../demo/record.sh --label base --system official"]

    def args(runs):
        return " ".join(f"--run {shlex.quote(r)}" for r in runs)

    return f"""set -x
{WORKDIR}
{unpack_checkout(sha)}export GENUI_EVAL_DEPS=/mnt/halo/eval_deps
python3 genui/eval/serve_and_eval.py --model {ADAPTER_REPO} --work /mnt/halo/eval/ours --sync-to /outputs/{tag}/ours {args(ours)}
{FETCH}
python3 genui/eval/serve_and_eval.py --model {MODEL_DIR} --work /mnt/halo/eval/base --sync-to /outputs/{tag}/base {args(base)}
echo "{sha}" > /outputs/{tag}/COMMIT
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
    ap.add_argument("kind", choices=["halo", "vllm", "sample", "eval", "stage", "labels", "train", "sft", "probe", "dpo", "pairs", "repro", "final"])
    ap.add_argument("--sft", default=str(GENUI / "data" / "runs" / "sft_v1"), help="labels, train: folder of the SFT rows")
    ap.add_argument("--config", default="train/smoke_v1/sft_v1_smoke.yaml", help="train: a config under genui/")
    ap.add_argument("--requests", default=str(GENUI / "data" / "runs" / "sft_v1" / "smoke_requests.jsonl"))
    ap.add_argument("--seeds", default="0", help='probe: sampling seeds, one probe run each, e.g. 1,2; "" runs only the --run entries')
    ap.add_argument("--run", action="append", default=[], help='eval: e.g. "run_eval.sh --label base --seed 0"')
    ap.add_argument("--plan", default="train/sampling/s1_pilot.json")
    ap.add_argument("--inputs", default=str(GENUI / "data" / "runs" / "sampling_s1"))
    ap.add_argument("--deadline-min", type=float, default=50)
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps", default="fetch,names,sft,merge,hf_logprobs,dpo,grpo")
    ap.add_argument("--spec", default="train/spike/vllm_base_session.json")
    ap.add_argument("--adapter", default=None, help="adapter path inside the bucket, e.g. <halo tag>/sft_toy/checkpoint-20")
    ap.add_argument("--commit", default="HEAD", help="sft: the commit whose tree runs (git archive)")
    ap.add_argument("--resume-hub", default=None,
                    help="sft: resume from <prefix>/checkpoint-N of the adapter repo, e.g. sft1/checkpoint-428")
    ap.add_argument("--sft-arg", action="append", default=[], help="sft: an argument for run_sft.sh, e.g. --max_steps=10")
    ap.add_argument("--adapter-hub", action="append", default=[],
                    help=f"probe: a checkpoint folder of {ADAPTER_REPO}; repeat to fold several in turn (SFT, then DPO)")
    ap.add_argument("--sft-hub", default="sft1/checkpoint-642", help="dpo: the SFT checkpoint the DPO round starts from")
    ap.add_argument("--dpo-rev", default=None, help="dpo: the inkling-ui-data commit holding the pairs")
    ap.add_argument("--pairs", help="pairs: the rendered pairs (train/dpo/render_pairs.py) to check")
    ap.add_argument("--n", type=int, default=400, help="pairs: how many of the first pairs to check")
    ap.add_argument("--dpo-file", default="dpo_v1/train.jsonl", help="dpo: the pairs file in inkling-ui-data")
    ap.add_argument("--label", default=None, help="probe: output label (default: the tag)")
    ap.add_argument("--configs", default="trigger", help="probe: system prompts for the trigger-mode items")
    ap.add_argument("--item-seed", type=int, default=20261213, help="final: the new generator seed")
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
        if args.adapter:
            stage_merge_smoke(Path(args.requests))
        submit(f"genui-{args.tag}", VLLM_IMAGE, eval_script(args.tag, args.run, MODEL_DIR, args.adapter), args.flavor,
               args.timeout, args.dry_run)
    elif args.kind == "pairs":
        stage_repo()
        (STAGE / "pairs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.pairs, STAGE / "pairs" / "train.jsonl")
        shutil.copy2(GENUI / "tools" / "check_pairs.py", STAGE / "tools" / "check_pairs.py")
        submit(f"genui-{args.tag}", HALO_IMAGE, pairs_script(args.tag, args.n), args.flavor, args.timeout, args.dry_run)
    elif args.kind == "labels":
        stage_sft(Path(args.sft))
        submit(f"genui-{args.tag}", HALO_IMAGE, labels_script(args.tag), args.flavor, args.timeout, args.dry_run)
    elif args.kind == "train":
        stage_sft(Path(args.sft))
        submit(f"genui-{args.tag}", HALO_IMAGE, train_script(args.tag, args.config), args.flavor, args.timeout, args.dry_run)
    elif args.kind == "sft":
        sha = stage_checkout(args.commit)
        print(f"[genui] sft from commit {sha}")
        submit(f"genui-{args.tag}", HALO_IMAGE, sft_script(args.tag, sha, args.sft_arg, args.resume_hub), args.flavor, args.timeout,
               args.dry_run)
    elif args.kind in ("repro", "final"):
        sha = stage_checkout(args.commit)
        print(f"[genui] {args.kind} from commit {sha}")
        if args.kind == "repro":
            submit(f"genui-{args.tag}", HALO_IMAGE, repro_script(args.tag, sha), args.flavor, args.timeout, args.dry_run)
        else:
            submit(f"genui-{args.tag}", VLLM_IMAGE, final_script(args.tag, sha, args.item_seed), args.flavor, args.timeout,
                   args.dry_run)
    elif args.kind == "dpo":
        sha = stage_checkout(args.commit)
        print(f"[genui] dpo from commit {sha}, pairs at {args.dpo_rev}")
        submit(f"genui-{args.tag}", HALO_IMAGE, dpo_script(args.tag, sha, args.sft_arg, args.sft_hub, args.dpo_rev, args.dpo_file),
               args.flavor, args.timeout, args.dry_run)
    elif args.kind == "probe":
        stage_eval()
        for part in ("probe", "dpo"):
            shutil.rmtree(STAGE / "train" / part, ignore_errors=True)
            shutil.copytree(GENUI / "train" / part, STAGE / "train" / part,
                            ignore=shutil.ignore_patterns("__pycache__", "results", "pairs", "samples", ".gitignore"))
        submit(f"genui-{args.tag}", VLLM_IMAGE,
               probe_script(args.tag, args.label or args.tag, args.configs, args.adapter_hub, args.run,
                            [int(s) for s in args.seeds.split(",") if s]), args.flavor,
               args.timeout, args.dry_run)
    elif args.kind == "halo":
        submit(f"genui-{args.tag}", HALO_IMAGE, halo_script(args.tag, args.steps), args.flavor, args.timeout, args.dry_run)
    else:
        submit(f"genui-{args.tag}", VLLM_IMAGE, vllm_script(args.tag, args.spec, args.adapter), args.flavor, args.timeout,
               args.dry_run)


if __name__ == "__main__":
    main()
