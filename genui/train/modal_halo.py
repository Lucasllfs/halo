"""Modal app for the Halo side of the genui project: model download, Halo training jobs and checks.

Every GPU job runs Halo 1.3.0 inside its public image (public.ecr.aws/whitecircle/halo:hopper-1.3.0) on one H200.
Files live on the Modal Volume ``genui-halo`` (v2), mounted at /mnt/halo. The model is pinned to one Hub commit.

    modal run genui/train/modal_halo.py::download_model
    modal run genui/train/modal_halo.py::sft --config genui/train/spike/sft_toy.yaml --tag spike
"""

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import modal

MODEL_ID = os.environ.get("GENUI_MODEL_ID", "thinkingmachines/Inkling-2-Mini")
MODEL_REV = os.environ.get("GENUI_MODEL_REV", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
GPU = os.environ.get("GENUI_GPU", "H200") or None  # empty: register GPU functions on CPU (CPU-only runs)

ROOT = Path("/mnt/halo")
MODEL_DIR = ROOT / "models" / f"{MODEL_ID.split('/')[-1]}-{MODEL_REV[:8]}"
GENUI_REMOTE = Path("/genui")
GENUI_LOCAL = Path(__file__).resolve().parents[1]

app = modal.App("genui-halo")
volume = modal.Volume.from_name("genui-halo", create_if_missing=True, version=2)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]==2.6.0")

halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp/halo",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HF_HUB_OFFLINE": "1",
        }
    )
    .add_local_dir(GENUI_LOCAL / "train", str(GENUI_REMOTE / "train"), ignore=["__pycache__", "*.pyc"])
    .add_local_dir(GENUI_LOCAL / "tools", str(GENUI_REMOTE / "tools"), ignore=["__pycache__", "*.pyc", "openui"])
)


def _run_logged(cmd: list[str], log_path: Path, env: dict | None = None) -> int:
    """Runs ``cmd`` with stdout/stderr teed to ``log_path`` and an nvidia-smi sampler beside it."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    smi_path = log_path.with_suffix(".smi.csv")
    smi = None
    if shutil.which("nvidia-smi"):
        smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu,power.draw", "--format=csv", "-lms", "1000"],
            stdout=open(smi_path, "w"),
            stderr=subprocess.DEVNULL,
        )
    started = time.time()
    with open(log_path, "w") as log:
        log.write(f"$ {shlex.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        rc = proc.wait()
        log.write(f"\n[genui] exit={rc} wall_s={time.time() - started:.1f}\n")
    if smi is not None:
        smi.terminate()
    return rc


@app.function(image=download_image, volumes={str(ROOT): volume}, timeout=3 * 3600, cpu=4, memory=8192)
def download_model() -> dict:
    """Downloads the pinned release (weights, MTP head, configs, tokenizer, chat template) to the Volume."""
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    snapshot_download(MODEL_ID, revision=MODEL_REV, local_dir=str(MODEL_DIR), max_workers=8)
    volume.commit()
    files = {p.relative_to(MODEL_DIR).as_posix(): p.stat().st_size for p in MODEL_DIR.rglob("*") if p.is_file()}
    return {"dir": str(MODEL_DIR), "seconds": round(time.time() - started, 1), "files": files}


ATTN_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


@app.function(image=halo_image, volumes={str(ROOT): volume}, timeout=1800, cpu=4, memory=32768)
def verify_names() -> dict:
    """Builds the release's class on the meta device (no weight read) and maps every attention LoRA target to the
    release key through Halo's own hub respelling (the one adapter sync and export-engine-adapter use). Checks that
    each maps by a pure rename onto a BF16 release tensor of the live shape, and that merge_attn_lora's built-in
    rules agree. Writes the map to /mnt/halo/runs/spike/attn_name_map.json."""
    import json
    import re
    import sys

    sys.path.insert(0, str(GENUI_REMOTE / "tools"))
    import merge_attn_lora as mal
    from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
    from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_build_config
    from halo.trainers.grpo.rollout.adapter_sync import _build_hub_respeller

    path = str(MODEL_DIR)
    config = resolve_build_config(path, revision=None, trust_remote_code=False)
    model = instantiate_on_meta(
        path, resolve_auto_model_class(config, text_only=False), config, trust_remote_code=False, config_only=True
    )
    respell = _build_hub_respeller(model)
    tensors = mal.release_tensors(MODEL_DIR)
    target = re.compile(ATTN_TARGETS)
    name_map, problems = {}, []
    for name, module in model.named_modules():
        if not target.fullmatch(name):
            continue
        hub = respell(name)
        rule = next((r.sub(repl, name) for r, repl in mal.INKLING2_RULES if r.match(name)), None)
        entry = tensors.get(f"{hub}.weight", (None, None, {}))[2] if hub else {}
        if hub is None:
            problems.append(f"{name}: no hub spelling (a converter fuses or splits it)")
        elif hub != rule:
            problems.append(f"{name}: Halo spells {hub}, the built-in rule {rule}")
        elif entry.get("dtype") != "BF16" or entry.get("shape") != list(module.weight.shape):
            problems.append(f"{name}: release {entry.get('dtype')} {entry.get('shape')} vs live {list(module.weight.shape)}")
        name_map[name] = hub
    out = ROOT / "runs" / "spike" / "attn_name_map.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(name_map, indent=1, sort_keys=True))
    volume.commit()
    return {"modules": len(name_map), "problems": problems, "class": type(model).__name__, "sample": dict(list(sorted(name_map.items()))[:5])}


@app.function(image=halo_image, volumes={str(ROOT): volume}, timeout=3600, cpu=16, memory=65536)
def prep_check(config: str, data_dir: str, tag: str) -> dict:
    """Runs Halo's offline SFT bake (scripts/before_training/prepare_dataset.py) of ``data_dir`` with the chat-render
    and length knobs of ``config``: every row loads, renders through the release's template and tokenizes, on CPU."""
    import yaml

    cfg = yaml.safe_load(Path(config).read_text())
    # training-config key -> prepare_dataset.py flag
    keys = {k: k for k in ("conversation_field", "tools_field", "reasoning_effort_field", "assistant_message_template",
                           "pad_token", "max_length")} | {"packing": "pack_sequences"}
    out_dir = ROOT / "runs" / "spike" / f"prep_{tag}"
    cmd = ["python", "scripts/before_training/prepare_dataset.py", f"--input={data_dir}", f"--output={out_dir}",
           f"--model_name_or_path={cfg['model_name_or_path']}", "--num_proc=16"]
    cmd += [f"--{flag}={cfg[k]}" for k, flag in keys.items() if k in cfg]
    os.chdir("/workspace")
    log = ROOT / "runs" / "spike" / f"prep_{tag}.log"
    rc = _run_logged(cmd, log)
    volume.commit()
    meta = out_dir / "metadata.json"
    return {"rc": rc, "log": str(log), "metadata": json.loads(meta.read_text()) if meta.exists() else None}


@app.function(image=halo_image, gpu=GPU, volumes={str(ROOT): volume}, timeout=2 * 3600, cpu=8, memory=131072)
def train(script: str, config: str, tag: str, overrides: list[str] | None = None) -> dict:
    """Runs one Halo training script on one GPU: ``python scripts/training/<script> <genui config> <overrides>``.
    The log, the nvidia-smi samples and the output_dir land on the Volume under runs/spike/."""
    os.chdir("/workspace")
    cmd = ["python", f"scripts/training/{script}", str(config), *(overrides or [])]
    log = ROOT / "runs" / "spike" / f"{tag}.log"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    rc = _run_logged(cmd, log, env=env)
    volume.commit()
    smi = log.with_suffix(".smi.csv").read_text().splitlines()[1:]
    used = [int(row.split(",")[1].split()[0]) for row in smi if row.count(",") >= 3]
    return {"rc": rc, "log": str(log), "nvidia_smi_peak_mib": max(used, default=None), "smi_samples": len(used)}


LOGPROB_PROMPTS = ROOT / "runs" / "spike" / "logprob_prompts.json"
LOGPROB_PLAN = {"ui": 12, "followup": 3, "text": 3, "toolcall": 2}


@app.function(image=halo_image, volumes={str(ROOT): volume}, timeout=1800, cpu=4, memory=16384)
def logprob_prompts(max_tokens: int = 4096) -> dict:
    """20 fixed SFT v0 validation rows (never eval items), rendered with the release's chat template as the student
    sees them, with the mask of the assistant tokens; both engines score these exact token ids."""
    import random

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    rows = [json.loads(l) for l in (ROOT / "data" / "sft_v0" / "validation.jsonl").read_text().splitlines()]
    rng = random.Random(0)
    items = []
    for kind, n in LOGPROB_PLAN.items():
        pool = [r for r in rows if r["kind"] == kind]
        rng.shuffle(pool)
        for row in pool:
            enc = tok.apply_chat_template(row["messages"], tools=row["tools"] or None,
                                          reasoning_effort=row["reasoning_effort"], tokenize=True,
                                          return_dict=True, return_assistant_tokens_mask=True)
            ids, mask = list(enc["input_ids"]), list(enc["assistant_masks"])
            if len(ids) <= max_tokens and sum(mask) > 0:
                items.append({"id": row["id"], "kind": kind, "input_ids": ids, "assistant_mask": mask})
            if sum(1 for it in items if it["kind"] == kind) == n:
                break
    LOGPROB_PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    LOGPROB_PROMPTS.write_text(json.dumps(items))
    volume.commit()
    return {"items": len(items), "tokens": sum(len(i["input_ids"]) for i in items),
            "assistant_tokens": sum(sum(i["assistant_mask"]) for i in items)}


@app.function(image=halo_image, gpu=GPU, volumes={str(ROOT): volume}, timeout=3600, cpu=8, memory=131072)
def hf_logprobs(adapter_dir: str, merged_dir: str, tag: str) -> dict:
    """Per-token log-probs of LOGPROB_PROMPTS in transformers (the release loaded as Halo loads it at EP1, experts
    dequantized to bf16) for: the base, the base + PEFT adapter (unmerged), and the merged directory loaded from disk.
    Saves all three to the Volume and returns how far merged is from base + adapter, next to how far the adapter
    moves the base."""
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    items = json.loads(LOGPROB_PROMPTS.read_text())

    def score(model) -> list[list[float]]:
        vocab = model.config.get_text_config().unpadded_vocab_size
        out = []
        with torch.no_grad():
            for it in items:
                ids = torch.tensor([it["input_ids"]], device="cuda")
                logits = model(input_ids=ids).logits[0, :-1, :vocab].float()
                lp = torch.log_softmax(logits, -1).gather(-1, ids[0, 1:, None])[:, 0]
                out.append([None] + lp.tolist())
        return out

    def load(path):
        return AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()

    res, t0 = {}, time.time()
    model = load(str(MODEL_DIR))
    res["base"] = score(model)
    model = PeftModel.from_pretrained(model, adapter_dir).eval()
    res["base_plus_adapter"] = score(model)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = load(merged_dir)
    res["merged"] = score(model)
    out = ROOT / "runs" / "spike" / f"hf_logprobs_{tag}.json"
    out.write_text(json.dumps(res))
    volume.commit()

    def mean_abs(a, b):
        diffs = [abs(x - y) for it, ra, rb in zip(items, a, b)
                 for m, x, y in zip(it["assistant_mask"], ra, rb) if m and x is not None]
        return sum(diffs) / len(diffs), max(diffs)

    def mean_lp(a):
        vals = [x for it, ra in zip(items, a) for m, x in zip(it["assistant_mask"], ra) if m and x is not None]
        return sum(vals) / len(vals)

    return {"out": str(out), "seconds": round(time.time() - t0, 1),
            "assistant_mean_logprob": {k: mean_lp(v) for k, v in res.items()},
            "merged_vs_base_plus_adapter_mean_max_abs": mean_abs(res["merged"], res["base_plus_adapter"]),
            "base_plus_adapter_vs_base_mean_max_abs": mean_abs(res["base_plus_adapter"], res["base"]),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


@app.local_entrypoint()
def run_verify_names() -> None:
    print(json.dumps(verify_names.remote(), indent=1))


@app.local_entrypoint()
def run_prep_check(config: str = "train/spike/sft_toy.yaml", data_dir: str = "/mnt/halo/data/sft_v0",
                   tag: str = "sft_v0_full") -> None:
    print(json.dumps(prep_check.remote(str(GENUI_REMOTE / config), data_dir, tag), indent=1)[:4000])


@app.local_entrypoint()
def run_logprob_prompts() -> None:
    print(json.dumps(logprob_prompts.remote(), indent=1))
