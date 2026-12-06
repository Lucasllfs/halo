"""S1 spike tasks that run inside the Halo 1.3.0 image (public.ecr.aws/whitecircle/halo:hopper-1.3.0), on any host:
Modal (genui/train/modal_halo.py) or Hugging Face Jobs (genui/tools/hfjobs.py). Paths come from GENUI_ROOT
(default /mnt/halo), the layout the spike configs name.

    python spike_tasks.py pipeline --steps fetch,sft,merge,hf_logprobs,dpo,grpo   # the GPU spike, in order
    python spike_tasks.py verify-names | logprob-prompts | fetch
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
sys.path.insert(0, str(TOOLS))

MODEL_ID = os.environ.get("GENUI_MODEL_ID", "thinkingmachines/Inkling-2-Mini")
MODEL_REV = os.environ.get("GENUI_MODEL_REV", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
ROOT = Path(os.environ.get("GENUI_ROOT", "/mnt/halo"))
MODEL_DIR = ROOT / "models" / f"{MODEL_ID.split('/')[-1]}-{MODEL_REV[:8]}"
SPIKE = ROOT / "runs" / "spike"
LOGPROB_PROMPTS = SPIKE / "logprob_prompts.json"
ATTN_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
LOGPROB_PLAN = {"ui": 12, "followup": 3, "text": 3, "toolcall": 2}
HALO = Path("/workspace")


def run_logged(cmd: list[str], log_path: Path, env: dict | None = None, cwd: Path | None = None) -> dict:
    """Runs ``cmd`` with output teed to ``log_path``; samples nvidia-smi beside it when a GPU is present."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    smi_path = log_path.with_suffix(".smi.csv")
    smi = None
    if shutil.which("nvidia-smi"):
        smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu,power.draw", "--format=csv", "-lms", "1000"],
            stdout=open(smi_path, "w"), stderr=subprocess.DEVNULL)
    started = time.time()
    with open(log_path, "w") as log:
        log.write(f"$ {shlex.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        rc = proc.wait()
        wall = time.time() - started
        log.write(f"\n[genui] exit={rc} wall_s={wall:.1f}\n")
    peak = None
    if smi is not None:
        smi.terminate()
        rows = smi_path.read_text().splitlines()[1:]
        used = [int(r.split(",")[1].split()[0]) for r in rows if r.count(",") >= 3]
        peak = max(used, default=None)
    return {"rc": rc, "wall_s": round(wall, 1), "log": str(log_path), "nvidia_smi_peak_mib": peak}


def fetch() -> dict:
    """The pinned release (weights, MTP head, configs, tokenizer, chat template)."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot_download(MODEL_ID, revision=MODEL_REV, local_dir=str(MODEL_DIR), max_workers=16)
    return {"dir": str(MODEL_DIR), "seconds": round(time.time() - t0, 1)}


def build_meta_model():
    from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
    from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_build_config

    config = resolve_build_config(str(MODEL_DIR), revision=None, trust_remote_code=False)
    return instantiate_on_meta(str(MODEL_DIR), resolve_auto_model_class(config, text_only=False), config,
                               trust_remote_code=False, config_only=True)


def verify_names() -> dict:
    """Maps every attention LoRA target to its release key through Halo's own hub respelling (the one adapter sync
    and export-engine-adapter use) on the class built on the meta device, and checks that each lands by a pure rename
    on a BF16 release tensor of the live shape, as merge_attn_lora's built-in rules say."""
    import re

    import merge_attn_lora as mal

    from halo.trainers.grpo.rollout.adapter_sync import _build_hub_respeller

    model = build_meta_model()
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
    out = SPIKE / "attn_name_map.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(name_map, indent=1, sort_keys=True))
    return {"modules": len(name_map), "problems": problems, "class": type(model).__name__, "out": str(out)}


def logprob_prompts(validation: Path, max_tokens: int = 4096) -> dict:
    """20 fixed SFT v0 validation rows (never eval items), rendered with the release's chat template as the student
    sees them, with the mask of the assistant tokens; both engines score these exact token ids."""
    import random

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    rows = [json.loads(l) for l in validation.read_text().splitlines() if l.strip()]
    rng = random.Random(0)
    items = []
    for kind, n in LOGPROB_PLAN.items():
        pool = [r for r in rows if r["kind"] == kind]
        rng.shuffle(pool)
        for row in pool:
            tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            enc = tok.apply_chat_template(row["messages"], tools=tools or None, reasoning_effort=row["reasoning_effort"],
                                          tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
            ids, mask = list(enc["input_ids"]), list(enc["assistant_masks"])
            if len(ids) <= max_tokens and sum(mask) > 0:
                items.append({"id": row["id"], "kind": kind, "input_ids": ids, "assistant_mask": mask})
            if sum(1 for it in items if it["kind"] == kind) == n:
                break
    LOGPROB_PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    LOGPROB_PROMPTS.write_text(json.dumps(items))
    return {"items": len(items), "tokens": sum(len(i["input_ids"]) for i in items),
            "assistant_tokens": sum(sum(i["assistant_mask"]) for i in items), "out": str(LOGPROB_PROMPTS)}


def logprob_stats(items: list[dict], scores: dict[str, list]) -> dict:
    """Mean assistant-token log-prob per variant, and mean/max |difference| between variant pairs."""

    def assistant(values):
        return [x for it, row in zip(items, values) for m, x in zip(it["assistant_mask"], row) if m and x is not None]

    flat = {k: assistant(v) for k, v in scores.items()}
    out = {"assistant_tokens": len(next(iter(flat.values()))),
           "mean_logprob": {k: sum(v) / len(v) for k, v in flat.items()}, "abs_diff": {}}
    names = list(flat)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = [abs(x - y) for x, y in zip(flat[a], flat[b])]
            out["abs_diff"][f"{a}|{b}"] = {"mean": sum(d) / len(d), "max": max(d)}
    return out


def hf_logprobs(adapter_dir: Path, merged_dir: Path, tag: str) -> dict:
    """Per-token log-probs of LOGPROB_PROMPTS in transformers (the release loaded through from_pretrained, experts
    dequantized to bf16, as Halo trains it at EP1) for the base, the base + PEFT adapter (unmerged) and the merged
    directory loaded from disk."""
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    items = json.loads(LOGPROB_PROMPTS.read_text())

    def score(model) -> list[list]:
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
        return AutoModelForImageTextToText.from_pretrained(str(path), dtype=torch.bfloat16, device_map="cuda").eval()

    t0 = time.time()
    res = {}
    model = load(MODEL_DIR)
    res["hf_base"] = score(model)
    model = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
    res["hf_base_plus_adapter"] = score(model)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = load(merged_dir)
    res["hf_merged"] = score(model)
    out = SPIKE / f"hf_logprobs_{tag}.json"
    out.write_text(json.dumps(res))
    return {"out": str(out), "seconds": round(time.time() - t0, 1), **logprob_stats(items, res),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def prep_check(config: Path, data: str, tag: str) -> dict:
    """Halo's offline SFT bake (scripts/before_training/prepare_dataset.py) of ``data`` with the chat-render and
    length knobs of ``config``: every row loads, renders through the release's template and tokenizes, on CPU."""
    import yaml

    cfg = yaml.safe_load(Path(config).read_text())
    # training-config key -> prepare_dataset.py flag
    keys = {k: k for k in ("conversation_field", "tools_field", "reasoning_effort_field", "assistant_message_template",
                           "pad_token", "max_length")} | {"packing": "pack_sequences"}
    out_dir = SPIKE / f"prep_{tag}"
    cmd = ["python", "scripts/before_training/prepare_dataset.py", f"--input={data}", f"--output={out_dir}",
           f"--model_name_or_path={cfg['model_name_or_path']}", f"--num_proc={min(os.cpu_count() or 1, 16)}"]
    cmd += [f"--{flag}={cfg[k]}" for k, flag in keys.items() if k in cfg]
    res = run_logged(cmd, SPIKE / f"prep_{tag}.log", cwd=HALO)
    meta = out_dir / "metadata.json"
    return {**res, "metadata": json.loads(meta.read_text()) if meta.exists() else None}


def train(script: str, config: Path, tag: str, overrides: list[str] | None = None) -> dict:
    """One Halo training script on GPU 0: python scripts/training/<script> <config> <overrides>."""
    cmd = ["python", f"scripts/training/{script}", str(config), *(overrides or [])]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return run_logged(cmd, SPIKE / f"{tag}.log", env=env, cwd=HALO)


def merge_tests(adapter: Path, tag: str) -> dict:
    """On the real release: (a) the adapter with every lora_B zeroed folds to a byte-identical copy; (b) the real
    adapter folds with every untargeted tensor and file byte-identical (merge_attn_lora verify)."""
    tool = [sys.executable, str(TOOLS / "merge_attn_lora.py")]
    name_map = SPIKE / "attn_name_map.json"
    nm = ["--name-map", str(name_map)] if name_map.exists() else []
    work = ROOT / "merged"
    zero_adapter, zero_out, merged = work / f"{tag}_zero_adapter", work / f"{tag}_zero", work / tag
    for p in (zero_adapter, zero_out, merged):
        shutil.rmtree(p, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    out = {}
    out["zero"] = run_logged([*tool, "zero", "--adapter", str(adapter), "--out", str(zero_adapter)], SPIKE / f"merge_{tag}_zero_adapter.log")
    out["zero_merge"] = run_logged([*tool, "merge", "--base", str(MODEL_DIR), "--adapter", str(zero_adapter), "--out",
                                    str(zero_out), "--base-revision", MODEL_REV, *nm], SPIKE / f"merge_{tag}_zero.log")
    import merge_attn_lora as mal

    same = {}
    for src in sorted(MODEL_DIR.rglob("*")):
        rel = src.relative_to(MODEL_DIR)
        if src.is_file() and rel.parts[0] != ".cache":
            same[rel.as_posix()] = mal.sha256_file(src) == mal.sha256_file(zero_out / rel)
    out["zero_identical_files"] = {"all": all(same.values()), "n": len(same),
                                   "differing": [k for k, v in same.items() if not v]}
    shutil.rmtree(zero_out, ignore_errors=True)
    out["merge"] = run_logged([*tool, "merge", "--base", str(MODEL_DIR), "--adapter", str(adapter), "--out", str(merged),
                               "--base-revision", MODEL_REV, *nm], SPIKE / f"merge_{tag}.log")
    out["verify"] = run_logged([*tool, "verify", "--base", str(MODEL_DIR), "--adapter", str(adapter), "--merged",
                                str(merged), *nm], SPIKE / f"merge_{tag}_verify.log")
    out["merged_sha256"] = mal.sha256_file(merged / "model-00001-of-00001.safetensors")
    out["merged_dir"] = str(merged)
    return out


def find_adapter(output_dir: Path) -> Path:
    """The newest checkpoint directory holding adapter_model.safetensors."""
    found = sorted(output_dir.glob("**/adapter_model.safetensors"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"no adapter under {output_dir}")
    return found[-1].parent


def pipeline(steps: list[str], genui: Path) -> dict:
    """The GPU spike in one container, each step recorded even when an earlier one failed."""
    spike_cfg = genui / "train" / "spike"
    results_path = SPIKE / "pipeline_results.json"
    SPIKE.mkdir(parents=True, exist_ok=True)
    results = {"model": MODEL_ID, "revision": MODEL_REV, "steps": {}}
    state = {}

    def record(name, fn):
        t0 = time.time()
        try:
            res = fn()
        except Exception as exc:
            res = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]}
        res = res if isinstance(res, dict) else {"result": res}
        res["step_wall_s"] = round(time.time() - t0, 1)
        results["steps"][name] = res
        results_path.write_text(json.dumps(results, indent=1))
        print(f"[genui] step {name}: {json.dumps(res)[:1500]}", flush=True)
        return res

    for step in steps:
        if step == "fetch":
            record("fetch", fetch)
        elif step == "names":
            record("verify_names", verify_names)
        elif step == "prompts":
            record("logprob_prompts", lambda: logprob_prompts(ROOT / "data" / "sft_v0" / "validation.jsonl"))
        elif step == "sft":
            res = record("sft_toy", lambda: train("sft.py", spike_cfg / "sft_toy.yaml", "sft_toy"))
            if res.get("rc") == 0:
                state["adapter"] = find_adapter(ROOT / "runs" / "spike" / "sft_toy")
                results["steps"]["sft_toy"]["adapter"] = str(state["adapter"])
        elif step == "merge":
            if "adapter" not in state:
                state["adapter"] = find_adapter(ROOT / "runs" / "spike" / "sft_toy")
            res = record("merge_tests", lambda: merge_tests(state["adapter"], "sft_toy"))
            state["merged"] = Path(res.get("merged_dir", ROOT / "merged" / "sft_toy"))
        elif step == "hf_logprobs":
            record("hf_logprobs", lambda: hf_logprobs(state.get("adapter") or find_adapter(ROOT / "runs" / "spike" / "sft_toy"),
                                                      state.get("merged", ROOT / "merged" / "sft_toy"), "sft_toy"))
        elif step == "dpo":
            record("dpo_toy", lambda: train("preference/dpo.py", spike_cfg / "dpo_toy.yaml", "dpo_toy"))
        elif step == "grpo":
            record("grpo_offline_toy", lambda: train("grpo/offline.py", spike_cfg / "grpo_offline_toy.yaml", "grpo_offline_toy"))
        else:
            raise ValueError(f"unknown step {step}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline")
    p.add_argument("--steps", default="fetch,names,prompts,sft,merge,hf_logprobs,dpo,grpo")
    p.add_argument("--genui", default=str(HERE.parent))
    sub.add_parser("fetch")
    sub.add_parser("verify-names")
    p = sub.add_parser("logprob-prompts")
    p.add_argument("--validation", default=str(ROOT / "data" / "sft_v0" / "validation.jsonl"))
    args = ap.parse_args()
    if args.cmd == "pipeline":
        res = pipeline(args.steps.split(","), Path(args.genui))
    elif args.cmd == "fetch":
        res = fetch()
    elif args.cmd == "verify-names":
        res = verify_names()
    else:
        res = logprob_prompts(Path(args.validation))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
