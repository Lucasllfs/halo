"""Fold an attention-only LoRA adapter into the original Inkling 2 release, keeping the release's own format.

Only the BF16 attention tensors the adapter targets change: W' = bf16(W + scaling * B @ A), with the product summed
in rank order in fp32 (the same bytes on every host) and one round-to-nearest-even at the end. Every other byte of the
release (the packed NVFP4/FP8 experts, router, norms, embeddings, the MTP head, configs, tokenizer, chat template) is
copied unchanged, so the result loads wherever the release loads (the same vLLM image, the same flags).

    python merge_attn_lora.py merge  --base <release dir> --adapter <Halo/PEFT adapter dir> --out <new dir>
    python merge_attn_lora.py verify --base <release dir> --adapter <adapter dir> --merged <merged dir>
    python merge_attn_lora.py zero   --adapter <adapter dir> --out <adapter copy with every lora_B zeroed>

Names: the adapter keys modules by the live transformers tree (model.language_model.layers.N.self_attn.q_proj.linear);
the release stores them as model.llm.layers.N.attn.wq_du. ``--name-map`` takes a JSON {live module: release module}
(written by modal_halo.py::verify_names from Halo's own hub respelling); without it the Inkling 2 rules below apply.
Only numpy is needed, so it runs on any CPU host.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

PEFT_PREFIX = "base_model.model."
INKLING2_RULES = [
    (re.compile(rf"^model\.language_model\.layers\.(\d+)\.self_attn\.{live}\.linear$"), rf"model.llm.layers.\1.attn.{hub}")
    for live, hub in (
        ("q_proj", "wq_du"),
        ("k_proj", "wk_dv"),
        ("v_proj", "wv_dv"),
        ("relative_position_bias", "wr_du"),
        ("o_proj", "wo_ud"),
    )
]
# Adapter options this merge cannot honour; each is refused rather than silently ignored.
UNSUPPORTED_ADAPTER_OPTIONS = {
    "use_dora": False,
    "fan_in_fan_out": False,
    "rank_pattern": {},
    "alpha_pattern": {},
    "modules_to_save": None,
    "lora_bias": False,
    "target_parameters": None,
}
NUMPY_DTYPES = {"BF16": np.dtype("<u2"), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}
COPY_CHUNK = 64 << 20


def read_header(path: Path) -> tuple[int, dict]:
    """(byte offset of the data section, header without ``__metadata__``) of a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


def read_tensor(path: Path, data_start: int, entry: dict) -> np.ndarray:
    """The tensor as float32 (BF16, F16 or F32 storage)."""
    dtype = entry["dtype"]
    if dtype not in NUMPY_DTYPES:
        raise ValueError(f"{path.name}: dtype {dtype} cannot be read as a float tensor")
    start, end = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + start)
        return decode_tensor(f.read(end - start), entry)


def decode_tensor(raw: bytes, entry: dict) -> np.ndarray:
    """The raw bytes of a BF16, F16 or F32 tensor as float32."""
    arr = np.frombuffer(raw, dtype=NUMPY_DTYPES[entry["dtype"]]).reshape(entry["shape"])
    if entry["dtype"] == "BF16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bit patterns, round to nearest even (torch's ``.to(torch.bfloat16)``)."""
    if not np.isfinite(x).all():
        raise ValueError("non-finite value in a merged tensor")
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + (0x7FFF + ((u >> 16) & 1))) >> 16).astype("<u2")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(COPY_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def release_tensors(base: Path) -> dict[str, tuple[Path, int, dict]]:
    """Every tensor of every safetensors file at the top of ``base``: key -> (file, data start, header entry)."""
    tensors = {}
    for path in sorted(base.glob("*.safetensors")):
        data_start, header = read_header(path)
        for key, entry in header.items():
            if key in tensors:
                raise ValueError(f"{key} is stored twice ({tensors[key][0].name}, {path.name})")
            tensors[key] = (path, data_start, entry)
    if not tensors:
        raise FileNotFoundError(f"no safetensors file in {base}")
    return tensors


def load_adapter(adapter: Path) -> tuple[dict, float, dict[str, dict[str, tuple[Path, int, dict]]]]:
    """(adapter_config, scaling, {live module: {"A": ref, "B": ref}}); refuses anything but plain linear LoRA."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    bad = [k for k, ok in UNSUPPORTED_ADAPTER_OPTIONS.items() if config.get(k) not in (ok, None, [], {}, False)]
    if bad:
        raise ValueError(f"unsupported adapter options {bad}: only plain linear LoRA folds here")
    r, alpha = config["r"], config["lora_alpha"]
    scaling = alpha / math.sqrt(r) if config.get("use_rslora") else alpha / r
    path = adapter / "adapter_model.safetensors"
    data_start, header = read_header(path)
    modules: dict[str, dict] = {}
    for key, entry in header.items():
        m = re.fullmatch(rf"{re.escape(PEFT_PREFIX)}(.+)\.lora_([AB])(?:\.default)?\.weight", key)
        if m is None:
            raise ValueError(f"adapter tensor {key} is not a linear LoRA A/B weight")
        modules.setdefault(m.group(1), {})[m.group(2)] = (path, data_start, entry)
    incomplete = [name for name, ab in modules.items() if set(ab) != {"A", "B"}]
    if incomplete:
        raise ValueError(f"modules missing lora_A or lora_B: {incomplete[:3]}")
    return config, scaling, modules


def resolve_names(modules, tensors, name_map: dict[str, str] | None) -> dict[str, str]:
    """{live module: release weight key}; raises on a module with no BF16 release tensor."""
    targets, problems = {}, []
    for live in sorted(modules):
        if name_map is not None:
            hub = name_map.get(live)
        else:
            hub = next((rule.sub(repl, live) for rule, repl in INKLING2_RULES if rule.match(live)), None)
        if hub is None:
            problems.append(f"{live}: no release name")
            continue
        key = f"{hub}.weight"
        if key not in tensors:
            problems.append(f"{live}: release stores no {key}")
        elif tensors[key][2]["dtype"] != "BF16":
            problems.append(f"{live}: {key} is stored as {tensors[key][2]['dtype']}, not BF16 (a packed tensor takes no delta)")
        else:
            targets[live] = key
    if problems:
        raise ValueError("cannot fold the adapter:\n  " + "\n  ".join(problems))
    if len(set(targets.values())) != len(targets):
        raise ValueError("two adapter modules map to one release tensor")
    return targets


def merged_bits(live: str, key: str, modules, tensors, scaling: float) -> tuple[np.ndarray, float]:
    """bf16 bits of W + scaling * B @ A, and the largest |delta| before rounding."""
    path, start, entry = tensors[key]
    return fold(live, key, read_tensor(path, start, entry), modules, scaling)


def fold(live: str, key: str, w: np.ndarray, modules, scaling: float) -> tuple[np.ndarray, float]:
    """bf16 bits of w + scaling * B @ A for the adapter module ``live``, and the largest |delta| before rounding."""
    a = read_tensor(*modules[live]["A"])
    b = read_tensor(*modules[live]["B"])
    if b.shape[1] != a.shape[0] or (b.shape[0], a.shape[1]) != w.shape:
        raise ValueError(f"{live}: B{list(b.shape)} @ A{list(a.shape)} does not match {key}{list(w.shape)}")
    # The rank-1 terms are summed in rank order in fp32: a BLAS sgemm picks its own order per host, and a last-bit
    # difference in fp32 flips some bf16 roundings, so the merged bytes would depend on the machine.
    delta = np.zeros(w.shape, dtype=np.float32)
    for i in range(a.shape[0]):
        delta += np.outer(b[:, i], a[i])
    delta *= np.float32(scaling)
    return bf16_bits(w + delta), float(np.abs(delta).max())


def copy_release(base: Path, out: Path) -> list[str]:
    """Copies every file of ``base`` (Hub download metadata under .cache aside) to ``out``; returns the copied paths."""
    copied = []
    for src in sorted(base.rglob("*")):
        rel = src.relative_to(base)
        if not src.is_file() or rel.parts[0] == ".cache":
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied.append(rel.as_posix())
    return copied


def cmd_merge(args) -> None:
    base, adapter, out = Path(args.base), Path(args.adapter), Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} exists; the merge writes a new directory")
    name_map = json.loads(Path(args.name_map).read_text()) if args.name_map else None
    tensors = release_tensors(base)
    config, scaling, modules = load_adapter(adapter)
    targets = resolve_names(modules, tensors, name_map)
    # Every delta is computed before the first write, so a failure leaves no half-written directory.
    new = {live: merged_bits(live, key, modules, tensors, scaling) for live, key in targets.items()}
    copied = copy_release(base, out)
    changed = {}
    for live, key in targets.items():
        path, data_start, entry = tensors[key]
        bits, max_delta = new[live]
        start, end = entry["data_offsets"]
        raw = bits.tobytes()
        assert len(raw) == end - start
        with open(out / path.name, "r+b") as f:
            f.seek(data_start + start)
            f.write(raw)
        before = read_tensor(path, data_start, entry)
        n_changed = int((bits != bf16_bits(before)).sum())
        changed[key] = {"module": live, "max_abs_delta": max_delta, "bf16_elements_changed": n_changed}
    provenance = {
        "tool": "genui/tools/merge_attn_lora.py",
        "base_dir": str(base),
        "base_revision": args.base_revision,
        "adapter_dir": str(adapter),
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "r": config["r"],
        "lora_alpha": config["lora_alpha"],
        "use_rslora": bool(config.get("use_rslora")),
        "scaling": scaling,
        "files_copied": copied,
        "tensors_changed": changed,
    }
    (out / "genui_merge.json").write_text(json.dumps(provenance, indent=1))
    print(json.dumps({"out": str(out), "tensors_changed": len(changed), "scaling": scaling,
                      "elements_changed": sum(c["bf16_elements_changed"] for c in changed.values())}))


def cmd_verify(args) -> None:
    """Checks a merged directory against its release and adapter: every untargeted tensor and non-weight file is
    byte-identical, every targeted tensor equals the recomputed fold. Exits 1 with the differences."""
    base, merged = Path(args.base), Path(args.merged)
    name_map = json.loads(Path(args.name_map).read_text()) if args.name_map else None
    tensors = release_tensors(base)
    _, scaling, modules = load_adapter(Path(args.adapter))
    targets = resolve_names(modules, tensors, name_map)
    target_keys = {key: live for live, key in targets.items()}
    problems, checked = [], {"identical_tensors": 0, "folded_tensors": 0, "identical_files": 0}
    merged_tensors = release_tensors(merged)
    if set(merged_tensors) != set(tensors):
        problems.append("tensor key sets differ")
    for key, (path, data_start, entry) in tensors.items():
        mpath, mstart, mentry = merged_tensors[key]
        if (mpath.name, mstart, mentry) != (path.name, data_start, entry):
            problems.append(f"{key}: header entry differs")
            continue
        start, end = entry["data_offsets"]
        with open(mpath, "rb") as f:
            f.seek(mstart + start)
            got = f.read(end - start)
        if key in target_keys:
            want = merged_bits(target_keys[key], key, modules, tensors, scaling)[0].tobytes()
            checked["folded_tensors"] += 1
        else:
            with open(path, "rb") as f:
                f.seek(data_start + start)
                want = f.read(end - start)
            checked["identical_tensors"] += 1
        if got != want:
            problems.append(f"{key}: bytes differ")
    for src in sorted(base.rglob("*")):
        rel = src.relative_to(base)
        if not src.is_file() or rel.parts[0] == ".cache" or src.suffix == ".safetensors":
            continue
        dst = merged / rel
        if not dst.is_file() or sha256_file(src) != sha256_file(dst):
            problems.append(f"{rel}: file differs or is missing")
        else:
            checked["identical_files"] += 1
    for path in sorted(base.glob("*.safetensors")):
        with open(path, "rb") as a, open(merged / path.name, "rb") as b:
            n = struct.unpack("<Q", a.read(8))[0]
            b.seek(0)
            if a.read(n) != b.read(8 + n)[8:] or path.stat().st_size != (merged / path.name).stat().st_size:
                problems.append(f"{path.name}: header bytes or file size differ")
    print(json.dumps({"ok": not problems, **checked, "problems": problems[:20]}))
    if problems:
        sys.exit(1)


def cmd_zero(args) -> None:
    """Writes a copy of an adapter with every lora_B zeroed (test fixture: its fold must change no byte)."""
    adapter, out = Path(args.adapter), Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    shutil.copytree(adapter, out)
    path = out / "adapter_model.safetensors"
    data_start, header = read_header(path)
    with open(path, "r+b") as f:
        for key, entry in header.items():
            if ".lora_B" in key:
                start, end = entry["data_offsets"]
                f.seek(data_start + start)
                f.write(bytes(end - start))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("merge")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name-map")
    p.add_argument("--base-revision", default=None, help="Hub commit of the release, recorded in genui_merge.json")
    p.set_defaults(fn=cmd_merge)
    p = sub.add_parser("verify")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--merged", required=True)
    p.add_argument("--name-map")
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("zero")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_zero)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
