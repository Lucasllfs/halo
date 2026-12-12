"""Tests of merge_attn_lora.py on a tiny synthetic release in the Inkling 2 layout. Run: python test_merge_attn_lora.py"""

import json
import struct
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import merge_attn_lora as m  # noqa: E402

RNG = np.random.default_rng(0)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """tensors: key -> (safetensors dtype, raw array already in that storage)."""
    header, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
    for key, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[key] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def bf16(x: np.ndarray) -> np.ndarray:
    return m.bf16_bits(x.astype(np.float32))


def make_release(root: Path) -> Path:
    base = root / "release"
    base.mkdir()
    tensors = {}
    for layer in range(2):
        p = f"model.llm.layers.{layer}"
        for name, shape in (("wq_du", (8, 6)), ("wk_dv", (4, 6)), ("wv_dv", (4, 6)), ("wr_du", (3, 6)), ("wo_ud", (6, 8))):
            tensors[f"{p}.attn.{name}.weight"] = ("BF16", bf16(RNG.normal(size=shape)))
        tensors[f"{p}.mlp.experts.w13_weight"] = ("U8", RNG.integers(0, 255, size=(4, 6, 3), dtype=np.uint8))
        tensors[f"{p}.mlp.packed_probe.weight"] = ("U8", RNG.integers(0, 255, size=(4, 6), dtype=np.uint8))
        tensors[f"{p}.mlp.gate.bias"] = ("F32", RNG.normal(size=(4,)).astype("<f4"))
        tensors[f"{p}.mlp.gate.weight"] = ("BF16", bf16(RNG.normal(size=(4, 6))))
    tensors["model.llm.embed.weight"] = ("BF16", bf16(RNG.normal(size=(10, 6))))
    write_safetensors(base / "model-00001-of-00001.safetensors", tensors)
    write_safetensors(base / "mtp.safetensors", {"mtp.w": ("BF16", bf16(RNG.normal(size=(5, 5))))})
    (base / "config.json").write_text('{"model_type": "inkling2_loop"}')
    (base / "chat_template.jinja").write_text("{{ messages }}")
    (base / "tiktoken").mkdir()
    (base / "tiktoken" / "tokenizer.model").write_bytes(b"\x00\x01tok")
    (base / ".cache").mkdir()
    (base / ".cache" / "download.lock").write_text("hub metadata, not copied")
    return base


def make_adapter(root: Path, name: str, modules: list[str], r: int = 2, alpha: int = 4, **config) -> Path:
    adapter = root / name
    adapter.mkdir()
    shapes = {"q_proj": (8, 6), "k_proj": (4, 6), "v_proj": (4, 6), "relative_position_bias": (3, 6), "o_proj": (6, 8)}
    tensors = {}
    for live in modules:
        proj = live.split(".")[-2]
        out_f, in_f = shapes.get(proj, (4, 6))
        tensors[f"{m.PEFT_PREFIX}{live}.lora_A.weight"] = ("F32", RNG.normal(size=(r, in_f)).astype("<f4"))
        tensors[f"{m.PEFT_PREFIX}{live}.lora_B.weight"] = ("F32", RNG.normal(size=(out_f, r)).astype("<f4"))
    write_safetensors(adapter / "adapter_model.safetensors", tensors)
    (adapter / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, **config}))
    return adapter


ATTN = [
    f"model.language_model.layers.{i}.self_attn.{p}.linear"
    for i in range(2)
    for p in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj")
]


def run_merge(base, adapter, out):
    m.cmd_merge(Namespace(base=str(base), adapter=str(adapter), out=str(out), name_map=None, base_revision="test"))


def files_equal(a: Path, b: Path) -> bool:
    return m.sha256_file(a) == m.sha256_file(b)


def test_bf16_rounding():
    one_ulp = 2.0**-7  # bf16 spacing at 1.0
    x = np.array([1.0, 1 + one_ulp / 2, 1 + 3 * one_ulp / 2, 1 + one_ulp / 4, -2.5], dtype=np.float32)
    got = (m.bf16_bits(x).astype(np.uint32) << 16).view(np.float32)
    # halfway cases go to the even mantissa: 1+u/2 -> 1.0, 1+3u/2 -> 1+2u
    assert got.tolist() == [1.0, 1.0, 1 + 2 * one_ulp, 1.0, -2.5], got


def test_zero_adapter_is_identity(tmp: Path):
    base = make_release(tmp)
    adapter = make_adapter(tmp, "adapter", ATTN)
    m.cmd_zero(Namespace(adapter=str(adapter), out=str(tmp / "zero")))
    run_merge(base, tmp / "zero", tmp / "merged0")
    for src in base.rglob("*"):
        rel = src.relative_to(base)
        if src.is_file() and rel.parts[0] != ".cache":
            assert files_equal(src, tmp / "merged0" / rel), rel
    assert not (tmp / "merged0" / ".cache").exists()


def test_fold_and_untouched(tmp: Path):
    base = make_release(tmp)
    adapter = make_adapter(tmp, "adapter", ATTN, r=2, alpha=4)
    run_merge(base, adapter, tmp / "merged")
    m.cmd_verify(Namespace(base=str(base), adapter=str(adapter), merged=str(tmp / "merged"), name_map=None))
    tensors, merged = m.release_tensors(base), m.release_tensors(tmp / "merged")
    _, scaling, modules = m.load_adapter(adapter)
    assert scaling == 2.0
    for live in ATTN:
        key = next(rule.sub(repl, live) for rule, repl in m.INKLING2_RULES if rule.match(live)) + ".weight"
        w = m.read_tensor(*tensors[key])
        exact = w.astype(np.float64) + scaling * (
            m.read_tensor(*modules[live]["B"]).astype(np.float64) @ m.read_tensor(*modules[live]["A"]).astype(np.float64)
        )
        got = m.read_tensor(*merged[key])
        assert np.all(np.abs(got - exact) <= 2.0**-8 * np.abs(exact) + 1e-6), key
        assert not np.array_equal(got, w), key
    for key in ("model.llm.layers.0.mlp.experts.w13_weight", "model.llm.layers.1.mlp.gate.bias", "mtp.w"):
        assert m.read_tensor.__name__ and tensors[key][2] == merged[key][2]
    assert files_equal(base / "mtp.safetensors", tmp / "merged" / "mtp.safetensors")
    prov = json.loads((tmp / "merged" / "genui_merge.json").read_text())
    assert len(prov["tensors_changed"]) == len(ATTN)


def test_verify_catches_tampering(tmp: Path):
    base = make_release(tmp)
    adapter = make_adapter(tmp, "adapter", ATTN)
    run_merge(base, adapter, tmp / "merged")
    path = tmp / "merged" / "model-00001-of-00001.safetensors"
    data_start, header = m.read_header(path)
    start, _ = header["model.llm.layers.1.mlp.experts.w13_weight"]["data_offsets"]
    with open(path, "r+b") as f:
        f.seek(data_start + start)
        byte = f.read(1)
        f.seek(data_start + start)
        f.write(bytes([byte[0] ^ 1]))
    proc = subprocess.run(
        [sys.executable, m.__file__, "verify", "--base", str(base), "--adapter", str(adapter), "--merged", str(tmp / "merged")],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1 and "w13_weight: bytes differ" in proc.stdout, proc.stdout


def expect_refusal(fn, fragment: str):
    try:
        fn()
    except ValueError as err:
        assert fragment in str(err), err
        return
    raise AssertionError(f"no refusal mentioning {fragment!r}")


def test_refusals(tmp: Path):
    base = make_release(tmp)
    packed = make_adapter(tmp, "packed", ["model.language_model.layers.0.mlp.experts.w13"])
    # a mapped module whose release tensor is packed
    nm = tmp / "map.json"
    nm.write_text(json.dumps({"model.language_model.layers.0.mlp.experts.w13": "model.llm.layers.0.mlp.packed_probe"}))
    expect_refusal(
        lambda: m.cmd_merge(Namespace(base=str(base), adapter=str(packed), out=str(tmp / "o1"), name_map=str(nm), base_revision=None)),
        "not BF16",
    )
    expect_refusal(lambda: run_merge(base, packed, tmp / "o2"), "no release name")
    dora = make_adapter(tmp, "dora", ATTN[:1], use_dora=True)
    expect_refusal(lambda: run_merge(base, dora, tmp / "o3"), "use_dora")
    assert not (tmp / "o1").exists() and not (tmp / "o2").exists() and not (tmp / "o3").exists()


def test_fold_sums_in_rank_order():
    """fold must give the bits of an elementwise fp32 sum over the rank in order, whatever BLAS numpy links: an sgemm
    sums in an order of its own, which flips a few bf16 roundings at this size."""
    r, n_out, n_in, scaling = 32, 384, 512, 2.0
    w = (RNG.standard_normal((n_out, n_in)) * 0.05).astype(np.float32)
    a = RNG.standard_normal((r, n_in)).astype(np.float32)
    b = (RNG.standard_normal((n_out, r)) * 1e-2).astype(np.float32)
    real_read = m.read_tensor
    m.read_tensor = lambda arr: arr
    try:
        bits, _ = m.fold("m", "k", w, {"m": {"A": (a,), "B": (b,)}}, scaling)
    finally:
        m.read_tensor = real_read
    acc = np.zeros((n_out, n_in), dtype=np.float32)
    for k in range(r):
        acc = (acc + b[:, k : k + 1] * a[k : k + 1, :]).astype(np.float32)
    assert (bits == m.bf16_bits(w + acc * np.float32(scaling))).all()


if __name__ == "__main__":
    test_bf16_rounding()
    test_fold_sums_in_rank_order()
    print("ok test_fold_sums_in_rank_order")
    for test in (test_zero_adapter_is_identity, test_fold_and_untouched, test_verify_catches_tampering, test_refusals):
        with tempfile.TemporaryDirectory() as d:
            test(Path(d))
        print("ok", test.__name__)
    print("all tests passed")
