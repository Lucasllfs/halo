"""Fetch the submission's adapter and data from a plain file mirror and rebuild the served model, with no Hub account.

Every file comes from GENUI_ARTIFACTS_URL (default: the "genui-final" release of the public fork) and is checked
against genui/release/MANIFEST.sha256 of this checkout before it is used. The base model is the public
thinkingmachines/Inkling-2-Mini at revision fcd43a42, downloaded without a token and checked against the Hub's own
hashes. Only the standard library is needed, and numpy for the merge.

    python fetch_artifacts.py adapter --out DIR          # DIR/adapter/{adapter_model.safetensors,adapter_config.json}
    python fetch_artifacts.py dataset --out DIR          # DIR/sft_v1/{train,validation}.jsonl, the rows Halo trains on
    python fetch_artifacts.py dataset --full --out DIR   # DIR/inkling-ui-data/, the whole dataset repository
    python fetch_artifacts.py model --out DIR            # DIR/base, DIR/adapter, DIR/merged (about 40 GB)
    python fetch_artifacts.py stream-verify              # sha256 of the merged files, computed while the base streams by

``model`` folds the adapter into the base with merge_attn_lora.py and checks the merged files against
genui/train/logs/repro_final_sha256.txt, the hashes of the model that was evaluated; equal hashes mean the same bytes.
``stream-verify`` reaches the same hashes without writing the 20 GB model: it downloads the base once, replaces the
attention tensors the adapter targets as they pass, and hashes the stream.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import merge_attn_lora as m

HERE = Path(__file__).resolve().parent
GENUI = HERE.parent
DEFAULT_URL = "https://github.com/Lucasllfs/halo/releases/download/genui-final"
MANIFEST = GENUI / "release" / "MANIFEST.sha256"
MERGED_SHA256 = GENUI / "train" / "logs" / "repro_final_sha256.txt"
NAME_MAP = HERE / "inkling2_mini_attn_name_map.json"
BASE_ID = "thinkingmachines/Inkling-2-Mini"
BASE_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
HUB = "https://huggingface.co"
ADAPTER_FILES = {"adapter_model.safetensors": "adapter_model.safetensors", "adapter_config.json": "adapter_config.json"}
SFT_FILES = {"sft_v1-train.jsonl": "sft_v1/train.jsonl", "sft_v1-validation.jsonl": "sft_v1/validation.jsonl"}
DATASET_TAR = "inkling-ui-data-fbf03228.tar.gz"
DATASET_LIST = "inkling-ui-data-fbf03228.files.sha256"
CHUNK = 8 << 20
USER_AGENT = "genui-fetch-artifacts/1"


def log(msg: str) -> None:
    print(f"[fetch] {msg}", flush=True)


def read_sha_list(path: Path) -> dict[str, str]:
    """``<sha256>  <name>`` lines (sha256sum format) as {name: sha256}."""
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip().lstrip("*")] = digest
    return out


def open_url(url: str, start: int = 0, end: int | None = None):
    headers = {"User-Agent": USER_AGENT}
    if start or end is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def download(url: str, dest: Path, *, sha256: str | None = None, git_sha1: str | None = None, size: int | None = None,
             attempts: int = 4) -> None:
    """Downloads ``url`` to ``dest`` through ``dest.part`` and keeps it only if its hash matches. A ``dest`` that
    already matches is kept as it is. Resumes a partial file with a Range request after a dropped connection."""
    if dest.is_file() and file_matches(dest, sha256, git_sha1, size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            with open_url(url, start=have) as r, open(part, "ab") as f:
                if have and r.status != 206:
                    f.truncate(0)
                while chunk := r.read(CHUNK):
                    f.write(chunk)
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == attempts:
                raise SystemExit(f"[fetch] {url}: HTTP {e.code}") from None
            log(f"{dest.name}: HTTP {e.code}; retrying ({attempt}/{attempts})")
            time.sleep(5 * attempt)
        except OSError as e:
            if attempt == attempts:
                raise
            log(f"{dest.name}: {e}; retrying ({attempt}/{attempts})")
            time.sleep(5 * attempt)
    if not file_matches(part, sha256, git_sha1, size):
        part.unlink()
        raise SystemExit(f"[fetch] {url}: content does not match the expected hash; nothing kept")
    part.replace(dest)


def file_matches(path: Path, sha256: str | None, git_sha1: str | None, size: int | None) -> bool:
    if size is not None and path.stat().st_size != size:
        return False
    h, g = hashlib.sha256(), hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            g.update(chunk)
    return (sha256 is None or h.hexdigest() == sha256) and (git_sha1 is None or g.hexdigest() == git_sha1)


def mirror_url() -> str:
    return os.environ.get("GENUI_ARTIFACTS_URL", DEFAULT_URL).rstrip("/")


def fetch_mirror(files: dict[str, str], out: Path) -> None:
    """Mirror asset name -> path under ``out``, each checked against the manifest."""
    manifest, base = read_sha_list(MANIFEST), mirror_url()
    for asset, rel in files.items():
        if asset not in manifest:
            raise SystemExit(f"[fetch] {asset} is not in {MANIFEST}")
        download(f"{base}/{asset}", out / rel, sha256=manifest[asset])
        log(f"{rel}: sha256 {manifest[asset][:12]} ok")


def cmd_adapter(args) -> None:
    fetch_mirror({k: f"adapter/{v}" for k, v in ADAPTER_FILES.items()}, Path(args.out))


def cmd_dataset(args) -> None:
    out = Path(args.out)
    if not args.full:
        fetch_mirror(SFT_FILES, out)
        return
    fetch_mirror({DATASET_TAR: DATASET_TAR, DATASET_LIST: DATASET_LIST}, out)
    want = read_sha_list(out / DATASET_LIST)
    with tarfile.open(out / DATASET_TAR) as tar:
        names = {m.name for m in tar.getmembers() if m.isfile()}
        if names != set(want) or any(not (m.isfile() or m.isdir()) for m in tar.getmembers()):
            raise SystemExit(f"[fetch] {DATASET_TAR} does not hold exactly the files of {DATASET_LIST}")
        tar.extractall(out, filter="data")
    bad = [n for n, d in want.items() if not file_matches(out / n, d, None, None)]
    if bad:
        raise SystemExit(f"[fetch] extracted files differ from {DATASET_LIST}: {bad[:5]}")
    log(f"{len(want)} dataset files in {out / 'inkling-ui-data'}, every sha256 ok")


def base_files() -> list[dict]:
    """The files of the pinned base revision, with the Hub's hashes (LFS sha256 or git blob sha1)."""
    with open_url(f"{HUB}/api/models/{BASE_ID}/tree/{BASE_REV}?recursive=true") as r:
        tree = json.load(r)
    return [x for x in tree if x["type"] == "file"]


def base_url(path: str) -> str:
    return f"{HUB}/{BASE_ID}/resolve/{BASE_REV}/{path}"


def fetch_base(out: Path) -> None:
    for x in base_files():
        lfs = x.get("lfs")
        download(base_url(x["path"]), out / x["path"], size=x["size"],
                 sha256=lfs["oid"] if lfs else None, git_sha1=None if lfs else x["oid"])
    log(f"base {BASE_ID}@{BASE_REV[:8]} in {out}, every file matches the Hub's hash")


def expected_merged() -> dict[str, str]:
    """{file name: sha256} of the merged model that was evaluated."""
    return {Path(name).name: digest for name, digest in read_sha_list(MERGED_SHA256).items()
            if "/merged/" in name}


def cmd_model(args) -> None:
    out = Path(args.out)
    merged, marker = out / "merged", out / "merged" / ".genui_verified.json"
    want = expected_merged()
    if marker.is_file() and json.loads(marker.read_text()) == want:
        log(f"{merged} already verified")
        print(merged)
        return
    base = Path(args.base) if args.base else out / "base"
    if not args.base:
        fetch_base(base)
    cmd_adapter(argparse.Namespace(out=out))
    shutil.rmtree(merged, ignore_errors=True)
    subprocess.run([sys.executable, str(HERE / "merge_attn_lora.py"), "merge", "--base", str(base), "--adapter",
                    str(out / "adapter"), "--out", str(merged), "--name-map", str(NAME_MAP),
                    "--base-revision", BASE_REV], check=True)
    for name, digest in want.items():
        if not file_matches(merged / name, digest, None, None):
            raise SystemExit(f"[fetch] {merged / name} does not match {MERGED_SHA256.name}")
        log(f"merged/{name}: sha256 {digest[:12]} = the evaluated model")
    marker.write_text(json.dumps(want))
    print(merged)


def remote_header(url: str) -> tuple[int, bytes, dict]:
    """(data start, raw header bytes with the length prefix, header without __metadata__) of a remote safetensors."""
    with open_url(url, 0, 7) as r:
        (n,) = struct.unpack("<Q", r.read(8))
    with open_url(url, 8, 8 + n - 1) as r:
        raw = r.read()
    header = json.loads(raw)
    header.pop("__metadata__", None)
    return 8 + n, struct.pack("<Q", n) + raw, header


def cmd_stream_verify(args) -> None:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="genui-fetch-") as tmp_name:
        tmp = Path(tmp_name)
        cmd_adapter(argparse.Namespace(out=tmp))
        _, scaling, modules = m.load_adapter(tmp / "adapter")
        files = [x for x in base_files() if x["path"].endswith(".safetensors") and "/" not in x["path"]]
        headers = {x["path"]: remote_header(base_url(x["path"])) for x in files}
        tensors = {key: (Path(name), start, entry) for name, (start, _, header) in headers.items()
                   for key, entry in header.items()}
        targets = m.resolve_names(modules, tensors, json.loads(NAME_MAP.read_text()))
        by_key = {key: live for live, key in targets.items()}
        want = expected_merged()
        result = {"base": f"{BASE_ID}@{BASE_REV}", "adapter_sha256": read_sha_list(MANIFEST)["adapter_model.safetensors"],
                  "scaling": scaling, "tensors_folded": len(targets), "files": {}}
        for x in files:
            name = x["path"]
            start, raw_header, header = headers[name]
            spans = sorted((start + e["data_offsets"][0], start + e["data_offsets"][1], k, e)
                           for k, e in header.items() if k in by_key)
            h_out, h_in = hashlib.sha256(), hashlib.sha256()
            pos, buf, span_i, t_file = 0, bytearray(), 0, time.time()
            with open_url(base_url(name)) as r:
                while chunk := r.read(CHUNK):
                    h_in.update(chunk)
                    view, cpos = memoryview(chunk), 0
                    while cpos < len(view):
                        if span_i < len(spans) and pos >= spans[span_i][0]:
                            s, e, key, entry = spans[span_i]
                            take = min(e - pos, len(view) - cpos)
                            buf += view[cpos:cpos + take]
                            pos, cpos = pos + take, cpos + take
                            if pos == e:
                                bits, _ = m.fold(by_key[key], key, m.decode_tensor(bytes(buf), entry), modules, scaling)
                                h_out.update(bits.tobytes())
                                buf.clear()
                                span_i += 1
                        else:
                            stop = spans[span_i][0] if span_i < len(spans) else pos + len(view) - cpos
                            take = min(stop - pos, len(view) - cpos)
                            h_out.update(view[cpos:cpos + take])
                            pos, cpos = pos + take, cpos + take
            if pos != x["size"] or span_i != len(spans):
                raise SystemExit(f"[fetch] {name}: stream ended at {pos} of {x['size']} bytes")
            base_ok = h_in.hexdigest() == x["lfs"]["oid"]
            got = h_out.hexdigest()
            result["files"][name] = {"tensors_folded": len(spans), "base_sha256": h_in.hexdigest(),
                                     "base_sha256_matches_hub": base_ok, "merged_sha256": got,
                                     "expected_sha256": want.get(name), "equal": got == want.get(name),
                                     "seconds": round(time.time() - t_file, 1)}
            log(f"{name}: merged sha256 {got[:12]}, expected {str(want.get(name))[:12]}, "
                f"{'EQUAL' if got == want.get(name) else 'DIFFERENT'}")
    result["ok"] = all(f["equal"] and f["base_sha256_matches_hub"] for f in result["files"].values()) \
        and set(result["files"]) == set(want)
    result["seconds"] = round(time.time() - t0, 1)
    text = json.dumps(result, indent=1)
    print(text)
    if args.log:
        Path(args.log).write_text(text + "\n")
    if not result["ok"]:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("adapter")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_adapter)
    p = sub.add_parser("dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--full", action="store_true", help="the whole dataset repository, not only sft_v1")
    p.set_defaults(fn=cmd_dataset)
    p = sub.add_parser("model")
    p.add_argument("--out", required=True)
    p.add_argument("--base", help="a local copy of the base release; skips its download")
    p.set_defaults(fn=cmd_model)
    p = sub.add_parser("stream-verify")
    p.add_argument("--log", help="also write the JSON result here")
    p.set_defaults(fn=cmd_stream_verify)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
