"""Modal launcher for vLLM serving Inkling 2 Mini (base or a merged release-format checkpoint) on the upstream image,
pinned by digest: vllm/vllm-openai:inkling-2-mini (amd64, pushed 2026-11-20). Files come from the Volume
``genui-halo`` that genui/train/modal_halo.py fills. The serving flags live in vllm_session.vllm_command.

- ``serve``: an OpenAI-compatible endpoint on one H200 that scales to zero, for sampling and eval from outside
  (``modal deploy genui/tools/modal_vllm.py``; base URL <endpoint>/v1). Requests need the key held in the Modal
  secret ``genui-vllm-key`` (VLLM_API_KEY). GENUI_SERVE_MODEL picks the model directory at deploy time.
- ``run_session``: vllm_session.py inside the GPU container (measurements against localhost).

    modal run genui/tools/modal_vllm.py::run_session --spec genui/tools/spike/vllm_spec.json --tag vllm_base
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

VLLM_IMAGE = "vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc"
GPU = os.environ.get("GENUI_GPU", "H200") or None  # empty: register GPU functions on CPU (CPU-only runs)
ROOT = Path("/mnt/halo")
BASE_DIR = "/mnt/halo/models/Inkling-2-Mini-fcd43a42"
SERVE_MODEL = os.environ.get("GENUI_SERVE_MODEL", BASE_DIR)
SERVED_NAME = os.environ.get("GENUI_SERVED_NAME", "inkling-2-mini")
GENUI_LOCAL = Path(__file__).resolve().parents[1]

app = modal.App("genui-vllm")
volume = modal.Volume.from_name("genui-halo", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({"HF_HUB_OFFLINE": "1"})
    .add_local_dir(GENUI_LOCAL / "prompt", "/genui/prompt")
    .add_local_dir(GENUI_LOCAL / "tools", "/genui/tools", ignore=["__pycache__", "openui", "spike"])
)


@app.function(image=image, gpu=GPU, volumes={str(ROOT): volume}, timeout=24 * 3600, scaledown_window=600,
              secrets=[modal.Secret.from_name("genui-vllm-key")], max_containers=1)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=8000, startup_timeout=1800)
def serve() -> None:
    sys.path.insert(0, "/genui/tools")
    from vllm_session import vllm_command

    # vLLM reads VLLM_API_KEY from the secret and refuses requests without it.
    subprocess.Popen(vllm_command(SERVE_MODEL, SERVED_NAME, prefix_caching=True))


@app.function(image=image, gpu=GPU, volumes={str(ROOT): volume}, timeout=3 * 3600)
def session(servers: list[dict], tag: str) -> dict:
    sys.path.insert(0, "/genui/tools")
    from vllm_session import run_session

    res = run_session(servers, ROOT / "runs" / "spike" / tag, VLLM_IMAGE)
    volume.commit()
    return res


@app.local_entrypoint()
def run_session(spec: str, tag: str) -> None:
    res = session.remote(json.loads(Path(spec).read_text()), tag)
    local = GENUI_LOCAL / "spike" / f"{tag}.json"
    local.write_text(json.dumps(res, indent=1))
    print(f"results -> {local}")
