"""Modal launcher for the Halo side of the genui project: model download, Halo training jobs and checks.

Every job runs genui/train/spike_tasks.py inside Halo 1.3.0's public image (public.ecr.aws/whitecircle/halo:hopper-1.3.0),
GPU jobs on one H200. Files live on the Modal Volume ``genui-halo`` (v2), mounted at /mnt/halo; the model is pinned to
one Hub commit (spike_tasks.MODEL_REV). genui/tools/hfjobs.py runs the same tasks on Hugging Face Jobs.

    modal run genui/train/modal_halo.py::run_download
    modal run genui/train/modal_halo.py::run_pipeline --steps sft,merge,hf_logprobs,dpo,grpo
"""

import json
import os
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
GPU = os.environ.get("GENUI_GPU", "H200") or None  # empty: register GPU functions on CPU (CPU-only runs)
ROOT = Path("/mnt/halo")
GENUI_REMOTE = Path("/genui")
GENUI_LOCAL = Path(__file__).resolve().parents[1]

app = modal.App("genui-halo")
volume = modal.Volume.from_name("genui-halo", create_if_missing=True, version=2)

halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/tmp/halo", "HALO_DATA_ROOT": "/mnt/halo"})
    .add_local_dir(GENUI_LOCAL / "train", str(GENUI_REMOTE / "train"), ignore=["__pycache__", "*.pyc"])
    .add_local_dir(GENUI_LOCAL / "tools", str(GENUI_REMOTE / "tools"), ignore=["__pycache__", "*.pyc", "openui"])
)


def _tasks():
    sys.path.insert(0, str(GENUI_REMOTE / "train"))
    import spike_tasks

    return spike_tasks


@app.function(image=halo_image, volumes={str(ROOT): volume}, timeout=3 * 3600, cpu=4, memory=8192)
def download() -> dict:
    res = _tasks().fetch()
    volume.commit()
    return res


@app.function(image=halo_image.env({"HF_HUB_OFFLINE": "1"}), volumes={str(ROOT): volume}, timeout=3600, cpu=16,
              memory=65536)
def cpu_task(name: str, kwargs: dict) -> dict:
    """verify_names, logprob_prompts or prep_check of spike_tasks."""
    t = _tasks()
    res = getattr(t, name)(**kwargs)
    volume.commit()
    return res


@app.function(image=halo_image.env({"HF_HUB_OFFLINE": "1"}), gpu=GPU, volumes={str(ROOT): volume}, timeout=3 * 3600,
              cpu=8, memory=131072)
def pipeline(steps: list[str]) -> dict:
    res = _tasks().pipeline(steps, GENUI_REMOTE)
    volume.commit()
    return res


@app.local_entrypoint()
def run_download() -> None:
    print(json.dumps(download.remote(), indent=1))


@app.local_entrypoint()
def run_cpu_task(name: str, kwargs: str = "{}") -> None:
    print(json.dumps(cpu_task.remote(name, json.loads(kwargs)), indent=1)[:6000])


@app.local_entrypoint()
def run_pipeline(steps: str = "names,sft,merge,hf_logprobs,dpo,grpo") -> None:
    print(json.dumps(pipeline.remote(steps.split(",")), indent=1)[:8000])
