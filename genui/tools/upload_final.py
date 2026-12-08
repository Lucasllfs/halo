"""Uploads the final model to the private repo: the merged weights (ready for vLLM) at the root and the LoRA adapter
under adapter/. Leaves out the release's own card and eval results, which describe the base model; the repo's card is
uploaded apart (genui/MODEL_CARD.md). Never changes the repo's visibility. HF_TOKEN comes from the environment.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-revision", required=True)
    args = ap.parse_args()
    api = HfApi()
    if not api.repo_info(args.repo).private:
        raise SystemExit(f"{args.repo} is public: this step only writes to the private repo")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(Path(args.adapter) / name, Path(tmp) / name)
        config = json.loads((Path(tmp) / "adapter_config.json").read_text())
        config.update(base_model_name_or_path=args.base, revision=args.base_revision)
        (Path(tmp) / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
        api.upload_folder(repo_id=args.repo, folder_path=tmp, path_in_repo="adapter",
                          commit_message="LoRA adapter of sft1 checkpoint-642")
    info = api.upload_folder(repo_id=args.repo, folder_path=args.merged, ignore_patterns=["README.md", ".eval_results/*", ".cache/*",
                             ".gitattributes"], commit_message="sft1 checkpoint-642 folded into the attention of the release")
    print(f"[upload] {args.repo} at {info.oid}")


if __name__ == "__main__":
    main()
