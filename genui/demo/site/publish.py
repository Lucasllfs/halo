"""Uploads the built site to a private static HF Space. It never changes the visibility of an existing Space and stops
on a public one. HF_TOKEN comes from the environment.

    npm run build && python publish.py
"""

from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
REPO = "Lucasllfs/inkling-ui"

api = HfApi()
api.create_repo(REPO, repo_type="space", space_sdk="static", private=True, exist_ok=True)
if not api.repo_info(REPO, repo_type="space").private:
    raise SystemExit(f"{REPO} is public: not uploading")
(HERE / "dist" / "README.md").write_text((HERE / "space_README.txt").read_text())
commit = api.upload_folder(repo_id=REPO, repo_type="space", folder_path=HERE / "dist", delete_patterns="assets/*",
                           commit_message="writeup and demo")
print(commit.oid, "private:", api.repo_info(REPO, repo_type="space").private)
