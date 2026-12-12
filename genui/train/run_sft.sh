#!/usr/bin/env bash
# genui SFT, end to end on one GPU: download the pinned model and data, check what Halo will train on, train
# (genui/train/inkling2-mini-genui-sft.yaml), and fold the last adapter (or checkpoint-$SFT_CHECKPOINT) into the
# release's attention.
#
# Run from a clean checkout mounted at /workspace in public.ecr.aws/whitecircle/halo:hopper-1.3.0 (one H200):
#   bash genui/train/run_sft.sh                      # the full run (~2.5 h)
#   bash genui/train/run_sft.sh --max_steps=10       # extra arguments go to scripts/training/sft.py
#
# Everything is written under GENUI_OUT (default $HALO_DATA_ROOT/genui-sft, else /tmp/genui-sft), outside the
# repository: model/, data/, config.yaml, train.log, run/checkpoint-*/ and merged/. Nothing is uploaded. HF_TOKEN is
# used only if it is set; the model and the data are public. With GENUI_ARTIFACTS_URL set, the data comes from that
# file mirror instead of the Hub (genui/tools/fetch_artifacts.py, checked against genui/release/MANIFEST.sha256).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${GENUI_OUT:-${HALO_DATA_ROOT:-/tmp}/genui-sft}
MODEL_ID=thinkingmachines/Inkling-2-Mini
MODEL_REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
DATA_ID=Lucasllfs/inkling-ui-data
DATA_REV=7705ce2841ba2156fd7da9fd14b2e1c04951f997
RECIPE="$REPO/genui/train/inkling2-mini-genui-sft.yaml"

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
case "$OUT/" in "$REPO"/*) echo "[run_sft] GENUI_OUT ($OUT) must be outside the repository" >&2; exit 1 ;; esac
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "[run_sft] repo $REPO at $(git rev-parse HEAD 2>/dev/null || echo 'no git'), outputs in $OUT"

# 1. Halo must come from this checkout: the image's own copy (1.3.0) masks Inkling's reasoning out of the loss.
python - "$REPO" <<'EOF'
import os, sys
import halo
want = os.path.join(os.path.realpath(sys.argv[1]), "halo", "__init__.py")
got = os.path.realpath(halo.__file__)
print(f"[run_sft] halo from {got}")
if got != want:
    sys.exit(f"[run_sft] halo is imported from {got}, not from this checkout ({want}): mount the checkout at "
             "/workspace or put it first on PYTHONPATH")
EOF

# 2. The pinned model and data.
python - "$OUT" "$MODEL_ID" "$MODEL_REV" "$DATA_ID" "$DATA_REV" "${GENUI_ARTIFACTS_URL:-}" <<'EOF'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
out, model_id, model_rev, data_id, data_rev, mirror = sys.argv[1:]
snapshot_download(model_id, revision=model_rev, local_dir=f"{out}/model", max_workers=16)
if not mirror:
    for split in ("train", "validation"):
        hf_hub_download(data_id, f"sft_v1/{split}.jsonl", repo_type="dataset", revision=data_rev, local_dir=f"{out}/data")
print(f"[run_sft] model {model_id}@{model_rev[:8]}, data {mirror or data_id + '@' + data_rev[:8]}")
EOF
if [ -n "${GENUI_ARTIFACTS_URL:-}" ]; then
  python genui/tools/fetch_artifacts.py dataset --out "$OUT/data"
fi

# 3. The splits as one dataset (train, and validation as the eval set), as Halo loads a .jsonl.
python - "$OUT" <<'EOF'
import sys
from datasets import load_dataset
out = sys.argv[1]
ds = load_dataset("json", data_files={s: f"{out}/data/sft_v1/{s}.jsonl" for s in ("train", "validation")})
ds.save_to_disk(f"{out}/data/sft_v1_splits")
print(f"[run_sft] rows: {ds.num_rows}")
EOF

# 4. What Halo trains on, for the first rows of each split: the final turn, reasoning included, and nothing else.
python - "$OUT" <<'EOF'
import itertools, sys
out = sys.argv[1]
with open(f"{out}/data/label_check_rows.jsonl", "w") as fh:
    for split in ("train", "validation"):
        with open(f"{out}/data/sft_v1/{split}.jsonl") as rows:
            fh.writelines(itertools.islice(rows, 32))
EOF
python genui/tools/check_labels.py --rows "$OUT/data/label_check_rows.jsonl" --model "$OUT/model" \
  --out "$OUT/label_check.json" > "$OUT/label_check.log" \
  || { cat "$OUT/label_check.log"; echo "[run_sft] label check failed: see $OUT/label_check.json" >&2; exit 1; }
echo "[run_sft] label check: 64 rows, final turn with reasoning in the loss, 0 problems"

# 5. The recipe with this run's paths.
python - "$RECIPE" "$OUT" <<'EOF'
import sys
import yaml
recipe, out = sys.argv[1:]
cfg = yaml.safe_load(open(recipe))
cfg.update(model_name_or_path=f"{out}/model", dataset=[f"{out}/data/sft_v1_splits"], output_dir=f"{out}/run")
yaml.safe_dump(cfg, open(f"{out}/config.yaml", "w"), sort_keys=False)
EOF

# 6. Train.
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python scripts/training/sft.py "$OUT/config.yaml" "$@" 2>&1 \
  | tee "$OUT/train.log"

# 7. Fold the adapter into the release's BF16 attention; every other byte of the release is copied. The last
#    checkpoint, or checkpoint-$SFT_CHECKPOINT when it is set (the one chosen on the validation probe).
if [ -n "${SFT_CHECKPOINT:-}" ]; then LAST="$OUT/run/checkpoint-$SFT_CHECKPOINT"
else LAST=$(ls -d "$OUT"/run/checkpoint-* | sort -V | tail -1); fi
test -f "$LAST/trainer_state.json" || { echo "[run_sft] $LAST is incomplete" >&2; exit 1; }
rm -rf "$OUT/merged"
python genui/tools/merge_attn_lora.py merge --base "$OUT/model" --adapter "$LAST" --out "$OUT/merged" \
  --name-map genui/tools/inkling2_mini_attn_name_map.json --base-revision "$MODEL_REV"
echo "[run_sft] done: adapter $LAST, merged model $OUT/merged"
