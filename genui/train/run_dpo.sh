#!/usr/bin/env bash
# genui DPO round, after run_sft.sh in the same GENUI_OUT: download the pinned pairs, check how Halo tokenizes them,
# train a new attention LoRA by DPO on the SFT model folded into the attention (genui/train/inkling2-mini-genui-dpo.yaml;
# with the adapter off the model is the SFT one, the DPO reference), and fold that adapter in too.
#
# Needs $GENUI_OUT/model (the release) and $GENUI_OUT/merged (the SFT model), as run_sft.sh leaves them:
#   SFT_CHECKPOINT=642 bash genui/train/run_sft.sh && bash genui/train/run_dpo.sh   (genui/train/run_all.sh)
#   bash genui/train/run_dpo.sh --max_steps=10      # extra arguments go to scripts/training/preference/dpo.py
#
# Writes data/dpo_v1*, dpo_config.yaml, dpo_train.log, dpo_run/checkpoint-*/ and final/ under GENUI_OUT, outside the
# repository. Nothing is uploaded. HF_TOKEN is used only if it is set.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${GENUI_OUT:-${HALO_DATA_ROOT:-/tmp}/genui-sft}
MODEL_REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
DATA_ID=Lucasllfs/inkling-ui-data
DPO_DATA_REV=${DPO_DATA_REV:?set DPO_DATA_REV to the inkling-ui-data commit that holds dpo_v1/train.jsonl}
DPO_DATA_FILE=${DPO_DATA_FILE:-dpo_v1/train.jsonl}
RECIPE="$REPO/genui/train/inkling2-mini-genui-dpo.yaml"

OUT=$(cd "$OUT" && pwd)
case "$OUT/" in "$REPO"/*) echo "[run_dpo] GENUI_OUT ($OUT) must be outside the repository" >&2; exit 1 ;; esac
for d in model merged; do
  test -f "$OUT/$d/config.json" || { echo "[run_dpo] $OUT/$d is missing: run run_sft.sh first" >&2; exit 1; }
done
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "[run_dpo] repo $REPO at $(git rev-parse HEAD 2>/dev/null || echo 'no git'), outputs in $OUT"

# 1. Halo from this checkout (as in run_sft.sh).
python - "$REPO" <<'PY'
import os, sys
import halo
want = os.path.join(os.path.realpath(sys.argv[1]), "halo", "__init__.py")
got = os.path.realpath(halo.__file__)
print(f"[run_dpo] halo from {got}")
if got != want:
    sys.exit(f"[run_dpo] halo is imported from {got}, not from this checkout ({want})")
PY

# 2. The pinned pairs: chat prompt, chosen and rejected assistant turns, tools and effort, as the SFT rows.
python - "$OUT" "$DATA_ID" "$DPO_DATA_REV" "$DPO_DATA_FILE" <<'PY'
import shutil, sys
from datasets import load_dataset
from huggingface_hub import hf_hub_download
out, data_id, rev, name = sys.argv[1:]
path = hf_hub_download(data_id, name, repo_type="dataset", revision=rev, local_dir=f"{out}/data")
shutil.copy(path, f"{out}/data/dpo_pairs.jsonl")
ds = load_dataset("json", data_files={"train": path})
ds = ds.select_columns(["prompt", "chosen", "rejected", "tools", "reasoning_effort"])
ds.save_to_disk(f"{out}/data/dpo_v1_pairs")
print(f"[run_dpo] pairs {data_id}/{name}@{rev[:8]}: {ds.num_rows}")
PY

# 3. Halo's DPO tokenization of the first pairs must give the rendered texts' ids, terminators included.
python genui/tools/check_pairs.py --pairs "$OUT/data/dpo_pairs.jsonl" --model "$OUT/merged" --n 64 \
  --out "$OUT/pair_check.json" || { echo "[run_dpo] pair check failed: see $OUT/pair_check.json" >&2; exit 1; }

# 4. The recipe with this run's paths.
python - "$RECIPE" "$OUT" <<'PY'
import sys
import yaml
recipe, out = sys.argv[1:]
cfg = yaml.safe_load(open(recipe))
cfg.update(model_name_or_path=f"{out}/merged", dataset=[f"{out}/data/dpo_v1_pairs"], output_dir=f"{out}/dpo_run")
yaml.safe_dump(cfg, open(f"{out}/dpo_config.yaml", "w"), sort_keys=False)
PY

# 5. Train.
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python scripts/training/preference/dpo.py "$OUT/dpo_config.yaml" "$@" 2>&1 \
  | tee "$OUT/dpo_train.log"

# 6. Fold the DPO adapter into the SFT model's attention.
LAST=$(ls -d "$OUT"/dpo_run/checkpoint-* | sort -V | tail -1)
test -f "$LAST/trainer_state.json" || { echo "[run_dpo] $LAST is incomplete" >&2; exit 1; }
rm -rf "$OUT/final"
python genui/tools/merge_attn_lora.py merge --base "$OUT/merged" --adapter "$LAST" --out "$OUT/final" \
  --name-map genui/tools/inkling2_mini_attn_name_map.json --base-revision "$MODEL_REV"
echo "[run_dpo] done: adapter $LAST, final model $OUT/final"
