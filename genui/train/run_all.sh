#!/usr/bin/env bash
# The whole genui recipe in one command: SFT (one epoch, the checkpoint chosen on the validation probe folded into the
# attention), then the DPO round on top of it. Same environment and GENUI_OUT as run_sft.sh and run_dpo.sh.
#   DPO_DATA_REV=<commit> bash genui/train/run_all.sh
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SFT_CHECKPOINT=${SFT_CHECKPOINT:-642} bash "$HERE/run_sft.sh"
bash "$HERE/run_dpo.sh"
