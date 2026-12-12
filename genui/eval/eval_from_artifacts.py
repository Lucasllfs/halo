"""finetune.eval_command without the Hub copy of the model: rebuilds the evaluated model from the public base and the
mirrored adapter (genui/tools/fetch_artifacts.py model, checked byte for byte against the evaluated model's sha256),
then runs serve_and_eval.py on that local directory. Every argument but --model-dir goes to serve_and_eval.py.

    python3 genui/eval/eval_from_artifacts.py --work /tmp/genui-eval --sync-to /tmp/genui-eval-out \
        --run "run_eval.sh --label ours --seed 0 --configs trigger"

--model-dir (default /tmp/genui-model) needs about 40 GB: the base release and the merged copy. A directory that was
already built and verified is reused, so later seeds skip the download and the merge.
"""

import argparse
import subprocess
import sys
from pathlib import Path

GENUI = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="/tmp/genui-model")
    args, rest = ap.parse_known_args()
    if any(a == "--model" or a.startswith("--model=") for a in rest):
        sys.exit("[genui] --model is set here from --model-dir")
    subprocess.run([sys.executable, str(GENUI / "tools" / "fetch_artifacts.py"), "model", "--out", args.model_dir],
                   check=True)
    merged = Path(args.model_dir) / "merged"
    sys.exit(subprocess.run([sys.executable, str(GENUI / "eval" / "serve_and_eval.py"), "--model", str(merged), *rest])
             .returncode)


if __name__ == "__main__":
    main()
