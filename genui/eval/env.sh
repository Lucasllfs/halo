# Sourced by run_eval.sh and run_general.sh: installs the pinned requirements once into genui/eval/.deps
# (vendored on PYTHONPATH, nothing else on the host changes); the validator then runs the wheel's pinned Node.
# GENUI_EVAL_PYTHON picks the interpreter (default python3, 3.10+).
EVAL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${GENUI_EVAL_PYTHON:-python3}
DEPS=${GENUI_EVAL_DEPS:-$EVAL_DIR/.deps}
STAMP="$DEPS/.requirements.sha"
WANT=$("$PY" -c "import hashlib,sys; print(sys.version_info[:2], hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$EVAL_DIR/requirements.txt")
if [ "$(cat "$STAMP" 2>/dev/null)" != "$WANT" ]; then
  rm -rf "$DEPS"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --quiet --python "$PY" --target "$DEPS" -r "$EVAL_DIR/requirements.txt"
  else
    "$PY" -m pip install --quiet --disable-pip-version-check --target "$DEPS" -r "$EVAL_DIR/requirements.txt"
  fi
  echo "$WANT" > "$STAMP"
fi
export PYTHONPATH="$DEPS${PYTHONPATH:+:$PYTHONPATH}"
export OPENUI_TELEMETRY_DISABLED=1 DO_NOT_TRACK=1
