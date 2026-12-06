"""Python wrapper around the bundled OpenUI Lang validator (openui_validate.mjs, lang-core 1.2.1)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "openui_validate.mjs"
DEFAULT_SCHEMA = HERE.parent.parent / "prompt" / "openui_library_schema.json"


def find_node() -> str:
    """Node from $NODE_BIN, then the pinned nodejs-wheel-binaries package when installed, then PATH."""
    if os.environ.get("NODE_BIN"):
        return os.environ["NODE_BIN"]
    try:
        from nodejs_wheel import executable  # noqa: PLC0415  (optional pip-installed Node)
    except ImportError:
        found = shutil.which("node")
        if found:
            return found
        raise RuntimeError("No Node.js found: install Node 18+ or `pip install nodejs-wheel-binaries`.") from None
    return str(Path(executable.ROOT_DIR) / "bin" / "node")


def validate_many(texts, schema=DEFAULT_SCHEMA, root="Card", timeout=600, program=False, bases=None):
    """Validate model responses; returns one verdict dict per text, in order.

    program=True parses each text as a bare program (no chat-response code detection).
    bases: optional previous program per text; the response is then merged into it as an edit patch.
    """
    bases = bases or [None] * len(texts)
    payload = "".join(json.dumps({"id": i, "text": t or "", "program": program, "base": b}) + "\n"
                      for i, (t, b) in enumerate(zip(texts, bases)))
    env = {**os.environ, "OPENUI_TELEMETRY_DISABLED": "1", "DO_NOT_TRACK": "1"}
    proc = subprocess.run(
        [find_node(), str(BUNDLE), "--schema", str(schema), "--root", root],
        input=payload, capture_output=True, text=True, timeout=timeout, env=env, check=True,
    )
    out = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if len(out) != len(texts):
        raise RuntimeError(f"validator returned {len(out)} verdicts for {len(texts)} texts: {proc.stderr[-2000:]}")
    return out


def validate(text, **kwargs):
    return validate_many([text], **kwargs)[0]


if __name__ == "__main__":
    import sys
    print(json.dumps(validate(sys.stdin.read()), indent=1))
