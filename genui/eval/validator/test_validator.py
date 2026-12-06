"""Checks the bundled validator against OpenUI's spec/fixtures/1.0 (level 1) and hand-written programs.

Usage: python test_validator.py <path to openui repo>/spec/fixtures/1.0
"""

import json
import sys
from collections import Counter
from pathlib import Path

from openui_validator import validate_many

HAND_CASES = [
    # (name, text, expect_valid, expect_has_code)
    ("inline-table", 'Here are the numbers:\n\n```openui-lang\nroot = Card([h, tbl])\nh = CardHeader("Sales", "Q3")\n'
     'tbl = Table([Col("Region", ["North", "South"]), Col("Revenue ($k)", [120.5, 98], "number")])\n```\n\nNorth leads.',
     True, True),
    ("plain-text", "Paris is the capital of France.", False, False),
    ("unknown-component", '```openui-lang\nroot = Card([x])\nx = Sparkline([1, 2, 3])\n```', False, True),
    ("missing-ref", '```openui-lang\nroot = Card([h, chart])\nh = CardHeader("Weather")\n```', False, True),
    ("wrong-root", '```openui-lang\nroot = Stack([h])\nh = CardHeader("x")\n```', False, True),
    ("form", '```openui-lang\nroot = Card([f])\nf = Form("contact", btns, [fc1])\nbtns = Buttons([Button("Send", @ToAssistant("Submit"), "primary")])\n'
     'fc1 = FormControl("Email", Input("email", "you@example.com", "email", { required: true }))\n```', True, True),
    ("line-chart", '```openui-lang\nroot = Card([c])\nc = LineChart(["Mon", "Tue"], [Series("High (°C)", [21, 23.5])], "linear", "Day", "°C")\n```', True, True),
    ("orphan", '```openui-lang\nroot = Card([h])\nh = CardHeader("x")\nunused = TextContent("y")\n```', True, True),
]


def summarize_errors(errors):
    return Counter((e["code"], e.get("statementId")) for e in errors)


def errors_match(expected, got):
    exp = list(expected)
    remaining = Counter(summarize_errors(got))
    for e in exp:
        key = (e["code"], e.get("statementId"))
        if remaining[key] > 0:
            remaining[key] -= 1
        elif e.get("statementId") is None:
            hit = next((k for k, v in remaining.items() if k[0] == e["code"] and v > 0), None)
            if hit is None:
                return False
            remaining[hit] -= 1
        else:
            return False
    return sum(remaining.values()) == 0


def run_fixtures(root_dir):
    library = root_dir / "library.json"
    cases = []
    for exp_path in sorted(root_dir.glob("*/*/expected.json")):
        case = exp_path.parent
        if (case / "patch.oui").exists():
            continue
        if (case / "input.oui").exists():
            text = (case / "input.oui").read_text()
        elif (case / "chunks.json").exists():
            text = "".join(json.loads((case / "chunks.json").read_text()))
        else:
            continue
        cases.append((case, text, json.loads(exp_path.read_text())))
    verdicts = validate_many([t for _, t, _ in cases], schema=library, root="Stack", program=True)
    passed, failed = 0, []
    for (case, _, exp), got in zip(cases, verdicts):
        ok = (errors_match(exp.get("errors", []), got["errors"])
              and set(exp.get("unresolved", [])) == set(got["unresolved"])
              and set(exp.get("orphans", [])) == set(got["orphaned"])
              and bool(exp.get("incomplete", False)) == got["incomplete"]
              and (exp.get("root") is None) == (got["root_type"] is None))
        if ok:
            passed += 1
        else:
            failed.append(f"{case.parent.name}/{case.name}")
    return passed, len(cases), failed


def run_hand_cases():
    verdicts = validate_many([t for _, t, _, _ in HAND_CASES])
    failures = []
    for (name, _, want_valid, want_code), got in zip(HAND_CASES, verdicts):
        if got["valid"] != want_valid or got["has_code"] != want_code:
            failures.append((name, got["valid"], got["has_code"], got["errors"][:2]))
    return len(HAND_CASES) - len(failures), len(HAND_CASES), failures


if __name__ == "__main__":
    result = {}
    if len(sys.argv) > 1:
        p, n, failed = run_fixtures(Path(sys.argv[1]))
        result["fixtures"] = {"passed": p, "total": n, "failed": failed}
    p, n, failed = run_hand_cases()
    result["hand_cases"] = {"passed": p, "total": n, "failed": failed}
    print(json.dumps(result, indent=1))
