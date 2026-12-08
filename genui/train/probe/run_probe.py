"""Validation probe of one served model: samples the frozen probe items (build_probe.py) through run_eval.py's own
client, scores them with run_eval.py's score_item and the validator, and writes report.json + report.md.

Every trigger-mode item (ui, text, toolcall, followup) is sent under each --configs system prompt at its own effort
(low); the replay items go without a system prompt of ours (their own, if any) at their own effort (high).

    VLLM_SERVER_URL=http://localhost:8000/v1 python run_probe.py --label base --configs trigger,official --out-root R
    python run_probe.py --rescore --out-dir R/base/seed0                      (scores saved responses, no server)

Headline metric, fixed before any trained model was probed: probe UI Score = mean run_eval ui_score over the ui,
text and followup items (toolcall items are judged by the decision accuracy only).
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx

HERE = Path(__file__).resolve().parent
GENUI = HERE.parents[1]
sys.path[:0] = [str(GENUI / "eval"), str(GENUI / "eval" / "validator"), str(GENUI / "data")]
import run_eval  # noqa: E402
from metrics import load_taxonomy  # noqa: E402
from openui_validator import validate_many  # noqa: E402

REPLAY_CONFIG = "none"
SAMPLING = {"temperature": 0.8, "top_p": 0.95, "max_tokens": 8192, "concurrency": 64, "extra_body": {}}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def share(flags):
    flags = list(flags)
    return {"k": sum(flags), "n": len(flags), "rate": round(sum(flags) / len(flags), 4) if flags else None}


def response_file(out_dir, config):
    return out_dir / ("responses_replay_none.jsonl" if config == "replay" else f"responses_{config}.jsonl")


async def sample(args, items, out_dir):
    trigger_items = [it for it in items if it["probe_kind"] != "replay"]
    replay_items = [it for it in items if it["probe_kind"] == "replay"]
    efforts = {it["reasoning_effort"] for it in trigger_items}, {it["reasoning_effort"] for it in replay_items}
    if any(len(e) > 1 for e in efforts):
        raise SystemExit(f"one effort per item group expected, got {efforts}")
    trigger_effort, replay_effort = (next(iter(e), None) for e in efforts)
    headers = {"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', 'EMPTY')}"}
    timings = {}
    async with httpx.AsyncClient(base_url=args.server_url.rstrip("/"), headers=headers, timeout=900,
                                 limits=httpx.Limits(max_connections=args.concurrency + 4)) as client:
        model = await run_eval.resolve_model(client, None)
        runs = [(c, trigger_items, trigger_effort) for c in args.configs if trigger_items]
        runs += [("replay", replay_items, replay_effort)] if replay_items else []
        for config, group, effort in runs:
            run_args = SimpleNamespace(seed=args.seed, reasoning_effort=effort, **{**SAMPLING, "concurrency": args.concurrency})
            system_config = REPLAY_CONFIG if config == "replay" else config
            print(f"[probe {args.label}] {config}: {len(group)} items at effort {effort}", flush=True)
            timings[config] = await run_eval.sample_config(run_args, client, model, system_config, group,
                                                           response_file(out_dir, config))
    return model, timings


def failure_codes(verdict):
    """Why the validator rejected a program: its error codes, or the state it reports without one."""
    codes = [e.get("code") for e in verdict.get("errors") or []]
    for flag, code in (("fatal", "fatal"), ("incomplete", "incomplete"), ("unclosed_fence", "unclosed-fence"),
                       ("unresolved", "unresolved-reference")):
        if verdict.get(flag):
            codes.append(code)
    return codes or ["unreported"]


def predicted_action(resp, verdict):
    if resp.get("tool_calls"):
        return "tool"
    return "ui" if verdict["has_code"] else "text"


def score(items, responses, config, families, classes):
    """(item, metrics, response, verdict) per item; an edit follow-up is validated as a patch of its base program."""
    by_id = {r["item_id"]: r for r in responses if "error" not in r}
    errors = {r["item_id"]: r for r in responses if "error" in r}
    resp = [by_id.get(it["id"]) or errors.get(it["id"]) or {"error": "missing"} for it in items]
    verdicts = validate_many([r.get("content", "") if "error" not in r else "" for r in resp],
                             bases=[it.get("base_program") for it in items])
    system_config = REPLAY_CONFIG if config == "replay" else config
    return [(it, run_eval.score_item(v, it, r, system_config, families, classes), r, v)
            for it, r, v in zip(items, resp, verdicts)]


def tokens(rows):
    return {"completion_median": median([r.get("completion_tokens") for _, _, r, _ in rows]),
            "completion_mean": mean([r.get("completion_tokens") for _, _, r, _ in rows]),
            "reasoning_median": median([r.get("reasoning_tokens") for _, _, r, _ in rows]),
            "finish_length": sum(r.get("finish_reason") == "length" for _, _, r, _ in rows)}


def summarize_trigger(rows):
    ui = [x for x in rows if x[0]["probe_kind"] == "ui"]
    want_ui = [x for x in rows if x[0]["expected_action"] == "ui"]
    headline = [x for x in rows if x[0]["probe_kind"] in ("ui", "text", "followup")]
    invalid = [x for x in want_ui if x[3]["has_code"] and not x[3]["valid"]]
    confusion = Counter(f"{it['expected_action']}->{predicted_action(r, v)}" for it, _, r, v in rows)
    decision = [it["expected_action"] == predicted_action(r, v) for it, _, r, v in rows]
    out = {
        "n": len(rows), "api_errors": sum(m["api_error"] for _, m, _, _ in rows),
        "probe_ui_score": mean([m["ui_score"] for _, m, _, _ in headline]),
        "probe_ui_score_ci95": run_eval.bootstrap_ci([m["ui_score"] for _, m, _, _ in headline]),
        "ui_score_first_turn_ui": mean([m["ui_score"] for _, m, _, _ in ui]),
        "ui_score_first_turn_ui_no_fit": mean([m["ui_score_no_fit"] for _, m, _, _ in ui]),
        "valid_ui_first_turn": share(v["has_code"] and v["valid"] for _, _, _, v in ui),
        "valid_ui_all_expected_ui": share(v["has_code"] and v["valid"] for _, _, _, v in want_ui),
        "valid_given_ui_first_turn": share(v["valid"] for _, _, _, v in ui if v["has_code"]),
        "decision_accuracy": share(decision),
        "decision_by_expected": {a: share(e for (it, _, r, v), e in zip(rows, decision) if it["expected_action"] == a)
                                 for a in ("ui", "text", "tool")},
        "confusion": dict(sorted(confusion.items())),
        "by_kind": {k: {"n": sum(it["probe_kind"] == k for it, *_ in rows),
                        "ui_score": mean([m["ui_score"] for it, m, _, _ in rows if it["probe_kind"] == k]),
                        "decision": share(e for (it, *_), e in zip(rows, decision) if it["probe_kind"] == k)}
                    for k in ("ui", "text", "toolcall", "followup")},
        "given_ui_first_turn": {k: mean([m.get(k) for _, m, _, v in ui if v["has_code"]]) for k in
                                ("fidelity", "coverage", "component_fit", "url_fidelity")},
        "invalid_ui_error_codes": dict(Counter(c for *_, v in invalid for c in failure_codes(v)).most_common()),
        "invalid_ui_items_by_first_error": dict(Counter(failure_codes(v)[0] for *_, v in invalid).most_common()),
        "tokens": tokens(rows),
        "tokens_by_kind": {k: tokens([x for x in rows if x[0]["probe_kind"] == k]) for k in ("ui", "text", "toolcall", "followup")},
    }
    return out


def summarize_replay(rows):
    want_tool = [x for x in rows if x[0]["expected_action"] == "tool"]
    want_text = [x for x in rows if x[0]["expected_action"] == "text"]
    return {"n": len(rows), "api_errors": sum(m["api_error"] for _, m, _, _ in rows),
            "with_reasoning": share(bool((r.get("reasoning") or "").strip()) for _, _, r, _ in rows),
            "tool_call_when_expected": share(bool(r.get("tool_calls")) for _, _, r, _ in want_tool),
            "tool_call_when_not_expected": share(bool(r.get("tool_calls")) for _, _, r, _ in want_text),
            # an openui-lang fence or a program the validator accepts; has_code alone also fires on other code blocks
            "openui_without_trigger": share("```openui-lang" in (r.get("content") or "") or (v["has_code"] and v["valid"])
                                            for _, _, r, v in rows),
            "validator_has_code_without_trigger": share(v["has_code"] for *_, v in rows),
            "tokens": tokens(rows)}


def write_report(out_dir, items, configs, header):
    families, classes = load_taxonomy()
    trigger_items = [it for it in items if it["probe_kind"] != "replay"]
    replay_items = [it for it in items if it["probe_kind"] == "replay"]
    report = {**header, "configs": {}}
    for config in configs:
        rows = score(trigger_items, run_eval.load_jsonl(response_file(out_dir, config)), config, families, classes)
        report["configs"][config] = summarize_trigger(rows)
        with open(out_dir / f"scored_{config}.jsonl", "w") as fh:
            for it, m, r, v in rows:
                fh.write(json.dumps({"item_id": it["id"], "kind": it["probe_kind"], "family": it["family"],
                                     "expected": it["expected_action"], "predicted": predicted_action(r, v),
                                     "errors": failure_codes(v) if v["has_code"] and not v["valid"] else [],
                                     "metrics": m},
                                    ensure_ascii=False) + "\n")
    rows = score(replay_items, run_eval.load_jsonl(response_file(out_dir, "replay")), "replay", families, classes)
    report["replay"] = summarize_replay(rows)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(markdown(report))
    print(markdown(report))


def markdown(rep):
    cfgs = list(rep["configs"])
    lines = [f"# Validation probe: {rep['label']}", "", f"Model `{rep['model']}`, items `{rep['items']}` "
             f"(sha256 {rep['items_sha256'][:12]}), sampling seed {rep['seed']}.", "",
             "| Trigger-mode items | " + " | ".join(cfgs) + " |", "|---|" + "---|" * len(cfgs)]

    def row(name, get):
        vals = []
        for c in cfgs:
            v = get(rep["configs"][c])
            if isinstance(v, dict) and "rate" in v:
                v = f"{v['rate']:.3f} ({v['k']}/{v['n']})" if v["rate"] is not None else "—"
            vals.append("—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        lines.append(f"| {name} | " + " | ".join(vals) + " |")

    row("Probe UI Score (ui + text + followup)", lambda s: s["probe_ui_score"])
    row("UI Score, first-turn UI items", lambda s: s["ui_score_first_turn_ui"])
    row("Valid UI, first-turn UI items", lambda s: s["valid_ui_first_turn"])
    row("Valid UI, every item expecting UI", lambda s: s["valid_ui_all_expected_ui"])
    row("Valid among answers with UI (first turn)", lambda s: s["valid_given_ui_first_turn"])
    row("Decision UI / text / tool", lambda s: s["decision_accuracy"])
    for a in ("ui", "text", "tool"):
        row(f"Decision, expected {a}", lambda s, a=a: s["decision_by_expected"][a])
    row("Completion tokens (median)", lambda s: s["tokens"]["completion_median"])
    row("Reasoning tokens (median)", lambda s: s["tokens"]["reasoning_median"])
    row("Hit max_tokens", lambda s: s["tokens"]["finish_length"])
    row("API errors", lambda s: s["api_errors"])
    rp = rep["replay"]

    def fmt(v):
        return f"{v['rate']:.3f} ({v['k']}/{v['n']})" if v["rate"] is not None else "—"

    lines += ["", "| Chat without the trigger (replay, effort high) | |", "|---|---|",
              f"| Reasons | {fmt(rp['with_reasoning'])} |",
              f"| Calls the tool when the target does | {fmt(rp['tool_call_when_expected'])} |",
              f"| Calls a tool when the target does not | {fmt(rp['tool_call_when_not_expected'])} |",
              f"| OpenUI without the trigger | {fmt(rp['openui_without_trigger'])} |",
              f"| Any code block the validator flags (incl. Python) | {fmt(rp['validator_has_code_without_trigger'])} |",
              f"| Completion / reasoning tokens (median) | {rp['tokens']['completion_median']} / "
              f"{rp['tokens']['reasoning_median']} |", ""]
    for c in cfgs:
        lines.append(f"- `{c}` confusion (expected->predicted): {rep['configs'][c]['confusion']}; invalid UI, first "
                     f"error: {rep['configs'][c]['invalid_ui_items_by_first_error']}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label")
    ap.add_argument("--configs", default="trigger", help="system prompts for the trigger-mode items (run_eval names)")
    ap.add_argument("--items", default=str(HERE / "items.jsonl"))
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--out-root", default=None, help="outputs go to <out-root>/<label>/seed<seed>/")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--concurrency", type=int, default=SAMPLING["concurrency"], help="requests in flight")
    ap.add_argument("--rescore", action="store_true", help="score the saved responses of --out-dir again")
    args = ap.parse_args()
    args.configs = [c for c in args.configs.split(",") if c]
    if unknown := set(args.configs) - set(run_eval.SYSTEMS):
        raise SystemExit(f"unknown configs {sorted(unknown)}")
    if args.rescore:
        out_dir = Path(args.out_dir)
        header = json.loads((out_dir / "report.json").read_text())
        header.pop("configs"), header.pop("replay")
        items = run_eval.load_jsonl(out_dir / "items.jsonl")
        return write_report(out_dir, items, list(json.loads((out_dir / "report.json").read_text())["configs"]), header)
    if not args.server_url:
        sys.exit("set VLLM_SERVER_URL or pass --server-url")
    out_dir = Path(args.out_dir or Path(args.out_root) / args.label / f"seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = Path(args.items)
    items = run_eval.load_jsonl(items_path)
    (out_dir / "items.jsonl").write_bytes(items_path.read_bytes())
    meta = json.loads(items_path.with_name("meta.json").read_text())
    model, timings = asyncio.run(sample(args, items, out_dir))
    header = {"label": args.label, "model": model, "items": items_path.name, "items_sha256": meta["items_sha256"],
              "seed": args.seed, "sampling": SAMPLING, "timings": timings}
    write_report(out_dir, items, args.configs, header)


if __name__ == "__main__":
    main()
