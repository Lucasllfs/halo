"""Merge scenario runs into one clean TRAIN set: valid OpenAI tool schemas, consistent calls/results,
train families only, no reserved (eval-only) topics, cross-run dedup. Prints a JSON report.

  python clean_scenarios.py --inputs runs/full/*/scenarios.jsonl --out runs/clean/scenarios.jsonl
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from gen_scenarios import FAMILIES, Dedup

NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
RESERVED_RE = re.compile(r"\b(recipes?|receitas?|flash ?cards?|quiz(zes)?|tracking number|rastreio|rastreamento|"
                         r"standings|classifica[cç][aã]o do campeonato|league table)\b", re.I)


def tool_schema_error(tool):
    if not isinstance(tool, dict) or tool.get("type", "function") != "function":
        return "tool is not a function"
    fn = tool.get("function")
    if not isinstance(fn, dict) or not NAME_RE.match(str(fn.get("name", ""))):
        return "bad function name"
    params = fn.get("parameters", {"type": "object", "properties": {}})
    if not isinstance(params, dict) or params.get("type") != "object":
        return "parameters is not an object schema"
    props = params.get("properties", {})
    if not isinstance(props, dict):
        return "properties is not a dict"
    for name, spec in props.items():
        if not isinstance(spec, dict) or not ({"type", "anyOf", "oneOf", "enum", "$ref"} & spec.keys()):
            return f"property {name} has no type"
        if spec.get("type") == "array" and not isinstance(spec.get("items", {}), dict):
            return f"property {name} has bad items"
    req = params.get("required", [])
    if not isinstance(req, list) or any(r not in props for r in req):
        return "required lists unknown properties"
    return None


def scenario_error(sc, train_ids, canonical_tools):
    if sc["family"] not in train_ids:
        return "not a train family"
    if sc.get("tool_mode") == "canonical":
        sc["tools"] = canonical_tools[sc["family"]]
    if RESERVED_RE.search(sc["user_request"]):
        return "reserved topic"
    for tool in sc.get("tools") or []:
        err = tool_schema_error(tool)
        if err:
            return err
    names = [t["function"]["name"] for t in sc.get("tools") or []]
    if len(set(names)) != len(names):
        return "duplicate tool names"
    ids = [c.get("id") for c in sc.get("tool_calls") or []]
    if len(set(ids)) != len(ids):
        return "duplicate call ids"
    params = {t["function"]["name"]: t["function"].get("parameters") or {} for t in sc.get("tools") or []}
    for c in sc.get("tool_calls") or []:
        name, args_ = c["function"]["name"], c["function"].get("arguments")
        if name not in params or not isinstance(args_, dict):
            return "bad tool call"
        props = params[name].get("properties") or {}
        if props and not set(args_) <= set(props):
            return "call arguments not in schema"
        if any(r not in args_ for r in params[name].get("required") or []):
            return "call misses required arguments"
    if {r.get("tool_call_id") for r in sc.get("tool_results") or []} != set(ids):
        return "results do not match calls"
    if sc["group"] == "tool" and not ids:
        return "tool family without calls"
    if len(json.dumps(sc.get("tool_results"), ensure_ascii=False)) > 24000:
        return "tool results too long"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    families = yaml.safe_load(Path(FAMILIES).read_text())["families"]
    train_ids = {f["id"] for f in families if f["split"] == "train"}
    canonical_tools = {f["id"]: f.get("tools", []) for f in families}
    dedup, seen_ids, kept = Dedup(), set(), []
    reasons = Counter()
    total = 0
    for path in args.inputs:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            total += 1
            sc = json.loads(line)
            err = scenario_error(sc, train_ids, canonical_tools)
            if err is None and (sc["id"] in seen_ids or not dedup.add(sc["family"], sc["user_request"])):
                err = "duplicate"
            if err:
                reasons[err] += 1
                continue
            seen_ids.add(sc["id"])
            kept.append(sc)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for sc in kept:
            fh.write(json.dumps(sc, ensure_ascii=False) + "\n")
    report = {"input": total, "kept": len(kept), "dropped": dict(reasons),
              "by_family": dict(Counter(s["family"] for s in kept)), "by_group": dict(Counter(s["group"] for s in kept)),
              "by_language": dict(Counter(s["language"] for s in kept)),
              "by_generator": dict(Counter(s["generator"] for s in kept)),
              "edge_cases": dict(Counter(s.get("edge_case") for s in kept if s["group"] == "tool")),
              "tool_mode": dict(Counter(s.get("tool_mode") for s in kept if s["group"] == "tool"))}
    Path(args.out).with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
