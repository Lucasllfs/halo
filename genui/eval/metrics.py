"""Deterministic UI metrics over validator verdicts: validity, numeric fidelity, fact coverage,
component fit and mode conformity. Shared by data filtering (genui/data) and the eval (genui/eval)."""

import json
import re
from pathlib import Path

import yaml

FAMILIES_PATH = Path(__file__).resolve().parent.parent / "data" / "families.yaml"
NUM_RE = re.compile(r"(?<![\w.])[-+−]?\d[\d,]*(?:\.\d+)?")


def load_taxonomy(path=FAMILIES_PATH):
    data = yaml.safe_load(Path(path).read_text())
    return {f["id"]: f for f in data["families"]}, data["component_classes"]


def _numbers_in(text):
    out = []
    for m in NUM_RE.finditer(str(text)):
        tok = m.group(0).replace("−", "-").replace(",", "")
        try:
            val = float(tok)
        except ValueError:
            continue
        decimals = len(tok.split(".")[1]) if "." in tok else 0
        out.append((val, decimals))
    return out


def _walk_values(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_values(v)
    elif obj is not None:
        yield obj


def source_numbers(scenario):
    """Every number the answer may legitimately show: tool results, the request and today's date."""
    vals = []
    for res in scenario.get("tool_results") or []:
        content = res.get("content")
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                pass
        for v in _walk_values(content):
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                vals.append(float(v))
            else:
                vals.extend(x for x, _ in _numbers_in(v))
    vals.extend(x for x, _ in _numbers_in(scenario.get("user_request", "")))
    vals.extend(x for x, _ in _numbers_in(scenario.get("today", "")))
    return vals


def _supported(val, decimals, sources):
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for s in sources:
        # same value, a rounding of it, or the same value shown in other units (x100 for %, /1000 for k, /1e6 for M)
        for scale in (1, 100, 0.01, 0.001, 1e-6, 1e-9):
            if abs(val - s * scale) <= max(tol, abs(s * scale) * 1e-6):
                return True
    return False


def numeric_fidelity(verdict, scenario, small_int=10):
    """Share of numbers in the UI that come from the sources. None when the UI shows no checkable number."""
    sources = source_numbers(scenario)
    checked, unsupported = 0, []
    texts = [lit for lit in verdict.get("literals", []) if not (isinstance(lit, str) and lit.startswith(("http://", "https://")))]
    for lit in texts:
        nums = [(float(lit), 0 if float(lit).is_integer() else len(repr(lit).split(".")[1]))] if isinstance(lit, (int, float)) else _numbers_in(lit)
        for val, dec in nums:
            if dec == 0 and abs(val) <= small_int:
                continue  # counts, ordinals, list positions
            checked += 1
            if not _supported(val, dec, sources):
                unsupported.append(val)
    if checked == 0:
        return None, []
    return 1 - len(unsupported) / checked, unsupported


def _norm(s):
    return re.sub(r"[\s,$€£R]+", "", str(s).lower().replace("−", "-"))


def fact_coverage(verdict, scenario):
    """Share of required_facts found verbatim (normalized) in the UI literals or prose. Tool families only."""
    facts = scenario.get("required_facts") or []
    if not facts or scenario.get("group") != "tool":
        return None
    hay = _norm(" ".join(str(x) for x in verdict.get("literals", [])) + " " + verdict.get("prose", ""))
    hits = sum(1 for f in facts if _norm(f) and _norm(f) in hay)
    return hits / len(facts)


def component_fit(verdict, family, classes):
    """Share of the family's expected slots filled by at least one component of an allowed class."""
    slots = family.get("expected_components") or []
    if not slots:
        return None
    present = set(verdict.get("components", []))
    filled = 0
    for slot in slots:
        allowed = {c for cls in slot for c in classes[cls]}
        filled += bool(present & allowed)
    return filled / len(slots)


def mode_ok(verdict, scenario):
    want_ui = scenario.get("expected_mode", "ui") == "ui"
    return verdict["has_code"] == want_ui


def score(verdict, scenario, family, classes):
    """All metrics for one response. ui_score averages the applicable 0-1 metrics (validity gates UI modes)."""
    m = {"mode_ok": mode_ok(verdict, scenario), "valid": verdict["valid"], "strict_valid": verdict["strict_valid"],
         "fenced": verdict["fenced"]}
    if scenario.get("expected_mode", "ui") == "ui":
        fid, unsupported = numeric_fidelity(verdict, scenario) if scenario.get("group") == "tool" else (None, [])
        m.update(fidelity=fid, unsupported_numbers=unsupported[:20], coverage=fact_coverage(verdict, scenario),
                 component_fit=component_fit(verdict, family, classes))
        parts = [float(m["mode_ok"] and m["valid"])] + [m[k] for k in ("fidelity", "coverage", "component_fit") if m[k] is not None]
    else:
        parts = [float(m["mode_ok"])]
    m["ui_score"] = sum(parts) / len(parts)
    return m
