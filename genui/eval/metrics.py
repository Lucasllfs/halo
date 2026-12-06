"""Deterministic UI metrics over validator verdicts: validity, numeric fidelity, fact coverage,
component fit and mode conformity. Shared by data filtering (genui/data) and the eval (genui/eval)."""

import json
import re
from pathlib import Path

import yaml

FAMILIES_PATH = Path(__file__).resolve().parent.parent / "data" / "families.yaml"
NUM_RE = re.compile(r"(?<!\d)(?<!\d[.,])[-+−]?\d[\d.,]*\d|(?<!\d)(?<!\d[.,])[-+−]?\d")
WORD_RE = re.compile(r"[A-Z][A-Za-z0-9&'.-]+|[a-z]*\d[a-z]+")
YEAR_RANGE = (1900, 2100)
SINGLE_COMMA = re.compile(r"\d+,\d+")
NUMBER_FORMS = re.compile(r"\d{1,3}(,\d{3})+(\.\d+)?|\d{1,3}(\.\d{3})+(,\d+)?|\d+([.,]\d+)?")


def load_taxonomy(path=FAMILIES_PATH):
    data = yaml.safe_load(Path(path).read_text())
    return {f["id"]: f for f in data["families"]}, data["component_classes"]


def _parse_number(tok):
    """All plausible readings of a numeric token (US 1,234.5 and BR/EU 1.234,5 formats)."""
    tok = tok.replace("−", "-").lstrip("+")
    sign = -1 if tok.startswith("-") else 1
    body = tok.lstrip("-")
    out = []
    has_dot, has_comma = "." in body, "," in body
    if has_dot and has_comma:
        dec = "." if body.rfind(".") > body.rfind(",") else ","
        thou = "," if dec == "." else "."
        cands = [(body.replace(thou, "").replace(dec, "."), len(body) - body.rfind(dec) - 1)]
    elif has_comma:
        cands = [(body.replace(",", ""), 0)] if re.fullmatch(r"\d{1,3}(,\d{3})+", body) else []
        if re.fullmatch(r"\d+,\d+", body):
            cands.append((body.replace(",", "."), len(body.split(",")[1])))
    elif has_dot:
        cands = [(body, len(body.split(".")[-1]))] if body.count(".") == 1 else []
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", body):
            cands.append((body.replace(".", ""), 0))
    else:
        cands = [(body, 0)]
    for text, decimals in cands:
        try:
            out.append((sign * float(text), decimals))
        except ValueError:
            pass
    return out


def _split_token(tok):
    """A token in no number format (CSV cells joined by commas, '412,18490.50') splits at its commas."""
    body = tok.replace("−", "-").lstrip("+-")
    if NUMBER_FORMS.fullmatch(body) or "," not in body:
        return [tok]
    return [p for p in tok.split(",") if p]


def _numbers_in(text, csv_cells=False):
    """List of readings per numeric token: [[(value, decimals), ...], ...]. With csv_cells (source text), a token
    like '21,6705' also yields its two comma-separated cells after its decimal-comma reading: in a pasted CSV
    line '2026-10-21,6705' the comma separates fields."""
    toks = []
    for m in NUM_RE.finditer(str(text)):
        parts = _split_token(m.group(0))
        toks += parts
        if csv_cells and len(parts) == 1 and SINGLE_COMMA.fullmatch(m.group(0).replace("−", "-").lstrip("+-")):
            toks += m.group(0).split(",")
    return [r for r in (_parse_number(t) for t in toks) if r]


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


def _tool_payloads(scenario):
    for res in scenario.get("tool_results") or []:
        content = res.get("content")
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                pass
        yield content


def _column_aggregates(obj, out):
    """Sums and means of each numeric field across a list of records (table totals)."""
    if isinstance(obj, dict):
        for v in obj.values():
            _column_aggregates(v, out)
    elif isinstance(obj, list):
        recs = [x for x in obj if isinstance(x, dict)]
        if len(recs) >= 2:
            keys = {k for r in recs for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            for k in keys:
                vals = [r[k] for r in recs if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
                out.extend([sum(vals), sum(vals) / len(vals)])
        nums = [x for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(nums) >= 2:
            out.extend([sum(nums), sum(nums) / len(nums), max(nums) - min(nums)])
        for x in obj:
            _column_aggregates(x, out)


def _text_table_aggregates(text, out):
    """Column sums, means and ranges of pasted tables: runs of lines holding numbers, columns aligned from the right."""
    rows = [[reads[0][0] for reads in _numbers_in(line, csv_cells=True)] for line in str(text).splitlines()]
    run = []
    for row in rows + [[]]:
        if row:
            run.append(row)
            continue
        if len(run) >= 2:
            width = min(len(r) for r in run)
            for col in zip(*(r[-width:] for r in run)):
                out.extend([sum(col), sum(col) / len(col), max(col) - min(col), float(len(col))])
        run = []


def source_numbers(scenario):
    """(direct, derived): numbers the answer may show as-is, and simple derivations of them."""
    direct = []
    for content in _tool_payloads(scenario):
        for v in _walk_values(content):
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                direct.append(float(v))
            else:
                direct.extend(x for reads in _numbers_in(v, csv_cells=True) for x, _ in reads)
    for field in ("user_request", "today"):
        direct.extend(x for reads in _numbers_in(scenario.get(field, ""), csv_cells=True) for x, _ in reads)
    derived = []
    for content in _tool_payloads(scenario):
        _column_aggregates(content, derived)
    _text_table_aggregates(scenario.get("user_request", ""), derived)
    uniq = sorted(set(direct))[:400]
    for i, a in enumerate(uniq):
        for b in uniq[i + 1:]:
            derived.extend([a + b, b - a, a - b])
            if a:
                derived.extend([b / a, 100 * (b - a) / a, 100 * b / a])
            if b:
                derived.extend([a / b, 100 * (a - b) / b, 100 * a / b])
    return direct, derived


def _matches(val, decimals, pool):
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for s in pool:
        # the same value, a rounding of it, or the same value shown in other units (%, k, M, B)
        for scale in (1, 100, 0.01, 0.001, 1e-6, 1e-9):
            if abs(val - s * scale) <= max(tol, abs(s * scale) * 1e-6):
                return True
    return False


def _ui_numbers(verdict):
    for lit in verdict.get("literals", []):
        if isinstance(lit, str) and lit.startswith(("http://", "https://")):
            continue
        if isinstance(lit, bool):
            continue
        if isinstance(lit, (int, float)):
            text = repr(lit)
            yield [(float(lit), len(text.split(".")[1]) if "." in text and not float(lit).is_integer() else 0)]
        else:
            yield from _numbers_in(lit)


def numeric_fidelity(verdict, scenario, small_int=10):
    """(strict, derived_ok, unsupported): share of UI numbers found in the sources as-is, the share found
    as-is or as a simple derivation, and the numbers found in neither. (None, None, []) with nothing to check."""
    direct, derived = source_numbers(scenario)
    checked = strict_hits = loose_hits = 0
    unsupported = []
    for reads in _ui_numbers(verdict):
        val, dec = reads[0]
        if dec == 0 and (abs(val) <= small_int or YEAR_RANGE[0] <= val <= YEAR_RANGE[1]):
            continue  # counts, ordinals, list positions, years
        checked += 1
        if any(_matches(v, d, direct) for v, d in reads):
            strict_hits += 1
            loose_hits += 1
        elif any(_matches(v, d, derived) for v, d in reads):
            loose_hits += 1
        else:
            unsupported.append(val)
    if checked == 0:
        return None, None, []
    return strict_hits / checked, loose_hits / checked, unsupported


def _fact_atoms(fact):
    fact = str(fact)  # generators sometimes emit a bare number as a fact
    nums = [reads for reads in _numbers_in(fact)
            if not (reads[0][1] == 0 and (abs(reads[0][0]) <= 10 or YEAR_RANGE[0] <= reads[0][0] <= YEAR_RANGE[1]))]
    words = {w.lower().strip(".") for w in WORD_RE.findall(fact) if len(w) > 1}
    return nums, words


def _number_shown(v, d, ui_vals):
    """A fact number appears in the UI as-is, rounded, or rescaled to another unit (%, k, M, B)."""
    for scale in (1, 100, 0.01, 0.001, 1e-6, 1e-9):
        target = v * scale
        for u, du in ui_vals:
            dec = du if scale != 1 else min(d, du)
            if abs(target - u) <= max(0.5 * 10 ** (-dec), abs(target) * 0.005):
                return True
    return False


def fact_coverage(verdict, scenario, atom_share=0.75):
    """Share of required_facts covered: a fact counts when >= atom_share of its atoms (numbers, with
    rounding and unit-scale tolerance, and capitalized names) appear in the UI or its prose. Tool families,
    and any item whose facts are written as checkable atoms (facts_checkable, the programmatic eval)."""
    facts = scenario.get("required_facts") or []
    if not facts or not (scenario.get("group") == "tool" or scenario.get("facts_checkable")):
        return None
    ui_vals = [r for reads in _ui_numbers(verdict) for r in reads]
    ui_vals += [r for reads in _numbers_in(verdict.get("prose", "")) for r in reads]
    hay = " ".join(str(x) for x in verdict.get("literals", [])).lower() + " " + verdict.get("prose", "").lower()
    covered = 0
    for fact in facts:
        nums, words = _fact_atoms(fact)
        atoms = len(nums) + len(words)
        if atoms == 0:
            covered += 1
            continue
        hits = sum(1 for w in words if w in hay)
        for reads in nums:
            if any(_number_shown(v, d, ui_vals) for v, d in reads):
                hits += 1
        covered += hits / atoms >= atom_share
    return covered / len(facts)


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


def url_fidelity(verdict, scenario):
    """Share of URLs in the UI that appear in the tool results, the request or the conversation. None without URLs."""
    urls = [u for u in verdict.get("literals", []) if isinstance(u, str) and u.startswith(("http://", "https://"))]
    if not urls:
        return None
    source = json.dumps(scenario.get("tool_results"), ensure_ascii=False) + scenario.get("user_request", "")
    source += json.dumps(scenario.get("history") or [], ensure_ascii=False)
    return sum(1 for u in urls if u in source) / len(urls)


def mode_ok(verdict, scenario):
    want_ui = scenario.get("expected_mode", "ui") == "ui"
    return verdict["has_code"] == want_ui


def score(verdict, scenario, family, classes):
    """All metrics for one response. ui_score averages the applicable 0-1 metrics (validity gates UI modes)."""
    m = {"mode_ok": mode_ok(verdict, scenario), "valid": verdict["valid"], "strict_valid": verdict["strict_valid"],
         "fenced": verdict["fenced"]}
    if scenario.get("expected_mode", "ui") == "ui":
        strict, fid, unsupported = numeric_fidelity(verdict, scenario) if scenario.get("group") == "tool" or family.get("grounded") \
            else (None, None, [])
        m.update(fidelity_strict=strict, fidelity=fid, unsupported_numbers=unsupported[:20],
                 coverage=fact_coverage(verdict, scenario), component_fit=component_fit(verdict, family, classes),
                 url_fidelity=url_fidelity(verdict, scenario))
        parts = [float(m["mode_ok"] and m["valid"])] + [m[k] for k in ("fidelity", "coverage", "component_fit", "url_fidelity")
                                                         if m[k] is not None]
    else:
        parts = [float(m["mode_ok"])]
    m["ui_score"] = sum(parts) / len(parts)
    return m
