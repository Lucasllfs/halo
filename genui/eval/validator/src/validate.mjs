// OpenUI Lang validator: reads JSONL {id, text} on stdin, writes one JSON verdict per line.
// Usage: node openui_validate.mjs --schema <library_schema.json> [--root Card]
// An item may carry "base": the previous program; the response is then an edit patch merged into it.
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { createParser, isElementNode, mergeStatements } from "@openuidev/lang-core";

const args = process.argv.slice(2);
const opt = (name, dflt) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : dflt; };
const schema = JSON.parse(readFileSync(opt("--schema"), "utf8"));
const expectedRoot = opt("--root", "Card");
const parser = createParser(schema.schema ?? schema, expectedRoot);

const FENCE = /^[ \t]*```[ \t]*([\w.+-]*)/;
const STATEMENT = /^\s*\$?[A-Za-z_]\w*\s*=(?!=)/;

// Split a response into fenced code blocks and the prose outside them.
function splitResponse(text) {
  const prose = [], blocks = [];
  let body = null, tag = "";
  for (const line of text.split("\n")) {
    const m = FENCE.exec(line);
    if (m) {
      if (body === null) { body = []; tag = m[1].toLowerCase(); }
      else { blocks.push({ tag, code: body.join("\n") }); body = null; }
      continue;
    }
    (body ?? prose).push(line);
  }
  if (body !== null) blocks.push({ tag, code: body.join("\n"), unclosed: true });
  return { prose: prose.join("\n").trim(), blocks };
}

function walk(node, components, literals) {
  if (node === null || node === undefined) return;
  if (isElementNode(node)) {
    components.push(node.typeName);
    for (const v of Object.values(node.props ?? {})) walk(v, components, literals);
  } else if (Array.isArray(node)) {
    for (const v of node) walk(v, components, literals);
  } else if (typeof node === "object") {
    for (const v of Object.values(node)) walk(v, components, literals);
  } else if (typeof node === "string" || typeof node === "number") {
    literals.add(node);
  }
}

function validate(text, program = false, base = null) {
  const { prose, blocks } = splitResponse(text ?? "");
  const codeBlocks = blocks.filter((b) => b.tag.startsWith("openui") || STATEMENT.test(b.code));
  const bareProgram = codeBlocks.length === 0 && text.split("\n").some((l) => /^\s*root\s*=/.test(l));
  const hasCode = codeBlocks.length > 0 || bareProgram || program;
  const out = {
    has_code: hasCode, n_blocks: codeBlocks.length, fenced: codeBlocks.length > 0,
    unclosed_fence: blocks.some((b) => b.unclosed), prose: codeBlocks.length ? prose : (hasCode ? "" : text.trim()),
    valid: false, strict_valid: false, fatal: false, root_type: null, errors: [], components: [], literals: [],
    unresolved: [], orphaned: [], incomplete: false, statement_count: 0,
  };
  if (!hasCode) return out;
  let res;
  try {
    const code = codeBlocks.length ? codeBlocks.map((b) => b.code).join("\n") : text;
    out.merged = base ? mergeStatements(base, code) : null;
    res = parser.parse(out.merged ?? code);
  } catch (e) {
    out.fatal = true;
    out.errors.push({ code: "parse-exception", message: String(e?.message ?? e) });
    return out;
  }
  const comps = [], lits = new Set();
  walk(res.root, comps, lits);
  out.root_type = res.root?.typeName ?? (res.rootExpression ? "<expression>" : null);
  out.errors = res.meta.errors.map((e) => ({ code: e.code, component: e.component, path: e.path, statementId: e.statementId, severity: e.severity, message: e.message }));
  out.components = comps;
  out.literals = [...lits];
  out.unresolved = res.meta.unresolved;
  out.orphaned = res.meta.orphaned;
  out.incomplete = res.meta.incomplete;
  out.statement_count = res.meta.statementCount;
  const hardErrors = out.errors.filter((e) => e.severity !== "warning");
  out.fatal = (res.root === null && !res.rootExpression) || out.errors.some((e) => e.code === "no-root" || e.code === "parse-failed");
  out.valid = !out.fatal && out.root_type === expectedRoot && hardErrors.length === 0 && out.unresolved.length === 0 && !out.incomplete;
  out.strict_valid = out.valid && out.orphaned.length === 0 && out.errors.length === 0 && !out.unclosed_fence;
  return out;
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const item = JSON.parse(line);
  process.stdout.write(JSON.stringify({ id: item.id ?? null, ...validate(item.text ?? "", item.program === true, item.base ?? null) }) + "\n");
}
