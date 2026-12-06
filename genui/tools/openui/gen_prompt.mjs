// Writes the frozen OpenUI system prompt (chat library, inline mode = canonical; full library kept for reference) and the library JSON schema from the pinned packages.
// Usage: node gen_prompt.mjs <outdir>
import { writeFileSync, mkdirSync, readFileSync } from "node:fs";
import {
  openuiChatLibrary, openuiChatPromptOptions, openuiLibrary, openuiPromptOptions,
} from "@openuidev/react-ui/genui-lib";

const out = process.argv[2] ?? ".";
mkdirSync(out, { recursive: true });
const versions = Object.fromEntries(
  ["@openuidev/lang-core", "@openuidev/react-lang", "@openuidev/react-ui"].map((p) => [p, JSON.parse(readFileSync(`node_modules/${p}/package.json`, "utf8")).version]),
);
const variants = {
  chat_inline: [openuiChatLibrary, { ...openuiChatPromptOptions, inlineMode: true }],
  full_inline: [openuiLibrary, { ...openuiPromptOptions, inlineMode: true }],
};
const meta = { versions, variants: {} };
for (const [name, [lib, opts]] of Object.entries(variants)) {
  const prompt = lib.prompt(opts);
  const suffix = name === "chat_inline" ? "" : `.${name}`;
  writeFileSync(`${out}/openui_system_prompt${suffix}.txt`, prompt);
  writeFileSync(`${out}/openui_library_schema${suffix}.json`, JSON.stringify(lib.toJSONSchema(), null, 1));
  meta.variants[name] = { root: lib.root, components: Object.keys(lib.components).length, chars: prompt.length,
    options: Object.fromEntries(Object.entries(opts).filter(([k]) => !["examples", "additionalRules", "toolExamples"].includes(k))) };
}
writeFileSync(`${out}/prompt_meta.json`, JSON.stringify(meta, null, 1));
console.log(JSON.stringify(meta, null, 1));
