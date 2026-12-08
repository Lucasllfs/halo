// Renders one recorded answer: prose as markdown, openui-lang through the pinned OpenUI renderer.
import { mergeStatements } from "@openuidev/lang-core";
import { Renderer } from "@openuidev/react-lang";
import { openuiChatLibrary } from "@openuidev/react-ui/genui-lib";
import { Component, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

const FENCE = /^[ \t]*```[ \t]*([\w.+-]*)/;
const STATEMENT = /^\s*\$?[A-Za-z_]\w*\s*=(?!=)/;

// Same split as genui/eval/validator: a block is code if tagged openui* or if it holds a statement.
export function split(text) {
  const parts = [];
  let lines = [], tag = null;
  const flush = (kind) => {
    const body = lines.join("\n");
    if (body.trim()) parts.push({ kind, body });
    lines = [];
  };
  const isCode = () => tag.startsWith("openui") || lines.some((l) => STATEMENT.test(l));
  for (const line of (text ?? "").split("\n")) {
    const m = FENCE.exec(line);
    if (!m) lines.push(line);
    else if (tag === null) { flush("text"); tag = m[1].toLowerCase(); }
    else { flush(isCode() ? "code" : "text"); tag = null; }
  }
  flush(tag !== null && isCode() ? "code" : "text");
  if (!parts.some((p) => p.kind === "code") && /^\s*root\s*=/m.test(text ?? "")) return [{ kind: "code", body: text }];
  return parts;
}

export const program = (text) => split(text).filter((p) => p.kind === "code").map((p) => p.body).join("\n");

class Boundary extends Component {
  state = { error: null };
  static getDerivedStateFromError(error) { return { error }; }
  render() {
    return this.state.error
      ? <div className="render-error">The renderer crashed: {String(this.state.error.message)}</div>
      : this.props.children;
  }
}

function OpenUI({ code }) {
  const [errors, setErrors] = useState([]);
  return (
    <Boundary>
      <Renderer response={code} library={openuiChatLibrary} isStreaming={false} onError={setErrors} />
      {errors.length > 0 && (
        <div className="render-error">
          <strong>The renderer reported {errors.length === 1 ? "an error" : `${errors.length} errors`}.</strong>
          {errors.map((e, i) => <div key={i}>{e.message}</div>)}
        </div>
      )}
    </Boundary>
  );
}

// `previous` is the program a follow-up edits: its answer is a patch merged into it.
export function Answer({ content, previous }) {
  const parts = split(content);
  const code = program(content);
  const prose = parts.filter((p) => p.kind === "text");
  const first = parts.findIndex((p) => p.kind === "code");
  const text = (p, i) => <div className="prose" key={i}><Markdown remarkPlugins={[remarkGfm]}>{p.body}</Markdown></div>;
  if (first < 0) return prose.map(text);
  return (
    <>
      {parts.slice(0, first).map(text)}
      <Boundary>
        <OpenUI code={previous ? mergeStatements(previous, code) : code} />
      </Boundary>
      {parts.slice(first).filter((p) => p.kind === "text").map(text)}
    </>
  );
}
