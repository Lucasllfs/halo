import { useEffect, useMemo, useState } from "react";
import data from "../../examples.json";
import { Answer, program } from "./openui.jsx";

const { examples } = data;
const byId = Object.fromEntries(examples.map((e) => [e.id, e]));

// What went wrong in one side's answer, judged only on format and decision, or null.
function failure(example, side) {
  const { has_ui: hasUi, valid, errors } = side.validator;
  const called = side.tool_calls?.length > 0;
  if (example.kind === "no_trigger") return hasUi ? "wrote UI without the trigger" : null;
  if (example.expected === "tool") return called ? null : "did not call the tool";
  if (example.expected === "text") return hasUi ? "wrote UI where text was expected" : null;
  if (called) return "called a tool instead of answering";
  if (side.finish_reason === "length" && !side.content) return "no visible answer, cut at max_tokens";
  if (!hasUi) return "answered in text where UI was expected";
  if (valid) return null;
  const codes = [...new Set(errors.filter(Boolean))].join(", ");
  return codes ? `invalid UI (${codes})` : "invalid UI (the validator rejects the program)";
}

const FILTERS = [
  ["all", "All", () => true],
  ["errors", "Fine-tune errors", (e) => failure(e, e.ours)],
  ["heldout", "Held-out families", (e) => e.reserved_family],
].map(([key, label, test]) => ({ key, label, test, count: examples.filter(test).length }));

const KINDS = { ui: "UI request", text: "text request", tool_call: "turn before a tool result", followup: "follow-up", no_trigger: "no system prompt" };

const pretty = (value) => {
  try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; }
};

const calls = (side) => side.tool_calls?.map((c) => `${c.name}(${c.arguments})`).join("\n");

function Side({ example, side, title, subtitle }) {
  const [open, setOpen] = useState(false);
  const answer = example[side];
  const problem = failure(example, answer);
  const parent = example.parent_id && byId[example.parent_id];
  return (
    <section className="side">
      <header>
        <h3>{title}</h3>
        <p>{subtitle}</p>
      </header>
      <dl className="metrics">
        <div><dt>Input tokens</dt><dd>{answer.prompt_tokens.toLocaleString("en-US")}</dd></div>
        <div><dt>Output tokens</dt><dd>{answer.completion_tokens.toLocaleString("en-US")}</dd></div>
        <div><dt>First token</dt><dd>{answer.ttft_s} s</dd></div>
        <div><dt>Total</dt><dd>{answer.latency_s} s</dd></div>
      </dl>
      {problem && <p className="flag">Error: {problem}</p>}
      <div className="stage">
        <Answer content={answer.content} previous={parent ? program(parent[side].content) : null} />
        {answer.tool_calls && <pre className="call">{calls(answer)}</pre>}
        {!answer.content && !answer.tool_calls && <p className="empty">No visible answer.</p>}
      </div>
      <button className="link" onClick={() => setOpen(!open)} aria-expanded={open}>
        {open ? "Hide code and reasoning" : "Show code and reasoning"}
      </button>
      {open && (
        <div className="source fade">
          <h4>Reasoning</h4>
          <pre className="wrap">{answer.reasoning || "none"}</pre>
          <h4>Answer as written{example.kind === "followup" ? " (a patch of the first answer)" : ""}</h4>
          <pre>{answer.content || calls(answer) || "none"}</pre>
        </div>
      )}
    </section>
  );
}

const fromHash = () => byId[decodeURIComponent(window.location.hash.replace(/^#ex=/, ""))]?.id;

export function Demo() {
  const [filter, setFilter] = useState("all");
  const [id, setId] = useState(() => fromHash() ?? examples.find((e) => e.family === "hotel_search").id);
  const shown = useMemo(() => examples.filter(FILTERS.find((f) => f.key === filter).test), [filter]);
  const example = byId[id];
  const index = shown.findIndex((e) => e.id === id);
  const go = (step) => setId(shown[(index + step + shown.length) % shown.length].id);
  const choose = (key) => {
    setFilter(key);
    const next = examples.filter(FILTERS.find((f) => f.key === key).test);
    if (!next.some((e) => e.id === id)) setId(next[0].id);
  };

  useEffect(() => {
    const onHash = () => { const next = fromHash(); if (next) { setFilter("all"); setId(next); } };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const trigger = example.kind !== "no_trigger";
  return (
    <div className="demo" id="demo">
      <div className="toolbar">
        <div className="segments" role="group" aria-label="Filter examples">
          {FILTERS.map((f) => (
            <button key={f.key} aria-pressed={filter === f.key} onClick={() => choose(f.key)}>{f.label} <span>{f.count}</span></button>
          ))}
        </div>
        <div className="stepper">
          <button onClick={() => go(-1)} aria-label="Previous example">←</button>
          <span>{index + 1} / {shown.length}</span>
          <button onClick={() => go(1)} aria-label="Next example">→</button>
        </div>
      </div>
      <div className="dots">
        {shown.map((e) => (
          <button key={e.id} onClick={() => setId(e.id)} aria-current={e.id === id} aria-label={`${e.family}: ${e.request}`}
            title={`${e.family.replaceAll("_", " ")}${failure(e, e.ours) ? " (fine-tune error)" : ""}`}
            className={failure(e, e.ours) ? "wrong" : ""} />
        ))}
      </div>
      <div className="fade" key={id}>
        <div className="request">
          <p className="meta">
            {example.family.replaceAll("_", " ")} · {example.language} · {KINDS[example.kind]}
            {example.reserved_family ? " · family held out of training" : ""}
          </p>
          {example.parent_id && <p className="earlier">First turn: {byId[example.parent_id].request}</p>}
          <p className="ask">{example.request}</p>
          {example.tool_results.length > 0 && (
            <details>
              <summary>Tool data sent to both models</summary>
              {example.tool_results.map((r, i) => <pre key={i}>{pretty(r)}</pre>)}
            </details>
          )}
        </div>
        <div className="sides">
          <Side example={example} side="base_official" title="Base model"
            subtitle={trigger ? "official OpenUI prompt, 16,660 tokens" : "no system prompt"} />
          <Side example={example} side="ours" title="Fine-tune"
            subtitle={trigger ? "one-line trigger, 18 tokens" : "no system prompt"} />
        </div>
      </div>
      <p className="note">
        All 64 recorded requests, drawn before any answer existed. One request at a time on vLLM, one RTX PRO 6000,
        prefix caching on, temperature 0.8, reasoning effort low. A darker square marks a fine-tune error. The marks check
        format and decision only, not whether the content is right. The data is mocked, so many image and link
        addresses do not resolve. Interfaces are shown in grayscale.
      </p>
    </div>
  );
}
