import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import data from "../../examples.json";
import textOnly from "../../text_only.json";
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

// Long answers are cut at a fixed height with a button, so no panel scrolls inside itself.
function Clamp({ children }) {
  const box = useRef(null);
  const [tall, setTall] = useState(false);
  const [open, setOpen] = useState(false);
  useLayoutEffect(() => {
    const measure = () => setTall(box.current.firstChild.scrollHeight > 720);
    const watch = new ResizeObserver(measure);
    watch.observe(box.current.firstChild);
    measure();
    return () => watch.disconnect();
  }, []);
  return (
    <>
      <div ref={box} className={`stage${tall && !open ? " clamped" : ""}`}><div>{children}</div></div>
      {tall && <button className="more" onClick={() => setOpen(!open)}>{open ? "Show less" : "Show full answer"}</button>}
    </>
  );
}

function Side({ answer, previous, title, subtitle, stats, problem, patch, strong }) {
  const [open, setOpen] = useState(false);
  return (
    <section className="side">
      <header className={`badge${strong ? " strong" : ""}`}>
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
        <dl>
          {stats.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
        </dl>
      </header>
      <div className="panel">
        {problem && <p className="flag">Error: {problem}</p>}
        <Clamp>
          <Answer content={answer.content} previous={previous} />
          {answer.tool_calls && <pre className="call">{calls(answer)}</pre>}
          {!answer.content && !answer.tool_calls && <p className="empty">No visible answer.</p>}
        </Clamp>
        <button className="link" onClick={() => setOpen(!open)} aria-expanded={open}>
          {open ? "Hide code and reasoning" : "Show code and reasoning"}
        </button>
        {open && (
          <div className="source fade">
            <h4>Reasoning</h4>
            <pre className="wrap">{answer.reasoning || "none"}</pre>
            <h4>Answer as written{patch ? " (a patch of the first answer)" : ""}</h4>
            <pre className="wrap">{answer.content || calls(answer) || "none"}</pre>
          </div>
        )}
      </div>
    </section>
  );
}

const count = (n) => n.toLocaleString("en-US");
const tokens = (a) => [["Input tokens", count(a.prompt_tokens)], ["Output tokens", count(a.completion_tokens)]];
const timed = (a) => [...tokens(a), ["First token", `${a.ttft_s} s`], ["Total", `${a.latency_s} s`]];

const fromHash = () => byId[decodeURIComponent(window.location.hash.replace(/^#ex=/, ""))]?.id;

export function Demo() {
  const [filter, setFilter] = useState("all");
  const [long, setLong] = useState(false);
  const [id, setId] = useState(() => fromHash() ?? "eval-s20261213-weather_forecast-004");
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
  const parent = example.parent_id && byId[example.parent_id];
  const text = textOnly.answers[id];
  const ours = {
    answer: example.ours, previous: parent ? program(parent.ours.content) : null,
    problem: failure(example, example.ours), patch: example.kind === "followup", strong: true,
    title: trigger ? "With this fine-tune" : "This fine-tune, no trigger",
    subtitle: trigger ? "an 18-token system prompt" : "no system prompt: it chats as before",
  };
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
          <Side key="text" answer={text} title="Without it" subtitle="same model, same question, no system prompt"
            stats={tokens(text)} />
          <Side key="ours" {...ours} stats={tokens(example.ours)} />
        </div>
        <div className="compare">
          <button className="pill" onClick={() => setLong(!long)} aria-expanded={long}>
            {long ? "Hide the long-prompt comparison" : "Compare with the 16,660-token prompt"}
          </button>
        </div>
        {long && (
          <div className="sides fade">
            <Side answer={example.base_official} previous={parent ? program(parent.base_official.content) : null}
              title="Base model, long prompt" subtitle={trigger ? "the official 16,660-token OpenUI prompt" : "no system prompt"}
              stats={timed(example.base_official)} problem={failure(example, example.base_official)}
              patch={example.kind === "followup"} />
            <Side {...ours} stats={timed(example.ours)} />
          </div>
        )}
      </div>
      <p className="note">
        64 requests, drawn before any answer existed. Temperature 0.8, reasoning effort low, one sample each. The fine-tune
        and the long-prompt baseline were recorded on vLLM on one RTX PRO 6000, one request at a time, prefix caching on.
        The text-only answers were recorded through OpenRouter, so they carry no timings. A darker square marks a fine-tune
        error in format or decision; content is not checked. The data is mocked, so many image and link addresses do not
        resolve. Interfaces are shown in grayscale.
      </p>
    </div>
  );
}
