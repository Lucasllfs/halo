import { useEffect, useLayoutEffect, useRef, useState } from "react";
import data from "../../showcase.json";
import { Answer } from "./openui.jsx";

const { examples } = data;

const pretty = (value) => {
  try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; }
};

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

function Side({ answer, title, subtitle, strong }) {
  const [open, setOpen] = useState(false);
  return (
    <section className={`side${strong ? " ours" : ""}`}>
      <header className={`badge${strong ? " strong" : ""}`}>
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
        <dl>
          <div><dt>Input tokens</dt><dd>{answer.prompt_tokens.toLocaleString("en-US")}</dd></div>
          <div><dt>Output tokens</dt><dd>{answer.completion_tokens.toLocaleString("en-US")}</dd></div>
        </dl>
      </header>
      <div className="panel">
        <Clamp>
          <Answer content={answer.content} />
        </Clamp>
        <button className="link" onClick={() => setOpen(!open)} aria-expanded={open}>
          {open ? "Hide code and reasoning" : "Show code and reasoning"}
        </button>
        {open && (
          <div className="source fade">
            <h4>Reasoning</h4>
            <pre className="wrap">{answer.reasoning || "none"}</pre>
            <h4>Answer as written</h4>
            <pre className="wrap">{answer.content}</pre>
          </div>
        )}
      </div>
    </section>
  );
}

const fromHash = () => examples.findIndex((e) => `#ex=${e.id}` === window.location.hash);

export function Demo() {
  const [index, setIndex] = useState(() => Math.max(fromHash(), 0));
  const example = examples[index];

  useEffect(() => {
    const onHash = () => { if (fromHash() >= 0) setIndex(fromHash()); };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <div className="demo" id="demo">
      <div className="section-head">
        <p className="eyebrow">Recorded answers</p>
        <h2>Same model, same question</h2>
        <p>Left, no system prompt. Right, the fine-tune with its 18-token line, rendered by OpenUI.</p>
      </div>
      <div className="segments" role="group" aria-label="Examples">
        {examples.map((e, i) => (
          <button key={e.id} aria-pressed={i === index} onClick={() => setIndex(i)}>{e.tab}</button>
        ))}
      </div>
      <div className="fade" key={example.id}>
        <div className="request">
          <p className="ask">{example.request.split("\n\n")[0]}</p>
          {example.request.includes("\n\n") && (
            <details>
              <summary>Data pasted in the request</summary>
              <pre>{example.request.slice(example.request.indexOf("\n\n") + 2)}</pre>
            </details>
          )}
          {example.tool_results.length > 0 && (
            <details>
              <summary>Tool data sent to the model</summary>
              {example.tool_results.map((r, i) => <pre key={i}>{pretty(r)}</pre>)}
            </details>
          )}
        </div>
        <div className="sides">
          <Side answer={example.text} title="Without it" subtitle="same model, same question, no system prompt" />
          <Side answer={example.ours} title="With this fine-tune" subtitle="an 18-token system prompt" strong />
        </div>
      </div>
      <p className="note">
        Examples picked from recorded answers of the fine-tune, one sample each, to show different kinds of interface;
        error rates are in Results. Makerspaces and Places to stay come from real search results, with photos loaded from
        their sources; the other data is mocked or the model's own. The text-only answers were recorded through
        OpenRouter. Buttons and quiz options are not wired to a model here.
      </p>
    </div>
  );
}
