// The hero: one recorded answer of the fine-tune replayed as a pipeline, from the 18-token line and the request,
// through the openui-lang it streamed, to the interface the OpenUI renderer draws from it.
import { useEffect, useState } from "react";
import data from "../../showcase.json";
import { Answer, program } from "./openui.jsx";

const EXAMPLE = data.examples.find((e) => e.id === "eval-s20261213-weather_forecast-004");
const LINES = program(EXAMPLE.ours.content).split("\n").filter((l) => l.trim()).slice(0, 14);
const TRIGGER = "OpenUI mode: when an interface helps, answer with an openui-lang block.";
const CYCLE_MS = 16000;

export function Hero() {
  const [run, setRun] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setRun((r) => r + 1), CYCLE_MS);
    return () => clearInterval(timer);
  }, []);
  return (
    <section className="flow" aria-label="A recorded answer, replayed">
      <div className="flow-stage" key={run}>
        <div className="node n-in">
          <span className="tag">system · 18 tokens</span>
          <p className="trigger">{TRIGGER}</p>
          <p className="instead"><s>16,660-token component library</s></p>
          <span className="tag">user</span>
          <p className="ask-mini">{EXAMPLE.request}</p>
          <span className="host"><i />Inkling 2 Mini · on your own GPU</span>
        </div>
        <div className="wire w1" />
        <div className="node n-code">
          <div className="code-head"><span>openui-lang</span><span className="live"><i />streaming</span></div>
          <pre>{LINES.map((l, k) => <span key={k} style={{ "--k": k }}>{l}{"\n"}</span>)}<span className="caret" style={{ "--k": LINES.length }} /></pre>
        </div>
        <div className="wire w2" />
        <div className="node n-ui">
          <div className="ui-head"><i /><i /><i /><span>rendered by OpenUI</span></div>
          <div className="ui-body"><Answer content={EXAMPLE.ours.content} /></div>
        </div>
      </div>
      <p className="caption">A recorded answer of the fine-tune, replayed: it is the Weather example in the demo below.</p>
    </section>
  );
}
