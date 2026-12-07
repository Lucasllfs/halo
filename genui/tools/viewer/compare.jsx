import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { ThemeProvider } from "@openuidev/react-ui/ThemeProvider";
import { Answer, BLOCK, pretty } from "./render.jsx";

// data.mode: "pick" (marca quantas quiser) ou "best" (uma por item).
function Candidate({ cand, index, chosen, onToggle, blind }) {
  const code = [...cand.content.matchAll(BLOCK)].map((x) => x[1]).join("\n\n");
  return (
    <section className={chosen ? "cand chosen" : "cand"}>
      <header>
        <button onClick={onToggle}>{chosen ? "✓ escolhida" : `escolher (${index + 1})`}</button>
        <span>{blind ? `opção ${index + 1}` : cand.label}</span>
        <span className="notes">{cand.notes}</span>
      </header>
      <div className="openui-shell-thread-message-assistant">
        <div className="openui-shell-thread-message-assistant__content"><Answer content={cand.content} /></div>
      </div>
      <details><summary>Código</summary><pre>{code || cand.content}</pre></details>
    </section>
  );
}

function App() {
  const [data, setData] = useState(null);
  const [choices, setChoices] = useState({});
  const [index, setIndex] = useState(0);
  const [status, setStatus] = useState("");

  useEffect(() => {
    fetch("data", { cache: "no-store" }).then((r) => r.json()).then(setData).catch((e) => setStatus(e.message));
    fetch("choices", { cache: "no-store" }).then((r) => r.json()).then(setChoices).catch(() => {});
  }, []);

  const items = data?.items ?? [];
  const item = items[index];
  const go = (d) => { setIndex((i) => Math.min(Math.max(i + d, 0), items.length - 1)); window.scrollTo(0, 0); };
  const toggle = (key) => {
    if (!item || !key) return;
    const current = choices[item.id] ?? [];
    const next = current.includes(key) ? current.filter((k) => k !== key) : data.mode === "best" ? [key] : [...current, key];
    const all = { ...choices, [item.id]: next };
    setChoices(all);
    fetch("choices", { method: "POST", body: JSON.stringify(all) })
      .then((r) => setStatus(r.ok ? "salvo" : "ERRO ao salvar"))
      .catch(() => setStatus("ERRO ao salvar"));
  };

  useEffect(() => {
    const onKey = (e) => {
      if (e.target.closest("input, textarea, select, [role]")) return;
      if (e.key === "ArrowLeft") go(-1);
      if (e.key === "ArrowRight") go(1);
      if (/^[1-6]$/.test(e.key)) toggle(item?.candidates[Number(e.key) - 1]?.key);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (!item) return <p>{status || "Carregando…"}</p>;
  const total = Object.values(choices).reduce((n, v) => n + v.length, 0);
  const answered = items.filter((i) => choices[i.id]?.length).length;
  return (
    <>
      <nav>
        <div className="bar">
          <strong>{data.title}</strong>
          <span>{data.mode === "pick" ? `${total} escolhidas` : `${answered} de ${items.length} respondidos`}</span>
          <span>{status}</span>
          <span className="spacer" />
          <button onClick={() => go(-1)} disabled={index === 0}>← anterior</button>
          <span>{index + 1} / {items.length}</span>
          <button onClick={() => go(1)} disabled={index >= items.length - 1}>próximo →</button>
        </div>
      </nav>
      <main key={item.id}>
        <div className="request">
          <div className="meta" title={item.id}>{item.family} · {item.language} · {item.source}</div>
          <p>{item.user_request}</p>
          <details>
            <summary>Dados da tool ({item.tool_results.length})</summary>
            {item.tool_calls.map((c, i) => <pre key={"c" + i}>{c.function.name}({pretty(c.function.arguments)})</pre>)}
            {item.tool_results.map((r, i) => <pre key={"r" + i}>{pretty(r.content)}</pre>)}
          </details>
        </div>
        <div className="grid">
          {item.candidates.map((c, i) => (
            <Candidate key={c.key} cand={c} index={i} blind={data.blind}
              chosen={(choices[item.id] ?? []).includes(c.key)} onToggle={() => toggle(c.key)} />
          ))}
        </div>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")).render(<ThemeProvider mode="light"><App /></ThemeProvider>);
