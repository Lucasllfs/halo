import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { ThemeProvider } from "@openuidev/react-ui/ThemeProvider";
import { Answer, BLOCK, pretty } from "./render.jsx";

function Example({ row }) {
  const msgs = row.messages.filter((m) => m.role !== "system");
  const codes = msgs.filter((m) => m.role === "assistant").flatMap((m) => [...(m.content ?? "").matchAll(BLOCK)].map((x) => x[1]));
  const calls = msgs.flatMap((m) => m.tool_calls ?? []);
  const results = msgs.filter((m) => m.role === "tool");
  return (
    <>
      <div className="meta" title={row.id}>{row.family} · {row.language} · {row.kind}</div>
      {msgs.map((m, i) => {
        if (m.role === "user") return (
          <div key={i} className="openui-shell-thread-message-user">
            <div className="openui-shell-thread-message-user__content">{m.content}</div>
          </div>
        );
        if (m.role === "assistant" && m.content) return (
          <div key={i} className="openui-shell-thread-message-assistant">
            <div className="openui-shell-thread-message-assistant__content"><Answer content={m.content} /></div>
          </div>
        );
        return null;
      })}
      <footer>
        <details>
          <summary>Código</summary>
          {codes.length ? codes.map((c, i) => <pre key={i}>{c}</pre>) : <p>Sem bloco openui-lang.</p>}
        </details>
        <details>
          <summary>Tools ({results.length})</summary>
          {calls.map((c, i) => <pre key={"c" + i}>{c.function?.name}({pretty(c.function?.arguments)})</pre>)}
          {results.map((m, i) => <pre key={"r" + i}>{m.tool_call_id}: {pretty(m.content)}</pre>)}
          {!results.length && <p>Nenhum resultado de tool.</p>}
        </details>
        <code>{row.id}</code>
      </footer>
    </>
  );
}

function App() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [family, setFamily] = useState("");
  const [index, setIndex] = useState(0);

  useEffect(() => {
    fetch("data.json", { cache: "no-store" })
      .then((r) => { if (!r.ok) throw new Error("data.json não encontrado; rode sample.py"); return r.json(); })
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  const rows = data?.rows.filter((r) => !family || r.family === family) ?? [];
  const go = (d) => { setIndex((i) => Math.min(Math.max(i + d, 0), rows.length - 1)); window.scrollTo(0, 0); };

  useEffect(() => {
    const onKey = (e) => {
      if (e.target.closest("input, textarea, select, [role]")) return;
      if (e.key === "ArrowLeft") go(-1);
      if (e.key === "ArrowRight") go(1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (error) return <p className="err">{error}</p>;
  if (!data) return <p>Carregando…</p>;
  const families = [...new Set(data.rows.map((r) => r.family))].sort();
  const row = rows[index];
  return (
    <>
      <nav>
        <div className="column">
          <select value={family} onChange={(e) => { setFamily(e.target.value); setIndex(0); }}>
            <option value="">todas as famílias ({data.rows.length})</option>
            {families.map((f) => <option key={f} value={f}>{f} ({data.rows.filter((r) => r.family === f).length})</option>)}
          </select>
          <span className="spacer" />
          <button aria-label="anterior" onClick={() => go(-1)} disabled={index === 0}>← anterior</button>
          <span title={`seed ${data.seed}`}>{index + 1} / {rows.length}</span>
          <button aria-label="próximo" onClick={() => go(1)} disabled={index >= rows.length - 1}>próximo →</button>
        </div>
      </nav>
      <main className="column">{row && <Example key={row.id} row={row} />}</main>
    </>
  );
}

createRoot(document.getElementById("root")).render(<ThemeProvider mode="light"><App /></ThemeProvider>);
