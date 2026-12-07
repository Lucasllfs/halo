// Renderização de uma resposta (texto + blocos openui-lang), usada por app.jsx e compare.jsx.
import { Component, useState } from "react";
import { Renderer } from "@openuidev/react-lang";
import { openuiChatLibrary } from "@openuidev/react-ui/genui-lib";
import { MarkDownRenderer } from "@openuidev/react-ui/MarkDownRenderer";
import "@openuidev/react-ui/index.css";

export const BLOCK = /```openui-lang[ \t]*\n([\s\S]*?)(?:```|$)/g;

class Boundary extends Component {
  state = { error: null };
  static getDerivedStateFromError(error) { return { error }; }
  render() {
    return this.state.error
      ? <div className="err">Falha ao renderizar: {String(this.state.error.message)}</div>
      : this.props.children;
  }
}

function OpenUI({ code }) {
  const [errors, setErrors] = useState([]);
  const [action, setAction] = useState(null);
  return (
    <Boundary>
      <Renderer response={code} library={openuiChatLibrary} isStreaming={false} onError={setErrors} onAction={setAction} />
      {errors.length > 0 && (
        <div className="err">{errors.map((e, i) => <div key={i}>{e.severity ?? "erro"}: {e.message}</div>)}</div>
      )}
      {action && <div className="note">Ação disparada: <code>{JSON.stringify(action)}</code></div>}
    </Boundary>
  );
}

// Texto fora dos blocos aparece como texto; blocos openui-lang são renderizados.
export function Answer({ content }) {
  const parts = content.split(BLOCK); // índices ímpares = código
  return parts.map((part, i) =>
    i % 2 ? <OpenUI key={i} code={part} /> : part.trim() && <MarkDownRenderer key={i} textMarkdown={part.trim()} />);
}

export const pretty = (v) => {
  try { return JSON.stringify(typeof v === "string" ? JSON.parse(v) : v, null, 2); }
  catch { return String(v); }
};
