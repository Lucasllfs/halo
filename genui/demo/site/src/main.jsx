import { ThemeProvider } from "@openuidev/react-ui/ThemeProvider";
import "@openuidev/react-ui/index.css";
import { useEffect } from "react";
import { createRoot } from "react-dom/client";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import writeup from "../writeup.md?raw";
import { Chart } from "./charts.jsx";
import { Demo } from "./demo.jsx";
import "./style.css";

const GRAYS = ["#111111", "#8a8a8a", "#c4c4c4", "#4d4d4d", "#a8a8a8", "#dcdcdc", "#2e2e2e", "#6b6b6b"];
const THEME = Object.fromEntries(["default", "area", "bar", "horizontalBar", "line", "pie", "radar", "radial"]
  .map((name) => [`${name}ChartPalette`, GRAYS]));

const slug = (text) => String(text).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

const COMPONENTS = {
  h2: ({ children }) => <h2 id={slug(children)}>{children}</h2>,
  table: ({ node, ...props }) => <div className="scroll"><table {...props} /></div>,
};

// "<!-- chart:name -->" lines in writeup.md place the charts.
// Section 1 is set larger than the rest.
const SPLIT = writeup.indexOf("## 2.");
const OPENING = writeup.slice(0, SPLIT);
const BLOCKS = writeup.slice(SPLIT).split(/^<!-- chart:(\w+) -->$/m);

const SECTIONS = [...writeup.matchAll(/^## (.+)$/gm)].map((m) => m[1]);

function App() {
  useEffect(() => {
    const seen = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add("in"); seen.unobserve(e.target); }
    }), { rootMargin: "0px 0px -40px 0px" });
    document.querySelectorAll(".reveal").forEach((el) => seen.observe(el));
    return () => seen.disconnect();
  }, []);
  const jump = (id) => (e) => {
    e.preventDefault();
    document.getElementById(id).scrollIntoView({ behavior: "smooth" });
  };
  return (
    <>
      <header className="hero">
        <p className="eyebrow">Halo Competition · ft-inkling</p>
        <h1>Generative UI for local models</h1>
        <p className="lede">
          ChatGPT now answers with charts, cards and forms. This is Inkling 2 Mini, an open model you can host yourself,
          fine-tuned with Halo to do the same from one line of system prompt.
        </p>
        <div className="stats">
          <div><strong>18</strong><span>tokens of system prompt, in place of OpenUI's 16,660</span></div>
          <div><strong>0.043 s</strong><span>median first token, against 0.808 s with the long prompt and no prefix cache</span></div>
          <div><strong>0.7481</strong><span>UI Score, on par with the long prompt's 0.7549</span></div>
        </div>
        <nav>
          <a href="#demo" onClick={jump("demo")}>Demo</a>
          {SECTIONS.map((s) => <a key={s} href={`#${slug(s)}`} onClick={jump(slug(s))}>{s.replace(/^\d+\.\s*/, "")}</a>)}
        </nav>
      </header>
      <main>
        <Demo />
        <article>
          <div className="opening"><Markdown remarkPlugins={[remarkGfm]} components={COMPONENTS}>{OPENING}</Markdown></div>
          {BLOCKS.map((block, i) => (i % 2
            ? <Chart key={i} name={block} />
            : <Markdown key={i} remarkPlugins={[remarkGfm]} components={COMPONENTS}>{block}</Markdown>))}
        </article>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")).render(
  <ThemeProvider mode="light" lightTheme={THEME}><App /></ThemeProvider>,
);
