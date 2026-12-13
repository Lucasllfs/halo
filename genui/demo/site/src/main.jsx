import { ThemeProvider } from "@openuidev/react-ui/ThemeProvider";
import "@fontsource/poppins/400.css";
import "@fontsource/poppins/500.css";
import "@fontsource/poppins/600.css";
import "@openuidev/react-ui/index.css";
import { useEffect } from "react";
import { createRoot } from "react-dom/client";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import writeup from "../writeup.md?raw";
import { Chart } from "./charts.jsx";
import { Demo } from "./demo.jsx";
import { Hero } from "./hero.jsx";
import newspaper from "./assets/newspaper.webp";
import newspaperSmall from "./assets/newspaper-sm.webp";
import explainer from "./assets/explainer.mp4";
import explainerPoster from "./assets/explainer-poster.jpg";
import "./style.css";

const CHARTS = ["default", "area", "bar", "horizontalBar", "line", "pie", "radar", "radial"];
const PALETTE = ["#6d4aff", "#ff6a3d", "#14806f", "#111111", "#2b7fff", "#f5b400", "#c2185b", "#8a8a8a"];
const THEME = Object.fromEntries(CHARTS.map((name) => [`${name}ChartPalette`, PALETTE]));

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
    <ThemeProvider mode="light" lightTheme={THEME}>
      <header className="cover">
        <nav className="topbar">
          <span className="brand"><i />Inkling 2 Mini</span>
          <span className="links">
            <a href="#demo" onClick={jump("demo")}>Demo</a>
            <a href="#writeup" onClick={jump("writeup")}>Writeup</a>
            <a href="https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui">Model</a>
            <a href="https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data">Dataset</a>
            <a href="https://github.com/Lucasllfs/halo/tree/ft-inkling-genui/genui">Code</a>
          </span>
        </nav>
        <img className="cover-art" src={newspaper} srcSet={`${newspaperSmall} 669w, ${newspaper} 1004w`}
          sizes="(max-width: 860px) 92vw, 640px" alt="" fetchpriority="high" />
        <div className="cover-text">
          <p className="eyebrow">Halo Competition · ft-inkling</p>
          <h1>Generative UI<br />for local models</h1>
        </div>
      </header>
      <section className="intro">
        <p className="lede">An open model that answers with interfaces, from one line of system prompt.</p>
        <div className="cta">
          <a className="btn dark" href="#demo" onClick={jump("demo")}>See real answers</a>
          <a className="btn" href="#writeup" onClick={jump("writeup")}>Read the writeup</a>
        </div>
      </section>
      <section className="film">
        <video controls playsInline preload="metadata" poster={explainerPoster} src={explainer} />
        <p className="caption">The project in two minutes, with the recorded answers and the scores from the writeup.</p>
      </section>
      <Hero />
      <main>
        <Demo />
        <article id="writeup">
          <div className="opening"><Markdown remarkPlugins={[remarkGfm]} components={COMPONENTS}>{OPENING}</Markdown></div>
          {BLOCKS.map((block, i) => (i % 2
            ? <Chart key={i} name={block} />
            : <Markdown key={i} remarkPlugins={[remarkGfm]} components={COMPONENTS}>{block}</Markdown>))}
        </article>
      </main>
    </ThemeProvider>
  );
}

createRoot(document.getElementById("root")).render(<App />);
