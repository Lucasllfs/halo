// Values as written in genui/S4_FINAL.md, genui/S4_TRAIN.md, genui/S0_FUNDACAO.md and genui/eval/results reports.
const BASE = "Base, trigger", LONG = "Base, official prompt", OURS = "Fine-tune, trigger";
const three = (a, b, c) => [
  { label: BASE, tone: "light", value: a[0], sd: a[1] },
  { label: LONG, tone: "mid", value: b[0], sd: b[1] },
  { label: OURS, tone: "dark", value: c[0], sd: c[1] },
];
const pair = (title, base, ours) => ({
  title,
  rows: [{ label: "Base", tone: "mid", value: base[0], sd: base[1] }, { label: "Fine-tune", tone: "dark", value: ours[0], sd: ours[1] }],
});

export const CHARTS = {
  uiscore: {
    caption: "UI Score, higher is better. Whiskers are one standard deviation across 3 seeds.",
    groups: [
      { title: "Generator items", rows: three(["0.0598", "0.0014"], ["0.7549", "0.0128"], ["0.7481", "0.0310"]) },
      { title: "Held-out families", rows: three(["0.000", "0.000"], ["0.772", "0.008"], ["0.585", "0.035"]) },
      { title: "Real-data items", rows: three(["0.0000", "0.0000"], ["0.6065", "0.0068"], ["0.8194", "0.0267"]) },
    ],
  },
  validity: {
    caption: "Valid UI: share of the UIs written that pass the OpenUI parser. Generator items, 3 seeds.",
    groups: [{ rows: three(["0.000", "0.000"], ["0.960", "0.023"], ["0.824", "0.025"]) }],
  },
  decision: {
    caption: "Mode decision: share of items answered in the expected mode, UI or not. Generator items, 3 seeds.",
    groups: [{ rows: three(["0.215", "0.022"], ["0.822", "0.015"], ["0.933", "0.016"]) }],
  },
  general: {
    caption: "General suite without the trigger, 3 seeds. The axis starts at 0.",
    groups: [
      pair("IFEval prompt strict", ["0.9100", "0.0084"], ["0.8971", "0.0074"]),
      pair("MMLU-Pro", ["0.8273", "0.0061"], ["0.8160", "0.0072"]),
      pair("GSM8K", ["0.9700", "0.0035"], ["0.9740", "0.0020"]),
      pair("BFCL", ["0.8533", "0.0088"], ["0.8222", "0.0096"]),
    ],
  },
  tokens: {
    caption: "System prompt, tokens of the Inkling 2 Mini tokenizer.",
    max: 16660,
    groups: [{ rows: [{ label: LONG, tone: "mid", value: "16,660" }, { label: OURS, tone: "dark", value: "18" }] }],
  },
};
