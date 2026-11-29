// Review-2 slides (12 slides, 10-minute talk). Build:
//   python docs/review2/slides/make_slide_data.py        (numbers and series from the registry)
//   pdflatex + pdftoppm for docs/review2/slides/figs/*.tex  (figures and equations)
//   node docs/review2/slides/build_deck.js                 (NODE_PATH must contain pptxgenjs)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const FIG = path.join(HERE, "figs");
const D = JSON.parse(fs.readFileSync(path.join(HERE, "slide_data.json"), "utf-8"));
const N = D.numbers;
const OUT = path.join(HERE, "review2_slides.pptx");
const LOGO = path.join(HERE, "..", "report", "iiitdm_logo.png");

const THEME = {
  name: "Review-2 academic",
  headFontFace: "Cambria",
  bodyFontFace: "Cambria",
  colors: {
    dk1: "1A1A1A", lt1: "FFFFFF", dk2: "3D4650", lt2: "F2F3F5",
    accent1: "0072B2", accent2: "D55E00", accent3: "009E73", accent4: "CC79A7", accent5: "9A9A9A", accent6: "E69F00",
    hlink: "0072B2", folHlink: "6B6B6B",
  },
};
// hex values for options that only take hex (chart colours, grid lines)
const HEX = { ink: "1A1A1A", slate: "3D4650", mut: "6B6B6B", grid: "E3E5E8", L1: "009E73", L2: "D55E00", L3: "0072B2",
              enc: "CC79A7", untrained: "9A9A9A", E: "2B2B2B", Nn: "8C8C8C", C: "CFCFCF" };

const W = 13.333, H = 7.5, MX = 0.55;

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
// place an image inside a box (x, y, w, h), keeping its aspect ratio; returns the box actually used
function fitImage(slide, file, x, y, w, h, align = "left", name = "") {
  const s = pngSize(file);
  let iw = w, ih = (w * s.h) / s.w;
  if (ih > h) { ih = h; iw = (h * s.w) / s.h; }
  const ix = align === "center" ? x + (w - iw) / 2 : x;
  slide.addImage({ path: file, x: ix, y, w: iw, h: ih, objectName: name || path.basename(file) });
  return { x: ix, y, w: iw, h: ih };
}
const fmt = (v, d = 4) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "How Well Do Large Language Models Predict Conflict Between Human Annotators?";
  pres.author = "M. Chandru, M. Karthikeya Raghuveer";
  pres.subject = "B.Tech Project Review-2, IIITDM Kurnool";
  const C = pres.SchemeColor;

  // ------------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "TITLE",
    background: { color: "FFFFFF" },
    objects: [
      { image: { path: LOGO, x: (W - 1.45) / 2, y: 0.4, w: 1.45, h: 1.45 } },
      { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.05, w: W - 1.8, h: 1.35, fontSize: 30, bold: true,
          color: C.text1, align: "center", valign: "middle" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.4, w: W - 1.8, h: 0.55, fontSize: 18, italic: true,
          color: C.text2, align: "center", valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: "FFFFFF" },
    margin: [0.3, MX, 0.45, MX],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.28, w: W - 2 * MX, h: 0.72, fontSize: 28, bold: true,
          color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: W - MX - 0.6, y: H - 0.42, w: 0.6, h: 0.3, fontSize: 10, color: HEX.slate, align: "right" },
  });

  const chartBase = () => ({
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
    titleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt",
    catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.slate, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
    titleColor: HEX.ink, titleFontSize: 14, catAxisTitleColor: HEX.slate, valAxisTitleColor: HEX.slate,
    catAxisTitleFontSize: 12, valAxisTitleFontSize: 12, legendFontSize: 12, legendColor: HEX.slate,
    valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
    catAxisMajorTickMark: "none", valAxisMajorTickMark: "none",
    catAxisLineColor: HEX.mut, valAxisLineShow: false, dataLabelColor: HEX.ink, dataLabelFontSize: 11,
  });
  const notesOf = (lines) => lines.join("\n");

  // ================================================================== 1 title
  {
    const s = pres.addSlide({ masterName: "TITLE" });
    s.addText("How Well Do Large Language Models Predict Conflict Between Human Annotators?", { placeholder: "title" });
    s.addText("Answers, confidences and hidden states of five frozen LLMs on ChaosNLI", { placeholder: "body" });
    s.addText([
      { text: "Group G7", options: { bold: true, breakLine: true } },
      { text: "M. Chandru", options: { bold: true } }, { text: "          " },
      { text: "M. Karthikeya Raghuveer", options: { bold: true } }, { text: "", options: { breakLine: true } },
      { text: "Guide: Dr. Alapan Kuila", options: { breakLine: true } },
    ], { x: 0.9, y: 4.15, w: W - 1.8, h: 1.3, fontSize: 18, color: C.text1, align: "center", isTextBox: true,
         paraSpaceAfter: 6, objectName: "team" });
    s.addText([
      { text: "Department of Computer Science and Engineering", options: { breakLine: true } },
      { text: "Indian Institute of Information Technology Design and Manufacturing Kurnool" },
    ], { x: 0.9, y: 5.55, w: W - 1.8, h: 1.2, fontSize: 15, color: C.text2, align: "center", isTextBox: true, objectName: "institute" });
    s.addNotes(notesOf([
      "1. Title (Chandru, 20 s)",
      "Good afternoon. We are Group G7, guided by Dr. Alapan Kuila.",
      "Our question: before anyone labels an item, can an LLM tell how much human annotators will disagree on it?",
      "I will cover the problem, IAA, prior work and the architecture. Karthikeya will cover the maths, the evaluation and the results.",
    ]));
  }

  // ================================================================== 2 problem
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Problem: human annotators often disagree", { placeholder: "title" });
    s.addText([
      { text: "Premise: ", options: { bold: true } }, { text: "“… they squeezed about forty thousand people in there”", options: { italic: true, breakLine: true } },
      { text: "Hypothesis: ", options: { bold: true } }, { text: "“It doesn't hold many people.”", options: { italic: true } },
    ], { x: MX, y: 1.2, w: 6.3, h: 0.75, fontSize: 15, color: C.text1, isTextBox: true, margin: 0, objectName: "item text" });
    const names = ["100 annotators", "Qwen2.5-7B", "Gemma-2-9B", "OLMo-2-7B", "Mistral-7B", "Granite-3.3-8B"];
    const keys = ["qwen", "gemma", "olmo", "mistral", "granite"];
    const rowsP = [D.worked.y, ...keys.map((k) => D.worked.probs[k])];
    const series = ["Entailment", "Neutral", "Contradiction"].map((lab, c) => ({
      name: lab, labels: names, values: rowsP.map((p) => Math.round(1000 * p[c]) / 10) }));
    s.addChart(pres.charts.BAR, series, {
      x: MX, y: 2.0, w: 6.3, h: 3.55, barDir: "bar", barGrouping: "percentStacked", catAxisOrientation: "maxMin",
      chartColors: [HEX.E, HEX.Nn, HEX.C], ...chartBase(), valAxisHidden: false,
      valAxisLabelFormatCode: "0%", showLegend: true, legendPos: "t", barGapWidthPct: 45,
      showTitle: true, title: "Vote split vs each LLM's label probabilities (L2)", objectName: "split chart" });
    s.addText("100 people split 59 / 18 / 23. Four of the five LLMs put ≥ 95% on one label; written answers: E, E, N, E, E.",
      { x: MX, y: 5.65, w: 6.3, h: 0.6, fontSize: 14, color: C.text2, isTextBox: true, margin: 0, objectName: "split note" });

    const e = D.agreement_hist.edges, cnt = D.agreement_hist.counts;
    const band = (lo, hi) => cnt.reduce((acc, c, k) => acc + (e[k] >= lo - 1e-9 && e[k] < hi - 1e-9 ? c : 0), 0);
    const bands = [band(0, 0.5), band(0.5, 0.7), band(0.7, 2)];
    const total = bands.reduce((a, b) => a + b, 0);
    s.addChart(pres.charts.BAR, [{ name: "items", values: bands,
      labels: ["low agreement", "medium agreement", "high agreement"] }], {
      x: 7.2, y: 1.2, w: 5.6, h: 4.35, barDir: "col", chartColors: [HEX.slate], ...chartBase(), barGapWidthPct: 45,
      showLegend: false, showTitle: true, title: "1,275 items, grouped by how much their annotators agree",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 13, valAxisHidden: true, valGridLine: { style: "none" },
      valAxisMaxVal: 700, catAxisLabelFontSize: 14, objectName: "agreement bands" });
    const h = D.ia.human;
    s.addText([
      { text: `Fleiss' κ = ${h.kappa.toFixed(3)} (“fair”).  `, options: { bold: true } },
      { text: `For ${pct(h.share_P_below_half)} of items two random annotators are more likely to disagree than to agree.` },
    ], { x: 7.2, y: 5.65, w: 5.6, h: 0.6, fontSize: 14, color: C.text2, isTextBox: true, margin: 0, objectName: "kappa note" });
    s.addText([
      { text: "Question:  ", options: { bold: true } },
      { text: "can an LLM tell how much people will disagree on an item, before anyone labels it?" },
    ], { x: MX, y: 6.4, w: W - 2 * MX, h: 0.45, fontSize: 16, color: C.text1, isTextBox: true, margin: 0, objectName: "question" });
    s.addNotes(notesOf([
      "2. Problem (Chandru, 60 s)",
      "Data: ChaosNLI, with 1,275 NLI items. 100 people labelled each one: Entailment, Neutral or Contradiction.",
      "Example item: 59 E, 18 N, 23 C. A normal dataset keeps only \"E\" and throws the conflict away.",
      "The LLM bars: four of the five models put about 95% on one label, and only Qwen is unsure. Their written answers are E, E, N, E, E.",
      "Right chart: we grouped the items by agreement. 585 are low, 536 medium and 154 high.",
      "Fleiss' kappa for the whole set is 0.284, only \"fair\". On 45.9% of items, two random annotators are more likely to disagree than to agree.",
      "So the question: can an LLM predict this conflict before anyone labels the item?",
    ]));
  }

  // ================================================================== 3 IAA
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Predicting the vote split = predicting inter-annotator agreement", { placeholder: "title" });
    fitImage(s, path.join(FIG, "eq_iaa.png"), MX, 1.2, 7.3, 5.05, "left", "IAA equations");
    const h = D.ia.human;
    const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.ink, border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 1, color: HEX.ink }, { type: "none" }] } });
    const row = (a, b, last = false) => [
      { text: a, options: { border: [{ type: "none" }, { type: "none" }, last ? { type: "solid", pt: 1, color: HEX.ink } : { type: "solid", pt: 0.5, color: HEX.grid }, { type: "none" }] } },
      { text: b, options: { align: "right", border: [{ type: "none" }, { type: "none" }, last ? { type: "solid", pt: 1, color: HEX.ink } : { type: "solid", pt: 0.5, color: HEX.grid }, { type: "none" }] } }];
    s.addTable([
      [hdr("Development pool, 1,275 items"), { ...hdr("value"), options: { ...hdr("value").options, align: "right" } }],
      row("mean per-item IAA", h.P_bar.toFixed(3)),
      row("Fleiss' κ", h.kappa.toFixed(3)),
      row("items with Pᵢ < 0.5", pct(h.share_P_below_half)),
      row("worked item Pᵢ (59 / 18 / 23)", D.ia.worked.P.toFixed(3), true),
    ], { x: 8.3, y: 1.3, w: 4.5, colW: [3.3, 1.2], fontSize: 14, color: C.text1, fontFace: "Cambria", rowH: 0.42, margin: [3, 4, 3, 0],
         objectName: "IAA table" });
    s.addText([
      { text: "Consequence. ", options: { bold: true } },
      { text: "A model that predicts the split p̂ᵢ also predicts each item's agreement Âᵢ = Σ p̂², before anyone labels it. " +
              "We score how close the predicted split is with JSD, and check that predicted and real IAA match." },
    ], { x: 8.3, y: 3.75, w: 4.5, h: 1.7, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top", objectName: "consequence" });
    s.addNotes(notesOf([
      "3. IAA (Chandru, 60 s)",
      "IAA = how consistently annotators label the same item.",
      "P_i = the fraction of annotator pairs who agree on item i. Example: (59x58 + 18x17 + 23x22) / (100x99) = 0.428.",
      "Kappa = average agreement, corrected for the agreement you would get by chance. For our data it is 0.284.",
      "The key link: if our model predicts the vote split p-hat, it also predicts the IAA. Â = sum of p-hat squared = the chance that two annotators agree.",
      "So predicting the split = predicting IAA, per item, before labelling.",
      "We score the split with JSD (0 = identical) and check how well predicted IAA matches real IAA.",
    ]));
  }

  // ================================================================== 4 related work
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Prior work and the gap this project addresses", { placeholder: "title" });
    const rule = (pt, color) => ({ type: "solid", pt, color });
    const none = { type: "none" };
    const cell = (t, o = {}) => ({ text: t, options: { valign: "middle", border: [none, none, rule(0.5, HEX.grid), none], ...o } });
    const head = (t) => ({ text: t, options: { bold: true, valign: "middle", border: [rule(1.25, HEX.ink), none, rule(1, HEX.ink), none] } });
    const rows = [
      [head("Work"), head("What it uses"), head("What it found / how we use it")],
      [cell("Pavlick & Kwiatkowski 2019; Nie et al. 2020 (ChaosNLI)"), cell("many human labels per NLI item"), cell("disagreement is useful information, not noise; 100 votes per item (our data)")],
      [cell("Zhou et al. 2022 (Distributed NLI); Meissner et al. 2021"), cell("RoBERTa outputs, MC dropout, soft-label fine-tuning"), cell("predict the human split; our encoder baselines")],
      [cell("Lee et al. 2023"), cell("raw LLM output probabilities"), cell("LLMs miss the opinions of the minority of annotators")],
      [cell("Ni et al. 2025"), cell("prompting LLMs: stated %, sampled answers"), cell("asked our question using prompts only; a smaller fine-tuned model often did better")],
      [cell("Lyu et al. 2026 (Human-Residual Steering)"), cell("internal states of frozen LLMs"), cell("reading internal states for human distributions is published")],
      [cell("This work", { bold: true, border: [none, none, rule(1.25, HEX.ink), none] }),
       cell("the LLM’s answer, its label probabilities and its hidden state", { bold: true, border: [none, none, rule(1.25, HEX.ink), none] }),
       cell("which level best predicts disagreement; IAA per item; a router that decides how many annotators each item needs", { bold: true, border: [none, none, rule(1.25, HEX.ink), none] })],
    ];
    s.addTable(rows, { x: MX, y: 1.25, w: W - 2 * MX, colW: [4.0, 3.9, 4.33], fontSize: 14, color: C.text1, fontFace: "Cambria",
                       rowH: 0.56, margin: [4, 6, 4, 0], objectName: "related work table" });
    s.addNotes(notesOf([
      "4. Prior work (Chandru, 45 s)",
      "ChaosNLI, Pavlick: disagreement is real information, not noise.",
      "Zhou, Meissner: predict the split with RoBERTa. These are our baselines.",
      "Lee 2023: LLMs miss the minority opinions.",
      "Ni 2025: asked our question with prompts only, and a smaller fine-tuned model often did better.",
      "Lyu 2026: already reads internal states, so that idea alone is not new.",
      "Ours: three access levels compared with the same reader, IAA per item, and a router.",
    ]));
  }

  // ================================================================== 5 architecture
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("System architecture: three levels of LLM access, one reader", { placeholder: "title" });
    const box = fitImage(s, path.join(FIG, "arch.png"), MX - 0.15, 1.2, W - 2 * MX + 0.3, 3.7, "center", "architecture");
    const y = box.y + box.h + 0.35;
    const cols = [
      ["Frozen LLMs. ", "Each model reads the item once; answers, label log-probabilities and hidden states were extracted once on GPU and cached."],
      ["Only the reader is trained. ", "48 parameters at L1/L2 (15 × 3 + 3); 963 at L3 (320 × 3 + 3), thanks to PCA from 19,456 to 320 inputs."],
      ["Matched comparison. ", "Same reader, same 1,275 items, same folds and tests at every level, so differences come from the inputs (see the width control)."],
    ];
    const cw = (W - 2 * MX - 0.6) / 3;
    cols.forEach(([a, b], k) => s.addText([{ text: a, options: { bold: true } }, { text: b }],
      { x: MX + k * (cw + 0.3), y, w: cw, h: 1.3, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top",
        objectName: `arch note ${k + 1}` }));
    s.addNotes(notesOf([
      "5. Architecture (Chandru, 60 s)",
      "Each item goes once through 5 frozen open LLMs: Qwen, Gemma, OLMo, Mistral, Granite.",
      "From each model we read 3 levels: - L1: the written answer, one-hot, 3 numbers. - L2: the probabilities of the 3 label words, 3 numbers. - L3: the hidden state, 3,584 or 4,096 numbers.",
      "Standardise each block: mean 0, sd 1, computed on the training items. L3 is also cut to 64 numbers per model by PCA.",
      "Concatenate the 5 models: z has 15 numbers at L1 and L2, and 320 at L3.",
      "The reader, softmax regression, turns z into a predicted split p-hat.",
      "Only the reader is trained: 48 parameters at L1/L2 and 963 at L3. The LLMs never change.",
      "Same reader, items and folds at every level, so any difference comes from the information alone.",
    ]));
  }

  // ================================================================== 6 levels
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Inside one LLM: where L1, L2 and L3 are read", { placeholder: "title" });
    const b1 = fitImage(s, path.join(FIG, "inside.png"), MX, 1.2, W - 2 * MX, 2.45, "center", "inside one LLM");
    const b2 = fitImage(s, path.join(FIG, "eq_levels.png"), MX, b1.y + b1.h + 0.3, W - 2 * MX, 1.5, "center", "level equations");
    s.addText([
      { text: "Consequence.  ", options: { bold: true } },
      { text: "L2 scores each whole label word (2–5 tokens) and renormalises. Only its first token is predicted from h, through 3 fixed rows of U; the later tokens are scored at later positions. L3 gives the reader all 3,584–4,096 numbers of h at the answer position, and the reader learns what to use. L1 comes from a separate greedy reply (76 of 1,275 items needed a fallback for at least one model)." },
    ], { x: MX, y: b2.y + b2.h + 0.3, w: W - 2 * MX, h: 1.0, fontSize: 15, color: C.text1, isTextBox: true, margin: 0, valign: "top",
         objectName: "projection note" });
    s.addNotes(notesOf([
      "6. Inside one LLM (Chandru, 60 s)",
      "The prompt ends with \"LABEL:\". At that position the model holds a hidden state h. That vector is L3.",
      "The output layer gives every vocabulary word a score: U times h.",
      "L2 scores each whole label word, which is 2 to 5 tokens, and renormalises over the 3 labels. Only the first token comes from h through U; later tokens are scored at later positions.",
      "So L2 is not simply 3 numbers computed from L3. Whether h at the answer position says more about disagreement is tested, not assumed.",
      "L1 is the label in a separate greedy reply; if it cannot be parsed we use the top L2 label (76 of 1,275 items, for at least one model).",
      "\"Now Karthikeya will explain the reader.\"",
    ]));
  }

  // ================================================================== 7 reader
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("The reader: softmax regression", { placeholder: "title" });
    const st1 = fitImage(s, path.join(FIG, "step1.png"), MX, 1.2, W - 2 * MX, 0.95, "left", "step 1 input");
    fitImage(s, path.join(FIG, "steps.png"), MX, st1.y + st1.h + 0.25, 7.85, 4.4, "left", "steps 2-5");
    const J = D.lbfgs, maxLen = Math.max(J.L1.J.length, J.L2.J.length, J.L3.J.length);
    const labels = Array.from({ length: maxLen }, (_, k) => String(k));
    const pad = (a) => labels.map((_, k) => (k < a.length ? Math.round(a[k] * 1e4) / 1e4 : null));
    s.addChart(pres.charts.LINE, [
      { name: `L1 (${J.L1.J.length - 1} iterations)`, labels, values: pad(J.L1.J) },
      { name: `L2 (${J.L2.J.length - 1})`, labels, values: pad(J.L2.J) },
      { name: `L3 (${J.L3.J.length - 1})`, labels, values: pad(J.L3.J) },
    ], { x: 8.8, y: 2.35, w: 4.0, h: 3.3, chartColors: [HEX.L1, HEX.L2, HEX.L3], lineSize: 2, lineDataSymbol: "none",
         ...chartBase(), valAxisMinVal: 0.8, valAxisMaxVal: 1.12, valAxisLabelFormatCode: "0.00", catAxisLabelFrequency: 50,
         catAxisLabelFontSize: 11, showLegend: true, legendPos: "t", showTitle: true, title: "Training: loss J falling",
         showCatAxisTitle: true, catAxisTitle: "iteration", displayBlanksAs: "gap", objectName: "lbfgs chart" });
    s.addText([
      { text: "Same steps at every level; only the input z changes: ", options: { bold: true } },
      { text: "L1 = 5 one-hot answers (15 numbers), L2 = 5 × 3 label log-probabilities (15), L3 = 5 hidden states, each cut to 64 by PCA (320)." },
    ], { x: 8.8, y: 5.8, w: 4.0, h: 1.1, fontSize: 12, color: C.text1, isTextBox: true, margin: 0, valign: "top", objectName: "levels note" });
    s.addNotes(notesOf([
      "7. The reader (Karthikeya, 70 s)",
      "Same example item. It is held out: the reader was trained on the other 1,020 items.",
      "1 Input: the answers E, E, N, E, E become one-hot, are standardised and joined into 15 numbers. Qwen's E is 1.848 because Qwen rarely says E.",
      "2 Scores: s = b + W z. Each model adds its share to each label. For E: 0.174 (bias) + 0.392 Qwen + 0.191 Gemma - 0.052 OLMo + 0.128 Mistral + 0.201 Granite = 1.033. Same for N and C gives s = (1.033, 0.294, -1.328).",
      "3 Softmax: e^1.033 = 2.811, e^0.294 = 1.342, e^-1.328 = 0.265, total 4.418. Divide each by the total to get (0.636, 0.304, 0.060). The humans gave (0.59, 0.18, 0.23).",
      "4 Loss: CE for this item = 1.128, which measures how wrong this one prediction is. J = the average CE over the 1,020 training items (0.8877) + lambda ||W||^2. The penalty is added once for the whole model, not per item: 0.0001 x 0.316 = 0.00003, tiny at L1.",
      "Training (the chart): per score, the error is p-hat - y = (+0.046, +0.124, -0.170): E and N too high, C too low. Per weight, the error times that weight's input: Qwen's E weight gets 0.046 x 1.848 = 0.085, positive, so it goes down. Average this over all 1,020 items, add 2 lambda W from the penalty, move W a step downhill, and repeat until J stops falling (20, 32, 216 steps for L1, L2, L3). If asked which optimiser: L-BFGS, a standard gradient method from 1989, used by scikit-learn.",
      "The same steps apply at every level. Only z changes.",
    ]));
  }

  // ================================================================== 8 protocol
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Evaluation: every method gets the same items and folds", { placeholder: "title" });
    fitImage(s, path.join(FIG, "protocol.png"), MX, 1.25, 7.0, 4.6, "left", "protocol diagram");
    s.addText([
      { text: "In simple words: ", options: { bold: true } },
      { text: "every method is trained and tested on exactly the same items, so differences come from the inputs it is given (their content and, as the width control shows, partly their number). " +
              "No item is ever predicted by a model that has seen that item, or another item with the same premise." },
    ], { x: MX, y: 4.85, w: 7.0, h: 1.0, fontSize: 15, color: C.text1, isTextBox: true, margin: 0, valign: "top", objectName: "protocol plain" });
    const para = (head, items) => [
      { text: head, options: { bold: true, breakLine: true, paraSpaceAfter: 4 } },
      ...items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: true, paraSpaceAfter: k === items.length - 1 ? 12 : 4 } })),
    ];
    s.addText([
      ...para("Measures", ["JSD(y, p̂): distance between predicted and human split", "match between predicted and real per-item IAA"]),
      ...para("Baselines", ["share of LLM answers; mean LLM confidence (+ temperature)",
                            "RoBERTa-large-MNLI: as is, MC dropout, temperature, fine-tuned on y"]),
    ], { x: 7.9, y: 1.25, w: 4.9, h: 5.0, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top", objectName: "protocol text" });
    s.addNotes(notesOf([
      "8. Evaluation (Karthikeya, 50 s)",
      "Two measures: JSD (the distance from the human split, lower is better) and how well predicted IAA matches real IAA.",
      "Baselines without training: share of LLM answers, mean LLM confidence, and mean confidence with temperature.",
      "RoBERTa-large-MNLI: as is, with MC dropout, with temperature, and fine-tuned on the votes.",
      "Cross-fitting: 5 folds, train on 4 and predict the 5th, repeated 3 times. Items with the same premise stay in the same fold.",
      "No item is ever predicted by a model that saw it, and every method gets exactly the same items.",
    ]));
  }

  // ================================================================== 9 results: distribution
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Result 1: each deeper level predicts the vote split better", { placeholder: "title" });
    const order = ["enc0", "voteA", "meanconfA", "L1", "tempA", "encft", "L2", "L3"];
    const lab = { enc0: "RoBERTa-large-MNLI, as is", const: "constant prior", voteA: "share of LLM answers", meanconfA: "mean LLM confidence",
                  L1: "L1 answers + reader", tempA: "mean confidence + temperature", encft: "RoBERTa fine-tuned on votes",
                  L2: "L2 confidences + reader", L2AC: "L2, two prompts + reader", L3: "L3 hidden state + reader", L3AC: "L3, two prompts + reader" };
    const grp = { enc0: 1, encft: 1, const: 0, voteA: 0, meanconfA: 0, tempA: 0 };
    const names = order.map((k) => lab[k]);
    const ser = ["untrained baselines", "RoBERTa-large-MNLI", "5 LLMs + reader"].map((nm, g) => ({
      name: nm, labels: names, values: order.map((k) => ((grp[k] ?? 2) === g ? Math.round(D.jsd[k] * 1e4) / 1e4 : 0)) }));
    s.addChart(pres.charts.BAR, ser, {
      x: MX, y: 1.15, w: 7.2, h: 5.2, barDir: "bar", barGrouping: "stacked", catAxisOrientation: "maxMin",
      chartColors: [HEX.untrained, HEX.enc, HEX.L3], ...chartBase(), barGapWidthPct: 35, valAxisMinVal: 0, valAxisMaxVal: 0.18,
      valAxisLabelFormatCode: "0.00", showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0.0000;;;",
      dataLabelColor: "FFFFFF", dataLabelFontSize: 11, catAxisLabelFontSize: 12, showLegend: true, legendPos: "b",
      showTitle: true, title: "Mean JSD to the 100-vote split (lower is better)", objectName: "jsd chart" });
    const none = { type: "none" }, thin = { type: "solid", pt: 0.5, color: HEX.grid }, thick = { type: "solid", pt: 1, color: HEX.ink };
    const tr = (a, b, c, last = false) => [a, b].map((t, k) => ({ text: t, options: { align: k ? "right" : "left",
      border: [none, none, last ? thick : thin, none] } }));
    const th = ["Comparison", "JSD lower by"].map((t, k) => ({ text: t, options: { bold: true, align: k ? "right" : "left",
      border: [thick, none, thick, none] } }));
    s.addTable([th,
      tr("L1 → L2", N["d.L1L2"], N["ci.L1L2"]),
      tr("L2 → L3", N["d.L2L3"], N["ci.L2L3"]),
      tr("RoBERTa fine-tuned → L2", N["d.ftL2"], N["ci.ftL2"]),
      tr("RoBERTa fine-tuned → L3", N["d.ftL3"], N["ci.ftL3"], true),
    ], { x: 8.05, y: 1.25, w: 4.75, colW: [2.85, 1.9], fontSize: 15, color: C.text1, fontFace: "Cambria", rowH: 0.5,
         margin: [3, 3, 3, 0], objectName: "paired table" });
    s.addNotes(notesOf([
      "9. Result 1: the vote split (Karthikeya, 60 s)",
      "Mean JSD, lower is better. Grey = untrained, pink = RoBERTa, blue = our 5 LLMs with the reader.",
      "The ladder: L1 0.0560, then L2 0.0460, then L3 0.0402. Each deeper level is better.",
      "RoBERTa fine-tuned on the votes reaches 0.0477: slightly worse than L2 (0.0460, not significant) and clearly worse than L3 (0.0402), by 0.0075.",
      "The untrained baselines are far worse. RoBERTa as is gets 0.1685.",
      "Message: the hidden state carries extra information about the split.",
    ]));
  }

  // ================================================================== 10 results: agreement
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Result 2: hidden states best predict which items people disagree on", { placeholder: "title" });
    const src = Object.fromEntries(D.ia.sources.map((x) => [x.key, x]));
    const order = ["voteA", "meanconfA", "tempA", "L1", "encft", "L2", "L3"];
    const lab = { voteA: "share of LLM answers", meanconfA: "mean LLM confidence", tempA: "mean conf. + temperature", L1: "L1 answers",
                  encft: "RoBERTa fine-tuned", L2: "L2 confidences", L2AC: "L2, two prompts", L3: "L3 hidden state", L3AC: "L3, two prompts" };
    const grp = { voteA: 0, meanconfA: 0, tempA: 0, encft: 1 };
    const names = order.map((k) => lab[k]);
    const ser = ["untrained", "RoBERTa", "5 LLMs + reader"].map((nm, g) => ({
      name: nm, labels: names, values: order.map((k) => ((grp[k] ?? 2) === g ? Math.round(src[k].spearman * 1e3) / 1e3 : 0)) }));
    s.addChart(pres.charts.BAR, ser, {
      x: MX, y: 1.15, w: 6.3, h: 4.6, barDir: "bar", barGrouping: "stacked", catAxisOrientation: "maxMin",
      chartColors: [HEX.untrained, HEX.enc, HEX.L3], ...chartBase(), barGapWidthPct: 35, valAxisMinVal: 0, valAxisMaxVal: 0.6,
      valAxisLabelFormatCode: "0.0", showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0.000;;;", dataLabelColor: "FFFFFF",
      showLegend: false, showTitle: true, title: "How well predicted IAA matches real IAA (1 = perfect)", objectName: "rho chart" });
    const t = D.terciles;
    const tl = [`least contested third`, `middle third`, `most contested third`];
    s.addChart(pres.charts.BAR, [
      { name: "RoBERTa fine-tuned", labels: tl, values: t.encft.map((v) => Math.round(v * 1e4) / 1e4) },
      { name: "L2 confidences", labels: tl, values: t.L2.map((v) => Math.round(v * 1e4) / 1e4) },
      { name: "L3 hidden state", labels: tl, values: t.L3.map((v) => Math.round(v * 1e4) / 1e4) },
    ], { x: 7.1, y: 1.15, w: 5.7, h: 4.6, barDir: "col", barGrouping: "clustered", chartColors: [HEX.enc, HEX.L2, HEX.L3],
         ...chartBase(), valAxisMinVal: 0, valAxisMaxVal: 0.06, valAxisLabelFormatCode: "0.00", showValue: true,
         dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 10, showLegend: true, legendPos: "b",
         barGapWidthPct: 60, catAxisLabelFontSize: 12, showTitle: true, title: "Mean JSD by how much the 100 annotators disagree",
         objectName: "tercile chart" });
    const a = D.ia.annotators;
    const cmp = Object.fromEntries(D.ia.comparisons.map((c) => [c.first + c.second, c]));
    const ci = (c) => `[${c.ci95.map((v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3)).join(", ")}]`;
    s.addText([
      { text: "Hidden states beat fine-tuned RoBERTa, and the gap is largest on the items people disagree on most.", options: { breakLine: true } },
      { text: "The 5 LLMs disagree with each other about as much as humans do, but on different items, so counting LLM votes is not enough." },
    ], { x: MX, y: 5.9, w: W - 2 * MX, h: 0.95, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top", objectName: "agreement notes" });
    s.addNotes(notesOf([
      "10. Result 2: IAA (Karthikeya, 70 s)",
      "Left: how well predicted IAA matches real per-item IAA (1 = perfect).",
      "The same ladder: L1 0.351, L2 0.442, L3 0.484. RoBERTa fine-tuned gets 0.402.",
      "Just counting the 5 LLMs' votes gives only 0.322.",
      "Right: the items are split into thirds by how much people disagree. On clear items L3 and RoBERTa are level. On the most contested third, L3 gets 0.037 and RoBERTa 0.054.",
      "So the hidden state helps most exactly where annotators conflict.",
      "The LLMs disagree with each other as much as humans do, but on different items, so the link has to be learned from human votes.",
    ]));
  }

  // ================================================================== 11 router + conclusions
  {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText("Application: routing items to annotators, and conclusions", { placeholder: "title" });
    fitImage(s, path.join(FIG, "eq_router.png"), MX, 1.1, 6.5, 1.85, "left", "router equations");
    const r = D.router;
    // fixed-k reference points are separated by empty points so that no line joins them
    const fx = [], fy = [];
    r.fixed_k.forEach((k, j) => { if (j) { fx.push(k - 0.5); fy.push(null); } fx.push(k); fy.push(r.fixed_err[j]); });
    const xs = [...r.cost, ...fx];
    const nR = r.cost.length, nF = fx.length;
    const rnd = (v) => (v === null ? null : Math.round(v * 100) / 100);
    s.addChart(pres.charts.SCATTER, [
      { name: "X", values: xs },
      { name: "router (L3)", values: [...r.router.map(rnd), ...Array(nF).fill(null)] },
      { name: "same budget, random items", values: [...r.shuffled.map(rnd), ...Array(nF).fill(null)] },
      { name: "k annotators per item", values: [...Array(nR).fill(null), ...fy.map(rnd)] },
    ], {
         displayBlanksAs: "gap", x: MX, y: 3.1, w: 6.4, h: 3.35, chartColors: [HEX.L3, HEX.untrained, HEX.ink], lineSize: 2, lineDataSymbolSize: 7,
         ...chartBase(), valAxisMinVal: 15, valAxisMaxVal: 36, catAxisMinVal: 0, catAxisMaxVal: 5.5,
         valAxisLabelFormatCode: "0", catAxisLabelFormatCode: "0", showLegend: true, legendPos: "b",
         showValAxisTitle: true, valAxisTitle: "label error (%)", showCatAxisTitle: true, catAxisTitle: "annotators per item",
         showTitle: true, title: "Simulated with the real 100 votes per item", objectName: "router chart" });
    const n = D.numbers;
    const bul = (t, last = false) => ({ text: t, options: { bullet: true, breakLine: !last, paraSpaceAfter: 3 } });
    s.addText([
      { text: "Router", options: { bold: true, breakLine: true, paraSpaceAfter: 4 } },
      bul(`${n["rt.auto.L3"].replace(/\.\d%/, "%")} of items are labelled automatically, with no human needed`),
      bul(`Same accuracy as 5 annotators on every item, using only ${n["rt.cost.L3"]} per item on average`),
      { text: "Conclusions", options: { bold: true, breakLine: true, paraSpaceBefore: 12, paraSpaceAfter: 3 } },
      bul(`Answers < confidences < hidden states, for the split (JSD ${fmt(D.jsd.L1)} → ${fmt(D.jsd.L2)} → ${fmt(D.jsd.L3)}) and for per-item IAA (${D.ia.sources.find((x) => x.key === "L1").spearman.toFixed(2)} → ${D.ia.sources.find((x) => x.key === "L2").spearman.toFixed(2)} → ${D.ia.sources.find((x) => x.key === "L3").spearman.toFixed(2)})`),
      bul("The hidden state still beats label confidences with the same number of inputs (15), by a quarter of the full gain"),
      bul("Frozen LLMs + linear reader beat fine-tuned RoBERTa, mainly on the most contested items"),
      { text: "Limitations", options: { bold: true, breakLine: true, paraSpaceBefore: 12, paraSpaceAfter: 3 } },
      bul("One dataset (ChaosNLI-MNLI) and one prompt"),
      bul("Hidden states need open-weight models; closed API models such as GPT-4 can only be read at L1 or L2"),
      bul("The reader must be trained on items that already have many human votes (about 1,000 here)"),
      bul("The gains are small", true),
    ], { x: 7.3, y: 1.1, w: 5.5, h: 5.75, fontSize: 13, color: C.text1, isTextBox: true, margin: 0, valign: "top", objectName: "conclusions" });
    s.addNotes(notesOf([
      "11. Router and conclusions (Karthikeya, 70 s)",
      "Same item, L3 reader: p-hat = (0.801, 0.146, 0.053).",
      "1 Score = the probability ranked above each label, so E 0, N 0.801, C 0.947.",
      "2 Threshold q-hat = 0.558, the 90% point on calibration items.",
      "3 The set keeps scores of at most 0.558, so it is {E} and the item is auto-labelled. The humans also chose E.",
      "4 Routing: 2 labels go to 3 annotators, 3 labels go to 10.",
      "Guarantee: the majority label is in the set at least 90% of the time. We measured 90.5%.",
      "Chart: 57% of items need no human, and 1.29 annotators per item gives the same error as 5 per item.",
      "Conclusions: answers < confidences < hidden states. With the same 15 inputs the hidden state still beats the label confidences, by a quarter of the full gain. We beat fine-tuned RoBERTa, mainly on contested items.",
      "Limitations: one dataset and one prompt; hidden states need open models; the reader needs about 1,000 items with many votes; the gains are small.",
    ]));
  }

  // ================================================================== 12 thank you
  {
    const s = pres.addSlide({ masterName: "TITLE" });
    s.addText("Thank you", { placeholder: "title" });
    s.addText([
      { text: "Selected references", options: { bold: true, breakLine: true, paraSpaceAfter: 3 } },
      { text: "Nie, Zhou, Bansal. What can we learn from collective human opinions on NLI data? EMNLP 2020.", options: { breakLine: true } },
      { text: "Zhou, Nie, Bansal. Distributed NLI. Findings of ACL 2022.  ·  Meissner et al. Embracing ambiguity. ACL 2021.", options: { breakLine: true } },
      { text: "Ni et al. Can reasoning help LLMs capture human annotator disagreement? arXiv:2506.19467, 2025.", options: { breakLine: true } },
      { text: "Lyu, Do, Pergola. Human-Residual Steering. arXiv:2610.37868, 2026.  ·  Romano, Sesia, Candès. NeurIPS 2020.", options: { breakLine: true } },
      { text: "Hewitt & Liang. Designing and interpreting probes with control tasks. EMNLP 2019." },
    ], { x: 1.6, y: 4.0, w: W - 3.2, h: 2.0, fontSize: 13, color: C.text2, align: "left", isTextBox: true, objectName: "references" });
    s.addNotes(notesOf([
      "12. Thank you (Karthikeya, 10 s)",
      "\"Thank you. We are happy to take questions.\"",
      "Quick answers:",
      "How is IAA related? Predicted split p-hat gives predicted IAA = sum of p-hat squared, the chance that two annotators agree.",
      "Concatenation? The five models' vectors written end to end: 15 numbers, or 320 at L3.",
      "How is it solved? Minimise cross-entropy + lambda ||W||^2 by gradient steps, starting from W = 0 (optimiser: L-BFGS, 1989).",
      "L2 vs L3? L2 = renormalised scores of the 3 whole label words (2-5 tokens each); only the first token is a projection of h. L3 is the whole vector h at the answer position.",
      "Standardise? (x - mean) / sd over the training items, so every feature has the same scale.",
      "Methods old? A simple reader on purpose: the reader stays fixed, so any gain comes from the LLM information.",
      "Where are the formulas from? Kappa: Fleiss 1971. JSD: Lin 1991. Reader: textbook logistic regression. Router: Romano et al. 2020. Â: derived from Fleiss's P_i.",
    ]));
  }

  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
