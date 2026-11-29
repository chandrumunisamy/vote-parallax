"""README figures from the registry (static SVG, light and dark): the headline ladder and the gain split.

    python -m ladder.experiments.figures      -> docs/figures/headline_jsd.svg, docs/figures/gain_split.svg

Every bar is the mean of the repeat-averaged per-item JSD of one registered run; whiskers are 95% premise-
cluster bootstrap intervals of that mean (``ladder.stats``). Colours: the reference palette of the dataviz
method (slot 1 blue, slot 2 orange; baselines in the muted neutral), validated for both modes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ladder import data, metrics, paths, registry, stats
from ladder.experiments.compare import latest, per_item_jsd, per_item_split

STYLE = """<style>
  .bg{fill:#fcfcfb} .ink{fill:#0b0b0b} .ink2{fill:#52514e} .mut{fill:#898781}
  .grid{stroke:#e1e0d9;stroke-width:1} .axis{stroke:#c3c2b7;stroke-width:1} .wh{stroke:#0b0b0b;stroke-width:1.5}
  .s1{fill:#2a78d6} .s2{fill:#eb6834} .base{fill:#898781} .ring{stroke:#fcfcfb;stroke-width:2}
  text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
  @media (prefers-color-scheme: dark){
    .bg{fill:#1a1a19} .ink{fill:#f0efec} .ink2{fill:#c3c2b7} .grid{stroke:#2c2c2a} .axis{stroke:#383835}
    .wh{stroke:#f0efec} .s1{fill:#3987e5} .s2{fill:#d95926} .ring{stroke:#1a1a19}
  }
</style>"""


def _bar(x0: float, y: float, w: float, h: float, cls: str, round_end: bool = True) -> str:
    """Horizontal bar anchored at x0; only the data end (right) is rounded, radius 4."""
    if w <= 0:
        return ""
    r = min(4.0, w, h / 2) if round_end else 0.0
    return (f'<path class="{cls}" d="M{x0:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"/>')


def _mean_ci(row: dict[str, Any], labels: pd.DataFrame, cfg: dict[str, Any]) -> tuple[float, float, float]:
    s = per_item_jsd(row, labels)
    prem = labels.set_index("uid").loc[s.index, "premise_id"].astype(str).to_numpy()
    boots = stats.cluster_bootstrap_means(s.to_numpy(), prem, cfg["n_boot"], cfg["seed"])
    return float(s.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def headline(rows: list[dict[str, Any]], labels: pd.DataFrame, cfg: dict[str, Any]) -> str:
    enc = latest(rows, "E5", "enc_finetune")          # the stronger recipe (lr 1e-5; see results_dev.md §4b)
    spec = [("Constant prior (training-fold mean)", latest(rows, "X6", "const"), "base"),
            ("RoBERTa-large-MNLI fine-tuned on the votes", enc, "base"),
            ("Mean LLM confidence, temperature-scaled", latest(rows, "X6", "temp_A"), "base"),
            ("L1  written answers", latest(rows, "E1", "R1_A"), "s1"),
            ("L2  label confidences", latest(rows, "E1", "R2_A"), "s1"),
            ("L3  hidden state (64 PCA components per model)", latest(rows, "E1", "R4_A"), "s1")]
    spec = [s for s in spec if s[1] is not None]
    W, left, right, top, rh = 760, 300, 690, 78, 34
    H = top + rh * len(spec) + 46
    xmax = 0.14

    def X(v: float) -> float:
        return left + (right - left) * v / xmax

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="Mean Jensen-Shannon divergence per reading">', STYLE,
           f'<rect class="bg" width="{W}" height="{H}"/>',
           '<text class="ink" x="16" y="26" font-size="16" font-weight="600">Predicting how 100 annotators split: '
           'mean JSD (bits, lower is better)</text>',
           '<text class="ink2" x="16" y="46" font-size="12.5">1,275 ChaosNLI-MNLI development items, 5-fold premise-'
           'grouped cross-fitting x 3; whiskers: 95% premise-bootstrap interval</text>']
    lx = left
    for cls, text in (("base", "baseline"), ("s1", "five frozen LLMs + the same linear reader")):
        out += [f'<rect class="{cls}" x="{lx}" y="56" width="12" height="12" rx="2"/>',
                f'<text class="ink2" x="{lx + 18}" y="66" font-size="12">{text}</text>']
        lx += 18 + 7.2 * len(text) + 22
    for t in np.arange(0, xmax + 1e-9, 0.02):
        out += [f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" y2="{top + rh * len(spec)}"/>',
                f'<text class="mut" x="{X(t):.1f}" y="{top + rh * len(spec) + 18}" font-size="11.5" '
                f'text-anchor="middle">{t:.2f}</text>']
    out.append(f'<line class="axis" x1="{left}" x2="{left}" y1="{top - 6}" y2="{top + rh * len(spec)}"/>')
    for i, (text, row, cls) in enumerate(spec):
        m, lo, hi = _mean_ci(row, labels, cfg)
        y = top + i * rh + 8
        out += [f'<text class="ink" x="{left - 10}" y="{y + 12}" font-size="13" text-anchor="end">{text}</text>',
                _bar(left, y, X(m) - left, 16, cls),
                f'<line class="wh" x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y + 8}" y2="{y + 8}"/>',
                f'<line class="wh" x1="{X(lo):.1f}" x2="{X(lo):.1f}" y1="{y + 3}" y2="{y + 13}"/>',
                f'<line class="wh" x1="{X(hi):.1f}" x2="{X(hi):.1f}" y1="{y + 3}" y2="{y + 13}"/>',
                f'<text class="ink2" x="{X(hi) + 6:.1f}" y="{y + 12}" font-size="12">{m:.4f}</text>']
    out.append(f'<text class="mut" x="{(left + right) / 2}" y="{H - 8}" font-size="11.5" text-anchor="middle">'
               'Jensen-Shannon divergence to the human vote split (bits)</text>')
    out.append("</svg>")
    return "\n".join(out)


def gain_split(rows: list[dict[str, Any]], labels: pd.DataFrame) -> str:
    """Stacked bars: each ladder gain split exactly into plurality-share and minority-split parts."""
    pairs = [("L1 answers → L2 confidences", ("E1", "R1_A"), ("E1", "R2_A")),
             ("L2 confidences → L3 hidden state", ("E1", "R2_A"), ("E1", "R4_A")),
             ("L2, two prompts → L3, one prompt", ("E2", "R2_AC"), ("E1", "R4_A")),
             ("Fine-tuned RoBERTa → L3", ("E5", "enc_finetune"), ("E1", "R4_A"))]
    lab = labels.set_index("uid")
    _, unique = metrics.plurality_labels(lab[data.LABEL_COLS].to_numpy())
    keep = lab.index[unique]
    vals = []
    for text, a, b in pairs:
        r1, r2 = latest(rows, *a), latest(rows, *b)
        if r1 is None or r2 is None:
            continue
        sh1, sp1 = per_item_split(r1, labels)
        sh2, sp2 = per_item_split(r2, labels)
        c = keep.intersection(sh1.index).intersection(sh2.index)
        vals.append((text, float((sh1[c] - sh2[c]).mean()), float((sp1[c] - sp2[c]).mean())))
    W, left, right, top, rh = 800, 260, 640, 80, 36
    H = top + rh * len(vals) + 46
    xmax = 0.0105

    def X(v: float) -> float:
        return left + (right - left) * v / xmax

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           'aria-label="Where each gain comes from">', STYLE, f'<rect class="bg" width="{W}" height="{H}"/>',
           '<text class="ink" x="16" y="26" font-size="16" font-weight="600">Where each gain comes from: '
           'JSD reduction split exactly into two parts</text>',
           f'<text class="ink2" x="16" y="46" font-size="12.5">{len(keep):,} items with a unique human plurality; '
           'JSD = share part + split part (chain rule of KL)</text>']
    lx = left
    for cls, text in (("s1", "share of the top label"), ("s2", "split between the two minority labels")):
        out += [f'<rect class="{cls}" x="{lx}" y="57" width="12" height="12" rx="2"/>',
                f'<text class="ink2" x="{lx + 18}" y="67" font-size="12">{text}</text>']
        lx += 18 + 7.0 * len(text) + 22
    for t in np.arange(0, xmax + 1e-9, 0.002):
        out += [f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" y2="{top + rh * len(vals)}"/>',
                f'<text class="mut" x="{X(t):.1f}" y="{top + rh * len(vals) + 18}" font-size="11.5" '
                f'text-anchor="middle">{t:.3f}</text>']
    out.append(f'<line class="axis" x1="{left}" x2="{left}" y1="{top - 6}" y2="{top + rh * len(vals)}"/>')
    for i, (text, sh, sp) in enumerate(vals):
        y = top + i * rh + 9
        w1, w2 = X(max(sh, 0)) - left, X(max(sp, 0)) - left
        out += [f'<text class="ink" x="{left - 10}" y="{y + 12}" font-size="13" text-anchor="end">{text}</text>',
                _bar(left, y, w1, 16, "s1", round_end=False),
                _bar(left + w1 + 2, y, max(w2 - 2, 0), 16, "s2"),
                f'<text class="ink2" x="{left + w1 + w2 + 8:.1f}" y="{y + 12}" font-size="12">'
                f'{sh + sp:.4f}  ({sp / (sh + sp):.0%} split)</text>']
    out.append(f'<text class="mut" x="{(left + right) / 2}" y="{H - 8}" font-size="11.5" text-anchor="middle">'
               'reduction in mean JSD (bits)</text>')
    out.append("</svg>")
    return "\n".join(out)


def width_control(rows: list[dict[str, Any]], labels: pd.DataFrame, cfg: dict[str, Any]) -> str:
    """X10: gain of L3 over L2 (same protocol) against the number of PCA components per model."""
    from ladder.experiments.compare import compare
    base = latest(rows, "X10", "R2_A_inner")
    ks = [3, 16, 64]
    series = [("s1", "PCA scores as is", ""), ("s2", "PCA scores whitened", "_w")]
    pts: dict[str, list[tuple[int, float, float, float]]] = {}
    for cls, _, suf in series:
        for k in ks:
            r = latest(rows, "X10", f"R4_A_k{k}{suf}")
            if base is None or r is None:
                continue
            res = compare(base, r, labels, cfg)
            pts.setdefault(cls, []).append((k, res["delta"], res["ci95"][0], res["ci95"][1]))
    W, H, left, right, top, bottom = 760, 330, 90, 600, 84, 270
    ymin, ymax = -0.001, 0.009

    def X(i: int) -> float:
        return left + (right - left) * (i + 0.5) / len(ks)

    def Y(v: float) -> float:
        return bottom - (bottom - top) * (v - ymin) / (ymax - ymin)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           'aria-label="Gain of L3 over L2 by input width">', STYLE, f'<rect class="bg" width="{W}" height="{H}"/>',
           '<text class="ink" x="16" y="26" font-size="16" font-weight="600">Control X10: is the L2 → L3 gain only '
           'extra width?</text>',
           '<text class="ink2" x="16" y="46" font-size="12.5">JSD(L2) - JSD(L3), bits; L2 has 15 inputs. Above 0 = '
           'L3 better; whiskers: 95% premise-bootstrap interval</text>']
    lx = left
    for cls, text, _ in series:
        out += [f'<circle class="{cls}" cx="{lx + 6}" cy="63" r="5"/>',
                f'<text class="ink2" x="{lx + 18}" y="67" font-size="12">{text}</text>']
        lx += 18 + 7.0 * len(text) + 24
    for t in np.arange(0.0, ymax + 1e-9, 0.002):
        out += [f'<line class="grid" x1="{left}" x2="{right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>',
                f'<text class="mut" x="{left - 8}" y="{Y(t) + 4:.1f}" font-size="11.5" text-anchor="end">{t:.3f}</text>']
    out.append(f'<line class="axis" x1="{left}" x2="{right}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    for i, k in enumerate(ks):
        out.append(f'<text class="mut" x="{X(i):.1f}" y="{bottom + 22}" font-size="12" text-anchor="middle">'
                   f'k = {k} per model ({5 * k} inputs)</text>')
    for j, (cls, text, _) in enumerate(series):
        off = -12 if j == 0 else 12
        for k, d, lo, hi in pts.get(cls, []):
            x = X(ks.index(k)) + off
            out += [f'<line class="wh" x1="{x:.1f}" x2="{x:.1f}" y1="{Y(lo):.1f}" y2="{Y(hi):.1f}"/>',
                    f'<circle class="{cls} ring" cx="{x:.1f}" cy="{Y(d):.1f}" r="5"/>',
                    f'<text class="ink2" x="{x + (8 if j else -8):.1f}" y="{Y(d) + 4:.1f}" font-size="11.5" '
                    f'text-anchor="{"start" if j else "end"}">{d:+.4f}</text>']
    out.append(f'<text class="mut" x="{(left + right) / 2}" y="{H - 12}" font-size="11.5" text-anchor="middle">'
               'hidden-state components kept per model</text>')
    out.append("</svg>")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=paths.docs_dir() / "figures")
    args = ap.parse_args(argv)
    cfg = paths.base_config()["stats"]
    labels = data.load_dev_labels()
    rows = registry.read()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "headline_jsd.svg").write_text(headline(rows, labels, cfg), "utf-8", newline="\n")
    (args.out_dir / "gain_split.svg").write_text(gain_split(rows, labels), "utf-8", newline="\n")
    (args.out_dir / "width_control.svg").write_text(width_control(rows, labels, cfg), "utf-8", newline="\n")
    print(f"wrote {args.out_dir}/headline_jsd.svg, gain_split.svg and width_control.svg")


if __name__ == "__main__":
    main()
