"""Small SVG line and scatter charts for report figures (no plotting library in the pinned environment).

One function, ``chart``, draws axes with ticks, any number of series (line, markers or both), optional
reference lines and a legend, and returns the SVG text. Colours are the Okabe-Ito palette, which stays
readable in greyscale print and for colour-blind readers.
"""
from __future__ import annotations

from html import escape
from typing import Any, Sequence

PALETTE = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "purple": "#CC79A7",
           "orange": "#E69F00", "sky": "#56B4E9", "black": "#000000", "grey": "#888888"}


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:.0f}"


def chart(series: Sequence[dict[str, Any]], *, xlabel: str, ylabel: str, xlim: tuple[float, float],
          ylim: tuple[float, float], xticks: Sequence[float], yticks: Sequence[float], title: str = "",
          width: int = 560, height: int = 380, legend: str = "upper right",
          tick_format: Any = _fmt) -> str:
    """SVG text of one chart.

    Each series is a dict with ``x``, ``y`` (sequences), ``label`` and optionally ``color`` (a name in
    PALETTE or a hex string), ``dash`` (SVG dash pattern), ``line`` (default True), ``marker``
    (``"circle"``, ``"square"``, ``"triangle"`` or None) and ``labels`` (text next to each point).
    A series whose label is empty is drawn but left out of the legend.
    """
    left, right, top, bottom = 64, 16, 34 if title else 14, 48
    pw, ph = width - left - right, height - top - bottom
    x0, x1 = xlim
    y0, y1 = ylim

    def sx(v: float) -> float:
        return left + (v - x0) / (x1 - x0) * pw

    def sy(v: float) -> float:
        return top + ph - (v - y0) / (y1 - y0) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
           f'height="{height}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    if title:
        out.append(f'<text x="{left}" y="20" font-size="13" font-weight="bold">{escape(title)}</text>')
    for t in yticks:
        y = sy(t)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{tick_format(t)}</text>')
    for t in xticks:
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}" stroke="#f0f0f0"/>')
        out.append(f'<text x="{x:.1f}" y="{top + ph + 16}" text-anchor="middle">{tick_format(t)}</text>')
    out.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#333333"/>')
    out.append(f'<text x="{left + pw / 2:.1f}" y="{height - 10}" text-anchor="middle">{escape(xlabel)}</text>')
    out.append(f'<text transform="translate(16,{top + ph / 2:.1f}) rotate(-90)" text-anchor="middle">'
               f'{escape(ylabel)}</text>')
    out.append(f'<clipPath id="plot"><rect x="{left}" y="{top}" width="{pw}" height="{ph}"/></clipPath>')
    legend_rows = []
    for s in series:
        color = PALETTE.get(s.get("color", "black"), s.get("color", "#000000"))
        pts = [(sx(a), sy(b)) for a, b in zip(s["x"], s["y"])]
        if s.get("line", True) and len(pts) > 1:
            d = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
            dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
            out.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="1.8"{dash} '
                       f'clip-path="url(#plot)"/>')
        marker = s.get("marker", "circle")
        for a, b in pts:
            out.append(_marker(marker, a, b, color))
        for (a, b), text in zip(pts, s.get("labels", [])):
            if text:
                out.append(f'<text x="{a + 6:.1f}" y="{b - 6:.1f}" font-size="10" fill="{color}">{escape(text)}</text>')
        if s.get("label"):
            legend_rows.append((s["label"], color, s.get("dash"), marker, s.get("line", True)))
    if legend_rows:
        out += _legend(legend_rows, legend, left, top, pw, ph)
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _marker(kind: str | None, x: float, y: float, color: str) -> str:
    if kind == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}"/>'
    if kind == "square":
        return f'<rect x="{x - 3.2:.1f}" y="{y - 3.2:.1f}" width="6.4" height="6.4" fill="{color}"/>'
    if kind == "triangle":
        return f'<path d="M{x:.1f},{y - 4:.1f} L{x + 4:.1f},{y + 3:.1f} L{x - 4:.1f},{y + 3:.1f} Z" fill="{color}"/>'
    if kind == "open":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#ffffff" stroke="{color}" stroke-width="1.5"/>'
    return ""


def _legend(rows: list[tuple[str, str, str | None, str | None, bool]], where: str, left: float, top: float,
            pw: float, ph: float) -> list[str]:
    line_h, box_w = 17, max(len(r[0]) for r in rows) * 6.4 + 40
    box_h = line_h * len(rows) + 8
    bx = left + pw - box_w - 8 if "right" in where else left + 8
    by = top + 8 if "upper" in where else top + ph - box_h - 8
    out = [f'<rect x="{bx:.1f}" y="{by:.1f}" width="{box_w:.1f}" height="{box_h}" fill="#ffffff" '
           f'fill-opacity="0.92" stroke="#bbbbbb"/>']
    for i, (label, color, dash, marker, line) in enumerate(rows):
        y = by + 12 + i * line_h
        if line:
            d = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<line x1="{bx + 6:.1f}" y1="{y:.1f}" x2="{bx + 26:.1f}" y2="{y:.1f}" stroke="{color}" '
                       f'stroke-width="1.8"{d}/>')
        out.append(_marker(marker, bx + 16, y, color))
        out.append(f'<text x="{bx + 32:.1f}" y="{y + 4:.1f}">{escape(label)}</text>')
    return out
