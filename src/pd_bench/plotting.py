"""Chart generation: pure-Python SVG (zero deps) + optional Matplotlib PNG."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _nice_bounds(vals: List[float], pad_frac: float = 0.12) -> Tuple[float, float]:
    lo = min(vals)
    hi = max(vals)
    if lo == hi:
        delta = max(1.0, abs(lo) * 0.2)
        return max(0.0, lo - delta), hi + delta
    span = hi - lo
    return max(0.0, lo - span * pad_frac * 0.4), hi + span * pad_frac


def write_svg_curve(
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    series: Dict[str, List[Tuple[float, float]]],
    sla_lines: Optional[List[Tuple[str, float]]] = None,
    invalid_points: Optional[List[Tuple[float, float]]] = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 820, 460
    ml, mr, mt, mb = 78, 32, 54, 62
    pw, ph = w - ml - mr, h - mt - mb

    all_x: List[float] = []
    all_y: List[float] = []
    for pts in series.values():
        for x, y in pts:
            all_x.append(x)
            all_y.append(y)
    if sla_lines:
        for _, y in sla_lines:
            all_y.append(y)
    if invalid_points:
        for x, y in invalid_points:
            all_x.append(x)
            all_y.append(y)
    if not all_x or not all_y:
        all_x, all_y = [0.0, 1.0], [0.0, 1.0]

    x0, x1 = _nice_bounds(all_x, pad_frac=0.08)
    y0, y1 = _nice_bounds(all_y, pad_frac=0.14)
    y0 = 0.0 if y0 < (y1 - y0) * 0.25 else y0

    def sx(x: float) -> float:
        return ml + (x - x0) / max(1e-9, x1 - x0) * pw

    def sy(y: float) -> float:
        return mt + ph - (y - y0) / max(1e-9, y1 - y0) * ph

    colors = ["#2563eb", "#0f766e", "#d97706", "#7c3aed", "#dc2626"]
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="ui-sans-serif, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="30" text-anchor="middle" font-size="16" font-weight="600" fill="#111827">{html.escape(title)}</text>',
    ]

    # Grid & ticks
    for i in range(6):
        frac = i / 5.0
        yg = mt + ph - frac * ph
        yv = y0 + frac * (y1 - y0)
        lines.append(f'<line x1="{ml}" y1="{yg:.1f}" x2="{ml+pw}" y2="{yg:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{yg+4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{yv:.1f}</text>')

        xg = ml + frac * pw
        xv = x0 + frac * (x1 - x0)
        lines.append(f'<line x1="{xg:.1f}" y1="{mt}" x2="{xg:.1f}" y2="{mt+ph}" stroke="#f3f4f6" stroke-width="1"/>')
        lines.append(f'<text x="{xg:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#4b5563">{xv:.2f}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(f'<text x="{ml+pw/2:.1f}" y="{h-16}" text-anchor="middle" font-size="12" fill="#111827">{html.escape(x_label)}</text>')
    lines.append(
        f'<text transform="rotate(-90)" x="{-(mt+ph/2):.1f}" y="20" text-anchor="middle" font-size="12" fill="#111827">{html.escape(y_label)}</text>'
    )

    # SLA threshold lines
    if sla_lines:
        for lbl, yv in sla_lines:
            yy = sy(yv)
            lines.append(
                f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" '
                'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="6,4"/>'
            )
            lines.append(
                f'<text x="{ml+pw-6}" y="{yy-6:.1f}" text-anchor="end" font-size="11" fill="#dc2626">{html.escape(lbl)}</text>'
            )

    # Data series + legend
    leg_x = ml + 10
    leg_y = mt + 16
    for idx, (label, pts) in enumerate(series.items()):
        if not pts:
            continue
        pts_sorted = sorted(pts, key=lambda t: t[0])
        col = colors[idx % len(colors)]
        path_d = " ".join(
            f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}"
            for j, (x, y) in enumerate(pts_sorted)
        )
        lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for x, y in pts_sorted:
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        lines.append(f'<rect x="{leg_x}" y="{leg_y-9}" width="12" height="4" fill="{col}"/>')
        lines.append(f'<text x="{leg_x+18}" y="{leg_y-4}" font-size="11" fill="#1f2937">{html.escape(label)}</text>')
        leg_x += 120

    # Invalid markers
    if invalid_points:
        for x, y in invalid_points:
            cx, cy = sx(x), sy(y)
            lines.append(f'<line x1="{cx-5:.1f}" y1="{cy-5:.1f}" x2="{cx+5:.1f}" y2="{cy+5:.1f}" stroke="#9ca3af" stroke-width="2"/>')
            lines.append(f'<line x1="{cx-5:.1f}" y1="{cy+5:.1f}" x2="{cx+5:.1f}" y2="{cy-5:.1f}" stroke="#9ca3af" stroke-width="2"/>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_curve_plots(
    out_dir: Path,
    stem: str,
    title: str,
    x_label: str,
    y_label: str,
    series: Dict[str, List[Tuple[float, float]]],
    sla_lines: Optional[List[Tuple[str, float]]] = None,
    invalid_points: Optional[List[Tuple[float, float]]] = None,
) -> List[Path]:
    """Always writes zero-dependency SVG; also writes PNG if matplotlib is installed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = [
        write_svg_curve(
            out_dir / f"{stem}.svg",
            title=title,
            x_label=x_label,
            y_label=y_label,
            series=series,
            sla_lines=sla_lines,
            invalid_points=invalid_points,
        )
    ]
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore

        fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=140)
        for label, pts in series.items():
            if not pts:
                continue
            pts_sorted = sorted(pts, key=lambda t: t[0])
            ax.plot(
                [p[0] for p in pts_sorted],
                [p[1] for p in pts_sorted],
                marker="o",
                linewidth=2.0,
                label=label,
            )
        if sla_lines:
            for lbl, yv in sla_lines:
                ax.axhline(yv, color="#dc2626", linestyle="--", linewidth=1.4, label=lbl)
        if invalid_points:
            ax.scatter(
                [p[0] for p in invalid_points],
                [p[1] for p in invalid_points],
                marker="x",
                color="#6b7280",
                s=55,
                label="invalid",
            )
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        png_path = out_dir / f"{stem}.png"
        fig.savefig(png_path)
        plt.close(fig)
        written.append(png_path)
    except Exception:
        pass
    return written
