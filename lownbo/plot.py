"""Pure-stdlib SVG visualization for low-N active-learning campaigns and block ablation."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def render_campaign_svg(
    bo_best: list[float],
    rand_best: list[float],
    ablation: list[dict[str, Any]],
) -> str:
    """Render a dual-panel SVG: (A) active-learning trajectory vs random; (B) block LOO-R^2 ablation."""
    w, h = 820, 340
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11.5">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<text x="22" y="26" font-size="14.5" font-weight="bold" fill="#1f2937">lownbo: Low-N Active Learning &amp; Zero-Variance Feature Gate</text>',
    ]

    # --- Panel A: best-so-far over rounds (x: 58..395, y: 64..276)
    lx0, lx1, ly0, ly1 = 58.0, 395.0, 64.0, 276.0
    n_r = len(bo_best)
    ymin = min(min(bo_best), min(rand_best)) * 0.92
    ymax = max(max(bo_best), max(rand_best)) * 1.08

    def sx_a(r_idx: int) -> float:
        return lx0 + r_idx / max(1, n_r - 1) * (lx1 - lx0)

    def sy_a(val: float) -> float:
        return ly1 - (val - ymin) / max(1e-9, ymax - ymin) * (ly1 - ly0)

    parts.append(f'<text x="{lx0:.1f}" y="50" font-size="12" font-weight="bold" fill="#374151">A. Multi-round variant search (batch = 4/round)</text>')
    # Shade Round 0 (N < 5 space-filling guard)
    sx1 = sx_a(1)
    parts.append(f'<rect x="{lx0:.1f}" y="{ly0:.1f}" width="{sx1 - lx0:.1f}" height="{ly1 - ly0:.1f}" fill="#fef3c7" opacity="0.7"/>')
    parts.append(f'<text x="{(lx0 + sx1) / 2:.1f}" y="{ly0 + 14:.1f}" text-anchor="middle" font-size="9.5" fill="#92400e">N&lt;5 guard</text>')

    parts.append(f'<line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#374151" stroke-width="1.2"/>')
    parts.append(f'<line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" stroke="#374151" stroke-width="1.2"/>')
    for i in range(n_r):
        xx = sx_a(i)
        parts.append(f'<text x="{xx:.1f}" y="{ly1 + 16:.1f}" text-anchor="middle" fill="#6b7280">R{i}</text>')
    for frac in (0.0, 0.5, 1.0):
        vv = ymin + (ymax - ymin) * frac
        parts.append(f'<line x1="{lx0:.1f}" y1="{sy_a(vv):.1f}" x2="{lx1:.1f}" y2="{sy_a(vv):.1f}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{lx0 - 6:.1f}" y="{sy_a(vv) + 4:.1f}" text-anchor="end" fill="#6b7280">{vv:.1f}</text>')
    parts.append(f'<text x="{(lx0 + lx1) / 2:.1f}" y="{ly1 + 34:.1f}" text-anchor="middle" fill="#374151">Screening round</text>')
    parts.append(f'<text x="18" y="{(ly0 + ly1) / 2:.1f}" text-anchor="middle" fill="#374151" transform="rotate(-90 18 {(ly0 + ly1) / 2:.1f})">Best measured fitness</text>')

    pts_rand = " ".join(f"{sx_a(i):.1f},{sy_a(v):.1f}" for i, v in enumerate(rand_best))
    pts_bo = " ".join(f"{sx_a(i):.1f},{sy_a(v):.1f}" for i, v in enumerate(bo_best))
    parts.append(f'<polyline fill="none" stroke="#9ca3af" stroke-width="2.0" stroke-dasharray="5,3" points="{pts_rand}"/>')
    parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.6" points="{pts_bo}"/>')
    for i, v in enumerate(bo_best):
        parts.append(f'<circle cx="{sx_a(i):.1f}" cy="{sy_a(v):.1f}" r="4" fill="#0f766e" stroke="#ffffff" stroke-width="1.2"/>')

    parts.append(f'<line x1="{lx1 - 135:.1f}" y1="{ly1 - 34:.1f}" x2="{lx1 - 115:.1f}" y2="{ly1 - 34:.1f}" stroke="#0f766e" stroke-width="2.6"/>')
    parts.append(f'<text x="{lx1 - 110:.1f}" y="{ly1 - 30:.1f}" font-size="10.5" fill="#1f2937">GP + EI (low-N guarded)</text>')
    parts.append(f'<line x1="{lx1 - 135:.1f}" y1="{ly1 - 17:.1f}" x2="{lx1 - 115:.1f}" y2="{ly1 - 17:.1f}" stroke="#9ca3af" stroke-width="2.0" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{lx1 - 110:.1f}" y="{ly1 - 13:.1f}" font-size="10.5" fill="#4b5563">Random batch</text>')

    # --- Panel B: Block LOO-R^2 ablation & zero-variance gate (x: 465..794, y: 64..276)
    rx0, rx1, ry0, ry1 = 465.0, 794.0, 64.0, 276.0
    parts.append(f'<text x="{rx0:.1f}" y="50" font-size="12" font-weight="bold" fill="#374151">B. Feature-block LOO-R² ablation</text>')
    by = ry0 + 18.0
    zero_x = rx0 + 128.0
    max_w = 175.0
    parts.append(f'<line x1="{zero_x:.1f}" y1="{ry0 + 6:.1f}" x2="{zero_x:.1f}" y2="{ry0 + 148:.1f}" stroke="#6b7280" stroke-width="1.1"/>')
    for row in ablation:
        lbl = row["block"]
        parts.append(f'<text x="{zero_x - 8:.1f}" y="{by + 14:.1f}" text-anchor="end" font-size="11" fill="#374151">{lbl}</text>')
        if row.get("constant_block"):
            parts.append(f'<rect x="{zero_x + 4:.1f}" y="{by:.1f}" width="168" height="20" rx="3" fill="#fee2e2" stroke="#fca5a5"/>')
            parts.append(f'<text x="{zero_x + 10:.1f}" y="{by + 14:.1f}" font-size="10.5" font-weight="bold" fill="#b91c1c">STRIPPED (zero variance)</text>')
        else:
            r2 = float(row.get("loo_r2") or 0.0)
            bw = max(4.0, min(1.0, max(0.0, r2)) * max_w)
            col = "#0f766e" if r2 > 0.5 else ("#d97706" if r2 > 0.0 else "#dc2626")
            parts.append(f'<rect x="{zero_x:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" rx="3" fill="{col}" opacity="0.85"/>')
            parts.append(f'<text x="{zero_x + bw + 6:.1f}" y="{by + 14:.1f}" font-size="11" font-weight="bold" fill="#111827">{r2:.2f}</text>')
        by += 36.0

    # Summary box
    parts.append(f'<rect x="{rx0:.1f}" y="220" width="{rx1 - rx0:.1f}" height="56" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{rx0 + 10:.1f}" y="239" font-size="10.5" font-weight="bold" fill="#1f2937">Why zero-variance stripping matters:</text>')
    parts.append(f'<text x="{rx0 + 10:.1f}" y="256" font-size="10" fill="#475569">Constant ligand/cofactor embeddings carry zero variant-ranking</text>')
    parts.append(f'<text x="{rx0 + 10:.1f}" y="269" font-size="10" fill="#475569">signal on a single reaction and inflate feature dimensionality.</text>')

    parts.append('<text x="22" y="328" font-size="10.5" fill="#6b7280">Generated offline by lownbo · scikit-learn GP + space-filling Low-N fallback</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def write_campaign_svg(out_path: str | Path, bo_best: list[float], rand_best: list[float], ablation: list[dict[str, Any]]) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_campaign_svg(bo_best, rand_best, ablation), encoding="utf-8")
    return p
