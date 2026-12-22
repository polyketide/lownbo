#!/usr/bin/env python3
"""Build the 4-Tab Low-N Protein Engineering Bayesian Optimization Workbench (Pyodide WASM + Mode B HTML)."""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


_VIZ_PY = r'''"""Pure-Python + NumPy/SciPy/scikit-learn visualization and workbench glue for lownbo."""
from __future__ import annotations

import csv
import html
import io
import json
import math
import warnings
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from lownbo.core import (
    apply_mutations,
    calibration,
    feature_quality,
    recombine_winners,
    regional_triage,
    suggest_batch,
    suggest_multiobjective,
)


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _str_width_px(text: str, font_size: float = 11.0) -> float:
    """Accurate CJK SVG text width estimator: 10.5 px non-ASCII / 6.5 px ASCII at 11 px."""
    scale = font_size / 11.0
    return sum((10.5 if ord(ch) > 127 else 6.5) for ch in str(text)) * scale


def _tr(lang: str, en: str, ja: str) -> str:
    return ja if lang == "ja" else en


def _parse_num(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in ("na", "nan", "null", "none", "n.d.", "nd"):
        return None
    try:
        f = float(s)
        return None if math.isnan(f) else f
    except ValueError:
        return None


def _parse_campaign_input(raw_text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]] | None]:
    txt = raw_text.strip()
    if not txt:
        raise ValueError("empty input")
    if txt.startswith("{"):
        obj = json.loads(txt)
        return list(obj.get("observations") or []), list(obj.get("candidates") or []), obj.get("blocks")
    reader = csv.DictReader(io.StringIO(txt))
    if not reader.fieldnames:
        raise ValueError("CSV must contain a header row")
    cols = [c.strip() for c in reader.fieldnames if c is not None]
    id_col = next((c for c in cols if c.lower() in ("id", "variant", "name", "label")), cols[0])
    y_col = next((c for c in cols if c.lower() in ("y", "fitness", "activity", "target", "score")), None)
    split_col = next((c for c in cols if c.lower() in ("split", "role", "set")), None)
    skip = {id_col}
    if y_col:
        skip.add(y_col)
    if split_col:
        skip.add(split_col)
    feat_cols = [c for c in cols if c not in skip]
    if not feat_cols:
        raise ValueError("CSV must contain at least one numeric feature column")
    obs: list[dict[str, Any]] = []
    cands: list[dict[str, Any]] = []
    for idx, row in enumerate(reader):
        vid = str(row.get(id_col) or f"v{idx + 1}").strip()
        feats = [float(row[fc]) for fc in feat_cols]
        sp = str(row.get(split_col) or "").strip().lower() if split_col else ""
        yv = _parse_num(row.get(y_col)) if y_col else None
        if sp in ("cand", "candidate", "candidates", "test", "pool", "unmeasured") or yv is None:
            cands.append({"id": vid, "features": feats})
        else:
            obs.append({"id": vid, "features": feats, "y": yv})
    return obs, cands, None


def _auto_blocks(observations: list[dict[str, Any]], blocks: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if blocks:
        return blocks
    if not observations:
        return None
    n_dims = len(observations[0].get("features") or observations[0].get("x") or [])
    if n_dims == 0:
        return None
    arr = np.asarray([o.get("features") or o.get("x") for o in observations], dtype=float)
    is_const = arr.std(axis=0) <= 1e-12
    out: list[dict[str, Any]] = []
    start = 0
    while start < n_dims:
        flag = bool(is_const[start])
        end = start + 1
        while end < n_dims and bool(is_const[end]) == flag:
            end += 1
        lbl = f"const_block ({start}:{end})" if flag else f"active_block ({start}:{end})"
        out.append({"label": lbl, "start": start, "end": end})
        start = end
    if len(out) == 1 and not bool(is_const[0]) and 2 <= n_dims <= 8:
        out = [{"label": f"f{i}", "start": i, "end": i + 1} for i in range(n_dims)]
    return out


def _draw_legend_box(
    parts: list[str],
    x: float,
    y: float,
    items: list[tuple[str, str, str]],
    *,
    horizontal: bool = True,
) -> None:
    """Render legend box with accurate CJK + ASCII spacing (10.5 px / 6.5 px)."""
    if not items:
        return
    if horizontal:
        total_w = 12.0
        widths = []
        for shape, color, label in items:
            w = 16.0 + _str_width_px(label, 10.5) + 14.0
            widths.append(w)
            total_w += w
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{total_w:.1f}" height="24" rx="5" fill="#f8fafc" stroke="#cbd5e1"/>')
        cx = x + 10.0
        cy = y + 12.0
        for (shape, color, label), w in zip(items, widths):
            if shape == "line":
                parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + 12:.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="2.2" stroke-dasharray="4,2"/>')
            elif shape == "square":
                parts.append(f'<rect x="{cx + 1:.1f}" y="{cy - 4.5:.1f}" width="9" height="9" rx="2" fill="{color}"/>')
            else:
                parts.append(f'<circle cx="{cx + 5.5:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
            parts.append(f'<text x="{cx + 16:.1f}" y="{cy + 3.5:.1f}" font-size="10.5" fill="#1e293b">{_esc(label)}</text>')
            cx += w
    else:
        max_lw = max(_str_width_px(lbl, 10.5) for _, _, lbl in items)
        box_w = 26.0 + max_lw + 12.0
        box_h = 10.0 + len(items) * 18.0
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" rx="5" fill="#f8fafc" fill-opacity="0.92" stroke="#cbd5e1"/>')
        cy = y + 16.0
        for shape, color, label in items:
            if shape == "line":
                parts.append(f'<line x1="{x + 8:.1f}" y1="{cy - 3:.1f}" x2="{x + 20:.1f}" y2="{cy - 3:.1f}" stroke="{color}" stroke-width="2.2" stroke-dasharray="4,2"/>')
            elif shape == "square":
                parts.append(f'<rect x="{x + 9:.1f}" y="{cy - 7.5:.1f}" width="9" height="9" rx="2" fill="{color}"/>')
            else:
                parts.append(f'<circle cx="{x + 13.5:.1f}" cy="{cy - 3:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
            parts.append(f'<text x="{x + 25:.1f}" y="{cy + 0.5:.1f}" font-size="10.5" fill="#1e293b">{_esc(label)}</text>')
            cy += 18.0


def _render_ablation_svg(fq: dict[str, Any], lang: str = "en") -> str:
    rows: list[dict[str, Any]] = []
    if fq.get("assessable"):
        rows.append({
            "block": _tr(lang, "full_active", "全有効特徴量"),
            "loo_r2": fq.get("loo_r2"),
            "constant_block": False,
            "dims": fq.get("n_features", 0),
        })
        for b in (fq.get("block_ablation") or []):
            rows.append(b)
    elif fq.get("ok") is False and fq.get("constant_blocks"):
        for cb in fq["constant_blocks"]:
            rows.append({"block": cb, "constant_block": True, "dims": fq.get("n_constant_features", 0)})
    else:
        rows.append({
            "block": _tr(lang, "Low-N Guard (N < 5)", "少サンプル保護 (N < 5)"),
            "loo_r2": None,
            "constant_block": False,
            "low_n": True,
            "dims": 0,
        })

    max_lbl_px = max([115.0] + [_str_width_px(r.get("block", ""), 11.0) + 18.0 for r in rows])
    ml = max(126.0, min(210.0, max_lbl_px))
    mr, mt, mb = 52.0, 56.0, 48.0
    row_h = 36.0
    plot_w = 290.0
    w = int(round(ml + plot_w + mr))
    h = int(round(mt + max(2, len(rows)) * row_h + mb + 34))
    x0, x1 = ml, ml + plot_w
    y0 = mt
    y1 = mt + len(rows) * row_h

    # Map R^2 in [-0.5, 1.0] or [0, 1.0]
    r2_vals = [float(r["loo_r2"]) for r in rows if r.get("loo_r2") is not None]
    rmin = min(0.0, min(r2_vals)) if r2_vals else 0.0
    rmin = max(-1.0, math.floor(rmin * 4) / 4.0)
    rmax = 1.0

    def sx(val: float) -> float:
        vv = max(rmin, min(rmax, val))
        return x0 + (vv - rmin) / max(1e-9, rmax - rmin) * plot_w

    zx = sx(0.0)
    title = _tr(lang, "Feature-Block LOO-R² Ablation & Zero-Variance Gate", "特徴量ブロック LOO-R² アブレーション＆分散ゼロ除外ゲート")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="max-width:100%;height:auto" font-family="Helvetica,Arial,\'Hiragino Sans\',\'Noto Sans JP\',sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="34" y="28" font-size="13.5" font-weight="bold" fill="#0f172a">{_esc(title)}</text>',
    ]

    # Grid lines
    ticks = [rmin, 0.0, 0.5, 1.0] if rmin < 0.0 else [0.0, 0.25, 0.5, 0.75, 1.0]
    for tk in ticks:
        tx = sx(tk)
        col = "#475569" if abs(tk) < 1e-9 else "#e2e8f0"
        sw = "1.4" if abs(tk) < 1e-9 else "1"
        parts.append(f'<line x1="{tx:.1f}" y1="{y0:.1f}" x2="{tx:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="{sw}"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y1 + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#64748b">{tk:.2f}</text>')
    parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 34:.1f}" text-anchor="middle" font-size="11" fill="#334155">LOO-R²</text>')

    cy = y0 + 8.0
    for r in rows:
        lbl = str(r.get("block") or "")
        parts.append(f'<text x="{x0 - 10:.1f}" y="{cy + 14:.1f}" text-anchor="end" font-size="11" fill="#1e293b">{_esc(lbl)}</text>')
        if r.get("constant_block"):
            pill_txt = _tr(lang, "STRIPPED (zero variance)", "除外（分散ゼロ）")
            pw = min(plot_w - 8.0, _str_width_px(pill_txt, 10.5) + 18.0)
            tip = f"{lbl}: {pill_txt} ({r.get('dims', 0)} dims)"
            parts.append(f'<rect class="tip-target" data-tip="{_esc(tip)}" x="{zx + 4:.1f}" y="{cy:.1f}" width="{pw:.1f}" height="21" rx="4" fill="#fee2e2" stroke="#fca5a5"><title>{_esc(tip)}</title></rect>')
            parts.append(f'<text x="{zx + 12:.1f}" y="{cy + 14.5:.1f}" font-size="10.5" font-weight="bold" fill="#b91c1c" pointer-events="none">{_esc(pill_txt)}</text>')
        elif r.get("low_n"):
            pill_txt = _tr(lang, "Skipped (N < 5 space-filling)", "スキップ（N < 5 空間充填）")
            pw = min(plot_w - 8.0, _str_width_px(pill_txt, 10.5) + 18.0)
            parts.append(f'<rect x="{zx + 4:.1f}" y="{cy:.1f}" width="{pw:.1f}" height="21" rx="4" fill="#fef3c7" stroke="#fcd34d"/>')
            parts.append(f'<text x="{zx + 12:.1f}" y="{cy + 14.5:.1f}" font-size="10.5" font-weight="bold" fill="#92400e">{_esc(pill_txt)}</text>')
        else:
            r2 = float(r.get("loo_r2") or 0.0)
            bx0 = min(zx, sx(r2))
            bx1 = max(zx, sx(r2))
            bw = max(4.0, bx1 - bx0)
            col = "#0f766e" if r2 > 0.5 else ("#d97706" if r2 > 0.0 else "#dc2626")
            tip = f"{lbl}: LOO-R² = {r2:.3f} (dims={r.get('active_dims', r.get('dims', '?'))})"
            parts.append(f'<rect class="tip-target" data-tip="{_esc(tip)}" x="{bx0:.1f}" y="{cy:.1f}" width="{bw:.1f}" height="21" rx="3" fill="{col}" opacity="0.88"><title>{_esc(tip)}</title></rect>')
            tx_pos = (bx1 + 6.0) if r2 >= 0 else (bx0 - 6.0)
            anc = "start" if r2 >= 0 else "end"
            parts.append(f'<text x="{tx_pos:.1f}" y="{cy + 14.5:.1f}" text-anchor="{anc}" font-size="11" font-weight="bold" fill="#0f172a">{r2:.3f}</text>')
        cy += row_h

    leg_items = [
        ("square", "#0f766e", _tr(lang, "Learnable (>0.5)", "学習可能 (>0.5)")),
        ("square", "#d97706", _tr(lang, "Weak (0..0.5)", "弱相関 (0..0.5)")),
        ("square", "#dc2626", _tr(lang, "Non-learnable (<=0)", "学習不可 (<=0)")),
    ]
    _draw_legend_box(parts, 34.0, y1 + 44.0, leg_items, horizontal=True)
    parts.append("</svg>")
    return "\n".join(parts)


def _render_acq_scatter_svg(
    all_rows: list[dict[str, Any]],
    mode: str,
    k: int,
    observations: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    lang: str = "en",
) -> str:
    w, h = 540, 392
    ml, mr, mt, mb = 64.0, 40.0, 52.0, 86.0
    x0, x1, y0, y1 = ml, w - mr, mt, h - mb

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="max-width:100%;height:auto" font-family="Helvetica,Arial,\'Hiragino Sans\',\'Noto Sans JP\',sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]

    if mode == "space-filling":
        title = _tr(lang, "Space-Filling Exploration (N < 5 / Zero-Var Guard)", "空間充填探索（N < 5 / 分散ゼロ保護）")
        parts.append(f'<text x="34" y="28" font-size="13.5" font-weight="bold" fill="#0f172a">{_esc(title)}</text>')
        obs_x = [o.get("features") or o.get("x") or [] for o in observations]
        pts = []
        selected_ids = {r["id"] for r in all_rows[:k]}
        for idx, c in enumerate(candidates):
            cx_feat = c.get("features") or c.get("x") or []
            if obs_x:
                dmin = min(math.sqrt(sum((a - b) ** 2 for a, b in zip(cx_feat, ox))) for ox in obs_x)
            else:
                dmin = 0.0
            pts.append({"id": c.get("id", f"cand_{idx}"), "idx": idx + 1, "dmin": dmin, "sel": c.get("id") in selected_ids})
        dmax = max([p["dmin"] for p in pts] + [1.0]) * 1.15
        n_c = max(1, len(pts))

        def sx_sf(i: float) -> float:
            return x0 + (i - 0.5) / n_c * (x1 - x0)

        def sy_sf(d: float) -> float:
            return y1 - (d / max(1e-9, dmax)) * (y1 - y0)

        parts.append(f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')
        parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = y1 - frac * (y1 - y0)
            parts.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
            parts.append(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{dmax * frac:.2f}</text>')
        for p in pts:
            px, py_ = sx_sf(p["idx"]), sy_sf(p["dmin"])
            col = "#d97706" if p["sel"] else "#94a3b8"
            rad = 6.5 if p["sel"] else 4.5
            tip = f"{p['id']} | min_dist={p['dmin']:.3f} | {'Selected' if p['sel'] else 'Pool'}"
            parts.append(f'<circle class="tip-target" data-tip="{_esc(tip)}" cx="{px:.1f}" cy="{py_:.1f}" r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="1.4"><title>{_esc(tip)}</title></circle>')
            if p["sel"]:
                parts.append(f'<text x="{px:.1f}" y="{py_ - 9:.1f}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#92400e">{_esc(p["id"])}</text>')
        parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 32:.1f}" text-anchor="middle" font-size="11" fill="#334155">{_esc(_tr(lang, "Candidate Index", "候補バリアント番号"))}</text>')
        parts.append(f'<text x="18" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 18 {(y0 + y1) / 2:.1f})">{_esc(_tr(lang, "Min Distance to Observed", "既知サンプルからの最短距離"))}</text>')
        _draw_legend_box(parts, x0, y1 + 46, [
            ("circle", "#d97706", _tr(lang, f"Space-filling Top-{k}", f"空間充填 Top-{k}")),
            ("circle", "#94a3b8", _tr(lang, "Remaining pool", "その他候補")),
        ])
        parts.append("</svg>")
        return "\n".join(parts)

    title = _tr(lang, f"Predicted Mean vs Uncertainty ({mode})", f"予測平均 vs 不確実性 ({mode})")
    parts.append(f'<text x="34" y="28" font-size="13.5" font-weight="bold" fill="#0f172a">{_esc(title)}</text>')
    mus = [float(r["mu"]) for r in all_rows]
    sigs = [float(r["sigma"]) for r in all_rows]
    mu_min, mu_max = min(mus), max(mus)
    mu_pad = max(0.25, (mu_max - mu_min) * 0.14)
    mu_lo, mu_hi = mu_min - mu_pad, mu_max + mu_pad
    sig_lo = 0.0
    sig_hi = max(0.2, max(sigs) * 1.18)

    def sx(sig: float) -> float:
        return x0 + (sig - sig_lo) / max(1e-9, sig_hi - sig_lo) * (x1 - x0)

    def sy(mu: float) -> float:
        return y1 - (mu - mu_lo) / max(1e-9, mu_hi - mu_lo) * (y1 - y0)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        vx = sig_lo + frac * (sig_hi - sig_lo)
        xx = sx(vx)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 16:.1f}" text-anchor="middle" font-size="10" fill="#64748b">{vx:.2f}</text>')
        vy = mu_lo + frac * (mu_hi - mu_lo)
        yy = sy(vy)
        parts.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{vy:.2f}</text>')

    parts.append(f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')

    # Plot non-selected first, then top-k
    for idx, r in reversed(list(enumerate(all_rows))):
        rank = idx + 1
        is_top = rank <= k
        px, py_ = sx(float(r["sigma"])), sy(float(r["mu"]))
        col = "#0f766e" if is_top else "#94a3b8"
        rad = 6.5 if is_top else 4.5
        tip = f"#{rank} {r['id']} | mu={r['mu']:.4f}, sigma={r['sigma']:.4f}, acq={r['acq']:.4f}"
        parts.append(f'<circle class="tip-target" data-tip="{_esc(tip)}" cx="{px:.1f}" cy="{py_:.1f}" r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="1.4" opacity="{0.96 if is_top else 0.72}"><title>{_esc(tip)}</title></circle>')
        if is_top:
            near_right = px > x1 - 78.0
            tx = px - 8.0 if near_right else px + 8.0
            anc = "end" if near_right else "start"
            parts.append(f'<text x="{tx:.1f}" y="{py_ + 3.5:.1f}" text-anchor="{anc}" font-size="10" font-weight="bold" fill="#0f766e">#{rank} {_esc(r["id"])}</text>')

    parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 32:.1f}" text-anchor="middle" font-size="11" fill="#334155">{_esc(_tr(lang, "Predictive Uncertainty σ", "予測不確実性 σ"))}</text>')
    parts.append(f'<text x="18" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 18 {(y0 + y1) / 2:.1f})">{_esc(_tr(lang, "Predicted Mean μ", "予測平均値 μ"))}</text>')
    _draw_legend_box(parts, x0, y1 + 46, [
        ("circle", "#0f766e", _tr(lang, f"Top-{k} Suggested", f"上位 {k} 提案候補")),
        ("circle", "#94a3b8", _tr(lang, "Candidate pool", "候補プール")),
    ])
    parts.append("</svg>")
    return "\n".join(parts)


def run_tab1(
    raw_text: str,
    k: int = 4,
    acquisition: str = "ei",
    objective: str = "maximize",
    xi: float = 0.01,
    blocks_text: str = "",
    lang: str = "en",
) -> dict[str, Any]:
    obs, cands, inline_blocks = _parse_campaign_input(raw_text)
    if not cands:
        raise ValueError("Campaign must contain at least 1 candidate")
    k = max(1, min(int(k), len(cands)))
    blocks = json.loads(blocks_text) if blocks_text.strip() else _auto_blocks(obs, inline_blocks)
    fq = feature_quality(obs, blocks=blocks, objective=objective)
    sb_k = suggest_batch(obs, cands, objective=objective, acquisition=acquisition, batch=k, xi=float(xi))
    sb_all = suggest_batch(obs, cands, objective=objective, acquisition=acquisition, batch=len(cands), xi=float(xi))
    all_rows = sb_all.get("suggestions") or []
    mode = sb_k.get("mode", "space-filling")

    svg_ablation = _render_ablation_svg(fq, lang=lang)
    svg_scatter = _render_acq_scatter_svg(all_rows, mode, k, obs, cands, lang=lang)

    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["rank", "id", "selected_top_k", "mu", "sigma", "acq", "mode"])
    for idx, r in enumerate(all_rows):
        cw.writerow([
            idx + 1,
            r.get("id", ""),
            "yes" if idx < k else "no",
            r.get("mu", ""),
            r.get("sigma", ""),
            r.get("acq", ""),
            mode,
        ])

    return {
        "ok": True,
        "n_obs": len(obs),
        "n_cands": len(cands),
        "k": k,
        "mode": mode,
        "fq": fq,
        "sb": sb_k,
        "rows": all_rows,
        "svg_ablation": svg_ablation,
        "svg_scatter": svg_scatter,
        "csv": csv_buf.getvalue(),
    }


def _parse_mo_input(raw_text: str, obj1: str = "activity", obj2: str = "stability") -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, str]:
    txt = raw_text.strip()
    if txt.startswith("{"):
        d = json.loads(txt)
        objs = d.get("objectives") or [obj1, obj2]
        return list(d.get("observations") or []), list(d.get("candidates") or []), str(objs[0]), str(objs[1])
    reader = csv.DictReader(io.StringIO(txt))
    if not reader.fieldnames:
        raise ValueError("CSV must contain a header row")
    cols = [c.strip() for c in reader.fieldnames if c is not None]
    id_col = next((c for c in cols if c.lower() in ("id", "variant", "name")), cols[0])
    split_col = next((c for c in cols if c.lower() in ("split", "role")), None)
    o1 = next((c for c in cols if c == obj1 or c.lower() == obj1.lower()), None)
    o2 = next((c for c in cols if c == obj2 or c.lower() == obj2.lower()), None)
    if not o1 or not o2:
        cand_cols = [c for c in cols if c not in {id_col, split_col} and not c.lower().startswith("f")]
        if len(cand_cols) >= 2:
            o1, o2 = cand_cols[0], cand_cols[1]
        else:
            raise ValueError(f"Could not find objective columns {obj1!r} and {obj2!r} in CSV")
    skip = {id_col, o1, o2}
    if split_col:
        skip.add(split_col)
    feat_cols = [c for c in cols if c not in skip]
    obs, cands = [], []
    for idx, row in enumerate(reader):
        vid = str(row.get(id_col) or f"v{idx + 1}").strip()
        feats = [float(row[fc]) for fc in feat_cols]
        v1, v2 = _parse_num(row.get(o1)), _parse_num(row.get(o2))
        sp = str(row.get(split_col) or "").strip().lower() if split_col else ""
        if sp in ("cand", "candidate", "test", "pool") or v1 is None or v2 is None:
            cands.append({"id": vid, "features": feats})
        else:
            obs.append({"id": vid, "features": feats, "y": {o1: v1, o2: v2}})
    return obs, cands, o1, o2


def _pareto_front(points: list[tuple[str, float, float]]) -> set[str]:
    front: set[str] = set()
    for pid, x1, y1 in points:
        dominated = any((x2 >= x1 and y2 >= y1 and (x2 > x1 or y2 > y1)) for qid, x2, y2 in points if qid != pid)
        if not dominated:
            front.add(pid)
    return front


def _render_pareto_svg(
    obs: list[dict[str, Any]],
    pareto_ids: set[str],
    cand_pts: list[dict[str, Any]],
    top_ids: list[str],
    o1: str,
    o2: str,
    weights: dict[str, float],
    lang: str = "en",
) -> str:
    w, h = 660, 434
    ml, mr, mt, mb = 68.0, 42.0, 56.0, 88.0
    x0, x1, y0, y1 = ml, w - mr, mt, h - mb

    xs = [float(o["y"][o1]) for o in obs] + [c["mu1"] for c in cand_pts]
    ys = [float(o["y"][o2]) for o in obs] + [c["mu2"] for c in cand_pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    xp = max(0.2, (x_max - x_min) * 0.14)
    yp = max(0.2, (y_max - y_min) * 0.14)
    x_lo, x_hi = x_min - xp, x_max + xp
    y_lo, y_hi = y_min - yp, y_max + yp

    def sx(v: float) -> float:
        return x0 + (v - x_lo) / max(1e-9, x_hi - x_lo) * (x1 - x0)

    def sy(v: float) -> float:
        return y1 - (v - y_lo) / max(1e-9, y_hi - y_lo) * (y1 - y0)

    w_str = ", ".join(f"{k}={v:.3f}" for k, v in weights.items())
    title = _tr(lang, f"2D Pareto Frontier & ParEGO Suggestions ({w_str})", f"2Dパレート境界 & ParEGO 提案 ({w_str})")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="max-width:100%;height:auto" font-family="Helvetica,Arial,\'Hiragino Sans\',\'Noto Sans JP\',sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="34" y="28" font-size="13.5" font-weight="bold" fill="#0f172a">{_esc(title)}</text>',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        vx = x_lo + frac * (x_hi - x_lo)
        xx = sx(vx)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 16:.1f}" text-anchor="middle" font-size="10" fill="#64748b">{vx:.2f}</text>')
        vy = y_lo + frac * (y_hi - y_lo)
        yy = sy(vy)
        parts.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{vy:.2f}</text>')

    parts.append(f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')

    # Pareto frontier line
    pf_pts = sorted([(float(o["y"][o1]), float(o["y"][o2]), o["id"]) for o in obs if o.get("id") in pareto_ids], key=lambda t: t[0])
    if len(pf_pts) >= 2:
        poly = " ".join(f"{sx(px):.1f},{sy(py_):.1f}" for px, py_, _ in pf_pts)
        parts.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2.2" stroke-dasharray="5,3" points="{poly}"/>')

    # Non-Pareto measured variants
    for o in obs:
        oid = str(o.get("id", ""))
        ox, oy = float(o["y"][o1]), float(o["y"][o2])
        if oid not in pareto_ids:
            tip = f"{oid} (Measured) | {o1}={ox:.2f}, {o2}={oy:.2f}"
            parts.append(f'<circle class="tip-target" data-tip="{_esc(tip)}" cx="{sx(ox):.1f}" cy="{sy(oy):.1f}" r="4.5" fill="#94a3b8" stroke="#ffffff" stroke-width="1.2" opacity="0.8"><title>{_esc(tip)}</title></circle>')

    # Pareto-optimal measured variants
    for o in obs:
        oid = str(o.get("id", ""))
        ox, oy = float(o["y"][o1]), float(o["y"][o2])
        if oid in pareto_ids:
            px, py_ = sx(ox), sy(oy)
            tip = f"{oid} (Pareto Front) | {o1}={ox:.2f}, {o2}={oy:.2f}"
            parts.append(f'<circle class="tip-target" data-tip="{_esc(tip)}" cx="{px:.1f}" cy="{py_:.1f}" r="6" fill="#0284c7" stroke="#ffffff" stroke-width="1.4"><title>{_esc(tip)}</title></circle>')
            near_right = px > x1 - 60.0
            tx = px - 7.0 if near_right else px + 7.0
            anc = "end" if near_right else "start"
            parts.append(f'<text x="{tx:.1f}" y="{py_ - 6:.1f}" text-anchor="{anc}" font-size="9.5" font-weight="bold" fill="#0369a1">{_esc(oid)}</text>')

    # Unmeasured pool + Top ParEGO suggestions
    top_rank = {cid: i + 1 for i, cid in enumerate(top_ids)}
    for c in cand_pts:
        cid = str(c["id"])
        px, py_ = sx(c["mu1"]), sy(c["mu2"])
        if cid not in top_rank:
            tip = f"{cid} (Pool pred) | {o1}={c['mu1']:.2f}±{c['sd1']:.2f}, {o2}={c['mu2']:.2f}±{c['sd2']:.2f}"
            parts.append(f'<polygon class="tip-target" data-tip="{_esc(tip)}" points="{px:.1f},{py_-4.5:.1f} {px+4.5:.1f},{py_:.1f} {px:.1f},{py_+4.5:.1f} {px-4.5:.1f},{py_:.1f}" fill="#cbd5e1" stroke="#64748b" stroke-width="0.9"><title>{_esc(tip)}</title></polygon>')

    for c in cand_pts:
        cid = str(c["id"])
        if cid in top_rank:
            rk = top_rank[cid]
            px, py_ = sx(c["mu1"]), sy(c["mu2"])
            # Error bars (+/- 1 SD clamped inside plot)
            ex0, ex1 = max(x0, sx(c["mu1"] - c["sd1"])), min(x1, sx(c["mu1"] + c["sd1"]))
            ey0, ey1 = max(y0, sy(c["mu2"] + c["sd2"])), min(y1, sy(c["mu2"] - c["sd2"]))
            parts.append(f'<line x1="{ex0:.1f}" y1="{py_:.1f}" x2="{ex1:.1f}" y2="{py_:.1f}" stroke="#f59e0b" stroke-width="1.4" opacity="0.75"/>')
            parts.append(f'<line x1="{px:.1f}" y1="{ey0:.1f}" x2="{px:.1f}" y2="{ey1:.1f}" stroke="#f59e0b" stroke-width="1.4" opacity="0.75"/>')
            tip = f"#{rk} {cid} (ParEGO) | {o1}={c['mu1']:.2f}±{c['sd1']:.2f}, {o2}={c['mu2']:.2f}±{c['sd2']:.2f}"
            parts.append(f'<circle class="tip-target" data-tip="{_esc(tip)}" cx="{px:.1f}" cy="{py_:.1f}" r="6.8" fill="#d97706" stroke="#ffffff" stroke-width="1.6"><title>{_esc(tip)}</title></circle>')
            near_right = px > x1 - 90.0
            tx = px - 8.0 if near_right else px + 8.0
            anc = "end" if near_right else "start"
            parts.append(f'<text x="{tx:.1f}" y="{py_ + 3.5:.1f}" text-anchor="{anc}" font-size="10" font-weight="bold" fill="#b45309">#{rk} {_esc(cid)}</text>')

    parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 32:.1f}" text-anchor="middle" font-size="11" fill="#334155">{_esc(o1)}</text>')
    parts.append(f'<text x="18" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 18 {(y0 + y1) / 2:.1f})">{_esc(o2)}</text>')
    _draw_legend_box(parts, x0, y1 + 46, [
        ("circle", "#d97706", _tr(lang, "ParEGO Top-k (±1 SD)", "ParEGO 提案 Top-k (±1 SD)")),
        ("circle", "#0284c7", _tr(lang, "Pareto Front (measured)", "パレート最適 (実測)")),
        ("circle", "#94a3b8", _tr(lang, "Measured (dominated)", "実測 (非最適)")),
    ])
    parts.append("</svg>")
    return "\n".join(parts)


def run_tab2(
    raw_text: str,
    k: int = 4,
    seed: int = 7,
    obj1: str = "activity",
    obj2: str = "stability",
    lang: str = "en",
) -> dict[str, Any]:
    obs, cands, o1, o2 = _parse_mo_input(raw_text, obj1, obj2)
    if not cands:
        raise ValueError("Multi-objective input needs >=1 candidate")
    k = max(1, min(int(k), len(cands)))

    flat = [
        {"id": o.get("id", f"o{i}"), "features": o["features"], "y": o["y"]}
        for i, o in enumerate(obs)
        if isinstance(o.get("y"), dict) and o1 in o["y"] and o2 in o["y"]
    ]
    if len(flat) < 5:
        scal_obs = [{"id": o["id"], "features": o["features"], "y": float(o["y"][o1])} for o in flat]
        mo_all = suggest_batch(scal_obs, cands, batch=len(cands), seed=int(seed))
        weights = {o1: 0.5, o2: 0.5}
    else:
        mo_all = suggest_multiobjective(flat, cands, objectives=[o1, o2], batch=len(cands), seed=int(seed))
        weights = mo_all.get("weights") or {o1: 0.5, o2: 0.5}

    # Fit per-objective GP predictions via core.suggest_batch for 2D Pareto visualization
    obs1 = [{"features": o["features"], "y": float(o["y"][o1])} for o in flat]
    obs2 = [{"features": o["features"], "y": float(o["y"][o2])} for o in flat]
    sb1 = suggest_batch(obs1, cands, batch=len(cands), seed=int(seed))
    sb2 = suggest_batch(obs2, cands, batch=len(cands), seed=int(seed))
    map1 = {r["id"]: r for r in (sb1.get("suggestions") or [])}
    map2 = {r["id"]: r for r in (sb2.get("suggestions") or [])}

    mean1 = float(np.mean([x["y"] for x in obs1])) if obs1 else 0.0
    mean2 = float(np.mean([x["y"] for x in obs2])) if obs2 else 0.0
    cand_pts = []
    for c in cands:
        cid = c["id"]
        r1 = map1.get(cid, {})
        r2 = map2.get(cid, {})
        cand_pts.append({
            "id": cid,
            "mu1": float(r1.get("mu", mean1)),
            "sd1": float(r1.get("sigma", 0.0)),
            "mu2": float(r2.get("mu", mean2)),
            "sd2": float(r2.get("sigma", 0.0)),
        })
    cmap = {c["id"]: c for c in cand_pts}
    pareto_ids = _pareto_front([(str(o.get("id", i)), float(o["y"][o1]), float(o["y"][o2])) for i, o in enumerate(flat)])

    rows = []
    for idx, s in enumerate(mo_all.get("suggestions") or []):
        cid = s["id"]
        cp = cmap.get(cid, {"mu1": mean1, "sd1": 0.0, "mu2": mean2, "sd2": 0.0})
        rows.append({
            "rank": idx + 1,
            "id": cid,
            "selected": idx < k,
            "acq": s.get("acq"),
            "scal_mu": s.get("mu"),
            "scal_sigma": s.get("sigma"),
            "mu1": round(cp["mu1"], 3),
            "sd1": round(cp["sd1"], 3),
            "mu2": round(cp["mu2"], 3),
            "sd2": round(cp["sd2"], 3),
            "reason": s.get("reason", ""),
        })

    top_ids = [r["id"] for r in rows[:k]]
    svg_pareto = _render_pareto_svg(flat, pareto_ids, cand_pts, top_ids, o1, o2, weights, lang=lang)

    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["rank", "id", "selected_top_k", f"pred_{o1}", f"sd_{o1}", f"pred_{o2}", f"sd_{o2}", "parego_acq"])
    for r in rows:
        cw.writerow([r["rank"], r["id"], "yes" if r["selected"] else "no", r["mu1"], r["sd1"], r["mu2"], r["sd2"], r["acq"] or ""])

    return {
        "ok": True,
        "objectives": [o1, o2],
        "weights": weights,
        "mode": mo_all.get("mode", "space-filling"),
        "surrogate": mo_all.get("surrogate", {}),
        "note": mo_all.get("note", ""),
        "pareto_ids": sorted(pareto_ids),
        "rows": rows,
        "svg_pareto": svg_pareto,
        "csv": csv_buf.getvalue(),
    }


def _parse_cal_input(raw_text: str) -> list[dict[str, Any]]:
    txt = raw_text.strip()
    if txt.startswith("[") or txt.startswith("{"):
        data = json.loads(txt)
        if isinstance(data, dict):
            data = data.get("pairs") or data.get("points") or []
        return [{"id": str(r.get("id", f"p{i+1}")), "predicted": float(r["predicted"]), "measured": float(r["measured"])} for i, r in enumerate(data)]
    reader = csv.DictReader(io.StringIO(txt))
    cols = [c.strip() for c in (reader.fieldnames or []) if c is not None]
    id_col = next((c for c in cols if c.lower() in ("id", "variant", "name")), None)
    p_col = next((c for c in cols if c.lower() in ("predicted", "pred", "y_pred")), cols[1 if id_col else 0])
    m_col = next((c for c in cols if c.lower() in ("measured", "meas", "observed", "y_true", "y")), cols[-1])
    out = []
    for idx, row in enumerate(reader):
        out.append({
            "id": str(row.get(id_col) or f"p{idx+1}").strip() if id_col else f"p{idx+1}",
            "predicted": float(row[p_col]),
            "measured": float(row[m_col]),
        })
    return out


def _render_cal_svg(pairs: list[dict[str, Any]], cal: dict[str, Any], spearman_rho: float | None, lang: str = "en") -> str:
    w, h = 520, 412
    ml, mr, mt, mb = 64.0, 36.0, 68.0, 86.0
    x0, x1, y0, y1 = ml, w - mr, mt, h - mb

    vals = [p["predicted"] for p in pairs] + [p["measured"] for p in pairs]
    vmin, vmax = min(vals), max(vals)
    vpad = max(0.2, (vmax - vmin) * 0.14)
    lo, hi = vmin - vpad, vmax + vpad

    def sx(v: float) -> float:
        return x0 + (v - lo) / max(1e-9, hi - lo) * (x1 - x0)

    def sy(v: float) -> float:
        return y1 - (v - lo) / max(1e-9, hi - lo) * (y1 - y0)

    pr = cal.get("pearson")
    sp_txt = f"{spearman_rho:.3f}" if spearman_rho is not None else "N/A"
    pr_txt = f"{pr:.3f}" if pr is not None else "N/A"
    stats_line = f"R² = {cal['r2']:.3f}  |  RMSE = {cal['rmse']:.3f}  |  Pearson r = {pr_txt}  |  Spearman ρ = {sp_txt}"

    title = _tr(lang, "Closed-Loop Predicted vs Measured Calibration", "予測値 vs 実測値 キャリブレーション評価")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="max-width:100%;height:auto" font-family="Helvetica,Arial,\'Hiragino Sans\',\'Noto Sans JP\',sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="34" y="26" font-size="13.5" font-weight="bold" fill="#0f172a">{_esc(title)}</text>',
        f'<text x="34" y="45" font-size="10.5" font-weight="bold" fill="#334155">{_esc(stats_line)}</text>',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        vv = lo + frac * (hi - lo)
        xx, yy = sx(vv), sy(vv)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 16:.1f}" text-anchor="middle" font-size="10" fill="#64748b">{vv:.2f}</text>')
        parts.append(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{vv:.2f}</text>')

    parts.append(f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="#475569" stroke-width="1.2"/>')
    # Diagonal identity line y = x
    parts.append(f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y0:.1f}" stroke="#0284c7" stroke-width="2" stroke-dasharray="6,4"/>')

    rmse = float(cal.get("rmse") or 0.0)
    for p in pairs:
        err = abs(p["measured"] - p["predicted"])
        col = "#0f766e" if err <= max(rmse, 1e-6) else "#d97706"
        px, py_ = sx(p["predicted"]), sy(p["measured"])
        tip = f"{p['id']} | pred={p['predicted']:.2f}, meas={p['measured']:.2f}, err={p['measured']-p['predicted']:+.2f}"
        parts.append(f'<circle class="tip-target" data-tip="{_esc(tip)}" cx="{px:.1f}" cy="{py_:.1f}" r="5.2" fill="{col}" stroke="#ffffff" stroke-width="1.3"><title>{_esc(tip)}</title></circle>')

    _draw_legend_box(parts, x0, y1 + 46, [
        ("line", "#0284c7", _tr(lang, "Identity y = x", "一致線 y = x")),
        ("circle", "#0f766e", _tr(lang, "Within 1×RMSE", "1×RMSE 以内")),
        ("circle", "#d97706", _tr(lang, "> 1×RMSE", "> 1×RMSE")),
    ], horizontal=True)

    parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{y1 + 32:.1f}" text-anchor="middle" font-size="11" fill="#334155">{_esc(_tr(lang, "Predicted Fitness", "予測フィットネス"))}</text>')
    parts.append(f'<text x="18" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 18 {(y0 + y1) / 2:.1f})">{_esc(_tr(lang, "Measured Fitness", "実測フィットネス"))}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _parse_triage_input(raw_text: str) -> list[dict[str, Any]]:
    txt = raw_text.strip()
    if txt.startswith("[") or txt.startswith("{"):
        d = json.loads(txt)
        return list(d.get("variants") or d) if isinstance(d, dict) else list(d)
    reader = csv.DictReader(io.StringIO(txt))
    out = []
    for idx, row in enumerate(reader):
        muts_raw = str(row.get("mutations") or "").strip()
        muts = [m.strip() for m in muts_raw.replace(";", " ").replace(",", " ").split() if m.strip()]
        sol_raw = str(row.get("soluble") or "").strip().lower()
        sol = False if sol_raw in ("false", "0", "no", "insoluble") else (True if sol_raw in ("true", "1", "yes") else None)
        entry: dict[str, Any] = {
            "id": str(row.get("id") or f"v{idx+1}").strip(),
            "region": str(row.get("region") or "").strip(),
            "mutations": muts,
            "stability": row.get("stability"),
            "rel_activity": row.get("rel_activity", 1.0),
        }
        if sol is not None:
            entry["soluble"] = sol
        out.append(entry)
    return out


def _render_triage_svg(triage_rows: list[dict[str, Any]], lang: str = "en") -> str:
    max_lbl = max([110.0] + [_str_width_px(r["region"], 11.0) + 18.0 for r in triage_rows])
    ml = max(124.0, min(200.0, max_lbl))
    mr, mt, mb = 44.0, 56.0, 56.0
    row_h = 46.0
    pw_left = 175.0
    gap = 46.0
    pw_right = 155.0
    w = int(round(ml + pw_left + gap + pw_right + mr))
    h = int(round(mt + max(2, len(triage_rows)) * row_h + mb + 24))
    lx0, lx1 = ml, ml + pw_left
    rx0, rx1 = lx1 + gap, lx1 + gap + pw_right
    y0 = mt
    y1 = mt + len(triage_rows) * row_h

    max_fold = max([2.0] + [float(r["best_fold"]) for r in triage_rows]) * 1.15
    title = _tr(lang, "Regional Triage: Hit-Rate & Fold Enrichment", "領域別トリアージ：ヒット率＆安定性濃縮倍率")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="max-width:100%;height:auto" font-family="Helvetica,Arial,\'Hiragino Sans\',\'Noto Sans JP\',sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="34" y="28" font-size="13.5" font-weight="bold" fill="#0f172a">{_esc(title)}</text>',
        f'<text x="{lx0:.1f}" y="46" font-size="11" font-weight="bold" fill="#334155">{_esc(_tr(lang, "Soluble & Viable Hit-Rate (%)", "可溶率・有効ヒット率 (%)"))}</text>',
        f'<text x="{rx0:.1f}" y="46" font-size="11" font-weight="bold" fill="#334155">{_esc(_tr(lang, "Best Fold Enrichment", "最高フォールド濃縮倍率"))}</text>',
    ]

    for pct in (0, 50, 100):
        xx = lx0 + pct / 100.0 * pw_left
        parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 15:.1f}" text-anchor="middle" font-size="10" fill="#64748b">{pct}%</text>')

    for f_tk in (0.0, 1.0, round(max_fold, 1)):
        xx = rx0 + min(1.0, f_tk / max_fold) * pw_right
        col = "#94a3b8" if abs(f_tk - 1.0) < 1e-6 else "#e2e8f0"
        parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="{col}"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 15:.1f}" text-anchor="middle" font-size="10" fill="#64748b">{f_tk:.1f}x</text>')

    cy = y0 + 6.0
    for r in triage_rows:
        reg = r["region"]
        surv = r["status"] == "surviving"
        parts.append(f'<text x="{lx0 - 10:.1f}" y="{cy + 15:.1f}" text-anchor="end" font-size="11" font-weight="bold" fill="{"#0f172a" if surv else "#b91c1c"}">{_esc(reg)}</text>')
        parts.append(f'<text x="{lx0 - 10:.1f}" y="{cy + 29:.1f}" text-anchor="end" font-size="9.5" fill="{"#0f766e" if surv else "#dc2626"}">{_esc(_tr(lang, "SURVIVING" if surv else "QUARANTINED", "通過" if surv else "隔離"))}</text>')

        sol_w = max(2.0, r["soluble_pct"] / 100.0 * pw_left)
        hit_w = max(0.0, r["hit_rate_pct"] / 100.0 * pw_left)
        tip_l = f"{reg} | soluble={r['n_soluble']}/{r['n_tested']} ({r['soluble_pct']:.0f}%), viable={r['n_viable']}/{r['n_tested']} ({r['hit_rate_pct']:.0f}%)"
        parts.append(f'<rect class="tip-target" data-tip="{_esc(tip_l)}" x="{lx0:.1f}" y="{cy + 3:.1f}" width="{sol_w:.1f}" height="12" rx="2" fill="#cbd5e1"><title>{_esc(tip_l)}</title></rect>')
        if hit_w > 0:
            parts.append(f'<rect class="tip-target" data-tip="{_esc(tip_l)}" x="{lx0:.1f}" y="{cy + 18:.1f}" width="{hit_w:.1f}" height="12" rx="2" fill="{"#0f766e" if surv else "#dc2626"}"><title>{_esc(tip_l)}</title></rect>')
        parts.append(f'<text x="{lx0 + max(sol_w, hit_w) + 5:.1f}" y="{cy + 27:.1f}" font-size="9.5" fill="#475569">{r["hit_rate_pct"]:.0f}%</text>')

        # Right panel: Best fold enrichment
        bf = float(r["best_fold"])
        bw = max(3.0, min(1.0, bf / max_fold) * pw_right)
        bcol = "#0284c7" if surv else "#fca5a5"
        tip_r = f"{reg} | best_fold={bf:.2f}x | {r['winner_id'] or r['reason']}"
        parts.append(f'<rect class="tip-target" data-tip="{_esc(tip_r)}" x="{rx0:.1f}" y="{cy + 7:.1f}" width="{bw:.1f}" height="19" rx="3" fill="{bcol}"><title>{_esc(tip_r)}</title></rect>')
        parts.append(f'<text x="{rx0 + bw + 5:.1f}" y="{cy + 20:.1f}" font-size="10" font-weight="bold" fill="{"#0f172a" if surv else "#b91c1c"}">{bf:.2f}x</text>')
        cy += row_h

    _draw_legend_box(parts, 34.0, y1 + 26.0, [
        ("square", "#cbd5e1", _tr(lang, "Soluble %", "可溶率 %")),
        ("square", "#0f766e", _tr(lang, "Viable Hit %", "有効ヒット率 %")),
        ("square", "#0284c7", _tr(lang, "Best Fold Gain", "最高濃縮倍率")),
        ("square", "#fca5a5", _tr(lang, "Quarantined", "隔離領域")),
    ])
    parts.append("</svg>")
    return "\n".join(parts)


def run_tab3(
    cal_text: str,
    triage_text: str,
    wt_stability: float = 48.0,
    activity_floor: float = 0.70,
    min_soluble_frac: float = 0.40,
    min_fold_gain: float = 1.15,
    lang: str = "en",
) -> dict[str, Any]:
    pairs = _parse_cal_input(cal_text)
    pred = [p["predicted"] for p in pairs]
    meas = [p["measured"] for p in pairs]
    cal = calibration(pred, meas)
    if not cal.get("ok"):
        raise ValueError(cal.get("error", "calibration failed"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp_val = float(spearmanr(pred, meas)[0]) if len(pairs) >= 2 else float("nan")
    spearman_rho = None if math.isnan(sp_val) else round(sp_val, 3)
    svg_cal = _render_cal_svg(pairs, cal, spearman_rho, lang=lang)

    variants = _parse_triage_input(triage_text)
    tri = regional_triage(
        variants,
        wt_stability=float(wt_stability),
        activity_floor=float(activity_floor),
        min_soluble_frac=float(min_soluble_frac),
        min_fold_gain=float(min_fold_gain),
    )
    if not tri.get("ok"):
        raise ValueError(tri.get("error", "regional triage failed"))

    wt_s = float(wt_stability)
    by_reg: dict[str, list[dict[str, Any]]] = {}
    for v in variants:
        by_reg.setdefault(str(v.get("region") or "").strip(), []).append(v)

    triage_rows = []
    for s in tri["surviving_regions"]:
        reg = s["region"]
        w = s["winner"]
        triage_rows.append({
            "region": reg,
            "status": "surviving",
            "n_tested": s["n_tested"],
            "n_soluble": s["n_soluble"],
            "n_viable": s["n_viable"],
            "soluble_pct": round(100.0 * s["n_soluble"] / max(1, s["n_tested"]), 1),
            "hit_rate_pct": round(100.0 * s["n_viable"] / max(1, s["n_tested"]), 1),
            "winner_id": w["id"],
            "mutations": w["mutations"],
            "best_fold": w["fold_over_wt"],
            "reason": "OK",
        })
    for q in tri["quarantined_regions"]:
        reg = q["region"]
        max_f = 0.0
        for r in by_reg.get(reg, []):
            st = _parse_num(r.get("stability"))
            if st is not None and r.get("soluble") is not False:
                max_f = max(max_f, st / wt_s)
        triage_rows.append({
            "region": reg,
            "status": "quarantined",
            "n_tested": q["n_tested"],
            "n_soluble": q["n_soluble"],
            "n_viable": 0,
            "soluble_pct": round(100.0 * q["soluble_frac"], 1),
            "hit_rate_pct": 0.0,
            "winner_id": "",
            "mutations": [],
            "best_fold": round(max_f, 3),
            "reason": q["reason"],
        })

    svg_triage = _render_triage_svg(triage_rows, lang=lang)
    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["region", "status", "n_tested", "n_soluble", "n_viable", "hit_rate_pct", "winner_id", "best_fold", "reason"])
    for r in triage_rows:
        cw.writerow([r["region"], r["status"], r["n_tested"], r["n_soluble"], r["n_viable"], r["hit_rate_pct"], r["winner_id"], r["best_fold"], r["reason"]])

    return {
        "ok": True,
        "cal": cal,
        "spearman": spearman_rho,
        "triage": tri,
        "triage_rows": triage_rows,
        "winners": tri["winners"],
        "svg_cal": svg_cal,
        "svg_triage": svg_triage,
        "csv": csv_buf.getvalue(),
    }


def _parse_winners_input(raw_text: str) -> list[dict[str, Any]]:
    txt = raw_text.strip()
    if txt.startswith("[") or txt.startswith("{"):
        d = json.loads(txt)
        return list(d.get("winners") or d) if isinstance(d, dict) else list(d)
    reader = csv.DictReader(io.StringIO(txt))
    out = []
    for idx, row in enumerate(reader):
        muts_raw = str(row.get("mutations") or "").strip()
        muts = [m.strip() for m in muts_raw.replace(";", " ").replace(",", " ").split() if m.strip()]
        entry: dict[str, Any] = {
            "id": str(row.get("id") or f"W{idx+1}").strip(),
            "region": str(row.get("region") or f"R{idx+1}").strip(),
            "mutations": muts,
        }
        if _parse_num(row.get("fold_over_wt")) is not None:
            entry["fold_over_wt"] = float(row["fold_over_wt"])
        if _parse_num(row.get("stability")) is not None:
            entry["stability"] = float(row["stability"])
        out.append(entry)
    return out


def _clean_wt_seq(raw_seq: str) -> str:
    lines = [ln.strip() for ln in raw_seq.splitlines() if ln.strip() and not ln.strip().startswith(">")]
    return "".join(lines).replace(" ", "").upper()


def _render_recomb_svg(combos: list[dict[str, Any]], epistasis: list[dict[str, Any]], lang: str = "en") -> str:
    ep_map = {e["id"]: e for e in epistasis}
    # Match by sorted regions too
    ep_reg = {tuple(sorted(e.get("regions") or [])): e for e in epistasis}
    valid_combos = [c for c in combos if c.get("valid") and c.get("expected_additive_fold") is not None]
    if not valid_combos:
        valid_combos = [c for c in combos if c.get("valid")]

    max_lbl = max([120.0] + [_str_width_px(c["combo_id"], 10.5) + 18.0 for c in valid_combos])
    ml = max(136.0, min(230.0, max_lbl))
    mr, mt, mb = 54.0, 52.0, 56.0
    row_h = 36.0
    pw = 270.0
    w = int(round(ml + pw + mr))
    h = int(round(mt + max(2, len(valid_combos)) * row_h + mb + 24))
    x0, y0 = ml, mt
    y1 = mt + max(1, len(valid_combos)) * row_h

    vals = [float(c.get("expected_additive_fold") or 1.0) for c in valid_combos]
    for c in valid_combos:
        ep = ep_map.get(c["combo_id"]) or ep_reg.get(tuple(sorted(c["regions"])))
        if ep:
            vals.append(float(ep["observed_fold"]))
    fmax = max([2.0] + vals) * 1.15

    title = _tr(lang, "Wave-2 Recombination: Additive Expectation vs Observed Fold", "第2波組換え：乗法的予測倍率 vs 実測倍率")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="max-width:100%;height:auto" font-family="Helvetica,Arial,\'Hiragino Sans\',\'Noto Sans JP\',sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="34" y="28" font-size="13.5" font-weight="bold" fill="#0f172a">{_esc(title)}</text>',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        fv = fmax * frac
        xx = x0 + frac * pw
        parts.append(f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{y1:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 15:.1f}" text-anchor="middle" font-size="10" fill="#64748b">{fv:.1f}x</text>')

    cy = y0 + 6.0
    for c in valid_combos:
        cid = c["combo_id"]
        exp_f = float(c.get("expected_additive_fold") or 0.0)
        ep = ep_map.get(cid) or ep_reg.get(tuple(sorted(c["regions"])))
        parts.append(f'<text x="{x0 - 10:.1f}" y="{cy + 17:.1f}" text-anchor="end" font-size="10.5" fill="#1e293b">{_esc(cid)}</text>')
        if exp_f > 0:
            ew = max(4.0, min(1.0, exp_f / fmax) * pw)
            tip_e = f"{cid} | expected={exp_f:.2f}x | muts={','.join(c['mutations'])}"
            parts.append(f'<rect class="tip-target" data-tip="{_esc(tip_e)}" x="{x0:.1f}" y="{cy + 2:.1f}" width="{ew:.1f}" height="12" rx="2" fill="#94a3b8"><title>{_esc(tip_e)}</title></rect>')
            parts.append(f'<text x="{x0 + ew + 5:.1f}" y="{cy + 12:.1f}" font-size="9.5" fill="#475569">{exp_f:.2f}x</text>')
        if ep:
            obs_f = float(ep["observed_fold"])
            ow = max(4.0, min(1.0, obs_f / fmax) * pw)
            call = ep["call"]
            ocol = "#0f766e" if call == "positive_epistasis" else ("#dc2626" if call == "negative_epistasis" else "#0284c7")
            tip_o = f"{cid} | observed={obs_f:.2f}x vs exp={exp_f:.2f}x | {call} (d_ln={ep['delta_ln_fold']:+.3f})"
            parts.append(f'<rect class="tip-target" data-tip="{_esc(tip_o)}" x="{x0:.1f}" y="{cy + 16:.1f}" width="{ow:.1f}" height="12" rx="2" fill="{ocol}"><title>{_esc(tip_o)}</title></rect>')
            parts.append(f'<text x="{x0 + ow + 5:.1f}" y="{cy + 26:.1f}" font-size="9.5" font-weight="bold" fill="{ocol}">{obs_f:.2f}x</text>')
        cy += row_h

    _draw_legend_box(parts, 34.0, y1 + 26.0, [
        ("square", "#94a3b8", _tr(lang, "Expected Additive", "乗法的予測値")),
        ("square", "#0f766e", _tr(lang, "Observed (+ Epistasis)", "実測 (正のエピスタシス)")),
        ("square", "#0284c7", _tr(lang, "Observed (Additive)", "実測 (相加的)")),
    ])
    parts.append("</svg>")
    return "\n".join(parts)


def run_tab4(
    wt_sequence: str,
    winners_text: str,
    wt_stability: float = 48.0,
    measured_text: str = "",
    lang: str = "en",
) -> dict[str, Any]:
    import itertools
    wt = _clean_wt_seq(wt_sequence)
    if not wt:
        raise ValueError("WT sequence is empty")
    winners = _parse_winners_input(winners_text)
    measured = json.loads(measured_text) if measured_text.strip() else []

    winner_checks = []
    valid_winners = []
    wt_s = float(wt_stability) if wt_stability and float(wt_stability) > 0 else None
    for w in winners:
        muts = [str(m).strip() for m in (w.get("mutations") or []) if str(m).strip()]
        _, errs = apply_mutations(wt, muts)
        fold = w.get("fold_over_wt")
        if fold is None and w.get("stability") is not None and wt_s:
            fold = round(float(w["stability"]) / wt_s, 3)
        chk = {
            "id": w.get("id", w.get("region", "")),
            "region": w.get("region", ""),
            "mutations": muts,
            "fold_over_wt": fold,
            "valid": len(errs) == 0 and len(muts) > 0,
            "errors": errs if errs else ([] if muts else ["missing mutations"]),
        }
        winner_checks.append(chk)
        if chk["valid"]:
            valid_winners.append(w)

    # Generate all pairwise + full combinations checking each subset individually so conflicts are reported per-combo
    combos_out = []
    subsets = list(itertools.combinations(valid_winners, 2))
    if len(valid_winners) >= 3:
        subsets.append(tuple(valid_winners))

    epistasis_out = []
    if len(valid_winners) >= 2:
        # Check if core.recombine_winners passes cleanly on all valid winners
        rec = recombine_winners(wt, valid_winners, wt_stability=wt_s, measured_combinations=measured)
        if rec.get("ok"):
            for c in rec["combinations"]:
                c["valid"] = True
                c["errors"] = []
                combos_out.append(c)
            epistasis_out = rec.get("epistasis") or []
        else:
            # Evaluate subset-by-subset so non-conflicting subsets still generate and conflicting ones show exact error!
            for sub in subsets:
                regs = [str(x.get("region") or x.get("id")) for x in sub]
                sub_rec = recombine_winners(wt, list(sub), wt_stability=wt_s, measured_combinations=measured)
                if sub_rec.get("ok") and sub_rec["combinations"]:
                    c = sub_rec["combinations"][0]
                    c["valid"] = True
                    c["errors"] = []
                    combos_out.append(c)
                    epistasis_out.extend(sub_rec.get("epistasis") or [])
                else:
                    all_m = []
                    for item in sub:
                        for m in item.get("mutations") or []:
                            if m not in all_m:
                                all_m.append(m)
                    _, errs = apply_mutations(wt, all_m)
                    combos_out.append({
                        "combo_id": "+".join(regs),
                        "kind": "pairwise" if len(sub) == 2 else f"{len(sub)}-region_full",
                        "regions": regs,
                        "n_mutations": len(all_m),
                        "mutations": all_m,
                        "sequence": "",
                        "expected_additive_fold": None,
                        "valid": False,
                        "errors": errs or [sub_rec.get("error", "conflict")],
                    })

    ep_by_reg = {tuple(sorted(e.get("regions") or [])): e for e in epistasis_out}
    for c in combos_out:
        ep = ep_by_reg.get(tuple(sorted(c["regions"])))
        c["observed_fold"] = ep["observed_fold"] if ep else None
        c["epistatic_ratio"] = ep["epistatic_ratio"] if ep else None
        c["delta_ln_fold"] = ep["delta_ln_fold"] if ep else None
        c["epistasis_call"] = ep["call"] if ep else ""

    n_wt_err = sum(1 for w in winner_checks if not w["valid"])
    n_conf = sum(1 for c in combos_out if not c["valid"])
    n_valid_combos = sum(1 for c in combos_out if c["valid"])

    svg_recomb = _render_recomb_svg(combos_out, epistasis_out, lang=lang)

    fasta_lines = []
    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["combo_id", "kind", "regions", "mutations", "n_mutations", "expected_additive_fold", "observed_fold", "epistasis_call", "valid", "errors", "sequence"])
    for c in combos_out:
        muts_s = ";".join(c["mutations"])
        if c["valid"]:
            fasta_lines.append(f">{c['combo_id']} | mutations={muts_s} | expected_fold={c['expected_additive_fold']}")
            fasta_lines.append(c["sequence"])
        cw.writerow([
            c["combo_id"],
            c["kind"],
            "+".join(c["regions"]),
            muts_s,
            c["n_mutations"],
            c["expected_additive_fold"] if c["expected_additive_fold"] is not None else "",
            c["observed_fold"] if c["observed_fold"] is not None else "",
            c["epistasis_call"],
            "yes" if c["valid"] else "no",
            "; ".join(c["errors"]),
            c["sequence"],
        ])

    return {
        "ok": True,
        "wt_len": len(wt),
        "n_winners_total": len(winner_checks),
        "n_winners_valid": len(valid_winners),
        "n_wt_errors": n_wt_err,
        "n_conflicts": n_conf,
        "n_valid_combos": n_valid_combos,
        "winner_checks": winner_checks,
        "combos": combos_out,
        "epistasis": epistasis_out,
        "svg_recomb": svg_recomb,
        "fasta": "\n".join(fasta_lines) + ("\n" if fasta_lines else ""),
        "csv": csv_buf.getvalue(),
    }


def render_mode_b_html(
    tab_id: str,
    title_en: str,
    title_ja: str,
    badges_html: str,
    svgs_html: str,
    table_html: str,
    lang: str = "en",
) -> str:
    return f"""<!doctype html>
<html lang="{_esc(lang)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>lownbo Mode B — {_esc(title_en)}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{background:#f1f5f9;color:#0f172a;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Hiragino Sans","Noto Sans JP",sans-serif;padding:24px}}
  .wrap{{max-width:1120px;margin:0 auto}}
  .hdr{{background:#0f172a;color:#f8fafc;padding:18px 22px;border-radius:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px}}
  .hdr h1{{font-size:18px;font-weight:700}}
  .sub{{font-size:12.5px;color:#94a3b8;margin-top:4px}}
  .btn{{border:1px solid #475569;background:#1e293b;color:#e2e8f0;padding:6px 12px;border-radius:7px;font-size:12px;cursor:pointer;font-weight:600}}
  .btn.act{{background:#0f766e;border-color:#14b8a6;color:#fff}}
  .card{{background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:18px;margin-bottom:16px}}
  .badges{{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}}
  .badge{{font-size:12px;font-weight:700;padding:5px 11px;border-radius:999px;background:#f1f5f9;border:1px solid #cbd5e1;color:#1e293b}}
  .badge.ok{{background:#dcfce7;border-color:#86efac;color:#166534}}
  .badge.warn{{background:#fef3c7;border-color:#fcd34d;color:#92400e}}
  .badge.bad{{background:#fee2e2;border-color:#fca5a5;color:#991b1b}}
  .svg-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px;margin-bottom:16px}}
  .svg-box{{border:1px solid #e2e8f0;border-radius:10px;padding:12px;background:#fff;overflow:auto;text-align:center}}
  table{{width:100%;border-collapse:collapse;font-size:12.5px}}
  th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #e2e8f0}}
  th{{background:#f8fafc;font-weight:700;color:#334155}}
  #svg-tip{{position:fixed;display:none;pointer-events:none;background:#0f172a;color:#f8fafc;padding:6px 10px;border-radius:6px;font-size:11.5px;z-index:9999;max-width:360px;box-shadow:0 4px 12px rgba(0,0,0,.22)}}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1 data-en="{_esc(title_en)}" data-ja="{_esc(title_ja)}">{_esc(title_ja if lang == "ja" else title_en)}</h1>
      <div class="sub" data-en="lownbo Mode B Offline Self-Contained Report (zero external requests)" data-ja="lownbo モードB 完全オフライン単一HTMLレポート（外部通信ゼロ）">lownbo Mode B Offline Self-Contained Report (zero external requests)</div>
    </div>
    <div style="display:flex;gap:8px">
      <button class="btn {'act' if lang == 'en' else ''}" id="b-en" onclick="setLang('en')">EN</button>
      <button class="btn {'act' if lang == 'ja' else ''}" id="b-ja" onclick="setLang('ja')">日本語</button>
    </div>
  </div>
  <div class="card">
    <div class="badges">{badges_html}</div>
    <div class="svg-grid">{svgs_html}</div>
  </div>
  <div class="card">{table_html}</div>
</div>
<div id="svg-tip"></div>
<script>
function setLang(l){{
  document.getElementById('b-en').classList.toggle('act', l==='en');
  document.getElementById('b-ja').classList.toggle('act', l==='ja');
  document.querySelectorAll('[data-en]').forEach(el=>{{ el.textContent = el.getAttribute('data-'+l); }});
}}
setLang({json.dumps(lang)});
const tip = document.getElementById('svg-tip');
document.addEventListener('mousemove', e=>{{
  const t = e.target.closest ? e.target.closest('.tip-target') : null;
  if(t){{
    tip.textContent = t.getAttribute('data-tip') || '';
    tip.style.display = 'block';
    tip.style.left = Math.min(window.innerWidth - 260, e.clientX + 12) + 'px';
    tip.style.top = (e.clientY + 14) + 'px';
  }} else {{
    tip.style.display = 'none';
  }}
}});
</script>
</body>
</html>"""
'''


def _load_viz_module() -> Any:
    mod = types.ModuleType("lownbo_viz")
    exec(compile(_VIZ_PY, "lownbo_viz.py", "exec"), mod.__dict__)
    return mod


def _demo_datasets() -> dict[str, Any]:
    tab1_campaign = json.loads((REPO / "examples/demo/round1_campaign.json").read_text(encoding="utf-8"))
    tab1_blocks = [
        {"label": "variant_descriptors", "start": 0, "end": 3},
        {"label": "const_cofactor_smiles", "start": 3, "end": 6},
    ]
    tab1_low_n = {
        "observations": tab1_campaign["observations"][:3],
        "candidates": tab1_campaign["candidates"][:8],
        "blocks": tab1_blocks,
    }
    tab1_zero_var = {
        "observations": [
            {"id": f"ZV_{i+1}", "features": [0.75, 0.75, 0.75, 0.75], "y": round(1.0 + 0.3 * i, 2)}
            for i in range(6)
        ],
        "candidates": [
            {"id": f"Cand_{i+1}", "features": [0.75, 0.75, 0.75, 0.75]}
            for i in range(6)
        ],
        "blocks": [{"label": "const_substrate_all", "start": 0, "end": 4}],
    }

    # Tab 2: 2-objective Activity vs Stability demo
    tab2_demo = {
        "objectives": ["activity", "stability"],
        "observations": [
            {"id": "WT", "features": [0.0, 0.0, 0.0, 0.5, 0.5], "y": {"activity": 1.00, "stability": 48.0}},
            {"id": "Y45F", "features": [1.2, -0.4, 0.2, 0.5, 0.5], "y": {"activity": 2.45, "stability": 44.5}},
            {"id": "K82R", "features": [-0.3, 1.3, 0.4, 0.5, 0.5], "y": {"activity": 1.35, "stability": 55.2}},
            {"id": "A112V", "features": [0.8, 0.9, -0.2, 0.5, 0.5], "y": {"activity": 2.15, "stability": 52.8}},
            {"id": "G129S", "features": [1.5, -1.1, 0.6, 0.5, 0.5], "y": {"activity": 2.85, "stability": 41.2}},
            {"id": "L156I", "features": [-0.9, 1.5, -0.3, 0.5, 0.5], "y": {"activity": 0.95, "stability": 57.6}},
            {"id": "D174E", "features": [0.4, 0.5, 0.1, 0.5, 0.5], "y": {"activity": 1.78, "stability": 50.9}},
            {"id": "V198L", "features": [-1.2, -0.7, 0.9, 0.5, 0.5], "y": {"activity": 0.68, "stability": 45.8}},
            {"id": "S214T", "features": [1.0, 0.2, -0.5, 0.5, 0.5], "y": {"activity": 2.38, "stability": 48.7}},
            {"id": "N230Q", "features": [-0.5, 0.8, 0.7, 0.5, 0.5], "y": {"activity": 1.25, "stability": 53.1}},
            {"id": "T251A", "features": [0.6, -0.8, -0.4, 0.5, 0.5], "y": {"activity": 1.62, "stability": 43.0}},
            {"id": "M270L", "features": [1.1, 0.7, 0.3, 0.5, 0.5], "y": {"activity": 2.52, "stability": 51.6}},
        ],
        "candidates": [
            {"id": "Y45F_K82R", "features": [1.35, 1.55, 0.35, 0.5, 0.5]},
            {"id": "A112V_M270L", "features": [1.50, 1.30, 0.10, 0.5, 0.5]},
            {"id": "G129S_K82R", "features": [1.75, 0.90, 0.55, 0.5, 0.5]},
            {"id": "S214T_L156I", "features": [0.85, 1.70, -0.40, 0.5, 0.5]},
            {"id": "D174E_N230Q", "features": [0.45, 1.15, 0.45, 0.5, 0.5]},
            {"id": "Y45F_S214T", "features": [1.55, 0.15, -0.15, 0.5, 0.5]},
            {"id": "L156I_M270L", "features": [0.60, 1.85, 0.05, 0.5, 0.5]},
            {"id": "K82R_V198L", "features": [-0.75, 0.40, 0.65, 0.5, 0.5]},
            {"id": "A112I", "features": [0.95, 1.40, -0.10, 0.5, 0.5]},
            {"id": "G129A_M270I", "features": [1.85, 0.35, 0.25, 0.5, 0.5]},
        ],
    }

    # Tab 3: Calibration & Regional Triage (aligned with Tab 4 WT sequence)
    tab3_cal = [
        {"id": "R2_v01", "predicted": 1.85, "measured": 1.94},
        {"id": "R2_v02", "predicted": 2.40, "measured": 2.28},
        {"id": "R2_v03", "predicted": 0.92, "measured": 1.05},
        {"id": "R2_v04", "predicted": 3.10, "measured": 2.95},
        {"id": "R2_v05", "predicted": -0.60, "measured": -0.48},
        {"id": "R2_v06", "predicted": 1.25, "measured": 1.12},
        {"id": "R2_v07", "predicted": 2.75, "measured": 2.88},
        {"id": "R2_v08", "predicted": 0.15, "measured": 0.31},
        {"id": "R2_v09", "predicted": -1.40, "measured": -1.62},
        {"id": "R2_v10", "predicted": 1.55, "measured": 1.41},
        {"id": "R2_v11", "predicted": 2.05, "measured": 2.18},
        {"id": "R2_v12", "predicted": -0.25, "measured": -0.10},
    ]

    wt_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGCEKAVQVKVRALPDAQFEVVHSLAK"
    tab3_triage = [
        {"id": "H18Y", "region": "active_site", "mutations": ["H18Y"], "stability": 71.0, "rel_activity": 1.12},
        {"id": "H18W", "region": "active_site", "mutations": ["H18W"], "stability": 61.5, "rel_activity": 0.88},
        {"id": "V15A", "region": "active_site", "mutations": ["V15A"], "stability": 50.0, "rel_activity": 0.96},
        {"id": "F19Y", "region": "active_site", "mutations": ["F19Y"], "stability": 56.0, "rel_activity": 0.62},
        {"id": "L48F", "region": "substrate_tunnel", "mutations": ["L48F"], "stability": 79.2, "rel_activity": 0.95},
        {"id": "L48I", "region": "substrate_tunnel", "mutations": ["L48I"], "stability": 64.8, "rel_activity": 0.86},
        {"id": "T44S", "region": "substrate_tunnel", "mutations": ["T44S"], "stability": 52.4, "rel_activity": 1.04},
        {"id": "N47D", "region": "substrate_tunnel", "mutations": ["N47D"], "stability": 47.0, "rel_activity": 0.78},
        {"id": "E68K", "region": "surface_loop", "mutations": ["E68K"], "stability": 63.4, "rel_activity": 0.91},
        {"id": "E68Q", "region": "surface_loop", "mutations": ["E68Q"], "stability": 54.0, "rel_activity": 1.02},
        {"id": "D64N", "region": "surface_loop", "mutations": ["D64N"], "stability": 49.5, "rel_activity": 0.97},
        {"id": "A65V", "region": "surface_loop", "mutations": ["A65V"], "stability": None, "soluble": False, "rel_activity": 0.0},
        {"id": "L27D", "region": "dimer_interface", "mutations": ["L27D"], "stability": None, "soluble": False, "rel_activity": 0.0},
        {"id": "P35G", "region": "dimer_interface", "mutations": ["P35G"], "stability": "n.d.", "soluble": False, "rel_activity": 0.0},
        {"id": "V55D", "region": "dimer_interface", "mutations": ["V55D"], "stability": None, "soluble": False, "rel_activity": 0.0},
        {"id": "K58E", "region": "dimer_interface", "mutations": ["K58E"], "stability": 44.0, "rel_activity": 0.55},
    ]

    tab4_winners = [
        {"id": "H18Y", "region": "active_site", "mutations": ["H18Y"], "fold_over_wt": 1.479},
        {"id": "L48F", "region": "substrate_tunnel", "mutations": ["L48F"], "fold_over_wt": 1.65},
        {"id": "E68K", "region": "surface_loop", "mutations": ["E68K"], "fold_over_wt": 1.321},
    ]
    tab4_measured = [
        {"id": "W2_AS_ST", "regions": ["active_site", "substrate_tunnel"], "stability": 146.4},
        {"id": "W2_AS_SL", "regions": ["active_site", "surface_loop"], "stability": 95.0},
        {"id": "W2_ALL3", "regions": ["active_site", "substrate_tunnel", "surface_loop"], "stability": 198.0},
    ]

    return {
        "tab1_campaign": tab1_campaign,
        "tab1_blocks": tab1_blocks,
        "tab1_low_n": tab1_low_n,
        "tab1_zero_var": tab1_zero_var,
        "tab2_demo": tab2_demo,
        "tab3_cal": tab3_cal,
        "tab3_triage": tab3_triage,
        "wt_seq": wt_seq,
        "tab4_winners": tab4_winners,
        "tab4_measured": tab4_measured,
    }


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>lownbo — Low-N Protein Engineering Bayesian Optimization Workbench</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#f1f5f9;color:#0f172a;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Hiragino Sans","Noto Sans JP",sans-serif;padding:18px;line-height:1.45}
  .wrap{max-width:1240px;margin:0 auto}
  .hdr{background:#0f172a;color:#f8fafc;padding:18px 22px;border-radius:12px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px}
  .hdr h1{font-size:18px;font-weight:700}
  .sub{font-size:12.5px;color:#94a3b8;margin-top:4px}
  .pill{font-size:11.5px;padding:5px 11px;border-radius:999px;background:#1e293b;border:1px solid #334155;color:#38bdf8;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
  .pill.ready{color:#4ade80;border-color:#166534;background:rgba(22,101,52,0.28)}
  .pill.err{color:#fca5a5;border-color:#991b1b;background:rgba(153,27,27,0.28)}
  .btn{border:1px solid #cbd5e1;background:#fff;color:#1e293b;padding:7px 12px;border-radius:7px;font-size:12.5px;cursor:pointer;font-weight:600;text-decoration:none;display:inline-flex;align-items:center;gap:5px}
  .btn:hover{background:#f8fafc}
  .btn.dark{border-color:#475569;background:#1e293b;color:#e2e8f0}
  .btn.dark:hover{background:#334155}
  .btn.pri{background:#0f766e;border-color:#0d9488;color:#fff}
  .btn.pri:hover{background:#115e59}
  .btn.act{background:#0f766e;border-color:#14b8a6;color:#fff}
  .btn.sm{padding:5px 10px;font-size:11.5px}
  .tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
  .tab{padding:9px 15px;border-radius:9px;background:#e2e8f0;color:#334155;font-weight:700;font-size:13px;cursor:pointer;border:none}
  .tab.act{background:#0f172a;color:#fff}
  .panel{background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:18px;margin-bottom:16px}
  .split{display:grid;grid-template-columns:360px 1fr;gap:18px;align-items:start}
  @media(max-width:960px){.split{grid-template-columns:1fr}}
  .ctrl-box{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:12px;margin-bottom:12px}
  .lbl{font-size:12px;font-weight:700;color:#334155;margin-bottom:5px;display:block}
  textarea,input[type=text],input[type=number],select{width:100%;padding:8px 10px;border:1px solid #cbd5e1;border-radius:7px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;background:#fff;color:#0f172a}
  textarea{height:175px;resize:vertical;margin-bottom:8px}
  .row2{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px}
  .row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:8px}
  .dropzone{border:2px dashed #94a3b8;border-radius:9px;padding:11px;text-align:center;font-size:12px;color:#475569;background:#f8fafc;cursor:pointer;margin-bottom:10px;transition:all .15s}
  .dropzone.over{border-color:#0f766e;background:#f0fdfa;color:#0f766e}
  .badges{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:12px}
  .badge{font-size:11.5px;font-weight:700;padding:4px 10px;border-radius:999px;background:#f1f5f9;border:1px solid #cbd5e1;color:#1e293b}
  .badge.ok{background:#dcfce7;border-color:#86efac;color:#166534}
  .badge.warn{background:#fef3c7;border-color:#fcd34d;color:#92400e}
  .badge.bad{background:#fee2e2;border-color:#fca5a5;color:#991b1b}
  .badge.info{background:#e0f2fe;border-color:#7dd3fc;color:#075985}
  .svg-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;margin-bottom:14px}
  .svg-card{border:1px solid #e2e8f0;border-radius:10px;padding:10px;background:#fff}
  .svg-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:8px}
  .svg-hdr span{font-size:12px;font-weight:700;color:#334155}
  .svg-stage{overflow:auto;text-align:center}
  .toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
  .tbl-wrap{overflow:auto;border:1px solid #e2e8f0;border-radius:9px;max-height:360px}
  table{width:100%;border-collapse:collapse;font-size:12px}
  th,td{text-align:left;padding:7px 9px;border-bottom:1px solid #e2e8f0;white-space:nowrap}
  th{background:#f8fafc;font-weight:700;color:#334155;position:sticky;top:0}
  tr.hi{background:#f0fdfa}
  tr.bad-row{background:#fef2f2}
  .err-msg{background:#fef2f2;border:1px solid #fca5a5;color:#991b1b;padding:8px 12px;border-radius:8px;font-size:12px;margin-bottom:10px;display:none}
  #svg-tip{position:fixed;display:none;pointer-events:none;background:#0f172a;color:#f8fafc;padding:6px 10px;border-radius:6px;font-size:11.5px;z-index:9999;max-width:360px;box-shadow:0 4px 12px rgba(0,0,0,.22)}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1 data-en="lownbo — Low-N Protein Engineering Bayesian Optimization Workbench" data-ja="lownbo — 少サンプルタンパク質工学 ベイズ最適化ワークベンチ">lownbo — Low-N Protein Engineering Bayesian Optimization Workbench</h1>
      <div class="sub" data-en="Space-filling guardrails, LOO-R² feature gates, ParEGO multi-objective, calibration &amp; Wave-2 recombination (Pyodide WASM + Mode B HTML)." data-ja="少サンプル空間充填ガード・LOO-R²特徴量ゲート・ParEGO多目的最適化・較正評価・第2波組換え設計（Pyodide WASM ＋ モードB 単一HTML保存）。">Space-filling guardrails, LOO-R² feature gates, ParEGO multi-objective, calibration &amp; Wave-2 recombination (Pyodide WASM + Mode B HTML).</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <span class="pill" id="wasm-pill" data-en="⚡ Instant Demo Ready (Loading Pyodide + scikit-learn...)" data-ja="⚡ 即時デモ表示中（Pyodide + scikit-learn 読込中...）">⚡ Instant Demo Ready (Loading Pyodide + scikit-learn...)</span>
      <button class="btn pri" onclick="exportModeB()" data-en="⬇ Export Offline HTML (Mode B)" data-ja="⬇ 単一HTML保存（モードB）">⬇ Export Offline HTML (Mode B)</button>
      <a class="btn dark" href="https://github.com/polyketide/lownbo" target="_blank" rel="noopener">GitHub</a>
      <button class="btn dark act" id="b-en" onclick="setLang('en')">EN</button>
      <button class="btn dark" id="b-ja" onclick="setLang('ja')">日本語</button>
    </div>
  </div>

  <div class="tabs">
    <button class="tab act" id="tab-btn-1" onclick="switchTab(1)" data-en="1. Round Suggestion &amp; Learnability Gate" data-ja="1. ラウンド提案 &amp; 学習可能性ゲート">1. Round Suggestion &amp; Learnability Gate</button>
    <button class="tab" id="tab-btn-2" onclick="switchTab(2)" data-en="2. Multi-Objective ParEGO" data-ja="2. 多目的最適化 ParEGO">2. Multi-Objective ParEGO</button>
    <button class="tab" id="tab-btn-3" onclick="switchTab(3)" data-en="3. Calibration &amp; Regional Triage" data-ja="3. モデル較正 &amp; 領域トリアージ">3. Calibration &amp; Regional Triage</button>
    <button class="tab" id="tab-btn-4" onclick="switchTab(4)" data-en="4. Two-Wave Recombination" data-ja="4. 第2波・領域組換え設計">4. Two-Wave Recombination</button>
  </div>

  <!-- TAB 1 -->
  <div id="tab-panel-1" class="panel">
    <div id="t1-err" class="err-msg"></div>
    <div class="split">
      <div>
        <div class="dropzone" id="t1-drop" data-en="📂 Drop campaign .json or .csv here (or click to browse)" data-ja="📂 キャンペーン .json / .csv をドロップ（またはクリックして選択）">📂 Drop campaign .json or .csv here (or click to browse)</div>
        <input type="file" id="t1-file" accept=".json,.csv,.txt" style="display:none">
        <div class="toolbar">
          <button class="btn sm" onclick="loadT1Preset('demo')" data-en="Demo (N=12)" data-ja="デモ (N=12)">Demo (N=12)</button>
          <button class="btn sm" onclick="loadT1Preset('lown')" data-en="Test N&lt;5 Guard" data-ja="N&lt;5 ガード検証">Test N&lt;5 Guard</button>
          <button class="btn sm" onclick="loadT1Preset('zerovar')" data-en="Test Zero-Var Guard" data-ja="分散ゼロ検証">Test Zero-Var Guard</button>
        </div>
        <div class="ctrl-box">
          <div class="row3">
            <div><label class="lbl" data-en="Batch k" data-ja="バッチ数 k">Batch k</label><input type="number" id="t1-k" value="4" min="1" max="50"></div>
            <div><label class="lbl" data-en="Acquisition" data-ja="獲得関数">Acquisition</label><select id="t1-acq"><option value="ei">EI</option><option value="ucb">UCB</option></select></div>
            <div><label class="lbl" data-en="Objective" data-ja="最適化方向">Objective</label><select id="t1-obj"><option value="maximize">maximize</option><option value="minimize">minimize</option></select></div>
          </div>
          <div class="row2">
            <div><label class="lbl" data-en="EI exploration ξ" data-ja="EI 探索パラメータ ξ">EI exploration ξ</label><input type="number" id="t1-xi" value="0.01" step="0.01" min="0"></div>
            <div><label class="lbl" data-en="Feature Blocks (JSON, optional)" data-ja="特徴量ブロック (JSON・任意)">Feature Blocks (JSON, optional)</label><input type="text" id="t1-blocks" value=""></div>
          </div>
          <label class="lbl" data-en="Campaign JSON or CSV (id, y, f0..fn):" data-ja="キャンペーン JSON または CSV (id, y, f0..fn):">Campaign JSON or CSV (id, y, f0..fn):</label>
          <textarea id="t1-input"></textarea>
          <button class="btn pri" style="width:100%" onclick="runTab1()" data-en="▶ Run GP Suggestion &amp; LOO-R² Gate" data-ja="▶ GP提案 &amp; LOO-R² ゲートを実行">▶ Run GP Suggestion &amp; LOO-R² Gate</button>
        </div>
      </div>
      <div>
        <div class="badges" id="t1-badges"></div>
        <div class="toolbar">
          <button class="btn sm" onclick="dlFile('t1_csv')" data-en="⬇ Export CSV" data-ja="⬇ CSV保存">⬇ Export CSV</button>
          <button class="btn sm pri" onclick="exportModeB(1)" data-en="⬇ Export Offline HTML (Mode B)" data-ja="⬇ 単一HTML保存（モードB）">⬇ Export Offline HTML (Mode B)</button>
        </div>
        <div class="svg-grid">
          <div class="svg-card">
            <div class="svg-hdr"><span data-en="LOO-R² Feature Ablation" data-ja="LOO-R² 特徴量アブレーション">LOO-R² Feature Ablation</span><button class="btn sm" onclick="dlSvg('t1_ablation')" data-en="⬇ SVG" data-ja="⬇ SVG">⬇ SVG</button></div>
            <div class="svg-stage" id="t1-svg-ablation"></div>
          </div>
          <div class="svg-card">
            <div class="svg-hdr"><span data-en="Predicted Mean vs Uncertainty" data-ja="予測平均 vs 不確実性">Predicted Mean vs Uncertainty</span><button class="btn sm" onclick="dlSvg('t1_scatter')" data-en="⬇ SVG" data-ja="⬇ SVG">⬇ SVG</button></div>
            <div class="svg-stage" id="t1-svg-scatter"></div>
          </div>
        </div>
        <div class="tbl-wrap" id="t1-table"></div>
      </div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab-panel-2" class="panel" style="display:none">
    <div id="t2-err" class="err-msg"></div>
    <div class="split">
      <div>
        <div class="dropzone" id="t2-drop" data-en="📂 Drop multi-objective .json or .csv here" data-ja="📂 多目的データ .json / .csv をドロップ">📂 Drop multi-objective .json or .csv here</div>
        <input type="file" id="t2-file" accept=".json,.csv,.txt" style="display:none">
        <div class="ctrl-box">
          <div class="row2">
            <div><label class="lbl" data-en="Batch k" data-ja="バッチ数 k">Batch k</label><input type="number" id="t2-k" value="4" min="1" max="50"></div>
            <div><label class="lbl" data-en="Dirichlet Seed" data-ja="重み乱数シード">Dirichlet Seed</label><input type="number" id="t2-seed" value="7" min="0" max="9999"></div>
          </div>
          <div class="row2">
            <div><label class="lbl" data-en="Objective 1" data-ja="目的関数 1">Objective 1</label><input type="text" id="t2-o1" value="activity"></div>
            <div><label class="lbl" data-en="Objective 2" data-ja="目的関数 2">Objective 2</label><input type="text" id="t2-o2" value="stability"></div>
          </div>
          <label class="lbl" data-en="Multi-Objective JSON or CSV:" data-ja="多目的データ JSON または CSV:">Multi-Objective JSON or CSV:</label>
          <textarea id="t2-input" style="height:220px"></textarea>
          <button class="btn pri" style="width:100%" onclick="runTab2()" data-en="▶ Run ParEGO Scalarization" data-ja="▶ ParEGO 多目的最適化を実行">▶ Run ParEGO Scalarization</button>
        </div>
      </div>
      <div>
        <div class="badges" id="t2-badges"></div>
        <div class="toolbar">
          <button class="btn sm" onclick="dlFile('t2_csv')" data-en="⬇ Export CSV" data-ja="⬇ CSV保存">⬇ Export CSV</button>
          <button class="btn sm pri" onclick="exportModeB(2)" data-en="⬇ Export Offline HTML (Mode B)" data-ja="⬇ 単一HTML保存（モードB）">⬇ Export Offline HTML (Mode B)</button>
        </div>
        <div class="svg-card" style="margin-bottom:14px">
          <div class="svg-hdr"><span data-en="2D Pareto Frontier &amp; ParEGO Top-k" data-ja="2D パレート境界 &amp; ParEGO 提案候補">2D Pareto Frontier &amp; ParEGO Top-k</span><button class="btn sm" onclick="dlSvg('t2_pareto')" data-en="⬇ SVG" data-ja="⬇ SVG">⬇ SVG</button></div>
          <div class="svg-stage" id="t2-svg-pareto"></div>
        </div>
        <div class="tbl-wrap" id="t2-table"></div>
      </div>
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="tab-panel-3" class="panel" style="display:none">
    <div id="t3-err" class="err-msg"></div>
    <div class="split">
      <div>
        <div class="ctrl-box">
          <div class="dropzone" id="t3-cal-drop" data-en="📂 Drop calibration .json or .csv (predicted, measured)" data-ja="📂 較正データ .json / .csv (predicted, measured) をドロップ">📂 Drop calibration .json or .csv (predicted, measured)</div>
          <input type="file" id="t3-cal-file" accept=".json,.csv,.txt" style="display:none">
          <label class="lbl" data-en="Calibration Pairs JSON / CSV:" data-ja="予測 vs 実測ペア JSON / CSV:">Calibration Pairs JSON / CSV:</label>
          <textarea id="t3-cal-input" style="height:120px"></textarea>
        </div>
        <div class="ctrl-box">
          <div class="dropzone" id="t3-tri-drop" data-en="📂 Drop regional triage .json or .csv" data-ja="📂 領域トリアージ .json / .csv をドロップ">📂 Drop regional triage .json or .csv</div>
          <input type="file" id="t3-tri-file" accept=".json,.csv,.txt" style="display:none">
          <div class="row2">
            <div><label class="lbl" data-en="WT Stability" data-ja="WT 安定性">WT Stability</label><input type="number" id="t3-wt" value="48.0" step="0.5"></div>
            <div><label class="lbl" data-en="Activity Floor" data-ja="活性下限比">Activity Floor</label><input type="number" id="t3-act" value="0.70" step="0.05"></div>
          </div>
          <div class="row2">
            <div><label class="lbl" data-en="Min Soluble Frac" data-ja="最小可溶率">Min Soluble Frac</label><input type="number" id="t3-sol" value="0.40" step="0.05"></div>
            <div><label class="lbl" data-en="Min Fold Gain" data-ja="最小安定性倍率">Min Fold Gain</label><input type="number" id="t3-gain" value="1.15" step="0.05"></div>
          </div>
          <label class="lbl" data-en="Wave-1 Regional Variants JSON / CSV:" data-ja="第1波・領域バリアント JSON / CSV:">Wave-1 Regional Variants JSON / CSV:</label>
          <textarea id="t3-tri-input" style="height:145px"></textarea>
          <button class="btn pri" style="width:100%" onclick="runTab3()" data-en="▶ Run Calibration &amp; Regional Triage" data-ja="▶ モデル較正 &amp; 領域トリアージを実行">▶ Run Calibration &amp; Regional Triage</button>
        </div>
      </div>
      <div>
        <div class="badges" id="t3-badges"></div>
        <div class="toolbar">
          <button class="btn sm" onclick="dlFile('t3_csv')" data-en="⬇ Export Triage CSV" data-ja="⬇ トリアージCSV保存">⬇ Export Triage CSV</button>
          <button class="btn sm" onclick="sendWinnersToTab4()" data-en="Send Surviving Winners to Tab 4 →" data-ja="通過勝者をタブ4へ送る →">Send Surviving Winners to Tab 4 →</button>
          <button class="btn sm pri" onclick="exportModeB(3)" data-en="⬇ Export Offline HTML (Mode B)" data-ja="⬇ 単一HTML保存（モードB）">⬇ Export Offline HTML (Mode B)</button>
        </div>
        <div class="svg-grid">
          <div class="svg-card">
            <div class="svg-hdr"><span data-en="Predicted vs Measured Calibration" data-ja="予測値 vs 実測値 キャリブレーション">Predicted vs Measured Calibration</span><button class="btn sm" onclick="dlSvg('t3_cal')" data-en="⬇ SVG" data-ja="⬇ SVG">⬇ SVG</button></div>
            <div class="svg-stage" id="t3-svg-cal"></div>
          </div>
          <div class="svg-card">
            <div class="svg-hdr"><span data-en="Regional Hit-Rate &amp; Enrichment" data-ja="領域別ヒット率 &amp; 濃縮倍率">Regional Hit-Rate &amp; Enrichment</span><button class="btn sm" onclick="dlSvg('t3_triage')" data-en="⬇ SVG" data-ja="⬇ SVG">⬇ SVG</button></div>
            <div class="svg-stage" id="t3-svg-triage"></div>
          </div>
        </div>
        <div class="tbl-wrap" id="t3-table"></div>
      </div>
    </div>
  </div>

  <!-- TAB 4 -->
  <div id="tab-panel-4" class="panel" style="display:none">
    <div id="t4-err" class="err-msg"></div>
    <div class="split">
      <div>
        <div class="dropzone" id="t4-drop" data-en="📂 Drop winners .json/.csv or WT .fasta here" data-ja="📂 勝者リスト .json/.csv または WT .fasta をドロップ">📂 Drop winners .json/.csv or WT .fasta here</div>
        <input type="file" id="t4-file" accept=".json,.csv,.fasta,.fa,.txt" style="display:none">
        <div class="toolbar">
          <button class="btn sm" onclick="loadT4Preset('demo')" data-en="Load Clean Winners" data-ja="正常勝者デモ">Load Clean Winners</button>
          <button class="btn sm" onclick="loadT4Preset('conflict')" data-en="Test WT-Mismatch &amp; Conflict" data-ja="WT不一致・競合テスト">Test WT-Mismatch &amp; Conflict</button>
        </div>
        <div class="ctrl-box">
          <label class="lbl" data-en="WT Protein Sequence (FASTA or raw 1-letter AA):" data-ja="野生型 (WT) アミノ酸配列 (FASTA または1文字配列):">WT Protein Sequence (FASTA or raw 1-letter AA):</label>
          <textarea id="t4-wt" style="height:82px"></textarea>
          <div class="row2">
            <div><label class="lbl" data-en="WT Stability" data-ja="WT 安定性">WT Stability</label><input type="number" id="t4-wt-stab" value="48.0" step="0.5"></div>
            <div><label class="lbl" data-en="Measured Wave-2 (JSON, optional)" data-ja="第2波実測値 (JSON・任意)">Measured Wave-2 (JSON, optional)</label><input type="text" id="t4-meas"></div>
          </div>
          <label class="lbl" data-en="Winning Single-Mutants (JSON or CSV: id, region, mutations, fold_over_wt):" data-ja="勝者一重変異体リスト (JSON / CSV: id, region, mutations, fold_over_wt):">Winning Single-Mutants (JSON or CSV: id, region, mutations, fold_over_wt):</label>
          <textarea id="t4-winners" style="height:150px"></textarea>
          <button class="btn pri" style="width:100%" onclick="runTab4()" data-en="▶ Generate Conflict-Checked Combinations" data-ja="▶ 競合チェック済・多重変異体を生成">▶ Generate Conflict-Checked Combinations</button>
        </div>
      </div>
      <div>
        <div class="badges" id="t4-badges"></div>
        <div class="toolbar">
          <button class="btn sm" onclick="dlFile('t4_fasta')" data-en="⬇ Download FASTA" data-ja="⬇ FASTA保存">⬇ Download FASTA</button>
          <button class="btn sm" onclick="dlFile('t4_csv')" data-en="⬇ Download CSV" data-ja="⬇ CSV保存">⬇ Download CSV</button>
          <button class="btn sm pri" onclick="exportModeB(4)" data-en="⬇ Export Offline HTML (Mode B)" data-ja="⬇ 単一HTML保存（モードB）">⬇ Export Offline HTML (Mode B)</button>
        </div>
        <div class="svg-card" style="margin-bottom:14px">
          <div class="svg-hdr"><span data-en="Wave-2 Multiplicative Expectation vs Observed Fold" data-ja="第2波：乗法的予測倍率 vs 実測倍率">Wave-2 Multiplicative Expectation vs Observed Fold</span><button class="btn sm" onclick="dlSvg('t4_recomb')" data-en="⬇ SVG" data-ja="⬇ SVG">⬇ SVG</button></div>
          <div class="svg-stage" id="t4-svg-recomb"></div>
        </div>
        <div class="tbl-wrap" id="t4-table"></div>
      </div>
    </div>
  </div>
</div>
<div id="svg-tip"></div>

<script>
const VFS = __VFS_JSON__;
const DEMOS = __DEMOS_JSON__;
const INIT = __INIT_JSON__;

let LANG = 'en';
let ACTIVE_TAB = 1;
let pyReady = null;
const STATE = {
  1: { en: INIT.t1_en, ja: INIT.t1_ja },
  2: { en: INIT.t2_en, ja: INIT.t2_ja },
  3: { en: INIT.t3_en, ja: INIT.t3_ja },
  4: { en: INIT.t4_en, ja: INIT.t4_ja }
};

function esc(s){
  return String(s === null || s === undefined ? '' : s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function fmtAcq(v){
  if (v === null || v === undefined || v === '') return '-';
  const n = Number(v);
  if (!Number.isFinite(n)) return esc(v);
  if (n > 0 && n < 0.001) return n.toExponential(2);
  return String(n);
}

function getRes(tab){
  return STATE[tab][LANG] || STATE[tab].en || STATE[tab].ja;
}

function setLang(l){
  LANG = l;
  document.getElementById('b-en').classList.toggle('act', l==='en');
  document.getElementById('b-ja').classList.toggle('act', l==='ja');
  document.querySelectorAll('[data-en]').forEach(el => {
    const v = el.getAttribute('data-' + l);
    if (v !== null) el.textContent = v;
  });
  renderTab1();
  renderTab2();
  renderTab3();
  renderTab4();
}

function switchTab(n){
  ACTIVE_TAB = n;
  for (let i = 1; i <= 4; i++) {
    document.getElementById('tab-btn-' + i).classList.toggle('act', i === n);
    document.getElementById('tab-panel-' + i).style.display = (i === n) ? 'block' : 'none';
  }
}

function showErr(tab, msg){
  const el = document.getElementById('t' + tab + '-err');
  if (msg) {
    el.textContent = msg;
    el.style.display = 'block';
  } else {
    el.style.display = 'none';
  }
}

function renderTab1(){
  const d = getRes(1);
  if (!d || !d.ok) return;
  const fq = d.fq || {};
  const sb = d.sb || {};
  const sur = sb.surrogate || {};
  const isLowN = d.mode === 'space-filling';
  const nDrop = fq.n_constant_features_dropped || fq.n_constant_features || 0;
  const loo = fq.loo_r2;

  const b = [];
  b.push(`<span class="badge ${isLowN ? 'warn' : 'ok'}">${LANG==='ja' ? 'モード' : 'Mode'}: ${esc(d.mode)} (N=${d.n_obs}, Pool=${d.n_cands})</span>`);
  if (isLowN) {
    b.push(`<span class="badge warn">${LANG==='ja' ? '⚠️ N<5 / 分散ゼロ 空間充填ガード作動' : '⚠️ Low-N / Zero-Var Space-Filling Guard Active'}</span>`);
  }
  if (loo !== null && loo !== undefined) {
    const cls = loo > 0.5 ? 'ok' : (loo > 0 ? 'warn' : 'bad');
    b.push(`<span class="badge ${cls}">LOO-R² = ${Number(loo).toFixed(3)} (${esc(fq.verdict || '')})</span>`);
  } else {
    b.push(`<span class="badge warn">LOO-R²: ${LANG==='ja' ? '評価スキップ (N<5 または分散ゼロ)' : 'N/A (N<5 or zero-var)'}</span>`);
  }
  if (nDrop > 0) {
    b.push(`<span class="badge info">${LANG==='ja' ? '定数特徴量を自動除外' : 'Constant features stripped'}: ${nDrop}</span>`);
  } else {
    b.push(`<span class="badge">${LANG==='ja' ? '除外定数特徴量' : 'Stripped const dims'}: 0</span>`);
  }
  document.getElementById('t1-badges').innerHTML = b.join('');
  document.getElementById('t1-svg-ablation').innerHTML = d.svg_ablation || '';
  document.getElementById('t1-svg-scatter').innerHTML = d.svg_scatter || '';

  const rows = d.rows || [];
  let h = '<table><thead><tr><th>#</th><th>ID</th><th>' + (LANG==='ja'?'提案':'Batch') + '</th><th>μ</th><th>σ</th><th>Acq</th><th>' + (LANG==='ja'?'備考':'Note') + '</th></tr></thead><tbody>';
  rows.forEach((r, idx) => {
    const sel = idx < d.k;
    h += `<tr class="${sel ? 'hi' : ''}"><td>${idx+1}</td><td><b>${esc(r.id)}</b></td><td>${sel ? '★ Top-' + d.k : '-'}</td><td>${r.mu !== undefined ? r.mu : '-'}</td><td>${r.sigma !== undefined ? r.sigma : '-'}</td><td>${fmtAcq(r.acq)}</td><td>${esc(r.reason || (sel ? d.mode : 'pool'))}</td></tr>`;
  });
  h += '</tbody></table>';
  document.getElementById('t1-table').innerHTML = h;
}

function renderTab2(){
  const d = getRes(2);
  if (!d || !d.ok) return;
  const o1 = d.objectives[0], o2 = d.objectives[1];
  const w = d.weights || {};
  const sur = d.surrogate || {};
  const b = [];
  b.push(`<span class="badge ok">${LANG==='ja'?'ParEGO 重み':'ParEGO Weights'}: ${esc(o1)}=${w[o1]}, ${esc(o2)}=${w[o2]}</span>`);
  b.push(`<span class="badge info">${LANG==='ja'?'モード':'Mode'}: ${esc(d.mode)}</span>`);
  if (sur.loo_r2 !== null && sur.loo_r2 !== undefined) {
    b.push(`<span class="badge ${sur.predictive ? 'ok' : 'warn'}">Scalar LOO-R² = ${Number(sur.loo_r2).toFixed(3)}</span>`);
  }
  b.push(`<span class="badge">${LANG==='ja'?'パレート境界点数':'Pareto Front'}: ${(d.pareto_ids||[]).length}</span>`);
  document.getElementById('t2-badges').innerHTML = b.join('');
  document.getElementById('t2-svg-pareto').innerHTML = d.svg_pareto || '';

  const rows = d.rows || [];
  let h = `<table><thead><tr><th>#</th><th>ID</th><th>${LANG==='ja'?'提案':'Pick'}</th><th>Pred ${esc(o1)}</th><th>Pred ${esc(o2)}</th><th>ParEGO Acq</th></tr></thead><tbody>`;
  rows.forEach(r => {
    h += `<tr class="${r.selected ? 'hi' : ''}"><td>${r.rank}</td><td><b>${esc(r.id)}</b></td><td>${r.selected ? '★ Top' : '-'}</td><td>${r.mu1} ± ${r.sd1}</td><td>${r.mu2} ± ${r.sd2}</td><td>${r.acq !== null && r.acq !== undefined ? fmtAcq(r.acq) : esc(r.reason)}</td></tr>`;
  });
  h += '</tbody></table>';
  document.getElementById('t2-table').innerHTML = h;
}

function renderTab3(){
  const d = getRes(3);
  if (!d || !d.ok) return;
  const cal = d.cal || {};
  const tri = d.triage || {};
  const b = [];
  b.push(`<span class="badge ${cal.r2 > 0.5 ? 'ok' : (cal.r2 > 0 ? 'warn' : 'bad')}">R² = ${cal.r2}</span>`);
  b.push(`<span class="badge info">Pearson r = ${cal.pearson !== null ? cal.pearson : 'N/A'}</span>`);
  b.push(`<span class="badge info">Spearman ρ = ${d.spearman !== null ? d.spearman : 'N/A'}</span>`);
  b.push(`<span class="badge">RMSE = ${cal.rmse}</span>`);
  b.push(`<span class="badge ok">${LANG==='ja'?'通過領域':'Surviving'}: ${tri.n_regions_surviving}</span>`);
  b.push(`<span class="badge ${tri.n_regions_quarantined > 0 ? 'bad' : 'ok'}">${LANG==='ja'?'隔離領域':'Quarantined'}: ${tri.n_regions_quarantined}</span>`);
  document.getElementById('t3-badges').innerHTML = b.join('');
  document.getElementById('t3-svg-cal').innerHTML = d.svg_cal || '';
  document.getElementById('t3-svg-triage').innerHTML = d.svg_triage || '';

  const rows = d.triage_rows || [];
  let h = `<table><thead><tr><th>${LANG==='ja'?'領域':'Region'}</th><th>${LANG==='ja'?'状態':'Status'}</th><th>${LANG==='ja'?'可溶':'Soluble'}</th><th>${LANG==='ja'?'有効ヒット':'Viable'}</th><th>${LANG==='ja'?'勝者':'Winner'}</th><th>${LANG==='ja'?'倍率':'Best Fold'}</th><th>${LANG==='ja'?'理由 / 変異':'Note / Mutations'}</th></tr></thead><tbody>`;
  rows.forEach(r => {
    const surv = r.status === 'surviving';
    h += `<tr class="${surv ? 'hi' : 'bad-row'}"><td><b>${esc(r.region)}</b></td><td>${surv ? '✅ ' + (LANG==='ja'?'通過':'Surviving') : '⛔ ' + (LANG==='ja'?'隔離':'Quarantined')}</td><td>${r.n_soluble}/${r.n_tested} (${r.soluble_pct}%)</td><td>${r.n_viable}/${r.n_tested} (${r.hit_rate_pct}%)</td><td>${esc(r.winner_id || '-')}</td><td>${r.best_fold}x</td><td>${surv ? esc((r.mutations||[]).join(', ')) : esc(r.reason)}</td></tr>`;
  });
  h += '</tbody></table>';
  document.getElementById('t3-table').innerHTML = h;
}

function renderTab4(){
  const d = getRes(4);
  if (!d || !d.ok) return;
  const b = [];
  b.push(`<span class="badge info">WT: ${d.wt_len} aa</span>`);
  b.push(`<span class="badge ${d.n_wt_errors > 0 ? 'bad' : 'ok'}">${LANG==='ja'?'有効勝者':'Valid Winners'}: ${d.n_winners_valid}/${d.n_winners_total}</span>`);
  if (d.n_wt_errors > 0) b.push(`<span class="badge bad">⚠️ WT Mismatch / Syntax Errors: ${d.n_wt_errors}</span>`);
  if (d.n_conflicts > 0) b.push(`<span class="badge bad">⚠️ Same-Position Conflicts: ${d.n_conflicts}</span>`);
  b.push(`<span class="badge ok">${LANG==='ja'?'有効多重変異体':'Valid Combos'}: ${d.n_valid_combos}</span>`);
  document.getElementById('t4-badges').innerHTML = b.join('');
  document.getElementById('t4-svg-recomb').innerHTML = d.svg_recomb || '';

  let h = '';
  if (d.n_wt_errors > 0) {
    h += '<table><thead><tr><th>Winner</th><th>Region</th><th>Mutations</th><th>WT Check</th></tr></thead><tbody>';
    (d.winner_checks || []).forEach(w => {
      h += `<tr class="${w.valid ? '' : 'bad-row'}"><td><b>${esc(w.id)}</b></td><td>${esc(w.region)}</td><td>${esc(w.mutations.join(', '))}</td><td>${w.valid ? '✅ OK' : '❌ ' + esc(w.errors.join('; '))}</td></tr>`;
    });
    h += '</tbody></table><br>';
  }
  h += `<table><thead><tr><th>Combo ID</th><th>${LANG==='ja'?'種別':'Kind'}</th><th>${LANG==='ja'?'変異':'Mutations'}</th><th>#</th><th>${LANG==='ja'?'予測倍率':'Exp Fold'}</th><th>${LANG==='ja'?'実測倍率':'Obs Fold'}</th><th>${LANG==='ja'?'エピスタシス':'Epistasis'}</th><th>${LANG==='ja'?'検証':'Status'}</th></tr></thead><tbody>`;
  (d.combos || []).forEach(c => {
    h += `<tr class="${c.valid ? 'hi' : 'bad-row'}"><td><b>${esc(c.combo_id)}</b></td><td>${esc(c.kind)}</td><td>${esc((c.mutations||[]).join(', '))}</td><td>${c.n_mutations}</td><td>${c.expected_additive_fold !== null ? c.expected_additive_fold + 'x' : '-'}</td><td>${c.observed_fold !== null ? c.observed_fold + 'x' : '-'}</td><td>${esc(c.epistasis_call || '-')}</td><td>${c.valid ? '✅ OK' : '⛔ ' + esc((c.errors||[]).join('; '))}</td></tr>`;
  });
  h += '</tbody></table>';
  document.getElementById('t4-table').innerHTML = h;
}

async function ensurePy(){
  if (pyReady) return pyReady;
  pyReady = (async () => {
    try {
      const s = document.createElement('script');
      s.src = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js';
      document.head.appendChild(s);
      await new Promise((res, rej) => { s.onload = res; s.onerror = rej; });
      const py = await loadPyodide();
      await py.loadPackage(['numpy', 'scipy', 'scikit-learn']);
      py.FS.mkdirTree('/app/lownbo');
      for (const [fn, content] of Object.entries(VFS)) {
        if (fn === 'lownbo_viz.py') {
          py.FS.writeFile('/app/lownbo_viz.py', content);
        } else {
          py.FS.writeFile('/app/lownbo/' + fn, content);
        }
      }
      await py.runPythonAsync("import sys; sys.path.insert(0, '/app'); import lownbo, lownbo_viz");
      const pill = document.getElementById('wasm-pill');
      pill.classList.add('ready');
      pill.setAttribute('data-en', '🟢 Pyodide Python 3.12 + scikit-learn Ready (0 bytes uploaded)');
      pill.setAttribute('data-ja', '🟢 Pyodide Python 3.12 + scikit-learn 稼働中（外部送信ゼロ）');
      pill.textContent = pill.getAttribute('data-' + LANG);
      return py;
    } catch (err) {
      const pill = document.getElementById('wasm-pill');
      pill.classList.add('err');
      pill.textContent = '⚠️ Pyodide Offline / Unavailable (Instant Demo Active)';
      pyReady = null;
      throw err;
    }
  })();
  return pyReady;
}

async function runTab1(){
  showErr(1, '');
  try {
    const py = await ensurePy();
    py.globals.set('_t1_raw', document.getElementById('t1-input').value);
    py.globals.set('_t1_k', parseInt(document.getElementById('t1-k').value || '4', 10));
    py.globals.set('_t1_acq', document.getElementById('t1-acq').value);
    py.globals.set('_t1_obj', document.getElementById('t1-obj').value);
    py.globals.set('_t1_xi', parseFloat(document.getElementById('t1-xi').value || '0.01'));
    py.globals.set('_t1_blk', document.getElementById('t1-blocks').value);
    const resEn = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab1(_t1_raw, _t1_k, _t1_acq, _t1_obj, _t1_xi, _t1_blk, 'en'))"));
    const resJa = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab1(_t1_raw, _t1_k, _t1_acq, _t1_obj, _t1_xi, _t1_blk, 'ja'))"));
    STATE[1] = { en: resEn, ja: resJa };
    renderTab1();
  } catch (e) {
    showErr(1, String(e));
  }
}

async function runTab2(){
  showErr(2, '');
  try {
    const py = await ensurePy();
    py.globals.set('_t2_raw', document.getElementById('t2-input').value);
    py.globals.set('_t2_k', parseInt(document.getElementById('t2-k').value || '4', 10));
    py.globals.set('_t2_seed', parseInt(document.getElementById('t2-seed').value || '7', 10));
    py.globals.set('_t2_o1', document.getElementById('t2-o1').value.trim() || 'activity');
    py.globals.set('_t2_o2', document.getElementById('t2-o2').value.trim() || 'stability');
    const resEn = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab2(_t2_raw, _t2_k, _t2_seed, _t2_o1, _t2_o2, 'en'))"));
    const resJa = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab2(_t2_raw, _t2_k, _t2_seed, _t2_o1, _t2_o2, 'ja'))"));
    STATE[2] = { en: resEn, ja: resJa };
    renderTab2();
  } catch (e) {
    showErr(2, String(e));
  }
}

async function runTab3(){
  showErr(3, '');
  try {
    const py = await ensurePy();
    py.globals.set('_t3_cal', document.getElementById('t3-cal-input').value);
    py.globals.set('_t3_tri', document.getElementById('t3-tri-input').value);
    py.globals.set('_t3_wt', parseFloat(document.getElementById('t3-wt').value || '48.0'));
    py.globals.set('_t3_act', parseFloat(document.getElementById('t3-act').value || '0.70'));
    py.globals.set('_t3_sol', parseFloat(document.getElementById('t3-sol').value || '0.40'));
    py.globals.set('_t3_gain', parseFloat(document.getElementById('t3-gain').value || '1.15'));
    const resEn = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab3(_t3_cal, _t3_tri, _t3_wt, _t3_act, _t3_sol, _t3_gain, 'en'))"));
    const resJa = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab3(_t3_cal, _t3_tri, _t3_wt, _t3_act, _t3_sol, _t3_gain, 'ja'))"));
    STATE[3] = { en: resEn, ja: resJa };
    renderTab3();
  } catch (e) {
    showErr(3, String(e));
  }
}

async function runTab4(){
  showErr(4, '');
  try {
    const py = await ensurePy();
    py.globals.set('_t4_wt', document.getElementById('t4-wt').value);
    py.globals.set('_t4_win', document.getElementById('t4-winners').value);
    py.globals.set('_t4_stab', parseFloat(document.getElementById('t4-wt-stab').value || '48.0'));
    py.globals.set('_t4_meas', document.getElementById('t4-meas').value);
    const resEn = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab4(_t4_wt, _t4_win, _t4_stab, _t4_meas, 'en'))"));
    const resJa = JSON.parse(await py.runPythonAsync("import json, lownbo_viz; json.dumps(lownbo_viz.run_tab4(_t4_wt, _t4_win, _t4_stab, _t4_meas, 'ja'))"));
    STATE[4] = { en: resEn, ja: resJa };
    renderTab4();
  } catch (e) {
    showErr(4, String(e));
  }
}

function loadT1Preset(kind){
  if (kind === 'demo') {
    document.getElementById('t1-input').value = JSON.stringify(DEMOS.tab1_campaign, null, 2);
    document.getElementById('t1-blocks').value = JSON.stringify(DEMOS.tab1_blocks);
  } else if (kind === 'lown') {
    document.getElementById('t1-input').value = JSON.stringify(DEMOS.tab1_low_n, null, 2);
    document.getElementById('t1-blocks').value = JSON.stringify(DEMOS.tab1_blocks);
  } else if (kind === 'zerovar') {
    document.getElementById('t1-input').value = JSON.stringify(DEMOS.tab1_zero_var, null, 2);
    document.getElementById('t1-blocks').value = JSON.stringify(DEMOS.tab1_zero_var.blocks);
  }
  runTab1();
}

function loadT4Preset(kind){
  if (kind === 'demo') {
    document.getElementById('t4-wt').value = DEMOS.wt_seq;
    document.getElementById('t4-winners').value = JSON.stringify(DEMOS.tab4_winners, null, 2);
    document.getElementById('t4-meas').value = JSON.stringify(DEMOS.tab4_measured);
  } else if (kind === 'conflict') {
    document.getElementById('t4-wt').value = DEMOS.wt_seq;
    document.getElementById('t4-winners').value = JSON.stringify([
      { id: 'Bad_WT', region: 'active_site_bad', mutations: ['A18Y'], fold_over_wt: 1.45 },
      { id: 'H18Y', region: 'active_site', mutations: ['H18Y'], fold_over_wt: 1.479 },
      { id: 'H18W_conf', region: 'active_site_alt', mutations: ['H18W'], fold_over_wt: 1.30 },
      { id: 'L48F', region: 'substrate_tunnel', mutations: ['L48F'], fold_over_wt: 1.65 }
    ], null, 2);
    document.getElementById('t4-meas').value = '[]';
  }
  runTab4();
}

function sendWinnersToTab4(){
  const d = getRes(3);
  if (!d || !d.winners || !d.winners.length) return;
  document.getElementById('t4-winners').value = JSON.stringify(d.winners, null, 2);
  document.getElementById('t4-wt-stab').value = document.getElementById('t3-wt').value;
  switchTab(4);
  runTab4();
}

function triggerDownload(filename, content, mime){
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = filename;
  a.click();
}

function dlSvg(key){
  const map = {
    t1_ablation: [1, 'svg_ablation', 'lownbo_feature_ablation.svg'],
    t1_scatter: [1, 'svg_scatter', 'lownbo_acquisition_scatter.svg'],
    t2_pareto: [2, 'svg_pareto', 'lownbo_pareto_frontier.svg'],
    t3_cal: [3, 'svg_cal', 'lownbo_calibration.svg'],
    t3_triage: [3, 'svg_triage', 'lownbo_regional_triage.svg'],
    t4_recomb: [4, 'svg_recomb', 'lownbo_recombination.svg']
  };
  const [tab, prop, fn] = map[key];
  const svg = getRes(tab)[prop] || '';
  triggerDownload(fn, svg, 'image/svg+xml');
}

function dlFile(key){
  if (key === 't1_csv') triggerDownload('lownbo_round_suggestions.csv', getRes(1).csv || '', 'text/csv');
  if (key === 't2_csv') triggerDownload('lownbo_parego_suggestions.csv', getRes(2).csv || '', 'text/csv');
  if (key === 't3_csv') triggerDownload('lownbo_regional_triage.csv', getRes(3).csv || '', 'text/csv');
  if (key === 't4_csv') triggerDownload('lownbo_wave2_recombination.csv', getRes(4).csv || '', 'text/csv');
  if (key === 't4_fasta') triggerDownload('lownbo_wave2_variants.fasta', getRes(4).fasta || '', 'text/plain');
}

async function exportModeB(tabOverride){
  const tab = tabOverride || ACTIVE_TAB;
  const titles = {
    1: ['Round Suggestion & Feature Learnability Gate Report', 'ラウンド提案 & 特徴量学習可能性レポート'],
    2: ['Multi-Objective ParEGO Frontier Report', '多目的最適化 ParEGO パレートレポート'],
    3: ['Model Calibration & Regional Triage Report', 'モデル較正 & 領域トリアージレポート'],
    4: ['Two-Wave Regional Recombination Report', '第2波・領域組換え設計レポート']
  };
  const d = getRes(tab);
  const badgesHtml = document.getElementById('t' + tab + '-badges').innerHTML;
  const tableHtml = document.getElementById('t' + tab + '-table').innerHTML;
  let svgsHtml = '';
  if (tab === 1) svgsHtml = `<div class="svg-box">${d.svg_ablation}</div><div class="svg-box">${d.svg_scatter}</div>`;
  if (tab === 2) svgsHtml = `<div class="svg-box">${d.svg_pareto}</div>`;
  if (tab === 3) svgsHtml = `<div class="svg-box">${d.svg_cal}</div><div class="svg-box">${d.svg_triage}</div>`;
  if (tab === 4) svgsHtml = `<div class="svg-box">${d.svg_recomb}</div>`;

  const [ten, tja] = titles[tab];
  let htmlStr = '';
  try {
    const py = await ensurePy();
    py.globals.set('_mb_tab', String(tab));
    py.globals.set('_mb_ten', ten);
    py.globals.set('_mb_tja', tja);
    py.globals.set('_mb_bdg', badgesHtml);
    py.globals.set('_mb_svg', svgsHtml);
    py.globals.set('_mb_tbl', tableHtml);
    py.globals.set('_mb_lng', LANG);
    htmlStr = await py.runPythonAsync("import lownbo_viz; lownbo_viz.render_mode_b_html(_mb_tab, _mb_ten, _mb_tja, _mb_bdg, _mb_svg, _mb_tbl, _mb_lng)");
  } catch (_) {
    htmlStr = `<!doctype html><html lang="${LANG}"><head><meta charset="utf-8"><link rel="icon" href="data:,"><title>${esc(ten)}</title><style>body{font-family:sans-serif;padding:20px;background:#f8fafc}table{border-collapse:collapse;width:100%}th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:left}</style></head><body><h1>${esc(LANG==='ja'?tja:ten)}</h1><div>${badgesHtml}</div><div>${svgsHtml}</div><div>${tableHtml}</div></body></html>`;
  }
  triggerDownload(`lownbo_tab${tab}_mode_b_report.html`, htmlStr, 'text/html');
}

function wireDrop(dropId, fileId, targetId, cb){
  const dz = document.getElementById(dropId);
  const fi = document.getElementById(fileId);
  dz.addEventListener('click', () => fi.click());
  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('over'));
  const handle = file => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const txt = String(reader.result || '');
      if (targetId === 't4-auto') {
        const t = txt.trim();
        if (t.startsWith('>')) {
          document.getElementById('t4-wt').value = t;
        } else {
          document.getElementById('t4-winners').value = t;
        }
      } else {
        document.getElementById(targetId).value = txt;
        if (targetId === 't1-input') document.getElementById('t1-blocks').value = '';
      }
      cb();
    };
    reader.readAsText(file);
  };
  dz.addEventListener('drop', e => {
    e.preventDefault(); dz.classList.remove('over');
    handle(e.dataTransfer.files[0]);
  });
  fi.addEventListener('change', () => { handle(fi.files[0]); fi.value = ''; });
}

function initInputs(){
  document.getElementById('t1-input').value = JSON.stringify(DEMOS.tab1_campaign, null, 2);
  document.getElementById('t1-blocks').value = JSON.stringify(DEMOS.tab1_blocks);
  document.getElementById('t2-input').value = JSON.stringify(DEMOS.tab2_demo, null, 2);
  document.getElementById('t3-cal-input').value = JSON.stringify(DEMOS.tab3_cal, null, 2);
  document.getElementById('t3-tri-input').value = JSON.stringify(DEMOS.tab3_triage, null, 2);
  document.getElementById('t4-wt').value = DEMOS.wt_seq;
  document.getElementById('t4-winners').value = JSON.stringify(DEMOS.tab4_winners, null, 2);
  document.getElementById('t4-meas').value = JSON.stringify(DEMOS.tab4_measured);

  wireDrop('t1-drop', 't1-file', 't1-input', runTab1);
  wireDrop('t2-drop', 't2-file', 't2-input', runTab2);
  wireDrop('t3-cal-drop', 't3-cal-file', 't3-cal-input', runTab3);
  wireDrop('t3-tri-drop', 't3-tri-file', 't3-tri-input', runTab3);
  wireDrop('t4-drop', 't4-file', 't4-auto', runTab4);
}

const tip = document.getElementById('svg-tip');
document.addEventListener('mousemove', e => {
  const t = e.target.closest ? e.target.closest('.tip-target') : null;
  if (t) {
    tip.textContent = t.getAttribute('data-tip') || '';
    tip.style.display = 'block';
    tip.style.left = Math.min(window.innerWidth - 280, e.clientX + 12) + 'px';
    tip.style.top = (e.clientY + 14) + 'px';
  } else {
    tip.style.display = 'none';
  }
});

initInputs();
renderTab1();
renderTab2();
renderTab3();
renderTab4();
setTimeout(() => { ensurePy().catch(() => {}); }, 120);
</script>
</body>
</html>
"""


def build(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    viz = _load_viz_module()
    demos = _demo_datasets()

    t1_raw = json.dumps(demos["tab1_campaign"])
    t1_blk = json.dumps(demos["tab1_blocks"])
    t2_raw = json.dumps(demos["tab2_demo"])
    t3_cal = json.dumps(demos["tab3_cal"])
    t3_tri = json.dumps(demos["tab3_triage"])
    t4_win = json.dumps(demos["tab4_winners"])
    t4_meas = json.dumps(demos["tab4_measured"])

    init_state = {
        "t1_en": viz.run_tab1(t1_raw, 4, "ei", "maximize", 0.01, t1_blk, "en"),
        "t1_ja": viz.run_tab1(t1_raw, 4, "ei", "maximize", 0.01, t1_blk, "ja"),
        "t2_en": viz.run_tab2(t2_raw, 4, 7, "activity", "stability", "en"),
        "t2_ja": viz.run_tab2(t2_raw, 4, 7, "activity", "stability", "ja"),
        "t3_en": viz.run_tab3(t3_cal, t3_tri, 48.0, 0.70, 0.40, 1.15, "en"),
        "t3_ja": viz.run_tab3(t3_cal, t3_tri, 48.0, 0.70, 0.40, 1.15, "ja"),
        "t4_en": viz.run_tab4(demos["wt_seq"], t4_win, 48.0, t4_meas, "en"),
        "t4_ja": viz.run_tab4(demos["wt_seq"], t4_win, 48.0, t4_meas, "ja"),
    }

    pkg_files = {p.name: p.read_text(encoding="utf-8") for p in sorted((REPO / "lownbo").glob("*.py"))}
    pkg_files["lownbo_viz.py"] = _VIZ_PY

    vfs_json = json.dumps(pkg_files).replace("</", r"<\/")
    demos_json = json.dumps(demos).replace("</", r"<\/")
    init_json = json.dumps(init_state).replace("</", r"<\/")

    html_out = (
        _HTML_TEMPLATE
        .replace("__VFS_JSON__", vfs_json)
        .replace("__DEMOS_JSON__", demos_json)
        .replace("__INIT_JSON__", init_json)
    )
    (out_dir / "index.html").write_text(html_out, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the 4-tab Low-N Protein Engineering BO Workbench.")
    ap.add_argument("--out", type=Path, default=Path("./site"), help="Output directory (default: ./site)")
    args = ap.parse_args()
    build(args.out)
    print(f"Built lownbo 4-tab workbench at {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
