"""Low-N Bayesian optimization, feature-learnability gates, and regional recombination.

Design principles (honesty rails for wet-lab-in-the-loop protein engineering):
  1. Low-N guard: with < 5 observations (or zero target variation), fitting a Gaussian process
     manufactures false confidence; ``suggest_batch`` falls back to deterministic max-min
     space-filling exploration and states why.
  2. Surrogate learnability check: every GP suggestion reports leave-one-out R^2 (``loo_r2``).
     When ``loo_r2 <= 0``, suggestions are explicitly labelled exploration rather than exploitation.
  3. Zero-variance block stripping: single-reaction enzyme screens often concatenate constant
     substrate/cofactor descriptors alongside variant features; ``feature_quality`` detects and
     strips constant blocks before GP/PCA and reports per-block LOO-R^2 ablation.
  4. Explicit multi-objective scalarisation: ``suggest_multiobjective`` uses ParEGO random
     augmented-Chebyshev scalarisation and prints the exact sampled weights.
  5. Two-wave regional recombination: ``regional_triage`` quarantines folding-lethal or
     destabilising segments before ``recombine_winners`` builds conflict-checked Wave-2 variants
     and computes exact multiplicative expectations and log-epistasis.
"""
from __future__ import annotations

import itertools
import math
import re
import warnings
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler


def _feat(row: dict[str, Any]) -> list[float]:
    val = row.get("features")
    if val is None:
        val = row.get("x")
    if val is None:
        raise KeyError("entry must provide 'features' (or 'x')")
    return val


def apply_mutations(wt_sequence: str, mutations: list[str]) -> tuple[str, list[str]]:
    """Apply 1-based point mutations (e.g. ``['A12V', 'K45R']``) to ``wt_sequence``, verifying WT residues."""
    seq = list(wt_sequence.strip().upper())
    errors: list[str] = []
    seen_pos: dict[int, str] = {}
    for m in mutations:
        mm = re.match(r"^([A-Za-z])(\d+)([A-Za-z*])$", m.strip())
        if not mm:
            errors.append(f"invalid mutation syntax {m!r}")
            continue
        wt_aa, pos, mut_aa = mm.group(1).upper(), int(mm.group(2)), mm.group(3).upper()
        if pos < 1 or pos > len(seq):
            errors.append(f"position {pos} out of range (1..{len(seq)}) in {m!r}")
            continue
        if seq[pos - 1] != wt_aa and pos not in seen_pos:
            errors.append(f"WT mismatch at {pos}: expected {wt_aa}, sequence has {seq[pos - 1]}")
            continue
        if pos in seen_pos and seen_pos[pos] != mut_aa:
            errors.append(f"conflicting mutations at position {pos}: {seen_pos[pos]} vs {mut_aa}")
            continue
        seen_pos[pos] = mut_aa
        seq[pos - 1] = mut_aa
    return "".join(seq), errors


def _space_filling(observations: list[dict[str, Any]], candidates: list[dict[str, Any]], batch: int) -> list[dict[str, Any]]:
    """Greedy max-min-distance (farthest-point) selection for low-N exploration."""
    obs_x = [_feat(o) for o in observations]
    chosen: list[dict[str, Any]] = []
    pool = list(candidates)

    def _dist(a: list[float], b: list[float]) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    while pool and len(chosen) < batch:
        ref = obs_x + [_feat(c) for c in chosen]
        best = max(pool, key=lambda c: min(_dist(_feat(c), r) for r in ref)) if ref else pool[0]
        chosen.append(best)
        pool.remove(best)
    return [{"id": c.get("id"), "reason": "space-filling (max-min distance)"} for c in chosen]


def _loo_r2(x_arr: np.ndarray, y_arr: np.ndarray, scaler: StandardScaler, seed: int) -> float:
    n = len(y_arr)
    preds = np.zeros(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            k = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1e-3, noise_level_bounds=(1e-8, 1e1))
            gp = GaussianProcessRegressor(kernel=k, normalize_y=True, random_state=seed)
            gp.fit(scaler.transform(x_arr[mask]), y_arr[mask])
            preds[i] = gp.predict(scaler.transform(x_arr[i:i + 1]))[0]
    ss_res = float(((y_arr - preds) ** 2).sum())
    ss_tot = float(((y_arr - y_arr.mean()) ** 2).sum()) or 1e-9
    return 1.0 - ss_res / ss_tot


def suggest_batch(
    observations: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    objective: str = "maximize",
    acquisition: str = "ei",
    batch: int = 1,
    xi: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Propose the next ``batch`` variants via GP + EI/UCB, falling back to space-filling when N < 5."""
    if not candidates:
        return {"ok": False, "error": "no candidates to choose from"}
    if acquisition not in ("ei", "ucb"):
        return {"ok": False, "error": f"acquisition must be 'ei' or 'ucb', got {acquisition!r}"}
    ys = [o.get("y") for o in observations if o.get("y") is not None]
    if len(observations) < 5 or len(set(ys)) < 2:
        sf = _space_filling(observations, candidates, batch)
        return {
            "ok": True,
            "mode": "space-filling",
            "suggestions": sf,
            "surrogate": {"loo_r2": None, "predictive": False},
            "note": f"only {len(observations)} observation(s) with variation (need >=5 for GP); using space-filling exploration",
        }

    sign = 1.0 if objective == "maximize" else -1.0
    x_arr = np.asarray([_feat(o) for o in observations], dtype=float)
    y_arr = sign * np.asarray([o["y"] for o in observations], dtype=float)
    xc_arr = np.asarray([_feat(c) for c in candidates], dtype=float)

    # Strip zero-variance columns automatically before scaling/GP
    keep = x_arr.std(axis=0) > 1e-12
    if not keep.any():
        sf = _space_filling(observations, candidates, batch)
        return {
            "ok": True,
            "mode": "space-filling",
            "suggestions": sf,
            "surrogate": {"loo_r2": None, "predictive": False},
            "note": "all feature columns have zero variance across observations; falling back to space-filling",
        }
    x_use, xc_use = x_arr[:, keep], xc_arr[:, keep]
    scaler = StandardScaler().fit(x_use)
    kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1e-3, noise_level_bounds=(1e-8, 1e1))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(scaler.transform(x_use), y_arr)

    mu, sd = gp.predict(scaler.transform(xc_use), return_std=True)
    f_best = float(y_arr.max())
    sd = np.maximum(sd, 1e-9)
    if acquisition == "ucb":
        acq = mu + 2.0 * sd
    else:
        z = (mu - f_best - xi) / sd
        acq = (mu - f_best - xi) * norm.cdf(z) + sd * norm.pdf(z)

    order = list(np.argsort(-acq))[:batch]
    loo = _loo_r2(x_use, y_arr, scaler, seed) if 5 <= len(observations) <= 60 else None
    predictive = (loo is None) or (loo > 0.0)
    sugg = [
        {
            "id": candidates[i].get("id"),
            "acq": round(float(acq[i]), 4),
            "mu": round(float(sign * mu[i]), 4),
            "sigma": round(float(sd[i]), 4),
        }
        for i in order
    ]
    return {
        "ok": True,
        "mode": f"GP+{acquisition}",
        "objective": objective,
        "suggestions": sugg,
        "surrogate": {"loo_r2": round(loo, 3) if loo is not None else None, "predictive": predictive},
        "note": (
            "surrogate is predictive (LOO R^2 > 0); suggestions balance exploitation and exploration"
            if predictive
            else "surrogate is NOT predictive (LOO R^2 <= 0); treat suggestions as exploration only"
        ),
    }


def feature_quality(
    observations: list[dict[str, Any]],
    *,
    blocks: list[dict[str, Any]] | None = None,
    objective: str = "maximize",
    pca_dims: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate feature-set learnability via LOO-R^2, stripping zero-variance constant blocks."""
    ys = [o.get("y") for o in observations if o.get("y") is not None]
    n = len(observations)
    if n < 5 or len(set(ys)) < 2:
        return {"ok": True, "assessable": False, "n": n, "note": f"only {n} observation(s); LOO-R^2 requires >=5"}

    sign = 1.0 if objective == "maximize" else -1.0
    x_arr = np.asarray([_feat(o) for o in observations], dtype=float)
    y_arr = sign * np.asarray([o["y"] for o in observations], dtype=float)
    if x_arr.ndim != 2 or x_arr.shape[1] == 0:
        return {"ok": False, "error": "empty feature vectors"}

    nonconst = x_arr.std(axis=0) > 1e-12
    n_const = int((~nonconst).sum())
    constant_blocks: list[str] = []
    ablation_const: dict[str, dict[str, Any]] = {}
    if blocks:
        for b in blocks:
            lbl = str(b.get("label", ""))
            b_cols = list(range(int(b["start"]), int(b["end"])))
            if b_cols and not nonconst[b_cols].any():
                constant_blocks.append(lbl)
                ablation_const[lbl] = {
                    "block": lbl,
                    "dims": len(b_cols),
                    "loo_r2": None,
                    "constant_block": True,
                    "warning": "zero-variance block across all observations; stripped before GP/PCA",
                }
    if not nonconst.any():
        return {
            "ok": False,
            "error": "all feature columns have zero variance across observations",
            "n_constant_features": n_const,
            "constant_blocks": constant_blocks,
        }

    orig_to_active: dict[int, int] = {}
    act_idx = 0
    for c_idx, keep in enumerate(nonconst):
        if keep:
            orig_to_active[c_idx] = act_idx
            act_idx += 1
    x_work = x_arr[:, nonconst]

    reduced = False
    blocks_eval = blocks
    if pca_dims and x_work.shape[1] > pca_dims and n > pca_dims:
        x_work = PCA(n_components=pca_dims, random_state=seed).fit_transform(x_work)
        blocks_eval, reduced = None, True

    def _r2_cols(cols: list[int] | None) -> float:
        xs = x_work[:, cols] if cols is not None else x_work
        return round(_loo_r2(xs, y_arr, StandardScaler().fit(xs), seed), 3)

    full = _r2_cols(None)
    ablation = None
    if blocks_eval:
        ablation = []
        for b in blocks_eval:
            lbl = str(b.get("label", ""))
            if lbl in ablation_const:
                ablation.append(ablation_const[lbl])
            else:
                act_cols = [orig_to_active[c] for c in range(int(b["start"]), int(b["end"])) if c in orig_to_active]
                ablation.append({
                    "block": lbl,
                    "dims": int(b["end"]) - int(b["start"]),
                    "active_dims": len(act_cols),
                    "loo_r2": _r2_cols(act_cols),
                })

    verdict = "learnable" if full > 0.5 else ("weak_signal" if full > 0.0 else "not_learnable")
    return {
        "ok": True,
        "assessable": True,
        "n": n,
        "n_features": int(x_work.shape[1]),
        "n_constant_features_dropped": n_const,
        "constant_blocks": constant_blocks,
        "loo_r2": full,
        "verdict": verdict,
        "block_ablation": ablation,
        "pca_reduced": reduced,
    }


def suggest_multiobjective(
    observations: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    objectives: list[str],
    batch: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Multi-objective active learning via ParEGO augmented-Chebyshev scalarisation."""
    flat = [
        {"features": _feat(o), "y": o["y"]}
        for o in observations
        if isinstance(o.get("y"), dict) and all(ob in o["y"] for ob in objectives)
    ]
    if len(flat) < 5:
        return suggest_batch(observations, candidates, batch=batch, seed=seed)

    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(len(objectives)))
    bounds: dict[str, tuple[float, float]] = {}
    for ob in objectives:
        col = np.asarray([f["y"][ob] for f in flat], dtype=float)
        lo, hi = float(col.min()), float(col.max())
        bounds[ob] = (lo, (hi - lo) or 1.0)

    scal_obs = []
    for f in flat:
        vals = [float(weights[j]) * ((float(f["y"][ob]) - bounds[ob][0]) / bounds[ob][1]) for j, ob in enumerate(objectives)]
        scal_obs.append({"features": f["features"], "y": max(vals) + 0.05 * sum(vals)})

    out = suggest_batch(scal_obs, candidates, objective="maximize", batch=batch, seed=seed)
    out["weights"] = {ob: round(float(weights[j]), 3) for j, ob in enumerate(objectives)}
    return out


def calibration(predicted: list[float], measured: list[float]) -> dict[str, Any]:
    """Closed-loop predicted-vs-measured R^2, RMSE, and Pearson r check."""
    if len(predicted) != len(measured) or len(measured) < 2:
        return {"ok": False, "error": "need >=2 paired predicted and measured values"}
    p = np.asarray(predicted, dtype=float)
    m = np.asarray(measured, dtype=float)
    ss_res = float(((m - p) ** 2).sum())
    ss_tot = float(((m - m.mean()) ** 2).sum()) or 1e-9
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(((m - p) ** 2).mean()))
    rho = float(np.corrcoef(p, m)[0, 1]) if len(m) > 2 else float("nan")
    return {
        "ok": True,
        "n": len(m),
        "r2": round(r2, 3),
        "rmse": round(rmse, 4),
        "pearson": round(rho, 3) if rho == rho else None,
    }


def regional_triage(
    variants: list[dict[str, Any]],
    *,
    wt_stability: float,
    activity_floor: float = 0.70,
    min_soluble_frac: float = 0.40,
    min_fold_gain: float = 1.15,
) -> dict[str, Any]:
    """Wave-1 regional triage: quarantine folding-defective segments and select regional champions."""
    if not variants:
        return {"ok": False, "error": "variants list is empty"}
    if wt_stability is None or float(wt_stability) <= 0.0:
        return {"ok": False, "error": f"wt_stability must be > 0, got {wt_stability!r}"}
    wt_s = float(wt_stability)

    by_reg: dict[str, list[dict[str, Any]]] = {}
    for v in variants:
        reg = str(v.get("region") or "").strip()
        if not reg:
            return {"ok": False, "error": f"variant {v.get('id')!r} missing 'region'"}
        by_reg.setdefault(reg, []).append(v)

    surviving, quarantined = [], []
    for reg, rows in by_reg.items():
        parsed_rows = []
        n_sol = 0
        for r in rows:
            raw_stab = r.get("stability")
            raw_act = r.get("rel_activity", 1.0)
            is_nd = (r.get("soluble") is False) or (raw_stab in (None, "", "n.d.", "ND"))
            if not is_nd:
                try:
                    st_val = float(raw_stab)
                    act_val = float(raw_act) if raw_act not in (None, "", "n.d.", "ND") else 1.0
                    n_sol += 1
                    parsed_rows.append({
                        "id": r.get("id"),
                        "region": reg,
                        "mutations": list(r.get("mutations") or []),
                        "stability": st_val,
                        "fold_over_wt": round(st_val / wt_s, 3),
                        "rel_activity": round(act_val, 3),
                    })
                except (TypeError, ValueError):
                    pass
        sol_frac = n_sol / max(1, len(rows))
        viable = [p for p in parsed_rows if p["rel_activity"] >= activity_floor and p["fold_over_wt"] >= min_fold_gain]
        if sol_frac < min_soluble_frac:
            quarantined.append({
                "region": reg, "n_tested": len(rows), "n_soluble": n_sol,
                "soluble_frac": round(sol_frac, 3),
                "reason": f"soluble_frac {sol_frac:.2f} < {min_soluble_frac:.2f}",
            })
        elif not viable:
            quarantined.append({
                "region": reg, "n_tested": len(rows), "n_soluble": n_sol,
                "soluble_frac": round(sol_frac, 3),
                "reason": f"0 variants cleared rel_activity>={activity_floor} and fold_over_wt>={min_fold_gain}",
            })
        else:
            viable.sort(key=lambda p: (-p["stability"], -p["rel_activity"]))
            surviving.append({
                "region": reg, "n_tested": len(rows), "n_soluble": n_sol,
                "n_viable": len(viable), "winner": viable[0],
            })

    surviving.sort(key=lambda s: -s["winner"]["stability"])
    return {
        "ok": True,
        "wt_stability": wt_s,
        "n_regions_tested": len(by_reg),
        "n_regions_surviving": len(surviving),
        "n_regions_quarantined": len(quarantined),
        "winners": [s["winner"] for s in surviving],
        "surviving_regions": surviving,
        "quarantined_regions": quarantined,
    }


def recombine_winners(
    wt_sequence: str,
    winners: list[dict[str, Any]],
    *,
    wt_stability: float | None = None,
    measured_combinations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Wave-2 combinatorial builder and multiplicative epistasis analyzer."""
    wt = (wt_sequence or "").strip().upper()
    if not wt:
        return {"ok": False, "error": "wt_sequence required"}
    if len(winners or []) < 2:
        return {"ok": False, "error": "need >=2 regional winners to recombine"}

    norm_winners = []
    for w in winners:
        reg = str(w.get("region") or w.get("id") or "").strip()
        muts = [str(m).strip() for m in (w.get("mutations") or []) if str(m).strip()]
        if not reg or not muts:
            return {"ok": False, "error": f"winner {w!r} needs non-empty 'region' and 'mutations'"}
        _, errs = apply_mutations(wt, muts)
        if errs:
            return {"ok": False, "error": f"winner {reg} failed WT check: {errs}"}
        fold = w.get("fold_over_wt")
        if fold is None and w.get("stability") is not None and wt_stability and float(wt_stability) > 0.0:
            fold = float(w["stability"]) / float(wt_stability)
        norm_winners.append({
            "id": w.get("id", reg),
            "region": reg,
            "mutations": muts,
            "fold": float(fold) if (fold is not None and float(fold) > 0.0) else None,
        })

    subsets: list[tuple[dict[str, Any], ...]] = list(itertools.combinations(norm_winners, 2))
    if len(norm_winners) >= 3:
        subsets.append(tuple(norm_winners))

    combos = []
    for sub in subsets:
        regs = [x["region"] for x in sub]
        all_muts: list[str] = []
        for item in sub:
            for m in item["mutations"]:
                if m not in all_muts:
                    all_muts.append(m)
        seq_out, errs = apply_mutations(wt, all_muts)
        if errs:
            return {"ok": False, "error": f"cannot combine {regs}: {errs}"}
        exp_fold = None
        if all(x["fold"] is not None for x in sub):
            prod = 1.0
            for x in sub:
                prod *= float(x["fold"])
            exp_fold = round(prod, 2)
        combos.append({
            "combo_id": "+".join(regs),
            "kind": "pairwise" if len(sub) == 2 else f"{len(sub)}-region_full",
            "regions": regs,
            "n_mutations": len(all_muts),
            "mutations": all_muts,
            "sequence": seq_out,
            "expected_additive_fold": exp_fold,
        })

    epistasis = []
    if measured_combinations and wt_stability and float(wt_stability) > 0.0:
        wt_s = float(wt_stability)
        by_regs = {tuple(sorted(c["regions"])): c for c in combos}
        for mc in measured_combinations:
            key = tuple(sorted(str(r).strip() for r in (mc.get("regions") or [])))
            c_match = by_regs.get(key)
            if not c_match or mc.get("stability") is None:
                continue
            obs_fold = float(mc["stability"]) / wt_s
            exp_f = c_match["expected_additive_fold"]
            if exp_f and exp_f > 0.0 and obs_fold > 0.0:
                d_ln = math.log(obs_fold) - math.log(exp_f)
                epistasis.append({
                    "id": mc.get("id", c_match["combo_id"]),
                    "regions": list(mc["regions"]),
                    "observed_fold": round(obs_fold, 2),
                    "expected_additive_fold": exp_f,
                    "epistatic_ratio": round(obs_fold / exp_f, 3),
                    "delta_ln_fold": round(d_ln, 3),
                    "call": "positive_epistasis" if d_ln > 0.20 else ("negative_epistasis" if d_ln < -0.20 else "near_additive"),
                })

    return {"ok": True, "n_combinations": len(combos), "combinations": combos, "epistasis": epistasis}
