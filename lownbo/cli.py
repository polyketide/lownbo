"""CLI and built-in self-test for lownbo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .core import calibration, feature_quality, recombine_winners, regional_triage, suggest_batch, suggest_multiobjective


def selftest(quiet: bool = False) -> int:
    ok = bad = 0
    log = (lambda *_: None) if quiet else print

    def gate(name: str, cond: bool) -> None:
        nonlocal ok, bad
        if cond:
            ok += 1
            log(f"  PASS  {name}")
        else:
            bad += 1
            log(f"  FAIL  {name}")

    log("== lownbo selftest ==")
    cands = [{"id": f"v{i}", "features": [float(i), float(i % 3)]} for i in range(12)]
    low_obs = [{"features": [0.0, 0.0], "y": 1.0}, {"features": [5.0, 1.0], "y": 2.0}]
    r_low = suggest_batch(low_obs, cands, batch=3)
    gate("low-N (<5) falls back to space-filling", r_low["ok"] and r_low["mode"] == "space-filling" and len(r_low["suggestions"]) == 3)

    rng = np.random.default_rng(42)
    xs = rng.uniform(-2.0, 2.0, size=(18, 3))
    const_lig = np.ones((18, 4)) * 0.75
    feats = np.hstack([xs, const_lig])
    ys = 3.0 * xs[:, 0] - 1.5 * (xs[:, 1] ** 2) + rng.normal(0.0, 0.1, size=18)
    obs = [{"features": feats[i].tolist(), "y": float(ys[i])} for i in range(18)]
    fq = feature_quality(
        obs,
        blocks=[
            {"label": "seq_descriptors", "start": 0, "end": 3},
            {"label": "const_ligand_smiles", "start": 3, "end": 7},
        ],
    )
    gate("feature_quality strips constant block & learns signal", fq["ok"] and fq["constant_blocks"] == ["const_ligand_smiles"] and fq["loo_r2"] > 0.5)

    pool = [{"id": f"cand_{i}", "features": [float(v) for v in row] + [0.75] * 4} for i, row in enumerate(rng.uniform(-2.0, 2.5, size=(20, 3)))]
    s_bo = suggest_batch(obs, pool, batch=3, acquisition="ei")
    gate("GP+EI returns predictive surrogate suggestions", s_bo["ok"] and s_bo["mode"] == "GP+ei" and s_bo["surrogate"]["predictive"] is True)

    mo_obs = [{"features": feats[i].tolist(), "y": {"activity": float(ys[i]), "stability": float(-xs[i, 2] ** 2)}} for i in range(12)]
    s_mo = suggest_multiobjective(mo_obs, pool, objectives=["activity", "stability"], batch=2, seed=7)
    gate("ParEGO multi-objective returns normalized weights", s_mo["ok"] and abs(sum(s_mo["weights"].values()) - 1.0) < 1e-2)

    cal = calibration([1.0, 2.0, 3.0, 4.0], [1.1, 1.9, 3.05, 3.95])
    gate("calibration R^2 > 0.98 on near-identity pair", cal["ok"] and cal["r2"] > 0.98)

    tri = regional_triage(
        [
            {"id": "R1_a", "region": "R1", "mutations": ["A2V"], "stability": 60.0, "rel_activity": 0.9},
            {"id": "R2_a", "region": "R2", "mutations": ["K5R"], "soluble": False, "stability": None},
            {"id": "R2_b", "region": "R2", "mutations": ["K5Q"], "soluble": False, "stability": "n.d."},
            {"id": "R3_a", "region": "R3", "mutations": ["L8I"], "stability": 90.0, "rel_activity": 0.85},
        ],
        wt_stability=30.0,
    )
    gate("regional_triage quarantines insoluble R2 and keeps R1/R3", tri["ok"] and tri["n_regions_quarantined"] == 1 and tri["n_regions_surviving"] == 2)

    rec = recombine_winners(
        "MAKLVGSLAA",
        tri["winners"],
        wt_stability=30.0,
        measured_combinations=[{"id": "M_R1_R3", "regions": ["R1", "R3"], "stability": 270.0}],
    )
    gate("recombine_winners detects positive epistasis (9x vs 6x additive)", rec["ok"] and rec["epistasis"][0]["call"] == "positive_epistasis")

    log(f"selftest: {ok}/{ok + bad} passed")
    return 0 if bad == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lownbo", description="Low-N Bayesian optimization & regional recombination for protein engineering.")
    ap.add_argument("--selftest", action="store_true", help="Run built-in self-tests.")
    sub = ap.add_subparsers(dest="cmd")

    p_sug = sub.add_parser("suggest", help="Propose next variant batch from a JSON campaign file ({observations, candidates}).")
    p_sug.add_argument("campaign_json")
    p_sug.add_argument("--batch", type=int, default=4)
    p_sug.add_argument("--acq", choices=("ei", "ucb"), default="ei")

    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.cmd == "suggest":
        data = json.loads(Path(args.campaign_json).read_text(encoding="utf-8"))
        print(json.dumps(suggest_batch(data["observations"], data["candidates"], batch=args.batch, acquisition=args.acq), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
