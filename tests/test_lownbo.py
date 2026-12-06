"""Pytest suite for lownbo."""
from __future__ import annotations

from pathlib import Path

from lownbo import apply_mutations, calibration, feature_quality, recombine_winners, regional_triage, suggest_batch
from lownbo.cli import selftest
from lownbo.plot import write_campaign_svg


def test_selftest_passes():
    assert selftest(quiet=True) == 0


def test_apply_mutations_catches_wt_mismatch_and_conflict():
    seq, errs = apply_mutations("MKWVTFISLL", ["K2R", "T5A"])
    assert not errs and seq == "MRWVAFISLL"

    _, errs_bad = apply_mutations("MKWVTFISLL", ["A2R"])
    assert any("WT mismatch" in e for e in errs_bad)

    _, errs_conf = apply_mutations("MKWVTFISLL", ["K2R", "K2Q"])
    assert any("conflicting" in e for e in errs_conf)


def test_zero_variance_all_columns_falls_back_gracefully():
    obs = [{"features": [1.0, 2.0], "y": float(i)} for i in range(6)]
    cands = [{"id": f"c{i}", "features": [1.0, 2.0]} for i in range(4)]
    fq = feature_quality(obs)
    assert fq["ok"] is False and fq["n_constant_features"] == 2

    sb = suggest_batch(obs, cands, batch=2)
    assert sb["ok"] is True and sb["mode"] == "space-filling"


def test_svg_campaign_render(tmp_path: Path):
    out = write_campaign_svg(
        tmp_path / "camp.svg",
        bo_best=[1.2, 2.4, 3.8, 4.9, 5.4],
        rand_best=[1.2, 1.7, 2.1, 2.5, 2.9],
        ablation=[
            {"block": "full_active", "loo_r2": 0.74},
            {"block": "plm_embed", "loo_r2": 0.68},
            {"block": "struct_ddg", "loo_r2": 0.41},
            {"block": "const_ligand", "constant_block": True},
        ],
    )
    assert out.is_file() and "STRIPPED" in out.read_text(encoding="utf-8")
    assert calibration([1.0], [1.0])["ok"] is False
    assert regional_triage([], wt_stability=10.0)["ok"] is False
    assert recombine_winners("MKWV", [{"region": "R1", "mutations": ["K2R"]}])["ok"] is False
