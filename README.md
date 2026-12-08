# lownbo

[![ci](https://github.com/polyketide/lownbo/actions/workflows/ci.yml/badge.svg)](https://github.com/polyketide/lownbo/actions/workflows/ci.yml)

Low-N **Bayesian optimization**, **feature-learnability auditing**, and **two-wave regional
recombination** for wet-lab-in-the-loop protein engineering (`numpy`, `scipy`, `scikit-learn` on CPU).

Standard Bayesian optimization scripts happily fit a Gaussian process to 3 data points, include
constant substrate descriptors that carry zero variant-ranking signal, or graft folding-lethal regions
into combinatorial libraries. `lownbo` wraps the active-learning loop in deterministic guardrails so
low-sample campaigns report when they are exploring versus exploiting.

![lownbo active-learning campaign and feature-block LOO-R2 ablation](examples/active_learning_loop.svg)

*Generated offline by `lownbo.plot.write_campaign_svg()`.*

## Quick Demo (Input → Command → Output)

| Step | Clickable sample file(s) | Format & contents |
| :--- | :--- | :--- |
| **Input** | [`examples/demo/round1_campaign.json`](examples/demo/round1_campaign.json) | 12 measured Round-1 single-site enzyme variants (`observations`) + 10 unmeasured candidates (`candidates`) |
| **Runner** | [`examples/demo/run_demo.sh`](examples/demo/run_demo.sh) | Reproducible active-learning batch selector script |
| **Output** | [`examples/demo/round2_suggestions.json`](examples/demo/round2_suggestions.json) | Ranked Round-2 variant batch (`GP+ei`), predicted mean/SD, Expected Improvement, and surrogate `loo_r2` |

```bash
lownbo suggest examples/demo/round1_campaign.json --batch 4 --acq ei > examples/demo/round2_suggestions.json
```

![lownbo CLI terminal run screenshot](examples/demo/terminal_demo.png)

## Guardrails & modules

| Function | What it does | Guardrail (`flag, never fabricate`) |
| :--- | :--- | :--- |
| `suggest_batch` | GP (`Constant * RBF + WhiteKernel`) + Expected Improvement (`ei`) or `ucb` | **Low-N guard**: `< 5` observations or zero `y` variance falls back to max-min space-filling; reports `loo_r2` and flags `loo_r2 <= 0` as non-predictive |
| `feature_quality` | Pre-campaign leave-one-out $R^2$ + per-block ablation + optional PCA | Automatically strips **zero-variance constant feature blocks** (e.g., constant ligand SMILES embeddings on a single reaction) before GP/PCA |
| `suggest_multiobjective` | ParEGO random augmented-Chebyshev scalarisation (activity + stability + selectivity) | Prints exact sampled Dirichlet weights; states explicitly that it scalarises rather than computing a full Pareto front |
| `regional_triage` | Wave-1 regional screening filter (`soluble_frac`, `activity_floor`, `min_fold_gain`) | Quarantines insoluble or destabilising regions before combinatorial assembly |
| `recombine_winners` | Wave-2 pairwise + all-winner sequence builder & multiplicative epistasis (`delta_ln_fold`) | Verifies WT residues and refuses conflicting positions across regions |
| `calibration` | Closed-loop predicted-vs-measured $R^2$, RMSE, and Pearson $r$ | Flags $R^2 \le 0$ (worse than predicting the mean) |

## Install & verify

```bash
pip install git+https://github.com/polyketide/lownbo
lownbo --selftest
```

## Python usage

```python
from lownbo import feature_quality, regional_triage, recombine_winners, suggest_batch

# 1. Audit whether features actually predict measured fitness before trusting GP exploitation
fq = feature_quality(
    observations,
    blocks=[
        {"label": "plm_embeddings", "start": 0, "end": 32},
        {"label": "constant_cofactor", "start": 32, "end": 48},
    ],
)

# 2. Propose next wet-lab batch (automatically falls back to space-filling when N < 5)
batch = suggest_batch(observations, candidate_pool, batch=8, acquisition="ei")
```

## License

MIT. See [LICENSE](LICENSE).
