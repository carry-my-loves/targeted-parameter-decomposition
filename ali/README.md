# Footprints — Empirical Extensions of Targeted Parameter Decomposition (tPD)

Built directly on top of unmodified `spd/` from Vigouroux & Sharkey (*Targeted Recovery of Weight-Space Mechanisms From Neural Networks*, `arXiv:2607.13047`).

## Start Here (Fastest Path for Reviewers & Collaborators)
1. **60-Second Summary:** [`overview.html`](overview.html) — terse, visual overview built for limited attention.
2. **Full Interactive Technical Report:** [`index.html`](index.html) (static markdown version: [`writeup.md`](writeup.md)).
3. **Research Direction & Open Axioms:** [`RESEARCH_NORTH_STAR.md`](RESEARCH_NORTH_STAR.md).

---

## Summary of Empirical Findings (Sorted by Progression)

| Stage | Model & Scale | Core Question | Key Result | Code & Data |
|---|---|---|---|---|
| **Exp 1** | `resid_mlp2` (72 runs, 3 seeds) | Does one locked tPD recipe scale across `|T|=1..4` targets without per-target tuning? | **70/72 PASS (97.2%)**, linear footprint (`4.10% × |T|`), ~0% OOD var. Diagnoses **null-space identifiability trap**: raw 1,000-D weight cosine `0.310` vs. **`0.973`** projected into the 100-D feature subspace. | `stage1_sweep.py` → `stage1_sweep/` |
| **Exp 2** | Planted 3-family `ResidMLP` (36 runs, 3 seeds) | Can independent per-task tPD runs recover shared capability families *without labels*? | **`ARI = 1.000`** on all 3 seeds (`0.667` within-family vs. `0.344` between-family; theory `0.667` vs `0.333`); **`92.4%`** unnamed universal / family / specific role accuracy. | `stage2_sweep.py`, `stage2_analyze.py` → `stage2_sweep/` |
| **Exp 3** | `RedundantCopyTransformer` (Appendix E model, 45 runs) | Extraction (`δ=0`) vs. weight-space unlearning (`W ← W_Δ`) under causal re-elicitation. | Extraction passes **42/45 (93.3%)** on `2.0%` params (`0.6%` OOD). Removal collapses across 3 tiers: naive ablation retains `3/45`, bottleneck audit exposes `17/45` (`14` masked FPs), and **frozen-attention readout finetuning recovers 45/45 (100%) in ≤10 steps** (vs. `6.7%` exact chance for zero-attn control after 200 steps). | `stage3_sweep.py`, `stage3_bottleneck_audit.py`, `stage3_snapback.py` → `stage3_sweep/` |
| **Exp 4A** | `Qwen/Qwen2.5-0.5B` (494M, 24 layers `mlp.down_proj`, Colab T4) | Do the hourglass profile and frozen-backbone snap-back replicate on a real 24-layer LLM? | Fixed recipe (`NumPy`, `Pandas`, `CSS`) reaches **`88.9%`** target top-1 on `6.2%` MLP weights vs. **`0.17%`** general English; reveals an **8–10× middle-layer specificity hourglass** (`L0`/`L23` universal vs. `L9–13` specific); **frozen-backbone snap-back replicates** (`0% → 39.6%` in 10 steps vs. `2.3%` zero-MLP control). | `stage4_qwen_colab.ipynb` → `stage4_lm/stage4_qwen_results.json` |
| **Exp 4B** | `Qwen2.5-0.5B` & `Qwen2.5-Coder-0.5B` (Hourglass `L2..21`, `C=128`, 188 probes) | How do curriculum design, overlap geometry, and online CI routing behave at 24-layer depth? | (1) **20-layer online CI-router covariate shift:** chaining per-layer `ci_fn` routers online collapses (`KL 1.01 → 7.18`), whereas router-free **Static `W_sub`** (`UnmaskedReconLoss=1.0`) holds **`64.0%`** strictly held-out top-1 & `93.8%` OOD suppression; (2) **Activation-projected CKA** (`0.659–0.716`) resolves raw Frobenius noise (`0.0007–0.0012`); (3) AST-normalized probes beat self-rollouts by **+25 pp** across both models. | `stage4b_numpy_curriculum.py`, `stage4b_coder_monolith_colab.ipynb` → `stage4_lm/stage4b_*_results.json` |

---

## Reproducing Locally & on Colab
- **Rebuild all reports from saved JSONs:** `.venv/bin/python ali/build_unified_report.py`
- **Stages 1–3 (CPU):** Run `ali/stage{1,2,3}_sweep.py` with `SPD_OUT_DIR=/path/to/out` (no WandB or HF token required).
- **Stage 4A & 4B (Free Colab Tesla T4):** Upload `ali/stage4_qwen_colab.ipynb` or `ali/stage4b_coder_monolith_colab.ipynb` (self-contained single-cell monolith) and click Play.
