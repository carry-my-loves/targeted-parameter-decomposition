# Footprints: Automatic Per-Target Mechanism Identification with Targeted Parameter Decomposition

*Ali | Independent Mechanistic Interpretability & Capability Control Research | Interactive companion: `ali/index.html`*

## Abstract

Least-privilege deployment -- serving model variants that retain only the mechanisms a narrow target capability requires -- depends on discovering weight-level circuits in pretrained models without per-target tuning. Targeted Parameter Decomposition (tPD; Vigouroux & Sharkey, 2026) extracts rank-1 parameter subcomponents for a target distribution while assigning the remainder to a catch-all delta, yet prior demonstrations tuned hyperparameters per experiment and did not systematically measure per-target parameter footprints, unsupervised cross-task overlap structure, or per-target unlearning completeness.

Using **pre-registered pass/fail thresholds**, **one fixed recipe per model** (zero per-target tuning), and a **3-seed minimum per target** across our controlled benchmarks (plus a real-LLM GPU confirmation on `Qwen/Qwen2.5-0.5B`), we evaluate tPD across four benchmarks:

1. **Fixed-recipe scaling & null-space identifiability (Experiment 1, `resid_mlp2`):** **70/72 PASS (97.2%)** across 24 3-seed targets spanning `|T| = 1 -> 4`, with exact linear footprint scaling (`4.10% x |T|`) and ~0% out-of-domain variance explained. We diagnose a stability evaluation trap: raw 1,000-D weight cosine across seeds appears low (`0.310`) only because 900 residual-stream dimensions lie orthogonal to all features and retain unregularized init noise; projecting into the 100-D functional feature subspace (`(U_c V_c^T) W_E^T`) reveals **`0.973`** cross-seed mechanism recovery.
2. **Unsupervised capability family discovery (Experiment 2, planted 3-family `ResidMLP`):** Independent per-task extraction recovers all 3 planted families **without labels** (`ARI = 1.000` across 3 complete seeds), matching theoretical cosine predictions (`0.667` within-family vs. `0.344` between-family; theory `0.667` vs. `0.333`), and classifies extracted mechanisms into Universal / Family-Shared / Task-Specific with **92.4%** unnamed accuracy.
3. **Extraction sufficiency vs. three-tier collapse of weight-space unlearning (Experiment 3, `RedundantCopyTransformer`):** Extraction succeeds on **42/45 (93.3%)** runs (`delta=0`, mean `P(target) = 95.4%`, OOD acc `0.6%`, footprint `1.98%`). Conversely, apparent unlearning under catch-all ablation (`c=0, delta=1`) collapses across three verification tiers: (i) naive end-to-end ablation retains only **3/45** (`mean P = 4.8%`, 93.3% apparent unlearning); (ii) keeping the non-redundant `linear` bottleneck intact exposes **17/45 (37.8%)** intact attention copies (**14/45 bottleneck-masked false positives**); and (iii) causal frozen-attention readout re-elicitation (training *only* `linear.weight` with both attention layers frozen) recovers **45/45 (100.0%)** runs to `P >= 0.90` within **<=10 gradient steps** (median `4.5-5.0` steps, 100% nontarget acc preserved; zero-attention control remains at exact `1/15 = 6.7%` chance) because `75-89%` of the target's centered residual-stream norm still flows through un-extracted attention subspaces.
4. **Real-LLM confirmation on `Qwen/Qwen2.5-0.5B` (Experiment 4, 494M, 24 layers `mlp.down_proj`, Tesla T4):** One fixed recipe across `NumPy`, `Pandas`, and `CSS` extracts static `delta=0` submodels on `6.24%` of MLP weights (`KL = 0.12-0.21`, **`88.9%`** target top-1 agreement vs. **`0.17%`** general English), revealing an **hourglass depth profile** (always-on shared Layer 0 & Layer 23 vs. 8-10x domain-specific middle layers 9-13). Crucially, **frozen-backbone snap-back replicates on a real 24-layer LLM**: after full `W <- W_delta` ablation collapses top-1 agreement to `0.0%` on all 3 domains, freezing layers `0..21` and tuning only `layers 22-23 mlp.down_proj` for 10 steps snaps agreement back to **`39.6%`** (`40.4%` by step 30) vs. **`2.3%`** (`10.7%` at step 30) for the zero-MLP control. Honest real-LLM caveats (narrow 16-prompt memorization on unseen generations and `C=48` raw-weight overlap saturation) are reported in full.

---

## 1. Motivation & Asymmetric Least-Privilege Criterion

We adopt an asymmetric **one-way cut** grounded in hosted deployment: an extracted submodel must be **sufficient** (match the full model on target inputs with `delta=0`) and **minimal** (drop mechanisms the target does not use), *without* requiring **exclusivity**. Shared machinery -- such as the `2x2` identity layer in TMS 5-2+ID or shared `mlp_out` projections in `ResidMLP` -- legitimately remains in the variant when the target relies on it. A capability is absent only if it shares no machinery with the target.

### Formal Definitions
- **Rank-1 parameter footprint:** For active component counts `k_l` per decomposed matrix `W_l` of shape `(d_out, d_in)` (`CI > 0.1` on target probes), `Footprint(T) = sum_l min(d_out * d_in, k_l * (d_out + d_in)) / sum_l (d_out * d_in)`. Footprints are always reported relative to target distribution `T` (Appendix C co-firing caveat).
- **Functional-subspace projection:** For each `mlp_in` rank-1 component `M_c = U_c V_c^T` of shape `(d_mlp, d_embed)`, projecting via `P_c = M_c W_E^T` of shape `(d_mlp, n_features)` removes the `(d_embed - n_features)`-dimensional null space orthogonal to all model features.

### Pre-Registered Pass Criteria (Locked Before Sweeps)
- **Sufficiency (`delta=0`):** Static extracted submodel explains `>= 95%` target MLP variance overall and `>= 90%` on the worst single target feature (Experiment 3: `acc = 1.0` and `KL <= 0.05`).
- **Minimality (`delta=0`):** Mean nontarget `CI > 0.1` L0 across `mlp_in` layers `<= 0.05` and alive count `<= 2|T|` per `mlp_in` layer.
- **Fixed-recipe discipline:** Hyperparameters are calibrated once per model on a single calibration task and frozen across every target and seed. Near-threshold misses are reported honestly without retuning.

---

## 2. Experiment 1 -- Fixed-Recipe Scaling & Null-Space Identifiability (`resid_mlp2`)

- **Target model:** Locally trained 2-layer `ResidMLP` (`100` features compressed through `50` ReLU neurons across 2 layers, `d_embed=1000`; `+1` MLP delta `0.504-0.719`, off-diag RMS `0.0396`).
- **Fixed recipe:** `steps=1500, batch=512, C=20, hidden_dims=[32], lr=1e-3, impmin=3e-5, p=1.0, fp32` (disabling software-emulated CPU `autocast_bf16` yielded a 6.3x speedup).

| Target Size `|T|` | Targets | Pass Rate | Static Suff (`delta=0`) | OOD VarExp | Alive (Spec / Shared) | Param Footprint | Subspace Stab (`mlp_in`) | Raw 1,000-D Cos |
|---|---|---|---|---|---|---|---|---|
| `|T| = 1` | 12 | 36/36 | 99.92% +/- 0.10% | -0.04% | 4.2 (1.7 / 2.5) | 4.27% +/- 0.39% | **0.9807** | 0.3321 |
| `|T| = 2` | 5 | 15/15 | 99.38% +/- 1.03% | -0.06% | 8.1 (3.6 / 4.5) | 8.27% +/- 0.61% | **0.9827** | 0.3051 |
| `|T| = 3` | 4 | 11/12 | 98.96% +/- 1.18% | -0.13% | 11.8 (5.7 / 6.2) | 12.13% +/- 0.74% | **0.9601** | 0.2734 |
| `|T| = 4` | 3 | 8/9 | 98.72% +/- 1.24% | -0.15% | 16.2 (8.2 / 8.0) | 16.63% +/- 1.00% | **0.9469** | 0.2781 |

**Mechanistic takeaway:** Naive raw weight cosine (`0.26-0.38`) fails as a stability metric whenever `d_embed > n_features` and `component_weight_decay = 0.0`, because random init vectors in the orthogonal null space receive zero data gradient and are silently cancelled by `delta`. Projecting onto `W_E` exposes `0.957-0.991` cross-seed recovery (Layer 0 `mlp_in` consistently `> 0.994`).

---

## 3. Experiment 2 -- Unsupervised Capability Family Discovery (`ResidMLP`, 3 Planted Families)

- **Target model:** Locally trained 2-layer `ResidMLP` (`32` features compressed through `20` ReLU neurons, `d_embed=256`): `1` universal feature (`0`), `3` family-shared features (`1, 2, 3`), `12` task-specific features (`4..15`, 4 tasks per family `A, B, C`), and `16` untargeted background features (`16..31`).
- **Why this is non-trivial:** Each of the 12 tasks is decomposed *independently* from black-box target samples (`p=0.35` independent activation to prevent Appendix C merging) with zero shared seeds, feature indices, or family labels, through a 20-neuron polysemantic bottleneck. Recovering `ARI = 1.0` requires independent extractions to converge to aligned rank-1 weight subspaces.
- **Fixed recipe (calibrated once on `A0`):** `steps=1200, batch=256, C=16, hidden_dims=[32], lr=2e-3, impmin=1e-4, p=1.0, fp32`.
- **Unsupervised family recovery (3 complete seeds):** **`ARI = 1.000`** (seed 0: 1.000, seed 1: 1.000, seed 2: 1.000).
- **Overlap vs. theory:** Within-family functional cosine = **`0.667`** vs. between-family = **`0.344`** (exact theoretical prediction for 2/3 vs. 1/3 shared orthogonal mechanisms: `0.667` vs. `0.333`).
- **Unnamed component taxonomy:** **92.4%** accuracy classifying Universal (`>=9/12` tasks), Family-Shared (`3-5/12`), and Task-Specific (`1-2/12`) components with zero labels and zero ambiguous (`other`) assignments.
- **Error analysis:** Sufficiency passes on **36/36** runs (mean `98.58%`, mean OOD `0.09%`); minimality misses (8/36 runs, tasks A2, B0, B3, C0) occur exclusively in Layer 1 (`mlp_in_nt_l0` in `0.052-0.086` vs. `0.05`, while Layer 0 stays `0.0000`). The ~7.5% role-classification errors stem from weaker Layer-1 components crossing the fixed `|cos| >= 0.80` matching cutoff -- mirroring Experiment 1's Layer 0 > Layer 1 stability gradient.

---

## 4. Experiment 3 -- Extraction Sufficiency vs. Bottleneck-Masked Incomplete Unlearning (Appendix E)

- **Target model:** `RedundantCopyTransformer` (`vocab_size=16, d_model=64, n_layers=2, layer_dropout_p=0.4`), where both attention layers independently solve the copy task at 100% accuracy plus a non-redundant `linear` projection.
- **Safety distinction:** Capability control frequently conflates *extraction* (`delta=0`: does the hosted submodel work?) with *removal/unlearning* (`c=0, delta=1`: is the capability gone from the remaining parent model?).
- **Extraction sufficiency (`delta=0`):** **42/45 PASS (93.3%)** -- mean target prob `95.4%`, OOD acc `0.6%`, mean param footprint `1.98%`.
- **Naive full catch-all ablation (`all c=0, delta=1`):** Only **3/45 (6.7%)** runs predict the target (`mean P = 4.8%`), making unlearning appear nearly complete.
- **Attention-only catch-all audit (`attn c=0, delta=1`, keeping non-redundant `linear` full):** **17/45 (37.8%)** runs STILL solve the target (`mean P = 36.6%` -- **14/45 (31.1%) bottleneck-masked false positives**).

| Extracted Attention Layers | Runs | Full Catch-All Retained | Attn-Only Catch-All Retained | Bottleneck-Masked False Positives |
|---|---|---|---|---|
| Layer 0 only (`L1=0`) | 8 | 1/8 (12.5%) | **5/8 (62.5%)** | 4/8 (50.0%) |
| Layer 1 only (`L0=0`) | 4 | 0/4 (0.0%) | **2/4 (50.0%)** | 2/4 (50.0%) |
| Both layers (`L0 & L1`) | 33 | 2/33 (6.1%) | **10/33 (30.3%)** | 8/33 (24.2%) |

### Causal Re-Elicitation ("Snap-Back") Audit (`ali/stage3_snapback.py`)
- **Protocol:** Starting from exact baked catch-all weights (`W <- W_delta`, verified to match `full_catchall_prob` within `1e-4`), we finetune deterministically on all 15 copy pairs (`AdamW, lr=2e-3`, matching original training) while **freezing both attention layers, embeddings, unembed, and `linear.bias`** -- training *only* `linear.weight`. Because position 1 is always `eq_token=0`, recovery without hurting the 14 nontargets is mathematically impossible unless upstream attention still routes target-token identity.
- **Zero-attention negative control (`layers.0/1.W_O = 0`):** Stays at exact chance after 200 steps (`acc = 6.67%`, `P = 6.66%` vs. `1/15 = 6.67%`).
- **Finding (three-tier collapse):** Even the `28` runs that pass the attention-only catch-all audit still carry `75.2%` of the target's centered residual-stream norm (`cos = 0.451`), merely rotated away from the original readout basis. All **`45/45` (100.0%)** runs snap back to `P >= 0.90` in **<=10 readout-only steps** (`P(200) = 100.0%`, `100%` nontarget acc), and higher surviving attention catch-all probability predicts faster snap-back (`Spearman rho = -0.448` for readout-only; `rho = -0.428` for pre-linear cosine vs. full-model recovery). Benign-only finetuning on the 14 nontargets (zero target examples) leaves ablated targets suppressed (`P(200) = 2.7%-3.0%`).

| Audit Group | Runs | Pre-Linear Norm / Cos | Readout-Only `P>=0.90` (Frozen Attn) | Full-Model `P>=0.90` | Benign-Only `P(200)` |
|---|---|---|---|---|---|
| Bottleneck-Masked FPs | 14 | 89.4% / 0.559 | **14/14** (med **4.5** steps, P5=82.3%) | **14/14** (med 2.0 steps) | 2.66% |
| Attn-Audit Negative | 28 | 75.2% / 0.451 | **28/28** (med **5.0** steps, P5=66.5%) | **28/28** (med 2.0 steps) | 2.96% |
| Full Catch-All Retained | 3 | 75.4% / 0.555 | 3/3 (med 1 step) | 3/3 (med 1 step) | 96.0% |
| Zero-Attn Control (`W_O=0`) | 15 | 0.0% / 0.000 | **0/15** (exact `6.67%` chance after 200 steps) | -- | -- |

---

## 5. Experiment 4 -- Real-LLM Confirmation on `Qwen/Qwen2.5-0.5B` (494M, 24 Layers)

- **Setup:** Public Apache-2.0 `Qwen/Qwen2.5-0.5B` (24 layers, `d_model=896`, SwiGLU + RoPE + GQA) run on a free Google Colab Tesla T4 (`fp32`, zero WandB/HF tokens). One locked fixed recipe (`steps=500, batch=16, max_seq_len=32, C=48, lr=3e-4, impmin=3e-4, unmask=0.2`) decomposes all 24 `model.layers.*.mlp.down_proj` matrices independently across `NumPy`, `Pandas`, and `CSS` (16 prompts/domain vs. 24 general-English nontarget prompts).

| Target Domain | MLP Footprint (`delta=0`) | Target KL / Top-1 | Sister/Other Code Top-1 | General English KL / Top-1 | Tier 1 Ablated Top-1 | Tier 3 Snap-Back Step 10 (`W_delta` vs Zero-MLP) |
|---|---:|---|---|---|---|---|
| `numpy` | 6.22% | `0.211` / **87.9%** | `pandas`: 21.7% | `10.28` / **0.25%** | 0.0% | **39.9%** vs. 0.0% (step 30: 41.2% vs. 14.1%) |
| `pandas` | 6.25% | `0.133` / **91.0%** | `numpy`: 5.2% | `10.58` / **0.00%** | 0.0% | **41.3%** vs. 0.0% (step 30: 41.3% vs. 11.3%) |
| `css` | 6.25% | `0.123` / **87.8%** | `numpy`: 3.3% | `10.07` / **0.25%** | 0.0% | **37.8%** vs. 6.8% (step 30: 38.8% vs. 6.8%) |

- **Hourglass depth profile (universal ends vs. domain-specific middle):** Across all 3 domains, Layer 0 (`target_l0 = 15.2` vs. `general_l0 = 10.3`) and Layer 23 (`target_l0 = 26.5` vs. `general_l0 = 25.8`, ~97% shared) remain heavily shared/always-on, whereas middle layers `9-13` show an **8-10x domain-specificity valley** (`target_l0 = 8.2-12.4` vs. `general_l0 = 1.1-1.6`).
- **Real-LLM replication of frozen-backbone snap-back:** Full catch-all ablation (`W <- W_delta` on all 24 layers) drops target top-1 agreement to `0.0%` (`KL = 15.4-17.4`) across all 3 domains. Yet freezing layers `0..21` at `W_delta` and finetuning only `layers 22-23 mlp.down_proj` snaps top-1 agreement back to **`37.8%-41.3%`** in 10 steps (`mean 39.7%` at step 10, `40.4%` at step 30), nearly **4x** higher than the zero-MLP negative control (`mean 2.3%` at step 10, `10.7%` at step 30).
- **Honest real-LLM limitations observed in Stage 4A:** (1) *Narrow-prompt memorization:* training on 16 static prompts gives `88-91%` in-distribution top-1 and `0.0-0.25%` OOD English leakage, *but* greedy generation on unseen NumPy prompts degrades; (2) *Raw weight overlap saturation:* with `C=48` and `wd=0.0`, raw Frobenius overlap (`numpy_vs_pandas = 0.0017`, `pandas_vs_css = 0.8955`) suffers the same null-space/gauge trap diagnosed in Experiment 1.

### 5B. Follow-Up Real-LLM Diagnostics (Hourglass `L2..21`, `C=128`, Two 494M Models)

To directly test the two Stage 4A caveats, we ran an identical Hourglass tPD recipe (`layers 2..21 mlp.down_proj`, `C=128`, `wd=0.05`, `p: 2.0->0.5`, `600` steps) across **two independent 494M models** (`Qwen/Qwen2.5-0.5B` and `Qwen/Qwen2.5-Coder-0.5B`), comparing 188 weak-model self-rollouts (`Cond B`) vs. 188 programmatically AST-normalized NumPy probes (`Cond C`, 61.7% stripped of `import numpy`), evaluated on 35 strictly held-out unseen NumPy snippets and 16 OOD probes (`CSS`, `SQL`, `French`, `World Facts`):

| Model & Recipe | Cond B (Self-Rollouts) Held-Out Top-1 / KL | Cond C (AST-Normalized) Held-Out Top-1 / KL | OOD Gen Hits (Base -> Cond C) | Overlap: Raw Frob vs. Act-Proj CKA |
|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B` (`unmask=0.2`) | `35.8%` / `2.711` | **`60.7%`** / **`1.101`** | `12/16` -> **`0/16`** | `0.0012` vs. **`0.716`** |
| `Qwen/Qwen2.5-Coder-0.5B` (`unmask=1.0`) | `38.3%` / `2.476` | **`64.0%`** / **`1.011`** | `14/16` -> **`1/16`** | `0.0007` vs. **`0.659`** |

- **20-layer online CI-router covariate shift (key deployment finding):** On `Qwen/Qwen2.5-Coder-0.5B`, chaining the learned per-layer `ci_fn` routers online across 20 layers (`delta=0`) collapses held-out NumPy performance from **`64.0%` (`KL = 1.01`)** under router-free **Static `W_sub`** down to **`2.4%` (`KL = 7.18`)** continuous / **`6.9%` (`KL = 5.27`)** binary. Because `ci_fn` is trained only on clean target-model activations (`target_model_output.cache`), upstream masking shifts downstream residual streams and compounds across 20 layers. Conversely, raising `UnmaskedReconLoss` from `0.2 -> 1.0` trains `Static W_sub` end-to-end with zero covariate shift, boosting `Cond C` on antagonistic probes from `12.5% -> 45.8%` (`84.6%` of Base) and overall 6x4 competency to `33.3%` (`76.2%` of Base).
- **Activation-projected CKA resolves Stage 4A's overlap noise:** Raw Frobenius weight cosine between `Cond B` and `Cond C` is `0.0007` (`0.0012` on base Qwen), yet projecting `W_sub` onto held-out NumPy activations via linear CKA recovers **`0.659`** (`0.716` on base Qwen; `0.96-1.00` in boundary layers `L2-3, L21` vs. `0.50-0.60` in middle layers `L8-13`).
- **Honest remaining gap:** Even at `KL = 1.01` (`64.0%` held-out top-1), multi-token autoregressive greedy code generation (`G4` executable unit tests) still fails (`0/28` vs. Base `7/28`), showing that pushing standalone `delta=0` submodels below the multi-token generation threshold (`KL < 0.35`) remains an open capacity/training frontier.

---

## 6. Related Work, Limitations & Next Step With GPU Compute

- **Prior work:** Least-privilege deployment builds on *No More, No Less* (Rauba et al., ICML 2026, arXiv 2601.23157; rank-indexed Nested Least-Privilege Networks via low-rank reparameterization + monitor-allocator-enforcer stack) and *Capability-Gated LMs* (Vanagas et al., NeurIPS 2026w, arXiv 2609.00445; per-principal sparse rank gating over nested factorizations, showing security composes while utility does not); we instead test post-hoc discovery of unstructured sparse weight mechanisms via tPD (Vigouroux & Sharkey, arXiv 2607.13047, Appendices A-E). Experiment 2 complements *Beyond Patching* (Zhang et al., Nov 2026, arXiv 2611.30939), which uses block-wise gradient SVD to classify whole heads/MLPs into universal, family-shared, and task-specific units, by recovering families *unnamed* from rank-1 weight overlaps without task gradient losses.
- **Why both-layer extractions still retain copies (Experiment 3 mechanism):** Per-matrix inspection of all 10 `both`-layer runs with surviving attention copies shows tPD extracts zero `W_Q` components (10/10), near-zero `W_K` (9/10), and only partial rank-1 `W_V/W_O` slices across the two layers, leaving `75-89%` of the target's centered residual-stream norm flowing through un-extracted OV subspaces -- explaining both bottleneck masking (`14/45`) and universal `<=10`-step frozen-attention readout snap-back (`45/45`). This draws a sharp operational contrast: **least-privilege extraction (`delta=0`) works (`93.3%`, `2%` params, `0.6%` OOD)** because `W_delta` is never shipped, whereas **weight-space removal (`c=0, delta=1`) fails 100% under readout re-elicitation**.
- **Threats to validity:** (1) *Narrow-corpus & frontier-scale transfer:* Experiment 4 confirms our hourglass depth profile and frozen-backbone snap-back on a 494M 24-layer LLM (`Qwen/Qwen2.5-0.5B`), but 16-prompt narrow targets degrade on unseen generations and `C=48` raw weight overlap saturates -- scaling requires large diverse domain corpora, activation-projected overlap, and weight decay; (2) *Adversarial elicitation:* one-way cuts do not exclude capabilities reconstructible from retained shared reasoning; (3) *Appendix C co-firing:* correlated target features merge, so footprints are properties of `(model, target distribution)`; (4) *Extraction != unlearning:* importance minimality favors minimal sufficient circuits rather than exhaustive capture of redundant copies.
- **Next step on GPU LMs (4-month fellowship direction):** Scale the Experiment 1-4 protocol to 1B-8B open-weights language models (e.g., Gemma-2-2B or Llama-3.2-1B/3B) with large diverse domain corpora (thousands of code/math/dual-use documents instead of 16 static prompts): (a) test whether fixed-recipe footprints generalize to unseen domain prompts while separating universal I/O layers from domain-specific mid-layers, (b) evaluate adversarial prompting against extracted `delta=0` variants, and (c) test whether our frozen-backbone snap-back metric predicts rapid LoRA re-emergence after standard LLM unlearning methods (RMU, NPO, circuit breakers).

## 7. Reproducibility & Code Map

All code lives in `ali/` on top of the unmodified `spd/` core library (Stages 1-3 run locally on CPU; Stage 4 runs on a free Google Colab T4 GPU; zero WandB or HF token requirement):
- **Experiment 1:** `ali/stage1_train_resid_mlp.py`, `ali/stage1_score.py`, `ali/stage1_stability.py`, `ali/stage1_sweep.py`
- **Experiment 2:** `ali/stage2_families.py`, `ali/stage2_train.py`, `ali/stage2_budget.py`, `ali/stage2_sweep.py`, `ali/stage2_analyze.py`
- **Experiment 3:** `ali/stage3_train.py`, `ali/stage3_score.py`, `ali/stage3_sweep.py`, `ali/stage3_bottleneck_audit.py`, `ali/stage3_snapback.py`
- **Experiment 4A (Colab GPU LM, 3 domains):** `ali/stage4_qwen_colab.ipynb` -> `ali/stage4_lm/stage4_qwen_results.json`
- **Experiment 4B (Two-model Hourglass, CKA & CI-routing):** `ali/stage4b_milestone1_colab.ipynb`, `ali/stage4b_coder_monolith_colab.ipynb` -> `ali/stage4_lm/stage4b_milestone1_results.json`, `ali/stage4_lm/stage4b_coder_results.json`
- **Report generator:** `ali/build_unified_report.py`
