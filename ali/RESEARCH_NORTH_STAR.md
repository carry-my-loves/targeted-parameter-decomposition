# Research North Star — Design Criteria & Core Judgments

**Purpose:** Permanent anchor for the **Footprints / Stage 4B** research direction so engineering/debugging details never cloud our core scientific thesis or design standards.

---

## 1. Core Thesis: Frontier-Architected Capability Scoping
- **Don't replicate big-lab web scraping or rely on weak models to define a domain.** Frontier models already hold deep structured understanding of technical and linguistic domains.
- **The research contribution is using a frontier model as the *architect of bounds***: decomposing a domain into its irreducible causal primitives, synthesizing programmatically de-watermarked / AST-normalized probes (removing style transfer, watermarks, and surface triggers like `import numpy as np`), and carving tight, high-competency submodels out of smaller open-weight models (`Qwen/Qwen2.5-0.5B`) using Targeted Parameter Decomposition (tPD).
- **The design process *itself* is part of the research:** Formalize a repeatable, domain-agnostic specification protocol applied identically across verticals (`NumPy`, `Pandas`, `SQL`, `French`, `World Facts`) with **zero per-domain hyperparameter retuning**.

---

## 2. Ali's Evaluation & Bounding Criteria (Non-Negotiable)
1. **Many Orthogonal Perspectives > Super Deep Along One Axis**
   - Ground truth is triangulated by crossing orthogonal reference frames, never by a single aggregate metric or narrow benchmark.
2. **Pure Competency vs. Surgical Cut Must Stay Separate**
   - **Never mix "what NOT to include" (OOD exclusion) into competency axes** — we are cutting one way.
   - Keep **Competency** 100% pure, and report **Parameter Footprint %**, **OOD Containment** (`CSS`, `SQL`, `French`, `World Facts`), **Activation-Projected Functional Overlap**, and **Causal Depth (Frozen-Backbone Snap-Back vs. Zero-MLP control)** as a separate **Surgical Cut Scorecard**.
3. **The Nested Superlative Bounds Array (Ali's Exact Specification)**
   For any domain $D$, competency is formalized as a **nested tree of domain bounds** crossed with **four superlative probe lenses** (the design of this structure is itself a core methodological contribution):
   $$\mathcal{S}(D) = \Big[\text{Nested Bounds of } D\;(\text{Pillar} \to \text{Sub-Bound} \to \text{Causal Invariant})\Big] \;\times\; \Big(\text{Easiest to Design} \;\cup\; \text{Most Valuable per Token} \;\cup\; \text{Most Simple} \;\cup\; \text{Most Antagonistic}\Big)$$
   - **Nested Subject Bounds (Hierarchical Knowledge Tree):** Each domain decomposes into irreducible pillars, and each pillar nests into concrete sub-bounds / invariants (e.g. NumPy `Strided Memory Model` → `[View vs. Copy Semantics, Contiguity & Reshape Aliasing, In-Place Mutation Propagation]`).
   - **The 4 Superlative Probe Lenses per Bound:**
     1. **`easiest_to_design`** — Lowest-friction canonical test anyone can author in seconds (the baseline effort floor).
     2. **`most_valuable_per_token`** — Highest diagnostic information gain per token (empirically measurable as `discrimination / token_count` — e.g., compact flipped contrast pairs where every token is load-bearing).
     3. **`most_simple`** — Absolute shortest question + shortest 1-token answer (the minimum-description-length competency thermometer).
     4. **`most_antagonistic`** — Adversarial traps engineered specifically to break greedy shortcuts, surface correlations, or overfitting without primitives (e.g., lying variable names `safe_copy = a[1:]`, `fast_view = a[[1,2]]`, `row_total = np.sum(m, axis=0)`, `mat_mul = A * B`, prefix stripping, irrelevant distractors).
   - **Why This Fits Tight Compute Budgets:** Evaluating the full Nested Superlative Bounds Array is **pure inference (`< 10 seconds` on a T4)** — zero extra tPD training runs required! Once a submodel checkpoint is saved on Drive, we can audit it across the entire nested superlative array virtually for free.
4. **Milestone 1 Implementation & Upgrade Path:**
   - Milestone 1's active `6 × 4` Array (`F1..F6 × G1..G4`) already captures the core frames and granularities during training.
   - As soon as Milestone 1 saves the `Cond B` & `Cond C` checkpoints, we can run a `<10 sec` **Nested Superlative Bounds Evaluator** directly over those saved checkpoints (and make the nested tree the native schema for Milestones 2 & 3 across `Pandas`, `SQL`, `French`, and `World Facts`).

---

## 3. Scientific Rigor & Research Quality Standards
- **High research quality is the #1 priority** (strong enough to stand on its own as an independent AI research portfolio piece).
- **Zero cherry-picking, zero per-target retuning, 100% honest caveats:** Report near-misses (`70/72` Stage 1), negative results (3-tier unlearning snap-back collapse in Stage 3 & Stage 4A), and limitations (Stage 4A's prefix memorization & noisy raw Frobenius overlap) transparently alongside wins.
- **In-Manifold Calibration:** Always evaluate the unmodified parent model on the exact same `6×4` Array first (`Retention = Submodel / Base`) so we never blame tPD for capabilities the 0.5B base model lacked to begin with.
- **Compute-Aware Daily Cadence:** Track wall-clock GPU time, VRAM, System RAM, `sec/step`, and calibrated next-step / milestone ETAs on every Colab run to maximize free daily T4 (~4 hrs/day) throughput.
