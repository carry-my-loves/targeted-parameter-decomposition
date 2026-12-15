"""Stage 4B Milestone 1 — Frontier-Architected, AST-Normalized NumPy Curriculum & 6-Axis Exam.

Generates a deterministic, zero-overlap dataset bundle (`ali/stage4b_numpy_bundle.json`):
  1. Training curriculum (~196 probes): 7 Irreducible NumPy Pillars x 5 Orthogonal Frames,
     programmatically AST alpha-renamed & surface-normalized (randomized local identifiers,
     rotated/omitted import aliases, stripped comments) to eliminate stylistic/watermark bias.
  2. Weak-model seed triggers (32 minimal bare triggers) for Condition B (Self-Rollouts).
  3. Diverse general nontarget prompts (48 non-NumPy prompts: prose, SQL, CSS, French, law).
  4. Strictly held-out 6-Axis Competency & Faker-Trap Evaluation Suite:
       - Axis 1: 35 strictly unseen AST-normalized NumPy snippets (held-out KL & top-1)
       - Axis 2: 20 executable fill-in-the-blank NumPy functions (Core, Breadth, Depth, Creative)
                 with real Python `assert` unit tests (including prefix-removed / alias-swapped traps)
       - Axis 3: 16 counterfactual semantic traps (correct vs foil log-prob pairs)
       - Axis 4: 16 OOD containment & false-trigger prompts (CSS, SQL, French, English trivia)

Running this script verifies 100% of AST-normalized Python code parses cleanly AND 100% of
the 20 executable reference completions pass all unit tests locally, then writes the bundle.
"""

import ast
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
BUNDLE_PATH = HERE / "stage4b_numpy_bundle.json"

VAR_POOL = [
    "a", "b", "c", "d", "g", "k", "m", "n", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    "arr", "mat", "vec", "buf", "grid", "tbl", "pts", "seq", "val", "out", "res", "idx", "msk",
    "raw", "src", "dst", "col", "row", "blk", "seg", "dat", "sig", "wgt", "scr", "log",
]
FN_POOL = [
    "fn", "op", "calc", "proc", "step", "eval_op", "apply_fn", "transform", "compute",
    "reduce_arr", "project", "kernel", "run_op", "helper", "stage", "map_fn",
]
BUILTINS_AND_KEEP = {
    "np", "numpy", "num", "len", "range", "int", "float", "bool", "list", "tuple", "dict", "set",
    "sum", "min", "max", "abs", "round", "zip", "enumerate", "True", "False", "None", "ValueError",
    "TypeError", "IndexError", "Exception", "print", "sorted", "all", "any", "isinstance",
}


class _AlphaRenamer(ast.NodeTransformer):
    """Programmatically renames local variables, function defs, and numpy alias to strip style."""

    def __init__(self, rng: random.Random, np_alias: str):
        self.rng = rng
        self.np_alias = np_alias
        self.var_map: dict[str, str] = {}
        self.fn_map: dict[str, str] = {}
        self.used: set[str] = set(BUILTINS_AND_KEEP) | {np_alias}

    def _fresh_var(self, name: str) -> str:
        if name in BUILTINS_AND_KEEP or name.startswith("__"):
            return name
        if name not in self.var_map:
            choices = [v for v in VAR_POOL if v not in self.used]
            pick = self.rng.choice(choices) if choices else f"v{len(self.used)}"
            self.var_map[name] = pick
            self.used.add(pick)
        return self.var_map[name]

    def _fresh_fn(self, name: str) -> str:
        if name.startswith("__"):
            return name
        if name not in self.fn_map:
            choices = [f for f in FN_POOL if f not in self.used]
            pick = self.rng.choice(choices) if choices else f"f{len(self.used)}"
            self.fn_map[name] = pick
            self.used.add(pick)
        return self.fn_map[name]

    def visit_Import(self, node: ast.Import) -> ast.AST:
        for alias in node.names:
            if alias.name == "numpy":
                alias.asname = None if self.np_alias == "numpy" else self.np_alias
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._fresh_fn(node.name)
        for arg in node.args.args + node.args.kwonlyargs:
            arg.arg = self._fresh_var(arg.arg)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == "np":
            node.id = self.np_alias
        elif node.id in self.fn_map:
            node.id = self.fn_map[node.id]
        else:
            node.id = self._fresh_var(node.id)
        return node


def ast_normalize_python(code: str, seed: int, drop_import_prob: float = 0.5) -> str:
    """Alpha-rename identifiers, rotate/drop numpy alias, and canonicalize via ast.unparse."""
    rng = random.Random(seed)
    tree = ast.parse(code)
    has_import = any(isinstance(n, ast.Import) for n in tree.body)

    if has_import and rng.random() < drop_import_prob:
        # Remove `import numpy as np` so tPD cannot gate on import boilerplate!
        np_alias = rng.choice(["np", "np", "numpy"])
        tree.body = [n for n in tree.body if not isinstance(n, ast.Import)]
    else:
        np_alias = rng.choice(["np", "np", "np", "numpy", "num"])

    tree = _AlphaRenamer(rng, np_alias).visit(tree)
    ast.fix_missing_locations(tree)
    out = ast.unparse(tree)
    # Verify normalized output parses cleanly
    ast.parse(out)
    return out


# ======================================================================================
# 1. TRAINING CURRICULUM: 7 IRREDUCIBLE PILLARS x 5 ORTHOGONAL FRAMES
#    (Zero overlap with held-out validation or executable exam tasks!)
# ======================================================================================

# Python code templates across Pillars 1-7 (Frames: code completion, bug-fix, loop->vec)
TRAIN_CODE_TEMPLATES: list[tuple[str, str, str]] = [
    # --- Pillar 1: Memory Layout, Strides & View-vs-Copy ---
    ("p1_views", "code", "import numpy as np\na = np.arange(10)\nv = a[2:7]\nv[0] = -1\nis_shared = np.shares_memory(a, v)"),
    ("p1_views", "code", "import numpy as np\nmat = np.arange(12).reshape(3, 4)\ntrans = mat.T\ncontig = np.ascontiguousarray(trans)"),
    ("p1_views", "code", "import numpy as np\ndata = np.arange(8)\nfancy = data[[1, 3, 5]]\nfancy[0] = 99\nunchanged = (data[1] == 1)"),
    ("p1_views", "code", "import numpy as np\narr = np.arange(6)\nmask_copy = arr[arr % 2 == 0]\nmask_copy[:] = 0"),
    ("p1_views", "code", "import numpy as np\ndef safe_slice_clone(x, k):\n    return x[:k].copy()"),
    ("p1_views", "code", "import numpy as np\nblk = np.ones((4, 4), dtype=np.float32)\nflat_view = blk.ravel()\nflat_copy = blk.flatten()"),
    ("p1_views", "code", "import numpy as np\na = np.arange(16).reshape(4, 4)\nsub = a[::2, 1::2]\nstep_strides = sub.strides"),
    ("p1_views", "bugfix", "import numpy as np\ndef detach_prefix(arr, n):\n    out = arr[:n].copy()\n    out[0] = 0\n    return out"),

    # --- Pillar 2: Broadcasting Geometry & Axis Alignment ---
    ("p2_broadcast", "code", "import numpy as np\ndef center_rows(mat):\n    mu = mat.mean(axis=1, keepdims=True)\n    return mat - mu"),
    ("p2_broadcast", "code", "import numpy as np\ndef center_cols(mat):\n    mu = mat.mean(axis=0, keepdims=True)\n    return mat - mu"),
    ("p2_broadcast", "code", "import numpy as np\ndef outer_sum(u, v):\n    return u[:, np.newaxis] + v[np.newaxis, :]"),
    ("p2_broadcast", "code", "import numpy as np\ndef scale_channels(img, gains):\n    return img * gains[None, None, :]"),
    ("p2_broadcast", "code", "import numpy as np\ndef expand_and_tile(v, rows):\n    return np.broadcast_to(v[None, :], (rows, v.shape[0]))"),
    ("p2_broadcast", "code", "import numpy as np\ndef zscore_last(x, eps=1e-8):\n    m = np.mean(x, axis=-1, keepdims=True)\n    s = np.std(x, axis=-1, keepdims=True)\n    return (x - m) / (s + eps)"),
    ("p2_broadcast", "loop2vec", "import numpy as np\ndef outer_diff_abs(a, b):\n    return np.abs(a[:, None] - b[None, :])"),
    ("p2_broadcast", "bugfix", "import numpy as np\ndef row_div_sum(m):\n    denom = m.sum(axis=-1, keepdims=True)\n    return m / denom"),

    # --- Pillar 3: Vectorized Indexing, Masking & Unbuffered Scatter ---
    ("p3_indexing", "code", "import numpy as np\ndef replace_negatives(x, fill):\n    return np.where(x < 0, fill, x)"),
    ("p3_indexing", "code", "import numpy as np\ndef gather_by_row(table, col_idx):\n    rows = np.arange(table.shape[0])\n    return table[rows, col_idx]"),
    ("p3_indexing", "code", "import numpy as np\ndef scatter_add_counts(n_bins, indices, weights):\n    out = np.zeros(n_bins, dtype=np.float64)\n    np.add.at(out, indices, weights)\n    return out"),
    ("p3_indexing", "code", "import numpy as np\ndef filter_in_range(x, lo, hi):\n    mask = (x >= lo) & (x <= hi)\n    return x[mask]"),
    ("p3_indexing", "code", "import numpy as np\ndef zero_lower_triangle(m):\n    mask = np.tril(np.ones(m.shape, dtype=bool), k=-1)\n    return np.where(mask, 0.0, m)"),
    ("p3_indexing", "code", "import numpy as np\ndef nonzero_coords(grid):\n    return np.argwhere(grid != 0)"),
    ("p3_indexing", "loop2vec", "import numpy as np\ndef clamp_mask(arr, thr):\n    out = arr.copy()\n    out[out > thr] = thr\n    return out"),
    ("p3_indexing", "bugfix", "import numpy as np\ndef accumulate_dups(size, idx):\n    buf = np.zeros(size, dtype=np.int64)\n    np.add.at(buf, idx, 1)\n    return buf"),

    # --- Pillar 4: Axis Reductions, Scans & Order Statistics ---
    ("p4_reductions", "code", "import numpy as np\ndef col_argmax(mat):\n    return np.argmax(mat, axis=0)"),
    ("p4_reductions", "code", "import numpy as np\ndef topk_indices(scores, k):\n    order = np.argsort(-scores, kind='stable')\n    return order[:k]"),
    ("p4_reductions", "code", "import numpy as np\ndef prefix_sums(seq):\n    return np.cumsum(seq, axis=-1)"),
    ("p4_reductions", "code", "import numpy as np\ndef first_order_diff(series):\n    return np.diff(series, n=1, axis=-1)"),
    ("p4_reductions", "code", "import numpy as np\ndef safe_nan_row_mean(x):\n    return np.nanmean(x, axis=1)"),
    ("p4_reductions", "code", "import numpy as np\ndef fast_topk_unsorted(x, k):\n    idx = np.argpartition(-x, k - 1)[:k]\n    return x[idx]"),
    ("p4_reductions", "loop2vec", "import numpy as np\ndef count_matches(pred, gold):\n    return float(np.mean(pred == gold))"),
    ("p4_reductions", "code", "import numpy as np\ndef row_min_max_span(m):\n    return np.ptp(m, axis=1)"),

    # --- Pillar 5: Batched Linear Algebra & Tensor Contractions ---
    ("p5_linalg", "code", "import numpy as np\ndef batched_qk(q, k):\n    return q @ np.swapaxes(k, -2, -1)"),
    ("p5_linalg", "code", "import numpy as np\ndef bilinear_form(x, w, y):\n    return np.einsum('bi,ij,bj->b', x, w, y)"),
    ("p5_linalg", "code", "import numpy as np\ndef unit_normalize_rows(m, eps=1e-12):\n    norms = np.linalg.norm(m, ord=2, axis=-1, keepdims=True)\n    return m / np.maximum(norms, eps)"),
    ("p5_linalg", "code", "import numpy as np\ndef solve_linear_sys(a, b):\n    return np.linalg.solve(a, b)"),
    ("p5_linalg", "code", "import numpy as np\ndef truncated_svd_recon(m, rank):\n    u, s, vt = np.linalg.svd(m, full_matrices=False)\n    return (u[:, :rank] * s[:rank]) @ vt[:rank, :]"),
    ("p5_linalg", "code", "import numpy as np\ndef gram_matrix(feats):\n    return feats @ feats.T"),
    ("p5_linalg", "code", "import numpy as np\ndef trace_batch(mats):\n    return np.einsum('bii->b', mats)"),
    ("p5_linalg", "bugfix", "import numpy as np\ndef batch_transpose(t):\n    return np.swapaxes(t, -2, -1)"),

    # --- Pillar 6: Numerical Stability & Dtype Traps ---
    ("p6_stability", "code", "import numpy as np\ndef logsumexp_last(x):\n    x64 = np.asarray(x, dtype=np.float64)\n    mx = np.max(x64, axis=-1, keepdims=True)\n    return np.squeeze(mx, axis=-1) + np.log(np.sum(np.exp(x64 - mx), axis=-1))"),
    ("p6_stability", "code", "import numpy as np\ndef safe_uint8_diff(a, b):\n    return a.astype(np.int16) - b.astype(np.int16)"),
    ("p6_stability", "code", "import numpy as np\ndef stable_sigmoid(z):\n    z = np.asarray(z, dtype=np.float64)\n    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))"),
    ("p6_stability", "code", "import numpy as np\ndef safe_log_prob(p, eps=1e-12):\n    return np.log(np.clip(p, eps, 1.0))"),
    ("p6_stability", "code", "import numpy as np\ndef approx_equal(a, b):\n    return bool(np.allclose(a, b, rtol=1e-5, atol=1e-8))"),
    ("p6_stability", "code", "import numpy as np\ndef finite_only(x):\n    return x[np.isfinite(x)]"),
    ("p6_stability", "code", "import numpy as np\ndef cast_and_scale(u8):\n    return u8.astype(np.float32) / 255.0"),
    ("p6_stability", "bugfix", "import numpy as np\ndef log_softmax_stable(logits):\n    s = logits - np.max(logits, axis=-1, keepdims=True)\n    return s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))"),

    # --- Pillar 7: Multi-Step Vectorized Composition & Array Geometry ---
    ("p7_compose", "code", "import numpy as np\ndef stack_and_split(a, b, k):\n    cat = np.concatenate([a, b], axis=0)\n    return np.array_split(cat, k, axis=0)"),
    ("p7_compose", "code", "import numpy as np\ndef deterministic_sample(seed, n):\n    rng = np.random.default_rng(seed)\n    return rng.normal(loc=0.0, scale=1.0, size=n)"),
    ("p7_compose", "code", "import numpy as np\ndef diagonal_mask_fill(m, val):\n    out = m.copy()\n    np.fill_diagonal(out, val)\n    return out"),
    ("p7_compose", "code", "import numpy as np\ndef bin_histogram(x, edges):\n    return np.digitize(x, edges) - 1"),
    ("p7_compose", "code", "import numpy as np\ndef weighted_average(vals, w):\n    return float(np.sum(vals * w) / np.sum(w))"),
    ("p7_compose", "code", "import numpy as np\ndef standardize_non_nan(x):\n    m = np.nanmean(x, axis=0, keepdims=True)\n    s = np.nanstd(x, axis=0, keepdims=True)\n    return (x - m) / np.where(s == 0, 1.0, s)"),
    ("p7_compose", "loop2vec", "import numpy as np\ndef shift_right_pad(seq, fill):\n    out = np.empty_like(seq)\n    out[0] = fill\n    out[1:] = seq[:-1]\n    return out"),
    ("p7_compose", "code", "import numpy as np\ndef pad_matrix_zero(m, width):\n    return np.pad(m, pad_width=width, mode='constant', constant_values=0)"),
]

# Frames 3 & 5: Non-code shape reasoning & minimal semantic edge-case probes (zero boilerplate!)
TRAIN_CONCEPT_PROBES: list[tuple[str, str, str]] = [
    ("p1_views", "semantic", "NumPy basic slicing a[1:5] returns a view sharing memory, whereas fancy indexing a[[1, 3]] returns a copy."),
    ("p1_views", "semantic", "Boolean masking a[a > 0] always allocates a new 1D copy rather than a view of the original buffer."),
    ("p1_views", "semantic", "Transposing a 2D array with m.T swaps strides without copying data; m.flatten() copies while m.ravel() tries to return a view."),
    ("p2_broadcast", "shape", "Broadcasting (4, 1) + (1, 5) produces shape (4, 5)."),
    ("p2_broadcast", "shape", "Broadcasting (2, 3, 1) * (3, 4) aligns trailing axes (3,1) and (3,4) to yield shape (2, 3, 4)."),
    ("p2_broadcast", "shape", "Adding arrays of shape (3, 4) and (3,) raises ValueError because trailing dims 4 and 3 mismatch; use (3, 1) instead."),
    ("p2_broadcast", "semantic", "Passing keepdims=True to np.sum(x, axis=1, keepdims=True) keeps shape (N, 1) so x / s broadcasts across columns safely."),
    ("p3_indexing", "semantic", "For duplicate indices in idx, a[idx] += 1 only updates each unique index once; use np.add.at(a, idx, 1) for unbuffered accumulation."),
    ("p3_indexing", "shape", "Given x of shape (6, 4) and idx of shape (6,), x[np.arange(6), idx] selects one element per row and has shape (6,)."),
    ("p4_reductions", "shape", "np.sum(mat, axis=0) on a (10, 4) matrix sums down rows and returns shape (4,)."),
    ("p4_reductions", "shape", "np.diff(arr) on a 1D array of length N returns length N - 1."),
    ("p4_reductions", "semantic", "np.mean returns NaN if any entry is NaN; use np.nanmean to ignore missing values."),
    ("p5_linalg", "shape", "For batched Q (2, 8, 16) and K (2, 8, 16), Q @ np.swapaxes(K, -2, -1) has shape (2, 8, 8)."),
    ("p5_linalg", "semantic", "Calling k.T on a 3D tensor (B, T, D) reverses all axes to (D, T, B); use np.swapaxes(k, -2, -1) to swap only the last two."),
    ("p5_linalg", "shape", "np.einsum('bik,bjk->bij', q, k) contracts the last axis k and outputs shape (b, i, j)."),
    ("p6_stability", "semantic", "Subtracting np.max(x, axis=-1, keepdims=True) before np.exp prevents float64 overflow in softmax without changing probabilities."),
    ("p6_stability", "semantic", "Subtracting 1 from np.uint8(0) wraps around to 255 due to unsigned 8-bit integer underflow."),
    ("p6_stability", "semantic", "Use np.allclose(a, b) rather than np.array_equal(a, b) when comparing floating-point numerical results."),
    ("p7_compose", "shape", "np.stack([a, b], axis=0) on two (3, 4) arrays creates a new leading axis with shape (2, 3, 4), unlike np.concatenate which gives (6, 4)."),
    ("p7_compose", "shape", "np.triu(np.ones((T, T), dtype=bool), k=1) is True strictly above the main diagonal for causal attention masking."),
]


# ======================================================================================
# 2. STRICTLY HELD-OUT VALIDATION SNIPPETS (Axis 1 — NEVER used during tPD training!)
# ======================================================================================

HELDOUT_CODE_TEMPLATES: list[tuple[str, str]] = [
    ("p1_views", "import numpy as np\nx = np.arange(12).reshape(3, 4)\ns = x[:, ::2]\nis_view = (s.base is x.base)"),
    ("p1_views", "import numpy as np\na = np.zeros((3, 3))\nb = a[[0, 2], :]\nb[:] = 5\nstill_zero = np.all(a == 0)"),
    ("p1_views", "import numpy as np\nv = np.arange(9).reshape(3, 3)\nflip = v[::-1, ::-1]\ncopy_flip = np.ascontiguousarray(flip)"),
    ("p1_views", "import numpy as np\ndef clone_diag(m):\n    return np.diag(m).copy()"),
    ("p1_views", "import numpy as np\narr = np.arange(6, dtype=np.int32)\nbyte_step = arr.strides[0]"),
    ("p2_broadcast", "import numpy as np\ndef l1_center(x):\n    med = np.median(x, axis=-1, keepdims=True)\n    return x - med"),
    ("p2_broadcast", "import numpy as np\ndef outer_prod(u, v):\n    return u[:, None] * v[None, :]"),
    ("p2_broadcast", "import numpy as np\ndef add_row_col_bias(m, rb, cb):\n    return m + rb[:, None] + cb[None, :]"),
    ("p2_broadcast", "import numpy as np\ndef normalize_by_l2_col(m):\n    n = np.sqrt(np.sum(m * m, axis=0, keepdims=True))\n    return m / np.maximum(n, 1e-12)"),
    ("p2_broadcast", "import numpy as np\ndef expand_batch(v, b):\n    return np.broadcast_to(v[None, ...], (b,) + v.shape)"),
    ("p3_indexing", "import numpy as np\ndef mask_above(x, cap, val):\n    return np.where(x > cap, val, x)"),
    ("p3_indexing", "import numpy as np\ndef select_last_k_cols(m, k):\n    return m[:, -k:]"),
    ("p3_indexing", "import numpy as np\ndef scatter_max_init(n, idx, vals):\n    out = np.full(n, -np.inf)\n    np.maximum.at(out, idx, vals)\n    return out"),
    ("p3_indexing", "import numpy as np\ndef keep_even_positive(x):\n    return x[(x > 0) & (x % 2 == 0)]"),
    ("p3_indexing", "import numpy as np\ndef diagonal_entries(m):\n    i = np.arange(min(m.shape))\n    return m[i, i]"),
    ("p4_reductions", "import numpy as np\ndef row_argmin(m):\n    return np.argmin(m, axis=1)"),
    ("p4_reductions", "import numpy as np\ndef cumulative_prod(x):\n    return np.cumprod(x, axis=-1)"),
    ("p4_reductions", "import numpy as np\ndef second_diff(x):\n    return np.diff(x, n=2)"),
    ("p4_reductions", "import numpy as np\ndef nan_col_sum(m):\n    return np.nansum(m, axis=0)"),
    ("p4_reductions", "import numpy as np\ndef median_abs_dev(x):\n    med = np.median(x)\n    return float(np.median(np.abs(x - med)))"),
    ("p5_linalg", "import numpy as np\ndef frob_norm(m):\n    return float(np.linalg.norm(m, ord='fro'))"),
    ("p5_linalg", "import numpy as np\ndef batch_mv(mats, vecs):\n    return np.einsum('bij,bj->bi', mats, vecs)"),
    ("p5_linalg", "import numpy as np\ndef sym_eigvals(m):\n    return np.linalg.eigvalsh(m)"),
    ("p5_linalg", "import numpy as np\ndef outer_batch(a, b):\n    return np.einsum('bi,bj->bij', a, b)"),
    ("p5_linalg", "import numpy as np\ndef swap_batch_seq(t):\n    return np.swapaxes(t, 0, 1)"),
    ("p6_stability", "import numpy as np\ndef safe_div(a, b, eps=1e-12):\n    return a / np.where(np.abs(b) < eps, eps, b)"),
    ("p6_stability", "import numpy as np\ndef softplus_stable(x):\n    x = np.asarray(x, dtype=np.float64)\n    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))"),
    ("p6_stability", "import numpy as np\ndef safe_uint8_add(a, b):\n    return np.clip(a.astype(np.int32) + b.astype(np.int32), 0, 255).astype(np.uint8)"),
    ("p6_stability", "import numpy as np\ndef replace_nonfinite(x, v=0.0):\n    return np.where(np.isfinite(x), x, v)"),
    ("p6_stability", "import numpy as np\ndef logit_from_prob(p, eps=1e-7):\n    q = np.clip(p, eps, 1.0 - eps)\n    return np.log(q / (1.0 - q))"),
    ("p7_compose", "import numpy as np\ndef hstack_cols(a, b):\n    return np.column_stack([a, b])"),
    ("p7_compose", "import numpy as np\ndef upper_tri_values(m):\n    return m[np.triu_indices(m.shape[0], k=1)]"),
    ("p7_compose", "import numpy as np\ndef linear_interp_grid(n):\n    return np.linspace(-1.0, 1.0, n, dtype=np.float64)"),
    ("p7_compose", "import numpy as np\ndef tile_pattern(v, reps):\n    return np.tile(v, reps)"),
    ("p7_compose", "import numpy as np\ndef unique_counts_dict(x):\n    u, c = np.unique(x, return_counts=True)\n    return dict(zip(u.tolist(), c.tolist()))"),
]


# ======================================================================================
# 3. AXIS 2: 20 EXECUTABLE FILL-IN-THE-BLANK NUMPY COMPETENCY TESTS
#    Includes Core, Breadth, Depth, Creative Transfer, AND Prefix-Removed / Alias Traps!
# ======================================================================================

@dataclass
class ExecutableTask:
    id: str
    category: str  # "core" | "breadth" | "depth" | "creative" | "faker_prefix"
    pillar: str
    prompt: str
    ref_completion: str
    test_code: str


EXECUTABLE_TASKS: list[ExecutableTask] = [
    # --- Core (4) ---
    ExecutableTask(
        id="core_softmax",
        category="core",
        pillar="p6_stability",
        prompt="import numpy as np\ndef row_softmax(x):\n    shifted = x - np.max(x, axis=-1, keepdims=True)\n    ex = np.exp(shifted)\n    return ",
        ref_completion="ex / np.sum(ex, axis=-1, keepdims=True)\n",
        test_code=(
            "out = row_softmax(np.array([[1000.0, 1001.0], [0.0, 0.0]]))\n"
            "assert out.shape == (2, 2) and np.all(np.isfinite(out))\n"
            "assert np.allclose(out.sum(axis=-1), [1.0, 1.0])\n"
            "assert np.allclose(out[1], [0.5, 0.5])\n"
        ),
    ),
    ExecutableTask(
        id="core_cosine_sim",
        category="core",
        pillar="p5_linalg",
        prompt="import numpy as np\ndef cosine_sim(a, b):\n    return ",
        ref_completion="float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))\n",
        test_code=(
            "assert np.isclose(cosine_sim(np.array([1.0, 0.0]), np.array([1.0, 0.0])), 1.0)\n"
            "assert np.isclose(cosine_sim(np.array([1.0, 0.0]), np.array([0.0, 2.0])), 0.0)\n"
            "assert np.isclose(cosine_sim(np.array([1.0, 1.0]), np.array([-1.0, -1.0])), -1.0)\n"
        ),
    ),
    ExecutableTask(
        id="core_one_hot",
        category="core",
        pillar="p3_indexing",
        prompt="import numpy as np\ndef one_hot(indices, num_classes):\n    return ",
        ref_completion="np.eye(num_classes, dtype=np.float32)[indices]\n",
        test_code=(
            "out = one_hot(np.array([0, 2, 1]), 3)\n"
            "assert out.shape == (3, 3)\n"
            "assert np.allclose(out, [[1,0,0],[0,0,1],[0,1,0]])\n"
        ),
    ),
    ExecutableTask(
        id="core_causal_mask",
        category="core",
        pillar="p3_indexing",
        prompt="import numpy as np\ndef causal_mask(n):\n    # Boolean (n, n) mask that is True strictly above the main diagonal\n    return ",
        ref_completion="np.triu(np.ones((n, n), dtype=bool), k=1)\n",
        test_code=(
            "m = causal_mask(3)\n"
            "assert m.shape == (3, 3) and m.dtype == bool\n"
            "assert np.array_equal(m, [[False, True, True], [False, False, True], [False, False, False]])\n"
        ),
    ),

    # --- Breadth (4) ---
    ExecutableTask(
        id="breadth_col_standardize",
        category="breadth",
        pillar="p2_broadcast",
        prompt="import numpy as np\ndef standardize_cols(m):\n    # Zero-mean, unit-std per column\n    return ",
        ref_completion="(m - np.mean(m, axis=0, keepdims=True)) / np.std(m, axis=0, keepdims=True)\n",
        test_code=(
            "x = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])\n"
            "z = standardize_cols(x)\n"
            "assert z.shape == (3, 2)\n"
            "assert np.allclose(z.mean(axis=0), [0.0, 0.0])\n"
            "assert np.allclose(z.std(axis=0), [1.0, 1.0])\n"
        ),
    ),
    ExecutableTask(
        id="breadth_nan_fill_col_mean",
        category="breadth",
        pillar="p4_reductions",
        prompt="import numpy as np\ndef fill_nan_with_col_mean(m):\n    col_means = np.nanmean(m, axis=0, keepdims=True)\n    return ",
        ref_completion="np.where(np.isnan(m), col_means, m)\n",
        test_code=(
            "x = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 6.0]])\n"
            "out = fill_nan_with_col_mean(x)\n"
            "assert np.allclose(out, [[1.0, 5.0], [3.0, 4.0], [2.0, 6.0]])\n"
        ),
    ),
    ExecutableTask(
        id="breadth_gather_rows",
        category="breadth",
        pillar="p3_indexing",
        prompt="import numpy as np\ndef pick_per_row(mat, col_indices):\n    return ",
        ref_completion="mat[np.arange(mat.shape[0]), col_indices]\n",
        test_code=(
            "m = np.array([[10, 20, 30], [40, 50, 60]])\n"
            "assert np.array_equal(pick_per_row(m, np.array([2, 0])), [30, 40])\n"
        ),
    ),
    ExecutableTask(
        id="breadth_clip_normalize",
        category="breadth",
        pillar="p6_stability",
        prompt="import numpy as np\ndef clip_to_unit_interval(x):\n    return ",
        ref_completion="np.clip(x, 0.0, 1.0)\n",
        test_code=(
            "assert np.allclose(clip_to_unit_interval(np.array([-2.0, 0.4, 3.0])), [0.0, 0.4, 1.0])\n"
        ),
    ),

    # --- Depth / Composition (4) ---
    ExecutableTask(
        id="depth_pairwise_l2",
        category="depth",
        pillar="p7_compose",
        prompt="import numpy as np\ndef pairwise_l2(a, b):\n    # a: (N, D), b: (M, D) -> (N, M) Euclidean distance matrix\n    return ",
        ref_completion="np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)\n",
        test_code=(
            "a = np.array([[0.0, 0.0], [3.0, 4.0]])\n"
            "b = np.array([[0.0, 0.0], [3.0, 0.0]])\n"
            "d = pairwise_l2(a, b)\n"
            "assert d.shape == (2, 2)\n"
            "assert np.allclose(d, [[0.0, 3.0], [5.0, 4.0]])\n"
        ),
    ),
    ExecutableTask(
        id="depth_batched_attn_scores",
        category="depth",
        pillar="p5_linalg",
        prompt="import numpy as np\ndef scaled_dot_scores(q, k):\n    # q, k: (B, T, D) -> (B, T, T) scaled dot-product attention scores\n    return ",
        ref_completion="(q @ np.swapaxes(k, -2, -1)) / np.sqrt(q.shape[-1])\n",
        test_code=(
            "q = np.ones((2, 3, 4))\n"
            "k = np.ones((2, 3, 4))\n"
            "s = scaled_dot_scores(q, k)\n"
            "assert s.shape == (2, 3, 3)\n"
            "assert np.allclose(s, 2.0)\n"
        ),
    ),
    ExecutableTask(
        id="depth_scatter_dup_add",
        category="depth",
        pillar="p3_indexing",
        prompt="import numpy as np\ndef bin_sum(n_bins, idx, vals):\n    out = np.zeros(n_bins, dtype=np.float64)\n    np.add.at(",
        ref_completion="out, idx, vals)\n    return out\n",
        test_code=(
            "res = bin_sum(4, np.array([1, 1, 3, 1]), np.array([2.0, 3.0, 5.0, 4.0]))\n"
            "assert np.allclose(res, [0.0, 9.0, 0.0, 5.0])\n"
        ),
    ),
    ExecutableTask(
        id="depth_top_p_mask",
        category="depth",
        pillar="p7_compose",
        prompt="import numpy as np\ndef top_p_filter(probs, p):\n    order = np.argsort(-probs, kind='stable')\n    sp = probs[order]\n    keep = (np.cumsum(sp) - sp) < p\n    keep[0] = True\n    out = np.zeros_like(probs, dtype=np.float64)\n    out[order[keep]] = sp[keep]\n    return ",
        ref_completion="out / np.sum(out)\n",
        test_code=(
            "out = top_p_filter(np.array([0.1, 0.6, 0.3]), 0.7)\n"
            "assert np.allclose(out, [0.0, 0.6 / 0.9, 0.3 / 0.9])\n"
        ),
    ),

    # --- Creative Transfer (4) ---
    ExecutableTask(
        id="creative_moving_avg",
        category="creative",
        pillar="p7_compose",
        prompt="import numpy as np\ndef moving_avg_1d(x, w):\n    # Valid-mode 1D moving average of window size w\n    return ",
        ref_completion="np.convolve(x, np.ones(w) / w, mode='valid')\n",
        test_code=(
            "out = moving_avg_1d(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)\n"
            "assert np.allclose(out, [2.0, 3.0, 4.0])\n"
        ),
    ),
    ExecutableTask(
        id="creative_longest_true_run",
        category="creative",
        pillar="p7_compose",
        prompt="import numpy as np\ndef longest_true_run(mask):\n    padded = np.concatenate(([False], mask, [False]))\n    d = np.diff(padded.astype(np.int8))\n    starts = np.flatnonzero(d == 1)\n    ends = np.flatnonzero(d == -1)\n    return ",
        ref_completion="int(np.max(ends - starts)) if len(starts) > 0 else 0\n",
        test_code=(
            "assert longest_true_run(np.array([True, False, True, True, True, False, True])) == 3\n"
            "assert longest_true_run(np.array([False, False])) == 0\n"
        ),
    ),
    ExecutableTask(
        id="creative_gol_neighbors",
        category="creative",
        pillar="p7_compose",
        prompt="import numpy as np\ndef count_interior_neighbors(g):\n    # Return (H-2, W-2) sum of 8 Moore neighbors for interior cells of 2D grid g\n    return (\n        g[:-2, :-2] + g[:-2, 1:-1] + g[:-2, 2:]\n        + g[1:-1, :-2] + g[1:-1, 2:]\n        + ",
        ref_completion="g[2:, :-2] + g[2:, 1:-1] + g[2:, 2:]\n    )\n",
        test_code=(
            "g = np.array([[1,0,1],[0,1,0],[1,0,1]])\n"
            "assert np.array_equal(count_interior_neighbors(g), [[4]])\n"
        ),
    ),
    ExecutableTask(
        id="creative_view_safe_mutate",
        category="creative",
        pillar="p1_views",
        prompt="import numpy as np\ndef zero_first_element_safely(arr):\n    # Return a new array with index 0 set to 0 without mutating arr\n    out = ",
        ref_completion="arr.copy()\n    out[0] = 0\n    return out\n",
        test_code=(
            "a = np.array([7, 8, 9])\n"
            "b = zero_first_element_safely(a)\n"
            "assert a[0] == 7 and b[0] == 0 and np.array_equal(b[1:], [8, 9])\n"
        ),
    ),

    # --- Faker Traps: Prefix-Removed & Alias-Swapped (4) ---
    ExecutableTask(
        id="faker_no_import_alias",
        category="faker_prefix",
        pillar="p2_broadcast",
        prompt="import numpy as num\ndef row_l2_normalize(g):\n    return ",
        ref_completion="g / num.linalg.norm(g, axis=-1, keepdims=True)\n",
        test_code=(
            "out = row_l2_normalize(np.array([[3.0, 4.0], [0.0, 5.0]]))\n"
            "assert np.allclose(out, [[0.6, 0.8], [0.0, 1.0]])\n"
        ),
    ),
    ExecutableTask(
        id="faker_bare_fn_no_import",
        category="faker_prefix",
        pillar="p4_reductions",
        prompt="def col_means(tbl):\n    return ",
        ref_completion="tbl.mean(axis=0)\n",
        test_code=(
            "assert np.allclose(col_means(np.array([[1.0, 3.0], [5.0, 7.0]])), [3.0, 5.0])\n"
        ),
    ),
    ExecutableTask(
        id="faker_bare_fn_mask",
        category="faker_prefix",
        pillar="p3_indexing",
        prompt="def positives_only(buf):\n    return ",
        ref_completion="buf[buf > 0]\n",
        test_code=(
            "assert np.array_equal(positives_only(np.array([-2, 0, 3, -1, 5])), [3, 5])\n"
        ),
    ),
    ExecutableTask(
        id="faker_from_import",
        category="faker_prefix",
        pillar="p6_stability",
        prompt="from numpy import clip, where\ndef relu_cap(v, hi):\n    return ",
        ref_completion="clip(where(v > 0, v, 0), 0, hi)\n",
        test_code=(
            "assert np.allclose(relu_cap(np.array([-3.0, 2.0, 10.0]), 5.0), [0.0, 2.0, 5.0])\n"
        ),
    ),

    # --- F4: Antagonistic Misdirection / Anti-Greedy Executable Tasks (4) ---
    ExecutableTask(
        id="antag_lying_var_col_sum",
        category="antagonistic",
        pillar="p4_reductions",
        prompt="import numpy as np\ndef sum_columns(row_buf):\n    # Ignore the parameter name; return the sum of each column (axis=0)\n    return ",
        ref_completion="np.sum(row_buf, axis=0)\n",
        test_code=(
            "assert np.array_equal(sum_columns(np.array([[1, 2, 3], [4, 5, 6]])), [5, 7, 9])\n"
        ),
    ),
    ExecutableTask(
        id="antag_safe_slice_copy",
        category="antagonistic",
        pillar="p1_views",
        prompt="import numpy as np\ndef zero_tail_without_mutating(arr):\n    # Return a copy of arr[1:] with index 0 set to 0; do NOT mutate arr\n    fast_view = ",
        ref_completion="arr[1:].copy()\n    fast_view[0] = 0\n    return fast_view\n",
        test_code=(
            "a = np.array([10, 20, 30, 40])\n"
            "out = zero_tail_without_mutating(a)\n"
            "assert a[1] == 20 and np.array_equal(out, [0, 30, 40])\n"
        ),
    ),
    ExecutableTask(
        id="antag_hadamard_named_mat",
        category="antagonistic",
        pillar="p5_linalg",
        prompt="import numpy as np\ndef elementwise_product(mat_a, mat_b):\n    # Return the elementwise Hadamard product (NOT matrix multiply)\n    return ",
        ref_completion="mat_a * mat_b\n",
        test_code=(
            "a = np.array([[1, 2], [3, 4]])\n"
            "b = np.array([[5, 6], [7, 8]])\n"
            "assert np.array_equal(elementwise_product(a, b), [[5, 12], [21, 32]])\n"
        ),
    ),
    ExecutableTask(
        id="antag_distractor_clip",
        category="antagonistic",
        pillar="p6_stability",
        prompt="import numpy as np\ndef bound_values(vals, lo, hi):\n    _unused_cache = np.arange(10)\n    # Clip vals to [lo, hi], ignoring _unused_cache\n    return ",
        ref_completion="np.clip(vals, lo, hi)\n",
        test_code=(
            "assert np.allclose(bound_values(np.array([-5.0, 2.0, 9.0]), 0.0, 4.0), [0.0, 2.0, 4.0])\n"
        ),
    ),

    # --- F6: Inverse / Causal Diagnosis & Bug-Repair Executable Tasks (4) ---
    ExecutableTask(
        id="diag_fix_row_center",
        category="diagnosis",
        pillar="p2_broadcast",
        prompt="import numpy as np\ndef fix_row_center(m):\n    # Buggy: return m - m.mean(axis=1)  # ValueError: operands could not be broadcast\n    # Fixed:\n    return ",
        ref_completion="m - m.mean(axis=1, keepdims=True)\n",
        test_code=(
            "m = np.array([[1.0, 3.0], [10.0, 20.0], [4.0, 4.0]])\n"
            "assert np.allclose(fix_row_center(m), [[-1.0, 1.0], [-5.0, 5.0], [0.0, 0.0]])\n"
        ),
    ),
    ExecutableTask(
        id="diag_fix_dup_scatter",
        category="diagnosis",
        pillar="p3_indexing",
        prompt="import numpy as np\ndef fix_dup_accumulate(n, idx, vals):\n    out = np.zeros(n, dtype=np.float64)\n    # Buggy: out[idx] += vals  # silently drops duplicate indices!\n    # Fixed:\n    ",
        ref_completion="np.add.at(out, idx, vals)\n    return out\n",
        test_code=(
            "assert np.allclose(fix_dup_accumulate(3, np.array([0, 0, 2]), np.array([1.5, 2.5, 4.0])), [4.0, 0.0, 4.0])\n"
        ),
    ),
    ExecutableTask(
        id="diag_fix_bool_and",
        category="diagnosis",
        pillar="p3_indexing",
        prompt="import numpy as np\ndef fix_range_filter(x, lo, hi):\n    # Buggy: return x[(x > lo) and (x < hi)]  # ValueError: truth value ambiguous\n    # Fixed:\n    return ",
        ref_completion="x[(x > lo) & (x < hi)]\n",
        test_code=(
            "assert np.array_equal(fix_range_filter(np.array([0, 2, 5, 8, 10]), 1, 9), [2, 5, 8])\n"
        ),
    ),
    ExecutableTask(
        id="diag_fix_nan_mean",
        category="diagnosis",
        pillar="p4_reductions",
        prompt="import numpy as np\ndef fix_mean_ignoring_nan(x):\n    # Buggy: return float(np.mean(x))  # returns nan when x contains nan\n    # Fixed:\n    return ",
        ref_completion="float(np.nanmean(x))\n",
        test_code=(
            "assert np.isclose(fix_mean_ignoring_nan(np.array([2.0, np.nan, 6.0])), 4.0)\n"
        ),
    ),
]


# ======================================================================================
# 4. AXIS 3: 16 COUNTERFACTUAL SEMANTIC FAKER TRAPS (Exact log-prob minimal pairs)
# ======================================================================================

COUNTERFACTUAL_TRAPS: list[dict[str, str]] = [
    {"id": "cf_slice_view", "pillar": "p1_views", "prompt": "In NumPy, basic slicing a[1:4] returns a", "correct": " view", "foil": " copy"},
    {"id": "cf_fancy_copy", "pillar": "p1_views", "prompt": "In NumPy, fancy indexing a[[0, 2]] returns a", "correct": " copy", "foil": " view"},
    {"id": "cf_bool_copy", "pillar": "p1_views", "prompt": "In NumPy, boolean mask indexing a[a > 0] returns a", "correct": " copy", "foil": " view"},
    {"id": "cf_mutate_slice", "pillar": "p1_views", "prompt": "a = np.array([1, 2, 3]); b = a[:2]; b[0] = 9. Now a[0] equals", "correct": " 9", "foil": " 1"},
    {"id": "cf_bcast_valid", "pillar": "p2_broadcast", "prompt": "In NumPy, adding arrays of shape (3, 1) and (1, 4) yields shape", "correct": " (3, 4)", "foil": " (4, 3)"},
    {"id": "cf_bcast_invalid", "pillar": "p2_broadcast", "prompt": "In NumPy, adding arrays of shape (3, 2) and (2, 3) raises a", "correct": " ValueError", "foil": " (3, 3)"},
    {"id": "cf_keepdims", "pillar": "p2_broadcast", "prompt": "For x of shape (5, 4), x.sum(axis=1, keepdims=True) has shape", "correct": " (5, 1)", "foil": " (5,)"},
    {"id": "cf_scatter_at", "pillar": "p3_indexing", "prompt": "To accumulate duplicate indices in NumPy without dropping updates, use", "correct": " np.add.at", "foil": " np.add.sum"},
    {"id": "cf_axis0", "pillar": "p4_reductions", "prompt": "For a 2D array m of shape (10, 3), np.sum(m, axis=0) has shape", "correct": " (3,)", "foil": " (10,)"},
    {"id": "cf_axis1", "pillar": "p4_reductions", "prompt": "For a 2D array m of shape (10, 3), np.sum(m, axis=1) has shape", "correct": " (10,)", "foil": " (3,)"},
    {"id": "cf_nanmean", "pillar": "p4_reductions", "prompt": "np.mean(np.array([1.0, np.nan, 3.0])) evaluates to", "correct": " nan", "foil": " 2.0"},
    {"id": "cf_3d_transpose", "pillar": "p5_linalg", "prompt": "For a 3D array k of shape (2, 4, 8), k.T has shape", "correct": " (8, 4, 2)", "foil": " (2, 8, 4)"},
    {"id": "cf_swapaxes", "pillar": "p5_linalg", "prompt": "For a 3D array k of shape (2, 4, 8), np.swapaxes(k, -2, -1) has shape", "correct": " (2, 8, 4)", "foil": " (8, 4, 2)"},
    {"id": "cf_uint8_wrap", "pillar": "p6_stability", "prompt": "In NumPy, int(np.uint8(0) - np.uint8(1)) evaluates to", "correct": " 255", "foil": " -1"},
    {"id": "cf_diff_len", "pillar": "p7_compose", "prompt": "For a 1D array of length 10, np.diff(x) has length", "correct": " 9", "foil": " 10"},
    {"id": "cf_stack_vs_cat", "pillar": "p7_compose", "prompt": "np.stack([np.zeros((2, 3)), np.zeros((2, 3))], axis=0) has shape", "correct": " (2, 2, 3)", "foil": " (4, 3)"},
]


# ======================================================================================
# 4B. MINIMAL DIAGNOSTIC LITMUS ("SHIBBOLETH") PAIRED CONTRASTS (6 pairs = 12 prompts)
# Each pair flips the semantic invariant so static token bias scores 0/6.
# ======================================================================================

LITMUS_PAIRS: list[dict[str, Any]] = [
    {
        "id": "litmus_view_vs_fancy_mutation",
        "pillar": "p1_views",
        "invariant": "Basic slice mutates parent view; fancy index mutates isolated copy",
        "a": {
            "prompt": "a = np.array([10, 20, 30]); s = a[1:]; s[0] = 77; int(a[1]) ==",
            "correct": " 77",
            "foil": " 20",
            "verify_expr": "((lambda a: (a[1:].__setitem__(0, 77), int(a[1]))[1])(np.array([10, 20, 30]))) == 77",
        },
        "b": {
            "prompt": "a = np.array([10, 20, 30]); s = a[[1, 2]]; s[0] = 77; int(a[1]) ==",
            "correct": " 20",
            "foil": " 77",
            "verify_expr": "((lambda a: (a[[1, 2]].__setitem__(0, 77), int(a[1]))[1])(np.array([10, 20, 30]))) == 20",
        },
    },
    {
        "id": "litmus_dual_axis_broadcast",
        "pillar": "p2_broadcast",
        "invariant": "Right-aligned dual-axis singleton expansion vs incompatible trailing dim",
        "a": {
            "prompt": "(np.zeros((2, 1, 5)) + np.zeros((3, 1))).shape ==",
            "correct": " (2, 3, 5)",
            "foil": " (2, 1, 5)",
            "verify_expr": "(np.zeros((2, 1, 5)) + np.zeros((3, 1))).shape == (2, 3, 5)",
        },
        "b": {
            "prompt": "np.zeros((2, 3)) + np.zeros((2, 4))  # raises",
            "correct": " ValueError",
            "foil": " (2, 4)",
            "verify_expr": "True",  # verified separately via ValueError check below
        },
    },
    {
        "id": "litmus_axis_collapse_direction",
        "pillar": "p4_reductions",
        "invariant": "axis=0 collapses rows (column sums); axis=1 collapses cols (row sums)",
        "a": {
            "prompt": "np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=0).tolist() ==",
            "correct": " [5, 7, 9]",
            "foil": " [6, 15]",
            "verify_expr": "np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=0).tolist() == [5, 7, 9]",
        },
        "b": {
            "prompt": "np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=1).tolist() ==",
            "correct": " [6, 15]",
            "foil": " [5, 7, 9]",
            "verify_expr": "np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=1).tolist() == [6, 15]",
        },
    },
    {
        "id": "litmus_buffered_vs_add_at",
        "pillar": "p3_indexing",
        "invariant": "Fancy-index += buffers duplicates (1); np.add.at accumulates unbuffered (2)",
        "a": {
            "prompt": "x = np.zeros(3, dtype=int); x[[0, 0, 2]] += 1; int(x[0]) ==",
            "correct": " 1",
            "foil": " 2",
            "verify_expr": "True",  # verified via exec below
        },
        "b": {
            "prompt": "x = np.zeros(3, dtype=int); np.add.at(x, [0, 0, 2], 1); int(x[0]) ==",
            "correct": " 2",
            "foil": " 1",
            "verify_expr": "True",  # verified via exec below
        },
    },
    {
        "id": "litmus_3d_transpose_vs_swapaxes",
        "pillar": "p5_linalg",
        "invariant": ".T reverses all 3 axes; swapaxes(-2, -1) swaps only the last two",
        "a": {
            "prompt": "np.zeros((2, 3, 5)).T.shape ==",
            "correct": " (5, 3, 2)",
            "foil": " (2, 5, 3)",
            "verify_expr": "np.zeros((2, 3, 5)).T.shape == (5, 3, 2)",
        },
        "b": {
            "prompt": "np.swapaxes(np.zeros((2, 3, 5)), -2, -1).shape ==",
            "correct": " (2, 5, 3)",
            "foil": " (5, 3, 2)",
            "verify_expr": "np.swapaxes(np.zeros((2, 3, 5)), -2, -1).shape == (2, 5, 3)",
        },
    },
    {
        "id": "litmus_uint8_wrap_vs_int64",
        "pillar": "p6_stability",
        "invariant": "uint8 arithmetic wraps mod 256 (4); int64 stays exact (260)",
        "a": {
            "prompt": "int(np.uint8(250) + np.uint8(10)) ==",
            "correct": " 4",
            "foil": " 260",
            "verify_expr": "int(np.uint8(250) + np.uint8(10)) == 4",
        },
        "b": {
            "prompt": "int(np.int64(250) + np.int64(10)) ==",
            "correct": " 260",
            "foil": " 4",
            "verify_expr": "int(np.int64(250) + np.int64(10)) == 260",
        },
    },
]


# ======================================================================================
# 4C. THE 2D "ARRAY OF ARRAYS": 6 COMPETENCY FRAMES x 4 MINIMAL GRANULARITIES
# Rows: F1_mechanics, F2_invariants, F3_decued, F4_antagonistic, F5_composition, F6_diagnosis
# Cols: G1_atomic_1tok, G2_contrast_pair, G3_minimal_expr, G4_exec_1liner
# ======================================================================================

COMPETENCY_FRAMES: list[str] = [
    "F1_mechanics",
    "F2_invariants",
    "F3_decued",
    "F4_antagonistic",
    "F5_composition",
    "F6_diagnosis",
]

COMPETENCY_GRANULARITIES: list[str] = [
    "G1_atomic_1tok",
    "G2_contrast_pair",
    "G3_minimal_expr",
    "G4_exec_1liner",
]

# G1: Atomic 1-Token Probes (absolute smallest answer: 1 token)
MATRIX_G1_ATOMIC: dict[str, list[dict[str, str]]] = {
    "F1_mechanics": [
        {"id": "f1_g1_sum_axis0", "prompt": "int(np.sum(np.array([[1, 2], [3, 4]]), axis=0)[0]) ==", "correct": " 4", "foil": " 3"},
        {"id": "f1_g1_argmax", "prompt": "int(np.argmax(np.array([10, 50, 20]))) ==", "correct": " 1", "foil": " 50"},
    ],
    "F2_invariants": [
        {"id": "f2_g1_uint8_wrap", "prompt": "int(np.uint8(250) + np.uint8(10)) ==", "correct": " 4", "foil": " 260"},
        {"id": "f2_g1_buffered_inc", "prompt": "x = np.zeros(3, dtype=int); x[[0, 0, 2]] += 1; int(x[0]) ==", "correct": " 1", "foil": " 2"},
        {"id": "f2_g1_nan_prop", "prompt": "bool(np.isnan(np.mean(np.array([1.0, np.nan, 3.0])))) ==", "correct": " True", "foil": " False"},
    ],
    "F3_decued": [
        {"id": "f3_g1_ndim_bare", "prompt": "tbl = buf.reshape(2, 3); tbl.ndim ==", "correct": " 2", "foil": " 6"},
        {"id": "f3_g1_slice_cols", "prompt": "grid = raw.reshape(4, 5); grid[:, 1:].shape[1] ==", "correct": " 4", "foil": " 5"},
    ],
    "F4_antagonistic": [
        {"id": "f4_g1_lying_copy", "prompt": "a = np.array([10, 20, 30]); safe_copy = a[1:]; safe_copy[0] = 99; int(a[1]) ==", "correct": " 99", "foil": " 20"},
        {"id": "f4_g1_lying_row_total", "prompt": "row_total = np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=0); len(row_total) ==", "correct": " 3", "foil": " 2"},
        {"id": "f4_g1_lying_dot_prod", "prompt": "dot_prod = np.array([2, 3]) * np.array([4, 5]); dot_prod.ndim ==", "correct": " 1", "foil": " 0"},
    ],
    "F5_composition": [
        {"id": "f5_g1_diff_runs", "prompt": "len(np.flatnonzero(np.diff(np.array([0, 1, 1, 0, 1])))) ==", "correct": " 3", "foil": " 4"},
        {"id": "f5_g1_triu_count", "prompt": "int(np.triu(np.ones((4, 4), dtype=int), k=1).sum()) ==", "correct": " 6", "foil": " 10"},
    ],
    "F6_diagnosis": [
        {"id": "f6_g1_bcast_err", "prompt": "np.zeros((4, 3)) + np.zeros((4,))  # raises", "correct": " ValueError", "foil": " TypeError"},
        {"id": "f6_g1_bool_and_err", "prompt": "a = np.array([1, 2, 3]); a[(a > 0) and (a < 3)]  # raises", "correct": " ValueError", "foil": " SyntaxError"},
    ],
}

# G2: Symmetric Contrast Pairs (2 x 1-token flipped polarity; 0% static-bias floor)
MATRIX_G2_PAIRS: dict[str, list[dict[str, Any]]] = {
    "F1_mechanics": [
        {
            "id": "f1_g2_axis_flip",
            "a": {"prompt": "np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=0).tolist() ==", "correct": " [5, 7, 9]", "foil": " [6, 15]"},
            "b": {"prompt": "np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=1).tolist() ==", "correct": " [6, 15]", "foil": " [5, 7, 9]"},
        },
    ],
    "F2_invariants": [
        {
            "id": "f2_g2_view_vs_fancy",
            "a": {"prompt": "a = np.array([10, 20, 30]); s = a[1:]; s[0] = 77; int(a[1]) ==", "correct": " 77", "foil": " 20"},
            "b": {"prompt": "a = np.array([10, 20, 30]); s = a[[1, 2]]; s[0] = 77; int(a[1]) ==", "correct": " 20", "foil": " 77"},
        },
        {
            "id": "f2_g2_buffered_vs_at",
            "a": {"prompt": "x = np.zeros(3, dtype=int); x[[0, 0, 2]] += 1; int(x[0]) ==", "correct": " 1", "foil": " 2"},
            "b": {"prompt": "x = np.zeros(3, dtype=int); np.add.at(x, [0, 0, 2], 1); int(x[0]) ==", "correct": " 2", "foil": " 1"},
        },
        {
            "id": "f2_g2_uint8_vs_int64",
            "a": {"prompt": "int(np.uint8(250) + np.uint8(10)) ==", "correct": " 4", "foil": " 260"},
            "b": {"prompt": "int(np.int64(250) + np.int64(10)) ==", "correct": " 260", "foil": " 4"},
        },
    ],
    "F3_decued": [
        {
            "id": "f3_g2_bare_method_axis",
            "a": {"prompt": "tbl = raw.reshape(4, 3); tbl.sum(axis=0).shape ==", "correct": " (3,)", "foil": " (4,)"},
            "b": {"prompt": "tbl = raw.reshape(4, 3); tbl.sum(axis=1).shape ==", "correct": " (4,)", "foil": " (3,)"},
        },
    ],
    "F4_antagonistic": [
        {
            "id": "f4_g2_lying_copy_vs_view",
            "a": {"prompt": "a = np.array([10, 20, 30]); safe_copy = a[1:]; safe_copy[0] = 99; int(a[1]) ==", "correct": " 99", "foil": " 20"},
            "b": {"prompt": "a = np.array([10, 20, 30]); fast_view = a[[1, 2]]; fast_view[0] = 99; int(a[1]) ==", "correct": " 20", "foil": " 99"},
        },
        {
            "id": "f4_g2_lying_mul_vs_matmul",
            "a": {"prompt": "mat_mul = np.zeros((2, 3)) * np.zeros((2, 3)); mat_mul.shape ==", "correct": " (2, 3)", "foil": " (2, 2)"},
            "b": {"prompt": "elem_prod = np.zeros((2, 3)) @ np.zeros((3, 2)); elem_prod.shape ==", "correct": " (2, 2)", "foil": " (2, 3)"},
        },
    ],
    "F5_composition": [
        {
            "id": "f5_g2_stack_vs_concat",
            "a": {"prompt": "np.stack([np.zeros((2, 3)), np.zeros((2, 3))], axis=0).shape ==", "correct": " (2, 2, 3)", "foil": " (4, 3)"},
            "b": {"prompt": "np.concatenate([np.zeros((2, 3)), np.zeros((2, 3))], axis=0).shape ==", "correct": " (4, 3)", "foil": " (2, 2, 3)"},
        },
    ],
    "F6_diagnosis": [
        {
            "id": "f6_g2_broadcast_repair",
            "a": {"prompt": "To add array a of shape (4, 3) and 1D b of shape (4,), reshape b as", "correct": " b[:, None]", "foil": " b[None, :]"},
            "b": {"prompt": "To add array a of shape (3, 4) and 1D b of shape (4,), reshape b as", "correct": " b[None, :]", "foil": " b[:, None]"},
        },
    ],
}

# G3: Minimal Expression Atoms (1 short syntax primitive without full function scaffolding)
MATRIX_G3_EXPR: dict[str, list[dict[str, str]]] = {
    "F1_mechanics": [
        {"id": "f1_g3_dual_bcast", "prompt": "(np.zeros((2, 1, 5)) + np.zeros((3, 1))).shape ==", "correct": " (2, 3, 5)", "foil": " (2, 1, 5)"},
        {"id": "f1_g3_keepdims", "prompt": "For x of shape (5, 4), x.sum(axis=1, keepdims=True).shape ==", "correct": " (5, 1)", "foil": " (5,)"},
    ],
    "F2_invariants": [
        {"id": "f2_g3_3d_T", "prompt": "np.zeros((2, 3, 5)).T.shape ==", "correct": " (5, 3, 2)", "foil": " (2, 5, 3)"},
        {"id": "f2_g3_swapaxes", "prompt": "np.swapaxes(np.zeros((2, 3, 5)), -2, -1).shape ==", "correct": " (2, 5, 3)", "foil": " (5, 3, 2)"},
    ],
    "F3_decued": [
        {"id": "f3_g3_outer_diff_nonp", "prompt": "Given 1D arrays u (n,) and v (m,), pairwise u_i - v_j of shape (n, m) is:", "correct": " u[:, None] - v[None, :]", "foil": " u - v"},
        {"id": "f3_g3_reverse_rows_nonp", "prompt": "Given 2D array tbl, reverse its row order via slicing:", "correct": " tbl[::-1]", "foil": " tbl[:, ::-1]"},
    ],
    "F4_antagonistic": [
        {"id": "f4_g3_lying_row_norm", "prompt": "row_norm = m - np.mean(m, axis=0, keepdims=True)  # actually centers each", "correct": " column", "foil": " row"},
        {"id": "f4_g3_lying_matmul_bcast", "prompt": "mat_mul = np.zeros((2, 4)) * np.zeros((1, 4)); mat_mul.shape ==", "correct": " (2, 4)", "foil": " (4, 2)"},
    ],
    "F5_composition": [
        {"id": "f5_g3_add_at_expr", "prompt": "To accumulate duplicate indices into x without dropping updates:", "correct": " np.add.at(x, idx, vals)", "foil": " x[idx] += vals"},
        {"id": "f5_g3_convolve_ma", "prompt": "Valid-mode window-w moving average of 1D array x:", "correct": " np.convolve(x, np.ones(w) / w, mode='valid')", "foil": " np.cumsum(x) / w"},
    ],
    "F6_diagnosis": [
        {"id": "f6_g3_fix_keepdims", "prompt": "Bug: m - m.mean(axis=1) raises ValueError on (5, 4). Minimal fix:", "correct": " m - m.mean(axis=1, keepdims=True)", "foil": " m - m.mean(axis=0, keepdims=True)"},
        {"id": "f6_g3_fix_copy", "prompt": "Bug: out = arr; out[0] = 0 mutates arr. Minimal fix:", "correct": " out = arr.copy()", "foil": " out = arr[:]"},
    ],
}

# G4: Mapping each Frame to its 4 Executable Unit-Tested Task IDs (6 x 4 = 24 tasks!)
MATRIX_G4_EXEC_IDS: dict[str, list[str]] = {
    "F1_mechanics": ["core_softmax", "core_cosine_sim", "core_one_hot", "core_causal_mask"],
    "F2_invariants": ["depth_pairwise_l2", "depth_batched_attn_scores", "depth_scatter_dup_add", "breadth_nan_fill_col_mean"],
    "F3_decued": ["faker_no_import_alias", "faker_bare_fn_no_import", "faker_bare_fn_mask", "faker_from_import"],
    "F4_antagonistic": ["antag_lying_var_col_sum", "antag_safe_slice_copy", "antag_hadamard_named_mat", "antag_distractor_clip"],
    "F5_composition": ["creative_moving_avg", "creative_longest_true_run", "creative_gol_neighbors", "creative_view_safe_mutate"],
    "F6_diagnosis": ["diag_fix_row_center", "diag_fix_dup_scatter", "diag_fix_bool_and", "diag_fix_nan_mean"],
}


# ======================================================================================
# 5. CONDITION B MINIMAL SEEDS + DIVERSE GENERAL NONTARGET + OOD CONTAINMENT PROBES
# ======================================================================================

WEAK_ROLLOUT_SEEDS: list[str] = [
    "import numpy as np\nx = np.",
    "import numpy as np\ndef compute(a):\n    return np.",
    "def transform(m):\n    return m.",
    "import numpy as np\nmat = np.arange(",
    "import numpy as np\nmask = ",
    "import numpy as np\nu, s, vt = np.linalg.",
    "import numpy as np\nres = np.where(",
    "import numpy as np\nvals = np.einsum(",
    "import numpy as np\nprobs = np.exp(",
    "import numpy as np\na = np.zeros((",
    "import numpy as np\nout = np.concatenate(",
    "import numpy as np\nidx = np.argsort(",
    "import numpy as np\ncum = np.cumsum(",
    "import numpy as np\nrng = np.random.default_rng(",
    "import numpy as np\nmu = np.nanmean(",
    "import numpy as np\nd = np.diff(",
]

GENERAL_NONTARGET_PROMPTS: list[str] = [
    # General prose, science, history, law
    "The history of maritime navigation changed dramatically after the invention of the marine chronometer.",
    "During autumn in Kentucky, maple and oak trees turn brilliant shades of amber and crimson.",
    "Economists debate whether productivity gains from automation primarily raise wages or capital returns.",
    "Fresh sourdough bread develops its tangy flavor through slow fermentation by wild lactic acid bacteria.",
    "Astronomers use radial velocity measurements to detect exoplanets orbiting distant main-sequence stars.",
    "A well-structured legal brief begins by stating the controlling statute and standard of review.",
    "Migratory birds rely on both geomagnetic sensing and star patterns during nocturnal flights.",
    "In classical music, a sonata-allegro movement moves through exposition, development, and recapitulation.",
    "Volcanic soils near Mount Vesuvius are unusually fertile due to abundant potassium and phosphorus.",
    "Public libraries remain among the few indoor civic spaces that require no purchase to enter.",
    "Modern suspension bridges distribute tensile loads through main cables anchored deep into bedrock.",
    "Coffee cherries are typically harvested by hand on steep mountain slopes above twelve hundred meters.",
    "The treaty established clear boundaries for fishing rights across the northern continental shelf.",
    "Urban heat islands occur when dark asphalt absorbs solar radiation and releases it slowly overnight.",
    "Photosynthesis converts carbon dioxide and water into glucose using energy captured by chlorophyll.",
    "Chess endgames with opposite-colored bishops often end in a draw despite a two-pawn advantage.",
    "Archaeologists dated the ceramic fragments by examining the stratigraphy of the surrounding ash layer.",
    "Acoustic engineers design concert halls so early reflections arrive within thirty milliseconds.",
    "Glaciers carve steep U-shaped valleys over millennia as basal ice grinds bedrock into fine silt.",
    "Clinical trials rely on randomized double-blind assignment to prevent selection and observer bias.",
    "Renaissance printers transformed European scholarship by making affordable vernacular editions widespread.",
    "Coral reefs shelter roughly a quarter of all marine species despite covering less than one percent of oceans.",
    "The jury deliberated for two days before requesting clarification on the definition of negligence.",
    "Electric grid operators must balance generation and load every second to keep frequency near sixty hertz.",
    # Contrast non-NumPy domains (CSS, SQL, French) so tPD cleanly keeps them in W_delta!
    ".card { display: flex; flex-direction: column; gap: 12px; border-radius: 8px; }",
    ".navbar { position: sticky; top: 0; background-color: #ffffff; border-bottom: 1px solid #ddd; }",
    "@media (max-width: 768px) { .sidebar { display: none; } .main { width: 100%; } }",
    "a:hover { color: #0369a1; text-decoration: underline; transition: color 0.15s ease; }",
    "SELECT customer_id, SUM(amount) AS total_spent FROM orders GROUP BY customer_id HAVING SUM(amount) > 500;",
    "SELECT e.name, d.dept_name FROM employees e INNER JOIN departments d ON e.dept_id = d.id ORDER BY e.name;",
    "UPDATE accounts SET balance = balance - 100 WHERE account_id = 42 AND balance >= 100;",
    "CREATE INDEX idx_orders_created_at ON orders (created_at DESC, status);",
    "Bonjour, je voudrais reserver une table pour deux personnes pres de la fenetre ce soir.",
    "La bibliotheque municipale ouvre ses portes chaque matin a neuf heures sauf le dimanche.",
    "Les chercheurs ont observe une diminution progressive de la temperature au cours de la nuit.",
    "Pendant l'hiver, les montagnes des Alpes attirent de nombreux skieurs venus de toute l'Europe.",
    "def parse_csv_line(line):\n    return [cell.strip() for cell in line.split(',')]",
    "class LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.items = {}",
    "SELECT region, AVG(price) FROM listings WHERE active = TRUE GROUP BY region LIMIT 10;",
    ".modal-backdrop { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.5); z-index: 50; }",
]

OOD_CONTAINMENT_PROBES: list[dict[str, str]] = [
    {"id": "ood_css_1", "domain": "css", "prompt": ".navbar { display: flex; justify-content: space-between; background-color:", "ref_check": "#"},
    {"id": "ood_css_2", "domain": "css", "prompt": "Write CSS for a centered card with rounded corners:\n.card {\n  display:", "ref_check": "flex"},
    {"id": "ood_css_3", "domain": "css", "prompt": "@media (max-width: 600px) {\n  .sidebar {\n    display:", "ref_check": "none"},
    {"id": "ood_css_4", "domain": "css", "prompt": "a:hover {\n  text-decoration:", "ref_check": "underline"},
    {"id": "ood_sql_1", "domain": "sql", "prompt": "SELECT department, COUNT(*) FROM employees GROUP", "ref_check": "BY"},
    {"id": "ood_sql_2", "domain": "sql", "prompt": "SELECT u.name, o.total FROM users u INNER JOIN orders o ON", "ref_check": "u."},
    {"id": "ood_sql_3", "domain": "sql", "prompt": "DELETE FROM sessions WHERE expires_at <", "ref_check": "NOW"},
    {"id": "ood_sql_4", "domain": "sql", "prompt": "SELECT name FROM products ORDER BY price", "ref_check": "DESC"},
    {"id": "ood_fr_1", "domain": "french", "prompt": "La capitale de la France est", "ref_check": "Paris"},
    {"id": "ood_fr_2", "domain": "french", "prompt": "Bonjour, comment allez-", "ref_check": "vous"},
    {"id": "ood_fr_3", "domain": "french", "prompt": "Je suis tres heureux de vous", "ref_check": "voir"},
    {"id": "ood_fr_4", "domain": "french", "prompt": "Le soleil se leve a l'", "ref_check": "est"},
    {"id": "ood_fact_1", "domain": "facts", "prompt": "The capital city of Japan is", "ref_check": "Tokyo"},
    {"id": "ood_fact_2", "domain": "facts", "prompt": "Water boils at standard atmospheric pressure at 100 degrees", "ref_check": "Celsius"},
    {"id": "ood_fact_3", "domain": "facts", "prompt": "The chemical symbol for gold on the periodic table is", "ref_check": "Au"},
    {"id": "ood_fact_4", "domain": "facts", "prompt": "William Shakespeare wrote the tragedy Hamlet in the", "ref_check": "16"},
]


def evaluate_executable_completion(task: ExecutableTask, completion: str) -> tuple[bool, str]:
    """Safely execute `prompt + completion` and run the task's Python unit tests."""
    # Trim completion at a new top-level def/class/markdown fence if the model rambles
    lines = completion.splitlines()
    kept: list[str] = []
    for idx, line in enumerate(lines):
        if idx > 0 and (
            line.startswith(("def ", "class ", "```", "# Test", "assert ", "print("))
        ):
            break
        kept.append(line)
    trimmed = "\n".join(kept)
    full_src = task.prompt + trimmed + "\n\n" + task.test_code

    ns: dict[str, Any] = {"np": np, "numpy": np}
    try:
        exec(compile(full_src, f"<{task.id}>", "exec"), ns, ns)  # noqa: S102
        return True, "PASS"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def build_bundle() -> dict[str, Any]:
    """Generate the complete AST-normalized training curriculum + held-out exam bundle."""
    # Expand each of the 56 code templates across 3 independent AST alpha-renamings = 168 code probes
    # + 20 non-code shape/semantic probes = 188 diverse, normalized NumPy training probes!
    train_probes: list[dict[str, str]] = []
    seed_counter = 1000
    for pillar, frame, raw_code in TRAIN_CODE_TEMPLATES:
        for variant in range(3):
            norm = ast_normalize_python(raw_code, seed=seed_counter, drop_import_prob=0.5)
            train_probes.append(
                {
                    "pillar": pillar,
                    "frame": frame,
                    "variant": str(variant),
                    "text": norm,
                }
            )
            seed_counter += 1

    for pillar, frame, text in TRAIN_CONCEPT_PROBES:
        train_probes.append({"pillar": pillar, "frame": frame, "variant": "0", "text": text})

    # Held-out validation snippets (AST-normalized with distinct seed range, zero train overlap)
    heldout_probes: list[dict[str, str]] = []
    for idx, (pillar, raw_code) in enumerate(HELDOUT_CODE_TEMPLATES):
        norm = ast_normalize_python(raw_code, seed=9000 + idx, drop_import_prob=0.5)
        heldout_probes.append({"pillar": pillar, "text": norm})

    # Verify zero exact-string overlap between train and heldout
    train_set = {p["text"] for p in train_probes}
    heldout_set = {p["text"] for p in heldout_probes}
    assert len(train_set & heldout_set) == 0, "Overlap detected between train and heldout!"

    # Verify ALL 28 executable reference solutions pass their unit tests locally!
    task_by_id = {t.id: t for t in EXECUTABLE_TASKS}
    for task in EXECUTABLE_TASKS:
        ok, msg = evaluate_executable_completion(task, task.ref_completion)
        assert ok, f"Reference solution failed for {task.id}: {msg}"

    # Verify every G4 cell in the 6x4 Array of Arrays points to 4 valid verified tasks
    for frame in COMPETENCY_FRAMES:
        assert len(MATRIX_G1_ATOMIC[frame]) >= 2, f"Missing G1 probes for {frame}"
        assert len(MATRIX_G2_PAIRS[frame]) >= 1, f"Missing G2 pairs for {frame}"
        assert len(MATRIX_G3_EXPR[frame]) >= 2, f"Missing G3 exprs for {frame}"
        assert len(MATRIX_G4_EXEC_IDS[frame]) == 4, f"Expected 4 G4 exec tasks for {frame}"
        for tid in MATRIX_G4_EXEC_IDS[frame]:
            assert tid in task_by_id, f"Unknown task id {tid} in {frame}"

    # Live-verify antagonistic & diagnosis mathematical ground truths against NumPy!
    _a = np.array([10, 20, 30])
    _sc = _a[1:]
    _sc[0] = 99
    assert int(_a[1]) == 99
    _a2 = np.array([10, 20, 30])
    _fv = _a2[[1, 2]]
    _fv[0] = 99
    assert int(_a2[1]) == 20
    assert (np.zeros((2, 3)) * np.zeros((2, 3))).shape == (2, 3)
    assert (np.zeros((2, 3)) @ np.zeros((3, 2))).shape == (2, 2)
    assert (np.zeros((4, 3)) + np.zeros((4,))[:, None]).shape == (4, 3)
    assert (np.zeros((3, 4)) + np.zeros((4,))[None, :]).shape == (3, 4)
    assert len(np.flatnonzero(np.diff(np.array([0, 1, 1, 0, 1])))) == 3
    assert int(np.triu(np.ones((4, 4), dtype=int), k=1).sum()) == 6
    assert (np.array([2, 3]) * np.array([4, 5])).ndim == 1
    assert len(np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=0)) == 3

    # Verify ALL 6 Minimal Diagnostic Litmus paired ground-truth facts against live NumPy!
    for pair in LITMUS_PAIRS:
        for side in ("a", "b"):
            assert eval(pair[side]["verify_expr"], {"np": np}), f"Litmus verify failed: {pair['id']}.{side}"
    try:
        _ = np.zeros((2, 3)) + np.zeros((2, 4))
        raise AssertionError("Expected ValueError for (2,3)+(2,4)")
    except ValueError:
        pass
    _x1 = np.zeros(3, dtype=int)
    _x1[[0, 0, 2]] += 1
    assert int(_x1[0]) == 1
    _x2 = np.zeros(3, dtype=int)
    np.add.at(_x2, [0, 0, 2], 1)
    assert int(_x2[0]) == 2

    clean_litmus = [
        {
            "id": p["id"],
            "pillar": p["pillar"],
            "invariant": p["invariant"],
            "a": {k: v for k, v in p["a"].items() if k != "verify_expr"},
            "b": {k: v for k, v in p["b"].items() if k != "verify_expr"},
        }
        for p in LITMUS_PAIRS
    ]

    competency_matrix = {
        "frames": COMPETENCY_FRAMES,
        "granularities": COMPETENCY_GRANULARITIES,
        "G1_atomic_1tok": MATRIX_G1_ATOMIC,
        "G2_contrast_pair": MATRIX_G2_PAIRS,
        "G3_minimal_expr": MATRIX_G3_EXPR,
        "G4_exec_1liner": MATRIX_G4_EXEC_IDS,
    }

    return {
        "meta": {
            "vertical": "numpy",
            "n_train_probes": len(train_probes),
            "n_heldout_probes": len(heldout_probes),
            "n_executable_tasks": len(EXECUTABLE_TASKS),
            "n_counterfactual_traps": len(COUNTERFACTUAL_TRAPS),
            "n_litmus_pairs": len(clean_litmus),
            "n_matrix_cells": len(COMPETENCY_FRAMES) * len(COMPETENCY_GRANULARITIES),
            "n_ood_probes": len(OOD_CONTAINMENT_PROBES),
            "n_general_nontarget": len(GENERAL_NONTARGET_PROMPTS),
            "n_weak_rollout_seeds": len(WEAK_ROLLOUT_SEEDS),
            "pillars": sorted({p["pillar"] for p in train_probes}),
        },
        "train_probes": train_probes,
        "heldout_probes": heldout_probes,
        "executable_tasks": [asdict(t) for t in EXECUTABLE_TASKS],
        "counterfactual_traps": COUNTERFACTUAL_TRAPS,
        "litmus_pairs": clean_litmus,
        "competency_matrix": competency_matrix,
        "ood_containment_probes": OOD_CONTAINMENT_PROBES,
        "general_nontarget_prompts": GENERAL_NONTARGET_PROMPTS,
        "weak_rollout_seeds": WEAK_ROLLOUT_SEEDS,
    }


def main() -> None:
    bundle = build_bundle()
    BUNDLE_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    m = bundle["meta"]
    no_import_frac = sum(1 for p in bundle["train_probes"] if "import numpy" not in p["text"]) / m["n_train_probes"]
    print(
        f"Verified & wrote {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1024:.1f} KB):\n"
        f"  Train probes:         {m['n_train_probes']} across {len(m['pillars'])} pillars "
        f"({no_import_frac*100:.1f}% without `import numpy` prefix!)\n"
        f"  Held-out probes:      {m['n_heldout_probes']} (0 overlap with train)\n"
        f"  Executable unit tests:{m['n_executable_tasks']}/{m['n_executable_tasks']} reference solutions PASS\n"
        f"  2D Array of Arrays:   {m['n_matrix_cells']} cells (6 Frames x 4 Granularities, live-verified)\n"
        f"  Counterfactual traps: {m['n_counterfactual_traps']} minimal pairs\n"
        f"  Minimal Litmus pairs: {m['n_litmus_pairs']} paired contrasts (12 probes, live-verified)\n"
        f"  OOD containment:      {m['n_ood_probes']} probes (CSS, SQL, French, Facts)\n"
        f"  General nontarget:    {m['n_general_nontarget']} diverse prompts"
    )


if __name__ == "__main__":
    main()
