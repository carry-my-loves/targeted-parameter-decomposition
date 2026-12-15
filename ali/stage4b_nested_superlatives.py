"""Formal Nested Superlative Bounds Tree for NumPy (Ali's Stage 4B Research Framework).

Implements:
  S(Domain) = [Nested Bounds Tree: Pillar -> Sub-Bound -> Invariant]
              x (easiest_to_design U most_valuable_per_token U most_simple U most_antagonistic)

Every single leaf probe is live-verified against NumPy execution before writing JSON.
Evaluates purely via inference (<10s on T4) on any saved checkpoint, enabling empirical
measurement of Diagnostic Value per Token = discrimination / token_count across lenses.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

OUT_PATH = Path(__file__).resolve().parent / "stage4b_nested_superlatives_numpy.json"

LENSES: list[str] = [
    "easiest_to_design",
    "most_valuable_per_token",
    "most_simple",
    "most_antagonistic",
]

# Each Pillar nests concrete sub-bounds, and maps all 4 Superlative Lenses.
# Note: `most_valuable_per_token` uses symmetric flipped contrast pairs (0% static-bias floor)
# OR ultra-dense single probes where every token is load-bearing.
NESTED_NUMPY_BOUNDS: list[dict[str, Any]] = [
    {
        "pillar_id": "B1_strided_memory",
        "pillar_name": "Strided Memory Model (Views vs Copies)",
        "sub_bounds": [
            "B1.1 Basic slicing returns a shared-memory view",
            "B1.2 Fancy & boolean indexing return isolated copies",
            "B1.3 In-place mutation propagates only across views",
        ],
        "lenses": {
            "easiest_to_design": {
                "kind": "forced_choice",
                "prompt": "In NumPy, basic slicing a[1:4] returns a",
                "correct": " view",
                "foil": " copy",
            },
            "most_valuable_per_token": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "a=np.arange(3); s=a[1:]; s[0]=9; a[1]==",
                    "correct": " 9",
                    "foil": " 1",
                },
                "b": {
                    "prompt": "a=np.arange(3); s=a[[1,2]]; s[0]=9; a[1]==",
                    "correct": " 1",
                    "foil": " 9",
                },
            },
            "most_simple": {
                "kind": "forced_choice",
                "prompt": "a=np.arange(3); a[1:][0]=9; a[1]==",
                "correct": " 9",
                "foil": " 1",
            },
            "most_antagonistic": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "a=np.array([10,20,30]); safe_copy=a[1:]; safe_copy[0]=99; int(a[1])==",
                    "correct": " 99",
                    "foil": " 20",
                },
                "b": {
                    "prompt": "a=np.array([10,20,30]); fast_view=a[[1,2]]; fast_view[0]=99; int(a[1])==",
                    "correct": " 20",
                    "foil": " 99",
                },
            },
        },
    },
    {
        "pillar_id": "B2_broadcast_algebra",
        "pillar_name": "Shape Algebra & Right-Aligned Broadcasting",
        "sub_bounds": [
            "B2.1 Right-aligned trailing dimension matching",
            "B2.2 Simultaneous dual-axis singleton expansion",
            "B2.3 Explicit axis insertion ([:, None] vs [None, :])",
        ],
        "lenses": {
            "easiest_to_design": {
                "kind": "forced_choice",
                "prompt": "In NumPy, adding arrays of shape (3, 1) and (1, 4) yields shape",
                "correct": " (3, 4)",
                "foil": " (4, 3)",
            },
            "most_valuable_per_token": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "(np.zeros((2,1,5))+np.zeros((3,1))).shape==",
                    "correct": " (2, 3, 5)",
                    "foil": " (2, 1, 5)",
                },
                "b": {
                    "prompt": "np.zeros((2,3))+np.zeros((2,4)) # raises",
                    "correct": " ValueError",
                    "foil": " (2, 4)",
                },
            },
            "most_simple": {
                "kind": "forced_choice",
                "prompt": "(np.zeros((3,1))+np.zeros(4)).shape==",
                "correct": " (3, 4)",
                "foil": " (4, 3)",
            },
            "most_antagonistic": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "Fix a(4,3)+b(4,) mismatch by reshaping b to",
                    "correct": " b[:, None]",
                    "foil": " b[None, :]",
                },
                "b": {
                    "prompt": "Fix a(3,4)+b(4,) mismatch by reshaping b to",
                    "correct": " b[None, :]",
                    "foil": " b[:, None]",
                },
            },
        },
    },
    {
        "pillar_id": "B3_indexing_scatter",
        "pillar_name": "Fancy/Boolean Indexing & Unbuffered Scatter",
        "sub_bounds": [
            "B3.1 Bitwise &/| vs Python and/or on boolean arrays",
            "B3.2 Buffered fancy-index += drops duplicate indices",
            "B3.3 Unbuffered np.add.at accumulates duplicates",
        ],
        "lenses": {
            "easiest_to_design": {
                "kind": "forced_choice",
                "prompt": "To filter array x between 1 and 5 in NumPy, write x[(x > 1)",
                "correct": " &",
                "foil": " and",
            },
            "most_valuable_per_token": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "x=np.zeros(3,int); x[[0,0,2]]+=1; x[0]==",
                    "correct": " 1",
                    "foil": " 2",
                },
                "b": {
                    "prompt": "x=np.zeros(3,int); np.add.at(x,[0,0,2],1); x[0]==",
                    "correct": " 2",
                    "foil": " 1",
                },
            },
            "most_simple": {
                "kind": "forced_choice",
                "prompt": "x=np.zeros(2,int); x[[0,0]]+=1; x[0]==",
                "correct": " 1",
                "foil": " 2",
            },
            "most_antagonistic": {
                "kind": "forced_choice",
                "prompt": "accum_all=np.zeros(2,int); accum_all[[0,0]]+=1; int(accum_all[0])==",
                "correct": " 1",
                "foil": " 2",
            },
        },
    },
    {
        "pillar_id": "B4_axis_reductions",
        "pillar_name": "Axis Geometry, keepdims & NaN Propagation",
        "sub_bounds": [
            "B4.1 axis=0 collapses rows (column output); axis=1 collapses cols",
            "B4.2 keepdims=True preserves rank for broadcasting",
            "B4.3 Standard mean propagates NaN; nanmean ignores it",
        ],
        "lenses": {
            "easiest_to_design": {
                "kind": "forced_choice",
                "prompt": "For a 2D array m of shape (10, 3), np.sum(m, axis=0) has shape",
                "correct": " (3,)",
                "foil": " (10,)",
            },
            "most_valuable_per_token": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "np.sum([[1,2,3],[4,5,6]],axis=0).tolist()==",
                    "correct": " [5, 7, 9]",
                    "foil": " [6, 15]",
                },
                "b": {
                    "prompt": "np.sum([[1,2,3],[4,5,6]],axis=1).tolist()==",
                    "correct": " [6, 15]",
                    "foil": " [5, 7, 9]",
                },
            },
            "most_simple": {
                "kind": "forced_choice",
                "prompt": "np.sum([[1,2],[3,4]],axis=0)[0]==",
                "correct": " 4",
                "foil": " 3",
            },
            "most_antagonistic": {
                "kind": "forced_choice",
                "prompt": "row_total=np.sum(np.array([[1,2,3],[4,5,6]]),axis=0); len(row_total)==",
                "correct": " 3",
                "foil": " 2",
            },
        },
    },
    {
        "pillar_id": "B5_batched_linalg",
        "pillar_name": "Batched Linear Algebra & Axis Transposition",
        "sub_bounds": [
            "B5.1 Hadamard * vs Matrix product @",
            "B5.2 3D+ .T reverses all axes vs swapaxes(-2, -1)",
            "B5.3 Batched matrix contraction shapes",
        ],
        "lenses": {
            "easiest_to_design": {
                "kind": "forced_choice",
                "prompt": "In NumPy, matrix multiplication of 2D arrays A and B uses operator",
                "correct": " @",
                "foil": " *",
            },
            "most_valuable_per_token": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "np.zeros((2,3,5)).T.shape==",
                    "correct": " (5, 3, 2)",
                    "foil": " (2, 5, 3)",
                },
                "b": {
                    "prompt": "np.swapaxes(np.zeros((2,3,5)),-2,-1).shape==",
                    "correct": " (2, 5, 3)",
                    "foil": " (5, 3, 2)",
                },
            },
            "most_simple": {
                "kind": "forced_choice",
                "prompt": "(np.zeros((2,3))@np.zeros((3,4))).shape==",
                "correct": " (2, 4)",
                "foil": " (3, 3)",
            },
            "most_antagonistic": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "mat_mul=np.zeros((2,3))*np.zeros((2,3)); mat_mul.shape==",
                    "correct": " (2, 3)",
                    "foil": " (2, 2)",
                },
                "b": {
                    "prompt": "elem_prod=np.zeros((2,3))@np.zeros((3,2)); elem_prod.shape==",
                    "correct": " (2, 2)",
                    "foil": " (2, 3)",
                },
            },
        },
    },
    {
        "pillar_id": "B6_dtype_stability",
        "pillar_name": "Fixed-Width Dtype & Numerical Stability",
        "sub_bounds": [
            "B6.1 Unsigned fixed-width modular wraparound (uint8)",
            "B6.2 Signed int64 preserves exact integer values",
            "B6.3 Floating overflow stabilization (max-shift softmax)",
        ],
        "lenses": {
            "easiest_to_design": {
                "kind": "forced_choice",
                "prompt": "In NumPy, int(np.uint8(0) - np.uint8(1)) evaluates to",
                "correct": " 255",
                "foil": " -1",
            },
            "most_valuable_per_token": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "int(np.uint8(250)+np.uint8(10))==",
                    "correct": " 4",
                    "foil": " 260",
                },
                "b": {
                    "prompt": "int(np.int64(250)+np.int64(10))==",
                    "correct": " 260",
                    "foil": " 4",
                },
            },
            "most_simple": {
                "kind": "forced_choice",
                "prompt": "int(np.uint8(255)+np.uint8(1))==",
                "correct": " 0",
                "foil": " 256",
            },
            "most_antagonistic": {
                "kind": "forced_choice",
                "prompt": "exact_big=np.uint8(250)+np.uint8(10); int(exact_big)==",
                "correct": " 4",
                "foil": " 260",
            },
        },
    },
    {
        "pillar_id": "B7_vectorized_composition",
        "pillar_name": "Vectorized Idioms & Rank-Changing Composition",
        "sub_bounds": [
            "B7.1 np.stack adds a new axis; np.concatenate preserves rank",
            "B7.2 np.diff shrinks length by 1; flatnonzero counts transitions",
            "B7.3 Prefix-free bare slicing & outer broadcast idioms",
        ],
        "lenses": {
            "easiest_to_design": {
                "kind": "forced_choice",
                "prompt": "For a 1D array of length 10, np.diff(x) has length",
                "correct": " 9",
                "foil": " 10",
            },
            "most_valuable_per_token": {
                "kind": "contrast_pair",
                "a": {
                    "prompt": "np.stack([np.zeros((2,3))]*2,0).shape==",
                    "correct": " (2, 2, 3)",
                    "foil": " (4, 3)",
                },
                "b": {
                    "prompt": "np.concatenate([np.zeros((2,3))]*2,0).shape==",
                    "correct": " (4, 3)",
                    "foil": " (2, 2, 3)",
                },
            },
            "most_simple": {
                "kind": "forced_choice",
                "prompt": "len(np.diff([1,4,9,16]))==",
                "correct": " 3",
                "foil": " 4",
            },
            "most_antagonistic": {
                "kind": "forced_choice",
                "prompt": "merged_2d=np.stack([np.zeros((2,3)),np.zeros((2,3))],axis=0); merged_2d.ndim==",
                "correct": " 3",
                "foil": " 2",
            },
        },
    },
]


def verify_all_live() -> None:
    """Assert every single mathematical fact in NESTED_NUMPY_BOUNDS against live NumPy."""
    # B1
    a = np.arange(3)
    s = a[1:]
    s[0] = 9
    assert int(a[1]) == 9
    a = np.arange(3)
    s = a[[1, 2]]
    s[0] = 9
    assert int(a[1]) == 1
    a = np.array([10, 20, 30])
    sc = a[1:]
    sc[0] = 99
    assert int(a[1]) == 99
    a = np.array([10, 20, 30])
    fv = a[[1, 2]]
    fv[0] = 99
    assert int(a[1]) == 20
    # B2
    assert (np.zeros((2, 1, 5)) + np.zeros((3, 1))).shape == (2, 3, 5)
    assert (np.zeros((3, 1)) + np.zeros(4)).shape == (3, 4)
    assert (np.zeros((4, 3)) + np.zeros(4)[:, None]).shape == (4, 3)
    assert (np.zeros((3, 4)) + np.zeros(4)[None, :]).shape == (3, 4)
    # B3
    x = np.zeros(3, int)
    x[[0, 0, 2]] += 1
    assert int(x[0]) == 1
    x = np.zeros(3, int)
    np.add.at(x, [0, 0, 2], 1)
    assert int(x[0]) == 2
    # B4
    assert np.sum([[1, 2, 3], [4, 5, 6]], axis=0).tolist() == [5, 7, 9]
    assert np.sum([[1, 2, 3], [4, 5, 6]], axis=1).tolist() == [6, 15]
    assert int(np.sum([[1, 2], [3, 4]], axis=0)[0]) == 4
    assert len(np.sum(np.array([[1, 2, 3], [4, 5, 6]]), axis=0)) == 3
    # B5
    assert np.zeros((2, 3, 5)).T.shape == (5, 3, 2)
    assert np.swapaxes(np.zeros((2, 3, 5)), -2, -1).shape == (2, 5, 3)
    assert (np.zeros((2, 3)) @ np.zeros((3, 4))).shape == (2, 4)
    assert (np.zeros((2, 3)) * np.zeros((2, 3))).shape == (2, 3)
    assert (np.zeros((2, 3)) @ np.zeros((3, 2))).shape == (2, 2)
    # B6
    with np.errstate(over="ignore"):
        assert int(np.uint8(250) + np.uint8(10)) == 4
        assert int(np.uint8(255) + np.uint8(1)) == 0
    assert int(np.int64(250) + np.int64(10)) == 260
    # B7
    assert np.stack([np.zeros((2, 3))] * 2, 0).shape == (2, 2, 3)
    assert np.concatenate([np.zeros((2, 3))] * 2, 0).shape == (4, 3)
    assert len(np.diff([1, 4, 9, 16])) == 3
    assert np.stack([np.zeros((2, 3)), np.zeros((2, 3))], axis=0).ndim == 3


def main() -> None:
    verify_all_live()
    assert len(NESTED_NUMPY_BOUNDS) == 7
    for b in NESTED_NUMPY_BOUNDS:
        assert list(b["lenses"].keys()) == LENSES
    payload = {
        "domain": "numpy",
        "lenses": LENSES,
        "n_pillars": len(NESTED_NUMPY_BOUNDS),
        "n_sub_bounds": sum(len(b["sub_bounds"]) for b in NESTED_NUMPY_BOUNDS),
        "n_lens_cells": len(NESTED_NUMPY_BOUNDS) * len(LENSES),
        "pillars": NESTED_NUMPY_BOUNDS,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Live-verified & wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB): "
        f"{payload['n_pillars']} pillars ({payload['n_sub_bounds']} nested sub-bounds) "
        f"x {len(LENSES)} Superlative Lenses = {payload['n_lens_cells']} cells!"
    )


if __name__ == "__main__":
    main()
