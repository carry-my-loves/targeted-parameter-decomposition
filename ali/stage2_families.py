"""Stage 2 benchmark definition: 12 tasks across 3 planted families in a 2-layer ResidMLP.

Feature layout (n_features = 32):
  - Feature 0:       Universal (used by all 12 tasks)
  - Features 1..3:   Family-shared (1 = Family A, 2 = Family B, 3 = Family C)
  - Features 4..15:  Task-specific (4 tasks per family: A0..A3, B0..B3, C0..C3)
  - Features 16..31: Untargeted background features (16 distractors kept in delta)

Every task is a 3-feature target set [universal, family_shared, task_specific].
During targeted decomposition each feature in the task activates independently
(feature_probability = 0.35), avoiding Appendix C co-firing collapse so tPD can
separate universal, family-shared, and task-specific mechanisms.
"""

from pathlib import Path

HERE = Path(__file__).parent
STAGE2_MODEL_DIR = HERE / "models" / "stage2_families_seed0"
STAGE2_MODEL_PATH = STAGE2_MODEL_DIR / "resid_mlp.pth"
STAGE2_SWEEP_DIR = HERE / "stage2_sweep"
STAGE2_REPORT_PATH = HERE / "stage2_report.html"
SPD_OUT_DIR = HERE / "spd_out"

# Architecture: 32 features compressed through 20 ReLU neurons (2 layers x 10 neurons)
N_FEATURES = 32
D_EMBED = 256
D_MLP = 10
N_LAYERS = 2

UNIVERSAL_FEATURE = 0
FAMILY_FEATURES: dict[str, int] = {"A": 1, "B": 2, "C": 3}

TASKS: list[tuple[str, str, list[int]]] = [
    # (task_id, true_family, active_indices = [universal, family, specific])
    ("A0", "A", [0, 1, 4]),
    ("A1", "A", [0, 1, 5]),
    ("A2", "A", [0, 1, 6]),
    ("A3", "A", [0, 1, 7]),
    ("B0", "B", [0, 2, 8]),
    ("B1", "B", [0, 2, 9]),
    ("B2", "B", [0, 2, 10]),
    ("B3", "B", [0, 2, 11]),
    ("C0", "C", [0, 3, 12]),
    ("C1", "C", [0, 3, 13]),
    ("C2", "C", [0, 3, 14]),
    ("C3", "C", [0, 3, 15]),
]

# Fixed deterministic shuffled order used to present the "unnamed / unsorted" view
SHUFFLED_TASK_ORDER: list[str] = [
    "B2", "A0", "C3", "A2", "C0", "B1", "A3", "B0", "C2", "A1", "C1", "B3",
]

TASK_BY_ID: dict[str, tuple[str, list[int]]] = {
    tid: (fam, idxs) for tid, fam, idxs in TASKS
}

BACKGROUND_FEATURES: list[int] = list(range(16, N_FEATURES))


def true_feature_role(feat_idx: int) -> str:
    if feat_idx == UNIVERSAL_FEATURE:
        return "universal"
    if feat_idx in FAMILY_FEATURES.values():
        return "family"
    if 4 <= feat_idx < 16:
        return "specific"
    return "background"
