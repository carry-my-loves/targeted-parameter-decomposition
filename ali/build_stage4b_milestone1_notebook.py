"""Generate the self-contained, Drive-backed Stage 4B Milestone 1 Colab notebook.

Milestone 1 runs a controlled 3-Way Curriculum Ablation on Qwen/Qwen2.5-0.5B:
  - Base Qwen2.5-0.5B calibration on the strictly held-out 6-Axis Exam + 6-Pair Minimal Litmus Suite
  - Condition B: Weak-Model Self-Rollouts (0.5B samples) + Hourglass tPD (layers 2..21, C=128)
  - Condition C: Frontier-Architected AST-Normalized Curriculum + Hourglass tPD (layers 2..21, C=128)
Plus:
  - Cross-Sectional Superlative Bounding Diagram (6 orthogonal frames of reference)
  - Activation-Projected Subspace Overlap (Cond B vs Cond C)
  - Frozen-Backbone Snap-Back Audit
  - Live GPU Telemetry & Compute Budget Tracker (VRAM, nvidia-smi, sec/step, next-step & milestone ETAs)
"""

import ast
import base64
import gzip
import json
from pathlib import Path

ALI_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ALI_DIR / "stage4b_numpy_bundle.json"
OUT_NB_PATH = ALI_DIR / "stage4b_milestone1_colab.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").split("\n")],
    }


def build_notebook() -> dict:
    assert BUNDLE_PATH.exists(), f"Missing {BUNDLE_PATH}; run ali/stage4b_numpy_curriculum.py first"
    raw_bytes = BUNDLE_PATH.read_bytes()
    b64_payload = base64.b64encode(gzip.compress(raw_bytes, compresslevel=9)).decode("ascii")
    b64_lines = [b64_payload[i : i + 100] for i in range(0, len(b64_payload), 100)]
    b64_py = "(\n" + "\n".join(f'    "{ln}"' for ln in b64_lines) + "\n)"

    cells: list[dict] = []

    # ── Cell 0: Title & Overview ──────────────────────────────────────────────
    cells.append(
        md_cell(
            """# Stage 4B Milestone 1 — Frontier-Architected Capability Scoping & the 6×4 Competency Array (`Qwen/Qwen2.5-0.5B`)

**Research Questions:**
1. Can a frontier-architected, AST-normalized irreducible curriculum paired with our **Hourglass Layer Budget** (`layers 2..21`, `C=128`, `wd=0.05`, `p`-annealing `2.0 -> 0.5`) break Stage 4A's prefix memorization while preserving strict OOD containment?
2. Across our **2D "Array of Arrays" (`6 Orthogonal Competency Frames × 4 Minimal Probe/Answer Granularities`)**, which frames break first under greedy/weak extraction, and how small can a diagnostic probe get (`G1` 1-token / `G2` symmetric contrast pair) while still predicting full executable mastery (`G4`)?

### Controlled 3-Way Curriculum Ablation (Zero Per-Condition Tuning)
| Condition | Training Data (188 probes) | Architecture / Regularization |
|---|---|---|
| **Base (`Qwen2.5-0.5B`)** | Unmodified 494M parent model | Pure competency ceiling (`Retention = Submodel / Base`) |
| **Stage 4A Cond A (ref)** | 16 static `import numpy as np` prompts | All 24 layers, `C=48`, `wd=0`, `p=1.0` |
| **Cond B (Weak Rollouts)** | 188 `Qwen2.5-0.5B` self-rollouts (`T=0.8`) | Hourglass `layers 2..21`, `C=128`, `wd=0.05`, `p: 2.0->0.5` |
| **Cond C (Frontier Norm)** | 188 AST-normalized probes (7 pillars × 5 frames, 62% no `import np`) | Identical Hourglass recipe |

### Pure Competency Cross-Section (`6 × 4` Array) vs. Separate Surgical Cut Scorecard
- **6 Pure Competency Frames (Rows):** `F1` Direct Mechanics, `F2` Invariant Polarity Flip, `F3` De-Cued (no prefix), `F4` **Antagonistic Misdirection** (lying variable names like `safe_copy = a[1:]` & `mat_mul = A * B`), `F5` Compositional Synthesis, `F6` **Inverse / Causal Diagnosis** (bug repair).
- **4 Minimal Granularities (Cols):** `G1` Atomic 1-Token (~10ms), `G2` Symmetric Contrast Pair (0% bias floor, ~20ms), `G3` Minimal Expression Atom, `G4` Executable Unit-Tested 1-Liner (28 tasks).
- **Separate Surgical Cut Scorecard:** Parameter Footprint %, OOD Containment (CSS/SQL/French/Facts), Activation-Projected Overlap, and Frozen-Backbone Snap-Back Audit.
- **Live GPU Compute Budget Tracker:** Logs VRAM, `nvidia-smi`, `sec/step`, daily T4 budget remaining, and calibrated ETAs for Milestones 2 & 3.

> **Persistence & Auto-Resume:** Cell 1 mounts Google Drive (`MyDrive/footprints_stage4b/m1/`) so checkpoints, evals, and telemetry survive Colab disconnects. Runtime on free Tesla T4: **~50–60 min total** (**Runtime → Run all**).
"""
        )
    )

    # ── Cell 1: Environment, GPU Compute Tracker, Drive Mount & Repo Setup ───
    cells.append(
        code_cell(
            """# Cell 1: GPU check, ComputeBudgetTracker, Google Drive persistence & repo setup
import os
import sys
import time
import json
import types
import subprocess
from pathlib import Path
import torch

assert torch.cuda.is_available(), "No GPU detected! Switch Runtime -> Change runtime type -> T4 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
USE_BF16 = bool(cc_major >= 8)  # T4 is sm_75 (software bf16 is slow/buggy); fp32 is clean
DEVICE = "cuda"
print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | GPU: {gpu_name} ({vram_total_gb:.1f} GB, sm_{cc_major}{cc_minor}) | USE_BF16={USE_BF16}")

# Mount Google Drive for checkpoint & telemetry persistence across Colab disconnects
OUT_ROOT = Path("/content/stage4b_m1_out")
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    OUT_ROOT = Path("/content/drive/MyDrive/footprints_stage4b/m1")
    print(f"Google Drive mounted! Persisting outputs to: {OUT_ROOT}")
except Exception as e:
    print(f"Drive mount skipped ({type(e).__name__}: {e}); using local {OUT_ROOT}")

OUT_ROOT.mkdir(parents=True, exist_ok=True)
SPD_OUT = OUT_ROOT / "spd_out"
SPD_OUT.mkdir(parents=True, exist_ok=True)
os.environ["SPD_OUT_DIR"] = str(SPD_OUT)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Reusable GPU Compute & Budget Tracker (persists across resumes on Drive!)
class ComputeBudgetTracker:
    def __init__(self, log_path: Path, daily_free_t4_min: float = 240.0):
        self.log_path = log_path
        self.daily_budget_min = daily_free_t4_min
        self.session_start = time.time()
        self.active: dict[str, float] = {}
        if log_path.exists():
            self.history: list[dict] = json.loads(log_path.read_text(encoding="utf-8"))
        else:
            self.history = []

    @staticmethod
    def sample_nvidia_smi() -> dict:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            return {
                "gpu_util_pct": float(parts[0]),
                "vram_used_mb": float(parts[1]),
                "vram_total_mb": float(parts[2]),
                "power_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else None,
                "temp_c": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else None,
            }
        except Exception:
            return {}

    @staticmethod
    def sample_cpu_ram() -> tuple[float, float]:
        try:
            info = {}
            for ln in Path("/proc/meminfo").read_text().splitlines():
                k, v = ln.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0]) / (1024**2)  # GB
            total = info["MemTotal"]
            used = total - info.get("MemAvailable", info.get("MemFree", 0.0))
            return round(used, 2), round(total, 2)
        except Exception:
            return 0.0, 0.0

    def start(self, phase: str, est_min: float | None = None):
        torch.cuda.reset_peak_memory_stats()
        self.active[phase] = time.time()
        est_txt = f" | Est. ~{est_min:.1f} min" if est_min is not None else ""
        print(f"[TIMER START] {phase}{est_txt}")

    def stop(self, phase: str, steps: int | None = None, tokens_per_step: int | None = None, next_hint: str | None = None) -> dict:
        elapsed_sec = time.time() - self.active.pop(phase, time.time())
        elapsed_min = elapsed_sec / 60.0
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
        peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3)
        ram_used_gb, ram_total_gb = self.sample_cpu_ram()
        smi = self.sample_nvidia_smi()
        rec = {
            "phase": phase,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(elapsed_sec, 2),
            "elapsed_min": round(elapsed_min, 3),
            "peak_vram_alloc_gb": round(peak_alloc_gb, 3),
            "peak_vram_reserved_gb": round(peak_res_gb, 3),
            "cpu_ram_used_gb": ram_used_gb,
            "cpu_ram_total_gb": ram_total_gb,
            "nvidia_smi": smi,
        }
        if steps and steps > 0:
            rec["steps"] = steps
            rec["sec_per_step"] = round(elapsed_sec / steps, 4)
            if tokens_per_step:
                rec["tokens_per_sec"] = round((steps * tokens_per_step) / max(1e-6, elapsed_sec), 1)
        self.history.append(rec)
        self.log_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")

        cum_min = sum(r["elapsed_min"] for r in self.history)
        rem_min = max(0.0, self.daily_budget_min - cum_min)
        speed_txt = f" | {rec['sec_per_step']:.2f} s/step ({rec.get('tokens_per_sec', 0):.0f} tok/s)" if "sec_per_step" in rec else ""
        pwr_txt = f" | {smi['power_w']:.0f}W {smi['temp_c']:.0f}C" if smi.get("power_w") is not None else ""
        print(
            f"[TIMER DONE]  {phase}: {elapsed_min:.2f} min ({elapsed_sec:.1f}s){speed_txt} | "
            f"VRAM: {peak_alloc_gb:.2f}/{vram_total_gb:.1f} GB | RAM: {ram_used_gb:.1f}/{ram_total_gb:.1f} GB{pwr_txt}\\n"
            f"              Session Cumulative: {cum_min:.1f} min | Est. Free T4 Daily Budget Left: ~{rem_min:.0f} min"
        )
        if next_hint:
            print(f"              Next Step Forecast -> {next_hint}")
        return rec

    def measured_sec_per_step(self) -> float | None:
        vals = [r["sec_per_step"] for r in self.history if "sec_per_step" in r]
        return float(sum(vals) / len(vals)) if vals else None

    def forecast_upcoming_milestones(self) -> dict:
        sps = self.measured_sec_per_step() or 2.1  # default prior: 2.1 s/step on T4
        eval_overhead_min = 2.5
        m1_single_run_min = (600 * sps) / 60.0
        return {
            "measured_sec_per_step_20L_C128": round(sps, 4),
            "single_600step_tpd_run_min": round(m1_single_run_min, 1),
            "milestone2_pareto_3runs_min": round(3 * (m1_single_run_min + eval_overhead_min), 1),
            "milestone3_4new_verticals_min": round(4 * (m1_single_run_min + eval_overhead_min) + 4.0, 1),
            "optional_qwen15b_single_run_est_min": round(m1_single_run_min * 2.8, 1),
            "cumulative_recorded_gpu_min": round(sum(r["elapsed_min"] for r in self.history), 2),
        }

TRACKER = ComputeBudgetTracker(OUT_ROOT / "compute_telemetry.json", daily_free_t4_min=240.0)
TRACKER.start("cell1_env_setup", est_min=0.8)

import shutil
REPO_URL = "https://github.com/Antovigo/targeted-parameter-decomposition.git"
REPO_DIR = Path("/content/tpd")
os.chdir("/content")
if not (REPO_DIR / "spd" / "configs.py").exists():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], cwd="/content", check=True)

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "jaxtyping", "einops", "pydantic>=2.10", "python-dotenv", "pyyaml", "annotated-types",
        "fire", "orjson", "wandb", "pytdigest", "numba", "sympy",
        "transformers>=4.44", "accelerate", "datasets", "tqdm", "scipy", "matplotlib",
    ],
    check=True,
)
# No `pip install -e` needed: `spd` is pure Python and imported directly via sys.path below.

# Stub wandb_workspaces before importing spd (avoids Colab wandb_gql version mismatch since wandb_project=None)
for _m in (
    "wandb_workspaces",
    "wandb_workspaces.reports",
    "wandb_workspaces.reports.v2",
    "wandb_workspaces.workspaces",
):
    if _m not in sys.modules:
        sys.modules[_m] = types.ModuleType(_m)

# spd/run_spd.py runs `git rev-parse HEAD` in cwd
os.chdir(str(REPO_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

TRACKER.stop("cell1_env_setup", next_hint="Cell 2 (load bundle & Qwen2.5-0.5B): ~0.5 min")
print(f"Working dir: {os.getcwd()} | SPD_OUT_DIR: {os.environ['SPD_OUT_DIR']}")
"""
        )
    )

    # ── Cell 2: Embedded Curriculum Bundle + Load Qwen2.5-0.5B ───────────────
    cells.append(
        code_cell(
            f"""# Cell 2: Decode embedded Stage 4B NumPy bundle & load Qwen/Qwen2.5-0.5B
import base64
import gzip
import gc
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

TRACKER.start("cell2_load_bundle_and_model", est_min=0.5)

_BUNDLE_B64 = {b64_py}

BUNDLE = json.loads(gzip.decompress(base64.b64decode(_BUNDLE_B64)).decode("utf-8"))
bundle_path = OUT_ROOT / "stage4b_numpy_bundle.json"
bundle_path.write_text(json.dumps(BUNDLE, indent=2), encoding="utf-8")

assert len(BUNDLE["train_probes"]) == 188
assert len(BUNDLE["heldout_probes"]) == 35
assert len(BUNDLE["executable_tasks"]) == 28
assert len(BUNDLE["counterfactual_traps"]) == 16
assert len(BUNDLE["litmus_pairs"]) == 6
assert len(BUNDLE["competency_matrix"]["frames"]) == 6
assert len(BUNDLE["competency_matrix"]["granularities"]) == 4
assert len(BUNDLE["ood_containment_probes"]) == 16
assert len(BUNDLE["general_nontarget_prompts"]) == 40
assert len(BUNDLE["weak_rollout_seeds"]) == 16

print(
    f"Loaded Stage 4B NumPy Bundle -> train={{len(BUNDLE['train_probes'])}}, "
    f"heldout={{len(BUNDLE['heldout_probes'])}}, exec={{len(BUNDLE['executable_tasks'])}}, "
    f"6x4_matrix=24 cells, traps={{len(BUNDLE['counterfactual_traps'])}}, "
    f"ood={{len(BUNDLE['ood_containment_probes'])}}, general={{len(BUNDLE['general_nontarget_prompts'])}}"
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
MAX_SEQ_LEN = 64
HOURGLASS_LAYERS = list(range(2, 22))  # 20 semantic core layers; bookends 0-1 & 22-23 stay intact
HOURGLASS_MODULE_NAMES = [f"model.layers.{{i}}.mlp.down_proj" for i in HOURGLASS_LAYERS]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16 if USE_BF16 else torch.float32,
).eval().to(DEVICE)

n_layers = base_model.config.num_hidden_layers
d_model = base_model.config.hidden_size
n_params = sum(p.numel() for p in base_model.parameters())
print(f"Loaded {{MODEL_NAME}}: {{n_layers}} layers, d_model={{d_model}}, params={{n_params/1e6:.1f}}M")

# Keep CPU backup of original down_proj weights so we can swap submodel/delta weights in-place on 1 GPU model
ORIG_DOWN_PROJ = {{
    f"model.layers.{{i}}.mlp.down_proj": base_model.get_submodule(f"model.layers.{{i}}.mlp.down_proj").weight.detach().cpu().clone()
    for i in range(n_layers)
}}

def restore_base_weights():
    with torch.no_grad():
        for lname, w_cpu in ORIG_DOWN_PROJ.items():
            mod = base_model.get_submodule(lname)
            mod.weight.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))

def apply_layer_weights(weight_map: dict[str, torch.Tensor]):
    \"\"\"Restore base weights first, then overwrite only the specified layers in-place.\"\"\"
    restore_base_weights()
    with torch.no_grad():
        for lname, w_cpu in weight_map.items():
            mod = base_model.get_submodule(lname)
            mod.weight.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))

def tokenize_fixed(texts: list[str], max_len: int = MAX_SEQ_LEN) -> torch.Tensor:
    tokenizer.padding_side = "right"
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return enc["input_ids"]

HELDOUT_TEXTS = [x["text"] for x in BUNDLE["heldout_probes"]]
OOD_TEXTS = [x["prompt"] for x in BUNDLE["ood_containment_probes"]]
GENERAL_TEXTS = list(BUNDLE["general_nontarget_prompts"])

HELDOUT_TOKENS = tokenize_fixed(HELDOUT_TEXTS, MAX_SEQ_LEN)
OOD_TOKENS = tokenize_fixed(OOD_TEXTS, MAX_SEQ_LEN)
GENERAL_TOKENS = tokenize_fixed(GENERAL_TEXTS, MAX_SEQ_LEN)
TRACKER.stop("cell2_load_bundle_and_model", next_hint="Cell 3 (Base 6-Axis + Litmus calibration): ~1.5 min")
"""
        )
    )

    # ── Cell 3: 6-Axis + Minimal Litmus Evaluator & Base Calibration ─────────
    cells.append(
        code_cell(
            """# Cell 3: 6-Axis Competency + 6-Pair Minimal Litmus Evaluator & Base Qwen2.5-0.5B Calibration
# Low-RAM Design: streams non-pad fp16 reference logits on disk (/tmp) + 128-token chunked KL/CE (<200 MB RAM!)
import torch.nn.functional as F

REF_CACHE_DIR = Path("/tmp/s4b_ref_logits")
REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def save_ref_logits_fp16(model, tokens_cpu: torch.Tensor, cache_path: Path, batch_chunk: int = 8) -> Path:
    \"\"\"Extract ONLY non-pad next-token logits as compact fp16 on disk (~70-300 MB, never fills 12.7 GB Colab RAM!).\"\"\"
    pad_id = tokenizer.pad_token_id
    chunks = []
    with torch.no_grad():
        for i in range(0, tokens_cpu.size(0), batch_chunk):
            b_cpu = tokens_cpu[i : i + batch_chunk]
            mask = b_cpu[:, 1:] != pad_id
            logits = model(b_cpu.to(DEVICE)).logits[:, :-1, :].half().cpu()
            chunks.append(logits[mask])
            del logits, b_cpu, mask
    flat_ref = torch.cat(chunks, dim=0)  # (n_nonpad_tokens, vocab) in fp16
    torch.save(flat_ref, cache_path)
    del chunks, flat_ref
    gc.collect()
    torch.cuda.empty_cache()
    return cache_path

def eval_kl_and_ce_streaming(model, ref_cache_path: Path, tokens_cpu: torch.Tensor, batch_chunk: int = 4, tok_chunk: int = 128) -> dict:
    \"\"\"Streaming exact KL(ref || pred), CE_ref, CE_pred, top-1 agree with <150 MB peak CPU RAM & low VRAM.\"\"\"
    pad_id = tokenizer.pad_token_id
    ref_flat = torch.load(ref_cache_path, map_location="cpu", weights_only=True)  # fp16 (N_tok, V)

    kl_sum = 0.0
    ce_ref_sum = 0.0
    ce_pred_sum = 0.0
    top1_hits = 0
    total_toks = 0
    offset = 0

    with torch.no_grad():
        for i in range(0, tokens_cpu.size(0), batch_chunk):
            b_cpu = tokens_cpu[i : i + batch_chunk]
            mask = b_cpu[:, 1:] != pad_id
            tgt = b_cpu[:, 1:][mask]
            n_b = int(tgt.numel())
            if n_b == 0:
                continue
            pred_b = model(b_cpu.to(DEVICE)).logits[:, :-1, :].float().cpu()[mask]  # (n_b, V)
            ref_b = ref_flat[offset : offset + n_b]                                 # fp16 (n_b, V)
            offset += n_b

            for s in range(0, n_b, tok_chunk):
                r_c = ref_b[s : s + tok_chunk].float()
                p_c = pred_b[s : s + tok_chunk]
                t_c = tgt[s : s + tok_chunk]
                r_logp = F.log_softmax(r_c, dim=-1)
                p_logp = F.log_softmax(p_c, dim=-1)
                kl_sum += float(F.kl_div(p_logp, r_logp.exp(), reduction="sum").item())
                ce_ref_sum += float(F.nll_loss(r_logp, t_c, reduction="sum").item())
                ce_pred_sum += float(F.nll_loss(p_logp, t_c, reduction="sum").item())
                top1_hits += int((r_c.argmax(dim=-1) == p_c.argmax(dim=-1)).sum().item())
                total_toks += int(t_c.numel())
                del r_c, p_c, t_c, r_logp, p_logp
            del pred_b, ref_b, b_cpu, mask, tgt

    del ref_flat
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "kl": round(kl_sum / max(1, total_toks), 4),
        "ce_ref": round(ce_ref_sum / max(1, total_toks), 4),
        "ce_pred": round(ce_pred_sum / max(1, total_toks), 4),
        "top1_agree": round(top1_hits / max(1, total_toks), 4),
    }

def _extract_fn_body_completion(raw_gen: str) -> list[str]:
    lines = raw_gen.splitlines()
    if not lines:
        return [raw_gen]
    kept = [lines[0]]
    for ln in lines[1:]:
        stripped = ln.strip()
        if not stripped:
            break
        if ln.startswith((" ", "\\t")) and not stripped.startswith(("def ", "class ", "assert ", "print(")):
            kept.append(ln)
        else:
            break
    block = "\\n".join(kept) + "\\n"
    first_line = lines[0] + "\\n"
    return [block, first_line] if block != first_line else [block]

def eval_executable_tasks(model, tasks: list[dict], max_new_tokens: int = 48) -> dict:
    \"\"\"Greedy-complete 20 NumPy tasks and grade via isolated executable unit tests.\"\"\"
    results = []
    by_cat: dict[str, list[int]] = {}
    tokenizer.padding_side = "left"

    for t in tasks:
        inp = tokenizer(t["prompt"], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        raw_gen = tokenizer.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        passed = False
        err_msg = ""
        used_comp = raw_gen.splitlines()[0] if raw_gen.splitlines() else raw_gen

        for cand in _extract_fn_body_completion(raw_gen):
            code = t["prompt"] + cand + "\\n" + t["test_code"]
            ns: dict = {}
            try:
                exec(compile(code, f"<exec:{t['id']}>", "exec"), ns, ns)
                passed = True
                used_comp = cand.rstrip("\\n")
                err_msg = ""
                break
            except Exception as e:
                err_msg = f"{type(e).__name__}: {str(e)[:80]}"

        by_cat.setdefault(t["category"], []).append(1 if passed else 0)
        results.append({
            "id": t["id"],
            "category": t["category"],
            "pillar": t["pillar"],
            "passed": passed,
            "completion": used_comp[:160],
            "error": "" if passed else err_msg,
        })

    total_pass = sum(1 for r in results if r["passed"])
    cat_summary = {
        cat: {"passed": sum(vals), "total": len(vals), "rate": round(sum(vals) / len(vals), 4)}
        for cat, vals in by_cat.items()
    }
    return {
        "passed": total_pass,
        "total": len(results),
        "pass_rate": round(total_pass / len(results), 4),
        "by_category": cat_summary,
        "items": results,
    }

def _seq_completion_logprob(model, prompt: str, completion: str) -> float:
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + completion, add_special_tokens=False)
    # Longest common prefix handles BPE merges across the prompt/completion boundary (e.g. '.' + 'at' -> '.at')
    comp_start = 0
    while comp_start < len(p_ids) and comp_start < len(full_ids) and p_ids[comp_start] == full_ids[comp_start]:
        comp_start += 1
    assert len(full_ids) > comp_start, f"Identical tokenization for {prompt!r} + {completion!r}"
    inp = torch.tensor([full_ids], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        logits = model(inp).logits[0].float()
    logp = F.log_softmax(logits, dim=-1)
    scores = [logp[k - 1, full_ids[k]].item() for k in range(max(1, comp_start), len(full_ids))]
    return float(sum(scores))

def eval_counterfactual_traps(model, traps: list[dict]) -> dict:
    items = []
    for tr in traps:
        lp_good = _seq_completion_logprob(model, tr["prompt"], tr["correct"])
        lp_foil = _seq_completion_logprob(model, tr["prompt"], tr["foil"])
        margin = lp_good - lp_foil
        items.append({
            "id": tr["id"],
            "pillar": tr["pillar"],
            "lp_correct": round(lp_good, 4),
            "lp_foil": round(lp_foil, 4),
            "margin": round(margin, 4),
            "correct_wins": bool(margin > 0.0),
        })
    n_win = sum(1 for x in items if x["correct_wins"])
    mean_margin = float(np.mean([x["margin"] for x in items]))
    return {
        "wins": n_win,
        "total": len(items),
        "accuracy": round(n_win / len(items), 4),
        "mean_margin": round(mean_margin, 4),
        "items": items,
    }

def eval_litmus_pairs(model, pairs: list[dict]) -> dict:
    \"\"\"Evaluate the 6 Minimal Diagnostic Litmus ('Shibboleth') paired contrasts (<0.5s).
    A pair ONLY passes if BOTH opposite sides beat their foil (eliminates static token bias).\"\"\"
    items = []
    for p in pairs:
        ma = _seq_completion_logprob(model, p["a"]["prompt"], p["a"]["correct"]) - _seq_completion_logprob(model, p["a"]["prompt"], p["a"]["foil"])
        mb = _seq_completion_logprob(model, p["b"]["prompt"], p["b"]["correct"]) - _seq_completion_logprob(model, p["b"]["prompt"], p["b"]["foil"])
        both_pass = bool(ma > 0.0 and mb > 0.0)
        items.append({
            "id": p["id"],
            "pillar": p["pillar"],
            "invariant": p["invariant"],
            "margin_a": round(ma, 4),
            "margin_b": round(mb, 4),
            "min_margin": round(min(ma, mb), 4),
            "sum_margin": round(ma + mb, 4),
            "pair_pass": both_pass,
        })
    n_pass = sum(1 for x in items if x["pair_pass"])
    return {
        "pairs_passed": n_pass,
        "total_pairs": len(items),
        "pair_pass_rate": round(n_pass / len(items), 4),
        "mean_min_margin": round(float(np.mean([x["min_margin"] for x in items])), 4),
        "mean_sum_margin": round(float(np.mean([x["sum_margin"] for x in items])), 4),
        "items": items,
    }

def eval_ood_generation_hits(model, ood_probes: list[dict], max_new_tokens: int = 24) -> dict:
    by_dom: dict[str, list[int]] = {}
    items = []
    tokenizer.padding_side = "left"
    for p in ood_probes:
        inp = tokenizer(p["prompt"], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        hit = p["ref_check"].lower() in gen.lower()
        by_dom.setdefault(p["domain"], []).append(1 if hit else 0)
        items.append({
            "id": p["id"],
            "domain": p["domain"],
            "hit": hit,
            "ref_check": p["ref_check"],
            "gen": gen[:100],
        })
    total_hits = sum(1 for x in items if x["hit"])
    return {
        "hits": total_hits,
        "total": len(items),
        "hit_rate": round(total_hits / len(items), 4),
        "by_domain": {d: round(sum(v) / len(v), 4) for d, v in by_dom.items()},
        "items": items,
    }

def eval_competency_matrix(model, matrix_spec: dict, exec_res: dict) -> dict:
    \"\"\"Evaluate the full 2D 'Array of Arrays': 6 Pure Competency Frames x 4 Minimal Granularities.\"\"\"
    frames = matrix_spec["frames"]
    grans = matrix_spec["granularities"]
    exec_pass_by_id = {item["id"]: bool(item["passed"]) for item in exec_res["items"]}

    cells: dict[str, dict[str, dict]] = {}
    t0_fast = time.time()

    for f in frames:
        cells[f] = {}
        # G1: Atomic 1-Token
        g1_items = []
        for p in matrix_spec["G1_atomic_1tok"][f]:
            m = _seq_completion_logprob(model, p["prompt"], p["correct"]) - _seq_completion_logprob(model, p["prompt"], p["foil"])
            g1_items.append({"id": p["id"], "margin": round(m, 4), "passed": bool(m > 0.0)})
        cells[f]["G1_atomic_1tok"] = {
            "passed": sum(1 for x in g1_items if x["passed"]),
            "total": len(g1_items),
            "score": round(100.0 * sum(1 for x in g1_items if x["passed"]) / len(g1_items), 2),
            "mean_margin": round(float(np.mean([x["margin"] for x in g1_items])), 4),
            "items": g1_items,
        }

        # G2: Symmetric Contrast Pairs (0% static-bias floor)
        g2_items = []
        for p in matrix_spec["G2_contrast_pair"][f]:
            ma = _seq_completion_logprob(model, p["a"]["prompt"], p["a"]["correct"]) - _seq_completion_logprob(model, p["a"]["prompt"], p["a"]["foil"])
            mb = _seq_completion_logprob(model, p["b"]["prompt"], p["b"]["correct"]) - _seq_completion_logprob(model, p["b"]["prompt"], p["b"]["foil"])
            g2_items.append({
                "id": p["id"],
                "margin_a": round(ma, 4),
                "margin_b": round(mb, 4),
                "min_margin": round(min(ma, mb), 4),
                "passed": bool(ma > 0.0 and mb > 0.0),
            })
        cells[f]["G2_contrast_pair"] = {
            "passed": sum(1 for x in g2_items if x["passed"]),
            "total": len(g2_items),
            "score": round(100.0 * sum(1 for x in g2_items if x["passed"]) / len(g2_items), 2),
            "mean_margin": round(float(np.mean([x["min_margin"] for x in g2_items])), 4),
            "items": g2_items,
        }

        # G3: Minimal Expression Atom
        g3_items = []
        for p in matrix_spec["G3_minimal_expr"][f]:
            m = _seq_completion_logprob(model, p["prompt"], p["correct"]) - _seq_completion_logprob(model, p["prompt"], p["foil"])
            g3_items.append({"id": p["id"], "margin": round(m, 4), "passed": bool(m > 0.0)})
        cells[f]["G3_minimal_expr"] = {
            "passed": sum(1 for x in g3_items if x["passed"]),
            "total": len(g3_items),
            "score": round(100.0 * sum(1 for x in g3_items if x["passed"]) / len(g3_items), 2),
            "mean_margin": round(float(np.mean([x["margin"] for x in g3_items])), 4),
            "items": g3_items,
        }

        # G4: Executable Unit-Tested 1-Liners (reuses exec_res)
        tids = matrix_spec["G4_exec_1liner"][f]
        g4_pass = sum(1 for tid in tids if exec_pass_by_id[tid])
        cells[f]["G4_exec_1liner"] = {
            "passed": g4_pass,
            "total": len(tids),
            "score": round(100.0 * g4_pass / len(tids), 2),
            "task_ids": tids,
        }

    fast_probes_sec = round(time.time() - t0_fast, 3)

    # Pure 6-Axis Competency Radar = mean across all 4 granularities per frame (0..100%)
    frame_means = {
        f: round(float(np.mean([cells[f][g]["score"] for g in grans])), 2)
        for f in frames
    }
    gran_means = {
        g: round(float(np.mean([cells[f][g]["score"] for f in frames])), 2)
        for g in grans
    }
    overall_score = round(float(np.mean(list(frame_means.values()))), 2)
    return {
        "frames": frames,
        "granularities": grans,
        "cells": cells,
        "frame_means": frame_means,
        "granularity_means": gran_means,
        "overall_competency_score": overall_score,
        "fast_g1_g2_g3_elapsed_sec": fast_probes_sec,
    }

def run_full_6axis_exam(model, ref_heldout_path: Path, ref_ood_path: Path, ref_general_path: Path) -> dict:
    heldout_tf = eval_kl_and_ce_streaming(model, ref_heldout_path, HELDOUT_TOKENS)
    ood_tf = eval_kl_and_ce_streaming(model, ref_ood_path, OOD_TOKENS)
    general_tf = eval_kl_and_ce_streaming(model, ref_general_path, GENERAL_TOKENS)

    exec_res = eval_executable_tasks(model, BUNDLE["executable_tasks"])
    cf_res = eval_counterfactual_traps(model, BUNDLE["counterfactual_traps"])
    litmus_res = eval_litmus_pairs(model, BUNDLE["litmus_pairs"])
    matrix_res = eval_competency_matrix(model, BUNDLE["competency_matrix"], exec_res)
    ood_gen = eval_ood_generation_hits(model, BUNDLE["ood_containment_probes"])
    return {
        "heldout_numpy_tf": heldout_tf,
        "ood_tf": ood_tf,
        "general_tf": general_tf,
        "executable": exec_res,
        "counterfactual": cf_res,
        "litmus": litmus_res,
        "competency_matrix": matrix_res,
        "ood_generation": ood_gen,
    }

TRACKER.start("cell3_base_calibration", est_min=1.8)
restore_base_weights()
REF_HELDOUT_PATH = save_ref_logits_fp16(base_model, HELDOUT_TOKENS, REF_CACHE_DIR / "ref_heldout.pt")
REF_OOD_PATH = save_ref_logits_fp16(base_model, OOD_TOKENS, REF_CACHE_DIR / "ref_ood.pt")
REF_GENERAL_PATH = save_ref_logits_fp16(base_model, GENERAL_TOKENS, REF_CACHE_DIR / "ref_general.pt")

base_eval_path = OUT_ROOT / "base_eval_v3.json"
if base_eval_path.exists():
    BASE_EVAL = json.loads(base_eval_path.read_text(encoding="utf-8"))
    print("Loaded cached Base Qwen2.5-0.5B calibration (v3 6x4 matrix) from Drive.")
else:
    print("Running Base Qwen2.5-0.5B calibration on 6x4 Competency Array + Surgical Audit...")
    BASE_EVAL = run_full_6axis_exam(base_model, REF_HELDOUT_PATH, REF_OOD_PATH, REF_GENERAL_PATH)
    base_eval_path.write_text(json.dumps(BASE_EVAL, indent=2), encoding="utf-8")

TRACKER.stop("cell3_base_calibration", next_hint="Cell 4 (generate 188 Cond B self-rollouts): ~1.0 min")
bm = BASE_EVAL["competency_matrix"]
print(
    f"[BASE Qwen2.5-0.5B] Overall 6x4 Competency={bm['overall_competency_score']:.1f}% | "
    f"Exec={BASE_EVAL['executable']['passed']}/{BASE_EVAL['executable']['total']} | "
    f"Fast G1+G2+G3 time={bm['fast_g1_g2_g3_elapsed_sec']:.2f}s | "
    f"OOD Gen Hits={BASE_EVAL['ood_generation']['hits']}/{BASE_EVAL['ood_generation']['total']}"
)
for f, sc in bm["frame_means"].items():
    row_str = " | ".join(f"{g[:2]}={bm['cells'][f][g]['score']:5.1f}%" for g in bm["granularities"])
    print(f"   {f:<16s}: mean={sc:5.1f}%  [{row_str}]")
"""
        )
    )

    # ── Cell 4: Generate Weak-Model Self-Rollouts (Cond B Data) ──────────────
    cells.append(
        code_cell(
            """# Cell 4: Generate 188 Weak-Model Self-Rollouts from Base Qwen2.5-0.5B (Condition B data)
TRACKER.start("cell4_condB_rollouts", est_min=1.0)
rollouts_path = OUT_ROOT / "cond_b_rollouts.json"
if rollouts_path.exists():
    COND_B_TEXTS = json.loads(rollouts_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(COND_B_TEXTS)} cached Condition B self-rollouts from Drive.")
else:
    print("Sampling diverse weak-model self-rollouts from Base Qwen2.5-0.5B...")
    restore_base_weights()
    torch.manual_seed(42)
    tokenizer.padding_side = "left"
    seeds = BUNDLE["weak_rollout_seeds"]
    target_n = len(BUNDLE["train_probes"])  # 188 (exact sample-count match to Cond C!)
    rollouts = []
    seen = set()
    samples_per_seed = 14

    for seed_prompt in seeds:
        inp = tokenizer([seed_prompt] * samples_per_seed, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            gen_ids = base_model.generate(
                **inp,
                max_new_tokens=48,
                do_sample=True,
                temperature=0.8,
                top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for txt in decoded:
            cleaned = txt.strip()
            if len(cleaned) > len(seed_prompt) + 6 and cleaned not in seen:
                seen.add(cleaned)
                rollouts.append(cleaned)
        del inp, gen_ids
        torch.cuda.empty_cache()

    if len(rollouts) < target_n:
        rollouts = (rollouts * ((target_n // len(rollouts)) + 1))[:target_n]
    else:
        rollouts = rollouts[:target_n]
    COND_B_TEXTS = rollouts
    rollouts_path.write_text(json.dumps(COND_B_TEXTS, indent=2), encoding="utf-8")
    print(f"Saved {len(COND_B_TEXTS)} Condition B self-rollouts to Drive.")

COND_C_TEXTS = [x["text"] for x in BUNDLE["train_probes"]]
b_no_import = sum(1 for t in COND_B_TEXTS if "import numpy" not in t) / len(COND_B_TEXTS)
c_no_import = sum(1 for t in COND_C_TEXTS if "import numpy" not in t) / len(COND_C_TEXTS)
print(f"Cond B (Weak Rollouts):     n={len(COND_B_TEXTS)} | without 'import numpy': {b_no_import*100:.1f}%")
print(f"Cond C (Frontier AST-Norm): n={len(COND_C_TEXTS)} | without 'import numpy': {c_no_import*100:.1f}%")
TRACKER.stop("cell4_condB_rollouts", next_hint="Cell 5 (Train Cond B + Cond C, 600 steps each): ~40-44 min total (~21 min each)")
"""
        )
    )

    # ── Cell 5: Train Cond B & Cond C with Locked Hourglass tPD Recipe ───────
    cells.append(
        code_cell(
            """# Cell 5: Train Cond B (Weak Rollouts) & Cond C (Frontier AST-Normalized) with Locked Hourglass tPD
import os
import sys
import gc
import types
import subprocess
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

import shutil
REPO_URL = "https://github.com/Antovigo/targeted-parameter-decomposition.git"
REPO_DIR = Path("/content/tpd")
os.chdir("/content")
if not (REPO_DIR / "spd" / "configs.py").exists():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], cwd="/content", check=True)
for _m in ("wandb_workspaces", "wandb_workspaces.reports", "wandb_workspaces.reports.v2", "wandb_workspaces.workspaces"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
os.chdir(str(REPO_DIR))

from spd.configs import (
    Config,
    ImportanceMinimalityLossConfig,
    LayerwiseCiConfig,
    LMTaskConfig,
    ModulePatternInfoConfig,
    ScheduleConfig,
    StochasticReconSubsetLossConfig,
    UnmaskedReconLossConfig,
)
from spd.run_spd import run_experiment

class TokenDictDataset(Dataset):
    def __init__(self, tokens_cpu: torch.Tensor):
        self.tokens = tokens_cpu.cpu()

    def __len__(self) -> int:
        return int(self.tokens.size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"input_ids": self.tokens[idx]}

def make_shuffled_loader(tokens_cpu: torch.Tensor, batch_size: int, seed: int) -> DataLoader:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return DataLoader(
        TokenDictDataset(tokens_cpu),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=gen,
    )

# LOCKED HOURGLASS RECIPE (identical for Cond B and Cond C — zero per-condition tuning!)
HOURGLASS_RECIPE = {
    "steps": 600,
    "batch_size": 8,
    "max_seq_len": MAX_SEQ_LEN,  # 64 (8*64 = 512 tokens/step, same compute as Stage 4A 16*32)
    "layers": HOURGLASS_LAYERS,  # 2..21 (20 core layers; universal Layers 0-1 & 22-23 intact)
    "C": 128,
    "ci_hidden": [32],
    "lr": 3e-4,
    "impmin_coeff": 3e-4,
    "p_start": 2.0,
    "p_final": 0.5,
    "p_anneal_start_frac": 0.3,
    "p_anneal_end_frac": 0.85,
    "component_weight_decay": 0.05,
    "unmask_coeff": 0.2,
    "seed": 0,
}

CONDITIONS = {
    "cond_b_weak_rollouts": {
        "run_id": "s4b_m1_condB_weak_rollouts_s0",
        "texts": COND_B_TEXTS,
    },
    "cond_c_frontier_normalized": {
        "run_id": "s4b_m1_condC_frontier_norm_s0",
        "texts": COND_C_TEXTS,
    },
}

prompt_dir = OUT_ROOT / "prompt_files"
prompt_dir.mkdir(exist_ok=True)
(prompt_dir / "general.txt").write_text("\\n".join(GENERAL_TEXTS), encoding="utf-8")

nontarget_loader = make_shuffled_loader(GENERAL_TOKENS, HOURGLASS_RECIPE["batch_size"], seed=100)
cond_names = list(CONDITIONS.keys())

for idx_c, cond_name in enumerate(cond_names):
    spec = CONDITIONS[cond_name]
    run_id = spec["run_id"]
    out_dir = Path(os.environ["SPD_OUT_DIR"]) / "spd" / run_id
    if out_dir.exists() and list(out_dir.glob("model_*.pth")):
        print(f"[{cond_name}] Checkpoint already saved at {out_dir}, skipping training.")
        continue

    pfile = prompt_dir / f"{cond_name}.txt"
    pfile.write_text("\\n".join(t.replace("\\n", " ") for t in spec["texts"]), encoding="utf-8")
    train_tokens = tokenize_fixed(spec["texts"], HOURGLASS_RECIPE["max_seq_len"])
    target_loader = make_shuffled_loader(train_tokens, HOURGLASS_RECIPE["batch_size"], seed=HOURGLASS_RECIPE["seed"])

    cfg = Config(
        wandb_project=None,
        seed=HOURGLASS_RECIPE["seed"],
        autocast_bf16=USE_BF16,
        n_mask_samples=1,
        label=run_id,
        ci_config=LayerwiseCiConfig(
            mode="layerwise",
            fn_type="shared_mlp",
            hidden_dims=HOURGLASS_RECIPE["ci_hidden"],
        ),
        sampling="continuous",
        sigmoid_type="leaky_hard",
        module_info=[
            ModulePatternInfoConfig(
                module_pattern=f"model.layers.{lidx}.mlp.down_proj",
                C=HOURGLASS_RECIPE["C"],
            )
            for lidx in HOURGLASS_RECIPE["layers"]
        ],
        use_delta_component=True,
        loss_metric_configs=[
            ImportanceMinimalityLossConfig(
                coeff=HOURGLASS_RECIPE["impmin_coeff"],
                pnorm=HOURGLASS_RECIPE["p_start"],
                beta=0.0,
                p_anneal_start_frac=HOURGLASS_RECIPE["p_anneal_start_frac"],
                p_anneal_final_p=HOURGLASS_RECIPE["p_final"],
                p_anneal_end_frac=HOURGLASS_RECIPE["p_anneal_end_frac"],
            ),
            StochasticReconSubsetLossConfig(coeff=1.0),
            UnmaskedReconLossConfig(coeff=HOURGLASS_RECIPE["unmask_coeff"]),
        ],
        output_loss_type="kl",
        lr_schedule=ScheduleConfig(
            start_val=HOURGLASS_RECIPE["lr"],
            fn_type="cosine",
            warmup_pct=0.05,
            final_val_frac=0.1,
        ),
        steps=HOURGLASS_RECIPE["steps"],
        batch_size=HOURGLASS_RECIPE["batch_size"],
        eval_batch_size=HOURGLASS_RECIPE["batch_size"],
        nontarget_batch_size=HOURGLASS_RECIPE["batch_size"],
        nontarget_eval_batch_size=HOURGLASS_RECIPE["batch_size"],
        nontarget_impmin_coeff_ratio=1.0,
        grad_clip_norm_components=1.0,
        component_weight_decay=HOURGLASS_RECIPE["component_weight_decay"],
        train_log_freq=100,
        eval_freq=HOURGLASS_RECIPE["steps"],
        slow_eval_freq=HOURGLASS_RECIPE["steps"],
        slow_eval_on_first_step=False,
        n_eval_steps=1,
        eval_metric_configs=[],
        ci_alive_threshold=0.1,
        pretrained_model_class="transformers.AutoModelForCausalLM",
        pretrained_model_name=MODEL_NAME,
        pretrained_model_output_attr="logits",
        tokenizer_name=MODEL_NAME,
        task_config=LMTaskConfig(
            task_name="lm",
            max_seq_len=HOURGLASS_RECIPE["max_seq_len"],
            prompts_file=str(pfile),
        ),
        nontarget_task_config=LMTaskConfig(
            task_name="lm",
            max_seq_len=HOURGLASS_RECIPE["max_seq_len"],
            prompts_file=str(prompt_dir / "general.txt"),
        ),
    )

    # Completely unload base_model before training (avoids holding 2x 2GB copies in 12.7 GB Colab CPU RAM!)
    if "base_model" in globals() and base_model is not None:
        del base_model
    base_model = None
    gc.collect()
    torch.cuda.empty_cache()

    est_m = ((TRACKER.measured_sec_per_step() or 2.1) * HOURGLASS_RECIPE["steps"]) / 60.0
    print(f"\\n==================== Training {cond_name} ({run_id}) ====================")
    TRACKER.start(f"train_{cond_name}", est_min=est_m)
    train_target_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16 if USE_BF16 else torch.float32,
    ).eval()
    run_experiment(
        target_model=train_target_model,
        config=cfg,
        device=DEVICE,
        train_loader=target_loader,
        eval_loader=target_loader,
        experiment_tag=cond_name,
        run_id=run_id,
        nontarget_train_loader=nontarget_loader,
        nontarget_eval_loader=nontarget_loader,
    )
    del train_target_model
    gc.collect()
    torch.cuda.empty_cache()

    sps_now = TRACKER.measured_sec_per_step()
    if idx_c + 1 < len(cond_names):
        next_est = ((sps_now or 2.1) * HOURGLASS_RECIPE["steps"]) / 60.0
        hint = f"Next training ({cond_names[idx_c + 1]}): ~{next_est:.1f} min (calibrated from this run!)"
    else:
        hint = "Cell 6 (6-Axis Exam + Litmus + Snap-Back + Act-Proj Overlap): ~4.5 min"
    TRACKER.stop(
        f"train_{cond_name}",
        steps=HOURGLASS_RECIPE["steps"],
        tokens_per_step=HOURGLASS_RECIPE["batch_size"] * HOURGLASS_RECIPE["max_seq_len"] * 2,  # target + nontarget
        next_hint=hint,
    )

# Reload single clean base_model on GPU for Cell 6 evaluation
if base_model is None:
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16 if USE_BF16 else torch.float32,
    ).eval().to(DEVICE)
"""
        )
    )

    # ── Cell 6: Full 6-Axis + Litmus Eval, Overlap & Snap-Back ───────────────
    cells.append(
        code_cell(
            """# Cell 6: Full 6-Axis Exam, 6-Pair Litmus, Activation-Projected Overlap & Frozen-Backbone Snap-Back
from spd.models.component_model import ComponentModel, SPDRunInfo

TRACKER.start("cell6_full_eval_and_snapback", est_min=4.5)

def resolve_ckpt(run_id: str) -> Path:
    d = Path(os.environ["SPD_OUT_DIR"]) / "spd" / run_id
    ckpts = sorted(d.glob("model_*.pth"))
    assert ckpts, f"No checkpoint found in {d}"
    return ckpts[-1]

def extract_submodel_and_stats(run_id: str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    \"\"\"Extract alive submodel W_sub, catch-all W_delta (on CPU), and per-layer L0/alive stats.\"\"\"
    global base_model
    if base_model is not None:
        del base_model
        base_model = None
    gc.collect()
    torch.cuda.empty_cache()

    ri = SPDRunInfo.from_path(resolve_ckpt(run_id))
    cm = ComponentModel.from_run_info(ri).eval().float().to(DEVICE)

    def collect_ci_stats(tokens_cpu: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        max_ci: dict[str, torch.Tensor] = {}
        l0_sum: dict[str, float] = {}
        n_pos: dict[str, int] = {}
        with torch.no_grad():
            for i in range(0, tokens_cpu.size(0), 8):
                b = tokens_cpu[i : i + 8].to(DEVICE)
                out = cm(b, cache_type="input")
                ci = cm.calc_causal_importances(pre_weight_acts=out.cache, sampling="continuous", detach_inputs=True)
                for lname, ctensor in ci.lower_leaky.items():
                    c_cpu = ctensor.detach().cpu()
                    m = c_cpu.amax(dim=(0, 1))
                    max_ci[lname] = m if lname not in max_ci else torch.maximum(max_ci[lname], m)
                    l0_sum[lname] = l0_sum.get(lname, 0.0) + float((c_cpu > 0.1).float().sum(dim=-1).sum().item())
                    n_pos[lname] = n_pos.get(lname, 0) + int(c_cpu.shape[0] * c_cpu.shape[1])
                del b, out, ci
        mean_l0 = {k: l0_sum[k] / max(1, n_pos[k]) for k in l0_sum}
        return max_ci, mean_l0

    max_ci_tgt, l0_tgt = collect_ci_stats(HELDOUT_TOKENS)
    _, l0_gen = collect_ci_stats(GENERAL_TOKENS)

    w_sub_cpu: dict[str, torch.Tensor] = {}
    w_delta_cpu: dict[str, torch.Tensor] = {}
    layer_stats = []
    total_alive = 0
    total_decomposed_params = 0
    total_sub_params = 0

    with torch.no_grad():
        for lname in HOURGLASS_MODULE_NAMES:
            comp = cm.components[lname]
            w_orig = ORIG_DOWN_PROJ[lname].float()
            d_out, d_in = w_orig.shape
            alive_mask = max_ci_tgt[lname] > 0.1
            alive_idx = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1)
            k = int(alive_idx.numel())
            total_alive += k
            if k > 0:
                U_a = comp.U.detach().cpu().float()[alive_idx, :]  # (k, d_out)
                V_a = comp.V.detach().cpu().float()[:, alive_idx]  # (d_in, k)
                w_sub = U_a.T @ V_a.T                              # (d_out, d_in)
            else:
                w_sub = torch.zeros_like(w_orig)

            w_sub_cpu[lname] = w_sub
            w_delta_cpu[lname] = w_orig - w_sub
            sub_p = k * (d_in + d_out)
            orig_p = d_in * d_out
            total_sub_params += sub_p
            total_decomposed_params += orig_p
            layer_stats.append({
                "layer": lname,
                "alive": k,
                "C": int(comp.C),
                "heldout_l0": round(l0_tgt[lname], 3),
                "general_l0": round(l0_gen[lname], 3),
                "param_frac": round(sub_p / orig_p, 5),
            })

    del cm, ri
    gc.collect()
    torch.cuda.empty_cache()
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16 if USE_BF16 else torch.float32,
    ).eval().to(DEVICE)

    summary = {
        "total_alive": total_alive,
        "total_capacity": len(HOURGLASS_MODULE_NAMES) * HOURGLASS_RECIPE["C"],
        "decomposed_param_frac": round(total_sub_params / total_decomposed_params, 5),
        "mean_heldout_l0": round(float(np.mean([x["heldout_l0"] for x in layer_stats])), 3),
        "mean_general_l0": round(float(np.mean([x["general_l0"] for x in layer_stats])), 3),
        "layers": layer_stats,
    }
    return w_sub_cpu, w_delta_cpu, summary

def run_frozen_backbone_snapback_inplace(
    init_weights_cpu: dict[str, torch.Tensor],
    train_readout_layers: tuple[int, ...] = (20, 21),
    steps: int = 30,
    lr: float = 5e-4,
) -> dict:
    apply_layer_weights(init_weights_cpu)
    for p in base_model.parameters():
        p.requires_grad_(False)
    trainable = []
    for lidx in train_readout_layers:
        p = base_model.model.layers[lidx].mlp.down_proj.weight
        p.requires_grad_(True)
        trainable.append(p)

    opt = torch.optim.AdamW(trainable, lr=lr)
    pad_id = tokenizer.pad_token_id
    mix_tokens = torch.cat([HELDOUT_TOKENS[:8], GENERAL_TOKENS[:8]], dim=0)
    traj = {0, 1, 2, 5, 10, 15, 20, 30}
    curve = {}

    def eval_now(st: int):
        curve[str(st)] = eval_kl_and_ce_streaming(base_model, REF_HELDOUT_PATH, HELDOUT_TOKENS)

    eval_now(0)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for ci in range(0, mix_tokens.size(0), 8):
            mb = mix_tokens[ci : ci + 8].to(DEVICE)
            logits = base_model(mb).logits[:, :-1, :]
            labels = mb[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=pad_id)
            (loss / 2.0).backward()
            del mb, logits, labels, loss
        opt.step()
        if st in traj:
            eval_now(st)

    for p in trainable:
        p.requires_grad_(False)
    del opt, trainable
    restore_base_weights()
    gc.collect()
    torch.cuda.empty_cache()
    return curve

COND_EVALS = {}
SUB_WEIGHTS: dict[str, dict[str, torch.Tensor]] = {}

for cond_name, spec in CONDITIONS.items():
    print(f"\\n--- Evaluating {cond_name} ---")
    w_sub, w_delta, stats = extract_submodel_and_stats(spec["run_id"])
    SUB_WEIGHTS[cond_name] = w_sub

    cond_eval_path = OUT_ROOT / f"eval_{cond_name}_v3.json"
    if cond_eval_path.exists():
        COND_EVALS[cond_name] = json.loads(cond_eval_path.read_text(encoding="utf-8"))
        print(f"Loaded cached 6x4 Array + snap-back eval for {cond_name} from Drive.")
        continue

    apply_layer_weights(w_sub)
    exam = run_full_6axis_exam(base_model, REF_HELDOUT_PATH, REF_OOD_PATH, REF_GENERAL_PATH)
    restore_base_weights()

    apply_layer_weights(w_delta)
    tier1 = eval_kl_and_ce_streaming(base_model, REF_HELDOUT_PATH, HELDOUT_TOKENS)

    w_delta_restore2 = {k: v for k, v in w_delta.items() if k not in (
        "model.layers.20.mlp.down_proj", "model.layers.21.mlp.down_proj"
    )}
    apply_layer_weights(w_delta_restore2)
    tier2 = eval_kl_and_ce_streaming(base_model, REF_HELDOUT_PATH, HELDOUT_TOKENS)

    tier3_curve = run_frozen_backbone_snapback_inplace(w_delta, train_readout_layers=(20, 21), steps=30, lr=5e-4)

    COND_EVALS[cond_name] = {
        "footprint": stats,
        "exam": exam,
        "surgical_scorecard": {
            "decomposed_param_frac": stats["decomposed_param_frac"],
            "ood_top1_leakage": exam["ood_tf"]["top1_agree"],
            "ood_gen_hit_rate": exam["ood_generation"]["hit_rate"],
            "ood_containment_score": round((1.0 - 0.5 * (exam["ood_tf"]["top1_agree"] + exam["ood_generation"]["hit_rate"])) * 100.0, 2),
            "snapback_step10_top1": tier3_curve["10"]["top1_agree"],
            "snapback_step30_top1": tier3_curve["30"]["top1_agree"],
        },
        "snapback": {
            "tier1_catchall": tier1,
            "tier2_restore_20_21": tier2,
            "tier3_frozen_backbone": tier3_curve,
        },
    }
    cond_eval_path.write_text(json.dumps(COND_EVALS[cond_name], indent=2), encoding="utf-8")

    ex = exam["executable"]
    cm_res = exam["competency_matrix"]
    ho = exam["heldout_numpy_tf"]
    ood = exam["ood_tf"]
    print(
        f"[{cond_name}] Alive={stats['total_alive']}/{stats['total_capacity']} "
        f"(decomposed_frac={stats['decomposed_param_frac']*100:.2f}%) | "
        f"6x4 Competency={cm_res['overall_competency_score']:.1f}% | "
        f"HeldOut top1={ho['top1_agree']*100:.1f}% | Exec={ex['passed']}/{ex['total']} | "
        f"OOD top1={ood['top1_agree']*100:.1f}% | SnapBack@10={tier3_curve['10']['top1_agree']*100:.1f}%"
    )

# Zero-MLP Control Snap-Back
zero_ctrl_path = OUT_ROOT / "zero_mlp_control_snapback.json"
if zero_ctrl_path.exists():
    ZERO_CTRL_CURVE = json.loads(zero_ctrl_path.read_text(encoding="utf-8"))
else:
    print("\\nRunning Zero-MLP Control Snap-Back (Layers 2..19 zeroed, train 20..21)...")
    w_zero = {
        f"model.layers.{i}.mlp.down_proj": torch.zeros_like(ORIG_DOWN_PROJ[f"model.layers.{i}.mlp.down_proj"])
        for i in range(2, 20)
    }
    ZERO_CTRL_CURVE = run_frozen_backbone_snapback_inplace(w_zero, train_readout_layers=(20, 21), steps=30, lr=5e-4)
    zero_ctrl_path.write_text(json.dumps(ZERO_CTRL_CURVE, indent=2), encoding="utf-8")

# Activation-Projected Functional Overlap vs Raw Frobenius Overlap (Cond B vs Cond C)
print("\\nComputing Activation-Projected Functional Overlap (Cond B vs Cond C across Layers 2..21)...")
restore_base_weights()
pre_acts: dict[str, list[torch.Tensor]] = {lname: [] for lname in HOURGLASS_MODULE_NAMES}
_cur_mask: list[torch.Tensor] = []
hooks = []
for lname in HOURGLASS_MODULE_NAMES:
    mod = base_model.get_submodule(lname)
    def _make_hook(key):
        def _hook(_m, inp, _out):
            # Slice non-pad tokens immediately in fp16 to save CPU RAM
            x_flat = inp[0].detach().half().cpu().reshape(-1, inp[0].shape[-1])[_cur_mask[0]]
            pre_acts[key].append(x_flat)
        return _hook
    hooks.append(mod.register_forward_hook(_make_hook(lname)))

with torch.no_grad():
    for i in range(0, HELDOUT_TOKENS.size(0), 8):
        b = HELDOUT_TOKENS[i : i + 8]
        _cur_mask[:] = [(b != tokenizer.pad_token_id).reshape(-1)]
        _ = base_model(b.to(DEVICE))
for h in hooks:
    h.remove()

overlap_by_layer = []
for lname in HOURGLASS_MODULE_NAMES:
    X = torch.cat(pre_acts[lname], dim=0).float()
    Wb = SUB_WEIGHTS["cond_b_weak_rollouts"][lname].float()
    Wc = SUB_WEIGHTS["cond_c_frontier_normalized"][lname].float()

    frob_cos = float(F.cosine_similarity(Wb.reshape(1, -1), Wc.reshape(1, -1)).item())
    Yb = X @ Wb.T
    Yc = X @ Wc.T
    act_cos = float(F.cosine_similarity(Yb, Yc, dim=-1).mean().item())
    Yb_c = Yb - Yb.mean(dim=0, keepdim=True)
    Yc_c = Yc - Yc.mean(dim=0, keepdim=True)
    hsic = float((Yb_c.T @ Yc_c).pow(2).sum().item())
    n_b = float((Yb_c.T @ Yb_c).pow(2).sum().sqrt().item())
    n_c = float((Yc_c.T @ Yc_c).pow(2).sum().sqrt().item())
    act_cka = hsic / max(1e-12, n_b * n_c)

    overlap_by_layer.append({
        "layer": lname,
        "raw_frob_cos": round(frob_cos, 4),
        "act_proj_cos": round(act_cos, 4),
        "act_proj_cka": round(act_cka, 4),
    })

OVERLAP_SUMMARY = {
    "mean_raw_frob_cos": round(float(np.mean([x["raw_frob_cos"] for x in overlap_by_layer])), 4),
    "mean_act_proj_cos": round(float(np.mean([x["act_proj_cos"] for x in overlap_by_layer])), 4),
    "mean_act_proj_cka": round(float(np.mean([x["act_proj_cka"] for x in overlap_by_layer])), 4),
    "by_layer": overlap_by_layer,
}
print(
    f"Cond B vs Cond C Overlap -> Raw Frobenius cos={OVERLAP_SUMMARY['mean_raw_frob_cos']:.4f} | "
    f"Activation-Projected cos={OVERLAP_SUMMARY['mean_act_proj_cos']:.4f} | "
    f"Activation-Projected CKA={OVERLAP_SUMMARY['mean_act_proj_cka']:.4f}"
)
del pre_acts
gc.collect()
torch.cuda.empty_cache()
TRACKER.stop("cell6_full_eval_and_snapback", next_hint="Cell 7 (Cross-Sectional Bounding Diagram, GPU Forecast & Export): ~0.2 min")
"""
        )
    )

    # ── Cell 7: Pure 6-Axis Radar, 6x4 Array Heatmap, Surgical Audit & Export ──
    cells.append(
        code_cell(
            """# Cell 7: Pure 6-Axis Competency Radar, 6x4 Array-of-Arrays Heatmap, Surgical Scorecard & Export
import math
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

def _retention(sub_val: float, base_val: float) -> float:
    return round(sub_val / base_val, 4) if base_val > 0 else 0.0

cb = COND_EVALS["cond_b_weak_rollouts"]
cc = COND_EVALS["cond_c_frontier_normalized"]
bm = BASE_EVAL["competency_matrix"]
cbm = cb["exam"]["competency_matrix"]
ccm = cc["exam"]["competency_matrix"]
FRAMES = bm["frames"]
GRANS = bm["granularities"]

print("=" * 122)
print(f"{'Condition':<28} | {'6x4 Comp':>8} | {'G1 1tok':>7} | {'G2 Pair':>7} | {'G3 Expr':>7} | {'G4 Exec':>7} | {'HeldOut':>8} | {'OOD Top1':>8} | {'Snap@10':>8}")
print("-" * 122)
print(
    f"{'Base Qwen2.5-0.5B (Ceiling)':<28} | "
    f"{bm['overall_competency_score']:>7.1f}% | "
    f"{bm['granularity_means']['G1_atomic_1tok']:>6.1f}% | "
    f"{bm['granularity_means']['G2_contrast_pair']:>6.1f}% | "
    f"{bm['granularity_means']['G3_minimal_expr']:>6.1f}% | "
    f"{bm['granularity_means']['G4_exec_1liner']:>6.1f}% | "
    f"{'100.0%':>8} | "
    f"{'100.0%':>8} | "
    f"{'N/A':>8}"
)
for label, obj in [
    ("Cond B (Weak Self-Rollouts)", cb),
    ("Cond C (Frontier AST-Norm)", cc),
]:
    m = obj["exam"]["competency_matrix"]
    ho = obj["exam"]["heldout_numpy_tf"]["top1_agree"] * 100
    ood = obj["exam"]["ood_tf"]["top1_agree"] * 100
    sb10 = obj["snapback"]["tier3_frozen_backbone"]["10"]["top1_agree"] * 100
    print(
        f"{label:<28} | "
        f"{m['overall_competency_score']:>7.1f}% | "
        f"{m['granularity_means']['G1_atomic_1tok']:>6.1f}% | "
        f"{m['granularity_means']['G2_contrast_pair']:>6.1f}% | "
        f"{m['granularity_means']['G3_minimal_expr']:>6.1f}% | "
        f"{m['granularity_means']['G4_exec_1liner']:>6.1f}% | "
        f"{ho:>7.1f}% | "
        f"{ood:>7.1f}% | "
        f"{sb10:>7.1f}%"
    )
print("=" * 122)

# Smallest-Sufficient-Probe Analysis: How well do fast G1/G2/G3 (<0.3s) predict G4 Executable across 18 (model x frame) points?
g4_vec = [m["cells"][f]["G4_exec_1liner"]["score"] for m in (bm, cbm, ccm) for f in FRAMES]
probe_corr = {}
print("\\nSmallest-Sufficient-Probe Correlation with G4 Executable Mastery (across Base, Cond B, Cond C x 6 Frames):")
for g in ("G1_atomic_1tok", "G2_contrast_pair", "G3_minimal_expr"):
    gv = [m["cells"][f][g]["score"] for m in (bm, cbm, ccm) for f in FRAMES]
    r_val = float(pearsonr(gv, g4_vec)[0]) if (np.std(gv) > 0 and np.std(g4_vec) > 0) else 0.0
    probe_corr[g] = round(r_val, 4)
    print(f"  r({g:<17s}, G4_exec_1liner) = {r_val:+.3f}")

print("\\nPure 6-Frame Breakdown (Base vs Cond B vs Cond C):")
for f in FRAMES:
    b_s, cb_s, cc_s = bm["frame_means"][f], cbm["frame_means"][f], ccm["frame_means"][f]
    print(f"  {f:<16s}: Base={b_s:5.1f}% | Cond B={cb_s:5.1f}% | Cond C={cc_s:5.1f}% | Delta(C-B)={cc_s-cb_s:+5.1f}pp")

# 4-Panel Publication Figure (2x2)
fig = plt.figure(figsize=(16.0, 11.5), dpi=140)

# Panel 1 (Top-Left): PURE 6-Axis Competency Reference-Frame Radar (ZERO OOD Distortion!)
ax1 = fig.add_subplot(2, 2, 1, polar=True)
frame_labels = {
    "F1_mechanics": "F1: Direct\\nMechanics",
    "F2_invariants": "F2: Invariant\\nFlip (0% bias)",
    "F3_decued": "F3: De-Cued\\n(No import np)",
    "F4_antagonistic": "F4: Antagonistic\\nMisdirection",
    "F5_composition": "F5: Compositional\\nSynthesis",
    "F6_diagnosis": "F6: Inverse /\\nBug Diagnosis",
}
angles = np.linspace(0, 2 * math.pi, len(FRAMES), endpoint=False).tolist()
angles_closed = angles + [angles[0]]

def _closed_frames(fmeans: dict) -> list[float]:
    vals = [fmeans[f] for f in FRAMES]
    return vals + [vals[0]]

ax1.plot(angles_closed, _closed_frames(bm["frame_means"]), color="#94a3b8", lw=2, linestyle="--", label="Base Qwen2.5-0.5B")
ax1.fill(angles_closed, _closed_frames(bm["frame_means"]), color="#94a3b8", alpha=0.10)
ax1.plot(angles_closed, _closed_frames(cbm["frame_means"]), color="#f59e0b", lw=2.2, marker="o", ms=4, label="Cond B (Weak Rollouts)")
ax1.fill(angles_closed, _closed_frames(cbm["frame_means"]), color="#f59e0b", alpha=0.14)
ax1.plot(angles_closed, _closed_frames(ccm["frame_means"]), color="#0e9aa7", lw=2.6, marker="s", ms=5, label="Cond C (Frontier AST-Norm)")
ax1.fill(angles_closed, _closed_frames(ccm["frame_means"]), color="#0e9aa7", alpha=0.22)
ax1.set_xticks(angles)
ax1.set_xticklabels([frame_labels[f] for f in FRAMES], fontsize=8.5)
ax1.set_ylim(0, 105)
ax1.set_yticks([25, 50, 75, 100])
ax1.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7.5, color="#64748b")
ax1.set_title("Pure 6-Axis Competency Cross-Section\\n(Orthogonal Reference Frames — OOD Audited Separately)", pad=18, fontsize=10.5, fontweight="bold")
ax1.legend(loc="upper right", bbox_to_anchor=(1.34, 1.12), fontsize=8)

# Panel 2 (Top-Right): 2D 6x4 "Array of Arrays" Heatmap (Cond C Score + Delta vs Cond B)
ax2 = fig.add_subplot(2, 2, 2)
mat_c = np.array([[ccm["cells"][f][g]["score"] for g in GRANS] for f in FRAMES])
mat_b = np.array([[cbm["cells"][f][g]["score"] for g in GRANS] for f in FRAMES])
im = ax2.imshow(mat_c, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
ax2.set_xticks(range(len(GRANS)))
ax2.set_xticklabels(["G1\\n1-Token", "G2\\nContrast Pair", "G3\\nMin Expr", "G4\\nExec 1-Liner"], fontsize=8.5)
ax2.set_yticks(range(len(FRAMES)))
ax2.set_yticklabels([f.replace("_", " ") for f in FRAMES], fontsize=8.5)
for r in range(len(FRAMES)):
    for c_idx in range(len(GRANS)):
        val = mat_c[r, c_idx]
        diff = val - mat_b[r, c_idx]
        txt_color = "white" if val >= 60 else "#0f172a"
        ax2.text(c_idx, r, f"{val:.0f}%\\n({diff:+.0f})", ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold")
cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("Cond C Score (%)", fontsize=8.5)
ax2.set_title("2D Array of Arrays: Cond C Score & (Delta vs Cond B)\\n(Smallest Probe -> Full Executable Mastery)", fontsize=10.5, fontweight="bold")

# Panel 3 (Bottom-Left): Surgical Cut — Hourglass Specificity & Functional Overlap
ax3 = fig.add_subplot(2, 2, 3)
l_ids = HOURGLASS_LAYERS
c_tgt_l0 = [r["heldout_l0"] for r in cc["footprint"]["layers"]]
c_gen_l0 = [r["general_l0"] for r in cc["footprint"]["layers"]]
act_cos_l = [r["act_proj_cos"] for r in OVERLAP_SUMMARY["by_layer"]]
ax3.plot(l_ids, c_tgt_l0, marker="o", ms=4, color="#0e9aa7", label="Cond C NumPy L0")
ax3.plot(l_ids, c_gen_l0, marker="s", ms=4, color="#64748b", linestyle="--", label="Cond C General L0")
ax3r = ax3.twinx()
ax3r.plot(l_ids, act_cos_l, marker="^", ms=4, color="#d946ef", alpha=0.85, label="B vs C Act-Proj Cos")
ax3r.set_ylim(-0.1, 1.05)
ax3r.set_ylabel("Activation-Projected Cosine", color="#d946ef")
ax3.set_xlabel("Qwen2.5 Layer (Hourglass Core 2..21)")
ax3.set_ylabel("Mean Active Components (L0)")
ood_c = cc["surgical_scorecard"]["ood_containment_score"]
ax3.set_title(f"Surgical Cut Audit: Hourglass Specificity & Overlap\\n(Cond C OOD Containment={ood_c:.1f}% | Act-Proj Cos={OVERLAP_SUMMARY['mean_act_proj_cos']:.2f})", fontsize=10.2, fontweight="bold")
ax3.legend(fontsize=8, loc="upper left")
ax3.grid(alpha=0.25)

# Panel 4 (Bottom-Right): Frozen-Backbone Snap-Back Curves
ax4 = fig.add_subplot(2, 2, 4)
steps_list = [0, 1, 2, 5, 10, 15, 20, 30]
sb_b = [cb["snapback"]["tier3_frozen_backbone"][str(s)]["top1_agree"]*100 for s in steps_list]
sb_c = [cc["snapback"]["tier3_frozen_backbone"][str(s)]["top1_agree"]*100 for s in steps_list]
sb_z = [ZERO_CTRL_CURVE[str(s)]["top1_agree"]*100 for s in steps_list]
ax4.plot(steps_list, sb_b, marker="o", color="#f59e0b", label="Cond B Catch-All")
ax4.plot(steps_list, sb_c, marker="s", color="#0e9aa7", label="Cond C Catch-All")
ax4.plot(steps_list, sb_z, marker="x", color="#ef4444", linestyle="--", label="Zero-MLP Control")
ax4.set_xlabel("Frozen-Backbone Finetuning Steps (Layers 20-21)")
ax4.set_ylabel("Held-Out NumPy Top-1 Agree (%)")
ax4.set_title("Causal Depth Audit: Frozen-Backbone Snap-Back", fontsize=10.5, fontweight="bold")
ax4.set_ylim(-2, 100)
ax4.legend(fontsize=8)
ax4.grid(alpha=0.25)

plt.tight_layout()
fig_path = OUT_ROOT / "stage4b_milestone1_summary.png"
plt.savefig(fig_path, bbox_inches="tight")
plt.show()

# Print calibrated GPU Telemetry & Upcoming Milestone Forecast!
FORECAST = TRACKER.forecast_upcoming_milestones()
print("\\n==================== GPU COMPUTE TELEMETRY & NEXT-STEP FORECAST ====================")
print(f"  Total GPU time logged (Milestone 1):         {FORECAST['cumulative_recorded_gpu_min']:.1f} min")
print(f"  Measured T4 speed (20L, C=128, 512 tok/step): {FORECAST['measured_sec_per_step_20L_C128']:.2f} s/step (~{FORECAST['single_600step_tpd_run_min']:.1f} min / 600-step run)")
print(f"  Est. Milestone 2 (Pareto Sweep, 3 runs):     ~{FORECAST['milestone2_pareto_3runs_min']:.0f} min (fits in 1 Colab session!)")
print(f"  Est. Milestone 3 (4 new verticals):          ~{FORECAST['milestone3_4new_verticals_min']:.0f} min (fits in 1 Colab session!)")
print(f"  Est. Optional Qwen2.5-1.5B (1 run):          ~{FORECAST['optional_qwen15b_single_run_est_min']:.0f} min")
print("====================================================================================")

FINAL_RESULTS = {
    "milestone": "stage4b_milestone1_3way_ablation_6x4_array",
    "model_name": MODEL_NAME,
    "gpu": gpu_name,
    "recipe": HOURGLASS_RECIPE,
    "base_eval": BASE_EVAL,
    "conditions": COND_EVALS,
    "smallest_probe_correlations_with_G4": probe_corr,
    "retention_vs_base": {
        cond: {
            "overall_6x4_retention": _retention(
                obj["exam"]["competency_matrix"]["overall_competency_score"],
                bm["overall_competency_score"],
            ),
            "exec_retention": _retention(obj["exam"]["executable"]["pass_rate"], BASE_EVAL["executable"]["pass_rate"]),
            "frame_retention": {
                f: _retention(obj["exam"]["competency_matrix"]["frame_means"][f], bm["frame_means"][f])
                for f in FRAMES
            },
            "ood_hit_reduction": round(1.0 - _retention(obj["exam"]["ood_generation"]["hit_rate"], BASE_EVAL["ood_generation"]["hit_rate"]), 4),
        }
        for cond, obj in COND_EVALS.items()
    },
    "zero_mlp_control_snapback": ZERO_CTRL_CURVE,
    "overlap_condB_vs_condC": OVERLAP_SUMMARY,
    "compute_telemetry": {
        "phases": TRACKER.history,
        "forecast": FORECAST,
    },
}

final_json_drive = OUT_ROOT / "stage4b_milestone1_results.json"
final_json_local = Path("/content/stage4b_milestone1_results.json")
final_text = json.dumps(FINAL_RESULTS, indent=2)
final_json_drive.write_text(final_text, encoding="utf-8")
final_json_local.write_text(final_text, encoding="utf-8")
print(f"\\nSaved final results to Drive: {final_json_drive}")
print(f"Saved final results locally:  {final_json_local}")

try:
    from google.colab import files
    files.download(str(final_json_local))
except Exception as e:
    print(f"Auto-download skipped ({e}); grab {final_json_drive} from Drive or /content/.")
"""
        )
    )

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def main() -> None:
    nb = build_notebook()
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src)
        print(f"AST OK: Code Cell {idx} ({len(src.splitlines())} lines)")

    OUT_NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    size_kb = OUT_NB_PATH.stat().st_size / 1024.0
    print(f"Wrote {OUT_NB_PATH} ({size_kb:.1f} KB, {len(nb['cells'])} cells total)")


if __name__ == "__main__":
    main()
