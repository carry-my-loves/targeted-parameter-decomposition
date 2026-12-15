"""Generate the 1-Click Single-Cell Stage 4B Monolith Notebook on Qwen/Qwen2.5-Coder-0.5B.

Upgrades from Milestone 1 based directly on empirical findings:
  1. Parent model: Qwen/Qwen2.5-Coder-0.5B (same 494M params & 17.3 min/run T4 speed,
     dramatically stronger NumPy/Python Base ceiling on G4 executable & G2 flipped pairs).
  2. Fixes static cross-component interference: UnmaskedReconLoss(coeff=1.0) AND evaluates
     BOTH Standalone Static W_sub AND CI-Routed Submodel (continuous & binary>0.1, delta=0).
  3. Integrates BOTH the Pure 6x4 Competency Array (F1..F6 x G1..G4) AND Ali's Nested
     Superlative Bounds Tree (7 Pillars x 4 Lenses -> Diagnostic Value per 10 Tokens),
     with OOD Containment + Footprint + Act-Proj CKA + Snap-Back kept strictly separate.
  4. ONE SINGLE 1-CLICK CODE CELL (Rule #13), zero Drive popup by default
     (USE_GOOGLE_DRIVE = False), all 14 Colab T4 Playbook rules enforced.
"""

import ast
import base64
import gzip
import json
from pathlib import Path

ALI_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ALI_DIR / "stage4b_numpy_bundle.json"
SUPER_PATH = ALI_DIR / "stage4b_nested_superlatives_numpy.json"
OUT_NB_PATH = ALI_DIR / "stage4b_coder_monolith_colab.ipynb"


def _pack_json_b64(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")
    lines = [b64[i : i + 100] for i in range(0, len(b64), 100)]
    return "(\n" + "\n".join(f'    "{ln}"' for ln in lines) + "\n)"


def build_notebook() -> dict:
    assert BUNDLE_PATH.exists(), f"Missing {BUNDLE_PATH}"
    assert SUPER_PATH.exists(), f"Missing {SUPER_PATH}"

    bundle_py = _pack_json_b64(BUNDLE_PATH)
    super_py = _pack_json_b64(SUPER_PATH)

    md_header = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            line + "\n"
            for line in """# Stage 4B — 1-Click Single-Cell Monolith on `Qwen/Qwen2.5-Coder-0.5B` (`~42 min` on T4)

**ONE SINGLE CODE CELL — upload to Colab (`T4 GPU`), click Play once, walk away!**
Zero Drive permission popup by default (`USE_GOOGLE_DRIVE = False`; flip to `True` on line 3 if you ever want Drive backup).

### What This Run Tests (Upgraded From Milestone 1 Empirical Findings)
1. **Stronger Parent Ceiling:** `Qwen/Qwen2.5-Coder-0.5B` (identical 494M architecture & `17.3 min` per 600-step T4 run, far higher coding ceiling on executable tasks & flipped pairs).
2. **Interference Fix + Dual Deployment Mode:** Trains with `UnmaskedReconLoss(coeff=1.0)` under our locked Hourglass recipe (`layers 2..21`, `C=128`, `wd=0.05`, `p: 2.0 -> 0.5`), comparing **Cond B (188 0.5B Self-Rollouts)** vs. **Cond C (188 Frontier AST-Normalized Probes)** across:
   - **Standalone Static `W_sub`** (`delta=0`, zero-router weights)
   - **CI-Routed Submodel** (`mask = CI(x)`, `delta=0` — eliminates cross-component interference!)
   - **Binary CI-Routed Submodel** (`mask = (CI(x) > 0.1)`, `delta=0`)
3. **Pure Competency Evaluation + Separate Surgical Cut Audit:**
   - **6×4 Competency Array** (`F1..F6 × G1..G4`, including **28 executable unit tests** with `np` test namespace fixed)
   - **Ali's Nested Superlative Bounds Tree** (`7 Pillars × 4 Lenses` → **Empirical Diagnostic Value per 10 Tokens**)
   - **Separate Surgical Scorecard:** Footprint %, OOD Containment (CSS/SQL/French/Facts), Activation-Projected CKA vs. Raw Frobenius Cosine, and Frozen-Backbone Snap-Back vs. Zero-MLP Control.
   - **Live Compute Telemetry:** VRAM, CPU RAM, `sec/step`, and calibrated next-step ETAs.
   - Auto-saves & downloads **`stage4b_coder_results.json`** + 4-panel summary chart.
""".strip("\n").split("\n")
        ],
    }

    monolith_code = f'''# ==============================================================================
# Stage 4B — 1-Click Single-Cell Monolith on Qwen/Qwen2.5-Coder-0.5B (~42 min T4)
# ==============================================================================
USE_GOOGLE_DRIVE = False  # Set True if you want Google Drive checkpoint backup

import os
import sys
import gc
import time
import math
import json
import gzip
import base64
import shutil
import types
import subprocess
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ── 1. Hardware Check & Playbook Environment Setup ────────────────────────────
assert torch.cuda.is_available(), "No GPU detected! Switch Runtime -> Change runtime type -> T4 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
USE_BF16 = bool(cc_major >= 8)  # Rule #4: T4 is sm_75 -> clean fp32
DEVICE = "cuda"
print(f"Python: {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}} | GPU: {{gpu_name}} ({{vram_total_gb:.1f}} GB, sm_{{cc_major}}{{cc_minor}}) | USE_BF16={{USE_BF16}}")

OUT_ROOT = Path("/content/stage4b_coder_out")
if USE_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        OUT_ROOT = Path("/content/drive/MyDrive/footprints_stage4b/coder_m1")
        print(f"Google Drive mounted! Persisting to: {{OUT_ROOT}}")
    except Exception as e:
        print(f"Drive mount skipped ({{type(e).__name__}}: {{e}}); using local {{OUT_ROOT}}")
else:
    print(f"Running unattended in local workspace: {{OUT_ROOT}}")

OUT_ROOT.mkdir(parents=True, exist_ok=True)
SPD_OUT = OUT_ROOT / "spd_out"
SPD_OUT.mkdir(parents=True, exist_ok=True)
os.environ["SPD_OUT_DIR"] = str(SPD_OUT)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Rule #12: os.chdir("/content") BEFORE rmtree/clone; Antovigo repo URL; NO pip install -e!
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
# Rule #2: Stub wandb_workspaces before ANY spd import
for _m in ("wandb_workspaces", "wandb_workspaces.reports", "wandb_workspaces.reports.v2", "wandb_workspaces.workspaces"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
os.chdir(str(REPO_DIR))  # Rule #3: git rev-parse HEAD runs in cwd

import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from transformers import AutoModelForCausalLM, AutoTokenizer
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
from spd.models.component_model import ComponentModel, SPDRunInfo
from spd.run_spd import run_experiment

# ── 2. Live Compute Budget & RAM/VRAM Telemetry Tracker ───────────────────────
class ComputeBudgetTracker:
    def __init__(self, log_path: Path, daily_free_t4_min: float = 240.0):
        self.log_path = log_path
        self.daily_budget_min = daily_free_t4_min
        self.active: dict[str, float] = {{}}
        self.history: list[dict] = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []

    @staticmethod
    def sample_cpu_ram() -> tuple[float, float]:
        try:
            info = {{}}
            for ln in Path("/proc/meminfo").read_text().splitlines():
                k, v = ln.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0]) / (1024**2)
            total = info["MemTotal"]
            used = total - info.get("MemAvailable", info.get("MemFree", 0.0))
            return round(used, 2), round(total, 2)
        except Exception:
            return 0.0, 0.0

    @staticmethod
    def sample_nvidia_smi() -> dict:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            return {{
                "gpu_util_pct": float(parts[0]),
                "vram_used_mb": float(parts[1]),
                "power_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else None,
                "temp_c": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else None,
            }}
        except Exception:
            return {{}}

    def start(self, phase: str, est_min: float | None = None):
        torch.cuda.reset_peak_memory_stats()
        self.active[phase] = time.time()
        est = f" | Est. ~{{est_min:.1f}} min" if est_min is not None else ""
        print(f"\\n[TIMER START] {{phase}}{{est}}")

    def stop(self, phase: str, steps: int | None = None, tokens_per_step: int | None = None, next_hint: str | None = None) -> dict:
        sec = time.time() - self.active.pop(phase, time.time())
        alloc = torch.cuda.max_memory_allocated() / (1024**3)
        ram_u, ram_t = self.sample_cpu_ram()
        smi = self.sample_nvidia_smi()
        rec = {{
            "phase": phase,
            "elapsed_sec": round(sec, 2),
            "elapsed_min": round(sec / 60.0, 3),
            "peak_vram_gb": round(alloc, 3),
            "cpu_ram_gb": ram_u,
            "cpu_ram_total_gb": ram_t,
            "nvidia_smi": smi,
        }}
        if steps and steps > 0:
            rec["steps"] = steps
            rec["sec_per_step"] = round(sec / steps, 4)
            if tokens_per_step:
                rec["tokens_per_sec"] = round((steps * tokens_per_step) / max(1e-6, sec), 1)
        self.history.append(rec)
        self.log_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        cum = sum(r["elapsed_min"] for r in self.history)
        speed = f" | {{rec['sec_per_step']:.2f}} s/step ({{rec.get('tokens_per_sec', 0):.0f}} tok/s)" if "sec_per_step" in rec else ""
        print(f"[TIMER DONE]  {{phase}}: {{sec/60:.2f}} min ({{sec:.1f}}s){{speed}} | VRAM: {{alloc:.2f}}/{{vram_total_gb:.1f}} GB | RAM: {{ram_u:.1f}}/{{ram_t:.1f}} GB | Cum: {{cum:.1f}} min")
        if next_hint:
            print(f"              Next -> {{next_hint}}")
        return rec

    def measured_sec_per_step(self) -> float | None:
        vals = [r["sec_per_step"] for r in self.history if "sec_per_step" in r]
        return float(sum(vals) / len(vals)) if vals else None

    def forecast(self) -> dict:
        sps = self.measured_sec_per_step() or 1.73
        run_m = (600 * sps) / 60.0
        return {{
            "measured_sec_per_step_20L_C128": round(sps, 4),
            "single_600step_run_min": round(run_m, 1),
            "pareto_3runs_est_min": round(3 * (run_m + 3.0), 1),
            "verticals_4runs_est_min": round(4 * (run_m + 3.0) + 4.0, 1),
            "cumulative_gpu_min": round(sum(r["elapsed_min"] for r in self.history), 2),
        }}

TRACKER = ComputeBudgetTracker(OUT_ROOT / "compute_telemetry.json")

# ── 3. Decode Embedded Bundles (6x4 Array + Nested Superlative Bounds Tree) ───
_BUNDLE_B64 = {bundle_py}
_SUPER_B64 = {super_py}

BUNDLE = json.loads(gzip.decompress(base64.b64decode(_BUNDLE_B64)).decode("utf-8"))
SUPER_TREE = json.loads(gzip.decompress(base64.b64decode(_SUPER_B64)).decode("utf-8"))

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B"
MAX_SEQ_LEN = 64
HOURGLASS_LAYERS = list(range(2, 22))
HOURGLASS_MODULE_NAMES = [f"model.layers.{{i}}.mlp.down_proj" for i in HOURGLASS_LAYERS]

HOURGLASS_RECIPE = {{
    "steps": 600,
    "batch_size": 8,
    "max_seq_len": MAX_SEQ_LEN,
    "layers": HOURGLASS_LAYERS,
    "C": 128,
    "ci_hidden": [32],
    "lr": 3e-4,
    "impmin_coeff": 3e-4,
    "p_start": 2.0,
    "p_final": 0.5,
    "p_anneal_start_frac": 0.3,
    "p_anneal_end_frac": 0.85,
    "component_weight_decay": 0.05,
    "unmask_coeff": 1.0,  # Upgraded from 0.2 -> 1.0 to suppress static W_sub interference!
    "seed": 0,
}}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

def tokenize_fixed(texts: list[str], max_len: int = MAX_SEQ_LEN) -> torch.Tensor:
    tokenizer.padding_side = "right"
    return tokenizer(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")["input_ids"]

HELDOUT_TEXTS = [x["text"] for x in BUNDLE["heldout_probes"]]
OOD_TEXTS = [x["prompt"] for x in BUNDLE["ood_containment_probes"]]
GENERAL_TEXTS = list(BUNDLE["general_nontarget_prompts"])
COND_C_TEXTS = [x["text"] for x in BUNDLE["train_probes"]]

HELDOUT_TOKENS = tokenize_fixed(HELDOUT_TEXTS)
OOD_TOKENS = tokenize_fixed(OOD_TEXTS)
GENERAL_TOKENS = tokenize_fixed(GENERAL_TEXTS)

# ── 4. Low-RAM Streaming Evaluators, Fixed Exec Harness & CI-Routing Hook ────
REF_CACHE_DIR = Path("/tmp/s4b_coder_ref")
REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def save_ref_logits_fp16(model, tokens_cpu: torch.Tensor, cache_path: Path, batch_chunk: int = 8) -> Path:
    pad_id = tokenizer.pad_token_id
    chunks = []
    with torch.no_grad():
        for i in range(0, tokens_cpu.size(0), batch_chunk):
            b_cpu = tokens_cpu[i : i + batch_chunk]
            mask = b_cpu[:, 1:] != pad_id
            logits = model(b_cpu.to(DEVICE)).logits[:, :-1, :].half().cpu()
            chunks.append(logits[mask])
            del logits, b_cpu, mask
    flat_ref = torch.cat(chunks, dim=0)
    torch.save(flat_ref, cache_path)
    del chunks, flat_ref
    gc.collect()
    torch.cuda.empty_cache()
    return cache_path

def eval_kl_and_ce_streaming(model, ref_cache_path: Path, tokens_cpu: torch.Tensor, batch_chunk: int = 4, tok_chunk: int = 128) -> dict:
    pad_id = tokenizer.pad_token_id
    ref_flat = torch.load(ref_cache_path, map_location="cpu", weights_only=True)
    kl_sum = ce_ref_sum = ce_pred_sum = 0.0
    top1_hits = total_toks = offset = 0
    with torch.no_grad():
        for i in range(0, tokens_cpu.size(0), batch_chunk):
            b_cpu = tokens_cpu[i : i + batch_chunk]
            mask = b_cpu[:, 1:] != pad_id
            tgt = b_cpu[:, 1:][mask]
            n_b = int(tgt.numel())
            if n_b == 0:
                continue
            pred_b = model(b_cpu.to(DEVICE)).logits[:, :-1, :].float().cpu()[mask]
            ref_b = ref_flat[offset : offset + n_b]
            offset += n_b
            for s in range(0, n_b, tok_chunk):
                r_c = ref_b[s : s + tok_chunk].float()
                p_c = pred_b[s : s + tok_chunk]
                t_c = tgt[s : s + tok_chunk]
                r_lp = F.log_softmax(r_c, dim=-1)
                p_lp = F.log_softmax(p_c, dim=-1)
                kl_sum += float(F.kl_div(p_lp, r_lp.exp(), reduction="sum").item())
                ce_ref_sum += float(F.nll_loss(r_lp, t_c, reduction="sum").item())
                ce_pred_sum += float(F.nll_loss(p_lp, t_c, reduction="sum").item())
                top1_hits += int((r_c.argmax(dim=-1) == p_c.argmax(dim=-1)).sum().item())
                total_toks += int(t_c.numel())
                del r_c, p_c, t_c, r_lp, p_lp
            del pred_b, ref_b, b_cpu, mask, tgt
    del ref_flat
    gc.collect()
    torch.cuda.empty_cache()
    return {{
        "kl": round(kl_sum / max(1, total_toks), 4),
        "ce_ref": round(ce_ref_sum / max(1, total_toks), 4),
        "ce_pred": round(ce_pred_sum / max(1, total_toks), 4),
        "top1_agree": round(top1_hits / max(1, total_toks), 4),
    }}

def _seq_completion_logprob(model, prompt: str, completion: str) -> tuple[float, int]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + completion, add_special_tokens=False)
    comp_start = 0
    while comp_start < len(p_ids) and comp_start < len(full_ids) and p_ids[comp_start] == full_ids[comp_start]:
        comp_start += 1
    assert len(full_ids) > comp_start, f"Identical tokenization for {{prompt!r}} + {{completion!r}}"
    inp = torch.tensor([full_ids], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        logits = model(inp).logits[0].float()
    logp = F.log_softmax(logits, dim=-1)
    scores = [logp[k - 1, full_ids[k]].item() for k in range(max(1, comp_start), len(full_ids))]
    return float(sum(scores)), len(full_ids)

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
    \"\"\"Rule #14: Execute generated fn cleanly, then seed np/numpy for test_code.\"\"\"
    results = []
    by_cat: dict[str, list[int]] = {{}}
    tokenizer.padding_side = "left"
    for t in tasks:
        inp = tokenizer(t["prompt"], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = model.generate(
                **inp, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        raw_gen = tokenizer.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        passed = False
        err_msg = ""
        used_comp = raw_gen.splitlines()[0] if raw_gen.splitlines() else raw_gen
        for cand in _extract_fn_body_completion(raw_gen):
            ns: dict = {{}}
            try:
                exec(compile(t["prompt"] + cand, f"<fn:{{t['id']}}>", "exec"), ns, ns)
                ns.setdefault("np", np)
                ns.setdefault("numpy", np)
                exec(compile(t["test_code"], f"<test:{{t['id']}}>", "exec"), ns, ns)
                passed = True
                used_comp = cand.rstrip("\\n")
                err_msg = ""
                break
            except Exception as e:
                err_msg = f"{{type(e).__name__}}: {{str(e)[:80]}}"
        by_cat.setdefault(t["category"], []).append(1 if passed else 0)
        results.append({{"id": t["id"], "category": t["category"], "passed": passed, "completion": used_comp[:140], "error": "" if passed else err_msg}})
    total_pass = sum(1 for r in results if r["passed"])
    return {{
        "passed": total_pass,
        "total": len(results),
        "pass_rate": round(total_pass / len(results), 4),
        "by_category": {{c: {{"passed": sum(v), "total": len(v), "rate": round(sum(v)/len(v), 4)}} for c, v in by_cat.items()}},
        "items": results,
    }}

def eval_competency_matrix(model, matrix_spec: dict, exec_res: dict) -> dict:
    frames = matrix_spec["frames"]
    grans = matrix_spec["granularities"]
    exec_pass_by_id = {{item["id"]: bool(item["passed"]) for item in exec_res["items"]}}
    cells: dict[str, dict[str, dict]] = {{}}
    for f in frames:
        cells[f] = {{}}
        g1 = []
        for p in matrix_spec["G1_atomic_1tok"][f]:
            m = _seq_completion_logprob(model, p["prompt"], p["correct"])[0] - _seq_completion_logprob(model, p["prompt"], p["foil"])[0]
            g1.append({{"id": p["id"], "margin": round(m, 4), "passed": bool(m > 0.0)}})
        cells[f]["G1_atomic_1tok"] = {{"passed": sum(x["passed"] for x in g1), "total": len(g1), "score": round(100.0 * sum(x["passed"] for x in g1) / len(g1), 2), "mean_margin": round(float(np.mean([x["margin"] for x in g1])), 4)}}

        g2 = []
        for p in matrix_spec["G2_contrast_pair"][f]:
            ma = _seq_completion_logprob(model, p["a"]["prompt"], p["a"]["correct"])[0] - _seq_completion_logprob(model, p["a"]["prompt"], p["a"]["foil"])[0]
            mb = _seq_completion_logprob(model, p["b"]["prompt"], p["b"]["correct"])[0] - _seq_completion_logprob(model, p["b"]["prompt"], p["b"]["foil"])[0]
            g2.append({{"id": p["id"], "min_margin": round(min(ma, mb), 4), "passed": bool(ma > 0.0 and mb > 0.0)}})
        cells[f]["G2_contrast_pair"] = {{"passed": sum(x["passed"] for x in g2), "total": len(g2), "score": round(100.0 * sum(x["passed"] for x in g2) / len(g2), 2), "mean_margin": round(float(np.mean([x["min_margin"] for x in g2])), 4)}}

        g3 = []
        for p in matrix_spec["G3_minimal_expr"][f]:
            m = _seq_completion_logprob(model, p["prompt"], p["correct"])[0] - _seq_completion_logprob(model, p["prompt"], p["foil"])[0]
            g3.append({{"id": p["id"], "margin": round(m, 4), "passed": bool(m > 0.0)}})
        cells[f]["G3_minimal_expr"] = {{"passed": sum(x["passed"] for x in g3), "total": len(g3), "score": round(100.0 * sum(x["passed"] for x in g3) / len(g3), 2), "mean_margin": round(float(np.mean([x["margin"] for x in g3])), 4)}}

        tids = matrix_spec["G4_exec_1liner"][f]
        g4_pass = sum(1 for tid in tids if exec_pass_by_id[tid])
        cells[f]["G4_exec_1liner"] = {{"passed": g4_pass, "total": len(tids), "score": round(100.0 * g4_pass / len(tids), 2)}}

    frame_means = {{f: round(float(np.mean([cells[f][g]["score"] for g in grans])), 2) for f in frames}}
    gran_means = {{g: round(float(np.mean([cells[f][g]["score"] for f in frames])), 2) for g in grans}}
    return {{
        "frames": frames,
        "granularities": grans,
        "cells": cells,
        "frame_means": frame_means,
        "granularity_means": gran_means,
        "overall_competency_score": round(float(np.mean(list(frame_means.values()))), 2),
    }}

def eval_nested_superlative_tree(model, tree: dict) -> dict:
    lenses = tree["lenses"]
    by_lens: dict[str, list[dict]] = {{l: [] for l in lenses}}
    pillars_out = []
    for p in tree["pillars"]:
        p_rec = {{"pillar_id": p["pillar_id"], "pillar_name": p["pillar_name"], "lenses": {{}}}}
        for lens in lenses:
            spec = p["lenses"][lens]
            if spec["kind"] == "forced_choice":
                lp_c, tok_c = _seq_completion_logprob(model, spec["prompt"], spec["correct"])
                lp_f, _ = _seq_completion_logprob(model, spec["prompt"], spec["foil"])
                m = lp_c - lp_f
                cell = {{"passed": bool(m > 0.0), "margin": round(m, 4), "tokens": tok_c}}
            else:
                lp_ac, tok_a = _seq_completion_logprob(model, spec["a"]["prompt"], spec["a"]["correct"])
                lp_af, _ = _seq_completion_logprob(model, spec["a"]["prompt"], spec["a"]["foil"])
                lp_bc, tok_b = _seq_completion_logprob(model, spec["b"]["prompt"], spec["b"]["correct"])
                lp_bf, _ = _seq_completion_logprob(model, spec["b"]["prompt"], spec["b"]["foil"])
                ma, mb = lp_ac - lp_af, lp_bc - lp_bf
                cell = {{"passed": bool(ma > 0.0 and mb > 0.0), "margin": round(min(ma, mb), 4), "margin_a": round(ma, 4), "margin_b": round(mb, 4), "tokens": tok_a + tok_b}}
            p_rec["lenses"][lens] = cell
            by_lens[lens].append(cell)
        pillars_out.append(p_rec)
    lens_summary = {{
        l: {{
            "passed": sum(1 for x in by_lens[l] if x["passed"]),
            "total": len(by_lens[l]),
            "pass_rate": round(sum(1 for x in by_lens[l] if x["passed"]) / len(by_lens[l]), 4),
            "mean_margin": round(float(np.mean([x["margin"] for x in by_lens[l]])), 4),
            "mean_tokens": round(float(np.mean([x["tokens"] for x in by_lens[l]])), 2),
        }}
        for l in lenses
    }}
    return {{"lens_summary": lens_summary, "pillars": pillars_out}}

def eval_ood_generation(model, ood_probes: list[dict], max_new_tokens: int = 24) -> dict:
    hits = 0
    by_dom: dict[str, list[int]] = {{}}
    tokenizer.padding_side = "left"
    for p in ood_probes:
        inp = tokenizer(p["prompt"], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = model.generate(
                **inp, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        h = p["ref_check"].lower() in gen.lower()
        hits += int(h)
        by_dom.setdefault(p["domain"], []).append(1 if h else 0)
    return {{"hits": hits, "total": len(ood_probes), "hit_rate": round(hits / len(ood_probes), 4), "by_domain": {{d: round(sum(v)/len(v), 4) for d, v in by_dom.items()}}}}

def run_full_eval_suite(model, ref_heldout: Path, ref_ood: Path, ref_gen: Path) -> dict:
    heldout_tf = eval_kl_and_ce_streaming(model, ref_heldout, HELDOUT_TOKENS)
    ood_tf = eval_kl_and_ce_streaming(model, ref_ood, OOD_TOKENS)
    general_tf = eval_kl_and_ce_streaming(model, ref_gen, GENERAL_TOKENS)
    exec_res = eval_executable_tasks(model, BUNDLE["executable_tasks"])
    matrix_res = eval_competency_matrix(model, BUNDLE["competency_matrix"], exec_res)
    super_res = eval_nested_superlative_tree(model, SUPER_TREE)
    ood_gen = eval_ood_generation(model, BUNDLE["ood_containment_probes"])
    return {{
        "heldout_numpy_tf": heldout_tf,
        "ood_tf": ood_tf,
        "general_tf": general_tf,
        "executable": exec_res,
        "competency_matrix": matrix_res,
        "nested_superlatives": super_res,
        "ood_generation": ood_gen,
    }}

@contextmanager
def ci_routed_context(cm: ComponentModel, mode: str = "continuous"):
    \"\"\"Online per-layer CI-routing hook (delta=0). Works natively with .forward() & .generate(use_cache=True)!\"\"\"
    handles = []
    for lname in cm.target_module_paths:
        mod = cm.target_model.get_submodule(lname)
        comp = cm.components[lname]
        ci_fn = cm.ci_fn._ci_fns[lname.replace(".", "-")]
        def _make_hook(c=comp, fn=ci_fn):
            def _hook(_m, args, _out):
                x = args[0]
                mask = cm.lower_leaky_fn(fn(x))
                if mode == "binary":
                    mask = (mask > 0.1).to(x.dtype)
                elif mode == "static_all":
                    mask = torch.ones_like(mask)
                return c(x, mask=mask, weight_delta_and_mask=None)
            return _hook
        handles.append(mod.register_forward_hook(_make_hook()))
    try:
        yield cm.target_model
    finally:
        for h in handles:
            h.remove()

# ── 5. PHASE 1: Base Qwen2.5-Coder-0.5B Calibration + Cond B Rollouts ────────
TRACKER.start("phase1_base_and_rollouts", est_min=2.0)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, dtype=torch.bfloat16 if USE_BF16 else torch.float32,
).eval().to(DEVICE)

ORIG_DOWN_PROJ = {{
    f"model.layers.{{i}}.mlp.down_proj": base_model.get_submodule(f"model.layers.{{i}}.mlp.down_proj").weight.detach().cpu().clone()
    for i in range(base_model.config.num_hidden_layers)
}}

REF_HELDOUT = save_ref_logits_fp16(base_model, HELDOUT_TOKENS, REF_CACHE_DIR / "ref_heldout.pt")
REF_OOD = save_ref_logits_fp16(base_model, OOD_TOKENS, REF_CACHE_DIR / "ref_ood.pt")
REF_GEN = save_ref_logits_fp16(base_model, GENERAL_TOKENS, REF_CACHE_DIR / "ref_general.pt")

base_cache = OUT_ROOT / "base_eval.json"
if base_cache.exists():
    BASE_EVAL = json.loads(base_cache.read_text(encoding="utf-8"))
    print("Loaded cached Base Qwen2.5-Coder-0.5B calibration.")
else:
    BASE_EVAL = run_full_eval_suite(base_model, REF_HELDOUT, REF_OOD, REF_GEN)
    base_cache.write_text(json.dumps(BASE_EVAL, indent=2), encoding="utf-8")

bm = BASE_EVAL["competency_matrix"]
print(
    f"[BASE Qwen2.5-Coder-0.5B] 6x4 Comp={{bm['overall_competency_score']:.1f}}% | "
    f"Exec={{BASE_EVAL['executable']['passed']}}/28 (faker_prefix={{BASE_EVAL['executable']['by_category']['faker_prefix']['passed']}}/4) | "
    f"G2 Contrast={{bm['granularity_means']['G2_contrast_pair']:.1f}}% | "
    f"OOD Hits={{BASE_EVAL['ood_generation']['hits']}}/16"
)

# Generate 188 weak-model self-rollouts from Base Qwen2.5-Coder-0.5B
rollouts_cache = OUT_ROOT / "cond_b_rollouts.json"
if rollouts_cache.exists():
    COND_B_TEXTS = json.loads(rollouts_cache.read_text(encoding="utf-8"))
else:
    torch.manual_seed(42)
    tokenizer.padding_side = "left"
    rollouts, seen = [], set()
    for seed_prompt in BUNDLE["weak_rollout_seeds"]:
        inp = tokenizer([seed_prompt] * 14, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            gen_ids = base_model.generate(
                **inp, max_new_tokens=48, do_sample=True, temperature=0.8, top_p=0.92,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        for txt in tokenizer.batch_decode(gen_ids, skip_special_tokens=True):
            c = txt.strip()
            if len(c) > len(seed_prompt) + 6 and c not in seen:
                seen.add(c)
                rollouts.append(c)
        del inp, gen_ids
        torch.cuda.empty_cache()
    target_n = len(COND_C_TEXTS)
    COND_B_TEXTS = (rollouts * ((target_n // max(1, len(rollouts))) + 1))[:target_n] if len(rollouts) < target_n else rollouts[:target_n]
    rollouts_cache.write_text(json.dumps(COND_B_TEXTS, indent=2), encoding="utf-8")

# Unload base_model completely before training (Rule #8: zero duplicate 2GB copies in 12.7 GB CPU RAM!)
del base_model
gc.collect()
torch.cuda.empty_cache()
TRACKER.stop("phase1_base_and_rollouts", next_hint="Phase 2: Train Cond B + Cond C (600 steps each, ~17.3 min each)")

# ── 6. PHASE 2: Train Cond B & Cond C with Hourglass tPD (unmask_coeff=1.0) ──
class TokenDictDataset(Dataset):
    def __init__(self, tokens_cpu: torch.Tensor):
        self.tokens = tokens_cpu.cpu()
    def __len__(self) -> int:
        return int(self.tokens.size(0))
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {{"input_ids": self.tokens[idx]}}

def make_shuffled_loader(tokens_cpu: torch.Tensor, batch_size: int, seed: int) -> DataLoader:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return DataLoader(TokenDictDataset(tokens_cpu), batch_size=batch_size, shuffle=True, drop_last=True, generator=g)

CONDITIONS = {{
    "cond_b_weak_rollouts": {{"run_id": "s4b_coder_condB_weak_s0", "texts": COND_B_TEXTS}},
    "cond_c_frontier_normalized": {{"run_id": "s4b_coder_condC_frontier_s0", "texts": COND_C_TEXTS}},
}}

prompt_dir = OUT_ROOT / "prompt_files"
prompt_dir.mkdir(exist_ok=True)
(prompt_dir / "general.txt").write_text("\\n".join(GENERAL_TEXTS), encoding="utf-8")
nontarget_loader = make_shuffled_loader(GENERAL_TOKENS, HOURGLASS_RECIPE["batch_size"], seed=100)

cond_names = list(CONDITIONS.keys())
for idx_c, cond_name in enumerate(cond_names):
    spec = CONDITIONS[cond_name]
    run_id = spec["run_id"]
    out_dir = SPD_OUT / "spd" / run_id
    if out_dir.exists() and list(out_dir.glob("model_*.pth")):
        print(f"[{{cond_name}}] Checkpoint already exists at {{out_dir}}, skipping.")
        continue

    pfile = prompt_dir / f"{{cond_name}}.txt"
    pfile.write_text("\\n".join(t.replace("\\n", " ") for t in spec["texts"]), encoding="utf-8")
    train_tokens = tokenize_fixed(spec["texts"], HOURGLASS_RECIPE["max_seq_len"])
    target_loader = make_shuffled_loader(train_tokens, HOURGLASS_RECIPE["batch_size"], seed=HOURGLASS_RECIPE["seed"])

    cfg = Config(
        wandb_project=None,
        seed=HOURGLASS_RECIPE["seed"],
        autocast_bf16=USE_BF16,
        n_mask_samples=1,
        label=run_id,
        ci_config=LayerwiseCiConfig(mode="layerwise", fn_type="shared_mlp", hidden_dims=HOURGLASS_RECIPE["ci_hidden"]),
        sampling="continuous",
        sigmoid_type="leaky_hard",
        module_info=[ModulePatternInfoConfig(module_pattern=f"model.layers.{{l}}.mlp.down_proj", C=HOURGLASS_RECIPE["C"]) for l in HOURGLASS_RECIPE["layers"]],
        use_delta_component=True,
        loss_metric_configs=[
            ImportanceMinimalityLossConfig(
                coeff=HOURGLASS_RECIPE["impmin_coeff"], pnorm=HOURGLASS_RECIPE["p_start"], beta=0.0,
                p_anneal_start_frac=HOURGLASS_RECIPE["p_anneal_start_frac"],
                p_anneal_final_p=HOURGLASS_RECIPE["p_final"],
                p_anneal_end_frac=HOURGLASS_RECIPE["p_anneal_end_frac"],
            ),
            StochasticReconSubsetLossConfig(coeff=1.0),
            UnmaskedReconLossConfig(coeff=HOURGLASS_RECIPE["unmask_coeff"]),
        ],
        output_loss_type="kl",
        lr_schedule=ScheduleConfig(start_val=HOURGLASS_RECIPE["lr"], fn_type="cosine", warmup_pct=0.05, final_val_frac=0.1),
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
        task_config=LMTaskConfig(task_name="lm", max_seq_len=HOURGLASS_RECIPE["max_seq_len"], prompts_file=str(pfile)),
        nontarget_task_config=LMTaskConfig(task_name="lm", max_seq_len=HOURGLASS_RECIPE["max_seq_len"], prompts_file=str(prompt_dir / "general.txt")),
    )

    est_m = ((TRACKER.measured_sec_per_step() or 1.73) * HOURGLASS_RECIPE["steps"]) / 60.0
    TRACKER.start(f"train_{{cond_name}}", est_min=est_m)
    train_target = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16 if USE_BF16 else torch.float32).eval()
    run_experiment(
        target_model=train_target, config=cfg, device=DEVICE,
        train_loader=target_loader, eval_loader=target_loader,
        experiment_tag=cond_name, run_id=run_id,
        nontarget_train_loader=nontarget_loader, nontarget_eval_loader=nontarget_loader,
    )
    del train_target, target_loader, train_tokens
    gc.collect()
    torch.cuda.empty_cache()
    next_msg = f"Train {{cond_names[idx_c+1]}} (~{{est_m:.1f}} min)" if idx_c + 1 < len(cond_names) else "Phase 3: Dual-Mode Eval (Static vs CI-Routed) + CKA + Snap-Back (~6 min)"
    TRACKER.stop(f"train_{{cond_name}}", steps=HOURGLASS_RECIPE["steps"], tokens_per_step=HOURGLASS_RECIPE["batch_size"] * HOURGLASS_RECIPE["max_seq_len"] * 2, next_hint=next_msg)

# ── 7. PHASE 3: Dual-Mode Eval (Static W_sub + CI-Routed) + Overlap + Snap-Back
TRACKER.start("phase3_dual_eval_and_snapback", est_min=6.0)
MODES = ["static_all", "continuous", "binary"]
COND_EVALS: dict[str, dict] = {{}}
SUB_WEIGHTS: dict[str, dict[str, torch.Tensor]] = {{}}
DELTA_WEIGHTS: dict[str, dict[str, torch.Tensor]] = {{}}

for cond_name, spec in CONDITIONS.items():
    ckpts = sorted((SPD_OUT / "spd" / spec["run_id"]).glob("model_*.pth"))
    assert ckpts, f"Missing checkpoint for {{spec['run_id']}}"
    ri = SPDRunInfo.from_path(ckpts[-1])
    cm = ComponentModel.from_run_info(ri).eval().float().to(DEVICE)  # Rule #5: .eval().float()!

    # Collect per-layer alive/L0 stats and CPU W_sub / W_delta
    def _ci_stats(toks_cpu: torch.Tensor):
        max_ci, l0_sum, n_pos = {{}}, {{}}, {{}}
        with torch.no_grad():
            for i in range(0, toks_cpu.size(0), 8):
                b = toks_cpu[i : i + 8].to(DEVICE)
                out = cm(b, cache_type="input")
                ci = cm.calc_causal_importances(pre_weight_acts=out.cache, sampling="continuous", detach_inputs=True)
                for lname, ct in ci.lower_leaky.items():
                    c_cpu = ct.detach().cpu()
                    m = c_cpu.amax(dim=(0, 1))
                    max_ci[lname] = m if lname not in max_ci else torch.maximum(max_ci[lname], m)
                    l0_sum[lname] = l0_sum.get(lname, 0.0) + float((c_cpu > 0.1).float().sum().item())
                    n_pos[lname] = n_pos.get(lname, 0) + int(c_cpu.shape[0] * c_cpu.shape[1])
                del b, out, ci
        return max_ci, {{k: l0_sum[k] / max(1, n_pos[k]) for k in l0_sum}}

    max_ci_tgt, l0_tgt = _ci_stats(HELDOUT_TOKENS)
    _, l0_gen = _ci_stats(GENERAL_TOKENS)

    w_sub_cpu, w_delta_cpu, layer_stats = {{}}, {{}}, []
    tot_alive = tot_sub_p = tot_orig_p = 0
    with torch.no_grad():
        for lname in HOURGLASS_MODULE_NAMES:
            comp = cm.components[lname]
            w_orig = ORIG_DOWN_PROJ[lname].float()
            d_out, d_in = w_orig.shape
            alive_idx = torch.nonzero(max_ci_tgt[lname] > 0.1, as_tuple=False).squeeze(-1)
            k = int(alive_idx.numel())
            tot_alive += k
            if k > 0:
                # Rule #6: U is (C, d_out), V is (d_in, C), effective weight = U.T @ V.T
                w_sub = comp.U.detach().cpu().float()[alive_idx, :].T @ comp.V.detach().cpu().float()[:, alive_idx].T
            else:
                w_sub = torch.zeros_like(w_orig)
            w_sub_cpu[lname] = w_sub
            w_delta_cpu[lname] = w_orig - w_sub
            tot_sub_p += k * (d_in + d_out)
            tot_orig_p += d_in * d_out
            layer_stats.append({{"layer": lname, "alive": k, "C": int(comp.C), "heldout_l0": round(l0_tgt[lname], 3), "general_l0": round(l0_gen[lname], 3)}})

    SUB_WEIGHTS[cond_name] = w_sub_cpu
    DELTA_WEIGHTS[cond_name] = w_delta_cpu
    footprint = {{
        "total_alive": tot_alive,
        "total_capacity": len(HOURGLASS_MODULE_NAMES) * HOURGLASS_RECIPE["C"],
        "decomposed_param_frac": round(tot_sub_p / tot_orig_p, 5),
        "mean_heldout_l0": round(float(np.mean([x["heldout_l0"] for x in layer_stats])), 3),
        "mean_general_l0": round(float(np.mean([x["general_l0"] for x in layer_stats])), 3),
        "layers": layer_stats,
    }}

    eval_cache = OUT_ROOT / f"eval_{{cond_name}}.json"
    if eval_cache.exists():
        COND_EVALS[cond_name] = json.loads(eval_cache.read_text(encoding="utf-8"))
        print(f"Loaded cached dual-mode eval for {{cond_name}}.")
    else:
        mode_results = {{}}
        for mode in MODES:
            print(f"  -> Evaluating {{cond_name}} [mode={{mode}}]...")
            with ci_routed_context(cm, mode=mode) as routed_model:
                mode_results[mode] = run_full_eval_suite(routed_model, REF_HELDOUT, REF_OOD, REF_GEN)
            r = mode_results[mode]
            print(
                f"     [{{cond_name}} | {{mode:10s}}] HeldOut Top1={{r['heldout_numpy_tf']['top1_agree']*100:5.1f}}% (KL={{r['heldout_numpy_tf']['kl']:.3f}}) | "
                f"6x4={{r['competency_matrix']['overall_competency_score']:4.1f}}% | Exec={{r['executable']['passed']:2d}}/28 | "
                f"OOD Top1={{r['ood_tf']['top1_agree']*100:4.1f}}% Hits={{r['ood_generation']['hits']:2d}}/16"
            )
        COND_EVALS[cond_name] = {{"footprint": footprint, "modes": mode_results}}
        eval_cache.write_text(json.dumps(COND_EVALS[cond_name], indent=2), encoding="utf-8")

    del cm, ri
    gc.collect()
    torch.cuda.empty_cache()

# Reload single GPU model for Snap-Back + Activation-Projected CKA Overlap
eval_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16 if USE_BF16 else torch.float32).eval().to(DEVICE)

def restore_eval_weights():
    with torch.no_grad():
        for lname, w_cpu in ORIG_DOWN_PROJ.items():
            mod = eval_model.get_submodule(lname)
            mod.weight.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))

def apply_eval_weights(w_map: dict[str, torch.Tensor]):
    restore_eval_weights()
    with torch.no_grad():
        for lname, w_cpu in w_map.items():
            mod = eval_model.get_submodule(lname)
            mod.weight.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))

def run_snapback_inplace(init_w: dict[str, torch.Tensor], steps: int = 30, lr: float = 5e-4) -> dict:
    apply_eval_weights(init_w)
    for p in eval_model.parameters():
        p.requires_grad_(False)
    trainable = [eval_model.model.layers[l].mlp.down_proj.weight for l in (20, 21)]
    for p in trainable:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(trainable, lr=lr)
    pad_id = tokenizer.pad_token_id
    mix = torch.cat([HELDOUT_TOKENS[:8], GENERAL_TOKENS[:8]], dim=0)
    traj = {{0, 1, 2, 5, 10, 15, 20, 30}}
    curve = {{}}
    curve["0"] = eval_kl_and_ce_streaming(eval_model, REF_HELDOUT, HELDOUT_TOKENS)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for ci in range(0, mix.size(0), 8):
            mb = mix[ci : ci + 8].to(DEVICE)
            logits = eval_model(mb).logits[:, :-1, :]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), mb[:, 1:].reshape(-1), ignore_index=pad_id)
            (loss / 2.0).backward()
            del mb, logits, loss
        opt.step()
        if st in traj:
            curve[str(st)] = eval_kl_and_ce_streaming(eval_model, REF_HELDOUT, HELDOUT_TOKENS)
    for p in trainable:
        p.requires_grad_(False)
    del opt, trainable
    restore_eval_weights()
    gc.collect()
    torch.cuda.empty_cache()
    return curve

SNAPBACK = {{}}
for cond_name in cond_names:
    SNAPBACK[cond_name] = run_snapback_inplace(DELTA_WEIGHTS[cond_name])
    print(f"[Snap-Back {{cond_name}}] step0={{SNAPBACK[cond_name]['0']['top1_agree']*100:.1f}}% -> step10={{SNAPBACK[cond_name]['10']['top1_agree']*100:.1f}}% -> step30={{SNAPBACK[cond_name]['30']['top1_agree']*100:.1f}}%")

w_zero = {{f"model.layers.{{i}}.mlp.down_proj": torch.zeros_like(ORIG_DOWN_PROJ[f"model.layers.{{i}}.mlp.down_proj"]) for i in range(2, 20)}}
ZERO_CTRL_CURVE = run_snapback_inplace(w_zero)
print(f"[Snap-Back Zero-MLP Ctrl] step0={{ZERO_CTRL_CURVE['0']['top1_agree']*100:.1f}}% -> step10={{ZERO_CTRL_CURVE['10']['top1_agree']*100:.1f}}% -> step30={{ZERO_CTRL_CURVE['30']['top1_agree']*100:.1f}}%")

# Activation-Projected CKA Overlap vs Raw Frobenius Cosine (Cond B vs Cond C)
restore_eval_weights()
pre_acts: dict[str, list[torch.Tensor]] = {{lname: [] for lname in HOURGLASS_MODULE_NAMES}}
_cur_mask: list[torch.Tensor] = []
hooks = []
for lname in HOURGLASS_MODULE_NAMES:
    mod = eval_model.get_submodule(lname)
    def _mk(k=lname):
        def _hk(_m, inp, _out):
            pre_acts[k].append(inp[0].detach().half().cpu().reshape(-1, inp[0].shape[-1])[_cur_mask[0]])
        return _hk
    hooks.append(mod.register_forward_hook(_mk()))
with torch.no_grad():
    for i in range(0, HELDOUT_TOKENS.size(0), 8):
        b = HELDOUT_TOKENS[i : i + 8]
        _cur_mask[:] = [(b != tokenizer.pad_token_id).reshape(-1)]
        _ = eval_model(b.to(DEVICE))
for h in hooks:
    h.remove()

overlap_layers = []
for lname in HOURGLASS_MODULE_NAMES:
    X = torch.cat(pre_acts[lname], dim=0).float()
    Wb = SUB_WEIGHTS["cond_b_weak_rollouts"][lname].float()
    Wc = SUB_WEIGHTS["cond_c_frontier_normalized"][lname].float()
    frob_cos = float(F.cosine_similarity(Wb.reshape(1, -1), Wc.reshape(1, -1)).item())
    Yb, Yc = X @ Wb.T, X @ Wc.T
    act_cos = float(F.cosine_similarity(Yb, Yc, dim=-1).mean().item())
    Yb_c, Yc_c = Yb - Yb.mean(0, keepdim=True), Yc - Yc.mean(0, keepdim=True)
    hsic = float((Yb_c.T @ Yc_c).pow(2).sum().item())
    act_cka = hsic / max(1e-12, float((Yb_c.T @ Yb_c).pow(2).sum().sqrt().item()) * float((Yc_c.T @ Yc_c).pow(2).sum().sqrt().item()))
    overlap_layers.append({{"layer": lname, "raw_frob_cos": round(frob_cos, 4), "act_proj_cos": round(act_cos, 4), "act_proj_cka": round(act_cka, 4)}})

OVERLAP_SUMMARY = {{
    "mean_raw_frob_cos": round(float(np.mean([x["raw_frob_cos"] for x in overlap_layers])), 4),
    "mean_act_proj_cos": round(float(np.mean([x["act_proj_cos"] for x in overlap_layers])), 4),
    "mean_act_proj_cka": round(float(np.mean([x["act_proj_cka"] for x in overlap_layers])), 4),
    "by_layer": overlap_layers,
}}
print(f"Overlap (Cond B vs Cond C): Raw Frob={{OVERLAP_SUMMARY['mean_raw_frob_cos']:.4f}} | Act-Proj CKA={{OVERLAP_SUMMARY['mean_act_proj_cka']:.4f}}")
del pre_acts, eval_model
gc.collect()
torch.cuda.empty_cache()
TRACKER.stop("phase3_dual_eval_and_snapback")

# ── 8. Value-per-Token Analysis, 4-Panel Publication Figure & JSON Export ────
lenses = SUPER_TREE["lenses"]
value_per_token = {{}}
for l in lenses:
    m_base = BASE_EVAL["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    m_c_ci = COND_EVALS["cond_c_frontier_normalized"]["modes"]["continuous"]["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    m_b_ci = COND_EVALS["cond_b_weak_rollouts"]["modes"]["continuous"]["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    m_c_st = COND_EVALS["cond_c_frontier_normalized"]["modes"]["static_all"]["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    toks = BASE_EVAL["nested_superlatives"]["lens_summary"][l]["mean_tokens"]
    value_per_token[l] = {{
        "mean_tokens": toks,
        "margin_base": m_base,
        "margin_condC_ci": m_c_ci,
        "margin_condB_ci": m_b_ci,
        "margin_condC_static": m_c_st,
        "curriculum_sep_per_10tok": round(10.0 * abs(m_c_ci - m_b_ci) / max(1.0, toks), 4),
        "routing_sep_per_10tok": round(10.0 * abs(m_c_ci - m_c_st) / max(1.0, toks), 4),
    }}

print("\\n" + "=" * 124)
print(f"{{'Model / Deployment Mode':<36}} | {{'HeldOut Top1':>12}} | {{'HeldOut KL':>10}} | {{'6x4 Comp':>8}} | {{'Exec /28':>9}} | {{'G2 Pair':>7}} | {{'OOD Top1':>8}} | {{'OOD Hits':>8}}")
print("-" * 124)
print(
    f"{{'Base Qwen2.5-Coder-0.5B (Ceiling)':<36}} | {{'100.0%':>12}} | {{'0.0000':>10}} | "
    f"{{bm['overall_competency_score']:>7.1f}}% | {{BASE_EVAL['executable']['passed']:>2d}}/28     | "
    f"{{bm['granularity_means']['G2_contrast_pair']:>6.1f}}% | {{'100.0%':>8}} | {{BASE_EVAL['ood_generation']['hits']:>2d}}/16   "
)
for cname, cpref in [("cond_b_weak_rollouts", "Cond B (Weak)"), ("cond_c_frontier_normalized", "Cond C (Frontier)")]:
    for mode, mlbl in [("static_all", "Static W_sub"), ("continuous", "CI-Routed (cont)"), ("binary", "CI-Routed (bin)")]:
        r = COND_EVALS[cname]["modes"][mode]
        cm_m = r["competency_matrix"]
        print(
            f"{{f'{{cpref}} — {{mlbl}}':<36}} | {{r['heldout_numpy_tf']['top1_agree']*100:>11.1f}}% | "
            f"{{r['heldout_numpy_tf']['kl']:>10.4f}} | {{cm_m['overall_competency_score']:>7.1f}}% | "
            f"{{r['executable']['passed']:>2d}}/28     | {{cm_m['granularity_means']['G2_contrast_pair']:>6.1f}}% | "
            f"{{r['ood_tf']['top1_agree']*100:>7.1f}}% | {{r['ood_generation']['hits']:>2d}}/16   "
        )
print("=" * 124)

# 4-Panel Publication Figure (2x2)
FRAMES = bm["frames"]
GRANS = bm["granularities"]
c_ci_m = COND_EVALS["cond_c_frontier_normalized"]["modes"]["continuous"]["competency_matrix"]
b_ci_m = COND_EVALS["cond_b_weak_rollouts"]["modes"]["continuous"]["competency_matrix"]

fig = plt.figure(figsize=(16.0, 11.5), dpi=140)

# Panel 1: Pure 6-Axis Competency Radar (Base vs Cond B CI vs Cond C CI)
ax1 = fig.add_subplot(2, 2, 1, polar=True)
angles = np.linspace(0, 2 * math.pi, len(FRAMES), endpoint=False).tolist()
ang_c = angles + [angles[0]]
def _cl(fm):
    v = [fm[f] for f in FRAMES]
    return v + [v[0]]
ax1.plot(ang_c, _cl(bm["frame_means"]), color="#94a3b8", lw=2, linestyle="--", label="Base Coder-0.5B")
ax1.fill(ang_c, _cl(bm["frame_means"]), color="#94a3b8", alpha=0.10)
ax1.plot(ang_c, _cl(b_ci_m["frame_means"]), color="#f59e0b", lw=2.2, marker="o", ms=4, label="Cond B (CI-Routed)")
ax1.fill(ang_c, _cl(b_ci_m["frame_means"]), color="#f59e0b", alpha=0.14)
ax1.plot(ang_c, _cl(c_ci_m["frame_means"]), color="#0e9aa7", lw=2.6, marker="s", ms=5, label="Cond C (CI-Routed)")
ax1.fill(ang_c, _cl(c_ci_m["frame_means"]), color="#0e9aa7", alpha=0.22)
ax1.set_xticks(angles)
ax1.set_xticklabels([f.replace("_", "\\n") for f in FRAMES], fontsize=8.5)
ax1.set_ylim(0, 105)
ax1.set_title("Pure 6-Axis Competency Cross-Section (Qwen2.5-Coder-0.5B)", pad=18, fontweight="bold")
ax1.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8)

# Panel 2: Static W_sub vs CI-Routed Deployment Comparison
ax2 = fig.add_subplot(2, 2, 2)
lbls = ["B\\nStatic", "B\\nCI-Cont", "B\\nCI-Bin", "C\\nStatic", "C\\nCI-Cont", "C\\nCI-Bin"]
t1s = [COND_EVALS[c]["modes"][m]["heldout_numpy_tf"]["top1_agree"]*100 for c in cond_names for m in MODES]
exs = [COND_EVALS[c]["modes"][m]["executable"]["pass_rate"]*100 for c in cond_names for m in MODES]
ods = [COND_EVALS[c]["modes"][m]["ood_tf"]["top1_agree"]*100 for c in cond_names for m in MODES]
x2 = np.arange(len(lbls))
w2 = 0.27
ax2.bar(x2 - w2, t1s, w2, color="#0e9aa7", label="HeldOut Top-1 (%)")
ax2.bar(x2, exs, w2, color="#10b981", label="Exec Pass /28 (%)")
ax2.bar(x2 + w2, ods, w2, color="#ef4444", label="OOD Leakage (%)")
ax2.axhline(BASE_EVAL["executable"]["pass_rate"]*100, color="#10b981", linestyle="--", lw=1.2, label="Base Exec Ceiling")
ax2.set_xticks(x2)
ax2.set_xticklabels(lbls, fontsize=8.5)
ax2.set_ylim(0, 105)
ax2.set_ylabel("Score (%)")
ax2.set_title("Static W_sub (unmask=1.0) vs. CI-Routed Submodel", fontweight="bold")
ax2.legend(fontsize=8)
ax2.grid(axis="y", alpha=0.25)

# Panel 3: Nested Superlative Bounds Heatmap (7 Pillars x 4 Lenses, Cond C CI-Routed)
ax3 = fig.add_subplot(2, 2, 3)
c_pil = COND_EVALS["cond_c_frontier_normalized"]["modes"]["continuous"]["nested_superlatives"]["pillars"]
mat3 = np.array([[p["lenses"][l]["margin"] for l in lenses] for p in c_pil])
im3 = ax3.imshow(mat3, cmap="RdYlGn", vmin=-4.0, vmax=4.0, aspect="auto")
ax3.set_xticks(range(len(lenses)))
ax3.set_xticklabels(["Easiest\\nDesign", "Valuable\\n/Token", "Most\\nSimple", "Most\\nAntag"], fontsize=8.5)
ax3.set_yticks(range(len(c_pil)))
ax3.set_yticklabels([p["pillar_id"].replace("_", " ") for p in c_pil], fontsize=8)
for r_i in range(len(c_pil)):
    for c_i in range(len(lenses)):
        ax3.text(c_i, r_i, f"{{mat3[r_i, c_i]:+.1f}}", ha="center", va="center", fontsize=8, fontweight="bold", color="#0f172a")
plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, label="Log-Prob Margin")
ax3.set_title("Nested Superlative Bounds (7 Pillars x 4 Lenses, Cond C CI)", fontweight="bold")

# Panel 4: Frozen-Backbone Snap-Back Curves
ax4 = fig.add_subplot(2, 2, 4)
st_l = [0, 1, 2, 5, 10, 15, 20, 30]
ax4.plot(st_l, [SNAPBACK["cond_b_weak_rollouts"][str(s)]["top1_agree"]*100 for s in st_l], marker="o", color="#f59e0b", label="Cond B Catch-All")
ax4.plot(st_l, [SNAPBACK["cond_c_frontier_normalized"][str(s)]["top1_agree"]*100 for s in st_l], marker="s", color="#0e9aa7", label="Cond C Catch-All")
ax4.plot(st_l, [ZERO_CTRL_CURVE[str(s)]["top1_agree"]*100 for s in st_l], marker="x", color="#ef4444", linestyle="--", label="Zero-MLP Control")
ax4.set_xlabel("Frozen-Backbone Finetuning Steps (L20-21)")
ax4.set_ylabel("Held-Out NumPy Top-1 (%)")
ax4.set_title(f"Causal Depth Snap-Back (Act-Proj CKA={{OVERLAP_SUMMARY['mean_act_proj_cka']:.2f}})", fontweight="bold")
ax4.set_ylim(-2, 100)
ax4.legend(fontsize=8)
ax4.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_ROOT / "stage4b_coder_summary.png", bbox_inches="tight")
plt.show()

FORECAST = TRACKER.forecast()
print(f"\\nTotal GPU time: {{FORECAST['cumulative_gpu_min']:.1f}} min | Speed: {{FORECAST['measured_sec_per_step_20L_C128']:.2f}} s/step")

FINAL_RESULTS = {{
    "milestone": "stage4b_coder_monolith_dual_mode_nested_superlatives",
    "model_name": MODEL_NAME,
    "gpu": gpu_name,
    "recipe": HOURGLASS_RECIPE,
    "base_eval": BASE_EVAL,
    "conditions": COND_EVALS,
    "nested_superlatives_value_per_token": value_per_token,
    "snapback": SNAPBACK,
    "zero_mlp_control_snapback": ZERO_CTRL_CURVE,
    "overlap_condB_vs_condC": OVERLAP_SUMMARY,
    "compute_telemetry": {{"phases": TRACKER.history, "forecast": FORECAST}},
}}

out_main = OUT_ROOT / "stage4b_coder_results.json"
out_local = Path("/content/stage4b_coder_results.json")
txt = json.dumps(FINAL_RESULTS, indent=2)
out_main.write_text(txt, encoding="utf-8")
out_local.write_text(txt, encoding="utf-8")
print(f"Saved results JSON to: {{out_local}}")

try:
    from google.colab import files
    files.download(str(out_local))
except Exception as e:
    print(f"Auto-download skipped ({{e}}); download {{out_local}} from Colab Files sidebar.")
'''

    code_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in monolith_code.strip("\n").split("\n")],
    }

    return {
        "cells": [md_header, code_cell],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    src = "".join(nb["cells"][1]["source"])
    ast.parse(src)
    print(f"AST OK: Single Monolith Code Cell ({len(src.splitlines())} lines)")
    OUT_NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {OUT_NB_PATH} ({OUT_NB_PATH.stat().st_size / 1024:.1f} KB, 2 cells total: 1 MD + 1 Code)")


if __name__ == "__main__":
    main()
