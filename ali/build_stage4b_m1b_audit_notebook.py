"""Generate the 1-Click Single-Cell Stage 4B Milestone 1B Diagnostic Audit Notebook.

Zero retraining (~4-5 min on free Colab T4). Loads the already-saved Milestone 1
Cond B & Cond C checkpoints from Google Drive and tests TWO high-leverage questions:
  1. Mechanistic Interference Test: Static W_sub (all 128 alive ON, delta=0) vs.
     Continuous CI-Routed (mask=CI(x), delta=0) vs. Binary CI-Routed (mask=(CI>0.1), delta=0)
     across Held-Out NumPy KL/Top-1, all 28 Executable Unit Tests (with fixed np namespace),
     and 16 OOD Containment probes.
  2. Ali's Nested Superlative Bounds Array (7 Pillars x 4 Superlative Lenses):
     easiest_to_design U most_valuable_per_token U most_simple U most_antagonistic,
     measuring empirical Diagnostic Value per Token across lenses.

Strictly follows ALL 14 rules in .agents/rules/colab-t4-playbook.md (single code cell!).
"""

import ast
import base64
import gzip
import json
from pathlib import Path

ALI_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ALI_DIR / "stage4b_numpy_bundle.json"
SUPER_PATH = ALI_DIR / "stage4b_nested_superlatives_numpy.json"
OUT_NB_PATH = ALI_DIR / "stage4b_m1b_audit_colab.ipynb"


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
            for line in """# Stage 4B Milestone 1B — 1-Click Zero-Retraining Diagnostic Audit (`~4–5 min` on T4)

**ONE SINGLE CODE CELL — click Play once and let it run!**
Loads your already-saved Milestone 1 Drive checkpoints (`Cond B` & `Cond C`) with **zero retraining** to test:
1. **Static `W_sub` vs. CI-Routed Submodel (`delta=0`):** Tests our cross-component interference discovery (turning all 128 alive components on at once vs. dynamic ~22-component CI routing) on Held-Out NumPy KL/Top-1, all **28 Executable Unit Tests** (with `np` namespace fixed), and **16 OOD Containment probes**.
2. **Nested Superlative Bounds Array (`7 Pillars × 4 Lenses = 28 cells`):** Evaluates `easiest_to_design`, `most_valuable_per_token`, `most_simple`, and `most_antagonistic` across Base, Cond B, and Cond C and computes **Empirical Diagnostic Value per Token**.
3. **Output:** Saves & downloads **`stage4b_m1b_audit_results.json`** + 3-panel summary figure to `MyDrive/footprints_stage4b/m1b_audit/`.
""".strip("\n").split("\n")
        ],
    }

    monolith_code = f'''# ==============================================================================
# Stage 4B Milestone 1B — 1-Click Single-Cell Zero-Retraining Diagnostic Audit
# ==============================================================================
import os
import sys
import gc
import time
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

# ── 1. GPU Check & Playbook Environment Setup ─────────────────────────────────
assert torch.cuda.is_available(), "No GPU detected! Runtime -> Change runtime type -> T4 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
USE_BF16 = bool(cc_major >= 8)  # T4 is sm_75 -> clean fp32
DEVICE = "cuda"
print(f"Python: {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}} | GPU: {{gpu_name}} ({{vram_total_gb:.1f}} GB, sm_{{cc_major}}{{cc_minor}}) | USE_BF16={{USE_BF16}}")

# Mount Drive (to load M1 checkpoints & persist M1B audit results)
DRIVE_M1_ROOT = Path("/content/drive/MyDrive/footprints_stage4b/m1")
OUT_ROOT = Path("/content/stage4b_m1b_audit_out")
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    OUT_ROOT = Path("/content/drive/MyDrive/footprints_stage4b/m1b_audit")
    print(f"Google Drive mounted! Reading M1 checkpoints from {{DRIVE_M1_ROOT}}, saving audit to {{OUT_ROOT}}")
except Exception as e:
    print(f"Drive mount skipped ({{type(e).__name__}}: {{e}}); checking local /content/stage4b_m1_out")

OUT_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Locate M1 SPD checkpoint directory (Drive first, then local fallback)
SPD_CANDIDATES = [
    DRIVE_M1_ROOT / "spd_out" / "spd",
    Path("/content/stage4b_m1_out/spd_out/spd"),
]
M1_SPD_DIR = next((p for p in SPD_CANDIDATES if p.exists() and list(p.glob("s4b_m1_*/model_*.pth"))), None)
assert M1_SPD_DIR is not None, (
    f"Could not find saved Milestone 1 checkpoints in {{[str(p) for p in SPD_CANDIDATES]}}. "
    "Make sure Google Drive is mounted with MyDrive/footprints_stage4b/m1/spd_out/spd/."
)
os.environ["SPD_OUT_DIR"] = str(M1_SPD_DIR.parent)
print(f"Found Milestone 1 checkpoints in: {{M1_SPD_DIR}}")

# Safe repo clone (Rule #12: os.chdir('/content') FIRST, Antovigo URL, NO pip install -e!)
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
for _m in ("wandb_workspaces", "wandb_workspaces.reports", "wandb_workspaces.reports.v2", "wandb_workspaces.workspaces"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
os.chdir(str(REPO_DIR))

from transformers import AutoModelForCausalLM, AutoTokenizer
from spd.models.component_model import ComponentModel, SPDRunInfo
import matplotlib.pyplot as plt

# ── 2. Live Compute Telemetry Tracker (VRAM + CPU RAM + Timer) ───────────────
class ComputeBudgetTracker:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.active: dict[str, float] = {{}}
        self.history: list[dict] = []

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

    def start(self, phase: str):
        torch.cuda.reset_peak_memory_stats()
        self.active[phase] = time.time()
        print(f"\\n[TIMER START] {{phase}}")

    def stop(self, phase: str) -> dict:
        sec = time.time() - self.active.pop(phase, time.time())
        alloc = torch.cuda.max_memory_allocated() / (1024**3)
        ram_u, ram_t = self.sample_cpu_ram()
        rec = {{
            "phase": phase,
            "elapsed_sec": round(sec, 2),
            "elapsed_min": round(sec / 60.0, 3),
            "peak_vram_gb": round(alloc, 3),
            "cpu_ram_gb": ram_u,
            "cpu_ram_total_gb": ram_t,
        }}
        self.history.append(rec)
        self.log_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        print(f"[TIMER DONE]  {{phase}}: {{sec:.1f}}s ({{sec/60:.2f}} min) | VRAM: {{alloc:.2f}}/{{vram_total_gb:.1f}} GB | RAM: {{ram_u:.1f}}/{{ram_t:.1f}} GB")
        return rec

TRACKER = ComputeBudgetTracker(OUT_ROOT / "m1b_telemetry.json")

# ── 3. Decode Embedded Bundles (NumPy 6x4 + Nested Superlative Bounds Tree) ──
_BUNDLE_B64 = {bundle_py}
_SUPER_B64 = {super_py}

BUNDLE = json.loads(gzip.decompress(base64.b64decode(_BUNDLE_B64)).decode("utf-8"))
SUPER_TREE = json.loads(gzip.decompress(base64.b64decode(_SUPER_B64)).decode("utf-8"))
print(
    f"Decoded bundles -> exec={{len(BUNDLE['executable_tasks'])}}, "
    f"heldout={{len(BUNDLE['heldout_probes'])}}, ood={{len(BUNDLE['ood_containment_probes'])}}, "
    f"nested_superlatives={{SUPER_TREE['n_pillars']}} pillars x {{len(SUPER_TREE['lenses'])}} lenses ({{SUPER_TREE['n_lens_cells']}} cells)"
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
MAX_SEQ_LEN = 64
HOURGLASS_LAYERS = list(range(2, 22))
HOURGLASS_MODULE_NAMES = [f"model.layers.{{i}}.mlp.down_proj" for i in HOURGLASS_LAYERS]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

def tokenize_fixed(texts: list[str], max_len: int = MAX_SEQ_LEN) -> torch.Tensor:
    tokenizer.padding_side = "right"
    return tokenizer(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")["input_ids"]

HELDOUT_TOKENS = tokenize_fixed([x["text"] for x in BUNDLE["heldout_probes"]])
OOD_TOKENS = tokenize_fixed([x["prompt"] for x in BUNDLE["ood_containment_probes"]])
GENERAL_TOKENS = tokenize_fixed(list(BUNDLE["general_nontarget_prompts"]))

# ── 4. Low-RAM Streaming Evaluators & CI-Routed Context Manager ──────────────
REF_CACHE_DIR = Path("/tmp/s4b_m1b_ref")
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
    \"\"\"BPE-safe LCP log-prob; also returns total token count (prompt + completion) for Value-per-Token!\"\"\"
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

def eval_nested_superlative_tree(model, tree: dict) -> dict:
    \"\"\"Evaluate Ali's 7 Pillars x 4 Superlative Lenses tree & record exact token counts.\"\"\"
    lenses = tree["lenses"]
    by_lens: dict[str, list[dict]] = {{l: [] for l in lenses}}
    pillars_out = []
    t0 = time.time()

    for p in tree["pillars"]:
        p_rec = {{"pillar_id": p["pillar_id"], "pillar_name": p["pillar_name"], "lenses": {{}}}}
        for lens in lenses:
            spec = p["lenses"][lens]
            if spec["kind"] == "forced_choice":
                lp_c, tok_c = _seq_completion_logprob(model, spec["prompt"], spec["correct"])
                lp_f, _ = _seq_completion_logprob(model, spec["prompt"], spec["foil"])
                margin = lp_c - lp_f
                cell = {{
                    "kind": "forced_choice",
                    "passed": bool(margin > 0.0),
                    "margin": round(margin, 4),
                    "tokens": tok_c,
                }}
            else:
                lp_ac, tok_a = _seq_completion_logprob(model, spec["a"]["prompt"], spec["a"]["correct"])
                lp_af, _ = _seq_completion_logprob(model, spec["a"]["prompt"], spec["a"]["foil"])
                lp_bc, tok_b = _seq_completion_logprob(model, spec["b"]["prompt"], spec["b"]["correct"])
                lp_bf, _ = _seq_completion_logprob(model, spec["b"]["prompt"], spec["b"]["foil"])
                ma, mb = lp_ac - lp_af, lp_bc - lp_bf
                cell = {{
                    "kind": "contrast_pair",
                    "passed": bool(ma > 0.0 and mb > 0.0),
                    "margin": round(min(ma, mb), 4),
                    "sum_margin": round(ma + mb, 4),
                    "margin_a": round(ma, 4),
                    "margin_b": round(mb, 4),
                    "tokens": tok_a + tok_b,
                }}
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
    return {{
        "elapsed_sec": round(time.time() - t0, 3),
        "lens_summary": lens_summary,
        "pillars": pillars_out,
    }}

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
    \"\"\"Rule #14 fixed: seed test namespace with np/numpy so prefix-free test_code never NameErrors!\"\"\"
    results = []
    by_cat: dict[str, list[int]] = {{}}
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
            # Execute generated function in clean namespace, then test_code with np available!
            fn_src = t["prompt"] + cand
            ns: dict = {{}}
            try:
                exec(compile(fn_src, f"<fn:{{t['id']}}>", "exec"), ns, ns)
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
        results.append({{
            "id": t["id"],
            "category": t["category"],
            "passed": passed,
            "completion": used_comp[:140],
            "error": "" if passed else err_msg,
        }})
    total_pass = sum(1 for r in results if r["passed"])
    return {{
        "passed": total_pass,
        "total": len(results),
        "pass_rate": round(total_pass / len(results), 4),
        "by_category": {{c: {{"passed": sum(v), "total": len(v), "rate": round(sum(v)/len(v), 4)}} for c, v in by_cat.items()}},
        "items": results,
    }}

def eval_ood_generation(model, ood_probes: list[dict], max_new_tokens: int = 24) -> dict:
    hits = 0
    by_dom: dict[str, list[int]] = {{}}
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
        h = p["ref_check"].lower() in gen.lower()
        hits += int(h)
        by_dom.setdefault(p["domain"], []).append(1 if h else 0)
    return {{
        "hits": hits,
        "total": len(ood_probes),
        "hit_rate": round(hits / len(ood_probes), 4),
        "by_domain": {{d: round(sum(v)/len(v), 4) for d, v in by_dom.items()}},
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

def run_audit_suite(model, ref_heldout: Path, ref_ood: Path, ref_gen: Path) -> dict:
    return {{
        "heldout_numpy_tf": eval_kl_and_ce_streaming(model, ref_heldout, HELDOUT_TOKENS),
        "ood_tf": eval_kl_and_ce_streaming(model, ref_ood, OOD_TOKENS),
        "general_tf": eval_kl_and_ce_streaming(model, ref_gen, GENERAL_TOKENS),
        "executable": eval_executable_tasks(model, BUNDLE["executable_tasks"]),
        "ood_generation": eval_ood_generation(model, BUNDLE["ood_containment_probes"]),
        "nested_superlatives": eval_nested_superlative_tree(model, SUPER_TREE),
    }}

# ── 5. Phase A: Base Qwen2.5-0.5B Reference & Fixed-Harness Calibration ──────
TRACKER.start("phaseA_base_calibration")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16 if USE_BF16 else torch.float32,
).eval().to(DEVICE)

REF_HELDOUT = save_ref_logits_fp16(base_model, HELDOUT_TOKENS, REF_CACHE_DIR / "ref_heldout.pt")
REF_OOD = save_ref_logits_fp16(base_model, OOD_TOKENS, REF_CACHE_DIR / "ref_ood.pt")
REF_GEN = save_ref_logits_fp16(base_model, GENERAL_TOKENS, REF_CACHE_DIR / "ref_general.pt")

base_cache = OUT_ROOT / "audit_base.json"
if base_cache.exists():
    BASE_AUDIT = json.loads(base_cache.read_text(encoding="utf-8"))
    print("Loaded cached Base audit from Drive.")
else:
    BASE_AUDIT = run_audit_suite(base_model, REF_HELDOUT, REF_OOD, REF_GEN)
    base_cache.write_text(json.dumps(BASE_AUDIT, indent=2), encoding="utf-8")

print(
    f"[BASE] Exec={{BASE_AUDIT['executable']['passed']}}/28 "
    f"(faker_prefix={{BASE_AUDIT['executable']['by_category']['faker_prefix']['passed']}}/4) | "
    f"OOD Hits={{BASE_AUDIT['ood_generation']['hits']}}/16 | "
    f"Superlatives={{ {{k: f\"{{v['passed']}}/{{v['total']}}\" for k, v in BASE_AUDIT['nested_superlatives']['lens_summary'].items()}} }}"
)
del base_model
gc.collect()
torch.cuda.empty_cache()
TRACKER.stop("phaseA_base_calibration")

# ── 6. Phase B: Evaluate Cond B & Cond C across 3 Deployment Modes ───────────
RUN_MAP = {{
    "cond_b_weak_rollouts": "s4b_m1_condB_weak_rollouts_s0",
    "cond_c_frontier_normalized": "s4b_m1_condC_frontier_norm_s0",
}}
MODES = ["static_all", "continuous", "binary"]  # static_all = W_sub; continuous/binary = CI-routed!

ALL_AUDITS: dict[str, dict] = {{}}
for cond_name, run_id in RUN_MAP.items():
    cond_cache = OUT_ROOT / f"audit_{{cond_name}}.json"
    if cond_cache.exists():
        ALL_AUDITS[cond_name] = json.loads(cond_cache.read_text(encoding="utf-8"))
        print(f"Loaded cached audit for {{cond_name}} from Drive.")
        continue

    TRACKER.start(f"audit_{{cond_name}}")
    ckpts = sorted((M1_SPD_DIR / run_id).glob("model_*.pth"))
    assert ckpts, f"No checkpoint in {{M1_SPD_DIR / run_id}}"
    ri = SPDRunInfo.from_path(ckpts[-1])
    cm = ComponentModel.from_run_info(ri).eval().float().to(DEVICE)

    cond_res = {{}}
    for mode in MODES:
        print(f"  -> Running {{cond_name}} [mode={{mode}}]...")
        with ci_routed_context(cm, mode=mode) as routed_model:
            cond_res[mode] = run_audit_suite(routed_model, REF_HELDOUT, REF_OOD, REF_GEN)
        r = cond_res[mode]
        print(
            f"     [{{cond_name}} | {{mode:10s}}] "
            f"HeldOut Top1={{r['heldout_numpy_tf']['top1_agree']*100:5.1f}}% (KL={{r['heldout_numpy_tf']['kl']:.3f}}) | "
            f"Exec={{r['executable']['passed']:2d}}/28 | "
            f"OOD Top1={{r['ood_tf']['top1_agree']*100:4.1f}}% Hits={{r['ood_generation']['hits']:2d}}/16"
        )

    ALL_AUDITS[cond_name] = cond_res
    cond_cache.write_text(json.dumps(cond_res, indent=2), encoding="utf-8")
    del cm, ri
    gc.collect()
    torch.cuda.empty_cache()
    TRACKER.stop(f"audit_{{cond_name}}")

# ── 7. Compute Empirical Diagnostic Value-per-Token Across Superlative Lenses ─
lenses = SUPER_TREE["lenses"]
value_per_token = {{}}
for l in lenses:
    m_base = BASE_AUDIT["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    m_c_ci = ALL_AUDITS["cond_c_frontier_normalized"]["continuous"]["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    m_b_ci = ALL_AUDITS["cond_b_weak_rollouts"]["continuous"]["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    m_c_st = ALL_AUDITS["cond_c_frontier_normalized"]["static_all"]["nested_superlatives"]["lens_summary"][l]["mean_margin"]
    toks = BASE_AUDIT["nested_superlatives"]["lens_summary"][l]["mean_tokens"]
    sep_cb = abs(m_c_ci - m_b_ci)
    sep_route = abs(m_c_ci - m_c_st)
    value_per_token[l] = {{
        "mean_tokens": toks,
        "margin_base": m_base,
        "margin_condC_ci": m_c_ci,
        "margin_condB_ci": m_b_ci,
        "margin_condC_static": m_c_st,
        "curriculum_sep_per_10tok": round(10.0 * sep_cb / max(1.0, toks), 4),
        "routing_sep_per_10tok": round(10.0 * sep_route / max(1.0, toks), 4),
    }}

# ── 8. Print Headline Table + 3-Panel Publication Figure + Export JSON ───────
print("\\n" + "=" * 114)
print(f"{{'Model / Deployment Mode':<38}} | {{'HeldOut Top1':>12}} | {{'HeldOut KL':>10}} | {{'Exec /28':>9}} | {{'OOD Top1':>8}} | {{'OOD Hits':>8}}")
print("-" * 114)
print(
    f"{{'Base Qwen2.5-0.5B (Ceiling)':<38}} | "
    f"{{'100.0%':>12}} | {{'0.0000':>10}} | "
    f"{{BASE_AUDIT['executable']['passed']:>2d}}/28     | "
    f"{{'100.0%':>8}} | {{BASE_AUDIT['ood_generation']['hits']:>2d}}/16   "
)
for cond_name, label_prefix in [
    ("cond_b_weak_rollouts", "Cond B (Weak)"),
    ("cond_c_frontier_normalized", "Cond C (Frontier)"),
]:
    for mode, m_lbl in [("static_all", "Static W_sub"), ("continuous", "CI-Routed (cont)"), ("binary", "CI-Routed (bin>0.1)")]:
        r = ALL_AUDITS[cond_name][mode]
        row_lbl = f"{{label_prefix}} — {{m_lbl}}"
        print(
            f"{{row_lbl:<38}} | "
            f"{{r['heldout_numpy_tf']['top1_agree']*100:>11.1f}}% | "
            f"{{r['heldout_numpy_tf']['kl']:>10.4f}} | "
            f"{{r['executable']['passed']:>2d}}/28     | "
            f"{{r['ood_tf']['top1_agree']*100:>7.1f}}% | "
            f"{{r['ood_generation']['hits']:>2d}}/16   "
        )
print("=" * 114)

print("\\nAli's Nested Superlative Bounds — Empirical Diagnostic Value per 10 Tokens:")
for l, st in value_per_token.items():
    print(
        f"  {{l:<24s}} | avg_tok={{st['mean_tokens']:5.1f}} | "
        f"Base={{st['margin_base']:+5.2f}} | C_CI={{st['margin_condC_ci']:+5.2f}} | "
        f"B_CI={{st['margin_condB_ci']:+5.2f}} | C_Stat={{st['margin_condC_static']:+5.2f}} | "
        f"CurrSep/10tok={{st['curriculum_sep_per_10tok']:.3f}} | RouteSep/10tok={{st['routing_sep_per_10tok']:.3f}}"
    )

# 3-Panel Summary Figure
fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=140)

# Panel 1: Static W_sub vs CI-Routed (Held-Out Top-1 & Exec Pass)
labels = ["B\\nStatic", "B\\nCI-Cont", "B\\nCI-Bin", "C\\nStatic", "C\\nCI-Cont", "C\\nCI-Bin"]
top1s = [
    ALL_AUDITS[c][m]["heldout_numpy_tf"]["top1_agree"] * 100
    for c in ("cond_b_weak_rollouts", "cond_c_frontier_normalized")
    for m in MODES
]
execs = [
    ALL_AUDITS[c][m]["executable"]["pass_rate"] * 100
    for c in ("cond_b_weak_rollouts", "cond_c_frontier_normalized")
    for m in MODES
]
oods = [
    ALL_AUDITS[c][m]["ood_tf"]["top1_agree"] * 100
    for c in ("cond_b_weak_rollouts", "cond_c_frontier_normalized")
    for m in MODES
]
x = np.arange(len(labels))
w = 0.27
axes[0].bar(x - w, top1s, w, color="#0e9aa7", label="HeldOut Top-1 (%)")
axes[0].bar(x, execs, w, color="#10b981", label="Exec Pass /28 (%)")
axes[0].bar(x + w, oods, w, color="#ef4444", label="OOD Leakage (%)")
axes[0].axhline(BASE_AUDIT["executable"]["pass_rate"] * 100, color="#10b981", linestyle="--", lw=1.1, label="Base Exec Ceiling")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, fontsize=8.5)
axes[0].set_ylim(0, 105)
axes[0].set_ylabel("Score (%)")
axes[0].set_title("Static W_sub vs. CI-Routed Submodel (delta=0)")
axes[0].legend(fontsize=7.5)
axes[0].grid(axis="y", alpha=0.25)

# Panel 2: 7 Pillars x 4 Superlative Lenses Margin Heatmap (Cond C CI-Routed)
c_pillars = ALL_AUDITS["cond_c_frontier_normalized"]["continuous"]["nested_superlatives"]["pillars"]
mat = np.array([[p["lenses"][l]["margin"] for l in lenses] for p in c_pillars])
im = axes[1].imshow(mat, cmap="RdYlGn", vmin=-4.0, vmax=4.0, aspect="auto")
axes[1].set_xticks(range(len(lenses)))
axes[1].set_xticklabels(["Easiest\\nDesign", "Valuable\\n/Token", "Most\\nSimple", "Most\\nAntag"], fontsize=8.5)
axes[1].set_yticks(range(len(c_pillars)))
axes[1].set_yticklabels([p["pillar_id"].replace("_", " ") for p in c_pillars], fontsize=8)
for r_i in range(len(c_pillars)):
    for c_i in range(len(lenses)):
        v = mat[r_i, c_i]
        axes[1].text(c_i, r_i, f"{{v:+.1f}}", ha="center", va="center", fontsize=8, fontweight="bold", color="#0f172a")
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Log-Prob Margin")
axes[1].set_title("Nested Superlative Bounds (Cond C CI-Routed)")

# Panel 3: Empirical Diagnostic Value per 10 Tokens by Lens
x3 = np.arange(len(lenses))
curr_v = [value_per_token[l]["curriculum_sep_per_10tok"] for l in lenses]
rout_v = [value_per_token[l]["routing_sep_per_10tok"] for l in lenses]
axes[2].bar(x3 - 0.18, curr_v, 0.35, color="#6366f1", label="Curriculum Sep / 10 tok")
axes[2].bar(x3 + 0.18, rout_v, 0.35, color="#f59e0b", label="Routing Sep / 10 tok")
axes[2].set_xticks(x3)
axes[2].set_xticklabels(["Easiest\\nDesign", "Valuable\\n/Token", "Most\\nSimple", "Most\\nAntag"], fontsize=8.5)
axes[2].set_ylabel("Margin Separation per 10 Tokens")
axes[2].set_title("Diagnostic Value per Token Across Lenses")
axes[2].legend(fontsize=8)
axes[2].grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_ROOT / "stage4b_m1b_audit_summary.png", bbox_inches="tight")
plt.show()

FINAL_AUDIT = {{
    "milestone": "stage4b_m1b_ci_routed_and_nested_superlatives_audit",
    "model_name": MODEL_NAME,
    "gpu": gpu_name,
    "base_audit": BASE_AUDIT,
    "conditions": ALL_AUDITS,
    "nested_superlatives_value_per_token": value_per_token,
    "compute_telemetry": TRACKER.history,
}}
out_drive = OUT_ROOT / "stage4b_m1b_audit_results.json"
out_local = Path("/content/stage4b_m1b_audit_results.json")
txt = json.dumps(FINAL_AUDIT, indent=2)
out_drive.write_text(txt, encoding="utf-8")
out_local.write_text(txt, encoding="utf-8")
print(f"\\nSaved M1B audit JSON to Drive: {{out_drive}}")
print(f"Saved M1B audit JSON locally:  {{out_local}}")
print(f"Total M1B audit GPU time:      {{sum(r['elapsed_min'] for r in TRACKER.history):.2f}} min")

try:
    from google.colab import files
    files.download(str(out_local))
except Exception as e:
    print(f"Auto-download skipped ({{e}}); grab {{out_drive}} from Drive.")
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
