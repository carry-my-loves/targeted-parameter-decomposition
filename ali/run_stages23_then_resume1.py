"""Sequential CPU-safe pipeline runner:
  1. Train Stage 2 target model (ali/stage2_train.py) if missing
  2. Run Stage 2 planted-families sweep (ali/stage2_sweep.py, 36 runs) + refresh unified report
  3. Train Stage 3 completeness target model (ali/stage3_train.py) if missing
  4. Run Stage 3 completeness sweep (ali/stage3_sweep.py, 45 runs) + refresh unified report
  5. Resume Stage 1 sweep (ali/stage1_sweep.py, remaining runs to 72/72) + refresh unified report

Runs strictly ONE process at a time to respect laptop CPU/RAM limits.
"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
SPD_OUT_DIR = HERE / "spd_out"


def _run(script: str, env: dict[str, str]) -> None:
    print(f"\n==================== RUNNING {script} ====================", flush=True)
    proc = subprocess.run([sys.executable, script], cwd=str(ROOT), env=env)
    assert proc.returncode == 0, f"{script} failed with exit code {proc.returncode}"


def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["SPD_OUT_DIR"] = str(SPD_OUT_DIR)
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"

    if not (HERE / "models" / "stage2_families_seed0" / "resid_mlp.pth").exists():
        _run("ali/stage2_train.py", env)
    _run("ali/stage2_sweep.py", env)
    _run("ali/build_unified_report.py", env)

    if not (HERE / "models" / "completeness_seed0" / "completeness.pth").exists():
        _run("ali/stage3_train.py", env)
    _run("ali/stage3_sweep.py", env)
    _run("ali/build_unified_report.py", env)

    _run("ali/stage1_sweep.py", env)
    _run("ali/build_unified_report.py", env)
    print("\nALL STAGES (2 -> 3 -> 1) COMPLETE AND UNIFIED REPORT UPDATED.", flush=True)


if __name__ == "__main__":
    main()
