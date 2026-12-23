"""
Phase A check: regenerate the three published shadow attenuation matrices with the
current generator code and compare them with the stored CSVs used in the paper.

Writes only to revision/phase_a/out/sam/. Run from the VoxSolaris2 root:
    python revision/phase_a/regen_sams.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shadow_matrix_simulation_re import create_shadow_matrix  # noqa: E402
from shadow_matrix_simulation_b2 import create_shadow_matrices  # noqa: E402

LIDAR = ROOT / "output/reclassified_final_v5.laz"
OUT = ROOT / "revision/phase_a/out/sam"
OUT.mkdir(parents=True, exist_ok=True)

STORED = {
    "B1": ROOT / "results/shadow_matrix_results_SE_pro/shadow_attenuation_matrix_conecasting_SE_v10.csv",
    "B2N": ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_north_v3.csv",
    "B2S": ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_south_v3.csv",
}
REGEN = {
    "B1": OUT / "SE_regen.csv",
    "B2N": OUT / "shadow_attenuation_matrix_conecasting_W_north_regen.csv",
    "B2S": OUT / "shadow_attenuation_matrix_conecasting_W_south_regen.csv",
}

timings = {}

# Bank 1: settings from main_analysis_b1_f.ipynb cell 12 and the script entry point
t0 = time.time()
create_shadow_matrix(
    lidar_file_path=str(LIDAR), voxel_size=2.0,
    output_dir=str(OUT), output_fn=REGEN["B1"].name,
    offset_from_roof=-0.5, skip_dist=3.0,
)
timings["B1_s"] = time.time() - t0

# Bank 2: settings from main_analysis_b2_f.ipynb cell 7 (executed, not commented)
t0 = time.time()
create_shadow_matrices(
    lidar_file_path=str(LIDAR), voxel_size=2.0,
    output_dir=str(OUT), skip_dist=1.0, offset_from_roof=-1.5,
    file_name_suffix="regen",
)
timings["B2_s"] = time.time() - t0

report = {"timings": timings, "compare": {}}
for key in STORED:
    a = pd.read_csv(STORED[key], index_col=0).values
    b = pd.read_csv(REGEN[key], index_col=0).values
    diff = np.abs(a - b)
    report["compare"][key] = {
        "shape_stored": list(a.shape),
        "shape_regen": list(b.shape),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "n_cells_diff_gt_1e-6": int((diff > 1e-6).sum()),
    }

(OUT / "regen_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
