"""
Phase A check: find which Bank 1 generator version and settings reproduce the stored
SE_v10.csv (byte-identical to SE_v8.csv, written 24 Feb 2026 00:15, before the generator
was first committed under its current name at 01:43).

Historical generator copies are in revision/phase_a/hist/. Writes only to
revision/phase_a/out/sam_b1_match/.
"""

import importlib.util
import inspect
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "revision/phase_a/out/sam_b1_match"
OUT.mkdir(parents=True, exist_ok=True)
LIDAR = str(ROOT / "output/reclassified_final_v5.laz")
STORED = pd.read_csv(ROOT / "results/shadow_matrix_results_SE_pro/shadow_attenuation_matrix_conecasting_SE_v10.csv",
                     index_col=0).values

VERSIONS = {
    "34bdc08": ROOT / "revision/phase_a/hist/smsr_34bdc08.py",
    "7365d36": ROOT / "revision/phase_a/hist/smsr_7365d36.py",
    "current": ROOT / "shadow_matrix_simulation_re.py",
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(f"smsr_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


results = []
for name, path in VERSIONS.items():
    mod = load(name, path)
    params = inspect.signature(mod.create_shadow_matrix).parameters
    offsets = [-0.5, 0.5]
    skips = [3.0, 1.0] if "skip_dist" in params else [None]
    for off, skip in itertools.product(offsets, skips):
        kwargs = dict(lidar_file_path=LIDAR, voxel_size=2.0, output_dir=str(OUT),
                      output_fn=f"SE_{name}_off{off}_skip{skip}.csv")
        if "offset_from_roof" in params:
            kwargs["offset_from_roof"] = off
        elif off != offsets[0]:
            continue
        if skip is not None:
            kwargs["skip_dist"] = skip
        df = mod.create_shadow_matrix(**kwargs)
        diff = np.abs(df.values - STORED)
        results.append({"version": name, "offset_from_roof": off, "skip_dist": skip,
                        "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                        "n_diff_cells": int((diff > 1e-9).sum())})
        print(results[-1], flush=True)

(OUT / "match_report.json").write_text(json.dumps(results, indent=2))
