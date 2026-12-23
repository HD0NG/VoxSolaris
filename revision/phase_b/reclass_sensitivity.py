"""
R1.9a: reclassified LiDAR with the building seed-score threshold at 0.60 and 0.80
(as run: 0.70). All other settings as in preprocessing_v3.py __main__ (commit 5d8d329).
Input is the existing output/filtered.laz; outputs go to revision/phase_b/out/lidar/.
"""

import json
import sys
from pathlib import Path

import laspy
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import preprocessing_v3 as pp  # noqa: E402

OUT = HERE / "out/lidar"
OUT.mkdir(parents=True, exist_ok=True)

target_x, target_y = 532885, 6983510
AS_RUN = dict(
    bounds={"min_x": target_x - 150, "max_x": target_x + 350, "min_y": target_y - 350, "max_y": target_y + 150},
    skip_sor=True, sor_nb_neighbors=20, sor_std_ratio=3.0, hag_k_neighbors=4,
    reclass_scales=[10, 20, 40], reclass_min_hag=2.0, reclass_max_hag=50.0,
    reclass_score_threshold=0.70, reclass_normal_std_threshold=0.25,
    rg_search_radius=2.0, rg_z_tolerance=3.0, rg_min_score=0.50, rg_normal_agreement=0.90,
    cluster_eps=2.0, cluster_min_size=250, use_hdbscan=True,
)

summary = {}
for thr in (0.60, 0.80):
    out = OUT / f"reclassified_seed{thr:.2f}.laz"
    if not out.exists():
        cfg = pp.PipelineConfig(**{**AS_RUN, "reclass_score_threshold": thr})
        pp.reclassify_buildings(str(ROOT / "output/filtered.laz"), str(out), cfg=cfg)
    c = np.asarray(laspy.read(out).classification)
    summary[f"{thr:.2f}"] = {"file": str(out), "building_points": int((c == 6).sum())}
c = np.asarray(laspy.read(ROOT / "output/reclassified_final_v5.laz").classification)
summary["0.70 (as run)"] = {"building_points": int((c == 6).sum())}
(OUT / "reclass_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
