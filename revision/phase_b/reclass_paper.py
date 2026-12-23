"""
Sec 3.2 of the submitted paper, implemented as written. In the 200 x 200 m analysis area of
Sec 2.2, a high-vegetation point (class 5) becomes a building point (class 6) when the
planarity of its 20 nearest neighbours, P = (l2 - l3) / l1, exceeds the threshold and its
height above ground exceeds 3.0 m. Nothing else: no cluster filter, no region growing.

The neighbourhood is taken among the class 5 points and the covariance uses ddof = 1, as in
the earlier notebook the Sec 3.2 text was written from (RdTest/reclassify_LiDAR_v2.ipynb).
HAG is the as-run definition (IDW from the 4 nearest ground points, preprocessing_v3).

Input: output/filtered.laz (NLS classes 2-5). Outputs: out/lidar/reclassified_paper_P{thr}.laz
and out/lidar/reclass_paper_summary.json (counts against the as-run reclassification).
"""

import json
import sys
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import preprocessing_v3 as pp  # noqa: E402

OUT = HERE / "out/lidar"
OUT.mkdir(parents=True, exist_ok=True)

# 200 x 200 m analysis area (the crop of the earlier notebook: centre 532886, 6983516)
BOX = (532786.0, 532986.0, 6983416.0, 6983616.0)
K_NEIGHBOURS = 20
MIN_HAG = 3.0
THRESHOLDS = (0.5, 0.6, 0.7, 0.8)
WRITE = (0.6, 0.7, 0.8)


def crop(las):
    x, y = np.asarray(las.x), np.asarray(las.y)
    keep = (x >= BOX[0]) & (x <= BOX[1]) & (y >= BOX[2]) & (y <= BOX[3])
    out = laspy.LasData(las.header)
    out.points = las.points[keep]
    return out


def planarity(xyz, k=K_NEIGHBOURS):
    _, idx = cKDTree(xyz).query(xyz, k=k)
    nb = xyz[idx]                                  # (n, k, 3)
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / (k - 1)
    ev = np.linalg.eigvalsh(cov)                   # ascending: l3, l2, l1
    l3, l2, l1 = ev[:, 0], ev[:, 1], ev[:, 2]
    return np.where(l1 > 0, (l2 - l3) / np.where(l1 > 0, l1, 1.0), 0.0)


def columns(xy, size=2.0):
    """Distinct 2 m columns on the as-run voxel lattice (origin = as-run scene minimum)."""
    ij = np.floor((xy - np.array([532735.01, 6983160.0])) / size).astype(np.int64)
    return {tuple(r) for r in ij}


def main():
    las = crop(laspy.read(ROOT / "output/filtered.laz"))
    cls = np.asarray(las.classification).copy()
    xyz = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)
    hag = pp._compute_hag(las, k=4)
    cand = np.where(cls == 5)[0]
    p = planarity(xyz[cand])

    ref = crop(laspy.read(ROOT / "output/reclassified_final_v5.laz"))
    assert len(ref.points) == len(las.points)
    ref_b = np.asarray(ref.classification) == 6
    ref_cols = columns(xyz[ref_b, :2])

    summary = {"box": BOX, "n_points": int(len(cls)), "n_class5": int(len(cand)),
               "as_run_building_points": int(ref_b.sum()), "as_run_building_columns_2m": len(ref_cols), "thresholds": {}}
    for thr in THRESHOLDS:
        sel = cand[(p > thr) & (hag[cand] > MIN_HAG)]
        new_b = np.zeros(len(cls), bool)
        new_b[sel] = True
        cols = columns(xyz[new_b, :2])
        summary["thresholds"][f"{thr:.1f}"] = {
            "building_points": int(new_b.sum()),
            "share_of_class5": round(float(new_b.sum() / len(cand)), 4),
            "also_as_run_building": int((new_b & ref_b).sum()),
            "as_run_building_recovered_share": round(float((new_b & ref_b).sum() / ref_b.sum()), 4),
            "building_columns_2m": len(cols),
            "columns_outside_as_run_buildings": len(cols - ref_cols),
        }
        if thr in WRITE:
            c = cls.copy()
            c[sel] = 6
            las.classification = c
            las.write(OUT / f"reclassified_paper_P{thr:.2f}.laz")
            las.classification = cls
    (OUT / "reclass_paper_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
