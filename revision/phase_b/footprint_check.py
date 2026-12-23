"""
R1.9b: accuracy of the building reclassification against building footprints.

Usage: python footprint_check.py [osm|nls]   (default osm)

References, each downloaded for the 500 x 500 m ALS tile plus 50 m and reused if present:
  osm  OpenStreetMap ways and relations tagged building=*, from the Overpass API, saved to
       out/lidar/osm_buildings.json (data (c) OpenStreetMap contributors, ODbL).
  nls  National Land Survey of Finland, Topographic Database, collection rakennus of the OGC API
       Features service, saved to out/lidar/nls_buildings.json (CC BY 4.0). Needs the API key in
       the environment variable NLS_API_KEY; it is sent by HTTP Basic authentication and never
       written to a file.
Footprints of at least 20 m2 (the minimum of the cluster filter of preprocessing_v3) with their
centroid in the evaluated area are the reference objects.
Detected objects: the building returns (class 6) clustered as in preprocessing_v3 (HDBSCAN on x, y, z,
minimum cluster size 250, minimum samples 10; DBSCAN with eps 2 m if hdbscan is not installed).
Objects are only formed for the reclassification used; the single planarity rule has no
clustering step, so for it only the point metrics and the footprint detection are reported.

Metrics, with footprints buffered by 1 m for roof overhangs and registration:
  object completeness  share of reference footprints with >= 10 building returns inside
  object correctness   share of detected clusters with >= 50% of their returns inside a footprint
  point correctness    share of building returns inside a footprint
  point completeness   share of returns inside an (unbuffered) footprint and >= 2 m above ground
                       that are labelled building
Evaluated for the reclassification used (500 m tile and 200 m model area) and, in the 200 m
area, for the single planarity rule (out/lidar/reclassified_paper_P*.laz).
Writes out/lidar/<ref>_footprint_check.json. For osm, also out/lidar/reclassified_unmapped_reverted.laz,
the classification used with the returns of the building objects of the model area without an OSM
footprint given back their class before the reclassification (run S_unmapped_reverted of run_paper.py).
"""

import base64
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import laspy
import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN

try:
    from hdbscan import HDBSCAN
except ImportError:                                 # as in preprocessing_v3
    HDBSCAN = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import preprocessing_v3 as pp  # noqa: E402

OUT = HERE / "out/lidar"
TILE = (532735.0, 533235.0, 6983160.0, 6983660.0)
BOX200 = (532786.0, 532986.0, 6983416.0, 6983616.0)
ANCHOR = (532882.5, 6983507.0)                     # Bank 1 anchor: the house with the arrays
MIN_AREA, BUF, MIN_RET, MIN_SHARE, MIN_HAG = 20.0, 1.0, 10, 0.5, 2.0
NLS_API = "https://avoin-paikkatieto.maanmittauslaitos.fi/maastotiedot/features/v1/collections/rakennus/items"
EPSG3067 = "http://www.opengis.net/def/crs/EPSG/0/3067"


def download_osm(path):
    to_wgs = Transformer.from_crs("EPSG:3067", "EPSG:4326", always_xy=True)
    lon0, lat0 = to_wgs.transform(TILE[0] - 50, TILE[2] - 50)
    lon1, lat1 = to_wgs.transform(TILE[1] + 50, TILE[3] + 50)
    bb = f"{lat0:.6f},{lon0:.6f},{lat1:.6f},{lon1:.6f}"
    q = f'[out:json][timeout:90];(way["building"]({bb});relation["building"]({bb}););out geom;'
    req = urllib.request.Request("https://overpass-api.de/api/interpreter",
                                 data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "VoxSolaris-revision-footprint-check/1.0"})
    path.write_bytes(urllib.request.urlopen(req, timeout=120).read())


def download_nls(path):
    key = os.environ.get("NLS_API_KEY")
    if not key:
        sys.exit("set NLS_API_KEY (the National Land Survey open-data API key) to download the NLS footprints")
    q = urllib.parse.urlencode({"bbox": f"{TILE[0] - 50:.0f},{TILE[2] - 50:.0f},{TILE[1] + 50:.0f},{TILE[3] + 50:.0f}",
                                "bbox-crs": EPSG3067, "crs": EPSG3067, "limit": 1000, "f": "json"})
    req = urllib.request.Request(f"{NLS_API}?{q}", headers={
        "Authorization": "Basic " + base64.b64encode(f"{key}:".encode()).decode(),
        "User-Agent": "VoxSolaris-revision-footprint-check/1.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=120).read())
    assert len(data["features"]) < 1000, "more than one page of buildings"
    data.pop("links", None)                        # request URLs only
    path.write_text(json.dumps(data))


def footprints_nls(gj):
    polys = [shapely.geometry.shape(f["geometry"]) for f in gj["features"] if f.get("geometry")]
    return [p for p in polys if p.is_valid and not p.is_empty and p.area > 0]


def footprints_osm(osm):
    to_tm = Transformer.from_crs("EPSG:4326", "EPSG:3067", always_xy=True)
    ring = lambda g: Polygon([to_tm.transform(p["lon"], p["lat"]) for p in g]) if len(g) >= 4 else None
    polys = []
    for e in osm["elements"]:
        if e["type"] == "way" and "geometry" in e:
            p = ring(e["geometry"])
        elif e["type"] == "relation":
            outer = [ring(m["geometry"]) for m in e.get("members", []) if m.get("role") == "outer" and "geometry" in m]
            inner = [ring(m["geometry"]) for m in e.get("members", []) if m.get("role") == "inner" and "geometry" in m]
            outer = [o for o in outer if o is not None and o.is_valid]
            if not outer:
                continue
            p = unary_union(outer).difference(unary_union([i for i in inner if i is not None and i.is_valid]))
        else:
            continue
        if p is not None and p.is_valid and not p.is_empty:
            polys.append(p)
    return polys


def evaluate(xyz, cls, hag, polys, area, objects=True):
    x0, x1, y0, y1 = area
    inside = (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
    xyz, cls, hag = xyz[inside], cls[inside], hag[inside]
    ref = [p for p in polys if p.area >= MIN_AREA and box(x0, y0, x1, y1).contains(p.centroid)]
    union_b = unary_union([p.buffer(BUF) for p in polys]) if polys else Polygon()
    union_0 = unary_union(polys) if polys else Polygon()
    b = cls == 6
    bx, by = xyz[b, 0], xyz[b, 1]
    in_fp = shapely.contains_xy(union_b, bx, by)
    if objects and b.any():
        algo = HDBSCAN(min_cluster_size=250, min_samples=10) if HDBSCAN else DBSCAN(eps=2.0, min_samples=10)
        labels = algo.fit_predict(xyz[b])
    else:
        labels = np.full(int(b.sum()), -1)
    clusters = [k for k in sorted(set(labels.tolist())) if k >= 0]
    cl_ok = [float(in_fp[labels == k].mean()) >= MIN_SHARE for k in clusters]
    detail = [{"returns": int((labels == k).sum()), "share_in_footprints": round(float(in_fp[labels == k].mean()), 2)}
              for k in clusters]
    found = [int(shapely.contains_xy(p.buffer(BUF), bx, by).sum()) >= MIN_RET for p in ref]
    roof = shapely.contains_xy(union_0, xyz[:, 0], xyz[:, 1]) & (hag >= MIN_HAG)
    house = [p for p in polys if p.buffer(BUF).contains(shapely.geometry.Point(ANCHOR))]
    res = {
        "reference_footprints": len(ref),
        "reference_footprints_detected": int(sum(found)),
        "object_completeness": round(float(np.mean(found)), 3) if ref else None,
        "building_returns": int(b.sum()),
        "clusters": len(clusters) if objects else None,
        "clusters_in_footprints": int(sum(cl_ok)) if objects else None,
        "object_correctness": round(float(np.mean(cl_ok)), 3) if objects and clusters else None,
        "cluster_detail": detail if objects else None,
        "unclustered_returns": int((labels < 0).sum()) if objects else None,
        "undetected_footprint_areas_m2": [round(p.area) for p, f in zip(ref, found) if not f],
        "point_correctness": round(float(in_fp.mean()), 3) if b.any() else None,
        "roof_returns_in_footprints": int(roof.sum()),
        "point_completeness": round(float(b[roof].mean()), 3) if roof.any() else None,
        "array_house_detected": bool(house and int(shapely.contains_xy(house[0].buffer(BUF), bx, by).sum()) >= MIN_RET),
    }
    pct = {f"{k}_pct": round(100 * v) for k, v in list(res.items()) if k.endswith(("completeness", "correctness")) and v is not None}
    und = res["undetected_footprint_areas_m2"]
    res.update(pct, reference_footprints_missed=len(und), undetected_below_50m2=sum(a < 50 for a in und),
               undetected_largest_m2=max(und) if und else 0)
    return res


def unmapped(xyz, cls, hag, polys):
    """Building objects of the model area outside every (buffered) footprint: where they are and
    whether their top can be seen above the horizon of the Bank 1 sample points. Also returns the
    indices of their returns (into xyz)."""
    import sam_variants as SV
    x0, x1, y0, y1 = BOX200
    m = (cls == 6) & (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
    P, H = xyz[m], hag[m]
    lab = HDBSCAN(min_cluster_size=250, min_samples=10).fit_predict(P) if HDBSCAN else DBSCAN(eps=2.0, min_samples=10).fit_predict(P)
    union = unary_union([p.buffer(BUF) for p in polys])
    pts, pcls = SV.g.load_and_prepare_lidar(str(SV.LIDAR_DEFAULT), relevant_classes=SV.g.RELEVANT_CLASSES)
    arr = SV.array_points("B1", pts, pcls, pts.min(axis=0), SV.PAPER)
    out, idx = [], []
    for k in sorted(set(lab.tolist()) - {-1}):
        q, h = P[lab == k], H[lab == k]
        if shapely.contains_xy(union, q[:, 0], q[:, 1]).mean() >= MIN_SHARE:
            continue
        idx.append(np.flatnonzero(m)[lab == k])
        c = q[:, :2].mean(axis=0)
        d = c - np.asarray(ANCHOR)
        top = q[np.argmax(q[:, 2])]
        horiz = np.hypot(*(arr[:, :2] - top[:2]).T)
        elev = np.degrees(np.arctan2(top[2] - arr[:, 2], horiz))
        out.append({"returns": int(len(q)), "distance_m": round(float(np.hypot(*d)), 0),
                    "azimuth_deg": round(float((np.degrees(np.arctan2(d[0], d[1])) + 360) % 360), 0),
                    "extent_m": [round(float(np.ptp(q[:, 0])), 0), round(float(np.ptp(q[:, 1])), 0)],
                    "hag_p10_m": round(float(np.percentile(h, 10)), 1), "hag_p90_m": round(float(np.percentile(h, 90)), 1),
                    "top_elevation_from_bank1_max_deg": round(float(elev.max()), 1),
                    "nearest_footprint_m": round(float(min(p.distance(shapely.geometry.Point(c)) for p in polys)), 0)})
    return out, (np.concatenate(idx) if idx else np.zeros(0, dtype=int))


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else "osm"
    assert ref in ("osm", "nls"), ref
    raw = OUT / f"{ref}_buildings.json"
    if not raw.exists():
        (download_osm if ref == "osm" else download_nls)(raw)
    data = json.loads(raw.read_text())
    if ref == "osm":
        polys = footprints_osm(data)
        result = {"source": "OpenStreetMap contributors (ODbL), Overpass API",
                  "data_timestamp": data.get("osm3s", {}).get("timestamp_osm_base")}
    else:
        polys = footprints_nls(data)
        props = [f["properties"] for f in data["features"]]
        dates = sorted(q["alkupvm"] for q in props if q.get("alkupvm"))
        result = {"source": "National Land Survey of Finland, Topographic Database (CC BY 4.0), OGC API Features",
                  "data_timestamp": data.get("timeStamp"),
                  "feature_dates": [dates[0], dates[-1]] if dates else None,
                  "location_accuracy_m": sorted({q["sijaintitarkkuus"] / 1000 for q in props if q.get("sijaintitarkkuus")})}
    result.update(footprints_downloaded=len(polys),
                  settings={"min_area_m2": MIN_AREA, "buffer_m": BUF, "min_returns": MIN_RET,
                            "min_share": MIN_SHARE, "min_hag_m": MIN_HAG})
    las = laspy.read(ROOT / "output/reclassified_final_v5.laz")
    xyz = np.vstack((las.x, las.y, las.z)).T
    hag = pp._compute_hag(las, k=4)
    cls = np.asarray(las.classification)
    result["used_tile500"] = evaluate(xyz, cls, hag, polys, TILE)
    result["used_area200"] = evaluate(xyz, cls, hag, polys, BOX200)
    result["unmapped_objects_area200"], idx = unmapped(xyz, cls, hag, polys)
    src = laspy.read(ROOT / "output/filtered.laz")             # input of the reclassification, same point order
    assert len(src.points) == len(las.points) and np.array_equal(np.asarray(src.X), np.asarray(las.X))
    result["unmapped_objects_original_classes"] = {int(k): int(n) for k, n in zip(*np.unique(np.asarray(src.classification)[idx], return_counts=True))}
    if ref == "osm":    # variant for run_paper.py: the unmapped objects given back their class before the reclassification
        c = np.array(las.classification)
        c[idx] = np.asarray(src.classification)[idx]
        las.classification = c
        las.write(OUT / "reclassified_unmapped_reverted.laz")
    for thr in ("0.60", "0.70", "0.80"):
        p = OUT / f"reclassified_paper_P{thr}.laz"
        if p.exists():
            l2 = laspy.read(p)
            x2 = np.vstack((l2.x, l2.y, l2.z)).T
            result[f"planarity_P{thr}_area200"] = evaluate(x2, np.asarray(l2.classification), pp._compute_hag(l2, k=4), polys, BOX200, objects=False)
    (OUT / f"{ref}_footprint_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
