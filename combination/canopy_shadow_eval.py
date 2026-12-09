"""Do the cost maps follow the human route where it runs under canopy or through shadow?

Uses the same scenes, cost maps, start/goal and planner as evaluate_costmaps.py, but
scores each method separately on the parts of the human route that are
  canopy   LiDAR canopy height (highest return minus ground, class 2) above --canopy-m
  shadow   satellite brightness among the darkest --shadow-pct percent of the scene
  open     neither
For every human GPS point in a subset it measures the distance to the nearest point of
the planned route, and reports
  recall_5m   share of those points with a planned point within --radius-m (higher = better)
  deviation   mean of those distances in m (lower = better)
A drive counts for a subset when at least --min-points of its points fall in that subset.

The "_no_osm" subsets also leave out points where the model's OpenStreetMap road/trail
input (terrain channel 3) is set, or within --osm-buffer-m of it, to check that the model is not only copying the map.

Paired test: Wilcoxon signed-rank on per-drive recall, each method against OVerSeeC.

Canopy needs each scene's LAZ file: give --laz-dir (searched recursively for a file
whose name starts with the scene id without its "-hash" suffix). Canopy rasters are
cached in <out>/canopy/. Without LAZ the canopy rows are left out and only shadow runs.
"""
import argparse
import csv
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_costmaps import densify, inverse, load_cost, load_scene, plan, planning_cost  # noqa: E402

SUBSETS = ("all", "canopy", "canopy_no_osm", "shadow", "shadow_no_osm", "open", "open_no_osm")


def affine(t):
    a, b, c, d, e, f = t[:6]
    return lambda col, row: (a * col + b * row + c, d * col + e * row + f)


def find_laz(scene_id, meta, laz_dir):
    lm = meta.get("lidar_metadata") or {}
    for key in ("laz", "path", "source"):
        if isinstance(lm.get(key), str) and Path(lm[key]).is_file():
            return Path(lm[key])
    if laz_dir is None:
        return None
    stem = scene_id.rsplit("-", 1)[0]
    hits = sorted(p for p in Path(laz_dir).rglob("*") if p.suffix.lower() in (".laz", ".las")
                  and p.name.startswith(stem))
    return hits[0] if hits else None


def canopy_raster(laz_path, meta, shape):
    """Canopy height (m) per terrain cell: highest return minus mean ground (class 2) return."""
    import laspy
    from pyproj import CRS, Transformer
    h, w = shape
    inv = inverse(meta["terrain_transform"])
    top = np.full(h * w, -np.inf)
    gsum, gcnt = np.zeros(h * w), np.zeros(h * w)
    with laspy.open(laz_path) as reader:
        las_crs = reader.header.parse_crs()
        if las_crs is None:
            raise ValueError(f"{laz_path}: LAZ has no CRS")
        conv = Transformer.from_crs(las_crs.to_2d() if hasattr(las_crs, "to_2d") else las_crs,
                                    CRS.from_user_input(meta["crs"]), always_xy=True)
        z_scale = 1.
        try:  # vertical units in feet for some USGS tiles
            unit = las_crs.axis_info[-1].unit_name.lower() if len(las_crs.axis_info) > 2 else ""
            z_scale = 0.3048006096 if "foot" in unit or "feet" in unit else 1.
        except Exception:
            pass
        for pts in reader.chunk_iterator(1_000_000):
            x, y = conv.transform(np.asarray(pts.x), np.asarray(pts.y))
            z = np.asarray(pts.z) * z_scale
            col, row = inv(x, y)
            cls = np.asarray(pts.classification)
            keep = np.isfinite(col) & np.isfinite(row) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
            keep &= ~np.asarray(pts.withheld, dtype=bool) & ~np.isin(cls, [7, 18])
            idx = np.floor(row[keep]).astype(np.int64) * w + np.floor(col[keep]).astype(np.int64)
            np.maximum.at(top, idx, z[keep])
            g = cls[keep] == 2
            gsum += np.bincount(idx[g], weights=z[keep][g], minlength=h * w)
            gcnt += np.bincount(idx[g], minlength=h * w)
    out = np.full(h * w, np.nan, np.float32)
    ok = (gcnt > 0) & np.isfinite(top)
    out[ok] = top[ok] - gsum[ok] / gcnt[ok]
    return out.reshape(h, w)


def brightness_on_terrain_grid(scene, meta, shape):
    sat = scene["satellite"].astype(np.float32) / 255.  # (3, H, W)
    lum = 0.299 * sat[0] + 0.587 * sat[1] + 0.114 * sat[2]
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    x, y = affine(meta["terrain_transform"])(cols + .5, rows + .5)
    c, r = inverse(meta["rgb_transform"])(x, y)
    r = np.clip(np.floor(r).astype(int), 0, lum.shape[0] - 1)
    c = np.clip(np.floor(c).astype(int), 0, lum.shape[1] - 1)
    return lum[r, c]


def evaluate_scene(job):
    scene_path, methods, fusions, args = job
    scene = load_scene(scene_path)
    name, meta, valid = scene_path.stem, scene["meta"], scene["valid"]
    tile = meta.get("recipe", {}).get("scene", {}).get("tile", {})
    a, _, _, d, _, _ = meta["terrain_transform"][:6]
    pixel_m = math.hypot(a, d) * tile.get("units_to_meters", 1.)
    to_pixel = inverse(meta["terrain_transform"])

    lum = brightness_on_terrain_grid(scene, meta, valid.shape)
    shadow = lum <= np.percentile(lum[valid], args.shadow_pct)
    with np.load(scene_path, allow_pickle=False) as z:
        osm = z["terrain"][3] > 0 if "terrain" in z.files else np.zeros_like(valid)
    if args.osm_buffer_m > 0 and osm.any():  # also drop points just beside a mapped trail
        from scipy.ndimage import distance_transform_edt
        osm = distance_transform_edt(~osm) * pixel_m <= args.osm_buffer_m

    canopy, note = None, ""
    cache = Path(args.out) / "canopy" / f"{name}.npy"
    if cache.is_file():
        canopy = np.load(cache)
    else:
        laz = find_laz(meta["scene_id"], meta, args.laz_dir)
        if laz is None:
            note = "no LAZ found"
        else:
            try:
                canopy = canopy_raster(laz, meta, valid.shape)
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, canopy)
            except Exception as exc:  # keep going; shadow still works
                note = f"canopy failed: {exc}"
    tall = np.nan_to_num(canopy, nan=0.) > args.canopy_m if canopy is not None else None

    costs = {m: load_cost(directory, name, valid) for m, directory in methods.items()}
    for fused, weights in fusions.items():
        if all(costs.get(m) is not None for m in weights):
            costs[fused] = sum(w * costs[m] for m, w in weights.items()) / sum(weights.values())
    costs = {m: c for m, c in costs.items() if c is not None}

    rows = []
    for t in range(len(meta["trajectories"])):
        driven = densify(np.array([to_pixel(x, y)[::-1] for x, y in meta["trajectories"][t]["coordinates"]]))
        ri = np.clip(np.round(driven[:, 0]).astype(int), 0, valid.shape[0] - 1)
        ci = np.clip(np.round(driven[:, 1]).astype(int), 0, valid.shape[1] - 1)
        masks = {"all": np.ones(len(driven), bool), "shadow": shadow[ri, ci],
                 "shadow_no_osm": shadow[ri, ci] & ~osm[ri, ci]}
        if tall is not None:
            masks["canopy"] = tall[ri, ci]
            masks["canopy_no_osm"] = tall[ri, ci] & ~osm[ri, ci]
            masks["open"] = ~tall[ri, ci] & ~shadow[ri, ci]
            masks["open_no_osm"] = masks["open"] & ~osm[ri, ci]
        start, goal = scene["endpoints"][t].astype(int)
        start, goal = np.clip(start, 0, np.array(valid.shape) - 1), np.clip(goal, 0, np.array(valid.shape) - 1)
        for m, cost in costs.items():
            tree = cKDTree(densify(plan(planning_cost(cost, valid, args.epsilon), start, goal)))
            dist = tree.query(driven)[0] * pixel_m
            row = {"scene": name, "trajectory": t, "method": m, "note": note}
            for s in SUBSETS:
                k = masks.get(s)
                n = int(k.sum()) if k is not None else 0
                row[f"{s}_points"] = n
                row[f"{s}_recall"] = float((dist[k] <= args.radius_m).mean()) if n else float("nan")
                row[f"{s}_deviation_m"] = float(dist[k].mean()) if n else float("nan")
            rows.append(row)
    return name, rows, note


def summarize(rows, order, args):
    lines = [f"Recall = share of human GPS points (every {0.5:g} px) with a planned point within {args.radius_m:g} m. "
             f"Canopy > {args.canopy_m:g} m; shadow = darkest {args.shadow_pct:g}% of each scene. "
             f"A drive counts when >= {args.min_points} of its points are in the subset. "
             "p = Wilcoxon signed-rank vs OVerSeeC on per-drive recall.", ""]
    ref = next((m for m in order if m.lower() == "overseec"), None)
    by = {}
    for r in rows:
        by.setdefault((r["scene"], r["trajectory"]), {})[r["method"]] = r
    table = {}
    for s in SUBSETS:
        drives = [v for v in by.values() if all(m in v for m in order)
                  and v[order[0]][f"{s}_points"] >= args.min_points]
        if not drives:
            continue
        lines += [f"### {s} ({len(drives)} drives, {sum(v[order[0]][f'{s}_points'] for v in drives)} points)", "",
                  "| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |", "|---|---|---|---|---|---|"]
        table[s] = {}
        for m in order:
            rec = np.array([v[m][f"{s}_recall"] for v in drives])
            dev = np.array([v[m][f"{s}_deviation_m"] for v in drives])
            wins, p = "", ""
            if ref and m != ref:
                base = np.array([v[ref][f"{s}_recall"] for v in drives])
                wins = f"{int((rec > base).sum())} / {int((rec < base).sum())} worse"
                diff = rec - base
                p = f"{wilcoxon(diff).pvalue:.2g}" if np.any(diff != 0) else "n/a"
            lines.append(f"| {m} | {rec.mean():.2f} | {np.median(rec):.2f} | {dev.mean():.1f} | {wins} | {p} |")
            table[s][m] = {"drives": len(drives), "recall_mean": float(rec.mean()),
                           "recall_median": float(np.median(rec)), "deviation_mean_m": float(dev.mean())}
        lines.append("")
    return "\n".join(lines), table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--fuse", action="append", default=[], metavar="NAME=M1:W1,M2:W2")
    p.add_argument("--out", required=True)
    p.add_argument("--laz-dir", help="Folder searched recursively for the scenes' LAZ files")
    p.add_argument("--canopy-m", type=float, default=3.)
    p.add_argument("--shadow-pct", type=float, default=15.)
    p.add_argument("--osm-buffer-m", type=float, default=5., help="canopy_no_osm also drops points this close to an OSM line")
    p.add_argument("--radius-m", type=float, default=5.)
    p.add_argument("--min-points", type=int, default=20, help="Human points (0.5 px apart) a drive needs in a subset")
    p.add_argument("--epsilon", type=float, default=.01)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    methods = dict(m.split("=", 1) for m in args.method)
    fusions = {}
    for spec in args.fuse:
        name, parts = spec.split("=", 1)
        fusions[name] = {k: float(w) for k, w in (x.split(":") for x in parts.split(","))}
    order = list(methods) + list(fusions)
    scenes = []
    for path in sorted(Path(args.scenes).glob("scene-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            if json.loads(str(z["metadata_json"]))["split"] == args.split:
                scenes.append(path)
    if not scenes:
        p.error(f"No {args.split} scenes in {args.scenes}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(args.workers) as pool:
        for k, (name, scene_rows, note) in enumerate(pool.imap(evaluate_scene, [(s, methods, fusions, args) for s in scenes])):
            rows.extend(scene_rows)
            print(f"[{k + 1}/{len(scenes)}] {name}: {len(scene_rows)} rows {note}", flush=True)
    with (out / "canopy_shadow_per_trajectory.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text, table = summarize(rows, order, args)
    (out / "canopy_shadow_summary.md").write_text(text + "\n")
    (out / "canopy_shadow_summary.json").write_text(json.dumps({"subsets": table, "settings": {
        k: v for k, v in vars(args).items() if k not in ("method", "fuse")}, "methods": methods, "fusions": fusions}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
