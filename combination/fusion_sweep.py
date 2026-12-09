"""Compare ways of fusing the learned cost map with OVerSeeC's on human GPS drives.

Same planner, start/goal and Frechet metric as evaluate_costmaps.py; the canopy, shadow and
"no OSM within 5 m" labels are those of canopy_shadow_eval.py. Choose a rule on the
validation split, then run only the chosen rules on test.

Notation, per scene on the 1 m grid:
  T   learned cost (1 - traversability)          O   OVerSeeC cost (unclassified = max)
  U   OVerSeeC unclassified: no class above its threshold (road/trail 0.4, others 0.8,
      the thresholds the LLM cost function used)
  H   OVerSeeC hard hazard: water or building above 0.8 (trees are not a hazard here:
      people drive trails under trees, but the prompt made "tree" as costly as water)
  R   OVerSeeC road or trail above 0.4
  N   within 5 m of an OpenStreetMap road/trail (the model's map input)
  rk  per-scene percentile rank over valid cells

Rules (name: cost):
  ours, overseec, avg50 (0.5 T + 0.5 O: the slides' "fused")
  rank-w:            w rk(T) + (1-w) rk(O)
  A-w (ignore U):    T on U, else w T + (1-w) O
  Ar-w:              as A with ranks
  B-haz-l:           max(T, l H)
  B-road-b:          T (1 - b R)
  C-w0 (map trust):  T on N, else A-w0
  D-w0-l-b:          C-w0, then hazard floor l and road discount b
  E-rerank:          4 diverse routes on T (penalty method), keep the one with the lowest
                     mean OVerSeeC cost over classified cells along it
  M-plain:           OVerSeeC rebuilt from its 1 m grid masks with the LLM's generate_costmap
                     (sanity check: should match "overseec")
  Q-*:               as M-* but with the cost function the same LLM wrote for a prompt where
                     trees are passable ("Driving under trees is fine but slower than grass"),
                     prompt_trees/ (regen_costmap.py); Q-plain = OVerSeeC alone with that prompt
  M-<thr>-<mode>[-tree][-fill]  mask-level fusion: the learned model becomes OVerSeeC's road
                     and trail detector; everything else (grass/tree/water/building masks, the
                     LLM cost function) is unchanged.
                     thr   learned "trail" = traversability above a fixed value (f0.6) or the
                           top p% of the scene (p20)
                     mode  rep: learned mask replaces CLIPSeg road+trail; uni: union with them
                     tree  trail cells are removed from the tree mask (a trail under a canopy is
                           a trail, not 0.5 trail + 0.5 tree)
                     fill  unclassified cells cost max * (1 - traversability) instead of max

  python fusion_sweep.py --scenes runs/scenes/scenes --split validation \
      --ours runs/costmaps-val/bce-mass03-anchors --overseec runs/fusion/overseec_grid \
      --laz-dir data/offroad-global-nav/data/pointcloud --canopy-cache runs/fusion/canopy \
      --out runs/fusion/sweep-val --workers 31
"""
import argparse
import csv
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from canopy_shadow_eval import brightness_on_terrain_grid, canopy_raster, find_laz  # noqa: E402
from evaluate_costmaps import (densify, frechet, inverse, jittered, length, load_cost, load_scene,  # noqa: E402
                               plan, planning_cost)

SUBSETS = ("all", "canopy", "canopy_no_osm", "shadow", "open_no_osm")


def rules():
    r = {"ours": ("T",), "overseec": ("O",), "avg50": ("avg",)}
    for w in (.25, .5, .75):
        r[f"rank-{w}"] = ("rank", w)
        r[f"A-{w}"] = ("A", w)
        r[f"Ar-{w}"] = ("Ar", w)
        r[f"C-{w}"] = ("C", w)
    for lam in (.5, .8, 1.):
        r[f"B-haz-{lam}"] = ("haz", lam)
    for b in (.25, .5):
        r[f"B-road-{b}"] = ("road", b)
    for w0 in (.25, .5, .75):
        for lam in (0., .8):
            for b in (0., .25, .5):
                r[f"D-{w0}-{lam}-{b}"] = ("D", w0, lam, b)
    r["E-rerank"] = ("E",)
    r["M-plain"] = ("M", None, None, False, False)
    for thr in ("f0.6", "f0.7", "p10", "p20", "p30"):
        for mode in ("rep", "uni"):
            for tree in (False, True):
                for fill in (False, True):
                    name = f"M-{thr}-{mode}" + ("-tree" if tree else "") + ("-fill" if fill else "")
                    r[name] = ("M", thr, mode, tree, fill)
                    r["Q" + name[1:]] = ("M", thr, mode, tree, fill, "prompt_trees")
    r["Q-plain"] = ("M", None, None, False, False, "prompt_trees")
    return r


_COSTMAP_FN = {}


def costmap_fn(folder="prompt"):
    if folder not in _COSTMAP_FN:
        import importlib.util
        import torch
        import types
        torch.set_num_threads(1)
        sys.modules.setdefault("cv2", types.ModuleType("cv2"))  # imported but unused by the cost function
        path = Path(__file__).resolve().parent / folder / "generated_costmap.py"
        spec = importlib.util.spec_from_file_location("generated_costmap", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _COSTMAP_FN[folder] = mod.generate_costmap
    return _COSTMAP_FN[folder]


def mask_fusion(spec, f):
    """OVerSeeC's own cost function on its masks, with road/trail taken from the learned model."""
    _, thr, mode, tree, fill = spec[:5]
    folder = spec[5] if len(spec) > 5 else "prompt"
    masks = {k: v.copy() for k, v in f["masks"].items()}
    T, valid = f["T"], f["valid"]
    if thr is not None:
        P = 1. - T
        if thr.startswith("f"):
            learned = P > float(thr[1:])
        else:
            learned = P >= np.percentile(P[valid], 100 - float(thr[1:]))
        lm = (learned & valid).astype(np.float32)
        if mode == "rep":
            masks["road"], masks["trail or footway"] = np.zeros_like(lm), lm
        else:
            masks["trail or footway"] = np.maximum(masks.get("trail or footway", np.zeros_like(lm)), lm)
        if tree and "tree" in masks:
            path = (masks.get("road", np.zeros_like(lm)) > .4) | (masks["trail or footway"] > .4)
            masks["tree"] = np.where(path, 0., masks["tree"]).astype(np.float32)
    raw = np.asarray(costmap_fn(folder)(dict(masks), t_dict={"t_l": .4, "t_a": .8}, device="cpu"), np.float32)
    if fill:
        known = np.zeros(raw.shape, bool)
        for k, v in masks.items():
            known |= v > (.4 if k in ("road", "trail or footway") else .8)
        cls_max = float(raw[known].max()) if known.any() else 1.
        raw = np.where(known, raw, cls_max * T)
    lo, hi = float(raw.min()), float(raw.max())
    c = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
    return np.where(f["covered"], c, 1.).astype(np.float32)


def ranked(x, valid):
    out = np.zeros_like(x, dtype=np.float32)
    out[valid] = (rankdata(x[valid], method="average") / valid.sum()).astype(np.float32)
    out[~valid] = 1.
    return out


def build(spec, f):
    T, O, U, H, R, N = f["T"], f["O"], f["U"], f["H"], f["R"], f["N"]
    kind = spec[0]
    if kind == "T":
        return T
    if kind == "O":
        return O
    if kind == "avg":
        return .5 * T + .5 * O
    if kind == "rank":
        return spec[1] * f["rT"] + (1 - spec[1]) * f["rO"]
    if kind == "A":
        return np.where(U, T, spec[1] * T + (1 - spec[1]) * O)
    if kind == "Ar":
        return np.where(U, f["rT"], spec[1] * f["rT"] + (1 - spec[1]) * f["rO"])
    if kind == "C":
        return np.where(N | U, T, spec[1] * T + (1 - spec[1]) * O)
    if kind == "haz":
        return np.maximum(T, spec[1] * H)
    if kind == "road":
        return T * (1 - spec[1] * R)
    if kind == "D":
        _, w0, lam, b = spec
        c = np.where(N | U, T, w0 * T + (1 - w0) * O)
        c = np.maximum(c, lam * H)
        return c * (1 - b * R)
    if kind == "M":
        return mask_fusion(spec, f)
    raise ValueError(spec)


def rerank(f, valid, start, goal, epsilon, k=4, penalty=3., width=3):
    base = planning_cost(f["T"], valid, epsilon)
    c = base.copy()
    score_map = np.where(f["U"], np.nan, f["O"])
    best, best_score = None, math.inf
    for _ in range(k):
        path = plan(c, start, goal)
        rc = path.astype(int)
        s = score_map[rc[:, 0], rc[:, 1]]
        score = float(np.nanmean(s)) if np.isfinite(s).any() else .5
        if score < best_score:
            best, best_score = path, score
        band = np.zeros_like(valid)
        band[rc[:, 0], rc[:, 1]] = True
        c = np.where(binary_dilation(band, iterations=width), c * penalty, c)
    return best


def features(scene_path, args):
    scene = load_scene(scene_path)
    name, meta, valid = scene_path.stem, scene["meta"], scene["valid"]
    tile = meta.get("recipe", {}).get("scene", {}).get("tile", {})
    a, _, _, d, _, _ = meta["terrain_transform"][:6]
    pixel_m = math.hypot(a, d) * tile.get("units_to_meters", 1.)
    T = load_cost(args.ours, name, valid)
    with np.load(Path(args.overseec) / f"{name}.npz") as z:
        O = z["cost"].astype(np.float32)
        m = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith("m_")}
        covered = z["covered"]
    get = lambda k: m.get(k, np.zeros_like(O))
    known = (get("road") > .4) | (get("trail_or_footway") > .4)
    for k in ("grass", "building", "tree", "water"):
        known |= get(k) > .8
    with np.load(scene_path) as z:
        osm = z["terrain"][3] > 0
    N = distance_transform_edt(~osm) * pixel_m <= 5. if osm.any() else np.zeros_like(valid)
    cache = Path(args.canopy_cache) / f"{name}.npy"
    if cache.is_file():
        canopy = np.load(cache)
    else:
        laz = find_laz(meta["scene_id"], meta, args.laz_dir)
        canopy = canopy_raster(laz, meta, valid.shape) if laz else np.full(valid.shape, np.nan, np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, canopy)
    lum = brightness_on_terrain_grid(scene, meta, valid.shape)
    f = {"T": T, "O": O, "U": ~known | ~covered, "H": ((get("water") > .8) | (get("building") > .8)).astype(np.float32),
         "R": ((get("road") > .4) | (get("trail_or_footway") > .4)).astype(np.float32), "N": N,
         "rT": ranked(T, valid), "rO": ranked(O, valid),
         "tall": np.nan_to_num(canopy, nan=0.) > 3., "shadow": lum <= np.percentile(lum[valid], 15), "osm": N,
         "masks": {k.replace("_", " "): v for k, v in m.items()}, "covered": covered, "valid": valid}
    return scene, meta, valid, pixel_m, f


def evaluate_scene(job):
    scene_path, names, args = job
    scene, meta, valid, pixel_m, f = features(scene_path, args)
    to_pixel = inverse(meta["terrain_transform"])
    specs = rules()
    costs = {n: planning_cost(np.clip(build(specs[n], f), 0, 1), valid, args.epsilon)
             for n in names if specs[n][0] != "E"}
    rng = np.random.default_rng(args.seed)
    rows = []
    for t in range(len(meta["trajectories"])):
        driven = densify(np.array([to_pixel(x, y)[::-1] for x, y in meta["trajectories"][t]["coordinates"]]))
        ri = np.clip(np.round(driven[:, 0]).astype(int), 0, valid.shape[0] - 1)
        ci = np.clip(np.round(driven[:, 1]).astype(int), 0, valid.shape[1] - 1)
        tall, shadow, osm = f["tall"][ri, ci], f["shadow"][ri, ci], f["osm"][ri, ci]
        masks = {"all": np.ones(len(driven), bool), "canopy": tall, "canopy_no_osm": tall & ~osm,
                 "shadow": shadow, "open_no_osm": ~tall & ~shadow & ~osm}
        start, goal = scene["endpoints"][t].astype(int)
        start, goal = np.clip(start, 0, np.array(valid.shape) - 1), np.clip(goal, 0, np.array(valid.shape) - 1)
        for n in names:
            if specs[n][0] == "E":
                path = rerank(f, valid, start, goal, args.epsilon)
                planner = lambda s, g: rerank(f, valid, s, g, args.epsilon)
            else:
                path = plan(costs[n], start, goal)
                planner = lambda s, g, c=costs[n]: plan(c, s, g)
            dist = cKDTree(densify(path)).query(driven)[0] * pixel_m
            row = {"scene": scene_path.stem, "trajectory": t, "rule": n,
                   "frechet_m": frechet(path, driven) * pixel_m,
                   "length_ratio": length(path) / max(length(driven), 1e-9)}
            if args.stability_trials:
                radius = args.jitter_m / pixel_m
                row["stability_m"] = float(np.mean([frechet(planner(jittered(start, radius, valid, rng),
                                                                    jittered(goal, radius, valid, rng)), path) * pixel_m
                                                    for _ in range(args.stability_trials)]))
            for s, k in masks.items():
                row[f"{s}_points"] = int(k.sum())
                row[f"{s}_recall"] = float((dist[k] <= 5.).mean()) if k.any() else float("nan")
            rows.append(row)
    return scene_path.stem, rows


def summarize(rows, names, min_points):
    by = {}
    for r in rows:
        by.setdefault((r["scene"], r["trajectory"]), {})[r["rule"]] = r
    drives = [v for v in by.values() if all(n in v for n in names)]
    out = {}
    for n in names:
        fr = np.array([v[n]["frechet_m"] for v in drives])
        s = {"drives": len(drives), "frechet_median": float(np.median(fr)), "frechet_mean": float(fr.mean()),
             "length_ratio": float(np.mean([v[n]["length_ratio"] for v in drives]))}
        if "stability_m" in drives[0][n]:
            s["stability_m"] = float(np.mean([v[n]["stability_m"] for v in drives]))
        if "ours" in names:
            ref = np.array([v["ours"]["frechet_m"] for v in drives])
            s["better_than_ours"], s["worse_than_ours"] = int((fr < ref - 1e-6).sum()), int((fr > ref + 1e-6).sum())
        for sub in SUBSETS:
            sel = [v[n][f"{sub}_recall"] for v in drives if v[n][f"{sub}_points"] >= min_points]
            s[f"recall_{sub}"] = float(np.mean(sel)) if sel else float("nan")
            s[f"drives_{sub}"] = len(sel)
        out[n] = s
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--ours", required=True)
    p.add_argument("--overseec", required=True, help="overseec_masks_to_grid.py output")
    p.add_argument("--laz-dir")
    p.add_argument("--canopy-cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rules", default="all", help="comma-separated rule names, or all")
    p.add_argument("--stability-trials", type=int, default=0)
    p.add_argument("--jitter-m", type=float, default=10.)
    p.add_argument("--epsilon", type=float, default=.01)
    p.add_argument("--min-points", type=int, default=20)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args(argv)
    names = list(rules()) if args.rules == "all" else args.rules.split(",")
    unknown = set(names) - set(rules())
    if unknown:
        p.error(f"unknown rules {sorted(unknown)}")
    scenes = []
    for path in sorted(Path(args.scenes).glob("scene-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            if json.loads(str(z["metadata_json"]))["split"] == args.split:
                scenes.append(path)
    scenes = [s for s in scenes if (Path(args.overseec) / s.name).exists() and (Path(args.ours) / s.name).exists()]
    if not scenes:
        p.error("no scene has both cost maps")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(args.workers) as pool:
        for k, (name, scene_rows) in enumerate(pool.imap_unordered(evaluate_scene, [(s, names, args) for s in scenes])):
            rows.extend(scene_rows)
            print(f"[{k + 1}/{len(scenes)}] {name}: {len(scene_rows)} rows", flush=True)
    with (out / "per_trajectory.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, names, args.min_points)
    (out / "summary.json").write_text(json.dumps({"split": args.split, "scenes": len(scenes), "rules": summary,
                                                  "settings": vars(args)}, indent=2))
    keys = ["frechet_median", "frechet_mean", "recall_all", "recall_canopy", "recall_canopy_no_osm",
            "recall_shadow", "recall_open_no_osm", "length_ratio"] + (["stability_m"] if args.stability_trials else [])
    lines = [f"{args.split}: {len(scenes)} scenes, {next(iter(summary.values()))['drives']} drives. "
             "Sorted by median Frechet (m, lower better); recall = share of human points within 5 m (higher better).", "",
             "| rule | " + " | ".join(keys) + " | vs ours (better/worse) |", "|---" * (len(keys) + 2) + "|"]
    for n, s in sorted(summary.items(), key=lambda kv: kv[1]["frechet_median"]):
        lines.append(f"| {n} | " + " | ".join(f"{s[k]:.2f}" for k in keys) +
                     f" | {s.get('better_than_ours', '')}/{s.get('worse_than_ours', '')} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
