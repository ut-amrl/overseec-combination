"""Compare costmaps on held-out human GPS trajectories (same planner, same start/goal).

Every method supplies one costmap per scene on the prepared scene's terrain grid:
  <dir>/scene-NNNN.npz with 'cost' in [0,1] (higher = costlier) or 'traversability'
  (cost = 1 - traversability). See predict_scenes.py and overseec_to_grid.py.

For each stored trajectory (start/goal from the prepared scene file) it plans an
8-connected least-cost path (skimage MCP_Geometric, i.e. Dijkstra) and reports:
  frechet_m      discrete Frechet distance to the driven path (paper Eq. 12, lower better)
  length_ratio   planned / driven length (paper r_d, ~1 is human-like)
  stability_m    route change when start and goal move by up to --jitter-m (our definition):
                 symmetric mean closest-point distance between the replanned and the original
                 path, averaged over --stability-trials. ~0 when the route keeps its corridor,
                 large when it switches corridors. The same moved endpoints are used for every
                 method. Lower = more stable.
The paper uses Yen K=4 and keeps the closest candidate; this uses K=1, so absolute
numbers are not comparable to its Table I.
"""
import argparse
import csv
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

METRICS = ("frechet_m", "length_ratio", "stability_m")
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]


def inverse(transform):
    a, b, c, d, e, f = transform[:6]
    det = a * e - b * d
    return lambda x, y: ((e * (x - c) - b * (y - f)) / det, (-d * (x - c) + a * (y - f)) / det)


def densify(points, step=.5):
    out = [points[0]]
    for p, q in zip(points[:-1], points[1:]):
        n = max(1, int(math.ceil(np.hypot(*(q - p)) / step)))
        out.extend(p + (q - p) * t for t in np.arange(1, n + 1) / n)
    return np.asarray(out)


def resample(points, count=400):
    if len(points) <= count:
        return points
    return points[np.linspace(0, len(points) - 1, count).round().astype(int)]


def frechet(p, q):
    p, q = resample(p), resample(q)
    d = np.sqrt(((p[:, None, :] - q[None, :, :]) ** 2).sum(-1))
    ca = np.empty_like(d)
    ca[:, 0] = np.maximum.accumulate(d[:, 0])
    ca[0, :] = np.maximum.accumulate(d[0, :])
    for i in range(1, len(p)):
        row, prev, di = ca[i], ca[i - 1], d[i]
        for j in range(1, len(q)):
            row[j] = max(di[j], min(prev[j], prev[j - 1], row[j - 1]))
    return float(ca[-1, -1])


def mean_deviation(p, q):
    """Symmetric mean closest-point distance (pixels) between two polylines."""
    from scipy.spatial import cKDTree
    p, q = densify(p, 1.), densify(q, 1.)
    return float((cKDTree(q).query(p)[0].mean() + cKDTree(p).query(q)[0].mean()) / 2)


def length(points):
    return float(np.hypot(*np.diff(points, axis=0).T).sum()) if len(points) > 1 else 0.


def plan(cost, start, goal):
    from skimage.graph import MCP_Geometric
    mcp = MCP_Geometric(cost, fully_connected=True)
    mcp.find_costs([tuple(start)], [tuple(goal)])
    return np.asarray(mcp.traceback(tuple(goal)), dtype=float)  # (row, col)


def load_scene(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata_json"]))
        return {"valid": z["valid"][0].astype(bool), "endpoints": z["endpoints"], "satellite": z["satellite"],
                "meta": meta}


def load_cost(directory, name, valid):
    path = Path(directory) / f"{name}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        cost = z["cost"].astype(np.float32) if "cost" in z else 1 - z["traversability"].astype(np.float32)
    if cost.shape != valid.shape:
        raise ValueError(f"{path}: cost {cost.shape} does not match scene grid {valid.shape}")
    return np.clip(np.nan_to_num(cost, nan=1.), 0, 1)


def planning_cost(cost, valid, epsilon):
    c = cost.copy()
    c[~valid] = 1.  # no data: maximum cost, still passable
    return c + epsilon


def jittered(point, radius_px, valid, rng):
    for _ in range(50):
        r, a = radius_px * math.sqrt(rng.random()), rng.random() * 2 * math.pi
        q = np.round(point + r * np.array([math.sin(a), math.cos(a)])).astype(int)
        if (q >= 0).all() and (q < valid.shape).all() and valid[q[0], q[1]]:
            return q
    return point


def evaluate_scene(job):
    scene_path, methods, fusions, args = job
    scene = load_scene(scene_path)
    name, meta, valid = scene_path.stem, scene["meta"], scene["valid"]
    tile = meta.get("recipe", {}).get("scene", {}).get("tile", {})
    a, b, _, d, e, _ = meta["terrain_transform"][:6]
    pixel_m = math.hypot(a, d) * tile.get("units_to_meters", 1.)
    to_pixel = inverse(meta["terrain_transform"])
    costs = {m: load_cost(directory, name, valid) for m, directory in methods.items()}
    for fused, weights in fusions.items():
        if all(costs.get(m) is not None for m in weights):
            total = sum(weights.values())
            costs[fused] = sum(w * costs[m] for m, w in weights.items()) / total
    costs = {m: c for m, c in costs.items() if c is not None}
    rows, paths = [], []
    count = len(meta["trajectories"]) if args.max_per_scene is None else min(args.max_per_scene, len(meta["trajectories"]))
    for t in range(count):
        coords = meta["trajectories"][t]["coordinates"]
        driven = densify(np.array([to_pixel(x, y)[::-1] for x, y in coords]))  # (row, col)
        start, goal = scene["endpoints"][t].astype(int)
        start, goal = np.clip(start, 0, np.array(valid.shape) - 1), np.clip(goal, 0, np.array(valid.shape) - 1)
        # One set of moved endpoints per trajectory, shared by every method.
        rng = np.random.default_rng([args.seed, int(name.split("-")[-1]), t])
        radius = args.jitter_m / pixel_m
        moved = [(jittered(start, radius, valid, rng), jittered(goal, radius, valid, rng))
                 for _ in range(args.stability_trials)]
        planned = {}
        for m, cost in costs.items():
            c = planning_cost(cost, valid, args.epsilon)
            path = plan(c, start, goal)
            planned[m] = path
            deviations = [mean_deviation(plan(c, s, g), path) * pixel_m for s, g in moved]
            rows.append({"scene": name, "scene_id": meta["scene_id"], "trajectory": t, "method": m,
                         "driven_m": length(driven) * pixel_m, "planned_m": length(path) * pixel_m,
                         "frechet_m": frechet(path, driven) * pixel_m,
                         "length_ratio": length(path) / max(length(driven), 1e-9),
                         "stability_m": float(np.mean(deviations)) if deviations else float("nan")})
        paths.append((t, driven, planned, start, goal))
    return name, rows, paths, costs


def figure(path, scene_path, costs, item, pixel_order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scene = load_scene(scene_path)
    t, driven, planned, start, goal = item
    sat = scene["satellite"].transpose(1, 2, 0)[::2, ::2]
    methods = [m for m in pixel_order if m in planned]
    fig, axes = plt.subplots(1, 1 + len(methods), figsize=(5 * (1 + len(methods)), 5.2))
    axes = np.atleast_1d(axes)
    panels = [("satellite + paths", sat, None)] + [(f"cost: {m}", costs[m], "magma") for m in methods]
    for ax, (title, image, cmap) in zip(axes, panels):
        ax.imshow(image, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.plot(driven[:, 1], driven[:, 0], "w--", lw=2, label="human (GPS)")
        for k, m in enumerate(methods):
            ax.plot(planned[m][:, 1], planned[m][:, 0], color=COLORS[k % len(COLORS)], lw=1.8, label=m)
        ax.plot(start[1], start[0], "o", color="lime", ms=9, mec="k")
        ax.plot(goal[1], goal[0], "*", color="magenta", ms=14, mec="k")
        ax.set_title(title)
        ax.axis("off")
    axes[0].legend(loc="lower left", fontsize=8, framealpha=.8)
    fig.suptitle(f"{scene['meta']['scene_id']}  trajectory {t}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarize(rows, methods):
    summary = {}
    for m in methods:
        sel = [r for r in rows if r["method"] == m]
        if sel:
            summary[m] = {"n": len(sel), **{k: {"mean": float(np.nanmean([r[k] for r in sel])),
                                                "std": float(np.nanstd([r[k] for r in sel]))} for k in METRICS}}
    # Paired comparison on trajectories every method planned.
    keys = {}
    for r in rows:
        keys.setdefault((r["scene"], r["trajectory"]), {})[r["method"]] = r["frechet_m"]
    complete = [v for v in keys.values() if all(m in v for m in summary)]
    wins = {m: sum(min(v, key=v.get) == m for v in complete) for m in summary}
    return summary, {"paired_trajectories": len(complete), "frechet_wins": wins}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", required=True, help="Prepared scene directory (scene-NNNN.npz)")
    p.add_argument("--split", default="test")
    p.add_argument("--method", action="append", required=True, metavar="NAME=DIR",
                   help="Costmap directory; repeat for each method")
    p.add_argument("--fuse", action="append", default=[], metavar="NAME=M1:W1,M2:W2",
                   help="Weighted mean of other methods' costs, e.g. fused=traversability:0.5,overseec:0.5")
    p.add_argument("--out", required=True)
    p.add_argument("--max-per-scene", type=int)
    p.add_argument("--stability-trials", type=int, default=3)
    p.add_argument("--jitter-m", type=float, default=10.)
    p.add_argument("--epsilon", type=float, default=.01, help="Added to every cost so free cells still count distance")
    p.add_argument("--figures", type=int, default=12, help="Trajectories drawn (spread over scenes)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args(argv)
    methods = dict(m.split("=", 1) for m in args.method)
    fusions = {}
    for spec in args.fuse:
        name, parts = spec.split("=", 1)
        fusions[name] = {k: float(w) for k, w in (x.split(":") for x in parts.split(","))}
        if set(fusions[name]) - set(methods):
            p.error(f"--fuse {name} uses unknown methods")
    order = list(methods) + list(fusions)
    scenes = []
    for path in sorted(Path(args.scenes).glob("scene-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            if json.loads(str(z["metadata_json"]))["split"] == args.split:
                scenes.append(path)
    if not scenes:
        p.error(f"No {args.split} scenes in {args.scenes}")
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    jobs = [(s, methods, fusions, args) for s in scenes]
    rows, drawn = [], 0
    figure_every = max(1, len(scenes) // max(1, args.figures))
    with Pool(args.workers) as pool:
        for k, (name, scene_rows, paths, costs) in enumerate(pool.imap(evaluate_scene, jobs)):
            rows.extend(scene_rows)
            print(f"[{k + 1}/{len(scenes)}] {name}: {len(paths)} trajectories, methods {sorted(costs)}", flush=True)
            for item in paths[:1 if len(scenes) >= args.figures else 3]:
                if drawn < args.figures and (k % figure_every == 0 or len(scenes) < args.figures):
                    figure(out / "figures" / f"{name}_t{item[0]}.png", scenes[k], costs, item, order)
                    drawn += 1
    if not rows:
        p.error("No trajectory was evaluated; check that costmap directories contain matching scene files")
    with (out / "per_trajectory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary, paired = summarize(rows, order)
    (out / "summary.json").write_text(json.dumps({"summary": summary, **paired, "settings": {
        k: v for k, v in vars(args).items() if k not in ("method", "fuse")}, "methods": methods, "fusions": fusions}, indent=2))
    lines = ["| Method | n | Frechet to human path (m) ↓ | Length ratio (→1) | Stability (m) ↓ |",
             "|---|---|---|---|---|"]
    for m, s in summary.items():
        cell = lambda k, f: f"{s[k]['mean']:{f}} ± {s[k]['std']:{f}}"
        lines.append(f"| {m} | {s['n']} | {cell('frechet_m', '.1f')} | {cell('length_ratio', '.2f')} | "
                     f"{cell('stability_m', '.1f')} |")
    lines.append(f"\nLowest Frechet per trajectory ({paired['paired_trajectories']} paired): " +
                 ", ".join(f"{m} {n}" for m, n in paired["frechet_wins"].items()))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
