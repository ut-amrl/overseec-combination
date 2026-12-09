"""One test drive, every baseline: satellite + all routes, then each cost map with its route.

  python slide_figure.py --scenes runs/scenes/scenes --eval runs/eval-<time> \
      --method "Traversability (ours)=runs/costmaps/bce-mass03-anchors" \
      --method "OVerSeeC=runs/costmaps/overseec" \
      --fuse "Fused=Traversability (ours):0.5,OVerSeeC:0.5" --out figures/example.png

Which drive: --scene/--trajectory, or by default the drive whose Frechet distance for the
first method is closest to that method's median (a typical case, not a hand-picked one).
The view is cropped to the routes plus a margin; costs share one 0 (cheap) to 1 (costly) scale.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from evaluate_costmaps import densify, frechet, inverse, load_cost, load_scene, plan, planning_cost

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]


def pick(eval_dir, method_key):
    rows = list(csv.DictReader(open(Path(eval_dir) / "per_trajectory.csv")))
    sel = [r for r in rows if r["method"] == method_key]
    if not sel:
        raise SystemExit(f"No rows for method '{method_key}' in {eval_dir}/per_trajectory.csv")
    median = float(np.median([float(r["frechet_m"]) for r in sel]))
    best = min(sel, key=lambda r: abs(float(r["frechet_m"]) - median))
    return best["scene"], int(best["trajectory"])


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", required=True)
    p.add_argument("--method", action="append", required=True, metavar="LABEL=DIR")
    p.add_argument("--fuse", action="append", default=[], metavar="LABEL=M1:W1,M2:W2")
    p.add_argument("--eval", help="Evaluation folder, used to pick a typical drive")
    p.add_argument("--eval-key", help="Method name in per_trajectory.csv for picking (default: first dir name)")
    p.add_argument("--scene")
    p.add_argument("--trajectory", type=int)
    p.add_argument("--margin-m", type=float, default=120.)
    p.add_argument("--epsilon", type=float, default=.01)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    methods = dict(m.split("=", 1) for m in args.method)
    if args.scene is None:
        key = args.eval_key or Path(next(iter(methods.values()))).name
        args.scene, args.trajectory = pick(args.eval, key)
    scene_path = Path(args.scenes) / f"{args.scene}.npz"
    scene = load_scene(scene_path)
    meta, valid = scene["meta"], scene["valid"]
    tile = meta.get("recipe", {}).get("scene", {}).get("tile", {})
    pixel_m = math.hypot(meta["terrain_transform"][0], meta["terrain_transform"][3]) * tile.get("units_to_meters", 1.)
    to_pixel = inverse(meta["terrain_transform"])
    t = args.trajectory
    driven = densify(np.array([to_pixel(x, y)[::-1] for x, y in meta["trajectories"][t]["coordinates"]]))
    start, goal = np.clip(scene["endpoints"][t].astype(int), 0, np.array(valid.shape) - 1)
    costs = {label: load_cost(d, args.scene, valid) for label, d in methods.items()}
    for spec in args.fuse:
        label, parts = spec.split("=", 1)
        weights = {k: float(w) for k, w in (x.rsplit(":", 1) for x in parts.split(","))}
        costs[label] = sum(w * costs[k] for k, w in weights.items()) / sum(weights.values())
    missing = [k for k, v in costs.items() if v is None]
    if missing:
        raise SystemExit(f"{args.scene}: no cost map for {missing}")
    paths = {label: plan(planning_cost(c, valid, args.epsilon), start, goal) for label, c in costs.items()}
    scores = {label: frechet(path, driven) * pixel_m for label, path in paths.items()}

    everything = np.vstack([driven, *paths.values()])
    margin = args.margin_m / pixel_m
    (r0, c0), (r1, c1) = everything.min(0) - margin, everything.max(0) + margin
    side = max(r1 - r0, c1 - c0)
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    r0, c0 = int(max(0, rc - side / 2)), int(max(0, cc - side / 2))
    r1, c1 = int(min(valid.shape[0], r0 + side)), int(min(valid.shape[1], c0 + side))
    sat = scene["satellite"].transpose(1, 2, 0)[2 * r0:2 * r1, 2 * c0:2 * c1]
    shift = np.array([r0, c0])

    n = 1 + len(costs)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6))
    labels = list(costs)

    def draw(ax, image, extent, cmap=None, routes=labels):
        ax.imshow(image, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None, extent=extent)
        d = driven - shift
        ax.plot(d[:, 1], d[:, 0], "--", color="white", lw=2.4)
        ax.plot(d[:, 1], d[:, 0], "--", color="black", lw=1.0, label="Human (GPS)")
        for k, label in enumerate(labels):
            if label in routes:
                q = paths[label] - shift
                ax.plot(q[:, 1], q[:, 0], color=COLORS[k % len(COLORS)], lw=2.2, label=label)
        ax.plot(start[1] - c0, start[0] - r0, "o", color="lime", ms=10, mec="k")
        ax.plot(goal[1] - c0, goal[0] - r0, "*", color="magenta", ms=16, mec="k")
        ax.set_xlim(0, c1 - c0)
        ax.set_ylim(r1 - r0, 0)
        ax.set_xticks([])
        ax.set_yticks([])

    extent = (0, c1 - c0, r1 - r0, 0)
    draw(axes[0], sat, extent)
    axes[0].set_title("Satellite, human route and all planned routes", fontsize=10)
    for ax, label in zip(axes[1:], labels):
        draw(ax, costs[label][r0:r1, c0:c1], extent, cmap="magma", routes=[label])
        ax.set_title(f"{label}\nFrechet to human: {scores[label]:.0f} m", fontsize=10)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap="magma"), ax=axes[1:], fraction=.015, pad=.01)
    bar.set_label("cost (0 = preferred, 1 = avoid)")
    fig.suptitle(f"Test scene {meta['scene_id'].split('-')[0]}, drive {t}: "
                 f"{(r1 - r0) * pixel_m:.0f} m view; start ●, goal ★", fontsize=11)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), fontsize=9, frameon=False,
               bbox_to_anchor=(.45, .04))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    (out.with_suffix(".json")).write_text(json.dumps({"scene": args.scene, "trajectory": t, "frechet_m": scores,
                                                      "pixel_m": pixel_m, "crop_rows_cols": [r0, r1, c0, c1]}, indent=2))
    print(f"{out}: {args.scene} drive {t}; " + ", ".join(f"{k} {v:.0f} m" for k, v in scores.items()))


if __name__ == "__main__":
    main()
