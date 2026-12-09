"""Single-panel PNGs for the slides: model inputs, cost maps and planned routes.

  python slide_panels.py --scenes runs/scenes/scenes --costmaps runs/costmaps \
      --canopy runs/results/canopy_shadow/canopy --out runs/results/slide_panels
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_costmaps import densify, inverse, load_cost, load_scene, plan, planning_cost  # noqa: E402

COL = {"bce-mass03-anchors": "#C4561A", "overseec": "#2F6DB5", "fused": "#2E9A86"}


def save(img, path, cmap=None, vmin=None, vmax=None, routes=(), human=None, start=None, goal=None, size=6):
    fig = plt.figure(figsize=(size, size), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    for pts, color in routes:
        ax.plot(pts[:, 1], pts[:, 0], color="#FBFAF8", lw=6, solid_capstyle="round")
        ax.plot(pts[:, 1], pts[:, 0], color=color, lw=3.5, solid_capstyle="round")
    if human is not None:
        ax.plot(human[:, 1], human[:, 0], color="#14213D", lw=5)
        ax.plot(human[:, 1], human[:, 0], color="#FBFAF8", lw=2.5, ls=(0, (3, 2)))
    if start is not None:
        ax.scatter([start[1]], [start[0]], s=260, c="#3BD16F", edgecolors="#14213D", linewidths=2, zorder=5)
        ax.scatter([goal[1]], [goal[0]], s=520, marker="*", c="#F2C230", edgecolors="#14213D", linewidths=2, zorder=5)
    ax.set_axis_off()
    fig.savefig(path)
    plt.close(fig)


def norm(x, valid):
    lo, hi = np.percentile(x[valid], [2, 98])
    return np.where(valid, np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1), np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", required=True)
    p.add_argument("--costmaps", required=True)
    p.add_argument("--canopy", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    methods = ["bce-mass03-anchors", "overseec"]

    # 1. Inputs and full-tile cost maps for a forest scene.
    name = "scene-0043"
    sp = Path(a.scenes) / f"{name}.npz"
    sc = load_scene(sp)
    valid = sc["valid"]
    with np.load(sp) as z:
        terrain = z["terrain"]
    sat = np.transpose(sc["satellite"], (1, 2, 0))
    save(sat, out / "in_satellite.png")
    save(norm(terrain[0], valid), out / "in_elevation.png", "terrain")
    save(norm(terrain[1], valid), out / "in_slope.png", "magma")
    save(norm(terrain[2], valid), out / "in_intensity.png", "gray")
    save(np.where(valid, terrain[3] > 0, np.nan), out / "in_osm.png", "Greys", 0, 1)
    canopy = np.load(Path(a.canopy) / f"{name}.npy")
    save(np.clip(canopy, 0, 30), out / "in_canopy.png", "Greens", 0, 30)
    lum = sat.astype(float).mean(-1)
    shadow = lum <= np.percentile(lum, 15)
    shade = sat.copy()
    shade[shadow] = (0.35 * shade[shadow] + 0.65 * np.array([47, 109, 181])).astype(np.uint8)
    save(shade, out / "in_shadow.png")
    costs = {m: load_cost(Path(a.costmaps) / m, name, valid) for m in methods}
    costs["fused"] = 0.5 * costs["bce-mass03-anchors"] + 0.5 * costs["overseec"]
    for m, c in costs.items():
        save(c, out / f"cost_{name}_{m}.png", "magma", 0, 1)

    # 2. Route panels for selected drives, cropped.
    info = {}
    for name, t, crop in [("scene-0035", 5, (378, 785, 624, 1024)), ("scene-0112", 14, (579, 984, 267, 672)),
                          ("scene-0043", 0, None)]:
        sp = Path(a.scenes) / f"{name}.npz"
        sc = load_scene(sp)
        valid, meta = sc["valid"], sc["meta"]
        to_px = inverse(meta["terrain_transform"])
        human = densify(np.array([to_px(x, y)[::-1] for x, y in meta["trajectories"][t]["coordinates"]]))
        s, g = sc["endpoints"][t].astype(int)
        costs = {m: load_cost(Path(a.costmaps) / m, name, valid) for m in methods}
        costs["fused"] = 0.5 * costs["bce-mass03-anchors"] + 0.5 * costs["overseec"]
        paths = {m: plan(planning_cost(c, valid, .01), s, g) for m, c in costs.items()}
        if crop is None:
            pts = np.vstack([human] + list(paths.values()))
            (r0, c0), (r1, c1) = pts.min(0), pts.max(0)
            half = max(r1 - r0, c1 - c0) / 2 + 60
            cr, cc = (r0 + r1) / 2, (c0 + c1) / 2
            crop = tuple(int(v) for v in (max(cr - half, 0), min(cr + half, valid.shape[0]),
                                          max(cc - half, 0), min(cc + half, valid.shape[1])))
        r0, r1, c0, c1 = crop
        off = np.array([r0, c0])
        sat = np.transpose(sc["satellite"], (1, 2, 0))
        k = sat.shape[0] // valid.shape[0]
        sat_c = sat[r0 * k:r1 * k, c0 * k:c1 * k][::k, ::k]
        rt = [(paths[m] - off, COL[m]) for m in ["overseec", "fused", "bce-mass03-anchors"]]
        save(sat_c, out / f"route_{name}_t{t}_sat.png", routes=rt, human=human - off, start=s - off, goal=g - off)
        for m in costs:
            save(costs[m][r0:r1, c0:c1], out / f"route_{name}_t{t}_{m}.png", "magma", 0, 1,
                 routes=[(paths[m] - off, COL[m])], human=human - off, start=s - off, goal=g - off)
        info[f"{name}_t{t}"] = {"crop": crop, "scene_id": meta["scene_id"], "size_m": int(r1 - r0)}
    (out / "panels.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
