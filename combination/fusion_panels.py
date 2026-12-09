"""Slide panels for the mask-level fusion (M-p10-rep-tree-fill): cost map of scene-0043 and route
crops, with the same crops and colours as slide_panels.py.

  python fusion_panels.py --scenes runs/scenes/scenes --ours runs/costmaps/bce-mass03-anchors \
      --overseec runs/fusion/overseec_grid --canopy-cache runs/fusion/canopy --out runs/results/slide_panels
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion_sweep as fs  # noqa: E402
from evaluate_costmaps import densify, inverse, plan, planning_cost  # noqa: E402
from slide_panels import save  # noqa: E402

COL = {"ours": "#C4561A", "overseec": "#2F6DB5", "fusion": "#2E9A86"}
RULE = "M-p10-rep-tree-fill"


def main():
    p = argparse.ArgumentParser()
    for k in ("scenes", "ours", "overseec", "canopy_cache", "out"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--extra", nargs="*", default=[], help="more drives as scene-XXXX:t, auto-cropped")
    a = p.parse_args()
    a.laz_dir = None
    out = Path(a.out)
    crops = json.loads((out / "panels.json").read_text())
    R = fs.rules()
    jobs = ([] if a.extra else [("scene-0043", 0), ("scene-0035", 5), ("scene-0112", 14)]) + [(n, int(t)) for n, t in (x.split(":") for x in a.extra)]
    for name, t in jobs:
        sp = Path(a.scenes) / f"{name}.npz"
        scene, meta, valid, _, f = fs.features(sp, a)
        costs = {"ours": f["T"], "overseec": f["O"], "fusion": fs.build(R[RULE], f)}
        if name == "scene-0043" and not a.extra:
            save(costs["fusion"], out / f"cost_{name}_mask.png", "magma", 0, 1)
            save(costs["overseec"], out / f"cost_{name}_ovsgrid.png", "magma", 0, 1)
        to_px = inverse(meta["terrain_transform"])
        human = densify(np.array([to_px(x, y)[::-1] for x, y in meta["trajectories"][t]["coordinates"]]))
        s, g = scene["endpoints"][t].astype(int)
        paths = {m: plan(planning_cost(c, valid, .01), s, g) for m, c in costs.items()}
        if f"{name}_t{t}" in crops:
            r0, r1, c0, c1 = crops[f"{name}_t{t}"]["crop"]
        else:
            pts = np.vstack([human] + list(paths.values()))
            (a0, b0), (a1, b1) = pts.min(0), pts.max(0)
            half = max(a1 - a0, b1 - b0) / 2 + 40
            cr, cc = (a0 + a1) / 2, (b0 + b1) / 2
            r0, r1 = int(max(cr - half, 0)), int(min(cr + half, valid.shape[0]))
            c0, c1 = int(max(cc - half, 0)), int(min(cc + half, valid.shape[1]))
            print(name, t, "crop", (r0, r1, c0, c1), "size_m", r1 - r0)
        off = np.array([r0, c0])
        sat = np.transpose(scene["satellite"], (1, 2, 0))
        k = sat.shape[0] // valid.shape[0]
        sat_c = sat[r0 * k:r1 * k, c0 * k:c1 * k][::k, ::k]
        rt = [(paths[m] - off, COL[m]) for m in ["overseec", "fusion", "ours"]]
        save(sat_c, out / f"route_{name}_t{t}_sat_mask.png", routes=rt, human=human - off, start=s - off, goal=g - off)
        save(costs["fusion"][r0:r1, c0:c1], out / f"route_{name}_t{t}_mask.png", "magma", 0, 1,
             routes=[(paths["fusion"] - off, COL["fusion"])], human=human - off, start=s - off, goal=g - off)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
