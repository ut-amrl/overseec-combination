"""Collect everything the slides need into one folder with a RESULTS.md.

  python report.py --runs runs/train --eval runs/results/<time>/eval --scenes runs/scenes/scenes \
      --costmaps runs/costmaps --out runs/results/<time>

Writes training curves (plot_training.py), a per-run training table, the comparison table
(from evaluate_costmaps.py), example figures (slide_figure.py) and RESULTS.md that ties them
to the presentation slides.
"""
import argparse
import csv
import json
from pathlib import Path

LABELS = {
    "bce-mass03-anchors": "Traversability (ours: BCE + 0.3 mass + anchors)",
    "paper": "Traversability (paper loss)",
    "bce-mass03": "Traversability (BCE + 0.3 mass only)",
    "overseec": "OVerSeeC",
    "sam3-overseec": "SAM 3 + OVerSeeC",
    "fused-overseec": "Fused (ours + OVerSeeC)",
    "fused-sam3-overseec": "Fused (ours + SAM 3 + OVerSeeC)",
}
SHORT = {"bce-mass03-anchors": "Traversability (ours)", "paper": "Traversability (paper loss)",
         "overseec": "OVerSeeC", "sam3-overseec": "SAM 3 + OVerSeeC"}
TERMS = ("path", "mass", "track", "trajectory", "intensity", "slope", "height")


def training_rows(runs_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    rows = []
    for name in ("bce-mass03", "bce-mass03-anchors", "paper"):
        run = Path(runs_dir) / name
        if not (run / "tensorboard").is_dir():
            continue
        e = EventAccumulator(str(run / "tensorboard" / "run"), size_guidance={"scalars": 0}).Reload()
        tags = e.Tags()["scalars"]
        val = e.Scalars("val/loss") if "val/loss" in tags else []
        if not val:
            continue
        best = min(range(len(val)), key=lambda i: val[i].value)
        step = val[best].step
        raw = {}
        for term in TERMS:
            tag = f"val/{term}"
            if tag in tags:
                match = [x.value for x in e.Scalars(tag) if x.step == step]
                raw[term] = match[0] if match else float("nan")
        result = run / "result.json"
        status = "early-stopped" if result.is_file() and json.loads(result.read_text()).get("early_stopped") \
            else ("finished" if result.is_file() else "still training")
        loss = json.loads((run / "train-run.json").read_text())["signature"]["loss"]
        rows.append({"run": name, "epochs": len(val), "best_epoch": best + 1, "best_val_loss": val[best].value,
                     "status": status, "loss": loss, **{f"raw_{k}": v for k, v in raw.items()}})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--scenes", required=True)
    p.add_argument("--costmaps", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    # Training curves and table.
    import plot_training
    runs = [f"{n}={Path(args.runs) / n}" for n in ("bce-mass03", "bce-mass03-anchors", "paper")
            if (Path(args.runs) / n / "tensorboard").is_dir()]
    plot_training.main(sum((["--run", r] for r in runs), []) + ["--out", str(out / "figures" / "training")])
    train = training_rows(args.runs)

    # Example figures: every available costmap, one typical drive per learned method + OVerSeeC.
    import slide_figure
    costmaps = Path(args.costmaps)
    present = [n for n in ("bce-mass03-anchors", "paper", "overseec", "sam3-overseec") if (costmaps / n).is_dir()]
    method_args = sum((["--method", f"{SHORT[n]}={costmaps / n}"] for n in present), [])
    fuse_args = []
    for other in ("overseec", "sam3-overseec"):
        if other in present and "bce-mass03-anchors" in present:
            fuse_args += ["--fuse", f"Fused (ours + {SHORT[other]})={SHORT['bce-mass03-anchors']}:0.5,{SHORT[other]}:0.5"]
    examples = []
    for key in [k for k in ("bce-mass03-anchors", "overseec") if k in present]:
        target = out / "figures" / f"example_typical_for_{key}.png"
        slide_figure.main(method_args + fuse_args + ["--scenes", args.scenes, "--eval", args.eval,
                                                     "--eval-key", key, "--out", str(target)])
        examples.append(target)

    summary = (Path(args.eval) / "summary.md").read_text()
    settings = json.loads((Path(args.eval) / "summary.json").read_text())["settings"]
    for key, label in LABELS.items():
        summary = summary.replace(f"| {key} |", f"| {label} |")
    lines = ["# Results for the OVerSeeC 2 presentation", ""]
    lines += ["## Traversability (in isolation): training", "",
              "Total loss is defined differently per run, so compare runs with the raw terms "
              "(every term is computed in every run, even at weight 0). Values at each run's best "
              "validation epoch.", "",
              "| Run | Status | Epochs | Best epoch | Best val loss | " + " | ".join(f"raw {t}" for t in TERMS) + " |",
              "|---|---|---|---|---|" + "---|" * len(TERMS)]
    for r in train:
        lines.append(f"| {LABELS.get(r['run'], r['run'])} | {r['status']} | {r['epochs']} | {r['best_epoch']} | "
                     f"{r['best_val_loss']:.4f} | " + " | ".join(f"{r.get('raw_' + t, float('nan')):.4f}" for t in TERMS) + " |")
    lines += ["", "Figures: `figures/training/total.png` (train/val loss), `figures/training/terms_<run>.png`. "
              "Start/goal prediction panels are in W&B / TensorBoard (val/, goal_demo/).", ""]
    lines += ["## Baselines and combination: planned routes vs human drives", "",
              f"Same planner (8-connected Dijkstra, K=1) and the same start/goal for every method, on the "
              f"held-out test scenes. Mean ± std over drives. Stability: route change when start and goal "
              f"move up to {settings['jitter_m']:g} m ({settings['stability_trials']} trials). Fused = 50/50 "
              f"average of the two cost maps (weight not tuned).", "", summary, ""]
    lines += ["Example figures (drive chosen automatically as the median case for the named method):", ""]
    lines += [f"- `figures/{e.name}`" for e in examples]
    lines += ["- `eval/figures/`: one drive per scene for more examples", "",
              "## Caveats for the slides", "",
              "- The metric rewards agreement with human GPS drives, which our model is trained on; "
              "OVerSeeC is zero-shot. One fixed prompt, so OVerSeeC's language flexibility is not tested.",
              "- Not comparable to the paper's Table I: K=1 planning (paper: Yen K=4), 199-scene public "
              "release (paper: 299), our own test split.",
              "- OVerSeeC prompt files: generated once by Qwen2.5-Coder-14B for the paper's prompt "
              "(`combination/prompt/`); the LLM kept the six default classes.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))
    with (out / "training.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in train[0] if k != "loss"] if train else ["run"])
        writer.writeheader()
        writer.writerows([{k: v for k, v in r.items() if k != "loss"} for r in train])
    print(f"wrote {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
