"""Loss-curve figures from one or more traversability training runs (TensorBoard logs).

  python plot_training.py --run bce-mass03=runs/train/bce-mass03 \
      --run anchors=runs/train/bce-mass03-anchors --out figures/
Writes total.png (train/val loss), terms_<run>.png (every weighted loss term) and
curves.csv. Reads <run>/tensorboard/run.
"""
import argparse
import csv
from pathlib import Path


def scalars(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(Path(run) / "tensorboard" / "run"), size_guidance={"scalars": 0}).Reload()
    return {tag: [(e.step, e.value) for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def by_epoch(series, epochs):
    """Map step-indexed epoch metrics onto epoch numbers using the logged 'epoch' scalar."""
    lookup = {step: int(value) for step, value in epochs}
    return [(lookup.get(step, i), value) for i, (step, value) in enumerate(series)]


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {k: scalars(v) for k, v in (r.split("=", 1) for r in args.run)}
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, (name, s) in enumerate(runs.items()):
        epochs = s.get("epoch", [])
        for tag, style in (("train/loss_epoch", "--"), ("val/loss", "-")):
            if tag in s:
                pts = by_epoch(s[tag], epochs)
                ax.plot([e for e, _ in pts], [v for _, v in pts], style, color=f"C{k}", label=f"{name} {tag.split('/')[0]}")
                rows += [{"run": name, "tag": tag, "epoch": e, "value": v} for e, v in pts]
    ax.set_xlabel("epoch")
    ax.set_ylabel("total loss")
    ax.set_title("Training and validation loss")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "total.png", dpi=130)
    plt.close(fig)
    for name, s in runs.items():
        terms = sorted(t for t in s if t.startswith("val/weighted_") and max(v for _, v in s[t]) > 0)
        if not terms:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for tag in terms:
            pts = by_epoch(s[tag], s.get("epoch", []))
            ax.plot([e for e, _ in pts], [v for _, v in pts], label=tag.removeprefix("val/weighted_"))
            rows += [{"run": name, "tag": tag, "epoch": e, "value": v} for e, v in pts]
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("weighted validation loss term")
        ax.set_title(f"{name}: loss terms")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(out / f"terms_{name}.png", dpi=130)
        plt.close(fig)
    with (out / "curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "tag", "epoch", "value"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}/total.png, per-run term plots and curves.csv")


if __name__ == "__main__":
    main()
