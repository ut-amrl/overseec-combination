# Results for the OVerSeeC 2 presentation

## Traversability (in isolation): training

Total loss is defined differently per run, so compare runs with the raw terms (every term is computed in every run, even at weight 0). Values at each run's best validation epoch.

| Run | Status | Epochs | Best epoch | Best val loss | raw path | raw mass | raw track | raw trajectory | raw intensity | raw slope | raw height |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Traversability (BCE + 0.3 mass only) | early-stopped | 63 | 5 | 0.0204 | 0.0192 | 0.0038 | 0.2814 | 0.0861 | 0.0875 | 0.0907 | 0.1328 |
| Traversability (ours: BCE + 0.3 mass + anchors) | early-stopped | 60 | 5 | 0.0232 | 0.0195 | 0.0037 | 0.0114 | 0.0316 | 0.0677 | 0.0472 | 0.1025 |
| Traversability (paper loss) | early-stopped | 62 | 5 | 0.0165 | 0.0139 | 0.0056 | 0.0096 | 0.0330 | 0.0664 | 0.0467 | 0.1035 |

Figures: `figures/training/total.png` (train/val loss), `figures/training/terms_<run>.png`. Start/goal prediction panels are in W&B / TensorBoard (val/, goal_demo/).

## Baselines and combination: planned routes vs human drives

Same planner (8-connected Dijkstra, K=1) and the same start/goal for every method, on the held-out test scenes. Mean ± std over drives. Stability: route change when start and goal move up to 10 m (3 trials). Fused = 50/50 average of the two cost maps (weight not tuned).

| Method | n | Frechet to human path (m) ↓ | Length ratio (→1) | Stability (m) ↓ |
|---|---|---|---|---|
| Traversability (ours: BCE + 0.3 mass + anchors) | 359 | 35.7 ± 45.4 | 1.04 ± 0.21 | 1.3 ± 4.3 |
| OVerSeeC | 359 | 66.9 ± 66.1 | 1.08 ± 0.32 | 3.0 ± 5.5 |
| Traversability (paper loss) | 359 | 37.5 ± 47.2 | 1.06 ± 0.24 | 1.4 ± 4.1 |
| Fused (ours + OVerSeeC) | 359 | 47.6 ± 57.6 | 1.03 ± 0.26 | 1.8 ± 4.0 |

Lowest Frechet per trajectory (359 paired): bce-mass03-anchors 134, overseec 30, paper 107, fused-overseec 88


Example figures (drive chosen automatically as the median case for the named method):

- `figures/example_typical_for_bce-mass03-anchors.png`
- `figures/example_typical_for_overseec.png`
- `eval/figures/`: one drive per scene for more examples

## Caveats for the slides

- The metric rewards agreement with human GPS drives, which our model is trained on; OVerSeeC is zero-shot. One fixed prompt, so OVerSeeC's language flexibility is not tested.
- Not comparable to the paper's Table I: K=1 planning (paper: Yen K=4), 199-scene public release (paper: 299), our own test split.
- OVerSeeC prompt files: generated once by Qwen2.5-Coder-14B for the paper's prompt (`combination/prompt/`); the LLM kept the six default classes.
