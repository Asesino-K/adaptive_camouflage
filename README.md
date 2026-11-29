# Adaptive Camouflage Pattern Generation System

A cuttlefish-inspired adaptive camouflage system.

## Game frontends

Two playable demos built on this system:

- Godot 4.x: `game/godot_submarine_game` — open `project.godot` and run `scenes/Main.tscn`. Talks to the Python backend (`src/game_api.py`, `POST /analyze` on `http://127.0.0.1:8000`). See its [README](game/godot_submarine_game/README.md).
- Swift / SpriteKit: `SubmarineCamouflageGame` — open `SubmarineCamouflageGame.xcodeproj`.

## Main Pipeline

1. Read underwater background image
2. Preprocess image
3. Extract color, edge and texture features
4. Classify environment type
5. Select camouflage strategy
6. Generate camouflage pattern
7. Evaluate and visualize results

## Categories

- sand
- rock
- seaweed
- open_water
- coral

## Optimization Modules

### Adaptive Confidence-aware Blending

The Web Demo now supports two blending modes:

- Manual Top-k: keep the original fixed top-k blending control.
- Adaptive Confidence-aware: automatically selects top-k and temperature from
  top-1 confidence.

Rules:

- high confidence: `top_k=2`, `temperature=0.6`
- medium confidence: `top_k=3`, `temperature=1.0`
- low confidence: `top_k=4`, `temperature=1.35`

Run the experiment:

```bash
python3 experiments/evaluate_adaptive_blending.py
```

Output:

```text
outputs/adaptive_blending/adaptive_blending_report.md
```

### Uncertainty Detection

The demo computes top-1 confidence, top-2 confidence, margin, entropy, and
normalized entropy. It reports one of:

- Reliable prediction
- Moderately reliable prediction
- Uncertain prediction
- Possible out-of-distribution or mixed scene

Run the experiment:

```bash
python3 experiments/evaluate_uncertainty.py
```

Output:

```text
outputs/uncertainty/uncertainty_report.md
```

### Grad-CAM Attention Metrics

The demo computes attention entropy, high-attention area ratio, center-bias
score, and a focus quality label from the Grad-CAM heatmap. The analysis script
keeps existing Grad-CAM image outputs intact. If torch or pytorch-grad-cam is
unavailable, it writes a skipped report instead of failing.

Run when Grad-CAM dependencies are available:

```bash
python3 experiments/analyze_gradcam_attention.py
```

Output:

```text
outputs/gradcam_attention/gradcam_attention_report.md
```
