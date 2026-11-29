# Submarine Camouflage Challenge

This is a course-level game-like proof-of-concept demo, not a real submarine deployment system.

## Run

Step 1: start the local Python inference API from the project root.

```bash
python src/game_api.py
```

Step 2: open the Godot project.

```text
game/godot_submarine_game/project.godot
```

Step 3: run `scenes/Main.tscn` in Godot 4.x.

## Controls

- `A / D` or `Left / Right`: move horizontally
- `W / S` or `Up / Down`: move vertically
- `Space`: capture/analyze the current background and apply camouflage
- `B`: switch underwater background
- `R`: reset submarine camouflage

## Architecture

The Godot frontend sends the current background image path to:

```text
POST http://127.0.0.1:8000/analyze
```

The Python backend runs classification, generates the top-1 and probability-blended camouflage patterns, renders a camouflaged submarine image, and writes outputs into `shared/`.

The first version sends the current background path instead of a live viewport screenshot. This keeps the prototype stable and can be upgraded later by saving the viewport to `shared/current_capture.png` and sending that path.
