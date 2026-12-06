# Freeway Drift — Python version

See [the flowcharts and code guide](HOW_IT_WORKS.md) for how the game loop,
city generation, driving, rendering, relative coordinates and recordings work.
The main chart is also available as [Mermaid source](game-flow.mmd).

Run `python game.py` for manual play or `python game.py --bot` for the basic bot.
Install dependencies with `python -m pip install -r requirements.txt`.

To drive with the trained EfficientNet-B0 model, run from this directory:

During normal manual play (`python game.py`), press **M** to load the latest
trained EfficientNet and hand it control. Press **M** again to return to manual
driving. The HUD shows **MODEL** while it controls the car. The model loads once,
on first use. You can also start directly in model control:

```bash
python game.py --efficientnet
```

This selects the latest `../runs/efficientnet_b0/*/final.pt` checkpoint. To select
a specific run or test without opening a window:

```bash
python game.py --efficientnet --checkpoint ../runs/efficientnet_b0/20261204_203620_130002/final.pt
python game.py --efficientnet --headless --steps 600 --seed 8224
```

Use the project Python environment with PyTorch, torchvision, Pillow and pygame-ce
installed (the project's `pytorch` extra supplies PyTorch and torchvision).
Inference uses the training image transform and the checkpoint's full-world metadata
schema. It renders the scene even when headless, without adding the HUD to the
model input. Four independent predictions control left, right, acceleration and
braking; opposing steering predictions cancel as they do on the keyboard.
New checkpoints save a calibrated threshold for each action; older checkpoints
default to their saved scalar threshold (normally 0.5). Override all four with
`--threshold 0.6`. During model control the HUD shows each action's
`probability/threshold`.
`--device auto` selects CUDA when available, otherwise CPU; `--device cpu` forces
CPU and `--threads 4` sets its inference thread count. Inference runs every frame,
so gameplay speed depends on the machine. **B** toggles manual/model control.
Driving quality depends on the trained checkpoint; this policy applies its
predictions directly. The older `best_keypress_model.pt` uses another architecture
and cannot be used with this option.

The default player car is a red Ferrari-inspired sports car with a low body,
dark cockpit, alloy wheels and yellow nose badge. Press **1** to select it
after switching cars. Its driving physics use the original default tuning.

Each launch generates a fresh city with connected streets, varied block sizes,
a perimeter road, downtown towers, industrial warehouses, homes, shops and parks.
The map retains its original 3,100-unit span between outer streets and the same
isometric pastel style. Press **N** for a new city, or **R** to reset the car
on the current map. **N** closes any active recording; **F9** starts a new one.
Use `python game.py --seed 8224` to revisit a particular city. The seed appears
on the HUD and in the terminal, and the generated layout is saved in recordings.

Buildings that obscure the player's car become translucent automatically and
return to full opacity when the car clears them. The effect also appears in
recorded screenshots; collision footprints and scene labels stay the same.

The Python recorder pairs each saved screenshot with the inputs and complete world
state for that frame. Headless recordings without rendering save every simulation frame.
In observations and recordings, `car.relative_position` is `(0, 0)` and every
object's `relative_position` uses X forward and Y right from the car's center.
See [PYTHON.md](PYTHON.md) for controls, the recording schema, headless mode and
the ML policy interface in `bot.py`.

The Pygame renderer caches road scenery in a viewport-sized surface with a
128-pixel gutter, rebuilding it when the camera reaches the gutter. It sorts
only visible objects and reuses HUD text and color shading. Complete world
observations and recording labels still include off-screen objects.

To measure performance on your machine, run `python benchmark.py --frames 600`.
This includes observations, world rendering, bot decisions and physics, including
initial cache creation; it excludes the display, HUD, recording and the
interactive 60 FPS cap.
Recording speed also depends on PNG encoding and disk throughput.

Run `python -m unittest -v test_python.py` to check simulation, controls, rendering
and recording behavior without opening a window.
