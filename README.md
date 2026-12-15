# Freeway Drift

Freeway Drift is a Pygame driving simulator with a recorder and an EfficientNet-B0 driving policy. The policy combines a screenshot with structured world observations and predicts four independent controls: left, right, accelerate, and brake.

## Run the notebook

Extract the submission ZIP to a local folder first. Open [Freeway Drift – Training and Demo](Freeway%20Drift%20-%20Training%20and%20Demo.ipynb) in Jupyter or VS Code with a Python 3.12 kernel. With the recordings extracted, **Run All** prepares the data, trains EfficientNet-B0, displays the results, and launches the game with the new checkpoint. On a headless kernel the demo plays inline.

## Install and play

Run these commands from the repository root with Python 3.12 and uv. The lockfile targets Linux x86-64. The PyTorch extra installs the CUDA 12.8 build, and the game can run inference on CPU.

```bash
uv sync --locked --extra pytorch
uv run --locked --extra pytorch python Freeway-Drift/game.py
```

Desktop play defaults to [confidence switching](HYBRID_SWITCHING.md) between EfficientNet-B0 and recovery PPO. Press **M** to toggle manual driving. Use `--manual` for keyboard control or `--efficientnet` for CNN alone. Add `--recovery` to either for [stuck-only assistance](Freeway-Drift/rl/README.md).

Drive with WASD or the arrow keys. Press **F9** to start or stop recording, **R** to reset the car, and **N** to generate a new city. See the [game and recorder guide](Freeway-Drift/PYTHON.md) for the full controls and recording format.

To start the submitted checkpoint directly:

```bash
uv run --locked --extra pytorch python Freeway-Drift/game.py --efficientnet \
  --checkpoint runs/efficientnet_b0/20261210_184739_793619/final.pt
```

Add `--headless --steps 120 --device cpu --seed 8224` to run it without a window.

## Recordings and training

The recorder writes session metadata, inputs, screenshots, and matching world observations under `Freeway-Drift/recordings/`. Start a new recording with `--record` or toggle recording in the game with **F9**.

The submission ZIP includes all 21 automatically collected sessions (about 17 GiB) in `Freeway-Drift/recordings/`. If you obtained the source from Git, copy the recordings into that directory first. The notebook can install missing packages and download the pretrained ImageNet weights on its first run.

Build a linked training dataset in `processed_data/` from the recordings, then train and evaluate:

```bash
uv run --locked --extra pytorch python "CNN Models/process_recordings.py"
uv run --locked --extra pytorch python "CNN Models/efficientnet_b0.py" --no-live-plots
uv run --locked --extra pytorch python "CNN Models/evaluate_efficientnet.py"
```

The export keeps entire sessions together, using seed 42 and a 14-session training / 7-session validation split. The linked export still needs its source recordings. Keep disk space available for the extracted per-frame metadata. Training defaults to five epochs, batch size 8, AdamW at a learning rate of 0.0001, and pretrained ImageNet weights. The first training run may download those weights. Use `--device cpu` to force CPU or `--no-pretrained` to start with random weights. Training writes a new timestamped directory.

## Submitted run

[Run 20261210_184739_793619](runs/efficientnet_b0/20261210_184739_793619) includes the original checkpoint, training configuration, history, thresholds, and plots. It trained on 32,690 frames and validated on 14,401 frames. The final epoch reached 82.50% per-action accuracy and 52.32% exact match at a threshold of 0.5. With thresholds tuned on the validation split, those values were 85.37% and 59.37%. Exact match requires all four predictions to be correct. No independent test split was used.

The submitted run used partial recoveries for two sessions. The local recordings contain more complete copies of those sessions, so exporting them as supplied gives the same session split with additional frames. Use the saved run history for the submitted model's original validation results.
