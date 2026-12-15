# Freeway Drift

Freeway Drift is a Pygame driving simulator where you can drive through a generated city, watch two trained models share control, or record gameplay to train a new driver. The default desktop demo switches between an EfficientNet-B0 convolutional neural network (CNN) and a reinforcement learning policy trained with Proximal Policy Optimization (PPO).

**The trained models are included.** You can run the demo without downloading recordings or training anything.

## Run the standalone notebook

Download [Freeway Drift – Training and Demo](MiniProjectSubmition/Freeway%20Drift%20-%20Training%20and%20Demo.ipynb) and open it locally in Jupyter or VS Code with a Python 3.12 kernel. Start the kernel in the notebook folder and press **Run All**. Keep the [Pretrained Models folder](MiniProjectSubmition/Pretrained%20Models/) and `install_freeway.sh` beside the notebook. The notebook embeds the simulator, training code and a small sample of real recordings. It restores them in a temporary folder that the final cell removes after the demo. Missing packages and pretrained ImageNet weights may require internet access.

The notebook analyzes the recorded drives, walks through EfficientNet training and evaluation, compares PPO and DQN outputs, and runs a small PPO training exercise on a copy of the actor. It finishes with a hybrid game window or an inline replay on a headless machine.

| First cell setting | CNN pipeline |
| --- | --- |
| `MODE = "mini"` (default) | Process 24 embedded frames, train for one epoch and evaluate. |
| `MODE = "full"` | Train for five epochs on the 21 sessions and evaluate the new CNN. |
| `MODE = "auto"` | Run full training if the recordings are available, otherwise use the submitted checkpoint and results. |
| `MODE = "saved"` | Inspect the original results and skip CNN retraining. |

Mini and saved launch the pretrained CNN and PPO. Mini training results are temporary and used only for evaluation. Full launches the newly trained pair.

For full training, put **Freeway Drift - Recordings.zip** next to the notebook or supply the extracted sessions under `recordings/` or `Freeway-Drift/recordings/`. The separate archive is about 17 GiB and requires additional space to extract. The notebook accepts a custom recordings directory in its first cell.

## Install and play

Run these commands from the repository root with Python 3.12 and uv. The lockfile targets Linux x86-64. The PyTorch extra installs the CUDA 12.8 build, and the game can run inference on CPU.

```bash
uv sync --locked --extra pytorch
uv run --locked --extra pytorch python Freeway-Drift/game.py
```

## Choose a driving mode

Append these flags to the game command above.

| Flags | Who drives? |
| --- | --- |
| No flags on desktop, or `--hybrid` | PPO starts and shares control with EfficientNet throughout the drive. |
| `--manual` | You drive with WASD or the arrow keys. |
| `--efficientnet` | EfficientNet drives alone. |
| `--manual --recovery` | You drive until the car gets stuck, then PPO temporarily takes over. |
| `--efficientnet --recovery` | EfficientNet drives with the same stuck-only PPO assistance. |

Press **M** to toggle manual control, **F9** to start or stop recording, **R** to reset the car, and **N** to generate a new city. See the [game and recorder guide](Freeway-Drift/PYTHON.md) for the full controls and recording format.

### Run without a display

Select `--hybrid` explicitly for headless runs. This example runs 120 simulation steps on CPU and fixes the city seed so you can revisit the same layout.

```bash
.venv/bin/python Freeway-Drift/game.py --hybrid --headless --steps 120 --device cpu --seed 8224
```

The game selects the latest EfficientNet run by default. To use the submitted model after training another one, add `--checkpoint runs/efficientnet_b0/20261210_184739_793619/final.pt` alongside `--hybrid` or `--efficientnet`.

## How the models work together

- **EfficientNet-B0** learns from recorded driving through behavioral cloning. It combines a screenshot with structured world observations to predict four controls independently — left, right, accelerate, and brake.
- **[Recovery PPO](Freeway-Drift/rl/models/ppo/recovery.pt)** uses 37 features to choose among nine actions. In hybrid mode it can drive on open roads. In recovery mode it intervenes only when the car stops making progress and shows signs of obstruction.
- **[DQN](Freeway-Drift/rl/models/dqn/renewable.pt)** is a saved Deep Q-Network for offline evaluation. The game never selects it during play.

In hybrid mode, one model controls the entire car at a time. A handoff normally requires a confidence lead of more than eight percentage points and at least half a second since the last switch. PPO takes over immediately if the CNN prediction is missing or more than half a second old. Confidence measures how far control scores are from their decision thresholds. It does not predict whether the car will avoid a collision.

See [hybrid switching](HYBRID_SWITCHING.md) for timing rules and confidence calculations, or [PPO deployment](Freeway-Drift/rl/README.md) for recovery triggers, release conditions, and checkpoint checks.

## Train and evaluate EfficientNet

The [training pipeline guide](TRAINING_PIPELINE.md) explains the dataset, network architecture, and evaluation. The commands below train the CNN from the repository.

### Prepare the recordings

The recorder writes session metadata, inputs, screenshots, and matching world observations under `Freeway-Drift/recordings/`. Start a new recording with `--record` or toggle recording in the game with **F9**.

For command-line training, extract the separate recordings archive at the repository root so the 21 automatically collected sessions are under `Freeway-Drift/recordings/`.

### Train from the command line

Build a linked training dataset in `processed_data/` from the recordings, then train and evaluate:

```bash
uv run --locked --extra pytorch python "CNN Models/process_recordings.py"
uv run --locked --extra pytorch python "CNN Models/efficientnet_b0.py" --no-live-plots
uv run --locked --extra pytorch python "CNN Models/evaluate_efficientnet.py"
```

The export keeps entire sessions together, using seed 42 and a 14-session training / 7-session validation split. The linked export still needs its source recordings. Keep disk space available for the extracted per-frame metadata. Training defaults to five epochs, batch size 8, AdamW at a learning rate of 0.0001, and pretrained ImageNet weights. The first training run may download those weights. Use `--device cpu` to force CPU or `--no-pretrained` to start with random weights. Training writes a new timestamped directory.

### Submitted EfficientNet results

[Run 20261210_184739_793619](runs/efficientnet_b0/20261210_184739_793619) includes the original checkpoint, training configuration, history, thresholds, and plots. It trained on 32,690 frames and validated on 14,401 frames. The final epoch reached 82.50% per-action accuracy and 52.32% exact match at a threshold of 0.5. With thresholds tuned on the validation split, those values were 85.37% and 59.37%. Exact match requires all four predictions to be correct. No independent test split was used.

The submitted run used partial recoveries for two sessions. The local recordings contain more complete copies of those sessions, so exporting them as supplied gives the same session split with additional frames. Use the saved run history for the submitted model's original validation results.

## Run the RL deployment tests

From the repository root after installation, run the tests in the game directory.

```bash
(cd Freeway-Drift && ../.venv/bin/python -B -m unittest discover -s rl/tests)
```
