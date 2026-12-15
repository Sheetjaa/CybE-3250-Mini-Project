# Freeway Drift

**Choose `saved` to watch the pretrained drivers or keep `mini` to try training in a few minutes.** The notebook combines an EfficientNet-B0 neural network (CNN) that learns from recorded driving with a reinforcement learning policy (PPO) that learns in the simulator.

## First run on Linux or macOS

1. Extract the submission into a writable folder. Keep `Freeway Drift - Training and Demo.ipynb`, `install_freeway.sh` and the `Pretrained Models` folder together. Only full training needs `Freeway Drift - Recordings.zip`. Leave it zipped beside the notebook.
2. Open a terminal in that folder and run `bash install_freeway.sh`. You'll need internet access and either `uv` or Python 3 with `venv` and pip. The script sets up Python 3.12, installs dependencies and registers the notebook kernel. The installer doesn't support native Windows PowerShell.
3. Open the notebook in Jupyter or VS Code with the Python and Jupyter extensions. Select **Freeway Drift (Python 3.12)** as the kernel.
4. Find the configuration cell near the top, set `MODE` (for example, `MODE = "saved"`) and choose **Run All**. If you change modes later, restart the kernel and run all cells again.

## Choose a mode

| Mode | What runs | Approximate time after setup |
|---|---|---|
| `saved` | Loads both pretrained drivers without training | 1–2 minutes |
| `mini` (default) | Trains the CNN for one epoch on 24 bundled frames and fine-tunes PPO for 64 decisions | 1–3 minutes |
| `full` | Trains the CNN for five epochs on all 21 sessions and fine-tunes PPO for 50,000 decisions | 3–4.5 hours on a comparable NVIDIA GPU, potentially 8–16 hours or more on CPU |
| `auto` | Selects `full` when recordings are present and `saved` otherwise | Same as the selected mode |

**Before running full mode**, allow roughly 40 GB for the recordings ZIP, extracted data and outputs, plus space for the environment and any outer submission archive. The first run may download ImageNet weights. The original GPU run spent 2 hours 52 minutes on CNN training and validation alone. End-to-end times are estimates.

## When the game starts

The notebook removes temporary models, processed data, logs and replays after the demo ends. To play again, rerun from setup. If you stop early, rerun the project setup cell or shut down the kernel normally to release temporary files. Full mode extracts the ZIP each run unless you supply extracted recordings. The game launches in a random city. Mini and saved use the original pretrained CNN and PPO for gameplay. Mini training results are used only for evaluation. Full launches the newly trained pair. Full continues training the bundled PPO policy in regular traffic. The original specialized recovery scenarios aren't included.

Close the game window to finish the notebook. For a six-second replay inside the notebook, set `INLINE_GAME = True` before running. The notebook also uses replay mode when no desktop display is available.
