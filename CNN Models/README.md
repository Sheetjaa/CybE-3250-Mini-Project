# Train the CNNs on the prepared driving dataset

For the detailed manual collection, processing, architecture, and training walkthrough,
see [From manual driving recordings to trained CNN models](../DATA_COLLECTION_TO_TRAINING.md).

Open `efficientnet_b0.py`, `resnet18.py`, `mobilenetv3.py`, or `convnext_tiny.py`
and click **Run Python File**. All four use the same training loop and graphs.
The workspace VS Code launch menu also has a training entry for each model.

## EfficientNet driving improvements

Run `efficientnet_b0.py` as before. New EfficientNet runs automatically:

- Weight positive actions by `negative / positive` counts from the training
  manifest, bounded to 1–20, so rare braking examples have more influence.
- Exclude frame/time, segment, RNG state, collision count, city seeds and current
  steering from metadata. The filtered schema is saved with the checkpoint and
  reused by the game. Existing exports can be reused without preprocessing.
- After all training epochs, use the single validation pass to select a separate
  threshold for each action by F1 over 0.05–0.95. Save `thresholds.json` and the
  thresholds in `final.pt`. The game applies them automatically. A CLI
  `--threshold` overrides all four for experiments.

`history.json` retains fixed-0.5 metrics and adds `val.calibrated` metrics.
Calibrated scores use the same validation data that selected the thresholds;
they are tuning scores, not independent test results. Other CNN training defaults
are unchanged. Old checkpoints still use their saved scalar threshold.

From the project root, train and then check recorded frames through the same
preprocessing, metadata encoder and prediction path used by the game:

```bash
../.venv/bin/python "CNN Models/efficientnet_b0.py"
../.venv/bin/python "CNN Models/evaluate_efficientnet.py" --limit 200
```

The evaluator selects the latest checkpoint by default. Use `--checkpoint PATH`
to select a run, `--limit 0` for all validation frames, and `--output PATH` for a
JSON report. This measures recorded-frame prediction, not driving performance.
In the game, press **M** for model control; the HUD shows each action's
`probability/threshold` to help explain hesitation, steering and braking.

Recovery examples still need to be recorded: use **F9** to record manual driving,
including starts, braking before corners, and recovery from off-center positions.
Stop recording with **F9**. Prepare a new export separately when adding those
sessions; training does not scan or rebuild the dataset. Use fresh held-out city
seeds to check collisions, stalls and distance traveled after retraining. These
training changes do not guarantee successful closed-loop driving.

All four CNNs train on the CPU. Startup prints `Using device: cpu`, and each
run records `"device": "cpu"` in `config.json`. No GPU setup is required.

The scripts load the existing `processed_full_actions_recovered` export.
They never export data, scan source recordings, recover recordings, or run a
full per-frame preflight. A missing/incompatible export produces a clear error
rather than starting preprocessing. Startup reads the saved manifest once,
loads the schema/model, and starts training. Images and world data are read
batch by batch when used.

## Five training epochs, then one validation pass

Each Run performs this sequence:

1. Train every batch in training epoch 1.
2. Repeat for training epochs 2 through 5, updating weights throughout.
3. Save the trained model as `final.pt` before evaluating validation data.
4. Run one full validation pass with `model.eval()` and gradients disabled.
5. Save final validation metrics, curves, confusion matrices, and checkpoint.

Validation does not run between training epochs. The current prepared export
has 32,690 training frames from 14 sessions and 14,401 validation frames from
7 sessions. These saved session assignments are preserved; scripts do not
resplit the data.

Training follows the labs' batch update pattern: switch to training mode,
clear gradients, compute loss, backpropagate, and update with the optimizer.
Loss/accuracy accumulate by sample count. This configuration defers validation
until all requested training epochs are finished.

Shared defaults are in `CNN Models/training_config.json`: **5 epochs**, batch
size 8, AdamW learning rate `1e-4`, seed 42, and pretrained ImageNet weights.
Preprocessing settings retained for separate data utilities are not used by
CNN startup. Edit the training settings or override them on the command line:

```bash
python -u "CNN Models/efficientnet_b0.py"
python -u "CNN Models/resnet18.py"
python -u "CNN Models/mobilenetv3.py"
python -u "CNN Models/convnext_tiny.py"
```

Use the workspace PyTorch environment (`../.venv/bin/python` from the project
root). `--data PATH` selects another existing version 3 export. `--epochs`,
`--batch-size`, `--lr`, `--no-pretrained`, `--output`, and `--no-live-plots` remain
available. No training command performs data preparation, including when the
configured export is absent. Data utilities remain available separately in
`process_recordings.py` and `repair_recordings.py`.

## Independent driving actions

Images and full world observations are model inputs. Recorded keys are the
four independent binary targets, in this fixed order:

| Output | Action | Keys |
| --- | --- | --- |
| 0 | left | A or Left Arrow |
| 1 | right | D or Right Arrow |
| 2 | accelerate | W or Up Arrow |
| 3 | brake/reverse | S or Down Arrow |

W+A produces `[1, 0, 1, 0]`: both acceleration and left are active. Up+Right
produces `[0, 1, 1, 0]`. Steering while braking is represented; idle is
`[0, 0, 0, 0]`. Aliases are deduplicated. Handbrake/unknown-key frames were
excluded during export because these four outputs cannot represent them.

Models return four raw logits. Training uses binary cross-entropy with logits;
inference uses `torch.sigmoid(logits) >= 0.5` independently for each action.
The earlier six-class exports/checkpoints are incompatible and are left intact.

## Graphs and saved results

Each Run creates a new `runs/<model_name>/<timestamp>/` directory and preserves
previous runs. It contains:

- `final.pt`: the epoch-5 model, optimizer state, metadata schema, action order,
  prediction threshold, configuration, and metrics. It is saved before final
  validation and updated afterward with the validation result. If validation
  fails, the pre-validation trained checkpoint is retained.
- `config.json`: the actual run settings, dataset summary, validation schedule,
  and per-action majority baseline.
- `history.json`: five training entries; validation is `null` until the last
  entry receives the final validation result. It updates after every epoch.
- `training_curves.png`: running training loss and per-action accuracy across
  epochs, plus a single final validation point at epoch 5. There is no fabricated
  validation curve for epochs that were not evaluated.
- `confusion_matrix.png`: four binary confusion matrices for training and four
  for final validation. Training counts come from predictions collected during
  the final training epoch while weights were being updated.

There is one final model evaluation; the trainer does not select an epoch by
validation loss or write a new `best.pt`. Earlier runs' best checkpoints and
plots are preserved. Checkpoint writes use a temporary file and replace the
previous trained checkpoint only when the write succeeds.

Per-action accuracy is the fraction of correct pressed/not-pressed decisions
across the four actions. Exact-match accuracy requires all four actions to be
correct for a frame. Metrics also include per-action precision, recall, F1,
and positive/negative support. Confusion matrix rows are actual states and
columns are predicted states; each cell shows a count and row percentage.
Absent rows display `n/a`.

`--log-every 8` controls batch refreshes; first/last batches and approximately
five-second intervals also print progress. Loss, accuracy, elapsed time, and ETA
appear in the terminal. Graphs appear inline in Jupyter or in windows with a
graphical Matplotlib backend. Headless runs save updating PNGs instead. Close
plot windows when training is complete to return to the terminal.

## Prepared data details

The export includes `manifest.jsonl`, `summary.json`, `metadata_schema.json`,
and image/world pairs for the saved splits. Normal startup loads this index
once and checks its action format/counts without opening all frame files.
PNG links retain original resolution; each batch converts RGB, resizes to
224x224 with bilinear interpolation, and applies ImageNet normalization.
Unchanged metadata files and original images are hard-linked to avoid another
full disk copy. Treat linked files as read-only. Cross-filesystem references
must remain available if hard links were unavailable during export.

Metadata retains full world objects, city roads/blocks/districts, and
context/car/camera/scene state. Targets (`keys_held`, `actions`) and recorder
bookkeeping are excluded from model inputs. The schema was fitted only on the
saved training sessions. Numeric fields use signed `log1p` and presence flags;
strings use embeddings and per-field vocabularies. Unseen strings map to an
unknown token; unseen non-null field paths and type changes raise errors.
Entity lists pad within each batch with masks and no object cutoff.

Two damaged recordings have explicit partial recoveries: 1,490 verified rows
from `drive-1796266228846401238-4b2559`, and one exactly matched saved snapshot
from `drive-1796267796926874569-411362`. Their damaged originals remain intact.
See `recording_recovery_report.json` for hashes, provenance, and unrecoverable
frame counts. No recovery code runs when a CNN script is launched.

Model calls are `model(images, metadata)`. Targets are float tensors `[N, 4]`.
For inference, build the chosen architecture with the checkpoint's metadata
schema, load `model_state`, call `model.eval()`, reuse the image transform,
and threshold sigmoid probabilities under `torch.inference_mode()`.

Run the setup/metrics/plot checks without training a real model:

```bash
python -m unittest discover -s "CNN Models" -p "test_*.py"
```
