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
- On the final epoch, use its validation pass to select a separate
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

All four CNNs automatically use the NVIDIA GPU when CUDA is available, and
otherwise use the CPU. Startup prints the selected device and GPU name; each
run records the actual device in `config.json`. Training and validation use the
same device. Use `--device cuda` to require GPU execution or `--device cpu` to
force CPU execution:

```bash
../.venv/bin/python "CNN Models/efficientnet_b0.py" --device cuda
```

If GPU memory runs out, reduce `--batch-size` (for example, `--batch-size 4`).

The scripts load the existing `processed_full_actions_recovered` export.
They never export data, scan source recordings, recover recordings, or run a
full per-frame preflight. A missing/incompatible export produces a clear error
rather than starting preprocessing. Startup reads the saved manifest once,
loads the schema/model, and starts training. Images and world data are read
batch by batch when used.

## Lab-style training and validation

Each of the five epochs trains all batches, saves `final.pt`, then validates
with `model.eval()` and gradients disabled. The checkpoint is updated with
validation metrics afterward; if validation fails, the trained weights remain saved.
The prepared session assignments are preserved; scripts do not resplit the data.

Like the labs' ProgressBoard, the graph shows two recent batch-window averages
per training epoch, positioned at the mean batch position of each window, and
one full validation average at each integer epoch. Plot averages are weighted by
sample count, including a smaller last batch. Full-epoch training metrics remain
in `history.json`. The first-batch spikes caused by restarting cumulative graph
averages are removed. Ordinary batch variation can still appear.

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

### Explore the driving dataset and saved runs

From the workspace root (`MasterFile`), run:

```bash
.venv/bin/python "CybE-3250-Mini-Project/CNN Models/visualize_data.py"
```

From the project root, use:

```bash
../.venv/bin/python "CNN Models/visualize_data.py"
```

The script creates a new `visualizations/<timestamp>/` directory. Open its
`index.html` in a browser to browse the graphs, or use the individual PNGs in
your report. CSV tables and `summary.json` provide the plotted data and scope.
No training, recording repair, or dataset export is performed.

Inspired by Labs 01–05, the report includes:

- Action counts and prevalence, split sizes, session sizes and action rates.
- Action combinations (including idle), co-occurrence, correlations, and the
  number of simultaneous actions.
- Labeled screenshot examples, world-feature distributions and correlations,
  speed by action, obstacle coverage, position density, and session speed plots.
- Learning curves for each saved run, validation precision/recall/F1/accuracy,
  binary confusion matrices, calibrated thresholds when available, and an F1
  comparison across runs.

Counts use every frame in the configured prepared export. World plots use a
reproducible random sample of up to 2,000 frames; use `--metadata-samples 0`
to read all world files, or `--skip-world` for a faster report. The export
does not include excluded or unprocessed recordings. Missing example images
and unreadable sampled metadata are reported. Whole-world reads can be slow.

`--data PATH` and `--runs PATH` select other exports or saved run directories;
`--output PATH` selects a new report folder. Existing output folders are
rejected to preserve earlier reports. `--seed` controls random sampling.

Validation curves contain only evaluated epochs. Calibrated scores are tuning
scores on validation, and comparisons across runs may involve different
datasets or training settings. Undefined scores remain blank, not zero.
Position density pools coordinates from potentially different cities; speed
is in simulation world units per second, not km/h. Collision histograms show
cumulative counters rather than event rates.

Each Run creates a new `runs/<model_name>/<timestamp>/` directory and preserves
previous runs. It contains:

- `final.pt`: the epoch-5 model, optimizer state, metadata schema, action order,
  prediction threshold, configuration, and metrics. It is saved before final
  validation and updated afterward with the validation result. If validation
  fails, the pre-validation trained checkpoint is retained.
- `config.json`: the actual run settings, dataset summary, validation schedule,
  and per-action majority baseline.
- `history.json`: one training and validation entry per epoch. Validation is
  temporarily `null` while that epoch is being evaluated.
- `training_curves.png`: two training window averages and one validation
  average per epoch, for both loss and per-action accuracy.
- `confusion_matrix.png`: four binary confusion matrices for training and four
  for final validation. Training counts come from predictions collected during
  the final training epoch while weights were being updated.

Validation runs after every epoch; the trainer does not select an epoch by
validation loss or write a new `best.pt`. Earlier runs' best checkpoints and
plots are preserved. Checkpoint writes use a temporary file and replace the
previous trained checkpoint only when the write succeeds.

Per-action accuracy is the fraction of correct pressed/not-pressed decisions
across the four actions. Exact-match accuracy requires all four actions to be
correct for a frame. Metrics also include per-action precision, recall, F1,
and positive/negative support. Confusion matrix rows are actual states and
columns are predicted states; each cell shows a count and row percentage.
Absent rows display `n/a`.

`--log-every 8` controls terminal logging; first/last batches and approximately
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
