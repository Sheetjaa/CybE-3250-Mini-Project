# From manual driving recordings to trained CNN models

This guide explains the complete path from manually collecting a driving session to processing the recorded samples, training the four image-and-world models, and interpreting their outputs. It describes the code currently implemented in this project.

The collection instructions describe manual keyboard driving. The dataset inventory describes the prepared export currently saved in the workspace. These are separate descriptions: the inventory establishes what is stored, rather than establishing the collection history of every older recording.

The current training arrangement is:

- Four independent action outputs: **left, right, accelerate, and brake/reverse**.
- Two model inputs: a screenshot and the matching world observation.
- A saved session split of **14 training sessions and 7 validation sessions**.
- **Five complete training epochs followed by one validation pass** for each model.
- An existing shared dataset; launching a CNN script never starts data preparation.
- A separate timestamped run directory and `final.pt` for every model and every run.

All paths below are relative to the `CybE-3250-Mini-Project` directory unless another location is stated. Dataset counts are a snapshot of `processed_full_actions_recovered/summary.json`; a future export may have different counts.

## Contents

1. [The task and the complete pipeline](#1-the-task-and-the-complete-pipeline)
2. [Collecting a manual driving session](#2-collecting-a-manual-driving-session)
3. [What the recorder saves](#3-what-the-recorder-saves)
4. [Keeping screenshots, state, and targets aligned](#4-keeping-screenshots-state-and-targets-aligned)
5. [Turning held keys into independent action targets](#5-turning-held-keys-into-independent-action-targets)
6. [Processing recordings into a dataset](#6-processing-recordings-into-a-dataset)
7. [Splitting by session](#7-splitting-by-session)
8. [The current dataset and partial recoveries](#8-the-current-dataset-and-partial-recoveries)
9. [Storage, reuse, and disk quota](#9-storage-reuse-and-disk-quota)
10. [Preparing image tensors](#10-preparing-image-tensors)
11. [Preparing world metadata](#11-preparing-world-metadata)
12. [Building batches with variable world sizes](#12-building-batches-with-variable-world-sizes)
13. [The four CNN backbones and the shared model](#13-the-four-cnn-backbones-and-the-shared-model)
14. [Training startup and configuration](#14-training-startup-and-configuration)
15. [What happens inside a training batch](#15-what-happens-inside-a-training-batch)
16. [Five training epochs, then final validation](#16-five-training-epochs-then-final-validation)
17. [Metrics and the majority baseline](#17-metrics-and-the-majority-baseline)
18. [Reading the graphs and confusion matrices](#18-reading-the-graphs-and-confusion-matrices)
19. [Run folders and checkpoints](#19-run-folders-and-checkpoints)
20. [Running the models and loading a checkpoint](#20-running-the-models-and-loading-a-checkpoint)
21. [Interpreting results and troubleshooting](#21-interpreting-results-and-troubleshooting)
22. [Source-code map and verification](#22-source-code-map-and-verification)

## 1. The task and the complete pipeline

The learning task is to predict which driving controls should be held for an observed scene. A sample contains the screenshot and world information that were available when the recorded keyboard decision was made.

For a single sample, the relationship is:

```text
Inputs:
    screenshot of the current scene
    full world observation for that same scene

Target:
    [left, right, accelerate, brake]

Model output:
    four logits, converted into four independent action probabilities
```

The recorded keys are the supervision used to calculate the loss. They are not a third input passed into the model. This separation matters: passing the target keys to the metadata network would allow the model to read the answer rather than learn from the scene.

```mermaid
flowchart TD
    A[Manual driving and held keyboard controls] --> B[Observe current world]
    B --> C[Render current screenshot]
    C --> D[Save screenshot, matching observation, and held keys]
    D --> E[Process and audit recorded rows]
    E --> F[Assign whole sessions to training or validation]
    F --> G[Fit metadata schema using training observations only]
    G --> H[Save the shared prepared dataset]
    H --> I[Load saved index and create batches]
    I --> J[Train one CNN and its metadata branch for five epochs]
    J --> K[Save trained weights]
    K --> L[Run one held-out validation pass]
    L --> M[Save metrics, confusion matrices, and final checkpoint]
```

Data collection and processing create an artifact that all four models can share. Training creates a different learned model for each architecture. The models share data and preprocessing definitions, but they do not share a single trained weight file.

## 2. Collecting a manual driving session

### 2.1 Starting the game

From the project directory, use the workspace Python environment:

```bash
../.venv/bin/python "Freeway-Drift/game.py"
```

To begin recording immediately:

```bash
../.venv/bin/python "Freeway-Drift/game.py" --record
```

The game generates a city and prints its seed. `--seed NUMBER` can be supplied to revisit a particular generated layout. A seed identifies the generated environment; it does not by itself reproduce the player's sequence of key presses.

The collection window defaults to 1100 × 760 pixels. The simulation uses a fixed step of `1/60` second. In the interactive loop, display timing is capped around 60 iterations per wall-clock second, but expensive rendering or recording can slow the application. Consequently, simulated time and wall-clock time are recorded separately.

### 2.2 Controls relevant to collection

| Key | Manual behavior | Recording implication |
| --- | --- | --- |
| W or Up Arrow | Accelerate | Sets the acceleration target when a screenshot is captured. |
| S or Down Arrow | Brake or reverse | Sets the brake/reverse target. |
| A or Left Arrow | Steer left | Sets the left target. |
| D or Right Arrow | Steer right | Sets the right target. |
| Space | Handbrake | Recorded, but samples containing this unsupported control are excluded from the four-action export. |
| F9 | Start or stop a recording | Each new recording has a separate session directory. |
| Escape | Pause or resume | Pausing closes the active recording and clears held controls. |
| R | Reset the car on the current map | Increments the observation's segment; a session can contain multiple segments. |
| N | Generate a new city | Closes the active recording; F9 can begin another session. |
| T | Toggle traffic | Changes the observed environment. |
| 1, 2, or 3 | Select a car profile | Changes vehicle physics and the recorded car/model state. |

Manual collection also pauses and closes the active recording when the window loses focus. This prevents a recording from continuing with stale held-key state after the driver switches windows. Resuming play does not reopen the closed recording; start a new recording when ready.

### 2.3 Sampling cadence and duration

The default screenshot interval is **0.2 simulated seconds**, approximately five captured examples per simulated second. The recorder begins with a screenshot eligible at the session's initial simulation time, then schedules the next capture relative to the last captured time.

The default recording limit is **480 simulated seconds**, or eight simulated minutes. An uninterrupted session at the default interval can contain approximately 2,400 screenshot samples. This is a sampling expectation, not a guarantee that every session has exactly that many usable examples.

Relevant collection options include:

```bash
../.venv/bin/python "Freeway-Drift/game.py" \
  --record --image-interval 0.2 --max-record-seconds 480
```

`--image-interval 0` makes every rendered simulation frame eligible for capture. `--max-record-seconds 0` removes the automatic duration limit. `--recordings PATH` selects the destination directory.

Rendered collection saves one observation and one key sample per captured screenshot. The simulation can still perform several physics steps between screenshots. At the default interval, approximately twelve fixed simulation steps occur between captured examples.

For useful manual data, the recorded situations should include straight acceleration, steering with and without acceleration, braking, and releasing controls. If a control never occurs, its positive behavior cannot be learned from that dataset. Capturing more nearly identical frames is different from capturing more varied driving situations.

## 3. What the recorder saves

Every recording is placed in a directory named using a time-based identifier and a random suffix:

```text
Freeway-Drift/recordings/
└── drive-<time_ns>-<suffix>/
    ├── session.json
    ├── frames.jsonl.gz
    ├── inputs.jsonl
    └── frames/
        ├── 00000000.png
        ├── 00000001.png
        └── ...
```

### 3.1 Session metadata

`session.json` describes the recording as a whole. Its information includes the raw recording schema version, start time, coordinate conventions, screenshot interval, duration limit, initial observation, completion status, and any explicitly excluded object types.

The recorder initially sets `completed` to `false`. When the recorder closes normally through its close method, it writes the final observation, captured row count, image count, stop reason, and `completed: true`. A completed file can reflect a deliberate manual stop or a handled interruption; it does not necessarily mean the eight-minute duration limit was reached.

Session metadata is written through a temporary file and renamed into place. A process or storage failure can still leave missing metadata or a truncated frame stream, which requires separate inspection rather than assuming the recording is usable.

### 3.2 Frame observations

`frames.jsonl.gz` is a gzip-compressed stream of JSON objects, one object per line. JSON Lines allows samples to be written incrementally instead of holding a complete session in memory.

An illustrative, abbreviated row looks like this:

```json
{
  "frame": 120,
  "record_frame": 10,
  "segment": 0,
  "simulation_time_s": 2.0,
  "epoch_ms": 1796000000000.0,
  "elapsed_ms": 2100.0,
  "image": "frames/00000010.png",
  "keys_held": ["a", "w"],
  "controller": "manual",
  "actions": {
    "accelerate": true,
    "brake_reverse": false,
    "steering": -1,
    "handbrake": false
  },
  "car": {"x": 100.0, "y": 50.0, "vx": 20.0, "vy": 0.0},
  "camera": {},
  "scene": {},
  "settings": {},
  "world": {"objects": [], "city": {}}
}
```

This example shows the relationships between fields, not the full real schema. Actual observations contain many more world, car, camera, city, and scene properties.

`frame` is the simulation frame number. `record_frame` counts captured recording rows. They are not interchangeable: the simulation may step several times between recorded images. `segment` distinguishes resets within a session.

### 3.3 Screenshots

The recorder saves lossless PNG images, preserving aspect ratio while fitting within **960 × 540** pixels. It never enlarges a smaller rendered surface. Capture dimensions and source render dimensions are stored separately.

The screenshot is captured from the world-rendering surface before the display overlay is added. The HUD, minimap, and optional detection overlay are therefore not recorded in the training image.

The renderer supplies viewport information and normalized bounding boxes. The recorder adds pixel bounding boxes to copies of the recorded objects using the saved screenshot dimensions. Normalized boxes describe fractions of the source image extent; pixel boxes describe coordinates in the captured PNG.

### 3.4 Input samples

`inputs.jsonl` contains the keyboard/action record associated with each captured image in rendered collection. A sample identifies its recording frame, simulation frame, segment, simulation time, image path, held keys, action values, and timestamps.

The four-action training targets are constructed from `keys_held` in the matching frame row. The input log is useful for auditing and exact recovery checks; the normal exporter does not estimate targets by finding a nearby key event in time.

Input records are flushed as they are written. The frame stream is also flushed periodically and is closed when recording stops. A proper close writes the gzip footer. A file missing that footer may contain some complete recoverable rows without being a complete valid original stream.

## 4. Keeping screenshots, state, and targets aligned

The order of the interactive loop is essential to the learning task:

1. Read the current simulation observation.
2. Render that observation.
3. Construct the manual action from the currently held keys.
4. Save the observation, rendered image, held keys, and action together if capture is due.
5. Apply the action in the next physics step.

The target therefore describes the action chosen **from the recorded observation**. The image is not a later image selected after seeing the result of that action.

The exporter preserves this association using the original recording path, row number, screenshot reference, and raw held keys. It does not pair records by nearest timestamp. Before writing an exported pair, it checks that the image reference and held keys still match the row selected during the initial scan.

Wall-clock timestamps and simulation timestamps have different jobs. Wall time describes when collection occurred; simulation time describes progression of the game. The image/state/target pairing is established by the shared row, not by assuming the clocks advance at the same rate.

This pipeline trains a model on individual observations. It does not stack previous images or train a recurrent sequence model. Current velocity, steering state, and other physical context can be present in the world observation, but the network has no separate persistent memory across batches.

## 5. Turning held keys into independent action targets

### 5.1 Fixed action order

Every target uses this ordering:

```text
index:    0       1          2            3
action:  left   right    accelerate   brake/reverse
```

Arrow keys are canonicalized to their WASD equivalents before targets are created:

| Recorded key | Canonical key | Active output |
| --- | --- | --- |
| A or Left Arrow | `a` | left |
| D or Right Arrow | `d` | right |
| W or Up Arrow | `w` | accelerate |
| S or Down Arrow | `s` | brake |

Each output is independently zero or one. These are multi-label targets, not a single integer class index.

| Held keys | Target `[left, right, accelerate, brake]` |
| --- | --- |
| None | `[0, 0, 0, 0]` |
| W | `[0, 0, 1, 0]` |
| Up Arrow | `[0, 0, 1, 0]` |
| A | `[1, 0, 0, 0]` |
| D | `[0, 1, 0, 0]` |
| W + A | `[1, 0, 1, 0]` |
| Up Arrow + Right Arrow | `[0, 1, 1, 0]` |
| S + A | `[1, 0, 0, 1]` |
| W + Up Arrow | `[0, 0, 1, 0]` |

Using a set of canonical keys deduplicates aliases. Holding W and Up together does not count as two acceleration events.

### 5.2 Why there are no combination classes

A frame containing acceleration and left steering contributes one positive example to acceleration and one positive example to left. It is not placed in a separate `left+accelerate` output category.

This resolves the earlier misleading situation where the count for acceleration alone was low even though the acceleration key appeared frequently during turns. The current acceleration count includes every supported frame containing W or Up, regardless of steering.

The outputs do not impose mutual exclusion. If conflicting representable keys are recorded, they are encoded as separate held keys. The training code also does not force the predicted left and right probabilities to sum to one.

### 5.3 Supported and excluded samples

All combinations made only from the four canonical action keys are representable. This includes steering while braking and idle frames. A frame containing Space or another unknown control is excluded as an unsupported-key sample because the model has no output representing that control. The exporter counts the excluded combination rather than silently stripping it.

The targets become float tensors of shape `[batch_size, 4]`. An earlier six-class export or checkpoint cannot be used as though it represented these four independent actions.

## 6. Processing recordings into a dataset

Processing is a separate preparation operation implemented in [process_recordings.py](CNN%20Models/process_recordings.py). It is not executed by any of the CNN entry points.

### 6.1 Finding and selecting rows

The processing utilities locate frame streams and session metadata, preferring explicitly verified recovered sidecars where available. The full preparation helper considers completed sessions and verified recovered samples eligible. Unverified unfinished sessions remain excluded unless incomplete recovery was explicitly requested for a separate export.

For each selected recording, the exporter reads its rows and checks the screenshot reference, held keys, and presence of world metadata. It counts and skips rows without screenshots, missing image files, duplicate image references, and unsupported keys. Unsafe paths escaping the session directory, invalid key data, malformed complete JSON rows, or missing world observations produce an error.

Selected rows retain their original source path, recording path, line number, recording frame, simulation time, and raw keys for later auditing.

The current full export has no sampling cap. A separate small trial can use `--max-samples-per-session`, which randomly selects up to the requested number of usable frames within each session and then restores row order for export. This option is absent from the current full-data configuration.

### 6.2 Writing paired artifacts

After assigning session groups, the exporter revisits selected rows. It verifies that their keys and image references have not changed, removes target/bookkeeping fields from model metadata, and observes training metadata to construct the schema.

Each selected example receives an image reference and a matching `.json.gz` world-metadata reference. File names are numbered within their split. The manifest contains the authoritative association; file-name order is not used to infer the action target.

```text
processed_full_actions_recovered/
├── manifest.jsonl
├── summary.json
├── metadata_schema.json
├── full_run_sources.json
├── train/
│   ├── 00000000.png
│   ├── 00000000.json.gz
│   └── ...
├── val/
│   └── ...
└── test/
```

`manifest.jsonl` records one entry per usable example. `summary.json` records task type, label order, split sessions, counts, normalization settings, skipped rows, and storage statistics. `metadata_schema.json` records the field/vocabulary layout fitted on training observations.

`full_run_sources.json` is an audit/signature artifact produced by the full setup helper, including source sizes/timestamps and exact session assignments. The standalone exporter writes this artifact only when a source signature is supplied by its caller. The current prepared export has it; the training entry points do not use it to rescan sources.

### 6.3 Completing or abandoning an export

Preparation writes to a temporary staging directory. The final dataset directory is published only after its images/references, metadata, manifest, schema, summary, and any supplied source signature are successfully written.

If processing fails, the incomplete staging directory is removed. Original recordings and earlier completed exports are preserved. Existing output directories are not overwritten.

For a future, deliberately requested export, a command from the project directory could be:

```bash
../.venv/bin/python "CNN Models/process_recordings.py" \
  --recordings "Freeway-Drift/recordings" \
  --output processed_actions_next \
  --val-fraction 0.3333333333333333 \
  --seed 42 \
  --storage-mode linked \
  --reuse-metadata-from processed_full_actions_recovered
```

This is a preparation command for a new destination, not a step required before each training run. The current prepared dataset already exists. A new collection or a changed task would require an intentional new export and selection of that export for training.

## 7. Splitting by session

The split operates on **recording sessions**, not individual shuffled frames. With the current settings, approximately two-thirds of sessions are assigned to training and one-third to validation.

The exporter deterministically shuffles the available session list using seed 42. For a validation fraction `f`, the number of validation sessions is approximately `round(number_of_sessions × f)`, with at least one validation session when `f` is nonzero. All remaining sessions become training sessions when no test split is requested.

For the current 21 eligible sessions:

```text
validation sessions = round(21 × 1/3) = 7
training sessions   = 21 - 7 = 14
```

Every captured frame from a session stays in its assigned split. Reset segments within a session also stay together. This prevents neighboring images from the same recording from appearing in both training and validation.

Session counts and frame counts need not have the same ratio. Short or partially recovered sessions contribute fewer frames. The current frame counts differ from an exact two-thirds/one-third division because the sessions have unequal usable lengths.

The split is saved once and shared by all four models. Training shuffles examples within the training split; it does not reassign sessions. Changing the training seed does not silently rebuild an existing prepared dataset or change its stored session membership.

Session grouping reduces temporal leakage, but it does not guarantee that different splits use different city seeds or entirely distinct environments. Separate recordings can revisit the same layout. The current grouping key is the recording session.

There is currently no populated test split. Final validation measures performance on the saved validation sessions; it is not a separate untouched test result.

## 8. The current dataset and partial recoveries

### 8.1 Saved inventory

| Split | Sessions | Usable frame samples |
| --- | ---: | ---: |
| Training | 14 | 32,690 |
| Validation | 7 | 14,401 |
| Test | 0 | 0 |
| Total | 21 | 47,091 |

The following counts are positives for each independent output:

| Action | Training positives | Training positive rate | Validation positives | Validation positive rate |
| --- | ---: | ---: | ---: | ---: |
| Left | 16,312 | 49.90% | 7,126 | 49.48% |
| Right | 16,195 | 49.54% | 7,101 | 49.31% |
| Accelerate | 15,534 | 47.52% | 6,717 | 46.64% |
| Brake/reverse | 1,349 | 4.13% | 677 | 4.70% |

A sample can contribute to multiple positive columns. Positive counts are therefore not mutually exclusive class sizes and must not be summed to infer the number of frames. A negative count means that particular key/action was not held, even if another action was active.

### 8.2 Partial recovery of two damaged recordings

Two recordings could not be used as intact original streams. They now have separate `frames.recovered.jsonl.gz` and `session.recovered.json` artifacts. Original damaged files were preserved.

| Recording | Recovery evidence | Usable recovered pairs | Remaining unpaired screenshots |
| --- | --- | ---: | ---: |
| `drive-1796266228846401238-4b2559` | Complete JSON rows and readable matching images before a truncated gzip cutoff | 1,490 | 910 |
| `drive-1796267796926874569-411362` | Saved initial world observation exactly matched to an input/image sample | 1 | 2,399 |

The first recovery validates surviving rows and their screenshots, writes a properly closed recovered gzip, and verifies the new stream. Its original completion status remains unknown.

The second recovery uses an existing saved observation only when the simulation frame, segment, and simulation time exactly match the input sample. It does not replay physics, interpolate missing worlds, or substitute the nearest observation. Pixel boxes are derived using the same normalized-box-to-screenshot calculation used during recording.

Both recoveries explicitly retain `completed: false` and a verified recovery status permitting their surviving rows to be used. A successful recovery means the listed pairs are usable; it does not mean the complete original recording was restored.

The 1,490-frame recovery belongs to training. The one-frame recovery belongs to validation. Consequently, training contains thirteen 2,400-frame sessions plus the 1,490-frame recovery, while validation contains six 2,400-frame sessions plus the one recovered frame.

Hashes, recovery modes, retained row counts, and missing-frame information are recorded in [recording_recovery_report.json](CNN%20Models/recording_recovery_report.json). Recovering the remaining original world rows requires intact source copies. No recovery routine runs when a CNN script is launched.

## 9. Storage, reuse, and disk quota

The previous prepared export contained approximately 5.4 GB across 91,204 files. Creating a second full copy of images and per-frame metadata exceeded the account's disk quota. Free space on the overall filesystem is different from the amount the individual account is permitted to use.

The current export uses linked storage:

1. Original screenshots are hard-linked into the new export rather than copied.
2. Metadata for unchanged recordings is hard-linked from an existing compatible export.
3. New metadata files are created only for samples that cannot reuse an existing artifact.
4. A new manifest, summary, source signature, and training-fitted schema describe the new export and its split.

The saved storage statistics show **45,600 reused metadata files** and **1,491 newly created metadata files**. The existing metadata qualifies for reuse only after matching its source recording path, size, modification time, row, image source, and held keys against the saved provenance.

A hard link is another directory entry for the same file contents and inode. It does not copy the file's data blocks. Removing one link does not remove the contents while another hard link still exists. Editing a linked file in place, however, edits the shared contents, so image and metadata cache files are treated as read-only inputs.

If hard links are unavailable across filesystems or unsupported by storage, the exporter records an absolute reference instead of silently copying the data. Referenced files must remain available. Explicit copy mode is also supported for exports when sufficient quota is available.

Reusing raw metadata is independent of fitting the metadata schema. The schema is rebuilt from the new training sessions only, even when raw observation files are reused from an earlier export with a different split. Earlier validation membership must not determine the new schema's vocabulary.

Training reuses the prepared export for all four models. It still needs some space for model checkpoints and small metrics/plot files. Checkpoint writes temporarily require room for the replacement file as well as an existing checkpoint.

## 10. Preparing image tensors

Image preparation occurs when a sample is loaded for a batch. All four model files define the same transform:

1. Open the referenced PNG and convert it to RGB.
2. Resize directly to 224 × 224 pixels using the project's PIL/bilinear image path.
3. Convert it to a floating-point tensor with channel-first layout and pixel values initially scaled to `[0, 1]`.
4. Normalize each channel using the ImageNet mean and standard deviation.

| Channel | Mean | Standard deviation |
| --- | ---: | ---: |
| Red | 0.485 | 0.229 |
| Green | 0.456 | 0.224 |
| Blue | 0.406 | 0.225 |

For channel `c`, normalization is:

```text
normalized_pixel[c] = (pixel[c] / 255 - mean[c]) / std[c]
```

The division by 255 is performed by tensor conversion for ordinary RGB PNG input; it should not be applied a second time after `ToTensor()`.

One image has shape `[3, 224, 224]`. A batch has shape `[N, 3, 224, 224]`. The same transform is used for training and validation.

The current transform performs a direct resize rather than a random crop or aspect-preserving letterbox operation. There is no random image augmentation in the implemented training path. A horizontal flip would also require changing left/right targets; the current code does not perform that augmentation.

Linked PNGs keep their original stored resolution. Their conversion and resize happen during loading and do not write another image file. Copy-mode exports may already contain 224 × 224 images, but they still go through the same model transform.

## 11. Preparing world metadata

### 11.1 Information available to the metadata network

The image shows the rendered view. The world observation supplies structured information about the vehicle and environment, including objects that may not appear in that view.

The retained observation includes car state, camera state, scene information, settings, frame/segment/simulation state, collisions, random-number state where recorded, world bounds, roads, city layout, park information, and object descriptions. Rendered observations also include viewport and bounding-box information.

`world.objects` can include buildings, traffic vehicles, trees, lamps, benches, decorative elements, particles, and skid effects. Off-screen and inactive objects remain present when they were recorded. An object type deliberately omitted during collection cannot be reconstructed by the exporter.

This makes the model an **image-and-world model**. Its evaluation assumes matching structured world information is available, not just a screenshot. Results should not be described as image-only performance.

### 11.2 Fields excluded from the inputs

[world_metadata.py](CNN%20Models/world_metadata.py) removes the following top-level recorder fields before encoding:

```text
actions, keys_held, controller, image, record_frame,
epoch_ms, elapsed_ms, width, height, source_width, source_height
```

`actions` and `keys_held` are excluded because they describe the target decision. The other excluded fields are recording bookkeeping, source references, capture dimensions, or wall-clock identifiers.

Simulation frame, segment, simulation time, and observed settings remain part of context. The model is therefore allowed to use those retained fields. The code does not claim that every remaining feature is independent of collection conditions.

The observed `car.steer` value also remains. It describes the vehicle's existing physical state before the target action is applied. Keeping current state is different from passing the newly chosen target action as input.

### 11.3 Five metadata sections

The encoder separates the observation into these sections:

| Section | Records represented |
| --- | --- |
| `context` | One record containing remaining observation, car/camera/scene state, and world information outside the detached entity lists. |
| `objects` | One record for each world object. |
| `roads` | One record for each entry in `world.city.roads`. |
| `blocks` | One record for each city block. |
| `districts` | One record for each city district. |

Entity lists are detached from the world object used as context so they can be encoded as variable-length collections. Remaining nested values, including other lists, stay in context.

Nested fields are flattened into unambiguous JSON-pointer-style paths. Dictionary sizes and list sizes are included as fields. Keys containing `/` or `~` are escaped. Nested ordinary lists use indexed paths, so the encoder preserves those positions rather than treating every nested list as order-free.

### 11.4 Fitting the schema

The schema discovers which numeric and categorical field paths occur in the **training observations only**. It stores sorted field ordering and categorical vocabularies in `metadata_schema.json`.

Validation observations never add fields or vocabulary entries during fitting. The same saved schema is loaded for validation and later inference. This prevents a supposedly held-out split from defining the representation used during training.

The current saved schema has the following layout. These counts describe this particular export and can change if a future training dataset contains different fields or categories.

| Section | Numeric fields | Numeric columns including presence flags | Categorical fields | Total embedding vocabulary entries | Input width after categorical embeddings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Context | 99 | 198 | 11 | 33 | 286 |
| Objects | 48 | 96 | 8 | 1,552 | 160 |
| Roads | 11 | 22 | 1 | 4 | 30 |
| Blocks | 5 | 10 | 2 | 14 | 26 |
| Districts | 3 | 6 | 1 | 6 | 14 |

The final column uses an eight-dimensional embedding for each categorical field: `2 × numeric_fields + 8 × categorical_fields`.

### 11.5 Numeric values and presence

Each numeric field contributes two values:

```text
scaled_value = sign(value) × log(1 + abs(value))
presence     = 1 if a numeric value is present, otherwise 0
```

A missing numeric value becomes `[0, 0]`. A present numeric zero becomes `[0, 1]`. These are distinguishable even though their scaled values are equal.

Signed logarithmic scaling compresses large magnitudes while preserving sign. It is not the same as subtracting a learned mean and dividing by a learned standard deviation. Boolean values participate in Python's numeric handling in this implementation.

### 11.6 Categorical values and schema errors

Every categorical field has its own vocabulary with separate missing and unknown tokens. Field-specific offsets place these vocabularies into the section's embedding table without conflating unrelated fields.

A previously unseen string value in a known categorical field maps to that field's unknown token. A previously unseen non-null field path raises an error. A numeric/string type appearing where that type was not represented in the training schema also raises an error.

This behavior avoids silently discarding newly introduced input structure. Changing the observation schema may require a deliberately rebuilt dataset schema and a newly trained model. Matching tensor widths alone is not enough: field/vocabulary ordering is part of the model's meaning.

## 12. Building batches with variable world sizes

[multimodal.py](CNN%20Models/multimodal.py) supplies a custom batch collation function. A simple image-only stack would not work because different observations can contain different numbers of world entities.

For each section, the collator finds the largest record count among samples in the current batch. It pads the other samples to that length. Even an entirely empty section reserves at least one tensor position so downstream tensor operations have valid dimensions.

For a section with padded length `L`, numeric field count `n`, and categorical field count `m`, the tensors are:

```text
numeric:      [N, L, 2n]     float32
categorical:  [N, L, m]      integer indices
mask:         [N, L]         boolean
```

The mask is true only for real records. Padding is not treated as an additional world object. There is no fixed entity cutoff; a batch with more recorded objects uses a larger `L`.

The batch returned to the training loop is:

```python
images, metadata, targets
```

`images` has shape `[N, 3, 224, 224]`; `metadata` is a nested dictionary of the tensors above; `targets` is a float tensor with shape `[N, 4]`.

Training batches are shuffled. Validation batches are not shuffled. The current loader uses zero worker subprocesses by default and does not drop the last short batch. With batch size 8, training therefore has 4,087 batches per epoch, ending in a two-sample batch. Validation has 1,801 batches, ending in a one-sample batch.

Batch loading performs PNG decoding, image conversion/normalization, metadata decompression/parsing, schema encoding, and padding. These are necessary input operations while training; they do not create a new processed dataset or rescan the original recording streams.

## 13. The four CNN backbones and the shared model

### 13.1 Overall architecture

Every architecture uses the same multimodal structure:

```mermaid
flowchart LR
    A[RGB image tensor] --> B[CNN backbone]
    B --> C[Image feature vector]
    D[Encoded world sections and masks] --> E[Five section encoders]
    E --> F[645 pooled metadata features]
    F --> G[128 metadata features]
    C --> H[Concatenate image and metadata features]
    G --> H
    H --> I[Linear to 256 and ReLU]
    I --> J[Dropout 0.2]
    J --> K[Linear to 4 logits]
    K --> L[Four independent sigmoid probabilities]
```

The sigmoid is used to interpret logits and compute decisions. It is not appended to the model before the loss; the binary loss function handles logits directly.

### 13.2 Image backbones

| Script | Image architecture | Original image classifier change | Image features | Image + metadata width |
| --- | --- | --- | ---: | ---: |
| `efficientnet_b0.py` | EfficientNet-B0 | Replace the complete classifier with identity. | 1,280 | 1,408 |
| `resnet18.py` | ResNet-18 | Replace `fc` with identity. | 512 | 640 |
| `mobilenetv3.py` | MobileNetV3-Large | Replace the complete classifier with identity. | 960 | 1,088 |
| `convnext_tiny.py` | ConvNeXt-Tiny | Replace the classifier's final linear layer; retain its earlier normalization/flattening. | 768 | 896 |

The MobileNet feature width is 960 in this implementation because the entire original classifier is removed, including its expansion layer. It should not be assumed to be the later hidden width of the original ImageNet classifier.

The image encoder initializes from its torchvision default ImageNet weights unless `--no-pretrained` is supplied. New metadata and fusion layers are initialized for this task. The optimizer receives all model parameters, so both the image backbone and the new branches are fine-tuned; the backbone is not frozen.

### 13.3 Encoding one world section

A section encoder embeds categorical indices into eight-dimensional vectors, flattens those embeddings per record, and concatenates them with numeric values and presence flags. Each real record then passes through:

```text
Linear(section_input_width, 64)
ReLU
Linear(64, 64)
ReLU
```

The records are summarized using masked mean pooling, masked maximum pooling, and `log(1 + real_record_count)`. This produces `64 + 64 + 1 = 129` features per section.

Padding does not contribute to the mean or maximum. If a section has no real records, its pooled values are zero and its count feature is zero. Mask handling prevents invalid empty maxima from becoming permanent infinities.

Pooling does not depend on the order of entity records within a section. However, it is a learned summary, not a lossless reconstruction of the world. All recorded entities can enter the encoder while their final representation is compressed.

### 13.4 Combining metadata and images

The five section vectors concatenate into `5 × 129 = 645` features. A linear layer and ReLU project this to 128 metadata features.

Those 128 values concatenate with the chosen image vector. The fusion classifier maps the combined vector to 256 hidden units, applies ReLU and dropout with probability 0.2, and outputs four logits.

Dropout is active during training and disabled during validation. The four logits correspond to the exact stored action order; changing that order without rebuilding the associated targets and checkpoint would misinterpret the outputs.

## 14. Training startup and configuration

The authoritative shared training defaults are in [training_config.json](CNN%20Models/training_config.json):

| Setting | Current value | Meaning |
| --- | --- | --- |
| Prepared data | `processed_full_actions_recovered` | Existing export loaded by the CNN scripts. |
| Epochs | 5 | Complete passes through training samples. |
| Batch size | 8 | Maximum samples in one optimizer update. |
| Optimizer | AdamW | Updates every trainable branch. |
| Learning rate | `0.0001` | Constant configured step-size setting. |
| Random seed | 42 | Seeds Python and PyTorch for the run. |
| CPU threads | 4 | Passed to PyTorch's thread configuration. |
| Pretrained image backbone | Enabled | Download/use cached ImageNet weights. |
| Live plots | Enabled | Display when the environment supports it. |
| Batch logging interval | 8 | Additional first/last/time-based updates also occur. |

The configuration also retains source/preparation settings for separate utilities. The CNN startup does not call the preparation helper or act on those settings to rebuild data.

Startup performs these steps:

1. Parse shared settings and optional command-line overrides.
2. Choose a fresh output directory and refuse an already existing explicit output directory.
3. Require the existing export's summary, schema, and manifest.
4. Check the saved task version and four-label order.
5. Seed Python and PyTorch and select CUDA if available, otherwise CPU.
6. Load the model definition and saved metadata schema.
7. Read the saved manifest once and create training/validation loaders.
8. Build the image/world model, load pretrained image weights if requested, and create AdamW.
9. Save run configuration and initialize progress plots.
10. Start training.

Loading the manifest verifies target/reference structure and recorded sample counts, but does not open every PNG or world file. There is no automatic source scan, full image/world preflight, recovery, or export. If the prepared export is missing, the script exits with an explanatory error instead of trying to prepare it.

The configured seed does not force deterministic GPU algorithms. Hardware, numerical operations, and architecture-specific random-number consumption can affect reproducibility. Sharing the dataset and seed establishes comparable settings, but it does not guarantee identical batch permutations across different model constructions or bit-for-bit results on every device.

## 15. What happens inside a training batch

### 15.1 Binary cross-entropy with logits

For each sample, let `z[j]` be the logit for action `j` and `y[j]` its zero/one target. The corresponding probability is:

```text
p[j] = sigmoid(z[j]) = 1 / (1 + exp(-z[j]))
```

Conceptually, the loss for one action is:

```text
-y[j] × log(p[j]) - (1 - y[j]) × log(1 - p[j])
```

The batch loss averages these terms over samples and the four outputs. The code uses `binary_cross_entropy_with_logits`, which performs the calculation directly from logits with a numerically stable implementation. Predictions should not be passed through an extra sigmoid before being supplied to this loss function.

A softmax and single-class cross-entropy would force a competing one-class choice and would not represent W+A as two independent positives. The four-output binary objective matches the target definition.

### 15.2 Forward pass and parameter update

The batch loop is equivalent to:

```python
model.train()

for images, metadata, targets in train_loader:
    images = images.to(device)
    targets = targets.to(device)
    metadata = move_metadata(metadata, device)

    optimizer.zero_grad(set_to_none=True)
    logits = model(images, metadata)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)

    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite loss")

    loss.backward()
    optimizer.step()
```

`zero_grad` clears gradients from the previous update. The forward pass combines image and world features. Backpropagation computes gradients for the selected loss, and AdamW updates the parameters.

The runtime learning rate comes from the shared configuration or `--lr`, not from changing a model file's unused example constant. Other AdamW parameters use the installed implementation's defaults; the inspected environment uses betas `(0.9, 0.999)`, epsilon `1e-8`, and weight decay `0.01`.

The current loop does not configure a learning-rate scheduler, gradient clipping, a positive-class weighting vector, automatic mixed precision, or an early-stopping rule. These are not implied by choosing AdamW or by using pretrained weights.

### 15.3 Accumulating training metrics

The loop multiplies the mean batch loss by its sample count before accumulation, then divides by the number of samples seen. This correctly weights the final short batch rather than treating it as though it had eight samples.

For progress and confusion counts, logits are detached, passed through sigmoid, and thresholded at `>= 0.5`. These decisions are for metrics; they do not replace logits in the differentiable loss calculation.

The progress plot receives cumulative loss and per-action accuracy for the samples processed so far in the current epoch. The accumulation resets at the next epoch. A point halfway through an epoch is therefore a running epoch average, not necessarily the raw loss of the most recent batch.

## 16. Five training epochs, then final validation

The implemented schedule is explicit:

```text
training epoch 1: all 32,690 training frames
training epoch 2: all 32,690 training frames
training epoch 3: all 32,690 training frames
training epoch 4: all 32,690 training frames
training epoch 5: all 32,690 training frames
save trained final.pt
validation:      all 14,401 validation frames, once
save final metrics, confusion graphs, and checkpoint metadata
```

With the current batch size, that is **20,435 optimizer updates** across five epochs and **163,450 training sample presentations**. Presentations repeat the same 32,690 distinct training frames; they are not additional collected samples.

The validation pass contains 1,801 batches. It runs only after all five training epochs complete. The core validation behavior is:

```python
model.eval()
with torch.set_grad_enabled(False):
    for images, metadata, targets in validation_loader:
        logits = model(images, metadata)
        # Calculate loss and metrics; do not backpropagate or update parameters.
```

The actual loop also transfers images, targets, and metadata to the selected device. Evaluation mode disables dropout and uses the evaluation behavior of backbone layers such as batch normalization. Gradients are disabled, and the optimizer is not passed to the validation epoch.

The lab training structure uses complete training batches and a separate evaluation loop. In the lab trainer, validation ordinarily follows each individual epoch. This project deliberately uses the selected alternative: complete all five training epochs first, then validate once. The batch update and evaluation mechanics follow the same separation of training and evaluation responsibilities.

There is no validation-based early stopping or choice of an earlier epoch. The final trained model is the model evaluated. If a future run overrides `--epochs`, the same rule applies: all requested training epochs finish before its single validation pass.

## 17. Metrics and the majority baseline

### 17.1 One binary confusion matrix per action

For each action, predictions are grouped as:

| Actual state | Predicted not pressed | Predicted pressed |
| --- | --- | --- |
| Not pressed | True negative, TN | False positive, FP |
| Pressed | False negative, FN | True positive, TP |

The stored confusion tensor has shape `[4, 2, 2]`, with actions in the fixed label order. Rows are actual states and columns are predicted states. Every action's matrix sums to the number of frames evaluated, because every frame has either a positive or negative target for that action.

There is no single four-by-four mutually exclusive confusion matrix. A wrong acceleration decision and a correct steering decision can occur on the same frame, and both need to be represented.

### 17.2 Per-action accuracy and exact match

The plotted overall accuracy is the fraction of correct action decisions:

```text
per-action accuracy = sum over actions(TP + TN) / (number of frames × 4)
```

Exact-match accuracy counts a frame as correct only if all four outputs are correct:

```text
exact-match accuracy = frames with all four decisions correct / number of frames
```

For a target `[1, 0, 1, 0]` and prediction `[1, 0, 0, 0]`, three of four action decisions are correct. That frame contributes 75% decision accuracy but zero correct exact matches.

### 17.3 Precision, recall, F1, and support

The per-action report includes:

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2TP / (2TP + FP + FN)
```

Positive support is `TP + FN`; negative support is `TN + FP`. A metric with an undefined zero denominator is stored as `None` in Python and `null` in JSON, not automatically treated as measured zero.

These metrics are especially useful for brake/reverse, whose positive targets are relatively uncommon. A model that predicts a rare action as always absent can have high accuracy for that action while failing to recognize its positive examples. For example, on an illustrative set with 95 negative frames and five positive frames, always predicting negative achieves 95% accuracy and zero recall for the positive action.

### 17.4 Majority baseline

The configuration records a simple baseline for comparison. For each action, it chooses the more common training target, then measures that fixed decision on validation targets.

In the current export, every action has fewer positives than negatives in training. The baseline therefore predicts `[0, 0, 0, 0]` for every frame. Its validation per-action accuracy is approximately **62.47%**.

This is a baseline calculation from saved target counts, not a model training or validation forward pass. A trained model's useful behavior should be assessed against this baseline and its action-specific recall/F1, rather than interpreting a moderately high overall accuracy as proof of successful driving.

## 18. Reading the graphs and confusion matrices

`training_curves.png` contains loss and per-action accuracy against epoch. The training curves update while batches are processed. The validation result appears as **one point at the final epoch**, because only the final model is evaluated on validation data.

The absence of validation points for epochs 1 through 4 is intentional. The code does not interpolate unmeasured validation results or evaluate intermediate epochs merely to fill out a curve.

`confusion_matrix.png` is saved after final validation. It contains eight panels: four actions for training and four actions for validation. Each cell shows a count and its percentage within the actual-state row. If an actual-state row has no examples, its percentages display `n/a`.

The pressed row reveals whether the model catches real instances of an action. Its pressed-to-pressed percentage is recall. A large pressed-to-not-pressed cell means false negatives. A large not-pressed-to-pressed cell means unnecessary predicted key presses.

The training matrices use predictions collected during the final training epoch while weights were being updated and training-mode layers were active. They are not an additional evaluation of the final frozen model on all training samples. Validation matrices use the completed model in evaluation mode. These distinctions matter when comparing the two sets of numbers.

Progress appears in the terminal at the first batch, the configured batch intervals, the last batch, and approximately five-second intervals when a batch completes. Messages include batch counts, frame counts, loss, accuracy, elapsed time, and estimated remaining time.

The graphs can display inline in a notebook or in windows with a graphical Matplotlib backend. Without a graphical backend, PNGs are still saved and updated. When graphical training finishes, close the plot windows to return to the terminal. Checkpoint and graph writes also print stage messages.

## 19. Run folders and checkpoints

Every model and every run receives a separate output directory:

```text
runs/
├── efficientnet_b0/<timestamp>/final.pt
├── resnet18/<timestamp>/final.pt
├── mobilenetv3/<timestamp>/final.pt
└── convnext_tiny/<timestamp>/final.pt
```

The timestamp includes fractional-second precision. An explicit existing `--output` directory is refused. Starting one architecture does not overwrite another architecture's checkpoint or earlier results.

Each run contains:

| File | Contents and update timing |
| --- | --- |
| `config.json` | Actual arguments, model name, device, PyTorch version, dataset summary, prediction threshold, validation schedule, and baseline. Written before training. |
| `history.json` | One entry per training epoch. Written after each epoch, then updated after the final validation pass. |
| `training_curves.png` | Running training loss/accuracy and the single final validation point. |
| `confusion_matrix.png` | Final training-epoch and final validation binary matrices. |
| `final.pt` | Trained model and optimizer state, schema, action order, configuration, epoch, task type, threshold, and metrics. |

For epochs 1 through 4, the corresponding history entry has `"val": null`. After final evaluation, only the final epoch entry receives the validation metrics. Before validation completes, all five entries still have null validation results.

The checkpoint is saved after training and before validation so that a later validation failure does not discard the trained weights. After successful validation, it is saved again with the final metrics. Writes use `final.tmp.pt` and replace `final.pt` only after successful serialization. A temporary file is cleaned up on failure.

There is no new `best.pt` selected by validation loss in this schedule. The output is the final epoch's model. Older runs may contain `best.pt` or older plot names; those historical artifacts are not rewritten.

The saved optimizer state makes a checkpoint more complete, but clicking Run does **not** automatically resume an earlier run. The current entry points construct a new model and optimizer and create a new run folder. A resume workflow would need explicit loading of the saved states and epoch handling.

## 20. Running the models and loading a checkpoint

### 20.1 Starting training

The simplest workflow is to open a model's file in the editor and click Run. Equivalent commands from the project directory are:

```bash
../.venv/bin/python -u "CNN Models/efficientnet_b0.py"
../.venv/bin/python -u "CNN Models/resnet18.py"
../.venv/bin/python -u "CNN Models/mobilenetv3.py"
../.venv/bin/python -u "CNN Models/convnext_tiny.py"
```

Run the desired architecture when ready. The commands above are separate launches; they do not automatically schedule a combined experiment. Running multiple processes concurrently can compete for CPU, memory, storage throughput, or a GPU.

The `-u` option requests unbuffered Python output. The progress functions also flush their messages. `--help` lists training arguments without starting training.

Useful overrides include:

```bash
../.venv/bin/python -u "CNN Models/efficientnet_b0.py" \
  --epochs 5 --batch-size 8 --lr 0.0001

../.venv/bin/python -u "CNN Models/resnet18.py" \
  --data processed_full_actions_recovered --no-live-plots
```

`--no-pretrained` starts the image backbone with randomly initialized weights. Otherwise, the image weights are loaded from cache or downloaded when required. Neither option changes the prepared session assignments.

### 20.2 Loading the correct model for inference

The model architecture, schema, and label order must match the checkpoint. For an EfficientNet checkpoint, the core loading pattern inside code that can import `CNN Models` modules is:

```python
import torch
from efficientnet_b0 import build_model, get_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("path/to/efficientnet_run/final.pt",
                        map_location=device, weights_only=True)

model = build_model(pretrained=False,
                    metadata_schema=checkpoint["metadata_schema"]).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

# Prepare image_batch and metadata_batch using the saved schema and transform.
with torch.inference_mode():
    logits = model(image_batch, metadata_batch)
    probabilities = logits.sigmoid()
    actions = probabilities >= checkpoint["prediction_threshold"]
```

`image_batch` and `metadata_batch` in this example are prepared inputs, not raw file paths or unencoded dictionaries. The image uses the model's transform. Live/raw world observations are filtered with `observation_metadata`, encoded using `WorldSchema.from_dict(checkpoint["metadata_schema"])`, and collated with the same batch function. An inference sample can supply `[0, 0, 0, 0]` as an ignored placeholder target for collation.

The checkpoint's `label_names` identifies the columns of probabilities and decisions. A model must not be interpreted using a different order or a six-class action table.

## 21. Interpreting results and troubleshooting

### 21.1 What the comparison establishes

All four architectures use the same prepared samples, split, target order, image preprocessing, metadata encoder definitions, fusion-head structure, loss, and default training schedule. Their image backbones and resulting image feature widths differ.

A result table should identify the architecture, checkpoint/run folder, actual settings, final validation loss, per-action accuracy, exact match, and individual action metrics. It should also identify that the network receives full world metadata in addition to images.

No numerical trained-model result is asserted by this guide. The dataset counts and baseline come from saved dataset artifacts; actual model performance must come from a completed run's history and checkpoint.

The final validation score does not replace an untouched test set. Repeatedly adjusting settings using validation feedback can make that validation set part of the model-development process. Generalization to unseen city layouts is also a separate question from keeping frames of one session together.

### 21.2 Common messages and their meaning

| Message or symptom | Meaning and appropriate next step |
| --- | --- |
| `Loading saved dataset index` | Reads the small manifest and target/reference structure; it is not a source recording scan or new export. |
| Training epoch `1/5` | A complete pass through training batches has started. Validation is intentionally deferred. |
| All training epochs complete; starting validation | Parameters have finished updating. The single evaluation pass is beginning. |
| Prepared dataset missing a required file | Select an existing completed export. CNN scripts will not try to repair or prepare one automatically. |
| New metadata field/type error | The saved schema cannot encode the observation as-is. Inspect schema/data compatibility; do not silently drop fields. |
| Missing PNG or metadata during a batch | A linked/referenced input is unavailable or an export was altered. Inspect the affected saved reference. |
| Disk quota exceeded | The account's storage allowance was exhausted. Linked export reuse reduces duplication; checkpoints and replacement files still require space. |
| No plot window | The environment may have a noninteractive backend. Inspect the saved PNGs. |
| High accuracy but poor brake recall | Negative brake examples dominate; inspect positive support, recall, F1, and the pressed row of its matrix. |
| No validation curve during early epochs | Expected: validation runs once after the final training epoch. |

Normal training uses the frozen prepared dataset. It does not discover newly collected source sessions or compare original source timestamps on each run. To incorporate new collection, perform a separate deliberate export and then point training to that export.

Reducing batch size can reduce model and padded-metadata memory requirements. Because the entity lists are not truncated, the object count in a particular batch can affect memory and processing time. Changing batch size changes the number of optimizer updates and may change learned results even with the same number of epochs.

## 22. Source-code map and verification

| Component | Main source | Responsibility |
| --- | --- | --- |
| Interactive manual collection | [game.py](Freeway-Drift/game.py) | Keyboard state, recording controls, and observation/render/capture/physics order. |
| Observation and simulation | [simulation.py](Freeway-Drift/simulation.py) | Fixed simulation step and car/world observations. |
| World rendering | [renderer.py](Freeway-Drift/renderer.py) | Screenshot surface, viewport, and visible image boxes. |
| Recording serialization | [recorder.py](Freeway-Drift/recorder.py) | Session files, frame rows, input samples, screenshots, timing, and close behavior. |
| Offline processing and loading | [process_recordings.py](CNN%20Models/process_recordings.py) | Target generation, session grouping, export, reuse, manifest loading, and lazy datasets. |
| Setup utilities and prepared-path resolution | [training_setup.py](CNN%20Models/training_setup.py) | Separate preparation helpers and the lightweight `prepared_dataset` function used by training. |
| Recovery utilities | [repair_recordings.py](CNN%20Models/repair_recordings.py) | Explicit partial recovery and provenance; not called by CNN startup. |
| Metadata schema | [world_metadata.py](CNN%20Models/world_metadata.py) | Field filtering, flattening, training-only schema, numeric scaling, and categories. |
| Shared neural branches | [multimodal.py](CNN%20Models/multimodal.py) | Padding/masks, entity encoders, pooled metadata, and image/world fusion. |
| EfficientNet entry point | [efficientnet_b0.py](CNN%20Models/efficientnet_b0.py) | EfficientNet image feature extraction and shared-trainer launch. |
| ResNet entry point | [resnet18.py](CNN%20Models/resnet18.py) | ResNet image feature extraction and shared-trainer launch. |
| MobileNet entry point | [mobilenetv3.py](CNN%20Models/mobilenetv3.py) | MobileNet image feature extraction and shared-trainer launch. |
| ConvNeXt entry point | [convnext_tiny.py](CNN%20Models/convnext_tiny.py) | ConvNeXt image feature extraction and shared-trainer launch. |
| Training and evaluation | [cnn_training.py](CNN%20Models/cnn_training.py) | Loss, optimizer updates, epoch scheduling, final validation, metrics, and checkpoints. |
| Curves and matrices | [training_plots.py](CNN%20Models/training_plots.py) | Live/saved training curves and per-action binary matrices. |
| Progress messages | [training_progress.py](CNN%20Models/training_progress.py) | Flushed stage and count/elapsed/ETA reporting. |
| Shared settings | [training_config.json](CNN%20Models/training_config.json) | Default paths and training parameters. |

The tests cover independent key/alias targets, multi-label loss and metrics, four-output model shapes, session isolation, lazy single-pass index loading, startup without preprocessing, five training phases before one validation phase, checkpoint timing, graphs, partial recovery, metadata reuse, hard links, and quota cleanup behavior.

The schedule and startup tests use mocks to verify control flow without running a full model-training experiment. Architecture checks use inference on synthetic data. The test suite can be run from the project directory with:

```bash
../.venv/bin/python -m unittest discover -s "CNN Models" -p "test_*.py"
```

The detailed descriptions above are grounded in these local source files and the saved prepared dataset. If training code, labels, schema, or configuration change, those artifacts are the authority for updating this guide.

