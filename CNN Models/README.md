# Training the CNNs with images and world metadata

All four models now combine CNN image features with a shared metadata network.
Call them with `model(images, metadata)`. The six output labels are unchanged.

From the project root, using your Python environment with Pillow installed:

```bash
python "CNN Models/process_recordings.py" --allow-incomplete --dry-run
python "CNN Models/process_recordings.py" --allow-incomplete
```

The defaults read `Freeway-Drift/recordings` and create `processed_recordings`.
Use `--recordings PATH` and `--output PATH` to change these. An existing output
directory is never overwritten. Source recordings are left intact.
To replace an earlier image-only export, choose a new directory, for example
`--output processed_world_recordings`, and pass that path to the loaders.

`--allow-incomplete` includes unfinished sessions and recovers complete JSON rows
from an interrupted gzip file. Finish recording first for a stable export.
Without this option, unfinished sessions are skipped. The default validation
split needs at least two usable recordings. For a single recording or training
data only, use `--val-fraction 0`.

Each saved screenshot is paired with `keys_held` from its own frame row. Rows
without screenshots, missing files, duplicate image references, and unsupported
key combinations are counted in `summary.json`. Unreadable images or malformed
rows stop the export with an error. `--dry-run` checks metadata and file existence;
image decoding happens during export.

The six labels follow the order stored in `best_keypress_model.pt`:

| Index | Label | Exact held keys |
| --- | --- | --- |
| 0 | left | a |
| 1 | right | d |
| 2 | accelerate | w |
| 3 | brake | s |
| 4 | left+accelerate | a+w |
| 5 | right+accelerate | d+w |

Arrow keys are aliases for WASD. Idle, handbrake, steering while braking, and
other combinations have no exact match among these six classes and are skipped.
Raw keys and source paths are preserved in `manifest.jsonl` for auditing.

Each PNG also has a matching `.json.gz` containing its full observation, including
the entire `world`, car state, camera, scene labels/zones, settings, viewport, and
simulation state. Recorder fields such as actions, held keys, controller, image
paths, capture dimensions, and wall-clock timestamps are excluded from model
inputs. Current `car.steer` remains an input: it is physical state observed before
the recorded action is applied. Metadata is paired by the original JSONL row,
never by nearest timestamp.

The metadata branch processes five sections: context, objects, city roads, city
blocks, and city districts. Context contains all remaining nested fields,
including bounds, park, road configuration, street coordinates, and car/scene
state. Each entity's numeric fields get signed `log1p` scaling and a presence
flag. String fields use learned embeddings with per-field vocabularies. Fields
and vocabularies are fitted on training observations only and saved in
`metadata_schema.json`. Unseen string values use an unknown token; previously
unseen non-null field paths or numeric/string type changes raise a descriptive
error so that fields cannot silently disappear. New schemas require retraining.

All recorded entities are included, including off-screen, inactive, and
decorative objects. Batches pad to their largest entity count and use masks.
Each entity network is followed by masked mean/max pooling and an entity count,
so list order does not matter and there is no fixed object cutoff. Pooling is a
learned summary, rather than a lossless world reconstruction. Metadata explicitly
excluded when recording cannot be recovered by the exporter. Full-world batches
use more RAM and computation; lower `batch_size` if needed.

Images are converted to RGB and resized to 224×224 with bilinear interpolation.
Normalization is applied when loading, using the ImageNet mean/std already used
by all four model files. The older saved checkpoint used 128×128 and different
normalization; this export targets the four current model definitions. Existing
image-only checkpoints do not match the new architecture; retrain these models.

Whole recordings are shuffled with `--seed 42` and split into training and
validation (approximately 80/20 by session count). `--test-fraction 0.2` adds a
test split, requiring at least three usable sessions. Neighboring frames from
one recording always stay together. Each split has all six numbered class
folders, even when some classes have no examples; warnings report missing
classes. Session grouping does not guarantee every class appears in every split.

Use the same exported data for each model. In a training script inside
`CNN Models`, load batches with:

```python
from process_recordings import get_dataloaders, LABEL_NAMES
from resnet18 import build_model, get_transform
from world_metadata import WorldSchema
from multimodal import move_metadata
import torch

data_dir = "processed_recordings"  # Path relative to your working directory.
schema = WorldSchema.load(f"{data_dir}/metadata_schema.json")
loaders = get_dataloaders(data_dir, batch_size=8, transform=get_transform())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(pretrained=False, metadata_schema=schema).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
model.train()
for images, metadata, labels in loaders["train"]:
    images, labels = images.to(device), labels.to(device)
    metadata = move_metadata(metadata, device)
    optimizer.zero_grad()
    logits = model(images, metadata)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

# Save the schema with the weights: its field/vocabulary ordering is part of
# the model. Reuse this same schema at validation and inference time.
torch.save({"model_state": model.state_dict(),
            "metadata_schema": model.metadata_schema,
            "label_names": LABEL_NAMES}, "image_world_model.pt")
```

The loader requires PyTorch and torchvision. Use the corresponding import for
the other models. Batches contain normalized float images shaped
`[N, 3, 224, 224]`, a nested dictionary of metadata tensors/masks, and integer class
labels. `--pretrained` on the model smoke examples initializes the image backbone
from ImageNet; the new metadata/fusion layers still require training. The model
scripts run a synthetic forward pass, while the example above shows training.

For live inference, use `observation_metadata(recorded_or_live_observation)`,
then `schema.encode(...)` and `collate_world_batch([(image_tensor, encoded, 0)])`.
The placeholder label is ignored at inference. Use `model.eval()` and
`torch.inference_mode()` along with the same image transform. Load weights by
building the chosen model with the checkpoint's `metadata_schema` and then
calling `model.load_state_dict(checkpoint["model_state"])`.

Run the preprocessing checks with:

```bash
python -m unittest discover -s "CNN Models" -p "test_*.py"
```
