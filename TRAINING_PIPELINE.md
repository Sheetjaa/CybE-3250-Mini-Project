# Freeway Drift — Full training pipeline

Freeway Drift uses **behavioral cloning**, a form of supervised learning. The model learns to imitate the controls in recorded gameplay. At each decision, it answers one question.

> Given the current screenshot and the state of the world, which controls should I press?

The model combines two kinds of input, an image and structured game data. This is called **multimodal learning**. The [Training and Demo notebook](Freeway%20Drift%20-%20Training%20and%20Demo.ipynb) runs the pipeline from recorded sessions to a playable demonstration.

## 1. How the pieces fit together

```mermaid
flowchart TD
    A[21 recorded sessions] --> B[Pair screenshots, world observations and controls]
    B --> C[14 training sessions]
    B --> D[7 validation sessions]
    C --> E[Predict four controls]
    E --> F[Compare predictions with recorded controls]
    F --> G[Update model weights]
    G --> E
    G --> H[Validate after each epoch]
    D --> H
    H --> I[Calibrate thresholds after the final epoch]
    I --> J[Save checkpoint]
    J --> K[Drive in the game]
```

Follow one example through the pipeline. A car approaches an intersection while the recorded controller holds **A** and **W**. The screenshot shows the upcoming turn. The game reports the car's velocity, nearby vehicles and road geometry. The model sees those observations and tries to predict the two pressed keys.

## 2. Recording gameplay

[recorder.py](Freeway-Drift/recorder.py) pairs each screenshot with the world observation and controls from the same moment, before the controls change the physics.

| Part of a sample | Example | Role |
|---|---|---|
| RGB screenshot | Intersection and traffic ahead | Visual input |
| World observation | Velocity, vehicle positions, bounding boxes and roads | Structured input |
| Held keys | A and W | Expected output, also called the label |

Timing matters. If the screenshot came after the turn, the model could learn to recognize the result of steering instead of learning when to start steering.

The recorder normally saves an image every 0.2 simulated seconds, or five samples per simulated second. This reduces storage, processing time and repeated examples. A brief key press between samples can be missed.

**Why supply world data?** Two screenshots can look almost identical even when one car is traveling ten times faster than the other. Velocity helps distinguish those situations. The screenshot supplies visual context, while the game provides precise geometry and motion information. This design requires access to the simulator's observations during gameplay.

## 3. Preparing the dataset

[process_recordings.py](CNN%20Models/process_recordings.py) reads the recordings, pairs the inputs with labels, splits sessions and writes a searchable index.

### Turning keys into labels

Every label uses the same order, `[left, right, accelerate, brake]`. A one means pressed and a zero means released.

| Recorded action | Label |
|---|---|
| Idle | `[0, 0, 0, 0]` |
| Turn left | `[1, 0, 0, 0]` |
| Turn right | `[0, 1, 0, 0]` |
| Accelerate | `[0, 0, 1, 0]` |
| Accelerate and turn left | `[1, 0, 1, 0]` |
| Accelerate and turn right | `[0, 1, 1, 0]` |
| Brake | `[0, 0, 0, 1]` |
| Brake and turn left | `[1, 0, 0, 1]` |

This is **multi-label classification**. Several controls can be active at once, and all four can be released. The exporter skips examples missing an image or containing unsupported controls such as the handbrake.

### Keeping whole sessions together

The notebook selects the 21 sessions listed in the [submitted configuration](runs/efficientnet_b0/20261210_184739_793619/config.json). It uses seed 42 and checks the resulting split against that saved run. Additional recording folders are excluded unless the notebook selection changes.

| Split | Sessions | Frames in the submitted run | Purpose |
|---|---:|---:|---|
| Training | 14 | 32,690 | Update the model's weights |
| Validation | 7 | 14,401 | Measure performance and select thresholds |
| Independent test | 0 | 0 | No separate final estimate |
| **Total** | **21** | **47,091** | |

Frames recorded 0.2 seconds apart often show nearly identical scenes. Randomly splitting individual frames could put the beginning of a turn in training and the next instant in validation. That overlap can inflate the scores. Keeping each drive together reduces this risk.

The submitted run used partial data from two sessions. The supplied recordings contain fuller copies, so a new export can contain more frames. The notebook prints the actual counts. The results below describe the saved run.

### What the exporter creates

The command-line default is `processed_data/`. The notebook uses a temporary directory that the final cell removes after the demo.

| File or directory | Contents |
|---|---|
| `manifest.jsonl` | One index entry per sample with image and metadata references, labels and split |
| `metadata_schema.json` | Field definitions and categorical vocabularies fitted on training observations |
| `summary.json` | Processing settings, session assignments and counts |
| `train/`, `val/`, `test/` | Split-specific data, with no test examples in this configuration |

The exporter uses hard links where possible and can reference source images directly. Keep the original recordings available. The loader reads individual images and compressed observations as batches need them, which keeps memory use manageable.

You can regenerate the processed dataset from the original recordings. Playing with an existing checkpoint requires neither dataset preparation nor retraining.

## 4. Preparing the inputs

### Images

[efficientnet_b0.py](CNN%20Models/efficientnet_b0.py) uses the same image preprocessing for training and gameplay.

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
```

1. Resize the screenshot to 224 × 224 pixels. This keeps computation manageable for EfficientNet-B0. Resizing a wide image to a square can distort geometry and obscure small objects.
2. Convert the RGB image to a tensor with three channels and 150,528 values. An 8-bit value of 128 becomes approximately 0.502.
3. Subtract each channel's ImageNet mean and divide by its standard deviation. This matches the scale expected by the pretrained network.

### World observations

[world_metadata.py](CNN%20Models/world_metadata.py) divides each observation into five sections.

| Section | Contents |
|---|---|
| Context | Car state and general world information |
| Objects | Traffic and other entities |
| Roads | Road geometry |
| Blocks | City blocks |
| Districts | District information |

**Numbers** use a signed logarithm, `sign(x) × ln(1 + abs(x))`. For instance, −1,000 becomes approximately −6.91 and 10 becomes 2.40. This compresses large coordinates while preserving direction. A separate presence flag distinguishes a missing field from a recorded zero.

**Categories** such as object types use learned eight-number vectors called embeddings. The schema provides separate representations for missing and unfamiliar values. Only training observations determine the schema, so validation data cannot influence the vocabulary.

**Preventing shortcuts** also matters. The model never receives the target keys as input. The driving schema excludes fields such as the recording clock, frame identifiers, random seed, collision counter and previous steering value. Otherwise, the model might memorize when a familiar drive turns left or simply repeat the last steering command.

## 5. Model architecture

[multimodal.py](CNN%20Models/multimodal.py) combines the two input branches into one classifier.

```mermaid
flowchart TD
    A["RGB image · 3 × 224 × 224"] --> B[EfficientNet-B0]
    B --> C[1280 image features]
    D[Context, objects, roads, blocks and districts] --> E[World encoder]
    E --> F[128 world features]
    C --> G[Concatenate 1408 features]
    F --> G
    G --> H[Linear layer with 256 outputs]
    H --> I[ReLU]
    I --> J[20 percent dropout during training]
    J --> K[Four logits]
    K --> L[Sigmoid for prediction]
    L --> M[Left, right, accelerate and brake scores]
```

## 6. EfficientNet-B0 and transfer learning

A convolutional neural network, or CNN, learns filters that respond to visual patterns. Early layers can detect edges, colors and textures. Deeper layers combine features into more complex patterns that may help identify road boundaries, traffic or intersections.

EfficientNet-B0 is a compact image network. That makes it a practical starting point when the game must run alongside the model. The project uses **transfer learning** to reuse visual features learned from ImageNet.

```python
weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)
model.classifier = nn.Identity()
```

Replacing the original classifier with an identity layer exposes 1,280 image features. The optimizer updates the entire image network during training, allowing those features to adapt to the game.

## 7. Encoding a changing number of objects

A frame might contain three vehicles, the next five, and another only two. To process them together, the loader pads each section to the largest count in the batch and marks real entries with a mask.

```text
Frame A    Car1  Car2  Car3   —     —       Mask  1 1 1 0 0
Frame B    Car1  Car2  Car3  Car4  Car5     Mask  1 1 1 1 1
Frame C    Car1  Car2   —     —     —       Mask  1 1 0 0 0
```

Each section has its own small network. Within that section, every entity passes through the same two 64-unit linear layers, each followed by ReLU. The mask excludes padding from the summaries.

| Summary | Features | What it captures |
|---|---:|---|
| Mean | 64 | Average response across entities |
| Maximum | 64 | Strongest response for each feature |
| Log-scaled count | 1 | Number of entities |
| **Total per section** | **129** | |

Five sections produce 645 features. A linear layer and ReLU reduce them to **128 world features**. This design handles variable counts without cutting off objects or depending on list order. Pooling can lose details about relationships between individual vehicles and roads.

## 8. Combining both inputs

The model joins 1,280 image features and 128 world features into one vector of 1,408 values. This is called **feature-level fusion**. The classifier can learn interactions such as how speed changes the appropriate response to an approaching bend.

```python
nn.Sequential(
    nn.Linear(1408, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 4),
)
```

The first layer combines the inputs. ReLU keeps positive values and sets negative values to zero, allowing the network to learn nonlinear relationships. During training, dropout randomly disables about 20% of intermediate activations to discourage reliance on individual features. Validation and gameplay disable dropout.

The final layer produces four raw scores called **logits**.

## 9. From logits to controls

Sigmoid converts each logit to a score between zero and one. For the left-turn example, imagine the following outputs.

| Action | Logit | Sigmoid score | Decision at 0.50 |
|---|---:|---:|---|
| Left | 2.2 | 0.900 | Press |
| Right | −1.8 | 0.142 | Release |
| Accelerate | 1.5 | 0.818 | Press |
| Brake | −3.0 | 0.047 | Release |

The resulting vector is `[1, 0, 1, 0]`, matching A and W. Sigmoid lets each action cross its own threshold. Softmax would force the scores to sum to one, making simultaneously active controls compete for probability.

Treat these outputs as decision scores. Weighted training means a score of 0.90 does not necessarily imply a 90% chance of being correct.

## 10. What happens during training

[cnn_training.py](CNN%20Models/cnn_training.py) uses the defaults in [training_config.json](CNN%20Models/training_config.json).

| Setting | Default | Why it matters |
|---|---|---|
| Epochs | 5 | Five passes over the training set |
| Batch size | 8 | Limits memory use for images and variable-sized observations |
| Optimizer | AdamW | Adapts updates to individual parameters |
| Learning rate | 0.0001 | Allows gradual fine-tuning |
| Loss | Weighted binary cross-entropy with logits | Scores each control and emphasizes rare positive examples |
| Validation | Every epoch | Tracks performance on held-out sessions |
| Seed | 42 | Makes the session split reproducible |

An **epoch** is one pass through the training examples. A **batch** is the group used for one parameter update. The submitted run had 32,690 training examples. With batches of eight, that gives 4,087 updates per epoch, including the last partial batch. Five epochs give 20,435 updates and 163,450 sample presentations.

```mermaid
flowchart TD
    A[Load a batch] --> B[Predict four logits per example]
    B --> C[Calculate weighted loss]
    C --> D[Backpropagate gradients]
    D --> E[Update weights with AdamW]
    E --> F{More batches?}
    F -->|Yes| A
    F -->|No| G[Validate without updating weights]
```

The core loop, simplified to show the learning steps, looks like this.

```python
for epoch in range(5):
    model.train()
    for images, metadata, labels in train_loader:
        optimizer.zero_grad()
        logits = model(images, metadata)
        loss = binary_cross_entropy_with_logits(
            logits, labels, pos_weight=positive_weights
        )
        loss.backward()
        optimizer.step()
```

1. Clear accumulated gradients from the previous batch.
2. Run both branches and the classifier to produce predictions.
3. Calculate how strongly each prediction disagrees with its recorded label.
4. Backpropagate the loss to calculate how changing each parameter would affect it.
5. Let AdamW update the CNN, world encoder, embeddings and classifier together.

Training batches are shuffled each epoch. Validation keeps the weights fixed.

## 11. Why weight the loss?

If a controller brakes on only 50 of 1,000 frames, a model that always releases the brake gets 95% brake accuracy while missing every braking event. This is **class imbalance**.

[driving_calibration.py](CNN%20Models/driving_calibration.py) computes a positive weight for each action using only training data. It divides released examples by pressed examples and limits the result to the range 1 through 20.

| Action | Positive weight in the saved run |
|---|---:|
| Left | 1.004 |
| Right | 1.019 |
| Accelerate | 1.104 |
| Brake | 20.000 |

For a pressed control, the loss contribution is `−weight × ln(score)`. For a released control it is `−ln(1 − score)`. PyTorch computes this directly from logits for numerical stability.

Imagine the expected label is `[1, 0, 1, 0]` and the scores are `[0.25, 0.10, 0.80, 0.05]`. At a 0.50 threshold, the model misses left but gets the other three controls right. The loss also reflects how confident each prediction was. A left score of 0.01 incurs a larger penalty than 0.49.

Weighting makes missed braking examples more influential. It can also encourage false brake predictions. A controlled comparison would be needed to isolate the effect of weighting on this model.

## 12. Why AdamW and a small learning rate?

AdamW tracks running estimates of gradients and their squared magnitudes to adapt updates for each parameter. It applies weight decay separately to help regularize the model.

A learning rate of 0.0001 is a conservative starting point for adjusting pretrained image features while learning new layers. A much larger rate can destabilize training, while a much smaller rate can slow progress. The saved run does not establish an optimal rate or epoch count.

## 13. Validation and actual results

After each epoch the model switches to evaluation mode. It disables dropout and gradient calculations and evaluates all seven validation sessions. The following values come from the [saved training history](runs/efficientnet_b0/20261210_184739_793619/history.json) using the initial 0.50 decision threshold for accuracy.

| Epoch | Training loss | Validation loss | Training accuracy | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.7122 | 0.5980 | 67.17% | 73.17% |
| 2 | 0.5522 | 0.5111 | 76.45% | 78.52% |
| 3 | 0.4713 | 0.4868 | 79.75% | 79.88% |
| 4 | 0.4189 | **0.4590** | 82.03% | 80.61% |
| 5 | **0.3778** | 0.4697 | **83.92%** | **82.50%** |

![Training and validation curves from the submitted run](runs/efficientnet_b0/20261210_184739_793619/training_curves.png)

Validation accuracy rose each epoch. Validation loss reached its minimum in epoch four and rose slightly in epoch five. Both can happen together because accuracy counts correct decisions while loss also penalizes confident mistakes. One increase alone cannot establish overfitting. The checkpoint uses the final epoch. Comparing that checkpoint with the lowest-loss epoch would be a useful experiment.

## 14. Reading the metrics

```text
Expected     1  0  1  0
Predicted    1  0  0  0
Correct      ✓  ✓  ✗  ✓
```

For this frame, **per-action accuracy** is 75% because three of four controls match. **Exact-match accuracy** is zero because one control differs.

| Metric | Question it answers |
|---|---|
| Precision | Of the predicted presses, how many matched a recorded press? |
| Recall | Of the recorded presses, how many did the model detect? |
| F1 | How well did the model balance precision and recall? |

F1 is the harmonic mean, `2 × precision × recall / (precision + recall)`. It helps expose poor performance on rare actions that overall accuracy can hide.

![Per-action confusion matrices for the saved run](runs/efficientnet_b0/20261210_184739_793619/confusion_matrix.png)

## 15. Selecting decision thresholds

After the final validation pass, the code tries thresholds from 0.05 through 0.95 in steps of 0.01. It chooses the highest validation F1 for each action and favors thresholds nearest 0.50 on ties. This changes decisions without retraining the network.

| Action | Initial threshold | [Saved threshold](runs/efficientnet_b0/20261210_184739_793619/thresholds.json) | Default live threshold for this checkpoint |
|---|---:|---:|---:|
| Left | 0.50 | 0.39 | 0.54 |
| Right | 0.50 | 0.51 | 0.66 |
| Accelerate | 0.50 | 0.40 | 0.40 |
| Brake | 0.50 | 0.20 | 0.90 |

| Validation metric | Initial thresholds | Saved thresholds |
|---|---:|---:|
| Per-action accuracy | 82.50% | **85.37%** |
| Exact-match accuracy | 52.32% | **59.37%** |

The same validation examples were used to choose and score the thresholds. These figures describe imitation on recorded frames. An independent test set would give a less biased estimate of performance on new drives.

## 16. Saving the trained model

The [submitted run](runs/efficientnet_b0/20261210_184739_793619) contains six files.

| File | Purpose |
|---|---|
| `final.pt` | Model weights, schema, action labels, thresholds, optimizer state, configuration and epoch metrics |
| `config.json` | Training settings and dataset split |
| `history.json` | Metrics for each epoch |
| `thresholds.json` | Selected threshold for each control |
| `confusion_matrix.png` | Counts of correct and incorrect action decisions |
| `training_curves.png` | Loss and accuracy through training |

Saving the schema alongside the weights ensures that gameplay uses the same field meanings and ordering as training. Two vectors can have identical lengths and still represent completely different information.

## 17. Driving in the game

[efficientnet_bot.py](Freeway-Drift/efficientnet_bot.py) loads the checkpoint and repeatedly predicts actions. Using trained weights to make predictions is called **inference**.

```mermaid
flowchart TD
    A[Current game state] --> B[Capture screenshot and world observation]
    B --> C[Apply training transforms and saved schema]
    C --> D[Predict four action scores]
    D --> E[Apply live thresholds]
    E --> F[Resolve conflicting controls]
    F --> G[Update vehicle physics]
    G --> A
```

The default live controller raises each steering threshold by up to 0.15, capped at 0.95, sets the brake threshold to 0.90 and leaves the acceleration threshold unchanged. It also applies three rules.

- Simultaneous left and right cancel out.
- Braking suppresses acceleration.
- The model uses normal acceleration and the full forward speed limit.

For example, a brake score of 0.35 crosses the submitted threshold of 0.20 but falls below the live threshold of 0.90. The game therefore releases the brake in that situation. These manual adjustments require no retraining.

**The 85.37% figure describes the saved validation thresholds.** Live decisions can differ because of the threshold adjustments, conflict handling and speed limit. Each live action also changes the next scene the model encounters.

## 18. What Run All does

The [notebook](Freeway%20Drift%20-%20Training%20and%20Demo.ipynb) coordinates the scripts. With the original recordings available, Run All performs these steps.

1. Check the environment and dependencies.
2. Read the submitted session list and locate all 21 recordings.
3. Prepare the dataset in the temporary directory.
4. Check the session split and display actual frame counts.
5. Initialize the world encoder and EfficientNet-B0 with pretrained weights by default.
6. Train for five epochs by default, validating after each epoch.
7. Select action thresholds and save the new checkpoint.
8. Display the training curves, confusion matrices and metrics.
9. Run [evaluate_efficientnet.py](CNN%20Models/evaluate_efficientnet.py) on 32 evenly spaced validation frames using the runtime prediction thresholds.
10. Launch a demonstration with the new checkpoint.

**The 32-frame limit applies only to the separate runtime check.** Training and validation use all eligible frames in their respective sessions. The runtime check compares thresholded predictions against recorded labels. It does not simulate the consequences of steering, acceleration or collisions.

## 19. Limitations and useful next experiments

### Errors can accumulate during gameplay

A small steering error can move the car toward a wall. The next view may be unfamiliar, making another error more likely. This difference between recorded situations and those encountered under the model's own control is called **covariate shift**. Collecting examples of corrective driving could help.

### The model has no explicit memory

Each prediction uses one image and the current physical state. Velocity provides motion information, but the model does not remember earlier images. Comparing single-frame inference with stacked frames or a recurrent network could show whether temporal context improves control.

### Braking remains difficult

Only 677 of 14,401 validation frames contained a brake press, about 4.7%. At the saved threshold, brake precision was about 20.2%. Roughly one in five predicted presses matched the recording. Additional braking examples and experiments with positive weights and thresholds could clarify the tradeoff between missed brakes and unnecessary stops.

### There is no independent test set

Reserve entire additional drives for a final evaluation after choosing the model and thresholds. With more sessions, a 70% training, 15% validation and 15% test split would be one reasonable starting point.

### Matching keys measures only part of driving quality

One missed turn can outweigh hundreds of correct routine decisions. For a live comparison, run controllers on the same unseen city and traffic seeds for equal durations. Track collisions per minute, distance traveled, road coverage, average speed, stationary time and successful intersections. Report several runs so one unusually easy route cannot dominate the conclusion.

## 20. Design decisions at a glance

| Decision | Reason | Tradeoff |
|---|---|---|
| Behavioral cloning | Learn directly from recorded controls | Inherits gaps in the recorded behavior |
| Session-level split | Reduce overlap between neighboring frames | Fewer independent groups to evaluate |
| Pretrained EfficientNet-B0 | Reuse visual features with manageable compute | ImageNet differs from the game |
| Images plus metadata | Combine appearance with precise motion and geometry | Requires simulator data at runtime |
| Padding, masks and pooling | Handle varying numbers of objects | Summaries lose some relationships |
| Independent sigmoid outputs | Allow simultaneous key presses | Conflicting predictions need resolution |
| Weighted loss | Give rare brake presses more influence | Can increase false positives |
| Dropout | Reduce reliance on individual features | Adds randomness during training |
| Per-action thresholds | Tune the precision and recall balance | Requires fresh data to evaluate fairly |
| Live controller rules | Adjust driving behavior without retraining | Live behavior differs from saved validation results |

## 21. One-minute presentation summary

We trained a driving controller for Freeway Drift using behavioral cloning. We collected 21 gameplay sessions automatically, pairing screenshots and world observations with the driving controls used at each moment. We kept 14 sessions for training and seven for validation so neighboring frames from the same drive stayed together.

A pretrained EfficientNet-B0 network processes the image. A second network processes vehicle motion, traffic and road geometry. The classifier combines those features and predicts four controls independently, allowing the car to steer and accelerate at the same time.

We trained for five epochs using AdamW and weighted binary cross-entropy to give rare actions such as braking more influence. After selecting thresholds on the validation sessions, the submitted model matched 85.37% of individual control decisions and all four controls together on 59.37% of frames. Those scores measure how closely the model imitated recorded inputs. Evaluating how well it drives requires running the controller in the game and measuring outcomes such as collisions and distance traveled.
