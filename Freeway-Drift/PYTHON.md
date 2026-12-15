# Freeway Drift in Python

The native Python version runs with Pygame. Simulation, rendering, recording,
and policy code live in separate files. Run the desktop application with
`python game.py` for hybrid driving or `python game.py --manual` for keyboard control.

## Run

Follow the [project setup instructions](../README.md) to install dependencies and launch the game.

| Key | Action |
| --- | --- |
| WASD / arrows | Accelerate, brake/reverse, steer |
| Space | Handbrake |
| R | Reset player; increment recording segment |
| N | Generate a new city; close the active recording |
| Escape | Pause/resume; pausing closes the active recording |
| B | Toggle the current controller |
| M | Toggle hybrid and manual control on a default launch |
| F9 | Start/stop recording |
| T | Toggle traffic |
| G | Toggle local occupancy zones |
| 1 / 2 / 3 | Select Ferrari / Weekender / Explorer |

Manual driving pauses and closes recording on focus loss. Held keyboard controls
are cleared on focus loss, and Escape pauses the game.
The window includes an isometric city, three car physics profiles, traffic,
building/boundary collisions, skid/impact effects, HUD and minimap.
The Python city uses a procedural street network with varied spacing, side
streets, a perimeter ring and downtown, industrial, residential, commercial and
park districts. All intersections are connected. The map size, pastel palette,
isometric projection and fixed simulation steps are preserved. Traffic follows
continuous central avenues.
It is not a byte-for-byte replay engine for old browser sessions.

The CLI chooses a random city seed on each launch. Use `--seed 8224` (or the seed
shown on the HUD) to reproduce a layout. `World()` remains deterministic by
default for Python training code. R keeps the map; N replaces it and closes any
active recording. Press F9 to begin a session in the new city.

## Recording every world frame

```sh
python game.py --record
python game.py --record --image-interval 0
```

Each session streams into its own `recordings/drive-.../` directory:

| File | Contents |
| --- | --- |
| `frames.jsonl.gz` | World context and chosen action for each screenshot, or every frame in state-only recordings |
| `frames/*.png` | Optional world images, fitting 960 x 540; excludes HUD, minimap and detection overlay |
| `inputs.jsonl` | One input sample per PNG, or input transitions and lifecycle events in state-only recordings |
| `session.json` | Schema 3 metadata, initial/final state, counts and completion status |

PNG interval defaults to 0.2 simulated seconds; `--image-interval 0` saves every
frame. Rendered recordings save state and inputs only when a PNG is saved.
Headless recordings without rendering save state every frame with `image: null`.
Recording stops after 480 simulated seconds (8 minutes) by default;
`--max-record-seconds 0` removes that limit. F9 starts another session. Recording
streams gzip logs and uses low compression for lossless PNGs to reduce
time spent encoding images. Full-world state logs are large;
plan for hundreds of MiB per minute, plus PNGs, depending on the scene.

Each row includes `frame`, `record_frame`, `simulation_time_s`, monotonic
`elapsed_ms`, anchored Unix `epoch_ms`, `segment`, `keys_held`, `controller`,
`actions`, `car`, `camera`, `settings`, `rng_state`, `collisions`, `scene`, and
`world`. Wall time and simulation time are separate: interactive play advances
one fixed step per loop, so under load the game slows. Headless play runs as
fast as possible.

`world.objects` includes **every** building, tree, lamp, bench, traffic vehicle,
fountain, particle and skid, including objects behind the car or outside the
image. Disabled traffic remains present with `active: false` and zero velocity.
Road layout, park geometry and world bounds are included separately in `world`.
`world.city` contains the generator version and seed, street coordinates, actual
road rectangles with intersection endpoints, blocks and district centers.
`world.roads.segments_field` points to `city.roads`; the old regular-grid
`indices` field is replaced by this generated network. Terrain grip, drawing
and the minimap all use the same road rectangles.
Objects use stable IDs, world center coordinates, dimensions, heading, world
velocity, `solid`, `active`, and:

- `relative_position.x/y`: car-relative position, with X forward and Y right.
- `relative_center.forward/right`: center relative to the controlled car.
- `relative_velocity.forward/right`: object velocity minus player velocity,
  rotated into the player's axes; this is not a rotating-frame time derivative.
- `relative_heading`: wrapped heading difference in radians.
- `distance`: Euclidean center distance in world units.
- `lanes`: positive-area overlap with left/center/right lookahead corridors.

The player's `car.relative_position` is always `{"x": 0.0, "y": 0.0}`;
`car.relative_heading` is zero. Every object, including every building and
traffic car, has `relative_position` in that same frame. For example,
`{"x": 100, "y": -20}` means 100 units ahead and 20 units to the left.
These positions update when the car moves or turns. `relative_center` retains
the same values under the names `forward` and `right` for existing policies.
Use `relative_heading` for an object's orientation relative to the car.
The ordinary `x`, `y`, and `a` fields retain world positions and headings for
rendering, map reconstruction and replay. Recorded initial/final states and
every frame include the new fields; existing recordings are unchanged.

Footprint corners can be reconstructed from the center, heading and dimensions
with `scene_labels.corners`; redundant corner coordinates are omitted from logs.
Forward follows the car heading; positive right is clockwise in the game's
screen-down world coordinates. These units are not calibrated meters. Buildings
and active traffic are solid; trees and furniture are decorative, matching the
original gameplay. Boundaries are collision constraints in `world.bounds`.
Traffic velocities describe the current lane motion, zero when blocked; wrapping
a traffic car at the map edge is a teleport. Skids also have a relative endpoint.
Particles include height, lifetime and velocity; skids include lifetime.

`scene.labels` keeps the three independent obstacle occupancy labels, with
`scene.zones` and `scene.config`. Use `--lookahead 200` to change detection distance
(10–500). This distance limits occupancy zones, **not** world recording.
When rendering, objects also include clipped `bbox_normalized` image boxes;
PNG-bearing rows include `bbox_pixels` in saved image coordinates. Boxes describe
approximate full volumes and are not occlusion-aware. State-only headless runs
have no image boxes or viewport. Frame state and pixels are captured together
before stepping the simulation. A normal exit finalizes streams and metadata;
force-killing the process can leave the final gzip block incomplete.

## Hybrid driving

From the repository root, start both controllers with the following command.

```bash
.venv/bin/python Freeway-Drift/game.py
```

The game starts with recovery PPO (`rl/models/ppo/recovery.pt`) driving while
EfficientNet loads its first prediction. Use `--checkpoint PATH` to pick a CNN
instead of the latest trained run. Press **M** to toggle manual and hybrid driving.
The HUD highlights the driver in green and shows both confidence scores.
The switch counter and last handoff stay visible, including the simulation
time and reason. "CNN delayed" means the latest prediction is too old for
a handoff, even if the CNN score is higher.

PPO's nine action probabilities are summed by control to get four press scores.
For each model, the displayed confidence averages the distance of those four
scores from their decision thresholds, scaled to the available range on each
side. PPO uses 0.5 for scoring and still executes its highest-probability joint
action. The CNN uses its live thresholds. These scores measure decisiveness.
They cannot predict which controller will drive better.

A challenger needs an eight percentage point lead by default. Set
`--switch-margin 0.15` to require a 15-point lead. Each switch has a short hold.
A CNN handoff requires a prediction at most 0.25 seconds old.
The hold lasts half a simulated second unless the CNN prediction is over half a second old.
In that case the HUD shows -- for the CNN and PPO immediately takes over.

Windowed hybrid play targets 30 rendered frames and 60 physics steps per second
with CNN inference in a separate process. Hybrid mode defaults to one CPU
inference thread. Override it with `--threads`. Headless play waits for a CNN
prediction each step, so the timing of switches can differ.

## Optional recovery

Use `--recovery` alone for keyboard driving with stuck-only assistance, or
`--efficientnet --recovery` for CNN driving with [stuck-only assistance](rl/README.md).

## Recorded controls and model playback

Use `python game.py --efficientnet` to start with the trained model driving.
In the game window, EfficientNet runs in the background on paired screenshots
and world observations. Physics targets 60 steps per second and keeps using the
latest completed controls while the next prediction runs. Slower devices can
therefore have a delay between seeing a turn and steering. Headless runs still
wait for a fresh prediction on every step.

Model control uses 70% steering input for both left and right turns.
Manual steering retains full strength. The model uses normal acceleration and
75% of each car’s forward speed limit. Model control raises the default left and right thresholds by up to 0.15, capped at 0.95
unless the checkpoint already uses a higher value.
The game defaults to a brake threshold of 0.90 for model control. If the model
activates both accelerator and brake, the game applies the brake.
Press M to switch between the model and manual control.

**Action alignment:** frame N is the observation **before** its recorded action
is applied. That action advances the simulation to frame N+1, and the next
recorded sample can be several simulation frames later. Do not join sequences
across resets, controller switches, or session boundaries. New recordings use
schema 3 and differ from the legacy browser's schema 2.

In the training labels, `w` is acceleration, `s` is braking or reverse,
and `a` and `d` are left and right steering. `keys_held` can contain several
labels at once. Analog steering remains in `actions.steering`. For rendered
recordings, each `inputs.jsonl` sample includes the relative PNG path.

Read data with the standard library:

```python
import gzip, json
from pathlib import Path

session = Path('recordings/drive-...')
with gzip.open(session / 'frames.jsonl.gz', 'rt') as stream:
    for line in stream:
        frame = json.loads(line)
        objects = frame['world']['objects']
        target = frame['actions']
        image_path = session / frame['image'] if frame['image'] else None
```

To try a short headless drive with the trained checkpoint:

```sh
python game.py --efficientnet --headless --steps 120 --seed 8224
```
