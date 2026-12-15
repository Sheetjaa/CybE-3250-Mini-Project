# How Freeway Drift switches between RL and CNN

**Recovery PPO (RL) starts in control.** The game gives the other model control when its confidence leads by **more than 8 percentage points**, subject to two timing rules. The current driver normally keeps control for at least half a second. The CNN can take over only with a prediction at most 250 milliseconds old.

The exception is a missing or expired CNN prediction. **RL takes over immediately if the CNN result is older than 500 milliseconds**, even during the hold.

The game applies one model's complete action at a time. It never averages the steering commands or combines one model's steering with the other's acceleration. The switching code lives in [Hybrid.choose](Freeway-Drift/hybrid.py).

## 1. When does the driver change?

The game checks these rules in order on each active hybrid game loop. All times use the **simulation clock**.

| Priority | Condition | Result |
|---|---|---|
| 1 | No CNN result, or its input is more than 500 ms old | Use RL immediately |
| 2 | Less than 500 ms since the last switch | Keep the current driver |
| 3 | RL is driving and the CNN input is more than 250 ms old | Keep RL |
| 4 | The other model's confidence exceeds the current score plus the switch margin | Switch to the other model |
| 5 | Otherwise | Keep the current driver |

The first decision after startup or reset has no hold. The timer starts when the driver actually changes. A confidence lead only needs to exist at an eligible decision. It does **not** have to persist for 500 ms.

```mermaid
flowchart TD
    A[Read current RL and latest CNN results] --> B{CNN missing or older than 500 ms?}
    B -->|Yes| R[Use RL]
    B -->|No| C{Less than 500 ms since a switch?}
    C -->|Yes| K[Keep current driver]
    C -->|No| D{RL driving and CNN older than 250 ms?}
    D -->|Yes| K
    D -->|No| E{Other score exceeds current score plus margin?}
    E -->|Yes| S[Switch driver and restart hold timer]
    E -->|No| K
```

**Why two age limits?** A CNN result aged 350 ms may keep steering if the CNN already has control. That same result cannot take control from RL. This gives an active CNN time to finish its next prediction while preventing an older command from initiating a handoff.

The code accepts a CNN handoff at exactly 250 ms. A result at exactly 500 ms can still be used by an active CNN. The hold ends at exactly 500 ms. The confidence comparison uses strict `>`, so a tie or an exact 8-point lead leaves the driver unchanged. The HUD rounds percentages, while the comparison uses the underlying scores.

## 2. What does confidence mean?

Confidence measures **how far each model's control scores are from its decision boundaries**. A strong decision to release a control counts just as much as a strong decision to press it. The score does not estimate collision risk, driving accuracy, or the probability of a successful recovery.

Both models receive a score for each of four controls — left, right, accelerate and brake. Let `p` be the score for pressing a control and `t` its threshold. The [confidence function](Freeway-Drift/hybrid.py) measures the distance from the threshold as a fraction of the available distance on that side.

```python
if p >= t:
    margin = (p - t) / (1 - t)
else:
    margin = (t - p) / t

confidence = (left_margin + right_margin + accelerate_margin + brake_margin) / 4
```

At the threshold, the margin is zero. At either endpoint, 0 or 1, it is one. Each control contributes equally. For example, a brake score of 0.09 against a threshold of 0.90 gives a margin of 0.90. The CNN is strongly favoring **releasing** the brake.

### CNN — four independent outputs

[EfficientNet-B0](Freeway-Drift/efficientnet_bot.py) processes a screenshot and its matching world observation. A sigmoid converts each output into a control score. The confidence calculation uses the same live thresholds as the controller.

| Control | [Saved threshold](runs/efficientnet_b0/20261210_184739_793619/thresholds.json) | Live threshold | Example score | Margin |
|---|---:|---:|---:|---:|
| Left | 0.39 | 0.54 | 0.770 | 0.50 |
| Right | 0.51 | 0.66 | 0.132 | 0.80 |
| Accelerate | 0.40 | 0.40 | 0.940 | 0.90 |
| Brake | 0.20 | 0.90 | 0.090 | 0.90 |

The example CNN confidence is **77.5%**. The CNN would steer left and accelerate. These thresholds apply to the submitted checkpoint with default gameplay settings. Other checkpoints or a `--threshold` override can change them.

The CNN cancels opposing steering inputs and gives braking priority over acceleration. It applies 70% steering strength. Both models use the same acceleration and full forward speed limit. These adjustments affect the action applied to the car. The confidence calculation still uses the original four scores.

### RL — nine joint actions

[Recovery PPO](Freeway-Drift/rl/ppo.py) produces a probability distribution over [nine combinations](Freeway-Drift/rl/environment.py). It executes the most probable combination. To compare its confidence with the CNN, the game sums probabilities across every combination that presses a given control.

Here is an illustrative PPO distribution for the same decision.

| Motion | Left | Straight | Right | Row total |
|---|---:|---:|---:|---:|
| Accelerate | **0.60** | 0.10 | 0.05 | 0.75 |
| Coast | 0.05 | 0.10 | 0.02 | 0.17 |
| Brake/reverse | 0.03 | 0.04 | 0.01 | 0.08 |
| **Column total** | **0.68** | **0.24** | **0.08** | **1.00** |

Using 0.50 as the scoring threshold for every RL control gives the following margins.

| Control | Summed probability | Margin |
|---|---:|---:|
| Left | 0.68 | 0.36 |
| Right | 0.08 | 0.84 |
| Accelerate | 0.75 | 0.50 |
| Brake | 0.08 | 0.84 |

The mean is **63.5%**. PPO still executes the highest-probability joint action, accelerating left at 0.60. The four summed probabilities are used only for scoring.

In this example the CNN leads by **14 percentage points**. If RL is driving, the hold has expired and the CNN result is fresh enough, the game switches to the CNN. Both models chose the same direction and pedal, so **a real switch may produce no obvious change in the car's direction**. The HUD identifies the driver.

## 3. A switch sequence, frame by frame

These are illustrative decisions using the default margin. CNN age is measured from when the input scene was captured, including time spent waiting for inference.

| Simulation time | RL | CNN | CNN age | Driver after check | Reason |
|---:|---:|---:|---:|---|---|
| 0.00 s | 64% | — | — | RL | Waiting for the first CNN result |
| 0.20 s | 63.5% | 77.5% | 200 ms | CNN | CNN leads by 14 points and can take over |
| 0.45 s | 90% | 60% | 100 ms | CNN | Only 250 ms since the switch |
| 0.75 s | 90% | 60% | 120 ms | RL | Hold expired and RL leads by 30 points |
| 1.35 s | 50% | 95% | 350 ms | RL | CNN result is too old to take over |
| 1.45 s | 50% | 95% | 100 ms | CNN | A newer prediction qualifies |
| 1.87 s | 50% | — | 520 ms | RL | CNN expired, overriding the hold |

There is no separate collision or stuck-car trigger. The [recovery checkpoint](Freeway-Drift/rl/models/ppo/recovery.pt) can take control on an open road, and the CNN can take control near an obstacle. The chooser considers confidence, prediction age and elapsed time since the last switch.

## 4. Why live and headless runs can differ

The [game loop](Freeway-Drift/game.py) runs recovery PPO in the game process and the CNN in a separate process during windowed hybrid play. It allows one CNN request at a time and uses the latest completed prediction while the next one runs. The models can therefore score slightly different moments.

- The window targets 30 rendered frames and 60 physics steps per second. One selected action can cover several physics steps.
- The supplied recovery checkpoint repeats its action for six physics frames. PPO refreshes on the first decision at or after that interval, or when its scene changes.
- In headless hybrid mode the game waits for CNN inference on each step. The result has zero simulated age at selection, so this mode cannot reproduce live inference delays.

## 5. Reading the HUD

The [display](Freeway-Drift/renderer.py) marks the active controller in green with **DRIVING**. The switch count and last handoff remain visible. The last handoff is highlighted for 1.5 simulated seconds and also printed in the terminal.

| HUD message | Meaning |
|---|---|
| Waiting for CNN | No completed CNN result is available yet |
| CNN delayed | RL is driving and the CNN result is older than 250 ms |
| CNN -- | The result is missing or older than 500 ms |
| Holding control | A switch just happened or the hold is still active |
| Lead required | The displayed margin is the lead needed to challenge the active driver |
| Last switch | Previous driver, new driver, simulation time and reason |

A visible CNN score can be too old to take over. For example, **CNN 96%, RL 40%, CNN delayed (300 ms)** means RL keeps driving. Lowering the switch margin will not fix that delay.

On a hybrid launch, **M** toggles manual and hybrid control. The keys **Esc, R, N, B, M, T, 1, 2 and 3** reset the chooser, discard pending results, clear the counter and last notice, and restore RL as the starting driver. These resets do not count as confidence switches.

## 6. Trying different settings

Run these commands from the repository root. The default desktop launch uses hybrid mode.

```bash
.venv/bin/python Freeway-Drift/game.py
```

For a comparison, keep the city seed fixed and vary the switch margin.

```bash
# Require a lead greater than 4 percentage points
.venv/bin/python Freeway-Drift/game.py --seed 8224 --switch-margin 0.04

# Require a lead greater than 15 percentage points
.venv/bin/python Freeway-Drift/game.py --seed 8224 --switch-margin 0.15
```

A lower margin makes confidence switches easier. A higher one favors the current driver. Neither changes the age limits or hold. The accepted range is 0 through 1. At 1, no confidence lead can exceed the margin.

Use `--switch-margin` to change the handoff rule. Use `--threshold` only if you intend to change the CNN's control decisions and confidence calculation. Hybrid mode defaults to one CPU inference thread. If the HUD frequently shows delays, compare `--threads 1` and `--threads 2` on the same city. Inference timing can vary even with a fixed seed.
