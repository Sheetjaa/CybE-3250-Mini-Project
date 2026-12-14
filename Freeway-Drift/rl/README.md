# Freeway Drift

The original game, DQN, and PPO share the same city and vehicle physics. Training writes checkpoints and compressed replays, and the dashboard plays those replays without loading a network.

## Confirmed PPO deployment

PPO training is complete. Both confirmed policies use deterministic inference by default. All other PPO and DQN checkpoints and their training results are retained for experimental comparison. [PPO model registry](models/ppo/index.json) · [DQN model registry](models/dqn/index.json)

| Checkpoint | Role | Final deterministic evaluation | Known limitation |
|---|---|---|---|
| [`rl/models/ppo/best-gameplay.pt`](models/ppo/best-gameplay.pt) | Normal driving and collision avoidance | Survived 45/50 one-minute, 36/50 two-minute, and 6/10 five-minute games on unseen 25-car starts. | Survival drops on longer drives. The independent parked-vehicle suite was 10/18, and stationary-obstacle retention fell short of the formal curriculum gate. [Gameplay evaluation](experiments/ppo-gameplay-optimization/REPORT.md) |
| [`rl/models/ppo/recovery.pt`](models/ppo/recovery.pt) | Standalone stuck and post-contact recovery | Recovered 105/120 (87.5%) on the balanced held-out suite and 125/140 (89.3%, or 93.3% with equal category weighting) on the wall-oversampled follow-up. | Building faces remain the weakest category, at 11/20 and 26/40 across the two suites. Failures often reverse without establishing sustained contact-free forward driving. [Recovery evaluation](experiments/ppo-specialized-recovery/REPORT.md) · [Follow-up](experiments/ppo-recovery-refined/REPORT.md) |

Run either policy from the project folder. The gameplay command selects the default PPO controller. The recovery command activates the standalone recovery controller at game start. For certified obstruction starts, use the separate recovery diagnostic.

```bash
../../.venv/bin/python Freeway-Drift/game.py --ppo-model
../../.venv/bin/python Freeway-Drift/game.py --ppo-model recovery
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --suite recovery --inference deterministic \
  --compare recovery=recovery --recovery-count 1 \
  --output Freeway-Drift/rl/experiments/my-recovery-check
```

## Run from the project folder

Use the shared lab Python from `CybE-3250-Mini-Project`. In VS Code, select `MasterFile/.venv/bin/python` to run from the terminal or editor.

```bash
../../.venv/bin/python Freeway-Drift/game.py
../../.venv/bin/python Freeway-Drift/game.py --bot
../../.venv/bin/python Freeway-Drift/rl/train.py --algo dqn --stage 1
../../.venv/bin/python Freeway-Drift/rl/train.py --algo dqn --stage 2 --preset focused-bonus --output Freeway-Drift/rl/experiments/my-obstacle-run
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --model renewable --suite fresh
../../.venv/bin/python Freeway-Drift/rl/visualization/dashboard.py
```

For module commands, run from `Freeway-Drift` and adjust the interpreter path:

```bash
../../../.venv/bin/python -m rl.visualization.dashboard
../../../.venv/bin/python -m rl.visualization.plots experiments/dqn-stage-1 --output learning.png
```

Open [the dashboard](http://127.0.0.1:8765) and select a run. For an archived focused pass, open `survival-stage4-focused-c-8224` and select `first-pass-01`. Use the same run with `decision-000000-08`, `decision-015000-08`, and `decision-030000-08` to compare the fixed start across training. The native viewer accepts an episode path through `python -m rl.visualization.dashboard --play FILE.json.gz` from the game folder.

The desktop game retains WASD/arrows, Space handbrake, B bot/manual, F9 recording, T traffic, N new city, and the original CNN recording format. For a short recording with state, synchronized inputs and images:

```bash
../../.venv/bin/python Freeway-Drift/game.py --headless --bot --steps 120 --render --record
```

The default game recording location remains `Freeway-Drift/recordings`. The original game documentation and CNN-compatible examples are in the archive.

## Experimental training and evaluation reference

### PPO

The [best gameplay checkpoint](models/ppo/best-gameplay.pt) uses deterministic actions. The 60,000-decision optimization snapshot passed every gameplay target on the 50-start validation suite, then survived 45/50 one-minute, 36/50 two-minute, and 6/10 five-minute games on untouched 25-car starts. The [gameplay optimization report](experiments/ppo-gameplay-optimization/REPORT.md) gives confidence intervals, the collision audit, the checkpoint comparison, and matched recordings.

The [best curriculum checkpoint](models/ppo/best-curriculum.pt) passed Stage 3 on the direct moving-traffic branch with clear-road retention. Stationary Stage 2 and formal Stage 4 remain open. The earlier [playable fallback](models/ppo/final-gameplay.pt) and its [mixed-training report](experiments/ppo-gameplay-mixed/REPORT.md) are available for comparison.

To drive with the selected PPO policy in the original game, use the first command. Press B to switch to manual controls or F9 to start a recording. Add `--stochastic` to watch sampled actions.

```bash
../../.venv/bin/python Freeway-Drift/game.py --ppo-model Freeway-Drift/rl/models/ppo/best-gameplay.pt
../../.venv/bin/python Freeway-Drift/game.py --ppo-model Freeway-Drift/rl/models/ppo/best-gameplay.pt --seed 8224
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --model Freeway-Drift/rl/models/ppo/best-gameplay.pt --stage 4 --suite validation --inference both
../../.venv/bin/python Freeway-Drift/rl/visualization/dashboard.py
```

The gameplay comparison uses 50 new cities and reports the two inference modes separately. A second `--action-seed` repeats stochastic inference on the same cases when the command uses the same output directory.

```bash
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --suite gameplay-validation --inference both --jobs 4 \
  --compare gameplay=Freeway-Drift/rl/models/ppo/best-gameplay.pt \
  --compare curriculum=Freeway-Drift/rl/models/ppo/best-curriculum.pt \
  --exclude-manifest Freeway-Drift/rl/experiments/ppo-gameplay-optimization-confirmation/configuration.json \
  --output Freeway-Drift/rl/experiments/my-gameplay-validation
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --suite gameplay-validation --audit gameplay --jobs 4 \
  --output Freeway-Drift/rl/experiments/my-gameplay-validation
```

The mixed gameplay branch starts from an existing moving- or full-traffic policy. It shuffles blocks of 20 episode starts with 12 full-traffic, five reduced-density, two clear-road and one stationary-obstacle start. All four use the same active survival reward. Validation uses the original Stage 4 gates and checks clear-road and reduced-density retention every 10,000 decisions. Progress records realized episode counts, action decisions and validation cutoffs per environment. Stationary obstacles are evaluated as a diagnostic.

```bash
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 4 --preset mixed-gameplay --learning-rate 0.0001 \
  --start Freeway-Drift/rl/experiments/ppo-final-b-8224/best-080000.pt \
  --output Freeway-Drift/rl/experiments/my-mixed-run
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 4 --resume --decisions 120000 \
  --output Freeway-Drift/rl/experiments/ppo-gameplay-mixed
```

The resume command used in this experiment restores the latest training checkpoint, including the optimizer, scenario RNG and remaining episode mix. `--decisions` is an absolute budget above the saved count.

The independent benchmark freezes the checkpoint digest in a scenario manifest and reuses that exact manifest when resuming the same output. It runs 50 separate 60-second games, 50 separate 120-second games, 10 five-minute games and 18 cases per diagnostic or retention task. Survival intervals use the Wilson method. Use a new output directory to generate a new suite.

```bash
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --model Freeway-Drift/rl/models/ppo/best-gameplay.pt \
  --suite independent --inference both --jobs 4 --output Freeway-Drift/rl/experiments/my-gameplay-benchmark
```

### Longer-horizon refinement and post-contact measurement

The gameplay refinement warmed from `best-gameplay.pt` and froze its 70,000-decision snapshot as `refined-gameplay.pt`. The original checkpoint remains the gameplay default. In the matched deterministic comparison, the refinement survived three more five-minute starts and repeated local routes in 63% of those episodes, compared with 10% for the baseline. The [refinement report](experiments/ppo-gameplay-refinement-validation/REPORT.md) includes both inference modes, the [resolved configuration](experiments/ppo-gameplay-refinement/configuration.json), training replays, and optimizer traces.

The matched benchmark ends at the first contact. The separate recovery diagnostic starts from 60 certified post-contact states and continues stepping the original game for 12 seconds with the frozen policy. The baseline escaped 37/60 with deterministic actions and the refinement escaped 31/60. The dashboard shows signed velocity, reverse maneuvers, detected obstructions and recovery outcomes. Each setup can be replayed side by side with the same recording index for the two models.

```bash
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --suite recovery --inference both --jobs 4 \
  --compare baseline=Freeway-Drift/rl/models/ppo/best-gameplay.pt \
  --compare refined=Freeway-Drift/rl/models/ppo/refined-gameplay.pt \
  --output Freeway-Drift/rl/experiments/my-recovery-diagnostic
../../.venv/bin/python Freeway-Drift/game.py --ppo-model Freeway-Drift/rl/models/ppo/refined-gameplay.pt
```

### Specialized recovery policy

Run normal gameplay with the preserved model:

```bash
../../.venv/bin/python Freeway-Drift/game.py --ppo-model
```

Compare the standalone recovery policy with the gameplay policy on certified starts:

```bash
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --suite recovery --inference both --jobs 4 \
  --compare gameplay=best-gameplay --compare recovery=recovery \
  --recovery-count 20 --near-obstruction-fraction .25 \
  --exclude-manifest Freeway-Drift/rl/experiments/ppo-specialized-recovery/configuration.json \
  --output Freeway-Drift/rl/experiments/my-specialized-recovery-test
```

The [recovery report](experiments/ppo-specialized-recovery/REPORT.md) includes the frozen checkpoint selection, validation curves, untouched results and paired dashboard replays. To reproduce training from the preserved gameplay policy, use `rl/train.py --algo ppo --stage 4 --preset specialized-recovery --start best-gameplay` and pass the saved [case bank](experiments/ppo-specialized-recovery/cases.json) with `--recovery-bank` and a fresh `--output`. The specialized controller runs independently of normal gameplay.

The [building-face refinement](experiments/ppo-recovery-refined/REPORT.md) warm-started from `recovery.pt` and ran for 30,000 decisions. The matched evaluation found a 10-point loss in deterministic corner recovery. The separate `recovery-refined.pt` checkpoint is available for experimental comparison. The report includes category results, paired confidence intervals, and dashboard replays.

From `Freeway-Drift`, run `python -m rl.train --algo ppo --stage all` with the shared lab interpreter. From the parent project folder, use the commands below.

```bash
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage all
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage all --resume
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 1 --seed 9199
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 2
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 2 --resume --decisions 200000
../../.venv/bin/python Freeway-Drift/rl/visualization/dashboard.py
```

Stationary obstacles, reduced-density moving traffic, and full game traffic follow the traffic-free stage. Stage 1 initializes randomly. Each subsequent stage starts with the preceding stage's validated actor and critic and a fresh Adam optimizer and rollout buffer. The game integration accepts `game.py --ppo-model PATH` and optional `--stochastic`. To evaluate a checkpoint with both action-selection methods, use `evaluate.py --model PATH --suite fresh --inference both`.

The default sequence starts at 100,000 decisions per stage, validates every 20,000 decisions on 18 fixed starts, and can extend a learning stage toward 300,000 decisions. A stage advances only when its current validation and every previous-stage regression suite pass. The sequence can make one evidence-triggered retry per task for the observed repetition or early stationary-vehicle contact failures. The stationary-obstacle retry widens training bypasses while keeping validation fixed. See `configs/ppo.json` for thresholds and resolved hyperparameters. `--output` is a run-name prefix for `--stage all` and a run directory for an individual stage. Each stage has its own `configuration.json`, `progress.json`, `learning.png`, `held_out.json`, checkpoints, compressed replays, and numerical optimizer examples. Promoted policies are copied under `models/ppo/`.

The dashboard provides pause, rewind, playback speed, side-by-side comparisons, sensor rays, all nine action probabilities and logits, critic values, reward components, and collision events. In a PPO run, compare `decision-000000-00` with the same `-00` scenario at later checkpoints, or watch the recent `train-*` episodes. Training uses headless physics and keeps the latest 300 training recordings plus selected examples and fixed validation recordings.

The first full curriculum attempt stopped at Stage 2 after its retry. Both seeds earned a Stage 1 validation promotion. See [the experiment report](experiments/ppo-8224-stage-2-retry/REPORT.md) for the held-out results, failure analysis and numerical optimizer examples.

The follow-up stationary-obstacle presets start from the already promoted checkpoint for the chosen seed. `obstacle-practice` transfers its weights unchanged. `obstacle-practice-zero` zeroes only the ten previously inactive vehicle-input columns in both networks. Both use single-car, 60-second practice with one traffic-free episode per four episodes. Practice density can increase only after reliable clearance, genuine passes or detours, and traffic-free retention. The original 12-car validation suite still controls promotion. Use `--continue-curriculum` to move on to Stages 3 and 4 only after Stage 2 passes.

The [stationary-obstacle investigation](experiments/ppo-stage2-obstacle-audit/REPORT.md) compares transfer and reward arms and records the simulator-only feasibility checks. The dashboard exposes the relative motion and constant-velocity contact estimate alongside the actual selected action. The `obstacle-practice-less-penalty` preset changes only the training collision cost to −2 from ordinary transfer. It keeps −8 in evaluation.

Two follow-up presets investigate the practice objective. `conflict-focus` uses a nine-second single-car episode with −0.01 per ordinary decision, +1 for verified clearance followed by continued driving, and −1 for collision or unresolved timeout. The focused policy receives the existing 37 features plus five task features for the remaining time, recovery phase, time and distance in recovery, and the starting street’s lateral offset. The first-layer weights for those features start at zero. Fixed single-obstacle validation selects the checkpoint. With `--continue-curriculum`, a qualifying focus checkpoint enters a separate 60-second Stage 2 survival run with the original reward and validation gates.

`moving-pilot` starts directly from the promoted Stage 1 checkpoint, with 10 cars using original game physics and the default active-survival reward. A qualifying checkpoint enters Stage 4 with the original 25-car traffic setup. The direct branch records Stage 1 and moving-traffic retention. Its results leave stationary Stage 2 open.

```bash
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 2 --preset conflict-focus --continue-curriculum --output Freeway-Drift/rl/experiments/my-conflict-run
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 3 --preset moving-pilot --continue-curriculum --output Freeway-Drift/rl/experiments/my-moving-run
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --suite fresh --compare renewable-dqn=renewable --compare stage1-ppo=Freeway-Drift/rl/models/ppo/ppo-8224-stage-1.pt --output Freeway-Drift/rl/experiments/my-comparison
```

```bash
../../.venv/bin/python Freeway-Drift/rl/train.py --algo ppo --stage 2 --preset obstacle-practice-zero --continue-curriculum --output Freeway-Drift/rl/experiments/my-obstacle-study
../../.venv/bin/python Freeway-Drift/rl/evaluate.py --model Freeway-Drift/rl/experiments/my-obstacle-study/best.pt --suite diagnostic
```

PPO takes six original 60 Hz frames per action and sums the frame rewards. Each frame gives +0.0002 while alive, up to +0.0018 for paved forward movement in the ordinary speed range, and up to two +0.025 renewable cell rewards per second. A collision gives −8 and terminates. A time limit truncates and the critic bootstraps from the final observation. The critic and actor each have 64 → 64 Tanh layers. The categorical actor produces nine logits and the critic produces one value. See `rl/ppo.py` for GAE, rollout normalization, clipped probability ratios, entropy, value regression, gradient clipping, and Adam. `optimizer-*.json` contains actual sampled rollout rows, the next value, rewards and bootstrap inputs used in GAE, the raw and normalized advantages, the loss and probability ratio, and parameter changes.

### DQN

- **Stage 1** uses the 60-second renewable survival reward on clear roads. It starts from the pinned successful renewable policy with fresh optimizer state unless resumed.
- **Stage 2** starts from the same policy with the parked-vehicle schema and active-driving reward. The regular task is long-horizon. The `focused` and `focused-bonus` presets select the 10-second task; the latter adds the one-time +1 pass bonus. `obstacle-progression` selects validation-gated difficulty changes. Parked starts keep the prior 25% clear-road practice mix.
- **Stages 3 and 4** in the DQN configuration remain reserved. The moving-traffic and full-gameplay PPO tasks have their own curriculum configuration.
- **Resume** the interrupted run with `train.py --stage 1 --resume`, or supply `--output` for a named run. If the previous budget completed, set `--decisions` above the saved total. To restore the original Stage 3 replay, optimizer, target, RNG and counters from decision 20,000, use `--stage 1 --resume renewable-resume --decisions 30000 --output Freeway-Drift/rl/experiments/renewable-continued` with a new directory.
- **Checkpoint selection** uses fixed validation scenarios. A run retains `best.pt`, `final.pt`, and `last.resume.pt` alongside the resolved configuration and episode data. A pass or collision can terminate. Episode limits and decision-budget boundaries are truncations. Replay recovery is at a saved episode boundary.
- **Evaluation** accepts a model alias from `models/dqn/index.json` or a compatible file. For focused comparisons use `--stage 2 --preset focused` on both policies and leave the bonus off. `--output` saves recordings and metrics. Historical waypoint and intersection policies use their exact archived evaluator.
- **Dependencies** for game and plots are in `requirements.txt`. Use the parent lab environment with its PyTorch extra for DQN. The environment and shared evaluator do not import PyTorch.

## How the code connects

`game.py` runs the original game loop. The RL environment calls the same `World.step` with the nine existing discrete commands. It owns sensor ordering, frame rewards, stationary-vehicle collisions and pass confirmation. `rl/scenarios.py` builds starts independently of the policy. `rl/evaluation.py` repeats actions and produces standardized episode records and behavioral metrics. `rl/trainer.py` selects configurations, calls the learner, manages evaluation and recovery, and saves records. `rl/dqn.py` owns the Q network, epsilon-greedy actions, replay, target updates and optimizer.

The survival encoders preserve their 37 input names and scaling. The stationary-vehicle version populates the two reserved slots. The 37-input route schema is a different format and is retained in the archive. The focused pass confirmation counter and reward-cell history remain internal to the environment, as in the original studies.

## Tests and archive

```bash
PYTHONPATH=Freeway-Drift SDL_VIDEODRIVER=dummy ../../.venv/bin/python -B -m unittest discover -s Freeway-Drift/rl/tests
HISTORY=../Freeway-Drift-archive-2026-12-13/Freeway-Drift
SDL_VIDEODRIVER=dummy ../../.venv/bin/python -B -m unittest discover -s "$HISTORY" -p 'test_*.py'
../../.venv/bin/python "$HISTORY/evaluate_curriculum.py" "$HISTORY/curriculum_runs/stage2-warm/best-0280.pt"
```

The archive contains the original 38 run directories, sources, checkpoints, traces, every historical test, and the original documentation. It includes a SHA-256 manifest and the original tracked diff. `FREEWAY_ARCHIVE` can override the default historical snapshot path if it is relocated. The active `experiments/gallery` is a portable selection of recordings and traces. See [the cleanup record](CLEANUP.md) for the file mapping and validation.
