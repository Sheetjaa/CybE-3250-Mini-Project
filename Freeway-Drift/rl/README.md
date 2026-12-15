# PPO deployment

From the repository root, use the project environment with the PyTorch extra.

```bash
.venv/bin/python Freeway-Drift/game.py --recovery
.venv/bin/python Freeway-Drift/game.py --efficientnet --recovery
(cd Freeway-Drift && ../.venv/bin/python -B -m unittest discover -s rl/tests)
```

The first command gives the keyboard normal control. The second uses the CNN.
Both commands limit PPO to stuck recovery. Running the desktop game without flags
instead uses [full-drive confidence switching](../../HYBRID_SWITCHING.md), where
the same recovery actor can also drive on open roads. DQN is offline in both modes.

## Stuck-only assistance

Press **R** to reset the car
and cancel recovery.

The progress detector checks every six physics frames. It examines one second
of movement, shortened to half a second after eight contact frames in that
half-second. A blockage requires limited displacement, contact or obstruction
evidence, and sustained contact or throttle. Additional checks exclude ordinary
yielding. A single collision alone does not authorize PPO.

During **PPO RECOVERY**, the actor selects the highest-scoring one of nine actions
every six frames from the original 37 features. The previous driver resumes after
60 consecutive contact-free frames with forward speed at least 5 and displacement
of at least 25 world units from the start of the blocked interval. A 12-second
timeout also releases control and is reported separately from success.

## Retained weights

- `models/ppo/recovery.pt` is the sole deployed RL policy.
- `models/dqn/renewable.pt` is for offline loading only. The research branch's
  [experiment index](https://github.com/Sheetjaa/CybE-3250-Mini-Project/blob/f0911531d94bcfa878a3e397389553154b176499/Freeway-Drift/rl/experiments/INDEX.md)
  records passes on both 60-second clear-road groups. Later obstacle trials
  did not establish reliable passing. This selection uses sustained survival
  as the comparison criterion.

The loaders check SHA-256, input names, scaling and action order against the
original registries and checkpoint metadata. No training environment is needed.
