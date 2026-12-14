# Cleanup and verification

## Python file count and active tree

The original tree contained **67 Python files**, including 10 test files. The compact tree contains **18 active Python files** and **three test files**. The full prior layout and all 38 run directories are available in the sibling archive. See [TREE.txt](TREE.txt) for every active path. The per-file SHA-256 inventory is in its `manifest.json`.

```text
Freeway-Drift/
├── game.py
├── train.py
├── evaluate.py
├── benchmark.py
├── game/
│   ├── __init__.py
│   ├── bot.py
│   ├── city.py
│   ├── cli.py
│   ├── recorder.py
│   ├── renderer.py
│   └── simulation.py
├── rl/
│   ├── dqn.py
│   ├── environment.py
│   ├── evaluation.py
│   ├── scenarios.py
│   └── trainer.py
├── visualization/
│   ├── dashboard.py
│   ├── plots.py
│   └── viewer.html
├── configs/
│   └── dqn.json
├── models/
│   └── dqn/
│       ├── index.json
│       └── pinned inference and recovery weights
├── experiments/
│   ├── archive.json
│   ├── INDEX.md
│   └── gallery/
├── tests/
│   ├── test_agents.py
│   ├── test_environment.py
│   └── test_game.py
├── .gitignore
├── README.md
├── CLEANUP.md
└── requirements.txt
```

| Python file | Purpose and source |
|---|---|
| `game.py` | Preserved root game command; calls `game/cli.py`. |
| `train.py` | Common training command; calls `rl/trainer.py`. |
| `evaluate.py` | Policy loading, fixed-suite evaluation, and optional gameplay export. Replaces the active role of `evaluate_curriculum.py`; that original file stays in the archive. |
| `benchmark.py` | Original simulation/rendering benchmark, with package imports updated. |
| `game/__init__.py` | Game package marker; the original `game.py` command remains separate. |
| `game/cli.py` | Original root `game.py` game loop, controls, policy loading, and recording command. |
| `game/simulation.py` | Original `simulation.py` and `scene_labels.py`; vehicle physics, world snapshots and CNN object labels. |
| `game/city.py` | Original `city.py`; seeded maps and pavement queries. |
| `game/renderer.py` | Original `renderer.py`; Pygame presentation. |
| `game/recorder.py` | Original `recorder.py`; game recording interface and format. |
| `game/bot.py` | Original `bot.py`; rule-based game controller. |
| `rl/environment.py` | Nine-action mapping from `rl_env.py`, survival rays and rewards, parked collisions, activity credit, focused pass detection and termination. |
| `rl/scenarios.py` | Survival sampling, historical clear suites and single-obstacle geometry from the survival, sustained, and progressive code. |
| `rl/dqn.py` | Consolidates `agents/dqn.py` and `networks.py`. DQN network, replay, epsilon-greedy actions, targets, Smooth L1 and optimizer state. |
| `rl/evaluation.py` | Shared frame collection, task metrics, pass/detour behavior and validation gates assembled from the old survival and Stage 4 loops. No learner import. |
| `rl/trainer.py` | Configured training, validation, curriculum advancement, replay output and atomic checkpoint management. Replaces per-experiment training commands for active work. |
| `visualization/dashboard.py` | Combines `watch_survival.py` and `play_survival.py` for browser and native playback. |
| `visualization/plots.py` | Shared learning and reward plots built from run logs. Historical report-specific scripts remain in the archive. |

## Archive map

Every pre-cleanup file is preserved at its former relative path under the external archive's `Freeway-Drift/` directory. The original paths below are absent from the active tree or represented by the named consolidated modules. This includes the older CLI and test files, allowing their original commands to work from the snapshot.

- **Waypoint and route studies:** `rl_env.py`, `rl_env.ipynb`, `rl_features.py`, `rl_visual.py`, `dqn_policy.pt`, `train_rl.py`, `train_curriculum.py`, `evaluate_curriculum.py`, `train_stage3.py`, `train_stage3_pure.py`, `watch_stage3.py`, and the entire `curriculum/` package and Stage 1 reference bundle.
- **Original learner package:** `agents/` and `networks.py`, including the tabular baseline, guidance hooks and historical network implementation.
- **Survival and obstacle study entry points:** `train_survival.py`, `train_sustained.py`, `train_stage4_parked.py`, `finalize_stage4_active.py`, `train_stage4_progressive.py`, `train_stage4_focused.py`, `watch_survival.py`, `play_survival.py`, and the entire historical `survival/` package, reports, references, and viewer.
- **Game documentation and tests:** original `README.md`, `PYTHON.md`, `HOW_IT_WORKS.md`, `game-flow.mmd`, and all ten original `test_*.py` files. The new `tests/test_game.py` retains the original game assertions with updated imports. The two RL groups keep current and shared coverage.
- **Experiment artifacts:** the entire former `curriculum_runs/` tree, including all 38 runs, metadata, checkpoints, figures, report bundles, traces and every recording. The active model registry and gallery identify the retained copies and their archive paths.
- **Removed from active storage:** only copies whose old bytes were verified in the external snapshot, plus four generated `__pycache__/` directories. The original duplicate Stage 1 policy is recoverable through its archived path. No historical result, recording or unique checkpoint was purged from the snapshot. The project-root course environment, Git history, and CNN model files were left in place.

## Verification and operating limits

- All 35 default tests and all 65 archived tests passed. The original game ran for 120 bot-controlled frames. A separate CNN recording produced 12 frame records, 12 input records, and 12 PNGs in the original format.
- The archived Stage 2 evaluator reproduced 65/65 goals with zero collisions. The renewable checkpoint matches its original checksum. Its full recovery restored decision 20,000 and the original 20,000 replay transitions, and the installed trainer continued to decision 20,004 and optimizer update 4,874. The new evaluator reproduced 30/30 original and 15/15 fresh survivals with 7/7 activity gates in each group.
- New Stage 1 DQN training and resume, short Stage 2 DQN training, report plotting, archived replay retrieval, and native replay rendering were exercised. These were smoke runs and did not alter the published policies.
- The shared simulation, task, scenario, rewards, metrics and recording code remain learner-independent. DQN stores Q values and its recovery payload. PPO updates and PPO checkpoint formats are future work, as are the moving-traffic and full-gameplay training tasks.
- The snapshot has 10,278 files totaling 4,902,643,481 logical bytes. Archiving removes about 4.53 GiB of logical files from the active tree once the smaller model and replay gallery is accounted for. The sibling archive uses the same shared volume, so this is a working-tree reduction rather than an equivalent reduction in total volume usage.
