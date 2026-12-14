# Experiment index

The [archive pointer](archive.json) identifies the full pre-cleanup snapshot. The dashboard searches that snapshot automatically and falls back to the active gallery. Its run names and episode IDs remain unchanged. The [model index](../models/dqn/index.json) lists the active checkpoints and their exact historical sources.

| Historical report | What it establishes |
|---|---|
| `curriculum_runs/report/RESULTS.md` | Stage 2 warm and random road keeping passed all nine gates. |
| `curriculum_runs/stage3-pure-report/RESULTS.md` | Pure intersection trials and geometry controls fell short of promotion. Guided turns are documented separately. |
| `curriculum_runs/survival-v1/RESULTS.md` | Successful 20-second destination-free survival. |
| `curriculum_runs/survival-60s-report/RESULTS.md` | Renewable survival passed both 60-second clear-road groups. |
| `curriculum_runs/survival-stage4-parked/RESULTS.md` | Stationary obstacle failures dominated by stopping and local avoidance. |
| `curriculum_runs/survival-stage4-active/RESULTS.md` | Active movement incentive improved some outcomes without reliable passing. |
| `curriculum_runs/survival-stage4-progressive/RESULTS.md` | Actual exploratory passes and replay sampling, followed by inconsistent greedy avoidance. |
| `curriculum_runs/survival-stage4-focused-report/RESULTS.md` | Matched short tasks increased practice while final passing and transfer still failed. |

The archive keeps all recordings for every run. The active gallery keeps representative episodes, historical configuration metadata, and selected named optimizer examples for the report. The focused C seed 8224 trace includes both a real confirmed pass and a collision. For a side-by-side example, choose `survival-stage4-focused-c-8224` in the dashboard and compare `decision-000000-08` with `decision-030000-08`.
