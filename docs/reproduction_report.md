# Reproduction report

Measured with this repository on one RTX 5090 (2026-11-08). "Paper" values are read from `rover.pdf`;
"Research" values come from the research repository's logs (`~/distribution_matching`, read-only).
Raw run outputs live outside the repo (`~/rover_experiments/`); small summaries are in `docs/results/`.
No hyperparameters were tuned to match published numbers.

## 1. Results

| # | Experiment (paper ref.) | Config / command | Reference (source) | Reproduced here (measured) | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | PointMaze U-Maze, **states**, coverage % at 250k frames (Table 1) | `scripts/run_pointmaze_umaze.sh` = `pretrain_pointmaze.py --config-name scripts/pointmaze/umaze_states`, 3 starts x seeds 1-3, 50 traj x 3 eval seeds | Paper: 83.20 +- 4.55. Research package: final ckpt **78.75 +- 7.03** (n=9), best-train-eval snapshot 83.20 +- 4.87; random policy 75.89 | **74.6 +- 16.4** (n=9, final ckpt). By start: [-1,1] 39.6 / 60.2 / 65.1; [1,0] 81.4 / 83.7 / 85.6; [1,1] 80.8 / 89.2 / 85.9 | Starts [1,0], [1,1]: match research (82.6, 79.2). **Start [-1,1] below research (74.5) and close to random (60.4); seed 1 collapses.** Unresolved. |
| 2 | Multi-Rooms (109 states) one-hot, samples to full coverage (Fig. 3, Table 2) | `pretrain.py --config-name scripts/main_text/multirooms_coverage_discrete`, `scripts/coverage_speed.py` | Fig. 3: ROVER reaches 100 % well before 100k samples (curve only). Research seed-1 log (older code): 26,101 samples | 14,418 / 11,962 / 10,950 samples (3 seeds) | Consistent |
| 3 | Maze (108 states) one-hot, samples to full coverage (Fig. 3) | `...maze_coverage_discrete` | Fig. 3: full coverage before 100k samples (curve) | 38,200 / 42,404 / 67,643 samples | Consistent |
| 4 | Middle Room behaviour (Fig. 2/7) | `...middle_room_behavior num_train_frames=150000` (shortened from 1M), seed 1 | Qualitative: broad coverage of all four side rooms | 50 trajectories at 100k frames reach all four side rooms (`docs/results/middle_room_rover_step100k.png`) | Consistent (qualitative, 1 seed) |
| 5 | Two Rooms offline CQL on the pretraining buffer, return after 15k updates (Table 3) | `train_offline.py --config-name scripts/appendix/offline_two_rooms_cql replay_buffer_dir=<buffer>` | Paper (ROVER, CQL, 7 seeds): room 1 -11.0 +- 0.0; room 2 -17.0 +- 0.0 | room 1 (`two_rooms7_2`): -11, -11, -11; room 2 (`two_rooms7_0`): -17, -17, -17 (3 seeds) | Match |
| 6 | Two Rooms online DDPG finetuning, pretrained vs scratch (Fig. 8) | `train.py --config-name scripts/appendix/two_rooms_finetune_ddpg p_path=...` vs `agent=ddpg_discrete`, 50k frames, 3 seeds, eval every 10k x 10 episodes | Paper: ROVER init clearly faster than scratch, 5 seeds | Goal `7_2`: both reach the optimum (-11) by 30-40k frames in all seeds. Goal `7_0`: both fail (-80) except one pretrained seed (-19). | **Advantage of ROVER initialisation not reproduced at this resolution** (coarse evaluation, 3 seeds, one pretraining run; see Sec. 3) |
| 7 | Baseline smoke tests (RND, SMM, ICM-APT, MAXENT, CIC) | `pretrain.py --config-name scripts/main_text/middle_room_behavior agent=<x> num_train_frames=4000` | - | All five initialise and train 4000 frames without error | Pass (no performance claim) |

Unit/integration tests: see `docs/implementation_summary.md` Sec. 4.

## 2. Exact commands

```bash
# 1  (about 15-40 min per run on one GPU)
RESULTS_DIR=~/rover_experiments PYTHON=$(which python) scripts/run_pointmaze_umaze.sh 0 1 2 3
# 2, 3
python pretrain.py --config-name scripts/main_text/multirooms_coverage_discrete seed=1 eval_every_frames=50000 num_eval_episodes=20
python pretrain.py --config-name scripts/main_text/maze_coverage_discrete seed=1 eval_every_frames=50000 num_eval_episodes=20
python scripts/coverage_speed.py <run_dir>
# 4
python pretrain.py --config-name scripts/main_text/middle_room_behavior seed=1 num_train_frames=150000 eval_every_frames=50000 num_eval_episodes=50
# 5, 6 (pretraining buffer/snapshot from scripts/appendix/two_rooms_pretrain, seed 1, 100k frames)
python train_offline.py --config-name scripts/appendix/offline_two_rooms_cql env=gridworld/two_rooms7_0 replay_buffer_dir=<run>/buffer seed=1
python train.py --config-name scripts/appendix/two_rooms_finetune_ddpg env=gridworld/two_rooms7_2 p_path=<run>/models/discrete_states/gym/rover/1/snapshot.pt seed=1
python train.py --config-name scripts/appendix/two_rooms_finetune_ddpg env=gridworld/two_rooms7_2 agent=ddpg_discrete '~agent.dataset_dim' agent.actor_lr=1e-4 seed=1
```

Important hyperparameters: standard ROVER = `configs/agent/rover_paper.yaml` (gamma 0.99, 0.9 for Middle Room; lambda 1e-3;
eta 10; 250 PMD steps; sink `linear(0, 0.05, 50k)`; actor batch 4096; feature dim 200). Subspace ROVER =
`configs/scripts/pointmaze/umaze_states.yaml` (gamma 0.99; lambda 1e-3; eta 25; 5 PMD steps; sink `linear(0, 5, 50k, 250k)`;
100k latest transitions; 10k Nystrom landmarks; rank 1000; epsilon 0.3). These equal the configuration stored with the
research W&B runs (`paper_ready_plots/metadata/run_manifest.csv`).

## 3. Interpretation and caveats

**PointMaze (row 1).**
* Coverage is measured as in the research package (90x90 grid, radius 0.08, 50 trajectories of 300 steps, epsilon-greedy
  behaviour policy). Validation of the protocol: the research policy (final checkpoint, start [-1,1], seed 1) evaluated through *this*
  repository's acting and evaluation code gives 78.3 / 74.7 / 74.3 % vs 73.5 % reported by the research code.
  Random-action coverage per start in this repo: 56 / 79 / 80 % (research package: 60.4 / 79.9 / 87.4).
* The ported actor update is faithful: on the stored actor batch of a research checkpoint, the ported PMD returns a policy within 0.005 mean absolute
  difference and an objective of 0.5666 vs 0.5657.
* Remaining difference: from the second actor update on (frame 20k), the policies trained here score about 57-60 % at start [-1,1]
  (3 seeds), whereas a re-run of the *research* code in this environment gives 71.7 % (20k) and 75.9 % (40k) for seed 1. Ruled out:
  encoder training (swapping in the research encoder does not help), actor objective values (equal), bandwidths (equal), acting rule
  and evaluation (validated above). Data swap (research replay buffer, 19.2k frames, seed 2, start [-1,1], captured from a research re-run that itself scored 76.3 % / 72.4 % at 20k frames): training *this* port's encoder and actor on that exact data gives 62.3 / 69.6 % (2 seeds, 3 evaluation seeds each), versus about 57-60 % when the port collects its own data. So roughly half of the gap follows the data stream and the rest remains in the encoder/actor pipeline; both are within the large run-to-run variance of this start. Not ruled out: an effect of the data stream (the research runs use 4 parallel environments), and
  random variation (research runs themselves span 54-87 % at this start). The other two starts, where even a random policy covers 80-87 %,
  do not discriminate between methods.
* Reference-number issue in the paper: Table 1's states entry "83.20 +- 4.55" equals the research package's *best-snapshot* mean
  (83.20, chosen by training-time coverage, SD 4.87), while the pixel entry (81.25 +- 6.34) is the final 250k checkpoint. The final-checkpoint states
  value is 78.75 +- 7.03 (both from `paper_ready_plots/tables/300/consolidated`). The text says the final checkpoint is evaluated.
  Best-snapshot selection is not implemented here (only the final checkpoint is saved), so 83.20 is not comparable.
* The goal-leakage fix is in all environments used here. The research PointMaze runs behind Table 1 were launched after the fix (October 23-26,
  fix committed October 12), so the references are comparable. Earlier gridworld research logs (March 2026) predate the fix; they were used only as qualitative references.

**Gridworld (rows 2-4).** The research launchers for Fig. 3 (`fast_coverage`: `update_every_steps=50`, `lr_actor=200`, `pmd_steps=50`) differ
from `rover_paper.yaml` (`update_every_steps=1`, `lr_actor=10`, `pmd_steps=250`); it is not recorded which produced the published curves. The
official configs were run as shipped. The Middle Room research launcher uses pixel observations while the paper text and the official config use one-hot states.

**Fig. 8 (row 6).** Evaluation every 10k frames with 10 episodes cannot resolve differences in sample efficiency; the paper uses 5 seeds and finer curves.
One ROVER snapshot (seed 1) was used for all finetuning seeds. Treat as inconclusive rather than as a contradiction.

## 4. Not verified

* Pixel observations (gridworld Fig. 3 pixel panels, Multi-Rooms/Two-Rooms pixel finetuning with SAC/DDPG, Table 1 pixel column, pixel PointMaze is not ported).
* Table 2 (scaling with the number of rooms), Fig. 9-10, Table 3 for Multi-Rooms and for baselines/offline DDPG, Fig. 7, resampling panels of Fig. 3.
* Five-seed statistics (3 seeds used); LargeDense PointMaze; baselines' performance (smoke tests only).
