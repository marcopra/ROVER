# Handoff (written 2026-11-08; deadline 2026-11-09 03:00 CET)

Python env: `~/miniconda3/envs/dist_matching/bin/python`. Research repo `~/distribution_matching` is read-only.
Experiment outputs (outside the repo, private): `~/rover_experiments/` (`job-state.json` lists every job, command and result).
Wake-ups: `python ~/.claude/tools/claude_wakeup.py schedule --minutes N --session auto --project ~/ROVER` (one pending at a time).

## Done
* Dense ROVER rewrite (`agent/rover.py`, `agent/rover_math.py`), subspace ROVER (`agent/rover_subspace.py`, `nystrom.py`, `landmarks.py`, `kernels.py`),
  goal-leakage fixes + regression tests, PointMaze entry points, `train_offline.py`, README, tests (`python -m pytest tests -q`).
* Reports: `docs/implementation_summary.md`, `docs/reproduction_report.md` (measured vs reference), small result files in `docs/results/`.
* Experiments finished: PointMaze states 9 runs, Multi-Rooms/Maze one-hot x3 seeds, Two Rooms finetune (pretrained vs scratch) x3, offline CQL Two Rooms x3,
  Middle Room 150k (1 seed), baseline smoke tests (5/5).

## Open
1. **PointMaze start [-1,1] gap** (mine 39.6/60.2/65.1 vs research 73.5/70.8/79.1). Stored comparison material: ported-PMD equals research PMD on a stored
   batch; the research code re-run (`seed=1`, `start [-1,1]`) gives 71.7% (20k) / 75.9% (40k) while this port gives about 57-60% after the second actor update.
   Done: trained this port on a captured research buffer (20k frames): 62.3/69.6% vs research 76.3/72.4% on the same data stream and ~58% on self-collected data (see report). Remaining difference unexplained; next idea: run >=5 seeds per side at 20k/40k frames to separate noise from a real offset.
2. Pixel PointMaze and gridworld pixel experiments are not ported/verified.
3. Fig. 8 advantage not reproduced at the coarse evaluation used (see report).
4. Pending cleanup: confirm `git status` clean apart from `website/` and `rover.pdf` (not ours); beads issues (`bd list`) to be closed.

## Not ours
`website/` belongs to the parallel agent; `rover.pdf` is the user's file; the deleted `other experiments/*.png` were deleted before this work.
