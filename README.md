<h1 align="center">ROVER: Reward-free Pretraining via Occupancy Coverage Maximization</h1>

<p align="center">
  Marco Pratticò · Pietro Novelli · Massimiliano Pontil · Carlo Ciliberto<br>
  <strong>NeurIPS 2026</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.21271">arXiv</a> ·
  <a href="https://arxiv.org/pdf/2606.21271">Paper PDF</a> ·
  <a href="https://marcopra.github.io/ROVER/">Project page</a>
</p>

<p align="center">
  <a href="https://marcopra.github.io/ROVER/">
    <img src="website/assets/figures/fig2_middle_room.webp" alt="Final-policy and replay-buffer visitation heatmaps for ROVER and five baselines in Middle Room" width="900">
  </a>
  <br>
  <em>Visitation heatmaps in Middle Room. The top row shows the final policy, and the bottom row shows the replay buffer.</em>
</p>

## Overview

ROVER pretrains exploration policies that can adapt to sparse-reward tasks. During pretraining, it learns a resolvent world model to estimate the policy's discounted state occupancy, then uses policy mirror descent to spread that occupancy across reachable states. A virtual sink state penalizes unsupported model predictions and helps stabilize coverage.

- **Standard ROVER** supports one-hot and RGB observations in gridworlds.
- **Subspace ROVER** uses the full PointMaze state to model dynamics and measures coverage in the maze plane.
- The repository includes five reward-free baselines, online policy transfer with DDPG and SAC, and offline replay-buffer transfer with CQL and DDPG.

## Quick start

### Installation

The pinned [environment](environment.yml) targets Linux x86-64 with Python 3.11. Install PyTorch and TorchVision separately. The example below uses CUDA 12.4 and requires a compatible NVIDIA driver.

```bash
git clone https://github.com/marcopra/ROVER.git
cd ROVER
conda env create -f environment.yml
conda activate rover
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

### Train on Middle Room

```bash
python pretrain.py --config-name scripts/main_text/middle_room_behavior seed=1
```

The command runs reward-free pretraining with the paper config. Append `--cfg job` to inspect the composed experiment configuration without starting training. Append `agent=rnd_discrete` to run the RND baseline. Other baseline overrides are `smm_discrete`, `icm_apt_discrete`, `maxent_discrete`, and `cic_discrete`. See the experiment configs for observation and baseline compatibility.

## Paper experiments

See the [reproduction guide](docs/reproduce.md) for hyperparameters, copy-paste commands, and release coverage.

Pass the config path relative to `configs/` to `--config-name`, omitting the `.yaml` suffix. The [reproduction report](docs/reproduction_report.md) records measured results and discrepancies for the experiments checked against the paper.

| Paper result | Experiment | Entry point | Configs |
| --- | --- | --- | --- |
| Figs. 2, 7 | Middle Room exploration behavior | `pretrain.py` | [One-hot](configs/scripts/main_text/middle_room_behavior.yaml) |
| Fig. 3 | Multi-Rooms coverage | `pretrain.py` | [One-hot](configs/scripts/main_text/multirooms_coverage_discrete.yaml) · [RGB](configs/scripts/main_text/multirooms_coverage_pixels.yaml) |
| Fig. 3 | Maze coverage | `pretrain.py` | [One-hot](configs/scripts/main_text/maze_coverage_discrete.yaml) · [RGB](configs/scripts/main_text/maze_coverage_pixels.yaml) |
| Fig. 8 | Two Rooms policy transfer | `pretrain.py`, `train.py` | [Pretrain](configs/scripts/appendix/two_rooms_pretrain.yaml) · [DDPG](configs/scripts/appendix/two_rooms_finetune_ddpg.yaml) |
| Figs. 9–10, Table 2 | Multi-Rooms transfer and scaling | `pretrain.py`, `train.py` | [Pretrain](configs/scripts/appendix/multirooms_pretrain.yaml) · [DDPG](configs/scripts/appendix/multirooms_finetune_ddpg.yaml) · [SAC](configs/scripts/appendix/multirooms_finetune_sac.yaml) |
| Table 3 | Two Rooms offline transfer | `train_offline.py` | [CQL](configs/scripts/appendix/offline_two_rooms_cql.yaml) · [DDPG](configs/scripts/appendix/offline_two_rooms_ddpg.yaml) |
| Table 3 | Multi-Rooms offline transfer | `train_offline.py` | [CQL](configs/scripts/appendix/offline_multirooms_cql.yaml) · [DDPG](configs/scripts/appendix/offline_multirooms_ddpg.yaml) |
| Table 1, state observations | PointMaze U-Maze coverage | `pretrain_pointmaze.py`, `evaluate_pointmaze.py` | [U-Maze](configs/scripts/pointmaze/umaze_states.yaml) |

### Gridworld coverage

Run the Multi-Rooms one-hot setting for five seeds on GPU 0. For each run, the coverage script reports the sample counts needed to reach the configured coverage thresholds from its saved replay buffer.

```bash
bash scripts/run_gridworld.sh main_text/multirooms_coverage_discrete 0 "1 2 3 4 5"
python scripts/coverage_speed.py /absolute/path/to/gridworld/run
```

Gridworld runs write to `exp_local/<date>/<run>/` by default. Within each run, snapshots go under `models/<obs_type>/<domain>/<agent>/<seed>/`. Set `save_buffer=true` to save replay data under `buffer/`.

### Online and offline transfer

Pretrain in Two Rooms, then use the saved policy for online DDPG fine-tuning or the replay buffer for offline CQL. Replace the example paths with absolute paths from the pretraining run. Hydra changes the working directory for training runs.

```bash
python pretrain.py --config-name scripts/appendix/two_rooms_pretrain seed=1

python train.py --config-name scripts/appendix/two_rooms_finetune_ddpg \
  p_path=/absolute/path/to/snapshot.pt

python train_offline.py --config-name scripts/appendix/offline_two_rooms_cql \
  replay_buffer_dir=/absolute/path/to/buffer
```

### PointMaze coverage

Train and evaluate a single U-Maze run. Set `MUJOCO_GL=egl` for headless MuJoCo rendering.

```bash
export MUJOCO_GL=egl
python pretrain_pointmaze.py --config-name scripts/pointmaze/umaze_states seed=1 \
  'env.pointmaze.start_position=[-1.0,1.0]' output_dir=results/pointmaze/umaze_states/start_-1.0_1.0/seed1
python evaluate_pointmaze.py results/pointmaze/umaze_states/start_-1.0_1.0/seed1
```

For the full grid of start positions and training seeds, run `bash scripts/run_pointmaze_umaze.sh 0 1 2 3`. The script trains sequentially on GPU 0 with starts `[-1, 1]`, `[1, 1]`, and `[1, 0]`. Evaluation uses three seeds with 50 trajectories of 300 steps per seed. Coverage is measured on a 90 × 90 grid with radius 0.08. The run directory contains `metrics.csv`, `results.json`, `final_snapshot.pt`, and, after evaluation, `eval.json`.

The release evaluates the final state-based checkpoint. The reported state-based value matches the best-snapshot mean from the reference runs, which used four parallel environments, while the release collects data in one environment process. The [reproduction report](docs/reproduction_report.md) quantifies the differences. Pixel PointMaze is outside the scope of this release.

## Implementation

| Path | Contents |
| --- | --- |
| [`agent/rover.py`](agent/rover.py), [`agent/rover_math.py`](agent/rover_math.py) | Standard ROVER, including contrastive representation learning, sink-augmented kernel ridge regression, and the dual occupancy gradient |
| [`agent/rover_subspace.py`](agent/rover_subspace.py), [`agent/nystrom.py`](agent/nystrom.py), [`agent/landmarks.py`](agent/landmarks.py) | Projected occupancy, Nyström approximation, and pivoted Cholesky landmark selection |
| [`env/`](env/) | Gridworlds and goal-hidden PointMaze observations |
| [`configs/agent/`](configs/agent/), [`configs/scripts/`](configs/scripts/) | Agent hyperparameters and experiment protocols |
| [`tests/`](tests/) | Numerical, environment, and configuration checks |

See the [implementation notes](docs/reproduce.md#implementation-notes) for the mapping from paper equations to code. ROVER uses discrete actions, including a discretized action set for PointMaze. W&B logging is disabled by default.

```bash
python -m pip install pytest
python -m pytest tests -q
```

CUDA-specific tests skip when CUDA is unavailable.

## Citation

```bibtex
@inproceedings{prattico2026rover,
  title     = {Reward-free Pretraining for Reinforcement Learning via Occupancy Coverage Maximization},
  author    = {Pratticò, Marco and Novelli, Pietro and Pontil, Massimiliano and Ciliberto, Carlo},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  eprint    = {2606.21271},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2606.21271}
}
```
