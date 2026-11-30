# Reproducing ROVER experiments

Run these commands from the repository root after following the [installation instructions](../README.md#installation). The commands use the checked-in experiment configs on one GPU. Append `--cfg job` to a direct Python training command to inspect its Hydra configuration before launching.

See the [paper](https://arxiv.org/abs/2606.21271) for evaluation definitions and the [reproduction report](reproduction_report.md) for measured results, validation settings, and discrepancies. Table numbering varies across paper versions, so the experiment names below identify the corresponding results.

## Main hyperparameters

| Setting | [Standard ROVER](../configs/agent/rover_paper.yaml) | [Subspace ROVER (PointMaze)](../configs/scripts/pointmaze/umaze_states.yaml) |
| --- | --- | --- |
| Occupancy discount | 0.9 in Middle Room, 0.99 in the other shipped gridworld configs | 0.99 |
| KRR regularization | 0.001 | 0.001 |
| Initial mirror-descent step size | 10 | 25 |
| Mirror-descent iterations per actor update | 250 | 5 |
| Sink scale | Linear from 0 to 0.05 over 50,000 steps | 0 through 50,000 steps, then linear to 5 at 250,000 |
| Epsilon-greedy exploration | 0.15 | 0.30 |
| Encoder feature and hidden dimensions | 200, 1024 | 256, 1024 |
| Representation batch size | 1024 | 1024 |
| Encoder and dynamics learning rates | 0.001 each | 0.0001 each |
| Actor update period | 1,500 steps | 20,000 steps |
| Transitions per actor update | 4,096 after rounding `batch_size_actor=5000` down to whole batches | Latest 100,000 |
| Nyström landmarks and adjoint rank | — | 10,000 and 1,000 |

| Agent | Config | Main settings |
| --- | --- | --- |
| RND | [rnd_discrete](../configs/agent/rnd_discrete.yaml) | 512-dimensional RND representation, intrinsic reward scale 1.0 |
| SMM | [smm_discrete](../configs/agent/smm_discrete.yaml) | Latent dimension 4, VAE learning rate 0.01, VAE beta 0.5 |
| ICM-APT | [icm_apt_discrete](../configs/agent/icm_apt_discrete.yaml) | 512-dimensional representation, 12 nearest neighbors with averaging |
| MAXENT | [maxent_discrete](../configs/agent/maxent_discrete.yaml) | Epanechnikov kernel, bandwidth 0.1, 32 PCA components for pixels |
| CIC | [cic_discrete](../configs/agent/cic_discrete.yaml) | Skill dimension 64, temperature 0.5, skill update period 50 steps |
| Online DDPG | [Two Rooms](../configs/scripts/appendix/two_rooms_finetune_ddpg.yaml), [Multi-Rooms](../configs/scripts/appendix/multirooms_finetune_ddpg.yaml) | Actor learning rate 0.0000001 for ROVER initialization, 0.0001 for the scratch command below |
| Online SAC | [Multi-Rooms](../configs/scripts/appendix/multirooms_finetune_sac.yaml) | Actor, critic, and temperature learning rates 0.00001, batch size 256 |
| Offline CQL and DDPG | [Offline configs](../configs/scripts/appendix/) | 15,000 gradient updates, batch size 1,024 |

## Middle Room behavior and gridworld coverage

Use the same Bash session for the commands that share `RESULTS_DIR`. These examples use seeds 1–5 for coverage runs and put all runs under `results/paper`.

```bash
export CUDA_VISIBLE_DEVICES=0
export RESULTS_DIR="$PWD/results/paper"

for agent in rover_paper rnd_discrete smm_discrete icm_apt_discrete maxent_discrete cic_discrete; do
  bash scripts/run_gridworld.sh main_text/middle_room_behavior 0 "1" "agent=$agent"
done

for task in multirooms maze; do
  for obs in discrete pixels; do
    bash scripts/run_gridworld.sh "main_text/${task}_coverage_${obs}" 0 "1 2 3 4 5" agent=rover_paper
  done

  for seed in 1 2 3 4 5; do
    python scripts/coverage_speed.py "$RESULTS_DIR/main_text/${task}_coverage_discrete/rover_paper_seed${seed}"
  done
done
```

For one-hot coverage baselines, repeat the corresponding training command with `agent=rnd_discrete`, `agent=smm_discrete`, `agent=icm_apt_discrete`, `agent=maxent_discrete`, or `agent=cic_discrete`. Use the matching agent-tagged run directory for replay analysis. `coverage_speed.py` writes `coverage_speed.csv` from saved one-hot trajectories. Pixel runs must be evaluated through their training logs. The archived fast-coverage launcher and the shipped ROVER config differ, and the original Figure 3 launcher settings are unresolved.

## PointMaze U-Maze coverage

```bash
bash scripts/run_pointmaze_umaze.sh 0 1 2 3
```

This runs three training seeds at each of the three starts and evaluates each final checkpoint over three evaluation seeds, with 50 trajectories of 300 steps per seed. The outputs are under `$RESULTS_DIR/pointmaze/umaze_states/`. The release uses one environment process and final checkpoints. The reported state-based value matches the best-snapshot mean from the reference runs. Pixel PointMaze and the full PointMaze baseline suite lack release launchers. See the [measured PointMaze results](reproduction_report.md#interpretation-and-caveats).

## Online transfer with DDPG

Generate one-hot ROVER checkpoints for both environments.

```bash
for task in two_rooms multirooms; do
  bash scripts/run_gridworld.sh "appendix/${task}_pretrain" 0 "1 2 3 4 5" agent=rover_paper
done
```

Run the pretrained and scratch conditions for each seed and goal. The pretraining directory uses the config override name `rover_paper`, while the checkpoint directory uses the agent's runtime name `rover`. `snapshot.pt` is the rolling checkpoint saved at episode boundaries.

```bash
for task in two_rooms multirooms; do
  case "$task" in
    two_rooms) goals=(two_rooms7_2 two_rooms7_0) ;;
    multirooms) goals=(multiplerooms5_4x4_2 multiplerooms5_4x4_1 multiplerooms5_4x4_0) ;;
  esac

  for goal in "${goals[@]}"; do
    for seed in 1 2 3 4 5; do
      run="$RESULTS_DIR/appendix/${task}_pretrain/rover_paper_seed${seed}"
      snapshot="$run/models/discrete_states/gym/rover/$seed/snapshot.pt"
      python train.py --config-name "scripts/appendix/${task}_finetune_ddpg" \
        "env=gridworld/$goal" "seed=$seed" "p_path=$snapshot"
      python train.py --config-name "scripts/appendix/${task}_finetune_ddpg" \
        "env=gridworld/$goal" "seed=$seed" p_path=none \
        agent=ddpg_discrete '~agent.dataset_dim' agent.actor_lr=1e-4
    done
  done
done
```

The release includes a [pixel SAC config](../configs/scripts/appendix/multirooms_finetune_sac.yaml) for Multi-Rooms. Its default SAC agent requires compatible neural actor weights. Standard ROVER saves a kernel policy, so direct checkpoint transfer into that default SAC config is unsupported. The published RGB transfer panels and pretrained-baseline DDPG comparisons require additional research setup.

## Offline transfer with CQL and DDPG

The example below uses ROVER's seed-1 buffer for each environment and trains seven downstream seeds per goal. The reproduction report records the smaller three-seed Two Rooms CQL comparison. The exact upstream buffer assignment for the published table is undocumented.

```bash
for task in two_rooms multirooms; do
  case "$task" in
    two_rooms) goals=(two_rooms7_2 two_rooms7_0) ;;
    multirooms) goals=(multiplerooms5_4x4_2 multiplerooms5_4x4_1 multiplerooms5_4x4_0) ;;
  esac

  buffer="$RESULTS_DIR/appendix/${task}_pretrain/rover_paper_seed1/buffer"
  for learner in cql ddpg; do
    for goal in "${goals[@]}"; do
      for seed in 1 2 3 4 5 6 7; do
        python train_offline.py --config-name "scripts/appendix/offline_${task}_${learner}" \
          "env=gridworld/$goal" "seed=$seed" "replay_buffer_dir=$buffer"
      done
    done
  done
done
```

For learned baseline buffers, run the same pretraining config with the baseline's `agent` override and substitute its buffer path. The commands above cover the shipped ROVER data-transfer settings. The published random-buffer protocol, scaling sweep, resampling panels, and figure assembly lack end-to-end release recipes. In particular, the scaling table measures coverage of the policy over an evaluation window. Replay-buffer coverage from `coverage_speed.py` measures coverage accumulated during data collection.

## Implementation notes

- [Standard ROVER](../agent/rover.py) uses contrastive features and the dense occupancy model in [rover_math.py](../agent/rover_math.py). The latter implements the occupancy objective (Eq. 8), dual gradient (Theorem 2), and sink contribution (Theorem 5).
- [Subspace ROVER](../agent/rover_subspace.py) models dynamics on the full state and measures occupancy on the position projection (Appendix E). [nystrom.py](../agent/nystrom.py) implements the landmark approximation and reduced-rank adjoint solve. [landmarks.py](../agent/landmarks.py) selects landmarks with pivoted Cholesky.
- The [tests](../tests/) check the dense gradient against autograd, verify that the full-rank Nyström model agrees with the dense model, and cover landmark selection, goal leakage, and experiment config composition.
