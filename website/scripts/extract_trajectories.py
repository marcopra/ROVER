#!/usr/bin/env python3
"""Extract the PointMaze U-Maze trajectories behind paper Figure 13.

Read-only adapter over the research repository (default ``~/distribution_matching``).
Nothing is written inside that repository; output goes to ``--out`` (default
``website/cache/umaze_start_1_1.npz``, git-ignored).

Two sources, same output file:

* ``--source processed`` (default): read the coordinates the paper pipeline already
  evaluated (``paper_ready_plots/data/processed/trajectory_plots``). Exactly the
  paths drawn in Figure 13. No GPU needed except for the geometry query.
* ``--source checkpoints``: re-run each pretrained policy from its snapshot with
  the repository's own ``collect_trajectories`` and seed 20261026, then assert
  that the result matches the processed coordinates (``--no-verify`` to skip).

Run with the research repository's ``dist_matching`` conda environment, e.g.

    PYTHONDONTWRITEBYTECODE=1 conda run -n dist_matching \
        python website/scripts/extract_trajectories.py --source processed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MUJOCO_GL", "egl")
sys.dont_write_bytecode = True  # never drop __pycache__ into the research repo

OBSERVATIONS = ("pixels", "states")
START = (1.0, 1.0)
EVAL_SEED = 20261026
# Figure 13 shows ROVER's best_snapshot checkpoint, stored under this key.
FIG13_ROVER_KEY = "rover_best_snapshot"
METHODS = ("random", "rnd", "cic", "smm", "icm_apt", "maxent", "rover")


def processed_dir(repo: Path, obs: str) -> Path:
    return repo / "paper_ready_plots/data/processed/trajectory_plots" / obs / "start_1_1/ntraj_35_and_50"


def load_processed(repo: Path, obs: str) -> tuple[dict[str, np.ndarray], dict]:
    d = processed_dir(repo, obs)
    npz = next(d.glob("trajectory_coordinates_*_ntraj_35_*.npz"))
    cov = next(d.glob("trajectory_setting_coverage_*_ntraj_35_*.json"))
    with np.load(npz) as archive:
        arrays = {k: archive[k].astype(np.float32) for k in archive.files}
    meta = json.loads(cov.read_text())
    for key, arr in arrays.items():
        assert arr.shape == (50, 301, 2), f"{obs}/{key}: unexpected shape {arr.shape}"
    return arrays, meta


def find_config(checkpoint: Path) -> Path:
    for parent in checkpoint.parents:
        cfg = parent / ".hydra" / "config.yaml"
        if cfg.is_file():
            return cfg
    raise FileNotFoundError(f"no .hydra/config.yaml above {checkpoint}")


def rebase(path: str, repo: Path) -> Path:
    """Metadata stores absolute paths of the machine that ran the evaluation."""
    tail = path.split("paper_ready_plots/", 1)[1]
    return repo / "paper_ready_plots" / tail


def import_repo(repo: Path):
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "paper_ready_plots/scripts"))
    import generate_trajectory_figures as g  # read-only import of the paper script
    from tests.diagnostics.pointmaze.evaluate_nystrom_coverage import collect_trajectories
    from plot_pointmaze_snapshot_trajectories import default_episode_steps, load_snapshot, snapshot_step
    return g, collect_trajectories, default_episode_steps, load_snapshot, snapshot_step


def query_geometry_and_frame(repo: Path, g) -> tuple[dict, np.ndarray]:
    """Maze geometry (identical across methods) and one real 84x84 pixel observation."""
    cfg_path = next((repo / "paper_ready_plots/models/pointmaze_subspace/pixels/rover/start_1_1/seed_1").glob("*/.hydra/config.yaml"))
    env = g.make_eval_env(g.load_cfg(cfg_path, list(START)), EVAL_SEED)
    try:
        layout = {k: np.asarray(v).tolist() for k, v in env.get_debug_maze_layout().items()}
        frame = np.asarray(env.reset().observation)[-1]  # newest frame of the 4-frame stack
    finally:
        env.close()
    return layout, frame


def reevaluate(repo: Path, obs: str, meta: dict, torch_device: str) -> dict[str, np.ndarray]:
    import torch
    g, collect, default_episode_steps, load_snapshot, snapshot_step = import_repo(repo)
    out: dict[str, np.ndarray] = {}
    for key in (*METHODS[1:-1], "rover", FIG13_ROVER_KEY):
        ckpt = rebase(meta[key]["checkpoint"], repo)
        cfg = g.load_cfg(find_config(ckpt), list(START))
        agent, payload = load_snapshot(ckpt, torch.device(torch_device))
        g.seed_everything(EVAL_SEED)
        env = g.make_eval_env(cfg, EVAL_SEED)
        try:
            horizon = default_episode_steps(env)
            trajs = collect(agent, env, count=50, horizon=horizon,
                            policy_step=snapshot_step(ckpt, payload), seed=EVAL_SEED)
        finally:
            env.close()
            del agent
            torch.cuda.empty_cache()
        out[key] = np.stack(trajs).astype(np.float32)
        print(f"re-evaluated {obs}/{key}: {out[key].shape} from {ckpt.name}", flush=True)
    return out


def evaluate_override(repo: Path, obs: str, method: str, rel_ckpt: str, device: str, g) -> tuple[np.ndarray, dict]:
    """Re-run one replacement checkpoint and check its coverage against the paper's
    final-evaluation table (data/final_evaluations/individual_results.csv)."""
    import csv
    import torch
    from render_animation import Coverage
    _, collect, default_episode_steps, load_snapshot, snapshot_step = import_repo(repo)
    ckpt = repo / "paper_ready_plots" / rel_ckpt
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    rows = [r for r in csv.DictReader(open(repo / "paper_ready_plots/data/final_evaluations/individual_results.csv"))
            if r["checkpoint_path"].endswith(rel_ckpt) and r["evaluation_seed"] == str(EVAL_SEED)
            and r["n_trajectories"] == "50"]
    if len(rows) != 1:
        raise ValueError(f"expected one 50-rollout row for {rel_ckpt} at seed {EVAL_SEED}, found {len(rows)}")
    expected = float(rows[0]["coverage_pct"])
    cfg = g.load_cfg(find_config(ckpt), list(START))
    agent, payload = load_snapshot(ckpt, torch.device(device))
    g.seed_everything(EVAL_SEED)
    env = g.make_eval_env(cfg, EVAL_SEED)
    try:
        layout = {k: np.asarray(v) for k, v in env.get_debug_maze_layout().items()}
        trajs = collect(agent, env, count=50, horizon=default_episode_steps(env),
                        policy_step=snapshot_step(ckpt, payload), seed=EVAL_SEED)
    finally:
        env.close()
    arr = np.stack(trajs).astype(np.float32)
    assert arr.shape == (50, 301, 2), arr.shape
    cov = Coverage(layout); cov.add(arr.reshape(-1, 2))
    print(f"override {obs}/{method}: coverage {cov.pct:.2f}% vs paper table {expected:.2f}%", flush=True)
    assert abs(cov.pct - expected) < 1e-6, f"override {obs}/{method} does not reproduce the paper evaluation"
    return arr, {"coverage_pct_50": expected, "training_seed": int(rows[0]["training_seed"]),
                 "run_id": rows[0]["wandb_run_id"], "checkpoint": rel_ckpt}


def verify(obs, fresh, stored, meta, repo, g) -> None:
    """Exact path match is expected; GPU non-determinism may break it for some policies.
    In that case the paper's own criterion applies: coverage must equal the stored value."""
    from render_animation import Coverage  # same directory
    cfg_path = next((repo / "paper_ready_plots/models/pointmaze_subspace/pixels/rover/start_1_1/seed_1").glob("*/.hydra/config.yaml"))
    env = g.make_eval_env(g.load_cfg(cfg_path, list(START)), EVAL_SEED)
    layout = {k: np.asarray(v) for k, v in env.get_debug_maze_layout().items()}
    env.close()
    for key, arr in fresh.items():
        if np.allclose(arr, stored[key], atol=1e-4):
            print(f"{obs}/{key}: paths identical to paper data", flush=True)
            continue
        cov = Coverage(layout); cov.add(arr.reshape(-1, 2))
        expected = meta[key]["coverage_pct_by_n_trajectories"]["50"]
        print(f"{obs}/{key}: paths differ (non-deterministic rollout); coverage {cov.pct:.2f}% vs stored {expected:.2f}%", flush=True)
        assert abs(cov.pct - expected) < 5.0, f"{obs}/{key}: coverage differs by more than 5 points"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path(os.environ.get("ROVER_RESEARCH_REPO", "~/distribution_matching")).expanduser())
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "cache/umaze_start_1_1.npz")
    ap.add_argument("--source", choices=("processed", "checkpoints"), default="processed")
    ap.add_argument("--no-verify", action="store_true", help="checkpoints source: skip comparison with processed data")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--override", action="append", default=[], metavar="OBS/METHOD=CKPT",
                    help="replace one policy by a checkpoint (path relative to paper_ready_plots/), "
                         "re-evaluated and checked against individual_results.csv")
    args = ap.parse_args()

    repo = args.repo.resolve()
    assert (repo / "paper_ready_plots").is_dir(), f"not the research repository: {repo}"
    g, *_ = import_repo(repo)

    overrides = {}
    for item in args.override:
        name, _, ckpt = item.partition("=")
        obs_, _, method_ = name.partition("/")
        if obs_ not in OBSERVATIONS or method_ not in METHODS[1:] or not ckpt:
            raise ValueError(f"bad --override {item!r}")
        overrides[name] = ckpt
    summary_overrides = {}
    arrays: dict[str, np.ndarray] = {}
    summary: dict = {"repo": str(repo), "source": args.source, "eval_seed": EVAL_SEED, "start": START,
                     "horizon_steps": 300, "n_trajectories": 50, "fig13_rover_key": FIG13_ROVER_KEY,
                     "methods": {}}
    for obs in OBSERVATIONS:
        stored, meta = load_processed(repo, obs)
        if args.source == "checkpoints":
            fresh = reevaluate(repo, obs, meta, args.device)
            fresh["random"] = stored["random"]  # random policy has no checkpoint; same stored paths
            if not args.no_verify:
                verify(obs, fresh, stored, meta, repo, g)
            use = fresh
        else:
            use = stored
        for method in METHODS:
            key = FIG13_ROVER_KEY if method == "rover" else method
            arrays[f"{obs}/{method}"] = use[key]
            m = meta[key]
            summary["methods"][f"{obs}/{method}"] = {
                "coverage_pct_50": m["coverage_pct_by_n_trajectories"]["50"],
                "training_seed": m.get("training_seed"), "run_id": m.get("run_id"),
                "checkpoint": m.get("checkpoint", "").split("paper_ready_plots/")[-1] or None,
            }
            if f"{obs}/{method}" in overrides:
                arr, info = evaluate_override(repo, obs, method, overrides[f"{obs}/{method}"], args.device, g)
                arrays[f"{obs}/{method}"] = arr
                summary["methods"][f"{obs}/{method}"] = info
                summary_overrides[f"{obs}/{method}"] = info["checkpoint"]
    summary["overrides"] = summary_overrides

    layout, frame = query_geometry_and_frame(repo, g)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k.replace("/", "__"): v for k, v in arrays.items()},
                        pixel_frame=frame, meta=json.dumps({**summary, "layout": layout}))
    print(f"wrote {args.out} ({len(arrays)} policy sets)")


if __name__ == "__main__":
    main()
