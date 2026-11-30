# ROVER project website

Static site (HTML + CSS + ~40 lines of JS, no build step). Everything the page needs is tracked in
`index.html`, `css/`, `js/`, `assets/`. Regenerable intermediates (`cache/`) are git-ignored.

## Preview

```bash
cd website && python3 -m http.server 8000   # open http://localhost:8000
```

## Deploy (GitHub Pages)

Either: repo Settings → Pages → *GitHub Actions*, then copy `website/deploy/pages.yml` to
`.github/workflows/pages.yml` (publishes the `website/` folder on every push touching it);
or publish `website/` to a `gh-pages` branch. `og:image` assumes `https://marcopra.github.io/ROVER/`;
change it in `index.html` if the site lives elsewhere.

## Regenerating assets

All scripts take the research repository as `--repo` (default `$ROVER_RESEARCH_REPO`, else `~/distribution_matching`)
and only read from it. Use its `dist_matching` conda env (torch, mujoco, cv2, Pillow, imageio-ffmpeg).

```bash
# 1. trajectories behind paper Fig. 13 -> website/cache/umaze_start_1_1.npz
python website/scripts/extract_trajectories.py --source processed      # reads stored paper data (default)
python website/scripts/extract_trajectories.py --source checkpoints    # re-runs the pretrained checkpoints and checks them against stored data (currently NOT validated: see HANDOFF.md)

# 2. animation -> website/assets/video/umaze_exploration.{mp4,webm}, *_poster.jpg (~2 min on CPU)
python website/scripts/render_animation.py            # --preview for a still of the final frame only

# 3. paper figures (needs pdftoppm) -> website/assets/figures/*.webp
python website/scripts/extract_paper_figures.py --pdf rover.pdf
```

Animation parameters (waves, palette, layout, fps) are constants at the top of `render_animation.py`.
The renderer asserts that its running coverage ends exactly at the coverage numbers stored by the paper pipeline.

## Provenance (all in `~/distribution_matching/paper_ready_plots`)

| Item | Source |
| --- | --- |
| Trajectories (50 × 301 xy points / policy) | `data/processed/trajectory_plots/{states,pixels}/start_1_1/ntraj_35_and_50/trajectory_coordinates_*_evalseed_20261026.npz` |
| Coverage numbers | `.../trajectory_setting_coverage_*.json` (`coverage_pct_by_n_trajectories["50"]`) |
| Checkpoints | `models/pointmaze_subspace/{states,pixels}/<method>/start_1_1/seed_*/<run>/…/snapshot_250000.pt`; ROVER uses `best_snapshot.pt` (as in Fig. 13), seed 1; baselines seed 11, except state-observation CIC: seed 13 (`--override states/cic=models/pointmaze_subspace/states/cic/start_1_1/seed_13/rklwp0j6/models/snapshot_250000.pt`, 77.34%, checked against `individual_results.csv`). Paper-style Fig. 13 replacement: `python website/scripts/make_fig13.py --out-dir figures_paper`. Exact paths: `extract_trajectories.py` writes them into the cache `meta`. |
| Maze geometry, pixel frame | `env.get_debug_maze_layout()` / `env.reset()` via the paper's `generate_trajectory_figures.make_eval_env` |
| Paper figures, Table 1 | `rover.pdf` (Figs. 1, 2, 3, 8, 9, 13; Table 1 typed by hand from the PDF) |

Evaluation: PointMaze U-Maze, start (1, 1), eval seed 20261026, 300 steps. Checkpoints are **not** copied or committed.

## Interpretation notes / handoff

See `HANDOFF.md`.
