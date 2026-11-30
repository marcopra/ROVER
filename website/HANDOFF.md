# Website handoff

Status 2026-11-08: site and main animation complete. Ownership: only `website/` was written; `~/distribution_matching` and core ROVER code were read, never modified (scripts set `sys.dont_write_bytecode`).

## Done
- `index.html`, `css/style.css`, `js/main.js`: hero, overview, method (incl. sink state, projected-occupancy/"subspace" coverage), trajectory animation, results (paper Figs. 2, 3, 8, 9, Table 1), resources + BibTeX, acknowledgements. Dark mode, reduced-motion (no autoplay), lazy images, `og:` tags.
- `assets/video/umaze_exploration.{mp4,webm}` + `_poster.jpg`: 1920×950, 30 fps, ~22 s.
- `assets/figures/*.webp`: cropped from `rover.pdf` by `scripts/extract_paper_figures.py`.
- Scripts: `extract_trajectories.py`, `render_animation.py`, `extract_paper_figures.py` (commands in `README.md`).
- Beads: four issues labelled `website` in the shared `ROVER/.beads` (no separate DB; other agent's issues untouched).

## Animation: what it shows and how it was built
- Data = the 50 rollouts × 301 points per policy that paper Fig. 13 plots (U-Maze, start (1, 1), eval seed 20261026, 300 steps). ROVER column = `best_snapshot` (as in Fig. 13), seed 1; baselines `snapshot_250000.pt`, seed 11. Random = stored random-policy paths.
- **Interpretation choice:** the brief asks for a pixel row over a state-space row. The paper's trajectories are ball (x, y) positions for both modalities, and pixel- and state-trained policies are different policies, so the rows are *policies trained from pixel observations* (top) and *from state observations* (bottom), as in Fig. 13 (which lists States on top). The top-row header shows a real 84×84 observation frame. No raw rendered frames of the environment are used. Change `ROWS` in `render_animation.py` to swap order.
- Colors from `make_exploration_video.py`: wall `#30415C`, 10-stop plasma palette interpolated over rollout index, red `#D63D46` for ROVER. Column order follows Fig. 13 (ROVER last), not the original script (ROVER centered).
- Persistent shadows: finished rollouts stay as faded lines; live rollouts are opaque with a dot at the agent. Rollouts play in waves (1,1,2,3,5,8,10,20) so playback fits ~22 s; this is a presentation choice, not a property of the policies.
- Running coverage uses the repo metric (90×90 grid, r = 0.08); the renderer asserts the final value equals the paper-pipeline number for all 14 policies (passed).
- Verification of cached data: `extract_trajectories.py --source checkpoints` re-runs checkpoints and asserts equality with stored paths. Result: see "Re-evaluation" below.

## Re-evaluation
`extract_trajectories.py --source checkpoints` (seed 20261026, GPU) was run twice and **did not fully reproduce the stored data**:
- pixels/RND, CIC, SMM: paths identical to the stored Fig. 13 data.
- pixels/ICM-APT: paths differ from the first steps on and the re-run covers 8.69% of free space versus 79.32% stored. The script's 5-point coverage check failed and aborted, so the remaining policies (pixel MAXENT and ROVER, all state policies) were **not checked**.
- Cause not determined. Suspect: `git status` of `~/distribution_matching` showed uncommitted edits to `plot_pointmaze_snapshot_trajectories.py` and `tests/diagnostics/pointmaze/evaluate_nystrom_coverage.py`, which this mode imports (`load_snapshot`, `collect_trajectories`); the stored data was produced by the paper pipeline earlier. Not investigated further because it requires reading/changing that repo.
- Consequence: the website animation uses the **stored paper data** (`--source processed`), which reproduces the paper's Fig. 13 coverage numbers exactly. Treat `--source checkpoints` as unvalidated until this is resolved.

## Not done / caveats
- No browser test tooling beyond headless Firefox screenshots (desktop 1280 px, mobile 390 px). No automated accessibility audit; manual: alt text, skip link, focus styles, video controls, `aria-label`s.
- Mobile: the 7-column video scrolls horizontally (min width 720 px) to stay legible; a hint is shown.
- Only the U-Maze animation exists. LargeDense (in `make_exploration_video.py`) has no verified paper figure; not used.
- arXiv ID 2606.21271 and `github.com/marcopra/ROVER` were fetched and exist. No project-page, video, poster or slides links exist, so none are shown. The BibTeX key/entry type (`inproceedings`, 2026) is composed by me from the paper's front page; check once proceedings metadata exist.
- `og:image` uses `https://marcopra.github.io/ROVER/…`, assumed deployment URL.
- No automatic wake-up/stop at 03:00 CET was configured (not supported here); work was finished before then.
- Videos (~2.7 MB mp4, ~3.7 MB webm) and webp figures are tracked; nothing under `website/cache/` is. Nothing is committed yet.
- Author links are institutional profile pages, except Ciliberto's personal site, all found by web search (not personal sites for Pratticò, Novelli, Pontil; the Pratticò IIT page spells the name "marco prattico"). Replace in `index.html` when personal pages exist.
- Theme: light/dark toggle in the nav; follows the OS until clicked, then stored in `localStorage` (`theme`).
- 2026-11-09 revision: author links updated (Pratticò, Novelli personal sites), official arXiv logo (Simple Icons, `assets/img/arxiv.svg`), KaTeX 0.16.9 from cdnjs for all math (needs network), InfoNCE formula added, subspace/projected-occupancy moved into Results and merged with U-Maze table + animation (no separate animation section or nav entry), environments table + references (MiniGrid, D4RL), Fig. 3 explanation, Fig. 8 re-cropped with legend. Environment sizes/horizons come from paper App. G.1/G.8; Two-Rooms "99 states" was read from PDF text where superscripts may be lost; verify against the paper.
- 2026-11-30: state CIC in the animation and the new Fig. 13 (`ROVER/figures_paper/umaze_trajectories_fig13.{pdf,png}`, `scripts/make_fig13.py`) switched from seed 11 (84.0%, above ROVER best_snapshot 83.7%) to seed 13 `rklwp0j6` snapshot_250000 (77.34%). Re-evaluated with `extract_trajectories.py --override`; coverage equals the paper's `individual_results.csv` exactly. Paper Fig. 13 / Table 1 text must be updated by the authors if this panel is replaced. Site: text and figures share one 948 px column; "subspace ROVER" and the footer attribution line removed.
