#!/usr/bin/env python3
"""Render the U-Maze exploration animation (paper Figure 13, in motion).

Consumes the trajectory cache written by ``extract_trajectories.py`` and never
touches the research repository. Layout mirrors Figure 13: seven policy columns
(Random, RND, CIC, SMM, ICM-APT, MAXENT, ROVER); the top row holds policies
trained from pixel observations, the bottom row policies trained from state
observations. Both rows replay the same rollout indices at the same instant;
every rollout leaves a persistent, colour-coded shadow behind it.

Colours follow ``make_exploration_video.py`` (wall, plasma-like trajectory
palette, red ROVER label). Running coverage uses the repository metric
(90x90 free-space grid, radius 0.08) and is asserted to reproduce the paper's
final per-policy coverage numbers.

    python website/scripts/render_animation.py            # mp4 + webm + posters
    python website/scripts/render_animation.py --preview  # fast low-res check
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WEB = Path(__file__).resolve().parents[1]

# ---- palette (from make_exploration_video.py) ------------------------------
WALL = (0x30, 0x41, 0x5C)
INK = (0x30, 0x41, 0x5C)
MUTED = (0x74, 0x81, 0x96)
ROVER_RED = (0xD6, 0x3D, 0x46)
START_RED = (0xE0, 0x1B, 0x24)
BG = (255, 255, 255)
TRAJ_PALETTE = ("#5C01A6", "#7901A8", "#9613A1", "#B3318D", "#CC4A78",
                "#E16462", "#EF8050", "#F69F3E", "#F6BF33", "#E8DE2A")

METHODS = [("random", "Random Policy"), ("rnd", "RND"), ("cic", "CIC"), ("smm", "SMM"),
           ("icm_apt", "ICM-APT"), ("maxent", "MAXENT"), ("rover", "ROVER")]
ROWS = [("pixels", "Pixel observations", "policy input: 4 stacked 84×84 frames"),
        ("states", "State observations", "policy input: (x, y, vx, vy)")]

# ---- timeline ---------------------------------------------------------------
# Rollouts are replayed in waves; later waves run more rollouts in parallel so the
# shadow of the whole 50-trajectory sample builds up in about 20 s.
WAVES = [(1, 2.6), (1, 2.0), (2, 2.0), (3, 2.0), (5, 2.0), (8, 2.0), (10, 2.0), (20, 2.4)]
INTRO_S, HOLD_S = 0.8, 4.0
HORIZON = 300  # steps per rollout (positions 0..300)

# ---- geometry (pixels at final resolution) -----------------------------------
W, H = 1920, 950
MARGIN, GAP, SS = 44, 14, 2          # SS = supersampling factor of the panels
PANEL = (W - 2 * MARGIN - 6 * GAP) // 7
ROW_TOP = (104, 488)                 # y of each row's header
HEADER_H, TITLE_H = 38, 66
VIEW = 2.0  # half-width of the displayed window: keeps a 0.5-unit rim of wall around the walkable area
HIST_ALPHA, HIST_W, LIVE_W = 0.62, 3.0, 4.0


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))


def traj_color(i: int, n: int = 50) -> tuple[int, int, int]:
    pos = i / (n - 1) * (len(TRAJ_PALETTE) - 1)
    lo = int(np.floor(pos)); hi = min(lo + 1, len(TRAJ_PALETTE) - 1); f = pos - lo
    a, b = np.array(hex_rgb(TRAJ_PALETTE[lo])), np.array(hex_rgb(TRAJ_PALETTE[hi]))
    return tuple(int(round(x)) for x in a * (1 - f) + b * f)


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    path = f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:  # Inter missing: fall back to DejaVu so the script still runs
        name = "DejaVuSans-Bold" if weight in ("Bold", "SemiBold") else "DejaVuSans"
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}.ttf", size)


class Coverage:
    """Repository coverage metric (agent.rover_visualization.domains.pointmaze_free_space_coverage)."""

    def __init__(self, layout: dict, grid: int = 90, radius: float = 0.08):
        lo, hi = layout["maze_lower"], layout["maze_upper"]
        xs, ys = np.linspace(lo[0], hi[0], grid, dtype=np.float32), np.linspace(lo[1], hi[1], grid, dtype=np.float32)
        pts = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        w = np.asarray(layout["wall_rectangles"], dtype=np.float32)
        inside = ((pts[:, :1] >= w[:, 0]) & (pts[:, :1] <= w[:, 0] + w[:, 2]) &
                  (pts[:, 1:] >= w[:, 1]) & (pts[:, 1:] <= w[:, 1] + w[:, 3])).any(1)
        self.free, self.r2 = pts[~inside], radius ** 2
        self.covered = np.zeros(len(self.free), bool)

    def add(self, points: np.ndarray) -> None:
        if len(points):
            d = ((self.free[:, None, :] - points[None]) ** 2).sum(-1).min(1)
            self.covered |= d <= self.r2

    @property
    def pct(self) -> float:
        return 100.0 * self.covered.mean()


class Panel:
    """One maze panel: static base, persistent history shadow, live layer."""

    def __init__(self, layout: dict, trajs: np.ndarray):
        self.t = trajs                                   # (50, 301, 2)
        centre = (np.array(layout["maze_lower"]) + np.array(layout["maze_upper"])) / 2
        self.lo, self.hi = centre - VIEW, centre + VIEW
        self.size = PANEL * SS
        self.scale = self.size / (self.hi[0] - self.lo[0])
        base = np.full((self.size, self.size, 3), 255, np.uint8)
        for x, y, w, h in layout["wall_rectangles"]:
            x0, y1 = self.px((x, y)); x1, y0 = self.px((x + w, y + h))
            cv2.rectangle(base, (x0, y0), (x1, y1), WALL, -1)
        self.base = base.astype(np.float32)
        self.hist = self.base.copy()
        self.cov = Coverage(layout)
        self.revealed = np.zeros(len(trajs), int)   # points already counted in coverage

    def reveal(self, eps: range, step: int) -> None:
        """Count trajectory points 0..step of ``eps`` towards running coverage."""
        for i in eps:
            if step + 1 > self.revealed[i]:
                self.cov.add(self.t[i, self.revealed[i]:step + 1])
                self.revealed[i] = step + 1

    def px(self, p) -> tuple[int, int]:
        return (int(round((p[0] - self.lo[0]) * self.scale)), int(round((self.hi[1] - p[1]) * self.scale)))

    def _blend(self, img: np.ndarray, pts: np.ndarray, color, width: float, alpha: float) -> None:
        if len(pts) < 2:
            return
        mask = np.zeros(img.shape[:2], np.uint8)
        poly = (np.array([self.px(p) for p in pts], np.int32) * 16).reshape(-1, 1, 2)  # 4 fractional bits
        cv2.polylines(mask, [poly], False, 255, max(1, int(round(width * SS))), cv2.LINE_AA, shift=4)
        a = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
        img[:] = img * (1 - a) + np.array(color, np.float32) * a

    def commit(self, eps: range) -> None:
        for i in eps:
            self._blend(self.hist, self.t[i], traj_color(i), HIST_W, HIST_ALPHA)

    def render(self, eps: range, step: float) -> np.ndarray:
        """History + live trails of ``eps`` up to ``step`` (fractional) + agents."""
        img = self.hist.copy()
        n = int(np.floor(step)); f = step - n
        heads = []
        for i in eps:
            pts = self.t[i, :n + 1]
            if f > 0 and n < HORIZON:
                pts = np.vstack([pts, self.t[i, n] * (1 - f) + self.t[i, n + 1] * f])
            self._blend(img, pts, traj_color(i), LIVE_W, 1.0)
            heads.append((pts[-1], traj_color(i)))
        out = np.clip(img, 0, 255).astype(np.uint8)
        sx, sy = self.px(self.t[0, 0])
        cv2.circle(out, (sx, sy), 9 * SS // 2 + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (sx, sy), 7 * SS // 2, START_RED, -1, cv2.LINE_AA)
        for p, c in heads:
            q = self.px(p)
            cv2.circle(out, q, 8 * SS // 2 + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, q, 6 * SS // 2, c, -1, cv2.LINE_AA)
            cv2.circle(out, q, 6 * SS // 2, INK, 1, cv2.LINE_AA)
        return cv2.resize(out, (PANEL, PANEL), interpolation=cv2.INTER_AREA)


def panel_xy(col: int, row: int) -> tuple[int, int]:
    return MARGIN + col * (PANEL + GAP), ROW_TOP[row] + HEADER_H + TITLE_H


def static_background(pixel_frame: np.ndarray, header: bool) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    if header:  # title and subtitle; omitted in the slide version
        d.text((MARGIN, 26), "Where do reward-free policies go?", font=font("Bold", 34), fill=INK)
        d.text((MARGIN, 70), "PointMaze U-Maze · start (1, 1) · 50 stochastic rollouts × 300 steps per policy · same rollout index replayed in both rows",
               font=font("Regular", 19), fill=MUTED)
    thumb = Image.fromarray(pixel_frame).convert("RGB").resize((34, 34), Image.NEAREST)
    for r, (key, title, sub) in enumerate(ROWS):
        y = ROW_TOP[r]
        x = MARGIN
        if key == "pixels":
            img.paste(thumb, (x, y + 2)); d.rectangle((x, y + 2, x + 33, y + 35), outline=INK)
            x += 46
        d.text((x, y), title, font=font("Bold", 24), fill=INK)
        d.text((x + d.textlength(title, font=font("Bold", 24)) + 16, y + 5), sub, font=font("Regular", 18), fill=MUTED)
        for c, (mid, label) in enumerate(METHODS):
            px, py = panel_xy(c, r)
            f = font("Bold", 24 if mid != "rover" else 25)
            tw = d.textlength(label, font=f)
            d.text((px + (PANEL - tw) / 2, py - TITLE_H + 4), label, font=f, fill=ROVER_RED if mid == "rover" else INK)
    # legend
    y = H - 78  # keeps the legend clear of the browser video controls
    gx, gw = MARGIN + 150, 300
    d.text((MARGIN, y - 5), "Rollout index", font=font("SemiBold", 19), fill=INK)
    for i in range(gw):
        d.line((gx + i, y, gx + i, y + 14), fill=traj_color(round(i / (gw - 1) * 49)))
    d.text((gx - 24, y - 5), "1", font=font("Regular", 18), fill=MUTED)
    d.text((gx + gw + 10, y - 5), "50", font=font("Regular", 18), fill=MUTED)
    lx = gx + gw + 70
    d.ellipse((lx, y, lx + 14, y + 14), fill=START_RED, outline=(255, 255, 255))
    d.text((lx + 24, y - 5), "start", font=font("Regular", 18), fill=MUTED)
    d.text((lx + 100, y - 5), "Faded lines: finished rollouts.  Percentage: share of free-space cells covered so far.",
           font=font("Regular", 18), fill=MUTED)
    return img


def build_schedule() -> list[tuple[int, range, float, float]]:
    """(wave start time, episode range, duration) per wave."""
    t, out, idx = INTRO_S, [], 0
    for k, dur in WAVES:
        out.append((t, range(idx, idx + k), dur)); t += dur; idx += k
    assert idx == 50
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=WEB / "cache/umaze_start_1_1.npz")
    ap.add_argument("--out-dir", type=Path, default=WEB / "assets/video")
    ap.add_argument("--name", default="umaze_exploration")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--no-header", action="store_true", help="omit title and subtitle (slide version)")
    ap.add_argument("--preview", action="store_true", help="only write the final frame as PNG")
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg binary (default: PATH, then imageio-ffmpeg)")
    args = ap.parse_args()

    with np.load(args.cache, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"])); layout = meta["layout"]
        pixel_frame = z["pixel_frame"]
        trajs = {k: z[k] for k in z.files if "__" in k}
    panels = {(r, m): Panel(layout, trajs[f"{r}__{m}"]) for r, _, _ in ROWS for m, _ in METHODS}
    bg = static_background(pixel_frame, header=not args.no_header)
    sched = build_schedule()
    anim_end = sched[-1][0] + sched[-1][2]
    n_frames = int(round((anim_end + HOLD_S) * args.fps))
    cov_font, ctr_font = font("SemiBold", 22), font("SemiBold", 22)
    committed = 0

    def advance(t: float) -> tuple[range, float]:
        """Move panel state to time t (monotonic). Returns live episodes and step."""
        nonlocal committed
        for wi in range(committed, len(sched)):
            s, eps, dur = sched[wi]
            if t >= s + dur:
                for p in panels.values():
                    p.reveal(eps, HORIZON); p.commit(eps)
                committed = wi + 1
            elif t >= s:
                step = (t - s) / dur * HORIZON
                for p in panels.values():
                    p.reveal(eps, int(step))
                return eps, step
        return range(0), float(HORIZON)

    def compose(live: range, step: float, t: float) -> Image.Image:
        frame = np.asarray(bg).copy()
        for (r, m), p in panels.items():
            x, y = panel_xy([mm for mm, _ in METHODS].index(m), [rr for rr, _, _ in ROWS].index(r))
            frame[y:y + PANEL, x:x + PANEL] = p.render(live, step)
            if m == "rover":
                cv2.rectangle(frame, (x - 3, y - 3), (x + PANEL + 2, y + PANEL + 2), ROVER_RED, 3)
        img = Image.fromarray(frame); d = ImageDraw.Draw(img)
        for (r, m), p in panels.items():
            x, y = panel_xy([mm for mm, _ in METHODS].index(m), [rr for rr, _, _ in ROWS].index(r))
            txt = f"{p.cov.pct:.1f}%"
            d.text((x + PANEL / 2 - d.textlength(txt, font=cov_font) / 2, y - 34), txt, font=cov_font,
                   fill=ROVER_RED if m == "rover" else MUTED)
        done = sum(len(e) for s, e, dur in sched if t >= s + dur)
        label = f"Rollouts {live.start + 1}–{live.stop} of 50" if len(live) else "All 50 rollouts"
        if len(live) == 1:
            label = f"Rollout {live.start + 1} of 50"
        d.text((W - MARGIN - d.textlength(label, font=ctr_font), 30), label, font=ctr_font, fill=INK)
        bar_w = 360
        bx = W - MARGIN - bar_w
        d.rounded_rectangle((bx, 70, bx + bar_w, 76), 3, fill=(0xE6, 0xEA, 0xF0))
        frac = max(done + (len(live) * step / HORIZON if len(live) else 0), 0) / 50
        d.rounded_rectangle((bx, 70, bx + max(6, bar_w * frac), 76), 3, fill=ROVER_RED)
        return img

    if args.preview:
        live, step = advance(anim_end + 1)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        compose(live, step, anim_end + 1).save(args.out_dir / f"{args.name}_final_preview.png")
        verify_coverage(panels, meta)
        return

    ff = args.ffmpeg or shutil.which("ffmpeg")
    if ff is None:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mp4, webm = args.out_dir / f"{args.name}.mp4", args.out_dir / f"{args.name}.webm"
    base = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
            "-r", str(args.fps), "-i", "-", "-an"]
    procs = [
        subprocess.Popen(base + ["-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
                                 "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE),
        subprocess.Popen(base + ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(args.crf + 8), "-row-mt", "1",
                                 "-pix_fmt", "yuv420p", str(webm)], stdin=subprocess.PIPE),
    ]
    first = final = None
    for fi in range(n_frames):
        t = fi / args.fps
        live, step = advance(t)
        img = compose(live, step, t)
        first = first or img
        final = img
        raw = np.asarray(img).tobytes()
        for pr in procs:
            pr.stdin.write(raw)
        if fi % args.fps == 0:
            print(f"frame {fi}/{n_frames}", flush=True)
    for pr in procs:
        pr.stdin.close()
        assert pr.wait() == 0, "ffmpeg failed"
    verify_coverage(panels, meta)
    first.convert("RGB").save(args.out_dir / f"{args.name}_poster_start.jpg", quality=88)
    final.convert("RGB").save(args.out_dir / f"{args.name}_poster.jpg", quality=90)
    print(f"wrote {mp4} {webm} ({n_frames} frames @ {args.fps} fps)")


def verify_coverage(panels: dict, meta: dict) -> None:
    """Running coverage must end at the numbers stored with the paper data (Fig. 13)."""
    for (r, m), p in panels.items():
        expected = meta["methods"][f"{r}/{m}"]["coverage_pct_50"]
        assert abs(p.cov.pct - expected) < 1e-6, f"{r}/{m}: coverage {p.cov.pct} != paper pipeline {expected}"
    print("coverage check passed: final values equal paper-pipeline coverage for all 14 policies")


if __name__ == "__main__":
    main()
