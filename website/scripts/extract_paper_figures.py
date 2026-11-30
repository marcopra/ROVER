#!/usr/bin/env python3
"""Crop selected figures out of the paper PDF (vector -> raster) for the website.

Needs ``pdftoppm`` (poppler) and Pillow. Regions are given as vertical page
fractions and then auto-trimmed to the ink bounding box.

    python website/scripts/extract_paper_figures.py --pdf rover.pdf
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

WEB = Path(__file__).resolve().parents[1]
# name: (page, top fraction, bottom fraction, left fraction, right fraction)
FIGURES = {
    "fig1_sink_state":      (6, 0.085, 0.185, 0.12, 0.88),
    "fig2_middle_room":     (8, 0.085, 0.255, 0.12, 0.88),
    "fig3_coverage_curves": (9, 0.075, 0.298, 0.12, 0.88),
    "fig8_two_rooms_ddpg":  (26, 0.375, 0.566, 0.12, 0.88),
    "fig9_pixels_ddpg_sac": (27, 0.085, 0.485, 0.12, 0.88),
    "fig13_pointmaze":      (32, 0.085, 0.275, 0.10, 0.90),
}


def autocrop(img: Image.Image, pad: int = 28) -> Image.Image:
    bg = Image.new(img.mode, img.size, (255, 255, 255))
    box = ImageChops.difference(img, bg).getbbox()
    if box is None:
        raise ValueError("empty crop region")
    l, t, r, b = box
    return img.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, img.width), min(b + pad, img.height)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, default=WEB.parent / "rover.pdf")
    ap.add_argument("--out-dir", type=Path, default=WEB / "assets/figures")
    ap.add_argument("--dpi", type=int, default=260)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, (page, t, b, l, r) in FIGURES.items():
            prefix = Path(tmp) / name
            subprocess.run(["pdftoppm", "-r", str(args.dpi), "-png", "-f", str(page), "-l", str(page),
                            "-singlefile", str(args.pdf), str(prefix)], check=True)
            img = Image.open(f"{prefix}.png").convert("RGB")
            w, h = img.size
            out = autocrop(img.crop((int(l * w), int(t * h), int(r * w), int(b * h))))
            out.save(args.out_dir / f"{name}.webp", quality=92, method=6)
            print(name, out.size)


if __name__ == "__main__":
    main()
