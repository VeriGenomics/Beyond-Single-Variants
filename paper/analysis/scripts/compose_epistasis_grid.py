#!/usr/bin/env python
"""Tile the 8 standalone epistasis PR/ROC PNGs (from
23_combined_epistasis_pr.py) into two contact-sheet images, one per dataset:

  epistasis_pr_roc_composite_abell.png
  epistasis_pr_roc_composite_siraj.png

each a single row of 4 panels: zero-shot PR, ROC, linear-probe PR, ROC.

This does NOT re-render anything -- it pastes the already-exported PNGs
verbatim (each keeps its own font sizes, chosen for a standalone figure) into
a grid, the same operation you'd do by hand in Figma/PowerPoint. No data is
touched; each panel already carries its own full title, so no extra row/
column labels are added here.

One composite per dataset (rather than one 4-row image with both datasets stacked): Abell and Siraj now have their
own candidate-population conventions (see 23_combined_epistasis_pr.py's
module docstring for the matched-N fix), so keeping them visually and
numerically separate avoids implying they're on the same footing.

Run 23_combined_epistasis_pr.py first (writes the 8 PNG/PDF pairs into
cross_dataset/), then this script (reads those 8 PNGs, writes the two
composites). The 8 per-combination files are not kept in the repo after
compositing -- delete them once the composites look right, or keep them if
you want the individual files too.
"""
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DIR = Path(os.environ.get("PAPER_OUTPUTS", os.path.join(os.environ.get("PROJECT_ROOT", "."), "paper_outputs"))) / "pairwise/cross_dataset"
FONT_PATH = os.environ.get("CONDA_ENVS", ".") + "/analysis/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"

DATASETS = ["abell", "siraj"]
ROWS = ["zero_shot", "linear_probe"]
COLS = ["pr", "roc"]

MARGIN = 24
GUTTER = 20
TITLE_H = 280
# Point size equivalent to the 17pt matplotlib titles used elsewhere (see
# combined_Iexp_vs_Imodel_siraj's fig.suptitle, figure_6_personal_genome's
# fig.suptitle, and 21_add_linear_probing_significant.py's panel titles) at
# the 300dpi these per-panel PNGs are rendered at:
# 17 * 300/72 = 70.8px -- this is what makes "same font size" mean the same
# thing across a PIL-composited image and a pure-matplotlib one.
TITLE_FONT_SIZE = 71

# Per-dataset title text and panel layout. Both datasets are a single row of
# 4 panels (PR/ROC x zero-shot/linear-probe flattened), no title.
LAYOUTS = {
    "abell": {
        "title": None,
        "grid": [[(readout, metric) for readout in ROWS for metric in COLS]],
    },
    "siraj": {
        "title": None,
        "grid": [[(readout, metric) for readout in ROWS for metric in COLS]],
    },
}


def make_composite(dataset: str) -> None:
    imgs = {
        (readout, metric): Image.open(DIR / f"epistasis_{metric}_{dataset}_{readout}.png")
        for readout in ROWS
        for metric in COLS
    }

    cell_w = max(im.width for im in imgs.values())
    cell_h = max(im.height for im in imgs.values())

    grid = LAYOUTS[dataset]["grid"]
    n_rows = len(grid)
    n_cols = len(grid[0])

    title_text = LAYOUTS[dataset]["title"]
    title_h = TITLE_H if title_text else 0

    canvas_w = n_cols * cell_w + (n_cols - 1) * GUTTER + 2 * MARGIN
    canvas_h = title_h + n_rows * cell_h + (n_rows - 1) * GUTTER + 2 * MARGIN

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")

    if title_text:
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype(FONT_PATH, TITLE_FONT_SIZE)
        bbox = draw.textbbox((0, 0), title_text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((canvas_w - tw) / 2, (title_h - th) / 2 - bbox[1]), title_text, fill="black", font=font)

    for r, row in enumerate(grid):
        for c, (readout, metric) in enumerate(row):
            im = imgs[(readout, metric)]
            x = MARGIN + c * (cell_w + GUTTER)
            y = title_h + MARGIN + r * (cell_h + GUTTER)
            canvas.paste(im, (x, y))

    out = DIR / f"epistasis_pr_roc_composite_{dataset}.png"
    canvas.save(out)
    print(f"Wrote {out} ({canvas.width}x{canvas.height})")


def make_combined() -> None:
    """Siraj (top row) and Abell (bottom row), 4 panels each, no title."""
    rows = [
        [Image.open(DIR / f"epistasis_{metric}_{dataset}_{readout}.png") for readout in ROWS for metric in COLS]
        for dataset in ["siraj", "abell"]
    ]
    cell_w = max(im.width for row in rows for im in row)
    cell_h = max(im.height for row in rows for im in row)
    n_rows, n_cols = len(rows), len(rows[0])
    canvas = Image.new(
        "RGB",
        (n_cols * cell_w + (n_cols - 1) * GUTTER + 2 * MARGIN, n_rows * cell_h + (n_rows - 1) * GUTTER + 2 * MARGIN),
        "white",
    )
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            canvas.paste(im, (MARGIN + c * (cell_w + GUTTER), MARGIN + r * (cell_h + GUTTER)))
    out = DIR / "epistasis_pr_roc_composite_combined.png"
    canvas.save(out)
    print(f"Wrote {out} ({canvas.width}x{canvas.height})")


def main() -> None:
    for dataset in DATASETS:
        make_composite(dataset)
    make_combined()


if __name__ == "__main__":
    main()
