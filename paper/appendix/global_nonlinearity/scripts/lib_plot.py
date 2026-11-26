"""Matplotlib style for appendix figures (validated reference categorical palette, fixed order)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CELLS = ["K562", "HepG2", "HCT116", "SK-N-SH", "A549"]
CELL_COLOR = dict(zip(CELLS, CAT))
CELL_COLOR["GM12878"] = CAT[6]
LINK_COLOR = {"linear": INK2, "sigmoid": CAT[1], "ispline": CAT[2]}
REP_COLOR = {"anchored": CAT[0], "log2fc": CAT[1]}
NULL_FILL = "#d9d8d3"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "legend.frameon": False,
    "lines.linewidth": 2, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, path):
    fig.savefig(str(path) + ".pdf", bbox_inches="tight")
    fig.savefig(str(path) + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
