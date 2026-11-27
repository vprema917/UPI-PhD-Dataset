"""
Shared helpers for the PhD analysis.

Thesis: An Integrated Artificial Intelligence and Blockchain Framework for Fraud
Mitigation, Dynamic Pricing and Payment Security: An Empirical Study of
UPI-Enabled E-Commerce in India

All data are official: NPCI UPI product and ecosystem statistics (npci.org.in)
and Lok Sabha answers of the Ministry of Finance on UPI frauds.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEED = 2026
rng = np.random.default_rng(SEED)

# Categorical palette, fixed order (validated reference palette, light mode)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans",
    "font.size": 9.5, "lines.linewidth": 2, "legend.frameon": False,
})

SYNTH_NOTE = "Source: NPCI; Lok Sabha (Ministry of Finance)"


def load(name, **kw):
    """Read one cleaned CSV from data/."""
    return pd.read_csv(DATA / name, **kw)


def save_fig(fig, name, note=SYNTH_NOTE):
    fig.text(0.99, 0.01, note, ha="right", va="bottom", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def save_tab(df, name, index=False):
    df.to_csv(TAB / f"{name}.csv", index=index)
    return df


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mape(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs((a - b) / a)) * 100)
