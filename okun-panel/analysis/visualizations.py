"""Academic figures for the EU-27 Okun panel.

The dependency is the processed panel, or the annual means derived from it.
Each function writes a PDF for the paper and a PNG for inspection.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_STYLE = {
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
}

_GDP_COLOR = "#1f4e79"
_DELTA_COLOR = "#9b2c2c"
_GUIDE_COLOR = "#b0b0b0"


def save_okun_scatter(panel: pd.DataFrame, directory: Path) -> tuple[Path, Path]:
    """Scatter the unemployment change against real GDP growth.

    The line is a visual guide to the bivariate cloud. It is not the panel estimate.
    """
    directory.mkdir(parents=True, exist_ok=True)
    x = panel["gdp_growth"].to_numpy(dtype=float)
    y = panel["delta_unemployment"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)

    with plt.rc_context(_STYLE):
        figure, axis = plt.subplots(figsize=(7.2, 5.2))
        axis.axhline(0, color=_GUIDE_COLOR, linewidth=0.8, zorder=0)
        axis.axvline(0, color=_GUIDE_COLOR, linewidth=0.8, zorder=0)
        axis.scatter(x, y, s=18, alpha=0.45, color=_GDP_COLOR, linewidths=0, zorder=2)
        axis.plot(
            x_line,
            intercept + slope * x_line,
            color=_DELTA_COLOR,
            linewidth=1.3,
            label="Linear fit",
            zorder=3,
        )
        axis.set_xlabel("Real GDP growth (%)")
        axis.set_ylabel("Change in the unemployment rate (percentage points)")
        axis.set_title("EU-27, 2001–2024")
        axis.legend(loc="upper right")
        figure.tight_layout()
        paths = _write(figure, directory / "okun_scatter")
        plt.close(figure)
    return paths


def save_annual_means_figure(annual: pd.DataFrame, directory: Path) -> tuple[Path, Path]:
    """Plot the unweighted yearly means of growth and the unemployment change."""
    directory.mkdir(parents=True, exist_ok=True)
    years = annual["year"].to_numpy()

    with plt.rc_context(_STYLE):
        figure, axes = plt.subplots(2, 1, figsize=(7.2, 7.0), sharex=True, constrained_layout=True)
        series = (
            (axes[0], annual["gdp_growth"], _GDP_COLOR, "Real GDP growth (%)"),
            (axes[1], annual["delta_unemployment"], _DELTA_COLOR, "Unemployment change (percentage points)"),
        )
        for axis, values, color, label in series:
            axis.axhline(0, color=_GUIDE_COLOR, linewidth=0.8, zorder=0)
            axis.plot(years, values, color=color, marker="o", markersize=3.5, linewidth=1.3)
            axis.set_ylabel(label, labelpad=8)
            for crisis in (2009, 2020):
                axis.axvline(crisis, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
        axes[0].plot([], [], color="#666666", linestyle="--", linewidth=0.8, label="2009 and 2020")
        axes[0].legend(loc="upper left")
        axes[0].set_title("Unweighted cross-country means, EU-27")
        axes[1].set_xlabel("Year")
        axes[1].set_xticks(range(int(years.min()), int(years.max()) + 1, 2))
        paths = _write(figure, directory / "annual_means")
        plt.close(figure)
    return paths


def _write(figure: plt.Figure, stem: Path) -> tuple[Path, Path]:
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    return pdf_path, png_path
