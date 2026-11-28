"""Descriptive summaries of the EU-27 estimation panel.

The panel is the dependency. The output is the sample structure, the
distribution of the three economic variables, their correlation, and the
unweighted cross-country mean of growth and unemployment change by year.
"""

import pandas as pd

SUMMARY_VARIABLES = ("unemployment", "gdp_growth", "delta_unemployment")
REQUIRED_COLUMNS = ("country_code", "year", *SUMMARY_VARIABLES)


def sample_coverage(panel: pd.DataFrame) -> dict:
    """Count countries, years and observations, and record whether the panel is balanced."""
    frame = _require_columns(panel)
    counts = frame.groupby("country_code")["year"].nunique()
    year_min = int(frame["year"].min())
    year_max = int(frame["year"].max())
    span = year_max - year_min + 1
    n_countries = int(frame["country_code"].nunique())
    balanced = (
        counts.nunique() == 1
        and int(counts.iloc[0]) == span
        and len(frame) == n_countries * span
        and not frame.duplicated(["country_code", "year"]).any()
    )
    return {
        "countries": n_countries,
        "year_min": year_min,
        "year_max": year_max,
        "years": int(frame["year"].nunique()),
        "observations": int(len(frame)),
        "balanced": balanced,
        "pearson_delta_unemployment_gdp_growth": float(
            frame["delta_unemployment"].corr(frame["gdp_growth"])
        ),
    }


def summary_statistics(panel: pd.DataFrame) -> pd.DataFrame:
    """Return count, mean, sample standard deviation, minimum and maximum.

    The standard deviation uses the sample divisor, n - 1.
    """
    frame = _require_columns(panel)
    summary = frame.loc[:, list(SUMMARY_VARIABLES)].agg(["count", "mean", "std", "min", "max"]).T
    summary.index.name = "variable"
    summary = summary.reset_index()
    summary["count"] = summary["count"].astype(int)
    return summary


def annual_cross_country_means(panel: pd.DataFrame) -> pd.DataFrame:
    """Average growth and the unemployment change across countries in each year.

    Each country receives the same weight, regardless of population or GDP.
    """
    frame = _require_columns(panel)
    return (
        frame.groupby("year", as_index=False)
        .agg(
            countries=("country_code", "nunique"),
            gdp_growth=("gdp_growth", "mean"),
            delta_unemployment=("delta_unemployment", "mean"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )


def _require_columns(panel: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in panel.columns]
    if missing:
        raise ValueError(f"Panel is missing columns required for descriptives: {missing}.")
    return panel
