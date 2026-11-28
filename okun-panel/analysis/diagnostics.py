"""Diagnostics for the country-and-year Okun specification.

A classical Hausman test and a joint Wald test of every country and year
dummy are not used. Random effects collapses to pooled OLS, the reported
standard errors are clustered by country, and there are only 27 clusters.
The tests below each have one restriction and use those clustered standard
errors, with a t distribution on G - 1 degrees of freedom.

The Mundlak terms ask whether the within-country slope equals the slope
across country means. The year-component term asks whether removing the
common year movement changes that within slope.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

DEPENDENT = "delta_unemployment"
REGRESSOR = "gdp_growth"


def diagnose_two_way(panel: pd.DataFrame) -> pd.DataFrame:
    """Return the Mundlak and year-component tests for the two-way model."""
    frame = _with_components(panel)
    degrees_of_freedom = int(frame["country_code"].nunique()) - 1
    groups = frame["country_code"]
    rows = []
    rows.extend(_mundlak_rows(frame, groups, degrees_of_freedom, year_effects=False))
    rows.extend(_mundlak_rows(frame, groups, degrees_of_freedom, year_effects=True))
    rows.extend(_year_component_rows(frame, groups, degrees_of_freedom))
    return pd.DataFrame(rows)


def _with_components(panel: pd.DataFrame) -> pd.DataFrame:
    required = [DEPENDENT, REGRESSOR, "country_code", "year"]
    missing = [column for column in required if column not in panel.columns]
    if missing:
        raise ValueError(f"Diagnostics panel is missing columns: {missing}.")
    frame = panel.loc[:, required].dropna().copy()
    if frame.duplicated(["country_code", "year"]).any():
        raise ValueError("Diagnostics require unique country-year observations.")

    country_mean = frame.groupby("country_code")[REGRESSOR].transform("mean")
    year_mean = frame.groupby("year")[REGRESSOR].transform("mean")
    grand_mean = frame[REGRESSOR].mean()
    frame["country_mean_growth"] = country_mean
    frame["within_deviation"] = frame[REGRESSOR] - country_mean - year_mean + grand_mean
    frame["year_component"] = year_mean - grand_mean
    return frame


def _mundlak_rows(frame: pd.DataFrame, groups: pd.Series, degrees_of_freedom: int, year_effects: bool) -> list[dict]:
    formula = f"{DEPENDENT} ~ {REGRESSOR} + country_mean_growth"
    if year_effects:
        formula += " + C(year)"
    fit = _clustered_ols(formula, frame, groups)
    test_name = "mundlak_with_year_effects" if year_effects else "mundlak_without_year_effects"
    return [
        _row(test_name, "within_slope", fit.params[REGRESSOR], fit.bse[REGRESSOR], degrees_of_freedom),
        _row(test_name, "country_mean_gap", fit.params["country_mean_growth"], fit.bse["country_mean_growth"], degrees_of_freedom),
    ]


def _year_component_rows(frame: pd.DataFrame, groups: pd.Series, degrees_of_freedom: int) -> list[dict]:
    fit = _clustered_ols(
        f"{DEPENDENT} ~ within_deviation + year_component + C(country_code)",
        frame,
        groups,
    )
    names = ["within_deviation", "year_component"]
    covariance = fit.cov_params().loc[names, names].to_numpy(dtype=float)
    contrast = np.array([1.0, -1.0])
    difference = float(fit.params["within_deviation"] - fit.params["year_component"])
    difference_se = float(np.sqrt(contrast @ covariance @ contrast))
    return [
        _row("year_component", "within_deviation", fit.params["within_deviation"], fit.bse["within_deviation"], degrees_of_freedom),
        _row("year_component", "common_year_component", fit.params["year_component"], fit.bse["year_component"], degrees_of_freedom),
        _row("year_component", "slope_difference", difference, difference_se, degrees_of_freedom),
    ]


def _clustered_ols(formula: str, frame: pd.DataFrame, groups: pd.Series):
    return smf.ols(formula, data=frame).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True},
    )


def _row(test: str, term: str, estimate: float, std_error: float, degrees_of_freedom: int) -> dict:
    estimate = float(estimate)
    std_error = float(std_error)
    t_statistic = estimate / std_error
    p_value = float(2 * stats.t.sf(abs(t_statistic), degrees_of_freedom))
    critical = float(stats.t.ppf(0.975, degrees_of_freedom))
    return {
        "test": test,
        "term": term,
        "estimate": estimate,
        "std_error": std_error,
        "t_statistic": t_statistic,
        "p_value": p_value,
        "ci_low": estimate - critical * std_error,
        "ci_high": estimate + critical * std_error,
        "degrees_of_freedom": degrees_of_freedom,
    }
