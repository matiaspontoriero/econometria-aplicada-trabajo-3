"""Pooled OLS for the difference version of Okun's law.

The regression is delta_unemployment on an intercept and gdp_growth. It pools
country-years and does not remove country or year means.

Standard errors are clustered by country. debiased=True and group_debias=True
apply the finite-sample correction used by Stata's regress, vce(cluster).
p-values and 95% confidence intervals use a t distribution with G - 1 degrees
of freedom, where G is the number of countries in the estimation sample.
"""

import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PooledOLS
from scipy import stats

DEPENDENT = "delta_unemployment"
REGRESSOR = "gdp_growth"
PANEL_KEYS = ("country_code", "year")


def fit_pooled_ols(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Estimate pooled OLS on the supplied panel and return the coefficient table.

    Rows with a missing dependent variable or regressor are excluded and counted.
    Duplicate country-year keys are an error.
    """
    frame, n_dropped = _estimation_frame(panel)
    exog = sm.add_constant(frame[[REGRESSOR]], has_constant="add")
    result = PooledOLS(frame[DEPENDENT], exog).fit(
        cov_type="clustered",
        cluster_entity=True,
        debiased=True,
        group_debias=True,
    )

    countries = int(frame.index.get_level_values("country_code").nunique())
    degrees_of_freedom = countries - 1
    coefficients = _coefficient_table(result, degrees_of_freedom)
    fit = {
        "model": "pooled_ols",
        "dependent": DEPENDENT,
        "nobs": int(result.nobs),
        "countries": countries,
        "observations_dropped": n_dropped,
        "r_squared": float(result.rsquared),
        "covariance": "country-clustered",
        "t_degrees_of_freedom": degrees_of_freedom,
    }
    return coefficients, fit


def _estimation_frame(panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    required = [DEPENDENT, REGRESSOR, *PANEL_KEYS]
    missing = [column for column in required if column not in panel.columns]
    if missing:
        raise ValueError(f"Pooled OLS panel is missing columns: {missing}.")

    frame = panel.loc[:, required].copy()
    n_dropped = int(frame[[DEPENDENT, REGRESSOR]].isna().any(axis=1).sum())
    frame = frame.dropna(subset=[DEPENDENT, REGRESSOR])
    frame = frame.set_index(list(PANEL_KEYS)).sort_index()
    if frame.index.duplicated().any():
        raise ValueError("Pooled OLS requires unique country-year observations.")
    return frame, n_dropped


def _coefficient_table(result, degrees_of_freedom: int) -> pd.DataFrame:
    critical = float(stats.t.ppf(0.975, degrees_of_freedom))
    rows = []
    for name in result.params.index:
        coefficient = float(result.params[name])
        std_error = float(result.std_errors[name])
        t_statistic = coefficient / std_error
        p_value = float(2 * stats.t.sf(abs(t_statistic), degrees_of_freedom))
        rows.append(
            {
                "model": "pooled_ols",
                "variable": "intercept" if name == "const" else str(name),
                "coefficient": coefficient,
                "std_error": std_error,
                "t_statistic": t_statistic,
                "p_value": p_value,
                "ci_low": coefficient - critical * std_error,
                "ci_high": coefficient + critical * std_error,
            }
        )
    return pd.DataFrame(rows)
