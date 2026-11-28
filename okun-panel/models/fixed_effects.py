"""Fixed-effects models for the difference version of Okun's law.

The regression is

    delta_unemployment_it = alpha_i + beta * gdp_growth_it + error_it

Country effects absorb time-invariant differences between countries. There is
no common intercept. The slope uses only within-country variation.

The covariance options match the pooled OLS baseline: country-clustered
standard errors, with debiased=True and group_debias=True. p-values and 95%
confidence intervals use a t distribution with G - 1 degrees of freedom.
"""

import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats

DEPENDENT = "delta_unemployment"
REGRESSOR = "gdp_growth"
PANEL_KEYS = ("country_code", "year")
MODEL_NAME = "country_fe"
TWO_WAY_MODEL = "two_way_fe"


def fit_country_fixed_effects(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Estimate country fixed effects on the supplied panel.

    Rows with a missing dependent variable or regressor are excluded and counted.
    Duplicate country-year keys are an error.
    """
    frame, n_missing = _estimation_frame(panel)
    result = PanelOLS(
        frame[DEPENDENT],
        frame[[REGRESSOR]],
        entity_effects=True,
    ).fit(
        cov_type="clustered",
        cluster_entity=True,
        debiased=True,
        group_debias=True,
    )

    countries = int(frame.index.get_level_values("country_code").nunique())
    degrees_of_freedom = countries - 1
    coefficients = _coefficient_table(result, degrees_of_freedom, MODEL_NAME)
    n_dropped = n_missing + (len(frame) - int(result.nobs))
    fit = {
        "model": MODEL_NAME,
        "dependent": DEPENDENT,
        "nobs": int(result.nobs),
        "countries": countries,
        "observations_dropped": n_dropped,
        "r_squared_within": float(result.rsquared_within),
        "r_squared_including_country_effects": _r_squared_including_effects(result, frame[DEPENDENT]),
        "covariance": "country-clustered",
        "t_degrees_of_freedom": degrees_of_freedom,
    }
    return coefficients, fit


def fit_two_way_fixed_effects(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Estimate country and year fixed effects on the supplied panel.

    The slope uses deviations of growth from the country mean and from the
    common year mean. The within R-squared is computed on that double-demeaned
    data. linearmodels labels as within an R-squared that removes only the
    country mean, so that figure is not reported.
    """
    frame, n_missing = _estimation_frame(panel)
    result = PanelOLS(
        frame[DEPENDENT],
        frame[[REGRESSOR]],
        entity_effects=True,
        time_effects=True,
    ).fit(
        cov_type="clustered",
        cluster_entity=True,
        debiased=True,
        group_debias=True,
    )

    countries = int(frame.index.get_level_values("country_code").nunique())
    degrees_of_freedom = countries - 1
    coefficient = float(result.params[REGRESSOR])
    coefficients = _coefficient_table(result, degrees_of_freedom, TWO_WAY_MODEL)
    n_dropped = n_missing + (len(frame) - int(result.nobs))
    fit = {
        "model": TWO_WAY_MODEL,
        "dependent": DEPENDENT,
        "nobs": int(result.nobs),
        "countries": countries,
        "observations_dropped": n_dropped,
        "r_squared_within": _two_way_within_r_squared(frame, coefficient),
        "r_squared_including_country_and_year_effects": _r_squared_including_effects(
            result, frame[DEPENDENT]
        ),
        "covariance": "country-clustered",
        "t_degrees_of_freedom": degrees_of_freedom,
    }
    return coefficients, fit


def _estimation_frame(panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    required = [DEPENDENT, REGRESSOR, *PANEL_KEYS]
    missing = [column for column in required if column not in panel.columns]
    if missing:
        raise ValueError(f"Fixed-effects panel is missing columns: {missing}.")

    frame = panel.loc[:, required].copy()
    n_missing = int(frame[[DEPENDENT, REGRESSOR]].isna().any(axis=1).sum())
    frame = frame.dropna(subset=[DEPENDENT, REGRESSOR])
    frame = frame.set_index(list(PANEL_KEYS)).sort_index()
    if frame.index.duplicated().any():
        raise ValueError("Fixed effects require unique country-year observations.")
    return frame, n_missing


def _coefficient_table(result, degrees_of_freedom: int, model_name: str) -> pd.DataFrame:
    critical = float(stats.t.ppf(0.975, degrees_of_freedom))
    rows = []
    for name in result.params.index:
        coefficient = float(result.params[name])
        std_error = float(result.std_errors[name])
        t_statistic = coefficient / std_error
        p_value = float(2 * stats.t.sf(abs(t_statistic), degrees_of_freedom))
        rows.append(
            {
                "model": model_name,
                "variable": str(name),
                "coefficient": coefficient,
                "std_error": std_error,
                "t_statistic": t_statistic,
                "p_value": p_value,
                "ci_low": coefficient - critical * std_error,
                "ci_high": coefficient + critical * std_error,
            }
        )
    return pd.DataFrame(rows)


def _two_way_within_r_squared(frame: pd.DataFrame, coefficient: float) -> float:
    """R-squared after removing country means and year means."""
    outcome = _two_way_demean(frame[DEPENDENT])
    growth = _two_way_demean(frame[REGRESSOR])
    residual_sum_squares = float(((outcome - coefficient * growth) ** 2).sum())
    total_sum_squares = float((outcome**2).sum())
    return 1.0 - residual_sum_squares / total_sum_squares


def _two_way_demean(values: pd.Series) -> pd.Series:
    country_mean = values.groupby(level=0).transform("mean")
    year_mean = values.groupby(level=1).transform("mean")
    return values - country_mean - year_mean + values.mean()


def _r_squared_including_effects(result, dependent: pd.Series) -> float:
    """R-squared of the fitted equation, included effects kept in the fit.

    This is 1 - SSR / SST on the original unemployment change. It is not the
    within R-squared.
    """
    residuals = result.resids.squeeze()
    residual_sum_squares = float((residuals**2).sum())
    centered = dependent - dependent.mean()
    total_sum_squares = float((centered**2).sum())
    return 1.0 - residual_sum_squares / total_sum_squares
