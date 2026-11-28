"""Random effects for the difference version of Okun's law.

The regression is

    delta_unemployment_it = beta_0 + beta_1 gdp_growth_it + a_i + error_it

a_i is a country-specific random intercept. linearmodels estimates its variance
with the Swamy-Arora components and replaces a negative estimate with zero.
When that variance is zero, the random-effects slope equals pooled OLS.

Covariance options match the other baseline models: country-clustered standard
errors, with debiased=True and group_debias=True. p-values and 95% confidence
intervals use a t distribution with G - 1 degrees of freedom.
"""

import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import RandomEffects
from scipy import stats

DEPENDENT = "delta_unemployment"
REGRESSOR = "gdp_growth"
PANEL_KEYS = ("country_code", "year")
MODEL_NAME = "random_effects"


def fit_random_effects(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Estimate random effects on the supplied panel.

    Rows with a missing dependent variable or regressor are excluded and counted.
    Duplicate country-year keys are an error.
    """
    frame, n_missing = _estimation_frame(panel)
    exog = sm.add_constant(frame[[REGRESSOR]], has_constant="add")
    result = RandomEffects(frame[DEPENDENT], exog).fit(
        cov_type="clustered",
        cluster_entity=True,
        debiased=True,
        group_debias=True,
    )

    countries = int(frame.index.get_level_values("country_code").nunique())
    degrees_of_freedom = countries - 1
    coefficients = _coefficient_table(result, degrees_of_freedom)
    decomposition = result.variance_decomposition
    theta = result.theta.squeeze()
    n_dropped = n_missing + (len(frame) - int(result.nobs))
    fit = {
        "model": MODEL_NAME,
        "dependent": DEPENDENT,
        "nobs": int(result.nobs),
        "countries": countries,
        "observations_dropped": n_dropped,
        "r_squared_overall": float(result.rsquared_overall),
        "effect_variance": float(decomposition.loc["Effects"]),
        "idiosyncratic_variance": float(decomposition.loc["Residual"]),
        "effect_variance_share": float(decomposition.loc["Percent due to Effects"]),
        "theta_min": float(theta.min()),
        "theta_max": float(theta.max()),
        "covariance": "country-clustered",
        "t_degrees_of_freedom": degrees_of_freedom,
    }
    return coefficients, fit


def _estimation_frame(panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    required = [DEPENDENT, REGRESSOR, *PANEL_KEYS]
    missing = [column for column in required if column not in panel.columns]
    if missing:
        raise ValueError(f"Random-effects panel is missing columns: {missing}.")

    frame = panel.loc[:, required].copy()
    n_missing = int(frame[[DEPENDENT, REGRESSOR]].isna().any(axis=1).sum())
    frame = frame.dropna(subset=[DEPENDENT, REGRESSOR])
    frame = frame.set_index(list(PANEL_KEYS)).sort_index()
    if frame.index.duplicated().any():
        raise ValueError("Random effects require unique country-year observations.")
    return frame, n_missing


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
                "model": MODEL_NAME,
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
