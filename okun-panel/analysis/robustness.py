"""Additional samples and one extension of the country-and-year Okun model.

These estimates are extras. They do not replace the baseline sample.
Dropping rows removes them from the regression. It does not recalculate
the unemployment change in the following year.
"""

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats

from models.fixed_effects import fit_two_way_fixed_effects

SUBPERIODS = (
    ("pre_gfc", 2001, 2008),
    ("crisis_and_expansion", 2009, 2019),
    ("pandemic_and_recovery", 2020, 2024),
)


def fit_two_way_excluding_year(panel: pd.DataFrame, year: int) -> tuple[pd.DataFrame, dict]:
    """Re-estimate country and year fixed effects without one calendar year."""
    if "year" not in panel.columns:
        raise ValueError("The panel has no year column.")
    excluded = int((panel["year"] == year).sum())
    if excluded == 0:
        raise ValueError(f"Year {year} is not in the panel.")

    sample = panel.loc[panel["year"] != year].copy()
    coefficients, fit = fit_two_way_fixed_effects(sample)
    fit = dict(fit)
    fit["excluded_year"] = year
    fit["excluded_observations"] = excluded
    return coefficients, fit


def two_way_subperiods(panel: pd.DataFrame) -> pd.DataFrame:
    """Re-estimate country and year effects on three historical windows."""
    rows = [_slope_row(panel, "full_sample", "2001-2024")]
    for sample_id, first_year, last_year in SUBPERIODS:
        sample = panel.loc[panel["year"].between(first_year, last_year)].copy()
        rows.append(_slope_row(sample, sample_id, f"{first_year}-{last_year}"))
    return pd.DataFrame(rows)


def two_way_influence(panel: pd.DataFrame) -> pd.DataFrame:
    """Re-estimate without 2009 and without the Ireland 2015 observation."""
    without_2009 = panel.loc[panel["year"] != 2009].copy()
    without_ireland_2015 = panel.loc[~((panel["country_code"] == "IRL") & (panel["year"] == 2015))].copy()
    if len(without_ireland_2015) == len(panel):
        raise ValueError("Ireland 2015 is not in the panel.")
    rows = [
        _slope_row(panel, "full_sample", "2001-2024"),
        _slope_row(without_2009, "exclude_2009", "2001-2024 without 2009"),
        _slope_row(without_ireland_2015, "exclude_ireland_2015", "2001-2024 without Ireland 2015"),
    ]
    return pd.DataFrame(rows)


def two_way_asymmetry(panel: pd.DataFrame) -> pd.DataFrame:
    """Allow a different slope when real GDP growth is negative.

    The expansion slope is the coefficient on gdp_growth. The contraction
    slope is that coefficient plus the coefficient on negative growth.
    """
    frame = panel[["country_code", "year", "delta_unemployment", "gdp_growth"]].dropna().copy()
    if frame.duplicated(["country_code", "year"]).any():
        raise ValueError("The asymmetry sample has duplicate country-year rows.")
    frame["negative_growth"] = frame["gdp_growth"].where(frame["gdp_growth"] < 0, 0.0)
    indexed = frame.set_index(["country_code", "year"]).sort_index()
    result = PanelOLS(
        indexed["delta_unemployment"],
        indexed[["gdp_growth", "negative_growth"]],
        entity_effects=True,
        time_effects=True,
    ).fit(
        cov_type="clustered",
        cluster_entity=True,
        debiased=True,
        group_debias=True,
    )
    degrees_of_freedom = int(frame["country_code"].nunique()) - 1
    expansion = _inference_row(result, "gdp_growth", "expansion_slope", degrees_of_freedom)
    additional = _inference_row(result, "negative_growth", "additional_contraction_slope", degrees_of_freedom)
    contraction = _sum_row(result, degrees_of_freedom)
    contraction_count = int((frame["gdp_growth"] < 0).sum())
    for row in (expansion, additional, contraction):
        row["nobs"] = int(result.nobs)
        row["contraction_observations"] = contraction_count
        row["expansion_observations"] = int(result.nobs) - contraction_count
    return pd.DataFrame([expansion, additional, contraction])


def _slope_row(sample: pd.DataFrame, sample_id: str, label: str) -> dict:
    coefficients, fit = fit_two_way_fixed_effects(sample)
    if not _is_balanced(sample):
        fit = dict(fit)
        coefficient = float(coefficients.loc[coefficients["variable"] == "gdp_growth", "coefficient"].iloc[0])
        fit["r_squared_within"] = _unbalanced_within_r_squared(sample, coefficient)
    slope = coefficients.loc[coefficients["variable"] == "gdp_growth"].iloc[0]
    return {
        "sample": sample_id,
        "label": label,
        "year_min": int(sample["year"].min()),
        "year_max": int(sample["year"].max()),
        "nobs": int(fit["nobs"]),
        "countries": int(fit["countries"]),
        "coefficient": float(slope["coefficient"]),
        "std_error": float(slope["std_error"]),
        "t_statistic": float(slope["t_statistic"]),
        "p_value": float(slope["p_value"]),
        "ci_low": float(slope["ci_low"]),
        "ci_high": float(slope["ci_high"]),
        "degrees_of_freedom": int(fit["t_degrees_of_freedom"]),
        "r_squared_within": float(fit["r_squared_within"]),
        "r_squared_including_effects": float(fit["r_squared_including_country_and_year_effects"]),
    }


def _is_balanced(sample: pd.DataFrame) -> bool:
    country_years = sample.groupby("country_code")["year"].nunique()
    year_countries = sample.groupby("year")["country_code"].nunique()
    return country_years.nunique() == 1 and year_countries.nunique() == 1


def _unbalanced_within_r_squared(sample: pd.DataFrame, coefficient: float) -> float:
    """Within R-squared when one country-year is missing.

    The closed-form country-and-year demeaning is exact only in a balanced
    panel. Alternating demeaning is used for the single missing Ireland 2015 row.
    """
    outcome = _iterative_demean(sample, "delta_unemployment")
    growth = _iterative_demean(sample, "gdp_growth")
    manual_coefficient = float((growth * outcome).sum() / (growth * growth).sum())
    if abs(manual_coefficient - coefficient) > 1e-8:
        raise ValueError("Unbalanced within transformation does not match the two-way estimate.")
    residual_sum_squares = float(((outcome - coefficient * growth) ** 2).sum())
    total_sum_squares = float((outcome**2).sum())
    return 1.0 - residual_sum_squares / total_sum_squares


def _iterative_demean(sample: pd.DataFrame, column: str) -> pd.Series:
    values = sample[column].astype(float).reset_index(drop=True)
    country = sample["country_code"].reset_index(drop=True)
    year = sample["year"].reset_index(drop=True)
    for _ in range(500):
        previous = values
        values = values - values.groupby(country).transform("mean")
        values = values - values.groupby(year).transform("mean")
        if float((values - previous).abs().max()) < 1e-12:
            return values
    raise RuntimeError(f"Two-way demeaning did not converge for {column}.")


def _inference_row(result, name: str, term: str, degrees_of_freedom: int) -> dict:
    estimate = float(result.params[name])
    std_error = float(result.std_errors[name])
    return _t_row(term, estimate, std_error, degrees_of_freedom)


def _sum_row(result, degrees_of_freedom: int) -> dict:
    estimate = float(result.params["gdp_growth"] + result.params["negative_growth"])
    covariance = result.cov
    variance = (
        covariance.loc["gdp_growth", "gdp_growth"]
        + covariance.loc["negative_growth", "negative_growth"]
        + 2 * covariance.loc["gdp_growth", "negative_growth"]
    )
    return _t_row("contraction_slope", estimate, float(np.sqrt(variance)), degrees_of_freedom)


def _t_row(term: str, estimate: float, std_error: float, degrees_of_freedom: int) -> dict:
    t_statistic = estimate / std_error
    p_value = float(2 * stats.t.sf(abs(t_statistic), degrees_of_freedom))
    critical = float(stats.t.ppf(0.975, degrees_of_freedom))
    return {
        "term": term,
        "coefficient": estimate,
        "std_error": std_error,
        "t_statistic": t_statistic,
        "p_value": p_value,
        "ci_low": estimate - critical * std_error,
        "ci_high": estimate + critical * std_error,
        "degrees_of_freedom": degrees_of_freedom,
    }
