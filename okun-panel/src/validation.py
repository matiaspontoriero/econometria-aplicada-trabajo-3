"""Check the integrity of the processed EU-27 panel."""

import pandas as pd

from src.preprocessing import ESTIMATION_YEAR_MIN, EU27_CODES, PANEL_COLUMNS, RAW_YEAR_MAX


def validate_panel(panel: pd.DataFrame) -> dict:
    """Validate keys, coverage, types and the unemployment-change identity.

    Missing economic values are counted and kept. They are not a reason to
    reject the file. Duplicate keys, countries outside the EU-27 list and
    differences that do not match consecutive observations are errors.
    """
    missing_columns = [column for column in PANEL_COLUMNS if column not in panel.columns]
    if missing_columns:
        raise ValueError(f"Processed panel is missing columns: {missing_columns}.")

    frame = panel.loc[:, list(PANEL_COLUMNS)].copy()
    duplicate_keys = int(frame.duplicated(["country_code", "year"]).sum())
    if duplicate_keys:
        raise ValueError(f"Processed panel has {duplicate_keys} duplicate country-year keys.")

    extra_countries = sorted(set(frame["country_code"]) - set(EU27_CODES))
    if extra_countries:
        raise ValueError(f"Processed panel contains countries outside the EU-27 list: {extra_countries}.")

    outside_window = frame.loc[~frame["year"].between(ESTIMATION_YEAR_MIN, RAW_YEAR_MAX)]
    if not outside_window.empty:
        raise ValueError("Processed panel contains years outside 2001-2024.")

    _require_consistent_changes(frame)

    counts = frame.groupby("country_code")["year"].nunique()
    year_count = RAW_YEAR_MAX - ESTIMATION_YEAR_MIN + 1
    missing_countries = sorted(set(EU27_CODES) - set(frame["country_code"]))
    countries_with_gaps = sorted(counts[counts != year_count].index)
    balanced = not missing_countries and not countries_with_gaps and len(frame) == len(EU27_CODES) * year_count

    missing = {column: int(frame[column].isna().sum()) for column in PANEL_COLUMNS}
    unexpected_unemployment = int((frame["unemployment"].lt(0) | frame["unemployment"].gt(100)).sum())

    return {
        "rows": int(len(frame)),
        "countries": int(frame["country_code"].nunique()),
        "countries_missing": missing_countries,
        "countries_with_gaps": countries_with_gaps,
        "year_min": int(frame["year"].min()) if len(frame) else None,
        "year_max": int(frame["year"].max()) if len(frame) else None,
        "balanced": balanced,
        "missing": missing,
        "unexpected_unemployment": unexpected_unemployment,
        "unemployment_min": frame["unemployment"].min(),
        "unemployment_max": frame["unemployment"].max(),
        "gdp_growth_min": frame["gdp_growth"].min(),
        "gdp_growth_max": frame["gdp_growth"].max(),
        "delta_unemployment_min": frame["delta_unemployment"].min(),
        "delta_unemployment_max": frame["delta_unemployment"].max(),
    }


def _require_consistent_changes(frame: pd.DataFrame) -> None:
    """Check delta against the previous row of the same country when that row is year t-1."""
    ordered = frame.sort_values(["country_code", "year"])
    previous_year = ordered.groupby("country_code")["year"].shift(1)
    previous_unemployment = ordered.groupby("country_code")["unemployment"].shift(1)
    consecutive = previous_year.eq(ordered["year"] - 1)
    comparable = consecutive & ordered["unemployment"].notna() & previous_unemployment.notna() & ordered["delta_unemployment"].notna()
    reconstructed = ordered["unemployment"] - previous_unemployment
    mismatch = comparable & reconstructed.sub(ordered["delta_unemployment"]).abs().gt(1e-9)
    if mismatch.any():
        raise ValueError("delta_unemployment does not match the consecutive within-country difference.")
