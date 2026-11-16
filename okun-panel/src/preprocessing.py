"""Build the EU-27 Okun panel from wide World Bank extracts.

The sample is the 27 current EU members, including years before accession.
Raw years 2000-2024 are read so the 2001 unemployment change has a lag.
The exported panel keeps the estimation years 2001-2024 only.
Year 2025 is present in the source files and is left out of this window.
"""

import pandas as pd

from src.load_data import GDP_GROWTH_CODE, UNEMPLOYMENT_CODE

# Fixed country sample. Codes are the current EU-27, not a historical membership panel.
EU27_CODES = (
    "AUT",
    "BEL",
    "BGR",
    "HRV",
    "CYP",
    "CZE",
    "DNK",
    "EST",
    "FIN",
    "FRA",
    "DEU",
    "GRC",
    "HUN",
    "IRL",
    "ITA",
    "LVA",
    "LTU",
    "LUX",
    "MLT",
    "NLD",
    "POL",
    "PRT",
    "ROU",
    "SVK",
    "SVN",
    "ESP",
    "SWE",
)

RAW_YEAR_MIN = 2000
RAW_YEAR_MAX = 2024
ESTIMATION_YEAR_MIN = 2001

PANEL_COLUMNS = (
    "country",
    "country_code",
    "year",
    "unemployment",
    "gdp_growth",
    "delta_unemployment",
)


def build_panel(unemployment: pd.DataFrame, gdp_growth: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Filter, reshape, merge and compute the annual unemployment change.

    The change is unemployment in year t minus unemployment in year t-1 for the
    same country. It is calculated only when that previous year exists. Rows are
    not imputed and incomplete rows are kept.
    """
    unemployment_long = _to_long(unemployment, "unemployment", UNEMPLOYMENT_CODE)
    gdp_long = _to_long(gdp_growth, "gdp_growth", GDP_GROWTH_CODE)
    _require_eu_countries(unemployment_long, "unemployment")
    _require_eu_countries(gdp_long, "gdp growth")
    _require_unique_names(unemployment_long, gdp_long)

    merged = unemployment_long.merge(
        gdp_long,
        on=["country_code", "year"],
        how="outer",
        suffixes=("_unemployment", "_gdp"),
    )
    merged["country"] = merged["country_unemployment"].fillna(merged["country_gdp"])
    merged = merged.drop(columns=["country_unemployment", "country_gdp"])

    lag = unemployment_long[["country_code", "year", "unemployment"]].rename(
        columns={"unemployment": "unemployment_previous", "year": "year"}
    )
    lag["year"] = lag["year"] + 1
    merged = merged.merge(lag, on=["country_code", "year"], how="left")
    merged["delta_unemployment"] = merged["unemployment"] - merged["unemployment_previous"]

    estimation = merged.loc[merged["year"] >= ESTIMATION_YEAR_MIN, list(PANEL_COLUMNS)].copy()
    estimation = estimation.sort_values(["country", "year"]).reset_index(drop=True)

    report = _cleaning_report(unemployment, gdp_growth, merged, estimation)
    return estimation, report


def _to_long(frame: pd.DataFrame, value_name: str, indicator_code: str) -> pd.DataFrame:
    observed = set(frame["Indicator Code"].dropna().unique())
    if observed != {indicator_code}:
        raise ValueError(f"Expected indicator {indicator_code}, found {sorted(observed)}.")

    year_columns = _year_column_map(frame)
    missing_years = [year for year in range(RAW_YEAR_MIN, RAW_YEAR_MAX + 1) if year not in year_columns]
    if missing_years:
        raise ValueError(f"Missing year columns {missing_years} in {indicator_code}.")

    selected = frame.loc[frame["Country Code"].isin(EU27_CODES), ["Country Name", "Country Code"]].copy()
    for year in range(RAW_YEAR_MIN, RAW_YEAR_MAX + 1):
        selected[year] = pd.to_numeric(frame.loc[selected.index, year_columns[year]], errors="coerce")

    long = selected.melt(
        id_vars=["Country Name", "Country Code"],
        value_vars=list(range(RAW_YEAR_MIN, RAW_YEAR_MAX + 1)),
        var_name="year",
        value_name=value_name,
    )
    long = long.rename(columns={"Country Name": "country", "Country Code": "country_code"})
    long["year"] = long["year"].astype(int)
    if long.duplicated(["country_code", "year"]).any():
        raise ValueError(f"Duplicate country-year rows in {indicator_code}.")
    return long


def _require_eu_countries(frame: pd.DataFrame, label: str) -> None:
    found = set(frame["country_code"].unique())
    missing = sorted(set(EU27_CODES) - found)
    if missing:
        raise ValueError(f"{label} is missing EU-27 codes: {missing}.")


def _require_unique_names(unemployment: pd.DataFrame, gdp_growth: pd.DataFrame) -> None:
    names = unemployment[["country_code", "country"]].drop_duplicates().merge(
        gdp_growth[["country_code", "country"]].drop_duplicates(),
        on="country_code",
        suffixes=("_unemployment", "_gdp"),
    )
    mismatched = names.loc[names["country_unemployment"] != names["country_gdp"]]
    if not mismatched.empty:
        raise ValueError("Country names differ between indicators:\n" + mismatched.to_string(index=False))


def _year_column_map(frame: pd.DataFrame) -> dict[int, object]:
    mapping = {}
    for column in frame.columns:
        text = str(column).strip()
        if text.isdigit():
            mapping[int(text)] = column
    return mapping


def _non_missing_country_years(frame: pd.DataFrame, year: int) -> int:
    year_columns = _year_column_map(frame)
    if year not in year_columns:
        return 0
    values = frame.loc[frame["Country Code"].isin(EU27_CODES), year_columns[year]]
    return int(pd.to_numeric(values, errors="coerce").notna().sum())


def _cleaning_report(
    unemployment: pd.DataFrame,
    gdp_growth: pd.DataFrame,
    merged: pd.DataFrame,
    estimation: pd.DataFrame,
) -> dict:
    source_years = _year_column_map(unemployment)
    return {
        "source_entities": int(unemployment["Country Code"].nunique()),
        "source_year_min": min(source_years),
        "source_year_max": max(source_years),
        "entities_removed": int(unemployment["Country Code"].nunique() - len(EU27_CODES)),
        "countries_kept": len(EU27_CODES),
        "construction_rows": int(len(merged)),
        "lag_rows_removed": int((merged["year"] == RAW_YEAR_MIN).sum()),
        "year_2025_unemployment": _non_missing_country_years(unemployment, 2025),
        "year_2025_gdp_growth": _non_missing_country_years(gdp_growth, 2025),
        "estimation_rows": int(len(estimation)),
        "estimation_countries": int(estimation["country_code"].nunique()),
        "estimation_year_min": int(estimation["year"].min()),
        "estimation_year_max": int(estimation["year"].max()),
    }
