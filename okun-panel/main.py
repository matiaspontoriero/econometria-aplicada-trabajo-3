"""Build the cleaned EU-27 panel and write data/processed/panel.csv."""

from pathlib import Path

import pandas as pd

from src.load_data import load_gdp_growth, load_unemployment, read_wdi_last_updated
from src.preprocessing import build_panel
from src.validation import validate_panel

PROJECT_ROOT = Path(__file__).resolve().parent
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "panel.csv"


def main() -> None:
    unemployment, unemployment_path = load_unemployment()
    gdp_growth, gdp_growth_path = load_gdp_growth()
    panel, cleaning = build_panel(unemployment, gdp_growth)
    validation = validate_panel(panel)

    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False)

    _print_report(unemployment_path, gdp_growth_path, cleaning, validation, panel)


def _print_report(
    unemployment_path: Path,
    gdp_growth_path: Path,
    cleaning: dict,
    validation: dict,
    panel: pd.DataFrame,
) -> None:
    print(f"Unemployment file: {unemployment_path.name}")
    print(f"  last updated: {read_wdi_last_updated(unemployment_path)}")
    print(f"GDP growth file: {gdp_growth_path.name}")
    print(f"  last updated: {read_wdi_last_updated(gdp_growth_path)}")
    print(
        "Source window: "
        f"{cleaning['source_entities']} entities, "
        f"{cleaning['source_year_min']}-{cleaning['source_year_max']}"
    )
    print(f"Entities removed outside the EU-27 list: {cleaning['entities_removed']}")
    print(
        "Construction rows for 2000-2024: "
        f"{cleaning['construction_rows']}; "
        f"lag year 2000 removed: {cleaning['lag_rows_removed']}"
    )
    print(
        "Year 2025 left out of the agreed window, non-missing EU-27 values: "
        f"unemployment {cleaning['year_2025_unemployment']}, "
        f"gdp growth {cleaning['year_2025_gdp_growth']}"
    )
    print(
        "Estimation panel: "
        f"{validation['rows']} rows, "
        f"{validation['countries']} countries, "
        f"{validation['year_min']}-{validation['year_max']}, "
        f"balanced={validation['balanced']}"
    )
    print(f"Missing values: {validation['missing']}")
    print(f"Unemployment outside [0, 100]: {validation['unexpected_unemployment']}")
    print(f"Wrote {PANEL_PATH}")
    print(panel[["unemployment", "gdp_growth", "delta_unemployment"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
