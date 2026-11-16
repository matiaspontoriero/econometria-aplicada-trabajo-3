"""Read World Bank World Development Indicators bulk CSV files."""

import csv
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

UNEMPLOYMENT_CODE = "SL.UEM.TOTL.ZS"
GDP_GROWTH_CODE = "NY.GDP.MKTP.KD.ZG"


def read_wdi_csv(path: Path) -> pd.DataFrame:
    """Read one WDI bulk CSV.

    These files open with metadata rows and a blank line after each of them.
    The header row is detected from its first field rather than a fixed skip.
    A trailing comma on each line creates an empty extra column, which is dropped.
    """
    skip = _metadata_row_count(path)
    frame = pd.read_csv(path, skiprows=skip, encoding="utf-8-sig")
    kept = [
        column
        for column in frame.columns
        if str(column).strip() and not str(column).startswith("Unnamed")
    ]
    frame = frame.loc[:, kept].dropna(how="all")
    return frame


def read_wdi_last_updated(path: Path) -> str | None:
    """Return the WDI 'Last Updated Date' stored in the file preamble."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line in handle:
            if "Last Updated Date" not in line:
                continue
            row = next(csv.reader([line]))
            if len(row) >= 2:
                return row[1]
    return None


def load_unemployment(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, Path]:
    """Load the unemployment indicator from data/raw/unemployment."""
    return _load_indicator(raw_dir / "unemployment", UNEMPLOYMENT_CODE)


def load_gdp_growth(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, Path]:
    """Load the real GDP growth indicator from data/raw/gdp_growth."""
    return _load_indicator(raw_dir / "gdp_growth", GDP_GROWTH_CODE)


def _load_indicator(directory: Path, indicator_code: str) -> tuple[pd.DataFrame, Path]:
    path = _find_indicator_file(directory, indicator_code)
    frame = read_wdi_csv(path)
    observed = set(frame["Indicator Code"].dropna().unique())
    if observed != {indicator_code}:
        raise ValueError(f"{path.name} contains {sorted(observed)}, expected {indicator_code}.")
    return frame, path


def _find_indicator_file(directory: Path, indicator_code: str) -> Path:
    matches = sorted(directory.glob(f"API_{indicator_code}*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one API_{indicator_code}*.csv file in {directory}, found {len(matches)}."
        )
    return matches[0]


def _metadata_row_count(path: Path) -> int:
    with path.open(encoding="utf-8-sig") as handle:
        for index, line in enumerate(handle):
            first_field = line.split(",", 1)[0].strip().strip('"')
            if first_field == "Country Name":
                return index
    raise ValueError(f"No World Bank header row found in {path}.")
