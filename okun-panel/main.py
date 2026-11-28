"""Build the EU-27 panel, describe it and estimate the baseline panel models."""

from pathlib import Path

import pandas as pd

from analysis.descriptive import annual_cross_country_means, sample_coverage, summary_statistics
from analysis.diagnostics import diagnose_two_way
from analysis.robustness import (
    fit_two_way_excluding_year,
    two_way_asymmetry,
    two_way_influence,
    two_way_subperiods,
)
from analysis.visualizations import save_annual_means_figure, save_okun_scatter
from models.fixed_effects import fit_country_fixed_effects, fit_two_way_fixed_effects
from models.pooled_ols import fit_pooled_ols
from models.random_effects import fit_random_effects
from src.load_data import load_gdp_growth, load_unemployment, read_wdi_last_updated
from src.preprocessing import build_panel
from src.validation import validate_panel

PROJECT_ROOT = Path(__file__).resolve().parent
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "panel.csv"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def main() -> None:
    unemployment, unemployment_path = load_unemployment()
    gdp_growth, gdp_growth_path = load_gdp_growth()
    panel, cleaning = build_panel(unemployment, gdp_growth)
    validation = validate_panel(panel)

    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False)

    coverage = sample_coverage(panel)
    summary = summary_statistics(panel)
    annual = annual_cross_country_means(panel)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = TABLES_DIR / "descriptive_statistics.csv"
    coverage_path = TABLES_DIR / "sample_coverage.csv"
    annual_path = TABLES_DIR / "annual_means.csv"
    summary.to_csv(summary_path, index=False)
    pd.DataFrame([coverage]).to_csv(coverage_path, index=False)
    annual.to_csv(annual_path, index=False)
    scatter_paths = save_okun_scatter(panel, FIGURES_DIR)
    annual_paths = save_annual_means_figure(annual, FIGURES_DIR)

    coefficients, fit = fit_pooled_ols(panel)
    coefficients_path = TABLES_DIR / "pooled_ols_coefficients.csv"
    fit_path = TABLES_DIR / "pooled_ols_fit.csv"
    coefficients.to_csv(coefficients_path, index=False)
    pd.DataFrame([fit]).to_csv(fit_path, index=False)

    fe_coefficients, fe_fit = fit_country_fixed_effects(panel)
    fe_coefficients_path = TABLES_DIR / "country_fe_coefficients.csv"
    fe_fit_path = TABLES_DIR / "country_fe_fit.csv"
    fe_coefficients.to_csv(fe_coefficients_path, index=False)
    pd.DataFrame([fe_fit]).to_csv(fe_fit_path, index=False)

    re_coefficients, re_fit = fit_random_effects(panel)
    re_coefficients_path = TABLES_DIR / "random_effects_coefficients.csv"
    re_fit_path = TABLES_DIR / "random_effects_fit.csv"
    re_coefficients.to_csv(re_coefficients_path, index=False)
    pd.DataFrame([re_fit]).to_csv(re_fit_path, index=False)

    tw_coefficients, tw_fit = fit_two_way_fixed_effects(panel)
    tw_coefficients_path = TABLES_DIR / "two_way_fe_coefficients.csv"
    tw_fit_path = TABLES_DIR / "two_way_fe_fit.csv"
    tw_coefficients.to_csv(tw_coefficients_path, index=False)
    pd.DataFrame([tw_fit]).to_csv(tw_fit_path, index=False)

    diagnostics = diagnose_two_way(panel)
    diagnostics_path = TABLES_DIR / "two_way_diagnostics.csv"
    diagnostics.to_csv(diagnostics_path, index=False)

    excluded_coefficients, excluded_fit = fit_two_way_excluding_year(panel, 2020)
    excluded_dir = PROJECT_ROOT / "outputs" / "exclude_2020"
    excluded_dir.mkdir(parents=True, exist_ok=True)
    excluded_coefficients_path = excluded_dir / "two_way_fe_coefficients.csv"
    excluded_fit_path = excluded_dir / "two_way_fe_fit.csv"
    excluded_coefficients.to_csv(excluded_coefficients_path, index=False)
    pd.DataFrame([excluded_fit]).to_csv(excluded_fit_path, index=False)

    subperiods = two_way_subperiods(panel)
    subperiods_dir = PROJECT_ROOT / "outputs" / "subperiods"
    subperiods_dir.mkdir(parents=True, exist_ok=True)
    subperiods_path = subperiods_dir / "two_way_fe.csv"
    subperiods.to_csv(subperiods_path, index=False)

    influence = two_way_influence(panel)
    influence_dir = PROJECT_ROOT / "outputs" / "influence"
    influence_dir.mkdir(parents=True, exist_ok=True)
    influence_path = influence_dir / "two_way_fe.csv"
    influence.to_csv(influence_path, index=False)

    asymmetry = two_way_asymmetry(panel)
    asymmetry_dir = PROJECT_ROOT / "outputs" / "asymmetry"
    asymmetry_dir.mkdir(parents=True, exist_ok=True)
    asymmetry_path = asymmetry_dir / "two_way_fe.csv"
    asymmetry.to_csv(asymmetry_path, index=False)

    _print_report(
        unemployment_path,
        gdp_growth_path,
        cleaning,
        validation,
        coverage,
        summary,
        summary_path,
        coverage_path,
        annual_path,
        scatter_paths + annual_paths,
        coefficients,
        fit,
        coefficients_path,
        fit_path,
        fe_coefficients,
        fe_fit,
        fe_coefficients_path,
        fe_fit_path,
        re_coefficients,
        re_fit,
        re_coefficients_path,
        re_fit_path,
        tw_coefficients,
        tw_fit,
        tw_coefficients_path,
        tw_fit_path,
        diagnostics,
        diagnostics_path,
    )
    _print_excluded_year(
        excluded_coefficients,
        excluded_fit,
        excluded_coefficients_path,
        excluded_fit_path,
    )
    _print_slope_comparison("Subperiods", subperiods, subperiods_path)
    _print_slope_comparison("Influence", influence, influence_path)
    print("Asymmetric two-way fixed effects, negative growth interacted with the slope")
    print(_format_coefficients(asymmetry).to_string(index=False))
    print(
        f"Contraction observations: {int(asymmetry['contraction_observations'].iloc[0])}, "
        f"expansion observations: {int(asymmetry['expansion_observations'].iloc[0])}"
    )
    print(f"Wrote {asymmetry_path}")


def _print_report(
    unemployment_path: Path,
    gdp_growth_path: Path,
    cleaning: dict,
    validation: dict,
    coverage: dict,
    summary: pd.DataFrame,
    summary_path: Path,
    coverage_path: Path,
    annual_path: Path,
    figure_paths: tuple[Path, ...],
    coefficients: pd.DataFrame,
    fit: dict,
    coefficients_path: Path,
    fit_path: Path,
    fe_coefficients: pd.DataFrame,
    fe_fit: dict,
    fe_coefficients_path: Path,
    fe_fit_path: Path,
    re_coefficients: pd.DataFrame,
    re_fit: dict,
    re_coefficients_path: Path,
    re_fit_path: Path,
    tw_coefficients: pd.DataFrame,
    tw_fit: dict,
    tw_coefficients_path: Path,
    tw_fit_path: Path,
    diagnostics: pd.DataFrame,
    diagnostics_path: Path,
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
    print(
        "Sample: "
        f"{coverage['countries']} countries, "
        f"{coverage['year_min']}-{coverage['year_max']}, "
        f"{coverage['observations']} observations, "
        f"balanced={coverage['balanced']}"
    )
    print(
        "Pearson correlation, unemployment change and GDP growth: "
        f"{coverage['pearson_delta_unemployment_gdp_growth']:.3f}"
    )
    print(summary.round(3).to_string(index=False))
    print(f"Wrote {summary_path}")
    print(f"Wrote {coverage_path}")
    print(f"Wrote {annual_path}")
    for path in figure_paths:
        print(f"Wrote {path}")
    print(
        "Pooled OLS with country-clustered standard errors; "
        f"t distribution with {fit['t_degrees_of_freedom']} degrees of freedom"
    )
    print(
        f"Observations: {fit['nobs']}, countries: {fit['countries']}, "
        f"dropped: {fit['observations_dropped']}, "
        f"overall R-squared: {fit['r_squared']:.4f}"
    )
    print(_format_coefficients(coefficients).to_string(index=False))
    print(f"Wrote {coefficients_path}")
    print(f"Wrote {fit_path}")
    print(
        "Country fixed effects with country-clustered standard errors; "
        f"t distribution with {fe_fit['t_degrees_of_freedom']} degrees of freedom"
    )
    print(
        f"Observations: {fe_fit['nobs']}, countries: {fe_fit['countries']}, "
        f"dropped: {fe_fit['observations_dropped']}, "
        f"within R-squared: {fe_fit['r_squared_within']:.4f}, "
        f"R-squared including country effects: {fe_fit['r_squared_including_country_effects']:.4f}"
    )
    print(_format_coefficients(fe_coefficients).to_string(index=False))
    print(f"Wrote {fe_coefficients_path}")
    print(f"Wrote {fe_fit_path}")
    print(
        "Random effects with country-clustered standard errors; "
        f"t distribution with {re_fit['t_degrees_of_freedom']} degrees of freedom"
    )
    print(
        f"Observations: {re_fit['nobs']}, countries: {re_fit['countries']}, "
        f"dropped: {re_fit['observations_dropped']}, "
        f"overall R-squared: {re_fit['r_squared_overall']:.4f}, "
        f"effect variance: {re_fit['effect_variance']:.4f}, "
        f"theta range: [{re_fit['theta_min']:.4f}, {re_fit['theta_max']:.4f}]"
    )
    print(_format_coefficients(re_coefficients).to_string(index=False))
    print(f"Wrote {re_coefficients_path}")
    print(f"Wrote {re_fit_path}")
    print(
        "Two-way fixed effects with country-clustered standard errors; "
        f"t distribution with {tw_fit['t_degrees_of_freedom']} degrees of freedom"
    )
    print(
        f"Observations: {tw_fit['nobs']}, countries: {tw_fit['countries']}, "
        f"dropped: {tw_fit['observations_dropped']}, "
        f"within R-squared: {tw_fit['r_squared_within']:.4f}, "
        "R-squared including country and year effects: "
        f"{tw_fit['r_squared_including_country_and_year_effects']:.4f}"
    )
    print(_format_coefficients(tw_coefficients).to_string(index=False))
    print(f"Wrote {tw_coefficients_path}")
    print(f"Wrote {tw_fit_path}")
    print("Two-way diagnostics, country-clustered standard errors, t(G-1)")
    print(_format_diagnostics(diagnostics).to_string(index=False))
    print(f"Wrote {diagnostics_path}")


def _print_excluded_year(
    coefficients: pd.DataFrame,
    fit: dict,
    coefficients_path: Path,
    fit_path: Path,
) -> None:
    print(
        f"Two-way fixed effects excluding {fit['excluded_year']}; "
        f"{fit['excluded_observations']} observations removed, "
        f"{fit['nobs']} retained"
    )
    print(
        f"Within R-squared: {fit['r_squared_within']:.4f}, "
        "R-squared including country and year effects: "
        f"{fit['r_squared_including_country_and_year_effects']:.4f}"
    )
    print(_format_coefficients(coefficients).to_string(index=False))
    print(f"Wrote {coefficients_path}")
    print(f"Wrote {fit_path}")


def _print_slope_comparison(title: str, comparison: pd.DataFrame, path: Path) -> None:
    display = comparison.copy()
    display["p_value"] = display["p_value"].map(lambda value: f"{value:.3e}")
    for column in ("coefficient", "std_error", "t_statistic", "ci_low", "ci_high", "r_squared_within"):
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    print(title)
    print(display[["sample", "nobs", "coefficient", "std_error", "t_statistic", "p_value", "ci_low", "ci_high", "r_squared_within"]].to_string(index=False))
    print(f"Wrote {path}")


def _format_diagnostics(diagnostics: pd.DataFrame) -> pd.DataFrame:
    display = diagnostics.copy()
    display["p_value"] = display["p_value"].map(lambda value: f"{value:.3e}")
    for column in ("estimate", "std_error", "t_statistic", "ci_low", "ci_high"):
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    return display


def _format_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    display = coefficients.copy()
    display["p_value"] = display["p_value"].map(lambda value: f"{value:.3e}")
    for column in ("coefficient", "std_error", "t_statistic", "ci_low", "ci_high"):
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    return display


if __name__ == "__main__":
    main()
