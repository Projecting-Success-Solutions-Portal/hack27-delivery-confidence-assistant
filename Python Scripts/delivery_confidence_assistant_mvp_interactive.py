#!/usr/bin/env python
# coding: utf-8

# # Delivery Confidence Assistant MVP
# 
# An explainable decision-support workflow for planners, project managers, work-centre leads, and senior leaders.
# 
# **Product goal:** understand what has happened, see what is likely to slip next, and act before committed work is missed.
# 
# This notebook predicts future forecast movement from repeated accounting-period snapshots. It is not a late-vs-baseline model and it is not a committed-date-only model.
# 
# ## Product Logic
# 
# Delivery outcome risk = task risk signals + programme planning behaviour + work-centre delivery behaviour.
# 

# ## Targets, Split, And Leakage Controls
# 
# - Primary classification target: `slips_further_than_snapshot_forecast`.
# - Secondary regression target: `future_slip_size_days`.
# - Snapshot forecast fields: `Forecast Finish Date` and `Forecast Finish AP Code`.
# - Temporal split: train `2030-P01` to `2030-P06`, validation `2030-P07` to `2030-P09`, test `2030-P10` to `2030-P12`.
# - Leakage controls: score open non-deleted task snapshots, exclude `Activity ID` from X, use only current/prior features, keep live forecast fields descriptive-only for the primary model, and never use random splitting.
# 

# ## Notebook Setup
# 
# 
# 

# In[ ]:


"""
Delivery Confidence Assistant MVP

Product goal:
    Understand what has happened, see what is likely to slip next,
    and act before committed work is missed.

This script builds an explainable rolling-snapshot analytics and modelling
pipeline for synthetic delivery activity and work-centre capacity data.

Primary modelling problem:
    For each open task at snapshot period t, predict whether the forecast
    finish date held at t will move later in a future snapshot.

Important field choice:
    The primary forecast field is the snapshot-held `Forecast Finish Date`
    and `Forecast Finish AP Code`.

    `Forecast Finish Date Live Date` and `Forecast Finish Date Live AP Code`
    are deliberately excluded from the primary target and supervised model
    feature set because they represent current/live state rather than the
    forecast held at the historical snapshot.
"""

from __future__ import annotations

# Standard-library modules used for lightweight parsing, file handling, and warnings control.
import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# Core tabular/numeric stack used throughout cleaning, feature engineering, and outputs.
import numpy as np
import pandas as pd

# Scikit-learn components used by the supervised models, preprocessing, tuning, and diagnostics.
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


warnings.filterwarnings("ignore", category=UserWarning)


# ## Config
# 
# Central configuration for file paths, target field choice, temporal split, thresholds, and clustering options. The key modelling choice is retained here: `Forecast Finish Date` is the snapshot-held forecast used for the target.
# 

# In[ ]:


@dataclass(frozen=True)
class Config:
    """Central configuration for the Delivery Confidence Assistant MVP."""

    # Input activity snapshots; read by `read_inputs()` and carried through scoring outputs.
    activity_path: Path = Path("activity_data_synthetic_generic_P01_P12_full.csv")
    # Input work-centre capacity snapshots; joined to activities in feature engineering.
    capacity_path: Path = Path("capacity_data_synthetic_generic_P01_P12_full.csv")
    # Optional workbook used to enrich the generated data dictionary output.
    data_dictionary_path: Path = Path("delivery_analytics_data_dictionary_generic.xlsx")
    # All CSV exports, action packs, visuals, and notification logs are written here.
    output_dir: Path = Path("powerbi_outputs")

    # Shared business keys used for sorting, joins, grouping, and Power BI relationships.
    snapshot_ap_col: str = "Snapshot AP"
    activity_id_col: str = "Activity ID"
    programme_col: str = "P6 Level 2 Org"
    workcentre_col: str = "Work Centre Code"
    cost_centre_col: str = "Delivering Cost Centre"
    dbu_col: str = "Delivering DBU"

    # Snapshot-held forecast/baseline fields used to create non-leaky targets and timing features.
    snapshot_forecast_date_col: str = "Forecast Finish Date"
    snapshot_forecast_ap_col: str = "Forecast Finish AP Code"
    baseline_finish_date_col: str = "Baseline Finish Date"
    baseline_finish_ap_col: str = "Baseline Finish AP Code"

    # Live/current-state fields are kept descriptive only so they do not leak future knowledge into training.
    descriptive_live_forecast_date_col: str = "Forecast Finish Date Live Date"
    descriptive_live_forecast_ap_col: str = "Forecast Finish Date Live AP Code"
    descriptive_live_actual_finish_col: str = "Actual Finish Date Live Date"

    # Supervised targets used by classifier and regressor training/evaluation.
    target_class_col: str = "slips_further_than_snapshot_forecast"
    target_reg_col: str = "future_slip_size_days"

    # Time-based split boundaries; these prevent random-split leakage across snapshots.
    train_start_ap: str = "2030-P01"
    train_end_ap: str = "2030-P06"
    val_start_ap: str = "2030-P07"
    val_end_ap: str = "2030-P09"
    test_start_ap: str = "2030-P10"
    test_end_ap: str = "2030-P12"

    # Business thresholds used by feature engineering, risk banding, and recommendation rules.
    rolling_window_periods: int = 3
    high_risk_threshold: float = 0.70
    medium_risk_threshold: float = 0.40
    expected_slip_escalation_days: float = 14.0
    low_float_days: float = 5.0
    overload_utilisation_threshold: float = 1.00
    severe_overload_utilisation_threshold: float = 1.15
    remaining_effort_pressure_threshold: float = 8.0

    # Model-selection/reporting controls used by tuning, ranking diagnostics, and clustering.
    top_n_tasks: tuple[int, ...] = (20, 50)
    top_percentiles: tuple[float, ...] = (0.10, 0.20)
    clustering_k_values: tuple[int, ...] = (2, 3, 4, 5)
    include_random_forest_classifier_challenger: bool = True
    random_state: int = 42


# Single default config used by notebook cells unless the interactive panel overrides values.
CONFIG = Config()

# Synthetic relationship keys used in exported Power BI tables.
PROGRAMME_SNAPSHOT_KEY_COL = "ProgrammeSnapshotKey"
WORKCENTRE_SNAPSHOT_KEY_COL = "WorkCentreSnapshotKey"


# ## Generic helpers
# 
# Reusable utilities for AP sorting, date coercion, safe ratios, and small formatting helpers. These keep the later business logic readable.
# 

# In[ ]:


def parse_ap_code(ap_code: Any) -> float:
    """
    Parse accounting-period codes such as `2030-P07` into sortable indices.

    Returns a numeric index `year * 100 + period`, which preserves ordering
    across years and periods. Invalid values return NaN.
    """

    if pd.isna(ap_code):
        return np.nan
    match = re.match(r"^\s*(\d{4})-P(\d{1,2})\s*$", str(ap_code))
    if not match:
        return np.nan
    year = int(match.group(1))
    period = int(match.group(2))
    return float(year * 100 + period)


def ap_code_to_period_start(ap_code: Any) -> pd.Timestamp:
    """
    Convert AP code to an approximate period start date.

    The synthetic data uses monthly P01-P12 style periods, so P01 is mapped to
    1 January, P02 to 1 February, and so on. This is used only for time-to-
    forecast features known at the snapshot.
    """

    if pd.isna(ap_code):
        return pd.NaT
    match = re.match(r"^\s*(\d{4})-P(\d{1,2})\s*$", str(ap_code))
    if not match:
        return pd.NaT
    year = int(match.group(1))
    period = int(match.group(2))
    if period < 1 or period > 12:
        return pd.NaT
    return pd.Timestamp(year=year, month=period, day=1)


def make_powerbi_relationship_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Create a stable single-column key for Power BI relationships."""

    key_parts = frame[columns].copy()
    for column in columns:
        key_parts[column] = key_parts[column].map(lambda value: "<blank>" if pd.isna(value) else str(value).strip())
    return key_parts.agg(" | ".join, axis=1)


def add_powerbi_relationship_keys(
    task_snapshot_scored: pd.DataFrame,
    programme_features: pd.DataFrame,
    workcentre_features: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Materialise composite relationship keys Power BI can use directly."""

    task_snapshot_scored = task_snapshot_scored.copy()
    programme_features = programme_features.copy()
    workcentre_features = workcentre_features.copy()

    programme_key_cols = [config.snapshot_ap_col, config.programme_col]
    workcentre_key_cols = [config.snapshot_ap_col, config.dbu_col, config.cost_centre_col, config.workcentre_col]

    task_snapshot_scored[PROGRAMME_SNAPSHOT_KEY_COL] = make_powerbi_relationship_key(
        task_snapshot_scored,
        programme_key_cols,
    )
    programme_features[PROGRAMME_SNAPSHOT_KEY_COL] = make_powerbi_relationship_key(
        programme_features,
        programme_key_cols,
    )
    task_snapshot_scored[WORKCENTRE_SNAPSHOT_KEY_COL] = make_powerbi_relationship_key(
        task_snapshot_scored,
        workcentre_key_cols,
    )
    workcentre_features[WORKCENTRE_SNAPSHOT_KEY_COL] = make_powerbi_relationship_key(
        workcentre_features,
        workcentre_key_cols,
    )

    return task_snapshot_scored, programme_features, workcentre_features


def ap_between(series: pd.Series, start_ap: str, end_ap: str) -> pd.Series:
    """Return a boolean mask for AP codes between start and end inclusive."""

    idx = series.map(parse_ap_code)
    return idx.between(parse_ap_code(start_ap), parse_ap_code(end_ap), inclusive="both")


def coerce_date_columns(df: pd.DataFrame, date_cols: Iterable[str]) -> pd.DataFrame:
    """Coerce the supplied date columns to pandas datetimes where present."""

    out = df.copy()
    for col in date_cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def coerce_numeric_columns(df: pd.DataFrame, numeric_cols: Iterable[str]) -> pd.DataFrame:
    """Coerce the supplied numeric columns to numeric dtype where present."""

    out = df.copy()
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def safe_divide(numerator: Any, denominator: Any, default: float = 0.0) -> Any:
    """Vectorised safe division with a default where denominator is zero/null."""

    numerator = pd.Series(numerator) if not isinstance(numerator, pd.Series) else numerator
    denominator = pd.Series(denominator) if not isinstance(denominator, pd.Series) else denominator
    result = numerator / denominator.replace({0: np.nan})
    return result.replace([np.inf, -np.inf], np.nan).fillna(default)


def first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    """Return the first candidate column present in the dataframe."""

    for col in candidates:
        if col in df.columns:
            return col
    return None


def make_one_hot_encoder() -> OneHotEncoder:
    """Create an sklearn OneHotEncoder compatible with old and new versions."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def print_section(title: str) -> None:
    """Print a readable console section header."""

    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


# ---------------------------------------------------------------------------
# Data understanding
# ---------------------------------------------------------------------------


# ## Data understanding
# 
# Initial inspection of row counts, columns, nulls, snapshot coverage, repeated activity snapshots, deleted rows, and activity-to-capacity join feasibility.
# 

# In[ ]:


def read_inputs(config: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Read activity, capacity, and data dictionary inputs."""

    # Raw snapshot tables are kept separate here; downstream functions clean and join them explicitly.
    activity = pd.read_csv(config.activity_path)
    capacity = pd.read_csv(config.capacity_path)

    # Dictionary sheets are optional; if present, they feed the generated documentation output.
    dictionary_sheets: dict[str, pd.DataFrame] = {}
    if config.data_dictionary_path.exists():
        # The workbook has title/description rows above the actual tabular
        # headers, so load raw cells and let `summarise_data_dictionary`
        # locate each sheet's header row explicitly.
        dictionary_sheets = pd.read_excel(config.data_dictionary_path, sheet_name=None, header=None)

    return activity, capacity, dictionary_sheets


def inspect_dataframe(df: pd.DataFrame, name: str, snapshot_col: str) -> None:
    """Print core data-understanding information for a dataframe."""

    print_section(f"Data understanding: {name}")
    print(f"Rows: {len(df):,}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print("\nDtypes:")
    print(df.dtypes.astype(str).to_string())

    null_summary = (
        df.isna()
        .sum()
        .rename("null_count")
        .to_frame()
        .assign(null_pct=lambda x: x["null_count"] / max(len(df), 1))
        .sort_values(["null_count", "null_pct"], ascending=False)
    )
    print("\nNull summary:")
    print(null_summary.to_string())

    if snapshot_col in df.columns:
        print(f"\nUnique {snapshot_col} values:")
        print(sorted(df[snapshot_col].dropna().unique(), key=parse_ap_code))

    print("\nSample rows:")
    print(df.head(5).to_string(index=False))


def inspect_repeated_snapshots(activity: pd.DataFrame, config: Config) -> None:
    """Print repeated snapshot and open/deleted summaries."""

    print_section("Repeated snapshots, open rows, and deleted rows")
    counts = activity.groupby(config.activity_id_col)[config.snapshot_ap_col].nunique()
    print("Repeated snapshots per Activity ID:")
    print(counts.describe().to_string())
    print("\nTop repeated Activity IDs:")
    print(counts.sort_values(ascending=False).head(10).to_string())

    tmp = activity.copy()
    tmp["is_open_snapshot"] = identify_open_tasks(tmp, config)
    tmp["is_deleted"] = tmp.get("Deleted", 0).fillna(0).astype(float).eq(1)

    open_summary = (
        tmp.groupby(config.snapshot_ap_col)
        .agg(
            rows=(config.activity_id_col, "size"),
            open_rows=("is_open_snapshot", "sum"),
            closed_rows=("is_open_snapshot", lambda s: (~s).sum()),
            deleted_rows=("is_deleted", "sum"),
        )
        .reset_index()
        .sort_values(config.snapshot_ap_col, key=lambda s: s.map(parse_ap_code))
    )
    print("\nOpen vs closed and deleted rows by snapshot:")
    print(open_summary.to_string(index=False))


def inspect_join_feasibility(activity: pd.DataFrame, capacity: pd.DataFrame, config: Config) -> None:
    """Check activity-to-capacity join feasibility on the required keys."""

    print_section("Join feasibility: activity to capacity")
    join_keys = [
        config.snapshot_ap_col,
        config.dbu_col,
        config.cost_centre_col,
        config.workcentre_col,
    ]
    missing = [col for col in join_keys if col not in activity.columns or col not in capacity.columns]
    if missing:
        print(f"Cannot check join feasibility; missing keys: {missing}")
        return

    activity_keys = activity[join_keys].drop_duplicates()
    capacity_keys = capacity[join_keys].drop_duplicates()
    joined = activity_keys.merge(capacity_keys.assign(_capacity_key=1), on=join_keys, how="left")
    match_rate = joined["_capacity_key"].notna().mean()
    print(f"Distinct activity join keys: {len(activity_keys):,}")
    print(f"Distinct capacity join keys: {len(capacity_keys):,}")
    print(f"Activity key match rate: {match_rate:.1%}")
    print("\nUnmatched activity keys sample:")
    print(joined[joined["_capacity_key"].isna()].head(10).to_string(index=False))


def build_data_quality_checks(activity: pd.DataFrame, capacity: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Build high-level data sense checks adapted from the later exploratory notebook.

    These checks are descriptive only. They are not model features, but they help
    a reviewer understand whether status flags, dates, workload, and capacity
    values look plausible before trusting model outputs.
    """

    checks: list[dict[str, Any]] = []
    status_cols = [
        "Achieved On Time",
        "Forecast On Time",
        "At Risk",
        "Miss - Delivered",
        "Miss - Outstanding",
        "Deleted",
    ]
    present_status_cols = [col for col in status_cols if col in activity.columns]

    if present_status_cols:
        status_count = activity[present_status_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
        checks.extend(
            [
                {
                    "check_area": "activity_status_flags",
                    "check": "Rows with no month-end status flag",
                    "count": int(status_count.eq(0).sum()),
                    "share_of_rows": float(status_count.eq(0).mean()),
                    "interpretation": "Rows with no explicit status may need review before operational reporting.",
                },
                {
                    "check_area": "activity_status_flags",
                    "check": "Rows with more than one month-end status flag",
                    "count": int(status_count.gt(1).sum()),
                    "share_of_rows": float(status_count.gt(1).mean()),
                    "interpretation": "Multiple status flags can be valid in synthetic data, but should be checked in real data.",
                },
            ]
        )

    date_pairs = [
        (
            config.descriptive_live_forecast_date_col,
            config.baseline_finish_date_col,
            "Rows where live forecast finish is before baseline finish",
            "current_state_dates",
        ),
        (
            config.descriptive_live_actual_finish_col,
            config.baseline_finish_date_col,
            "Rows where actual finish is before baseline finish",
            "actual_finish_dates",
        ),
        (
            config.snapshot_forecast_date_col,
            config.baseline_finish_date_col,
            "Rows where snapshot forecast finish is before baseline finish",
            "snapshot_forecast_dates",
        ),
    ]
    for lhs, rhs, check_name, area in date_pairs:
        if {lhs, rhs}.issubset(activity.columns):
            mask = activity[lhs].notna() & activity[rhs].notna() & activity[lhs].lt(activity[rhs])
            checks.append(
                {
                    "check_area": area,
                    "check": check_name,
                    "count": int(mask.sum()),
                    "share_of_rows": float(mask.mean()),
                    "interpretation": "Early finish can be legitimate recovery, but high counts may indicate date-field misuse.",
                }
            )

    numeric_checks = [
        (activity, "Remaining Hours", "Rows with negative remaining hours", "activity_workload", "Negative remaining work is usually a data-quality issue."),
        (activity, "Total Float Live", "Rows with negative total float", "activity_schedule_health", "Negative float is a genuine risk signal, not necessarily a data issue."),
        (capacity, "Utilisation", "Capacity rows with utilisation above 100%", "capacity_pressure", "Utilisation above 100% indicates overload pressure."),
        (capacity, "Capacity Variance Hrs", "Capacity rows with negative capacity variance", "capacity_pressure", "Negative variance means demand exceeded available capacity."),
    ]
    for df, col, check_name, area, interpretation in numeric_checks:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            threshold_mask = values.lt(0) if col != "Utilisation" else values.gt(1)
            checks.append(
                {
                    "check_area": area,
                    "check": check_name,
                    "count": int(threshold_mask.sum()),
                    "share_of_rows": float(threshold_mask.mean()),
                    "interpretation": interpretation,
                }
            )

    if {config.snapshot_ap_col, config.activity_id_col}.issubset(activity.columns):
        snapshot_counts = activity.groupby(config.snapshot_ap_col)[config.activity_id_col].count()
        checks.append(
            {
                "check_area": "snapshot_coverage",
                "check": "Minimum activity rows in a snapshot",
                "count": int(snapshot_counts.min()),
                "share_of_rows": np.nan,
                "interpretation": "Low-volume snapshots may produce noisier training/evaluation metrics.",
            }
        )

    quality = pd.DataFrame(checks)
    print_section("Data sense checks")
    print(quality.to_string(index=False))
    return quality


def summarise_data_dictionary(dictionary_sheets: dict[str, pd.DataFrame], config: Config) -> pd.DataFrame:
    """Summarise key data-dictionary fields used by the model."""

    print_section("Data dictionary summary")
    if not dictionary_sheets:
        print("No data dictionary workbook was loaded.")
        return pd.DataFrame(columns=["field_name", "definition", "source_sheet"])

    key_fields = {
        config.snapshot_ap_col,
        config.activity_id_col,
        config.snapshot_forecast_date_col,
        config.snapshot_forecast_ap_col,
        config.descriptive_live_forecast_date_col,
        config.descriptive_live_forecast_ap_col,
        config.baseline_finish_date_col,
        config.baseline_finish_ap_col,
        "Remaining Hours",
        "Total Float Live",
        "RR CAF Status",
        "RR Scope On Contract",
        "Deleted",
        "At Risk",
        "Miss - Outstanding",
        "Forecast Capacity Hrs",
        "Actual Capacity Hrs",
        "Forecast Demand Hrs",
        "Actual Demand Hrs",
        "Utilisation",
        "Capacity Variance Hrs",
    }

    rows: list[dict[str, Any]] = []
    for sheet_name, raw_sheet in dictionary_sheets.items():
        if raw_sheet.empty:
            continue
        sheet = normalise_dictionary_sheet(raw_sheet)
        if sheet.empty:
            continue
        field_col = first_existing_column(sheet, ["Field Name", "Field"])
        definition_col = first_existing_column(sheet, ["Definition", "Why it matters"])
        notes_col = first_existing_column(sheet, ["Analytics Notes", "Type / Example / Allowed Values"])
        if not field_col:
            continue
        for _, row in sheet.iterrows():
            field = row.get(field_col)
            if field in key_fields:
                definition = row.get(definition_col, "")
                notes = row.get(notes_col, "")
                rows.append(
                    {
                        "field_name": field,
                        "definition": definition,
                        "notes": notes,
                        "source_sheet": sheet_name,
                    }
                )

    summary = pd.DataFrame(rows).drop_duplicates("field_name")
    if summary.empty:
        print("No matching key field definitions found in dictionary sheets.")
    else:
        print(summary.to_string(index=False))
    return summary


def normalise_dictionary_sheet(raw_sheet: pd.DataFrame) -> pd.DataFrame:
    """Find a dictionary table header row and return a clean dataframe."""

    header_markers = {"Field Name", "Field"}
    header_row_idx: int | None = None
    for idx, row in raw_sheet.iterrows():
        values = {str(value).strip() for value in row.dropna().tolist()}
        if values & header_markers:
            header_row_idx = int(idx)
            break
    if header_row_idx is None:
        return pd.DataFrame()

    columns = [str(value).strip() if pd.notna(value) else f"unnamed_{i}" for i, value in enumerate(raw_sheet.iloc[header_row_idx])]
    out = raw_sheet.iloc[header_row_idx + 1 :].copy()
    out.columns = columns
    out = out.dropna(how="all")
    first_col = columns[0]
    out = out.loc[out[first_col].notna()].copy()
    return out


# ## Cleaning, open-row logic, and target engineering
# 
# This section cleans dates and numeric values, identifies open task snapshots, and creates the two future-aware targets. Future snapshots are used only here.
# 

# In[ ]:


def identify_open_tasks(df: pd.DataFrame, config: Config) -> pd.Series:
    """
    Identify tasks still open at the snapshot.

    The synthetic file does not contain a separate snapshot-held actual finish
    date. The live actual finish field is descriptive/current-state oriented,
    so using it to decide whether earlier snapshot rows were open can introduce
    historical leakage. The MVP therefore treats rows with positive Remaining
    Hours as open at the snapshot. Where Remaining Hours is missing, it falls
    back to "not Miss - Delivered".
    """

    if "Remaining Hours" in df.columns:
        remaining = pd.to_numeric(df["Remaining Hours"], errors="coerce")
        open_by_remaining = remaining.fillna(0).gt(0)
    else:
        open_by_remaining = pd.Series(True, index=df.index)

    if "Miss - Delivered" in df.columns:
        delivered = pd.to_numeric(df["Miss - Delivered"], errors="coerce").fillna(0).gt(0)
        open_by_delivered = ~delivered
    else:
        open_by_delivered = pd.Series(True, index=df.index)

    return open_by_remaining & open_by_delivered


def clean_activity(activity: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Clean and type key activity columns."""

    date_cols = [
        config.snapshot_forecast_date_col,
        config.baseline_finish_date_col,
        config.descriptive_live_forecast_date_col,
        config.descriptive_live_actual_finish_col,
    ]
    numeric_cols = [
        "Remaining Hours",
        "Total Float Live",
        "Achieved On Time",
        "Forecast On Time",
        "At Risk",
        "Miss - Delivered",
        "Miss - Outstanding",
        "Deleted",
    ]

    out = coerce_date_columns(activity, date_cols)
    out = coerce_numeric_columns(out, numeric_cols)
    out["snapshot_ap_index"] = out[config.snapshot_ap_col].map(parse_ap_code)
    out["snapshot_period_start"] = out[config.snapshot_ap_col].map(ap_code_to_period_start)
    out["baseline_finish_ap_index"] = out[config.baseline_finish_ap_col].map(parse_ap_code)
    out["forecast_finish_ap_index"] = out[config.snapshot_forecast_ap_col].map(parse_ap_code)
    out["is_deleted"] = out.get("Deleted", 0).fillna(0).astype(float).eq(1)
    out["is_open_snapshot"] = identify_open_tasks(out, config)
    out["is_committed"] = out.get("RR CAF Status", "").fillna("").astype(str).str.upper().eq("COMM")

    sort_cols = [config.activity_id_col, "snapshot_ap_index"]
    return out.sort_values(sort_cols).reset_index(drop=True)


def clean_capacity(capacity: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Clean and type key capacity columns."""

    numeric_cols = [
        "Forecast Capacity Hrs",
        "Actual Capacity Hrs",
        "Forecast Demand Hrs",
        "Actual Demand Hrs",
        "Utilisation",
        "Capacity Variance Hrs",
    ]
    out = coerce_numeric_columns(capacity, numeric_cols)
    out["snapshot_ap_index"] = out[config.snapshot_ap_col].map(parse_ap_code)
    out["snapshot_period_start"] = out[config.snapshot_ap_col].map(ap_code_to_period_start)
    return out.sort_values([config.workcentre_col, "snapshot_ap_index"]).reset_index(drop=True)


def sort_snapshots_within_activity(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Sort rows by Activity ID and snapshot AP index."""

    return df.sort_values([config.activity_id_col, "snapshot_ap_index"]).reset_index(drop=True)


def build_future_targets(activity: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Build future-aware targets for each activity snapshot without using them
    as predictors.

    Targets are created by looking only at later rows for the same Activity ID:
    - slips_further_than_snapshot_forecast: whether any later snapshot has a
      later snapshot-held Forecast Finish Date.
    - future_slip_size_days: max(0, max later forecast finish - current
      snapshot forecast finish) in days.

    Deleted rows are excluded from the target look-ahead sequence because the
    supervised model scope explicitly excludes deleted activity rows.
    """

    target_source = (
        activity.loc[~activity["is_deleted"], [config.activity_id_col, "snapshot_ap_index", config.snapshot_forecast_date_col]]
        .dropna(subset=[config.activity_id_col, "snapshot_ap_index"])
        .sort_values([config.activity_id_col, "snapshot_ap_index"])
        .copy()
    )

    records: list[pd.DataFrame] = []
    for _, group in target_source.groupby(config.activity_id_col, sort=False):
        group = group.copy()
        forecast_values = group[config.snapshot_forecast_date_col].to_numpy(dtype="datetime64[ns]")
        max_later: list[pd.Timestamp] = []
        has_future: list[bool] = []

        running_max = np.datetime64("NaT")
        for idx in range(len(group) - 1, -1, -1):
            max_later.append(pd.Timestamp(running_max) if not np.isnat(running_max) else pd.NaT)
            has_future.append(idx < len(group) - 1)
            current = forecast_values[idx]
            if not np.isnat(current):
                if np.isnat(running_max) or current > running_max:
                    running_max = current

        group["max_later_forecast_finish_date"] = list(reversed(max_later))
        group["has_future_snapshot"] = list(reversed(has_future))
        group["future_slip_size_days"] = (
            group["max_later_forecast_finish_date"] - group[config.snapshot_forecast_date_col]
        ).dt.days.clip(lower=0)
        group["future_slip_size_days"] = group["future_slip_size_days"].fillna(0.0)
        group["slips_further_than_snapshot_forecast"] = group["future_slip_size_days"].gt(0).astype(int)
        records.append(group[[config.activity_id_col, "snapshot_ap_index", "max_later_forecast_finish_date", "has_future_snapshot", config.target_reg_col, config.target_class_col]])

    if not records:
        return activity.assign(
            max_later_forecast_finish_date=pd.NaT,
            has_future_snapshot=False,
            **{config.target_reg_col: 0.0, config.target_class_col: 0},
        )

    targets = pd.concat(records, ignore_index=True)
    out = activity.merge(targets, on=[config.activity_id_col, "snapshot_ap_index"], how="left")
    out["has_future_snapshot"] = out["has_future_snapshot"].fillna(False)
    out[config.target_reg_col] = out[config.target_reg_col].fillna(0.0)
    out[config.target_class_col] = out[config.target_class_col].fillna(0).astype(int)
    return out


# ## Feature engineering
# 
# Task, programme, work-centre, and interaction features are created using only current and prior information available at each snapshot.
# 

# In[ ]:


def create_activity_history_features(activity: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Create task-level snapshot and historical behaviour features.

    All historical features are based on the activity's current or prior
    snapshots only. Future snapshots are not referenced here.
    """

    out = sort_snapshots_within_activity(activity, config).copy()
    forecast_col = config.snapshot_forecast_date_col

    out["time_remaining_to_current_forecast_days"] = (out[forecast_col] - out["snapshot_period_start"]).dt.days
    out["time_remaining_to_baseline_days"] = (out[config.baseline_finish_date_col] - out["snapshot_period_start"]).dt.days
    out["forecast_minus_baseline_days"] = (out[forecast_col] - out[config.baseline_finish_date_col]).dt.days

    out["negative_float_flag"] = pd.to_numeric(out.get("Total Float Live", np.nan), errors="coerce").lt(0).astype(int)
    out["very_low_float_flag"] = (
        pd.to_numeric(out.get("Total Float Live", np.nan), errors="coerce").between(0, config.low_float_days, inclusive="both")
    ).astype(int)

    days_left = out["time_remaining_to_current_forecast_days"].clip(lower=1)
    out["remaining_hours_per_day_left"] = safe_divide(pd.to_numeric(out.get("Remaining Hours", 0), errors="coerce"), days_left)

    group = out.groupby(config.activity_id_col, sort=False)
    out["current_forecast_move_days"] = group[forecast_col].diff().dt.days.fillna(0.0)
    out["current_forecast_moved_flag"] = out["current_forecast_move_days"].ne(0).astype(int)
    out["current_forecast_later_move_flag"] = out["current_forecast_move_days"].gt(0).astype(int)
    out["current_forecast_earlier_recovery_flag"] = out["current_forecast_move_days"].lt(0).astype(int)

    # "prior_*" features exclude the current row. `last_move_size_days` captures
    # the latest known move from the previous snapshot to the current snapshot.
    group = out.groupby(config.activity_id_col, sort=False)
    out["last_move_size_days"] = out["current_forecast_move_days"]
    out["prior_forecast_moves_count"] = group["current_forecast_moved_flag"].cumsum().groupby(out[config.activity_id_col]).shift(1).fillna(0)
    out["prior_later_moves_count"] = group["current_forecast_later_move_flag"].cumsum().groupby(out[config.activity_id_col]).shift(1).fillna(0)
    out["prior_earlier_recoveries_count"] = group["current_forecast_earlier_recovery_flag"].cumsum().groupby(out[config.activity_id_col]).shift(1).fillna(0)

    positive_move = out["current_forecast_move_days"].clip(lower=0)
    out["cumulative_prior_forecast_drift_days"] = (
        positive_move.groupby(out[config.activity_id_col]).cumsum().groupby(out[config.activity_id_col]).shift(1).fillna(0)
    )

    prior_abs_move_sum = (
        out["current_forecast_move_days"]
        .abs()
        .groupby(out[config.activity_id_col])
        .cumsum()
        .groupby(out[config.activity_id_col])
        .shift(1)
        .fillna(0)
    )
    out["average_prior_move_size_days"] = safe_divide(prior_abs_move_sum, out["prior_forecast_moves_count"])

    out["activity_volatility_score"] = (
        out.groupby(config.activity_id_col)["current_forecast_move_days"]
        .transform(lambda s: s.shift(1).rolling(config.rolling_window_periods, min_periods=1).std())
        .fillna(0)
    )

    for source_col, feature_name in [
        ("At Risk", "prior_at_risk_count"),
        ("Miss - Outstanding", "prior_miss_outstanding_count"),
    ]:
        if source_col in out.columns:
            source = pd.to_numeric(out[source_col], errors="coerce").fillna(0).gt(0).astype(int)
            out[feature_name] = source.groupby(out[config.activity_id_col]).cumsum().groupby(out[config.activity_id_col]).shift(1).fillna(0)
        else:
            out[feature_name] = 0

    return out


def create_programme_features(activity: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Create rolling programme-level behaviour features using only current and
    prior snapshot information.
    """

    tmp = activity.copy()
    tmp["open_active"] = tmp["is_open_snapshot"] & ~tmp["is_deleted"]
    tmp["open_drifting_later"] = (tmp["open_active"] & tmp["current_forecast_move_days"].gt(0)).astype(int)
    tmp["open_moved"] = (tmp["open_active"] & tmp["current_forecast_move_days"].ne(0)).astype(int)
    tmp["open_negative_float"] = (tmp["open_active"] & tmp["negative_float_flag"].eq(1)).astype(int)
    tmp["open_at_risk"] = (tmp["open_active"] & pd.to_numeric(tmp.get("At Risk", 0), errors="coerce").fillna(0).gt(0)).astype(int)
    tmp["open_miss_outstanding"] = (
        tmp["open_active"] & pd.to_numeric(tmp.get("Miss - Outstanding", 0), errors="coerce").fillna(0).gt(0)
    ).astype(int)
    tmp["open_committed"] = (tmp["open_active"] & tmp["is_committed"]).astype(int)
    tmp["open_positive_forecast_move_days"] = np.where(tmp["open_active"], tmp["current_forecast_move_days"].clip(lower=0), np.nan)
    tmp["open_forecast_minus_baseline_days"] = np.where(tmp["open_active"], tmp["forecast_minus_baseline_days"], np.nan)

    grouped = tmp.groupby([config.snapshot_ap_col, config.programme_col], dropna=False)
    programme = grouped.agg(
        snapshot_ap_index=("snapshot_ap_index", "first"),
        open_task_count=("open_active", "sum"),
        total_activity_rows=(config.activity_id_col, "size"),
        deleted_activity_count=("is_deleted", "sum"),
        drifting_later_count=("open_drifting_later", "sum"),
        forecast_moved_count=("open_moved", "sum"),
        negative_float_count=("open_negative_float", "sum"),
        at_risk_count=("open_at_risk", "sum"),
        miss_outstanding_count=("open_miss_outstanding", "sum"),
        committed_task_count=("open_committed", "sum"),
        avg_forecast_drift_days=("open_forecast_minus_baseline_days", "mean"),
        avg_current_positive_move_days=("open_positive_forecast_move_days", "mean"),
        programme_move_std_days=("current_forecast_move_days", "std"),
    ).reset_index()

    programme["prop_open_tasks_drifting_later"] = safe_divide(programme["drifting_later_count"], programme["open_task_count"])
    programme["forecast_movement_frequency"] = safe_divide(programme["forecast_moved_count"], programme["open_task_count"])
    programme["planning_stability_score"] = (1 - programme["forecast_movement_frequency"]).clip(lower=0, upper=1)
    programme["programme_volatility_score"] = programme["programme_move_std_days"].fillna(0)
    programme["prop_negative_float"] = safe_divide(programme["negative_float_count"], programme["open_task_count"])
    programme["share_at_risk"] = safe_divide(programme["at_risk_count"], programme["open_task_count"])
    programme["share_miss_outstanding"] = safe_divide(programme["miss_outstanding_count"], programme["open_task_count"])
    programme["deleted_activity_rate"] = safe_divide(programme["deleted_activity_count"], programme["total_activity_rows"])
    programme["committed_exposure_rate"] = safe_divide(programme["committed_task_count"], programme["open_task_count"])
    programme["avg_forecast_drift_days"] = programme["avg_forecast_drift_days"].fillna(0)
    programme["avg_current_positive_move_days"] = programme["avg_current_positive_move_days"].fillna(0)

    programme = programme.sort_values([config.programme_col, "snapshot_ap_index"]).reset_index(drop=True)
    rolling_cols = [
        "prop_open_tasks_drifting_later",
        "avg_forecast_drift_days",
        "forecast_movement_frequency",
        "planning_stability_score",
        "programme_volatility_score",
        "prop_negative_float",
        "share_at_risk",
        "share_miss_outstanding",
        "deleted_activity_rate",
        "committed_exposure_rate",
    ]
    for col in rolling_cols:
        programme[f"rolling_{col}"] = (
            programme.groupby(config.programme_col, dropna=False)[col]
            .transform(lambda s: s.rolling(config.rolling_window_periods, min_periods=1).mean())
            .fillna(0)
        )

    programme_detail = programme.apply(classify_programme_archetype_detail, axis=1, result_type="expand")
    programme = pd.concat([programme, programme_detail], axis=1)
    return programme


def classify_programme_archetype(row: pd.Series) -> str:
    """
    Rule-based programme archetype.

    Rules are intentionally transparent:
    - volatile replanning: frequent movement and high movement volatility
    - repeated slippage: many tasks drifting later and weak stability
    - gradual drift: moderate later drift with otherwise lower volatility
    - late recovery: negative or low average drift with recent recoveries
    - stable planning: limited movement and strong stability
    """

    drift_share = row.get("rolling_prop_open_tasks_drifting_later", row.get("prop_open_tasks_drifting_later", 0))
    move_freq = row.get("rolling_forecast_movement_frequency", row.get("forecast_movement_frequency", 0))
    volatility = row.get("rolling_programme_volatility_score", row.get("programme_volatility_score", 0))
    stability = row.get("rolling_planning_stability_score", row.get("planning_stability_score", 1))
    avg_drift = row.get("rolling_avg_forecast_drift_days", row.get("avg_forecast_drift_days", 0))

    if move_freq >= 0.45 and volatility >= 10:
        return "volatile replanning"
    if drift_share >= 0.30 and stability < 0.70:
        return "repeated slippage"
    if drift_share >= 0.15 or avg_drift >= 10:
        return "gradual drift"
    if avg_drift <= -3 and move_freq >= 0.10:
        return "late recovery"
    return "stable planning"


PROGRAMME_ARCHETYPE_PRECEDENCE = [
    "volatile replanning",
    "repeated slippage",
    "late recovery",
    "gradual drift",
    "stable planning",
]


PROGRAMME_ARCHETYPE_RULES = {
    "stable planning": [
        {"feature": "rolling_forecast_movement_frequency", "operator": "<=", "target": 0.20, "points": 2, "reason": "low forecast movement frequency"},
        {"feature": "rolling_planning_stability_score", "operator": ">=", "target": 0.75, "points": 2, "reason": "strong rolling planning stability"},
        {"feature": "rolling_prop_open_tasks_drifting_later", "operator": "<=", "target": 0.10, "points": 1, "reason": "few open tasks drifting later"},
        {"feature": "rolling_programme_volatility_score", "operator": "<=", "target": 8, "points": 1, "reason": "low forecast movement volatility"},
    ],
    "gradual drift": [
        {"feature": "rolling_prop_open_tasks_drifting_later", "operator": "between", "target": (0.10, 0.30), "points": 2, "reason": "moderate share of tasks drifting later"},
        {"feature": "rolling_avg_forecast_drift_days", "operator": ">=", "target": 8, "points": 1, "reason": "average forecast drift is building"},
        {"feature": "rolling_programme_volatility_score", "operator": "<=", "target": 12, "points": 1, "reason": "drift is present without extreme replanning volatility"},
    ],
    "repeated slippage": [
        {"feature": "rolling_prop_open_tasks_drifting_later", "operator": ">=", "target": 0.30, "points": 3, "reason": "large share of open tasks drifting later"},
        {"feature": "rolling_forecast_movement_frequency", "operator": ">=", "target": 0.35, "points": 2, "reason": "frequent forecast movement"},
        {"feature": "rolling_planning_stability_score", "operator": "<", "target": 0.70, "points": 1, "reason": "planning stability is weak"},
    ],
    "volatile replanning": [
        {"feature": "rolling_forecast_movement_frequency", "operator": ">=", "target": 0.45, "points": 3, "reason": "high replanning frequency"},
        {"feature": "rolling_programme_volatility_score", "operator": ">=", "target": 10, "points": 2, "reason": "large forecast movement volatility"},
        {"feature": "programme_volatility_score", "operator": ">=", "target": 12, "points": 1, "reason": "current snapshot volatility is elevated"},
    ],
    "late recovery": [
        {"feature": "rolling_avg_forecast_drift_days", "operator": "<=", "target": -3, "points": 2, "reason": "average drift is improving"},
        {"feature": "rolling_forecast_movement_frequency", "operator": ">=", "target": 0.10, "points": 1, "reason": "movement is visible but direction suggests recovery"},
        {"feature": "rolling_planning_stability_score", "operator": ">=", "target": 0.60, "points": 1, "reason": "recovery is not accompanied by severe instability"},
    ],
}


def classify_programme_archetype_detail(row: pd.Series) -> dict[str, Any]:
    """Score transparent programme archetype rules and return label plus confidence."""

    result = classify_rule_set(row, PROGRAMME_ARCHETYPE_RULES, PROGRAMME_ARCHETYPE_PRECEDENCE, default="stable planning")
    return {
        "programme_archetype": result["label"],
        "programme_archetype_score": result["best_score"],
        "programme_archetype_second_score": result["second_best_score"],
        "programme_archetype_score_gap": result["score_gap"],
        "programme_archetype_confidence": result["confidence"],
        "programme_archetype_reason": result["reason"],
    }


def check_rule(value: Any, operator_name: str, target: Any) -> bool:
    """Evaluate a simple threshold rule for archetype scoring."""

    if pd.isna(value):
        return False
    if operator_name == "<":
        return value < target
    if operator_name == "<=":
        return value <= target
    if operator_name == ">":
        return value > target
    if operator_name == ">=":
        return value >= target
    if operator_name == "==":
        return value == target
    if operator_name == "between":
        lower, upper = target
        return lower <= value <= upper
    if operator_name == "outside":
        lower, upper = target
        return value < lower or value > upper
    raise ValueError(f"Unsupported operator: {operator_name}")


def build_rule_explanation(label: str, fired_reasons: list[str], default: str = "No rule threshold triggered") -> str:
    """Build a concise human-readable rule explanation."""

    if not fired_reasons:
        return default
    unique_reasons: list[str] = []
    for reason in fired_reasons:
        if reason not in unique_reasons:
            unique_reasons.append(reason)
    return "; ".join(unique_reasons[:3])


def classify_rule_set(
    row: pd.Series,
    archetype_rules: dict[str, list[dict[str, Any]]],
    precedence: list[str],
    default: str,
) -> dict[str, Any]:
    """
    Generic points-based archetype classifier adapted from the later notebook.

    The output retains a transparent label, score, score gap, confidence band,
    and the business reasons behind the assigned archetype.
    """

    precedence_index = {label: idx for idx, label in enumerate(precedence)}
    score_map: dict[str, float] = {}
    reason_map: dict[str, list[str]] = {}

    for archetype, rules in archetype_rules.items():
        total_points = 0
        fired_reasons: list[str] = []
        for rule in rules:
            value = row.get(rule["feature"], np.nan)
            if check_rule(value, rule["operator"], rule["target"]):
                total_points += rule["points"]
                fired_reasons.append(rule["reason"])
        score_map[archetype] = total_points
        reason_map[archetype] = fired_reasons

    ranked = sorted(score_map.items(), key=lambda item: (-item[1], precedence_index.get(item[0], 999)))
    best_label, best_score = ranked[0]
    second_best_score = ranked[1][1] if len(ranked) > 1 else 0
    if best_score <= 0:
        best_label = default
    score_gap = best_score - second_best_score
    if score_gap >= 3:
        confidence = "High"
    elif score_gap >= 1:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "label": best_label,
        "best_score": best_score,
        "second_best_score": second_best_score,
        "score_gap": score_gap,
        "confidence": confidence,
        "reason": build_rule_explanation(best_label, reason_map.get(best_label, [])),
    }


def create_workcentre_features(capacity: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Create work-centre pressure features using only current and prior capacity
    snapshots.
    """

    wc = capacity.copy()
    wc["forecast_demand_capacity_gap_hrs"] = wc["Forecast Demand Hrs"] - wc["Forecast Capacity Hrs"]
    wc["actual_demand_capacity_gap_hrs"] = wc["Actual Demand Hrs"] - wc["Actual Capacity Hrs"]
    wc["overload_flag"] = wc["Utilisation"].ge(config.overload_utilisation_threshold).astype(int)
    wc["severe_overload_flag"] = wc["Utilisation"].ge(config.severe_overload_utilisation_threshold).astype(int)

    wc = wc.sort_values([config.workcentre_col, "snapshot_ap_index"]).reset_index(drop=True)
    wc["recent_overload_frequency"] = (
        wc.groupby(config.workcentre_col)["overload_flag"]
        .transform(lambda s: s.rolling(config.rolling_window_periods, min_periods=1).mean())
        .fillna(0)
    )
    wc["recent_utilisation_trend"] = (
        wc.groupby(config.workcentre_col)["Utilisation"]
        .transform(lambda s: s - s.shift(1).rolling(config.rolling_window_periods, min_periods=1).mean())
        .fillna(0)
    )
    wc["recent_capacity_variance_trend"] = (
        wc.groupby(config.workcentre_col)["Capacity Variance Hrs"]
        .transform(lambda s: s - s.shift(1).rolling(config.rolling_window_periods, min_periods=1).mean())
        .fillna(0)
    )

    wc["workcentre_pressure_score"] = (
        0.40 * wc["Utilisation"].fillna(0).clip(lower=0)
        + 0.25 * wc["recent_overload_frequency"].fillna(0)
        + 0.20 * safe_divide(wc["forecast_demand_capacity_gap_hrs"].clip(lower=0), wc["Forecast Capacity Hrs"])
        + 0.15 * safe_divide(wc["actual_demand_capacity_gap_hrs"].clip(lower=0), wc["Actual Capacity Hrs"])
    )
    workcentre_detail = wc.apply(classify_workcentre_archetype_detail, axis=1, result_type="expand")
    wc = pd.concat([wc, workcentre_detail], axis=1)
    return wc


def classify_workcentre_archetype(row: pd.Series) -> str:
    """
    Rule-based work-centre archetype.

    Rules:
    - chronically constrained: severe current overload or persistent overload
    - overloaded: current utilisation above capacity
    - inconsistent: large utilisation/capacity variance trends
    - improving: utilisation pressure easing and variance improving
    - reliable delivery: lower pressure and stable capacity/demand relationship
    """

    util = row.get("Utilisation", 0)
    severe = row.get("severe_overload_flag", 0)
    overload = row.get("overload_flag", 0)
    recent_overload = row.get("recent_overload_frequency", 0)
    util_trend = row.get("recent_utilisation_trend", 0)
    cap_var_trend = row.get("recent_capacity_variance_trend", 0)

    if severe or recent_overload >= 0.75:
        return "chronically constrained"
    if overload:
        return "overloaded"
    if abs(util_trend) >= 0.15 or abs(cap_var_trend) >= 75:
        return "inconsistent"
    if util_trend < -0.05 and cap_var_trend >= 0:
        return "improving"
    return "reliable delivery"


WORKCENTRE_ARCHETYPE_PRECEDENCE = [
    "chronically constrained",
    "overloaded",
    "improving",
    "inconsistent",
    "reliable delivery",
]


WORKCENTRE_ARCHETYPE_RULES = {
    "reliable delivery": [
        {"feature": "Utilisation", "operator": "<=", "target": 1.00, "points": 2, "reason": "utilisation is within available capacity"},
        {"feature": "recent_overload_frequency", "operator": "<=", "target": 0.20, "points": 2, "reason": "recent overload frequency is low"},
        {"feature": "workcentre_pressure_score", "operator": "<=", "target": 0.55, "points": 1, "reason": "overall pressure score is manageable"},
        {"feature": "actual_demand_capacity_gap_hrs", "operator": "<=", "target": 0, "points": 1, "reason": "actual demand does not exceed actual capacity"},
    ],
    "overloaded": [
        {"feature": "Utilisation", "operator": ">=", "target": 1.00, "points": 2, "reason": "utilisation is at or above capacity"},
        {"feature": "forecast_demand_capacity_gap_hrs", "operator": ">", "target": 0, "points": 1, "reason": "forecast demand exceeds forecast capacity"},
        {"feature": "actual_demand_capacity_gap_hrs", "operator": ">", "target": 0, "points": 1, "reason": "actual demand exceeds actual capacity"},
    ],
    "inconsistent": [
        {"feature": "recent_utilisation_trend", "operator": "outside", "target": (-0.15, 0.15), "points": 2, "reason": "utilisation trend is volatile"},
        {"feature": "recent_capacity_variance_trend", "operator": "outside", "target": (-75, 75), "points": 2, "reason": "capacity variance trend is volatile"},
        {"feature": "recent_overload_frequency", "operator": "between", "target": (0.20, 0.75), "points": 1, "reason": "overload is intermittent"},
    ],
    "improving": [
        {"feature": "recent_utilisation_trend", "operator": "<", "target": -0.05, "points": 2, "reason": "utilisation pressure is easing"},
        {"feature": "recent_capacity_variance_trend", "operator": ">=", "target": 0, "points": 1, "reason": "capacity variance is improving"},
        {"feature": "Utilisation", "operator": "<=", "target": 1.05, "points": 1, "reason": "current utilisation is becoming manageable"},
    ],
    "chronically constrained": [
        {"feature": "severe_overload_flag", "operator": ">=", "target": 1, "points": 3, "reason": "severe overload is present"},
        {"feature": "recent_overload_frequency", "operator": ">=", "target": 0.75, "points": 3, "reason": "overload has persisted across recent snapshots"},
        {"feature": "workcentre_pressure_score", "operator": ">=", "target": 0.85, "points": 1, "reason": "overall pressure score is high"},
    ],
}


def classify_workcentre_archetype_detail(row: pd.Series) -> dict[str, Any]:
    """Score transparent work-centre archetype rules and return label plus confidence."""

    result = classify_rule_set(row, WORKCENTRE_ARCHETYPE_RULES, WORKCENTRE_ARCHETYPE_PRECEDENCE, default="reliable delivery")
    return {
        "workcentre_archetype_rule": result["label"],
        "workcentre_archetype_score": result["best_score"],
        "workcentre_archetype_second_score": result["second_best_score"],
        "workcentre_archetype_score_gap": result["score_gap"],
        "workcentre_archetype_confidence": result["confidence"],
        "workcentre_archetype_reason": result["reason"],
    }


def join_feature_layers(
    activity: pd.DataFrame,
    programme_features: pd.DataFrame,
    workcentre_features: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Join task, programme, and work-centre feature layers."""

    programme_join_cols = [
        config.snapshot_ap_col,
        config.programme_col,
    ]
    workcentre_join_cols = [
        config.snapshot_ap_col,
        config.dbu_col,
        config.cost_centre_col,
        config.workcentre_col,
    ]

    programme_cols = programme_join_cols + [
        col
        for col in programme_features.columns
        if col not in programme_join_cols
        and col
        not in {
            "snapshot_ap_index",
            "programme_cluster",
            "programme_outlier_flag",
        }
    ]
    workcentre_cols = workcentre_join_cols + [
        col
        for col in workcentre_features.columns
        if col not in workcentre_join_cols
        and col
        not in {
            "snapshot_ap_index",
            "snapshot_period_start",
            "workcentre_cluster",
            "workcentre_outlier_flag",
        }
    ]

    out = activity.merge(programme_features[programme_cols], on=programme_join_cols, how="left")
    out = out.merge(workcentre_features[workcentre_cols], on=workcentre_join_cols, how="left")
    out = create_interaction_features(out)
    return out


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create combined programme/work-centre/task risk interaction features."""

    out = df.copy()
    programme = out.get("programme_archetype", pd.Series("", index=out.index)).fillna("")
    wc = out.get("workcentre_archetype_rule", pd.Series("", index=out.index)).fillna("")
    out["drifting_programme_overloaded_workcentre"] = (
        programme.isin(["gradual drift", "repeated slippage", "volatile replanning"])
        & wc.isin(["overloaded", "chronically constrained"])
    ).astype(int)
    out["stable_programme_overloaded_workcentre"] = (
        programme.eq("stable planning") & wc.isin(["overloaded", "chronically constrained"])
    ).astype(int)
    out["volatile_programme_inconsistent_workcentre"] = (
        programme.eq("volatile replanning") & wc.isin(["inconsistent", "chronically constrained"])
    ).astype(int)
    out["committed_task_in_overloaded_workcentre"] = (
        out.get("is_committed", False).astype(bool) & wc.isin(["overloaded", "chronically constrained"])
    ).astype(int)
    out["negative_float_in_drifting_programme"] = (
        out.get("negative_float_flag", 0).fillna(0).astype(int).eq(1)
        & programme.isin(["gradual drift", "repeated slippage", "volatile replanning"])
    ).astype(int)
    out["high_remaining_effort_in_overloaded_workcentre"] = (
        out.get("remaining_hours_per_day_left", 0).fillna(0).gt(CONFIG.remaining_effort_pressure_threshold)
        & wc.isin(["overloaded", "chronically constrained"])
    ).astype(int)
    return out


# ## Clustering and outlier analysis
# 
# A secondary unsupervised layer groups programme and work-centre behaviours. These clusters support storytelling and do not replace the rule-based archetypes.
# 

# In[ ]:


def choose_kmeans_clusters(
    df: pd.DataFrame,
    feature_cols: list[str],
    entity_name: str,
    config: Config,
) -> tuple[pd.Series, pd.DataFrame]:
    """Standardise numeric features, choose a small KMeans model, and label rows."""

    labels = pd.Series(np.nan, index=df.index, name=f"{entity_name}_cluster")
    summary_rows: list[dict[str, Any]] = []

    usable = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    if len(usable) < 6 or usable.nunique().sum() == 0:
        return labels, pd.DataFrame(summary_rows)

    scaler = StandardScaler()
    X = scaler.fit_transform(usable)
    best_model: KMeans | None = None
    best_score = -1.0
    best_k = None

    for k in config.clustering_k_values:
        if k >= len(df):
            continue
        model = KMeans(n_clusters=k, random_state=config.random_state, n_init=20)
        candidate_labels = model.fit_predict(X)
        if len(set(candidate_labels)) < 2:
            continue
        score = silhouette_score(X, candidate_labels)
        summary_rows.append(
            {
                "entity_type": entity_name,
                "cluster": "model_selection",
                "k": k,
                "silhouette_score": score,
                "count": len(df),
                "description": f"KMeans candidate k={k}",
            }
        )
        if score > best_score:
            best_score = score
            best_model = model
            best_k = k

    if best_model is None:
        return labels, pd.DataFrame(summary_rows)

    labels = pd.Series(best_model.predict(X), index=df.index, name=f"{entity_name}_cluster")

    cluster_means = df.assign(_cluster=labels).groupby("_cluster")[feature_cols].mean()
    overall_means = df[feature_cols].mean()
    for cluster_id, means in cluster_means.iterrows():
        distinguishing = (means - overall_means).abs().sort_values(ascending=False).head(4)
        summary_rows.append(
            {
                "entity_type": entity_name,
                "cluster": int(cluster_id),
                "k": best_k,
                "silhouette_score": best_score,
                "count": int((labels == cluster_id).sum()),
                "description": "; ".join([f"{col}={means[col]:.2f}" for col in distinguishing.index]),
            }
        )

    return labels, pd.DataFrame(summary_rows)


def add_outlier_flags(
    df: pd.DataFrame,
    feature_cols: list[str],
    entity_name: str,
    config: Config,
) -> pd.Series:
    """Flag unusual programme/work-centre snapshots using IsolationForest."""

    if len(df) < 10:
        return pd.Series(False, index=df.index, name=f"{entity_name}_outlier_flag")
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(contamination="auto", random_state=config.random_state)
    flags = model.fit_predict(X_scaled) == -1
    return pd.Series(flags, index=df.index, name=f"{entity_name}_outlier_flag")


def run_clustering_layers(
    programme_features: pd.DataFrame,
    workcentre_features: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run secondary clustering and outlier spotting for storytelling."""

    programme_cluster_features = [
        "open_task_count",
        "prop_open_tasks_drifting_later",
        "avg_forecast_drift_days",
        "forecast_movement_frequency",
        "planning_stability_score",
        "programme_volatility_score",
        "prop_negative_float",
        "share_at_risk",
        "share_miss_outstanding",
        "deleted_activity_rate",
        "committed_exposure_rate",
    ]
    workcentre_cluster_features = [
        "Forecast Capacity Hrs",
        "Actual Capacity Hrs",
        "Forecast Demand Hrs",
        "Actual Demand Hrs",
        "Utilisation",
        "Capacity Variance Hrs",
        "forecast_demand_capacity_gap_hrs",
        "actual_demand_capacity_gap_hrs",
        "recent_overload_frequency",
        "recent_utilisation_trend",
        "recent_capacity_variance_trend",
        "workcentre_pressure_score",
    ]

    programme_features = programme_features.copy()
    workcentre_features = workcentre_features.copy()

    programme_features["programme_cluster"], programme_summary = choose_kmeans_clusters(
        programme_features,
        [c for c in programme_cluster_features if c in programme_features.columns],
        "programme",
        config,
    )
    programme_features["programme_outlier_flag"] = add_outlier_flags(
        programme_features,
        [c for c in programme_cluster_features if c in programme_features.columns],
        "programme",
        config,
    )

    workcentre_features["workcentre_cluster"], workcentre_summary = choose_kmeans_clusters(
        workcentre_features,
        [c for c in workcentre_cluster_features if c in workcentre_features.columns],
        "workcentre",
        config,
    )
    workcentre_features["workcentre_outlier_flag"] = add_outlier_flags(
        workcentre_features,
        [c for c in workcentre_cluster_features if c in workcentre_features.columns],
        "workcentre",
        config,
    )

    # Compare clusters to rule-based archetypes for transparent storytelling.
    comparison_rows = []
    if "programme_cluster" in programme_features:
        comp = pd.crosstab(programme_features["programme_cluster"], programme_features["programme_archetype"])
        for cluster, row in comp.iterrows():
            comparison_rows.append(
                {
                    "entity_type": "programme",
                    "cluster": cluster,
                    "k": np.nan,
                    "silhouette_score": np.nan,
                    "count": int(row.sum()),
                    "description": "Archetype mix: " + json.dumps(row[row > 0].to_dict()),
                }
            )
    if "workcentre_cluster" in workcentre_features:
        comp = pd.crosstab(workcentre_features["workcentre_cluster"], workcentre_features["workcentre_archetype_rule"])
        for cluster, row in comp.iterrows():
            comparison_rows.append(
                {
                    "entity_type": "workcentre",
                    "cluster": cluster,
                    "k": np.nan,
                    "silhouette_score": np.nan,
                    "count": int(row.sum()),
                    "description": "Archetype mix: " + json.dumps(row[row > 0].to_dict()),
                }
            )

    clustering_summary = pd.concat(
        [programme_summary, workcentre_summary, pd.DataFrame(comparison_rows)],
        ignore_index=True,
    )
    return programme_features, workcentre_features, clustering_summary


# ## Leakage audit and feature selection
# 
# The modelling feature list is built with explicit exclusions for identifiers, live/current-state fields, actual outcomes, targets, and target-construction helpers.
# 

# In[ ]:


def build_feature_lists(df: pd.DataFrame, config: Config) -> tuple[list[str], list[str], list[str]]:
    """Return numeric, categorical, and combined model feature lists."""

    numeric_candidates = [
        "snapshot_ap_index",
        "baseline_finish_ap_index",
        "forecast_finish_ap_index",
        "time_remaining_to_current_forecast_days",
        "time_remaining_to_baseline_days",
        "forecast_minus_baseline_days",
        "Remaining Hours",
        "Total Float Live",
        "negative_float_flag",
        "very_low_float_flag",
        "remaining_hours_per_day_left",
        "current_forecast_move_days",
        "current_forecast_moved_flag",
        "current_forecast_later_move_flag",
        "current_forecast_earlier_recovery_flag",
        "prior_forecast_moves_count",
        "prior_later_moves_count",
        "prior_earlier_recoveries_count",
        "cumulative_prior_forecast_drift_days",
        "average_prior_move_size_days",
        "last_move_size_days",
        "activity_volatility_score",
        "prior_at_risk_count",
        "prior_miss_outstanding_count",
        "At Risk",
        "Miss - Outstanding",
        "open_task_count",
        "prop_open_tasks_drifting_later",
        "avg_forecast_drift_days",
        "forecast_movement_frequency",
        "planning_stability_score",
        "programme_volatility_score",
        "prop_negative_float",
        "share_at_risk",
        "share_miss_outstanding",
        "deleted_activity_rate",
        "committed_exposure_rate",
        "rolling_prop_open_tasks_drifting_later",
        "rolling_avg_forecast_drift_days",
        "rolling_forecast_movement_frequency",
        "rolling_planning_stability_score",
        "rolling_programme_volatility_score",
        "rolling_prop_negative_float",
        "rolling_share_at_risk",
        "rolling_share_miss_outstanding",
        "rolling_deleted_activity_rate",
        "rolling_committed_exposure_rate",
        "Forecast Capacity Hrs",
        "Actual Capacity Hrs",
        "Forecast Demand Hrs",
        "Actual Demand Hrs",
        "Utilisation",
        "Capacity Variance Hrs",
        "forecast_demand_capacity_gap_hrs",
        "actual_demand_capacity_gap_hrs",
        "overload_flag",
        "severe_overload_flag",
        "recent_overload_frequency",
        "recent_utilisation_trend",
        "recent_capacity_variance_trend",
        "workcentre_pressure_score",
        "drifting_programme_overloaded_workcentre",
        "stable_programme_overloaded_workcentre",
        "volatile_programme_inconsistent_workcentre",
        "committed_task_in_overloaded_workcentre",
        "negative_float_in_drifting_programme",
        "high_remaining_effort_in_overloaded_workcentre",
    ]
    categorical_candidates = [
        "RR CAF Status",
        "RR Scope On Contract",
        "P6 Task Type",
        "Row Selection Code",
        "P6 Level 2 Org",
        "P6 Level 3 Org",
        "P6 Level 4 Org",
        "Delivering DBU",
        "Delivering Cost Centre",
        "Work Centre Code",
        "programme_archetype",
        "workcentre_archetype_rule",
    ]

    numeric_features = [col for col in numeric_candidates if col in df.columns]
    categorical_features = [col for col in categorical_candidates if col in df.columns]
    feature_cols = numeric_features + categorical_features
    return numeric_features, categorical_features, feature_cols


def leakage_audit_table(config: Config, feature_cols: list[str]) -> pd.DataFrame:
    """Create a leakage audit table documenting excluded columns and checks."""

    rows = [
        {
            "column_or_check": config.activity_id_col,
            "status": "excluded from X",
            "reason": "Identifier can let a model memorise activity-specific history across rolling snapshots.",
        },
        {
            "column_or_check": "Activity Description",
            "status": "excluded from X",
            "reason": "Free text identifier-like content; not needed for decision-support MVP.",
        },
        {
            "column_or_check": config.descriptive_live_forecast_date_col,
            "status": "excluded from X and primary target",
            "reason": "Live/current forecast field, not the forecast held at the historical snapshot.",
        },
        {
            "column_or_check": config.descriptive_live_forecast_ap_col,
            "status": "excluded from X and primary target",
            "reason": "Live/current forecast period field, not the forecast held at the historical snapshot.",
        },
        {
            "column_or_check": config.descriptive_live_actual_finish_col,
            "status": "excluded from X",
            "reason": "Actual/live outcome field can reveal future completion information.",
        },
        {
            "column_or_check": "Deleted",
            "status": "model rows excluded where Deleted = 1",
            "reason": "Deleted rows are retained for descriptive volatility only, not supervised slip scoring.",
        },
        {
            "column_or_check": "Achieved On Time",
            "status": "excluded from X",
            "reason": "Outcome-like field; not needed for forward-looking model.",
        },
        {
            "column_or_check": "Forecast On Time",
            "status": "excluded from X",
            "reason": "Redundant with explicit forecast-vs-baseline engineered features; avoids opaque target-like flags.",
        },
        {
            "column_or_check": "Miss - Delivered",
            "status": "excluded from X",
            "reason": "Delivered outcome flag; open-row filtering already handles model scope.",
        },
        {
            "column_or_check": config.target_class_col,
            "status": "excluded from X",
            "reason": "Primary target created using future snapshots.",
        },
        {
            "column_or_check": config.target_reg_col,
            "status": "excluded from X",
            "reason": "Secondary target created using future snapshots.",
        },
        {
            "column_or_check": "max_later_forecast_finish_date",
            "status": "excluded from X",
            "reason": "Target construction helper using future snapshots.",
        },
        {
            "column_or_check": "programme_cluster / workcentre_cluster",
            "status": "excluded from supervised X",
            "reason": "Unsupervised storytelling labels are created after feature aggregation and are not used for primary model training.",
        },
        {
            "column_or_check": "Temporal split",
            "status": "Snapshot AP split only",
            "reason": "Train/validation/test are strict AP windows; no random split.",
        },
    ]

    audit = pd.DataFrame(rows)
    audit["present_in_X"] = audit["column_or_check"].apply(lambda c: c in feature_cols)
    print_section("Leakage audit")
    print(audit.to_string(index=False))
    return audit


# ## Modelling and evaluation
# 
# Classification models estimate the probability of future forecast movement. Regression models estimate expected future slip size in days. Selection prioritises ranking usefulness as well as standard metrics.
# 

# In[ ]:


def make_preprocessor(numeric_features: list[str], categorical_features: list[str], scale_numeric: bool) -> ColumnTransformer:
    """Build a preprocessing transformer for mixed numeric/categorical features."""

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_random_forest_classifier_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    config: Config,
    max_depth: int = 8,
    min_samples_leaf: int = 3,
) -> Pipeline:
    """
    Build a balanced RandomForest classifier challenger.

    This gives the MVP a simple tree ensemble alongside logistic regression
    and histogram gradient boosting. It uses the same leakage-safe feature set
    and strict Snapshot AP split as the other classifiers.
    """

    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced",
                    random_state=config.random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )


def split_model_data(df: pd.DataFrame, config: Config) -> dict[str, pd.DataFrame]:
    """Apply the strict Snapshot AP train/validation/test split."""

    return {
        "train": df.loc[ap_between(df[config.snapshot_ap_col], config.train_start_ap, config.train_end_ap)].copy(),
        "validation": df.loc[ap_between(df[config.snapshot_ap_col], config.val_start_ap, config.val_end_ap)].copy(),
        "test": df.loc[ap_between(df[config.snapshot_ap_col], config.test_start_ap, config.test_end_ap)].copy(),
    }


def prepare_supervised_scope(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Filter to open, non-deleted activity snapshots for supervised scoring."""

    return feature_df.loc[feature_df["is_open_snapshot"] & ~feature_df["is_deleted"]].copy()


def safe_roc_auc(y_true: pd.Series, y_score: np.ndarray) -> float:
    """ROC AUC that returns NaN when only one class is present."""

    if pd.Series(y_true).nunique(dropna=True) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def safe_average_precision(y_true: pd.Series, y_score: np.ndarray) -> float:
    """PR AUC that returns NaN when no positive class is present."""

    if pd.Series(y_true).sum() == 0:
        return np.nan
    return float(average_precision_score(y_true, y_score))


def choose_threshold(y_true: pd.Series, y_score: np.ndarray) -> float:
    """Choose a validation threshold by maximising F1 over simple candidates."""

    if len(y_true) == 0 or pd.Series(y_true).nunique() < 2:
        return 0.50
    candidates = np.linspace(0.05, 0.95, 91)
    scores = []
    for threshold in candidates:
        pred = (y_score >= threshold).astype(int)
        scores.append(f1_score(y_true, pred, zero_division=0))
    return float(candidates[int(np.argmax(scores))])


def classification_metrics(
    y_true: pd.Series,
    y_score: np.ndarray,
    split: str,
    model_name: str,
    threshold: float,
    config: Config,
) -> list[dict[str, Any]]:
    """Compute classification and ranking metrics."""

    y_pred = (y_score >= threshold).astype(int)
    rows = [
        metric_row("classification", model_name, split, "roc_auc", safe_roc_auc(y_true, y_score), threshold),
        metric_row("classification", model_name, split, "pr_auc", safe_average_precision(y_true, y_score), threshold),
        metric_row("classification", model_name, split, "precision", precision_score(y_true, y_pred, zero_division=0), threshold),
        metric_row("classification", model_name, split, "recall", recall_score(y_true, y_pred, zero_division=0), threshold),
        metric_row("classification", model_name, split, "f1", f1_score(y_true, y_pred, zero_division=0), threshold),
    ]
    try:
        rows.append(metric_row("classification", model_name, split, "brier_score", brier_score_loss(y_true, y_score), threshold))
        prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=min(5, max(2, len(y_true) // 20)), strategy="quantile")
        calibration_error = float(np.mean(np.abs(prob_true - prob_pred)))
        rows.append(metric_row("classification", model_name, split, "calibration_error", calibration_error, threshold))
    except Exception:
        rows.append(metric_row("classification", model_name, split, "calibration_error", np.nan, threshold))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    rows.extend(
        [
            metric_row("classification", model_name, split, "confusion_tn", int(cm[0, 0]), threshold),
            metric_row("classification", model_name, split, "confusion_fp", int(cm[0, 1]), threshold),
            metric_row("classification", model_name, split, "confusion_fn", int(cm[1, 0]), threshold),
            metric_row("classification", model_name, split, "confusion_tp", int(cm[1, 1]), threshold),
        ]
    )

    rows.extend(ranking_metrics(y_true, y_score, split, model_name, threshold, config))
    return rows


def ranking_metrics(
    y_true: pd.Series,
    y_score: np.ndarray,
    split: str,
    model_name: str,
    threshold: float,
    config: Config,
) -> list[dict[str, Any]]:
    """Decision-support ranking metrics for top-risk prioritisation."""

    rows: list[dict[str, Any]] = []
    y_true_arr = np.asarray(y_true).astype(int)
    total_positives = y_true_arr.sum()
    order = np.argsort(-np.asarray(y_score))

    for pct in config.top_percentiles:
        n = max(1, math.ceil(len(y_true_arr) * pct))
        captured = y_true_arr[order[:n]].sum()
        recall_at_pct = captured / total_positives if total_positives else np.nan
        precision_at_pct = captured / n if n else np.nan
        lift = precision_at_pct / (total_positives / len(y_true_arr)) if total_positives else np.nan
        rows.append(metric_row("classification", model_name, split, f"recall_captured_top_{int(pct*100)}pct_risk", recall_at_pct, threshold))
        rows.append(metric_row("classification", model_name, split, f"precision_top_{int(pct*100)}pct_risk", precision_at_pct, threshold))
        rows.append(metric_row("classification", model_name, split, f"lift_top_{int(pct*100)}pct_risk", lift, threshold))

    for n in config.top_n_tasks:
        top_n = min(n, len(y_true_arr))
        captured = y_true_arr[order[:top_n]].sum() if top_n else 0
        captured_pct = captured / total_positives if total_positives else np.nan
        precision = captured / top_n if top_n else np.nan
        rows.append(metric_row("classification", model_name, split, f"pct_true_slips_captured_top_{n}_tasks", captured_pct, threshold))
        rows.append(metric_row("classification", model_name, split, f"precision_at_top_{n}_tasks", precision, threshold))
    return rows


def regression_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    split: str,
    model_name: str,
) -> list[dict[str, Any]]:
    """Compute regression metrics, including non-zero slip performance."""

    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    y_true_arr = np.asarray(y_true, dtype=float)
    rows = [
        metric_row("regression", model_name, split, "mae", mean_absolute_error(y_true_arr, y_pred), np.nan),
        metric_row("regression", model_name, split, "rmse", float(np.sqrt(mean_squared_error(y_true_arr, y_pred))), np.nan),
        metric_row("regression", model_name, split, "r2", r2_score(y_true_arr, y_pred) if len(y_true_arr) > 1 else np.nan, np.nan),
    ]

    non_zero = y_true_arr > 0
    if non_zero.any():
        rows.extend(
            [
                metric_row("regression", model_name, split, "mae_nonzero_actual_slip", mean_absolute_error(y_true_arr[non_zero], y_pred[non_zero]), np.nan),
                metric_row("regression", model_name, split, "rmse_nonzero_actual_slip", float(np.sqrt(mean_squared_error(y_true_arr[non_zero], y_pred[non_zero]))), np.nan),
            ]
        )

    order_pred = np.argsort(-y_pred)
    top_decile = max(1, math.ceil(0.10 * len(y_true_arr)))
    actual_large_threshold = np.nanpercentile(y_true_arr, 80) if len(y_true_arr) else np.nan
    large_actual = y_true_arr >= actual_large_threshold
    captured_large = large_actual[order_pred[:top_decile]].sum() / large_actual.sum() if large_actual.sum() else np.nan
    rows.append(metric_row("regression", model_name, split, "large_slip_recall_top_10pct_predicted_size", captured_large, np.nan))
    return rows


def metric_row(
    model_type: str,
    model_name: str,
    split: str,
    metric_name: str,
    metric_value: Any,
    threshold: Any,
    selected_best_model: bool = False,
) -> dict[str, Any]:
    """Return a normalised model metrics record."""

    return {
        "model_type": model_type,
        "model_name": model_name,
        "split": split,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "chosen_threshold": threshold,
        "selected_best_model": selected_best_model,
    }


def get_labelled_eval_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use rows with at least one future snapshot for supervised evaluation.

    P12-style terminal rows are still scored for current-state outputs, but
    they are not used for evaluation because future movement is unobserved.
    """

    return df.loc[df["has_future_snapshot"]].copy()


def tune_classifiers(
    splits: dict[str, pd.DataFrame],
    numeric_features: list[str],
    categorical_features: list[str],
    feature_cols: list[str],
    config: Config,
) -> tuple[Pipeline, str, float, pd.DataFrame]:
    """Train and lightly tune Logistic Regression and HistGradientBoostingClassifier."""

    train = get_labelled_eval_frame(splits["train"])
    validation = get_labelled_eval_frame(splits["validation"])
    if train.empty or validation.empty:
        raise ValueError("Train/validation split has no labelled rows after future-snapshot filtering.")

    candidates: list[tuple[str, Pipeline]] = []
    for c in [0.5, 1.0, 2.0]:
        for class_weight in ["balanced", None]:
            candidates.append(
                (
                    f"logistic_regression_C{c}_cw{class_weight}",
                    Pipeline(
                        steps=[
                            ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                            (
                                "model",
                                LogisticRegression(
                                    C=c,
                                    class_weight=class_weight,
                                    max_iter=2000,
                                    solver="lbfgs",
                                    random_state=config.random_state,
                                ),
                            ),
                        ]
                    ),
                )
            )

    for learning_rate in [0.03, 0.07]:
        for max_leaf_nodes in [15, 31]:
            candidates.append(
                (
                    f"hist_gradient_boosting_lr{learning_rate}_leaf{max_leaf_nodes}",
                    Pipeline(
                        steps=[
                            ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                            (
                                "model",
                                HistGradientBoostingClassifier(
                                    learning_rate=learning_rate,
                                    max_leaf_nodes=max_leaf_nodes,
                                    max_iter=250,
                                    l2_regularization=0.05,
                                    random_state=config.random_state,
                                ),
                            ),
                        ]
                    ),
                )
            )

    if config.include_random_forest_classifier_challenger:
        for max_depth in [6, 8]:
            for min_leaf in [3, 5]:
                candidates.append(
                    (
                        f"random_forest_classifier_depth{max_depth}_leaf{min_leaf}",
                        build_random_forest_classifier_pipeline(
                            numeric_features,
                            categorical_features,
                            config,
                            max_depth=max_depth,
                            min_samples_leaf=min_leaf,
                        ),
                    )
                )

    results: list[dict[str, Any]] = []
    best_score = -np.inf
    best_pipeline: Pipeline | None = None
    best_name = ""
    best_threshold = 0.50

    X_train, y_train = train[feature_cols], train[config.target_class_col]
    X_val, y_val = validation[feature_cols], validation[config.target_class_col]

    for name, pipeline in candidates:
        model = clone(pipeline)
        model.fit(X_train, y_train)
        val_scores = model.predict_proba(X_val)[:, 1]
        threshold = choose_threshold(y_val, val_scores)
        val_pr_auc = safe_average_precision(y_val, val_scores)
        val_top20_recall = [
            r
            for r in ranking_metrics(y_val, val_scores, "validation", name, threshold, config)
            if r["metric_name"] == "recall_captured_top_20pct_risk"
        ][0]["metric_value"]

        explainability_bonus = 0.02 if name.startswith("logistic_regression") else 0.0
        score = np.nan_to_num(val_pr_auc, nan=0.0) + 0.10 * np.nan_to_num(val_top20_recall, nan=0.0) + explainability_bonus
        results.append(
            {
                "model_name": name,
                "validation_pr_auc": val_pr_auc,
                "validation_top20_recall": val_top20_recall,
                "chosen_threshold": threshold,
                "selection_score": score,
            }
        )

        if score > best_score:
            best_score = score
            best_pipeline = model
            best_name = name
            best_threshold = threshold

    assert best_pipeline is not None
    return best_pipeline, best_name, best_threshold, pd.DataFrame(results)


def tune_regressors(
    splits: dict[str, pd.DataFrame],
    numeric_features: list[str],
    categorical_features: list[str],
    feature_cols: list[str],
    config: Config,
) -> tuple[Pipeline, str, pd.DataFrame]:
    """Train and lightly tune linear and gradient boosting regressors."""

    train = get_labelled_eval_frame(splits["train"])
    validation = get_labelled_eval_frame(splits["validation"])
    if train.empty or validation.empty:
        raise ValueError("Train/validation split has no labelled rows after future-snapshot filtering.")

    candidates: list[tuple[str, Pipeline]] = []
    for alpha in [0.5, 1.0, 3.0]:
        candidates.append(
            (
                f"ridge_alpha{alpha}",
                Pipeline(
                    steps=[
                        ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                        ("model", Ridge(alpha=alpha, random_state=config.random_state)),
                    ]
                ),
            )
        )
    for alpha in [0.001, 0.01]:
        candidates.append(
            (
                f"elasticnet_alpha{alpha}",
                Pipeline(
                    steps=[
                        ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
                        ("model", ElasticNet(alpha=alpha, l1_ratio=0.20, max_iter=3000, random_state=config.random_state)),
                    ]
                ),
            )
        )
    for learning_rate in [0.03, 0.07]:
        for max_leaf_nodes in [15, 31]:
            candidates.append(
                (
                    f"hgb_regressor_lr{learning_rate}_leaf{max_leaf_nodes}",
                    Pipeline(
                        steps=[
                            ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                            (
                                "model",
                                HistGradientBoostingRegressor(
                                    learning_rate=learning_rate,
                                    max_leaf_nodes=max_leaf_nodes,
                                    max_iter=250,
                                    l2_regularization=0.05,
                                    random_state=config.random_state,
                                ),
                            ),
                        ]
                    ),
                )
            )
    for max_depth in [6, 10]:
        candidates.append(
            (
                f"random_forest_regressor_depth{max_depth}",
                Pipeline(
                    steps=[
                        ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                        (
                            "model",
                            RandomForestRegressor(
                                n_estimators=300,
                                max_depth=max_depth,
                                min_samples_leaf=3,
                                random_state=config.random_state,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
            )
        )
    candidates.append(
        (
            "gradient_boosting_regressor",
            Pipeline(
                steps=[
                    ("preprocess", make_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
                    ("model", GradientBoostingRegressor(random_state=config.random_state)),
                ]
            ),
        )
    )

    X_train, y_train = train[feature_cols], train[config.target_reg_col]
    X_val, y_val = validation[feature_cols], validation[config.target_reg_col]

    results: list[dict[str, Any]] = []
    best_score = np.inf
    best_pipeline: Pipeline | None = None
    best_name = ""

    for name, pipeline in candidates:
        model = clone(pipeline)
        model.fit(X_train, y_train)
        val_pred = np.clip(model.predict(X_val), 0, None)
        mae = mean_absolute_error(y_val, val_pred)
        rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        order = np.argsort(-val_pred)
        top_20_pct = max(1, math.ceil(len(val_pred) * 0.20))
        nonzero_recall = (np.asarray(y_val)[order[:top_20_pct]] > 0).sum() / max((np.asarray(y_val) > 0).sum(), 1)
        interpretability_bonus = -0.05 if name.startswith(("ridge", "elasticnet")) else 0.0
        score = mae - 0.10 * nonzero_recall + interpretability_bonus
        results.append(
            {
                "model_name": name,
                "validation_mae": mae,
                "validation_rmse": rmse,
                "validation_nonzero_recall_top20pct": nonzero_recall,
                "selection_score": score,
            }
        )
        if score < best_score:
            best_score = score
            best_pipeline = model
            best_name = name

    assert best_pipeline is not None
    return best_pipeline, best_name, pd.DataFrame(results)


def evaluate_selected_models(
    classifier: Pipeline,
    classifier_name: str,
    classifier_threshold: float,
    regressor: Pipeline,
    regressor_name: str,
    splits: dict[str, pd.DataFrame],
    feature_cols: list[str],
    config: Config,
) -> pd.DataFrame:
    """Evaluate chosen classification and regression models on all splits."""

    metrics_rows: list[dict[str, Any]] = []
    for split_name, split_df in splits.items():
        labelled = get_labelled_eval_frame(split_df)
        if labelled.empty:
            continue
        X = labelled[feature_cols]
        y_class = labelled[config.target_class_col]
        class_scores = classifier.predict_proba(X)[:, 1]
        class_rows = classification_metrics(y_class, class_scores, split_name, classifier_name, classifier_threshold, config)
        for row in class_rows:
            row["selected_best_model"] = True
        metrics_rows.extend(class_rows)

        y_reg = labelled[config.target_reg_col]
        reg_pred = np.clip(regressor.predict(X), 0, None)
        reg_rows = regression_metrics(y_reg, reg_pred, split_name, regressor_name)
        for row in reg_rows:
            row["selected_best_model"] = True
        metrics_rows.extend(reg_rows)

    return pd.DataFrame(metrics_rows)


# ## Explainability and recommendations
# 
# Global and local explanations are translated into practical recommendations, owner roles, action priorities, and plain-language forecast-credibility notes.
# 

# In[ ]:


def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Get feature names after preprocessing where available."""

    preprocessor = pipeline.named_steps["preprocess"]
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return []


def global_feature_importance(
    pipeline: Pipeline,
    model_name: str,
    validation: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    config: Config,
) -> pd.DataFrame:
    """Create global feature importance for the selected classifier."""

    model = pipeline.named_steps["model"]
    transformed_names = get_transformed_feature_names(pipeline)
    rows: list[dict[str, Any]] = []

    if hasattr(model, "coef_") and transformed_names:
        coef = model.coef_[0]
        for name, value in zip(transformed_names, coef):
            rows.append({"model_name": model_name, "feature": name, "importance": abs(value), "signed_value": value, "method": "linear_coefficient"})
        return pd.DataFrame(rows).sort_values("importance", ascending=False)

    labelled = get_labelled_eval_frame(validation)
    if not labelled.empty:
        result = permutation_importance(
            pipeline,
            labelled[feature_cols],
            labelled[target_col],
            scoring="average_precision",
            n_repeats=10,
            random_state=config.random_state,
        )
        for feature, importance, std in zip(feature_cols, result.importances_mean, result.importances_std):
            rows.append(
                {
                    "model_name": model_name,
                    "feature": feature,
                    "importance": importance,
                    "signed_value": importance,
                    "importance_std": std,
                    "method": "permutation_pr_auc",
                }
            )
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def local_linear_drivers(pipeline: Pipeline, X: pd.DataFrame, max_rows: int | None = None) -> pd.Series:
    """
    Generate top local drivers for linear classifiers by multiplying transformed
    feature values by logistic coefficients.
    """

    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return pd.Series([""] * len(X), index=X.index)

    transformer = pipeline.named_steps["preprocess"]
    Xt = transformer.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    coef = model.coef_[0]
    feature_names = get_transformed_feature_names(pipeline)
    if not feature_names:
        return pd.Series([""] * len(X), index=X.index)

    if max_rows is not None:
        row_indices = list(range(min(max_rows, len(X))))
    else:
        row_indices = list(range(len(X)))

    explanations = []
    for i in row_indices:
        contributions = Xt[i] * coef
        top_idx = np.argsort(-contributions)[:3]
        drivers = []
        for idx in top_idx:
            if contributions[idx] <= 0:
                continue
            drivers.append(f"{clean_feature_name(feature_names[idx])} ({contributions[idx]:.2f})")
        explanations.append("; ".join(drivers) if drivers else "No strong positive model driver")

    if max_rows is not None and max_rows < len(X):
        explanations.extend([""] * (len(X) - max_rows))
    return pd.Series(explanations, index=X.index)


def clean_feature_name(name: str) -> str:
    """Make transformed sklearn feature names easier to read."""

    for prefix in ["num__", "cat__"]:
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name.replace("_", " ")


def business_driver_fallback(row: pd.Series) -> str:
    """Transparent business-rule local explanation fallback."""

    drivers: list[str] = []
    if row.get("negative_float_flag", 0) == 1:
        drivers.append("negative float")
    if row.get("remaining_hours_per_day_left", 0) >= CONFIG.remaining_effort_pressure_threshold:
        drivers.append("high remaining effort for time left")
    if row.get("prior_later_moves_count", 0) >= 2:
        drivers.append("repeated prior forecast slips")
    if row.get("cumulative_prior_forecast_drift_days", 0) >= 14:
        drivers.append("material prior forecast drift")
    if row.get("programme_archetype", "") in ["repeated slippage", "volatile replanning", "gradual drift"]:
        drivers.append(f"programme {row.get('programme_archetype')}")
    if row.get("workcentre_archetype_rule", "") in ["overloaded", "chronically constrained", "inconsistent"]:
        drivers.append(f"work centre {row.get('workcentre_archetype_rule')}")
    if row.get("committed_task_in_overloaded_workcentre", 0) == 1:
        drivers.append("committed task in overloaded work centre")
    return "; ".join(drivers[:3]) if drivers else "low visible behavioural pressure"


def risk_band(probability: float, config: Config) -> str:
    """Convert risk probability to a business-friendly risk band."""

    if probability >= config.high_risk_threshold:
        return "High"
    if probability >= config.medium_risk_threshold:
        return "Medium"
    return "Low"


def make_recommendation(row: pd.Series, config: Config) -> str:
    """Rule-based recommendation engine for task-level actions."""

    band = row.get("risk_band", "Low")
    slip_days = row.get("predicted_future_slip_size_days", 0)
    committed = bool(row.get("is_committed", False))
    programme = row.get("programme_archetype", "")
    wc = row.get("workcentre_archetype_rule", "")
    negative_float = row.get("negative_float_flag", 0) == 1
    effort_pressure = row.get("remaining_hours_per_day_left", 0) >= config.remaining_effort_pressure_threshold
    overloaded = wc in ["overloaded", "chronically constrained"]

    if band == "High" and committed and overloaded:
        return "Protect this committed task by reprioritising lower-priority work in the constrained work centre."
    if band == "High" and programme in ["repeated slippage", "volatile replanning"]:
        return "Escalate the programme because repeated forecast drift suggests weak planning credibility."
    if band in ["High", "Medium"] and effort_pressure:
        return "Review task breakdown, logic, and resourcing because remaining effort is high for the time available."
    if band in ["High", "Medium"] and overloaded:
        return "Rebalance load away from the overloaded work centre or add short-term capacity cover."
    if band in ["High", "Medium"] and negative_float:
        return "Review recovery plan because negative float leaves little schedule protection."
    if slip_days >= config.expected_slip_escalation_days:
        return "Validate the forecast with the delivery lead and prepare a mitigation plan for a material slip."
    if band == "Medium":
        return "Monitor closely and confirm near-term milestones because risk is emerging but may still be recoverable."
    return "Monitor through normal controls; no escalation recommended from current indicators."


def recommendation_type(row: pd.Series, config: Config) -> str:
    """Classify the recommended action into a Power BI-friendly action type."""

    band = row.get("risk_band", "Low")
    committed = bool(row.get("is_committed", False))
    slip_days = row.get("predicted_future_slip_size_days", 0)
    programme = row.get("programme_archetype", "")
    wc = row.get("workcentre_archetype_rule", "")
    negative_float = row.get("negative_float_flag", 0) == 1
    effort_pressure = row.get("remaining_hours_per_day_left", 0) >= config.remaining_effort_pressure_threshold
    overloaded = wc in ["overloaded", "chronically constrained"]

    if band == "High" and committed and overloaded:
        return "Protect committed work"
    if band == "High" and programme in ["repeated slippage", "volatile replanning"]:
        return "Escalate programme"
    if band in ["High", "Medium"] and effort_pressure:
        return "Review task plan"
    if band in ["High", "Medium"] and overloaded:
        return "Rebalance capacity"
    if band in ["High", "Medium"] and negative_float:
        return "Review recovery plan"
    if slip_days >= config.expected_slip_escalation_days:
        return "Validate forecast"
    if band == "Medium":
        return "Monitor"
    return "Normal controls"


def recommendation_owner_role(action_type: str) -> str:
    """Map action types to the role most likely to own the next intervention."""

    owner_map = {
        "Protect committed work": "Delivery Lead",
        "Escalate programme": "Programme Manager",
        "Review task plan": "Planner",
        "Rebalance capacity": "Work Centre Lead",
        "Review recovery plan": "Project Controls",
        "Validate forecast": "Planner",
        "Monitor": "Planner",
        "Normal controls": "Planner",
    }
    return owner_map.get(action_type, "Planner")


def action_priority(row: pd.Series, config: Config) -> tuple[int, str]:
    """Return an action priority rank and label for operational triage."""

    band = row.get("risk_band", "Low")
    committed = bool(row.get("is_committed", False))
    slip_days = row.get("predicted_future_slip_size_days", 0)
    action_type = row.get("recommendation_type", "")
    urgent_type = action_type in ["Protect committed work", "Escalate programme", "Rebalance capacity"]

    if band == "High" and (committed or urgent_type or slip_days >= config.expected_slip_escalation_days):
        return 1, "1 - Act now"
    if band == "High":
        return 2, "2 - Review this period"
    if band == "Medium":
        return 3, "3 - Monitor closely"
    return 4, "4 - Normal controls"


def action_status(priority_rank: int) -> str:
    """Create a simple action status for report filtering."""

    if priority_rank <= 2:
        return "Open action"
    if priority_rank == 3:
        return "Monitor"
    return "No escalation"


def combined_behaviour_diagnosis(row: pd.Series) -> str:
    """Summarise the combined programme/work-centre pattern behind the risk."""

    programme = row.get("programme_archetype", "")
    wc = row.get("workcentre_archetype_rule", "")
    if programme in ["repeated slippage", "volatile replanning"] and wc in ["overloaded", "chronically constrained"]:
        return "Highest concern: plan drift plus delivery constraint"
    if programme in ["repeated slippage", "volatile replanning", "gradual drift"] and wc == "reliable delivery":
        return "Planning credibility issue"
    if programme == "stable planning" and wc in ["overloaded", "chronically constrained"]:
        return "Delivery capacity pressure"
    if programme == "late recovery" and wc in ["improving", "reliable delivery"]:
        return "Recovery to monitor"
    if programme == "stable planning" and wc == "reliable delivery":
        return "Low concern pattern"
    return "Mixed signals: review locally"


def risk_interpretation(row: pd.Series) -> str:
    """Plain-language guardrail for stakeholders reading the model output."""

    band = row.get("risk_band", "Low")
    probability = row.get("predicted_future_slip_probability", 0)
    if band == "High":
        return f"High forecast-credibility risk: {probability:.0%} probability that this snapshot forecast moves later."
    if band == "Medium":
        return f"Emerging forecast-credibility risk: {probability:.0%} probability that this snapshot forecast moves later."
    return f"Lower forecast-credibility risk: {probability:.0%} probability that this snapshot forecast moves later."


def score_all_open_tasks(
    classifier: Pipeline,
    classifier_name: str,
    classifier_threshold: float,
    regressor: Pipeline,
    regressor_name: str,
    model_scope: pd.DataFrame,
    feature_cols: list[str],
    config: Config,
) -> pd.DataFrame:
    """Score all open non-deleted task snapshots and add explanations/recommendations."""

    scored = model_scope.copy()
    X = scored[feature_cols]
    scored["classification_model_name"] = classifier_name
    scored["regression_model_name"] = regressor_name
    scored["predicted_future_slip_probability"] = classifier.predict_proba(X)[:, 1]
    scored["classification_risk_score"] = scored["predicted_future_slip_probability"]
    scored["predicted_future_slip_class"] = (scored["predicted_future_slip_probability"] >= classifier_threshold).astype(int)
    scored["predicted_future_slip_size_days"] = np.clip(regressor.predict(X), 0, None)
    scored["risk_band"] = scored["predicted_future_slip_probability"].map(lambda p: risk_band(p, config))

    local = local_linear_drivers(classifier, X)
    fallback = scored.apply(business_driver_fallback, axis=1)
    scored["top_3_risk_drivers"] = np.where(local.str.len().fillna(0).gt(0), local, fallback)
    scored["recommendation"] = scored.apply(lambda row: make_recommendation(row, config), axis=1)
    scored["recommendation_type"] = scored.apply(lambda row: recommendation_type(row, config), axis=1)
    scored["owner_role"] = scored["recommendation_type"].map(recommendation_owner_role)
    priority = scored.apply(lambda row: action_priority(row, config), axis=1)
    scored["action_priority_rank"] = priority.map(lambda value: value[0])
    scored["action_priority"] = priority.map(lambda value: value[1])
    scored["action_status"] = scored["action_priority_rank"].map(action_status)
    scored["combined_behaviour_diagnosis"] = scored.apply(combined_behaviour_diagnosis, axis=1)
    scored["risk_interpretation"] = scored.apply(risk_interpretation, axis=1)
    scored["model_output_note"] = (
        "Forecast-change decision support only: this is not a baseline lateness prediction and not a guaranteed outcome."
    )
    scored["label_known"] = scored["has_future_snapshot"]
    return scored


# ## Output tables
# 
# Power BI-ready outputs are assembled here: task-level scoring, programme and work-centre snapshots, executive summaries, model metrics, clustering summaries, a generated dictionary, report guide, and suggested relationships.
# 

# In[ ]:


def create_powerbi_outputs(
    scored_tasks: pd.DataFrame,
    programme_features: pd.DataFrame,
    workcentre_features: pd.DataFrame,
    model_metrics: pd.DataFrame,
    clustering_summary: pd.DataFrame,
    data_quality_checks: pd.DataFrame,
    dictionary_summary: pd.DataFrame,
    leakage_audit: pd.DataFrame,
    config: Config,
) -> dict[str, Path]:
    """Create and save all required Power BI-ready output tables."""

    config.output_dir.mkdir(parents=True, exist_ok=True)

    # Column whitelist for the task-level table; this keeps Power BI outputs stable even if extra features exist.
    task_cols = [
        config.activity_id_col,
        "Activity Description",
        config.snapshot_ap_col,
        config.programme_col,
        "P6 Level 3 Org",
        "P6 Level 4 Org",
        config.dbu_col,
        config.cost_centre_col,
        config.workcentre_col,
        "RR CAF Status",
        "RR Scope On Contract",
        "P6 Task Type",
        "Row Selection Code",
        config.baseline_finish_date_col,
        config.snapshot_forecast_date_col,
        config.snapshot_forecast_ap_col,
        "Remaining Hours",
        "Total Float Live",
        "is_committed",
        "classification_risk_score",
        "predicted_future_slip_probability",
        "predicted_future_slip_size_days",
        "predicted_future_slip_class",
        "risk_band",
        config.target_class_col,
        config.target_reg_col,
        "label_known",
        "top_3_risk_drivers",
        "programme_archetype",
        "programme_archetype_confidence",
        "programme_archetype_reason",
        "workcentre_archetype_rule",
        "workcentre_archetype_confidence",
        "workcentre_archetype_reason",
        "programme_cluster",
        "workcentre_cluster",
        "combined_behaviour_diagnosis",
        "risk_interpretation",
        "model_output_note",
        "recommendation_type",
        "owner_role",
        "action_priority_rank",
        "action_priority",
        "action_status",
        "recommendation",
    ]
    # Only select columns that actually exist, so optional fields do not break export generation.
    task_snapshot_scored = scored_tasks[[col for col in task_cols if col in scored_tasks.columns]].copy()

    # Aggregate scored task risk back up to programme and work-centre views for report pages.
    programme_out = add_risky_task_counts_to_programmes(scored_tasks, programme_features, config)
    workcentre_out = add_risky_task_counts_to_workcentres(scored_tasks, workcentre_features, config)
    # Add relationship keys after aggregation so Power BI can join facts and dimensions consistently.
    task_snapshot_scored, programme_out, workcentre_out = add_powerbi_relationship_keys(
        task_snapshot_scored,
        programme_out,
        workcentre_out,
        config,
    )
    # Supporting report assets explain the model, data, relationships, and assumptions to end users.
    executive_summary = create_executive_summary(scored_tasks, programme_out, workcentre_out, config)
    generated_dictionary = create_generated_data_dictionary(dictionary_summary, leakage_audit)
    report_guide = create_powerbi_report_guide()
    relationships = create_powerbi_relationships(config)

    outputs = {
        "task_snapshot_scored.csv": task_snapshot_scored,
        "programme_snapshot_features.csv": programme_out,
        "workcentre_snapshot_features.csv": workcentre_out,
        "executive_summary_snapshot.csv": executive_summary,
        "model_metrics.csv": model_metrics,
        "clustering_summary.csv": clustering_summary,
        "data_quality_checks.csv": data_quality_checks,
        "data_dictionary_generated.csv": generated_dictionary,
        "powerbi_report_guide.csv": report_guide,
        "powerbi_relationships.csv": relationships,
    }

    paths: dict[str, Path] = {}
    for filename, df in outputs.items():
        path = config.output_dir / filename
        df.to_csv(path, index=False)
        paths[filename] = path
    diagram_path = config.output_dir / "powerbi_relationship_diagram.md"
    diagram_path.write_text(create_powerbi_relationship_diagram(config), encoding="utf-8")
    paths["powerbi_relationship_diagram.md"] = diagram_path
    return paths


def add_risky_task_counts_to_programmes(
    scored_tasks: pd.DataFrame,
    programme_features: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Add scored-task counts to programme snapshot features."""

    high_risk = scored_tasks["risk_band"].eq("High")
    counts = (
        scored_tasks.assign(
            high_risk_task_count=high_risk.astype(int),
            committed_task_at_risk_count=(high_risk & scored_tasks["is_committed"]).astype(int),
        )
        .groupby([config.snapshot_ap_col, config.programme_col], dropna=False)
        .agg(
            scored_open_task_count=(config.activity_id_col, "size"),
            high_risk_task_count=("high_risk_task_count", "sum"),
            committed_task_at_risk_count=("committed_task_at_risk_count", "sum"),
            avg_predicted_slip_probability=("predicted_future_slip_probability", "mean"),
            avg_predicted_slip_size_days=("predicted_future_slip_size_days", "mean"),
        )
        .reset_index()
    )
    return programme_features.merge(counts, on=[config.snapshot_ap_col, config.programme_col], how="left").fillna(
        {
            "scored_open_task_count": 0,
            "high_risk_task_count": 0,
            "committed_task_at_risk_count": 0,
            "avg_predicted_slip_probability": 0,
            "avg_predicted_slip_size_days": 0,
        }
    )


def add_risky_task_counts_to_workcentres(
    scored_tasks: pd.DataFrame,
    workcentre_features: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Add scored-task counts to work-centre snapshot features."""

    keys = [config.snapshot_ap_col, config.dbu_col, config.cost_centre_col, config.workcentre_col]
    high_risk = scored_tasks["risk_band"].eq("High")
    counts = (
        scored_tasks.assign(
            high_risk_task_count=high_risk.astype(int),
            committed_task_at_risk_count=(high_risk & scored_tasks["is_committed"]).astype(int),
        )
        .groupby(keys, dropna=False)
        .agg(
            scored_open_task_count=(config.activity_id_col, "size"),
            high_risk_task_count=("high_risk_task_count", "sum"),
            committed_task_at_risk_count=("committed_task_at_risk_count", "sum"),
            avg_predicted_slip_probability=("predicted_future_slip_probability", "mean"),
            avg_predicted_slip_size_days=("predicted_future_slip_size_days", "mean"),
        )
        .reset_index()
    )
    return workcentre_features.merge(counts, on=keys, how="left").fillna(
        {
            "scored_open_task_count": 0,
            "high_risk_task_count": 0,
            "committed_task_at_risk_count": 0,
            "avg_predicted_slip_probability": 0,
            "avg_predicted_slip_size_days": 0,
        }
    )


def create_executive_summary(
    scored_tasks: pd.DataFrame,
    programme_features: pd.DataFrame,
    workcentre_features: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Create one executive summary row per snapshot."""

    rows: list[dict[str, Any]] = []
    for snapshot_ap, tasks in scored_tasks.groupby(config.snapshot_ap_col):
        high_risk = tasks["risk_band"].eq("High")
        medium_or_high = tasks["risk_band"].isin(["High", "Medium"])
        open_actions = tasks["action_status"].eq("Open action") if "action_status" in tasks else high_risk
        committed_count = int(tasks["is_committed"].sum())
        committed_at_risk_count = int((high_risk & tasks["is_committed"]).sum())
        programmes = programme_features.loc[programme_features[config.snapshot_ap_col].eq(snapshot_ap)].copy()
        workcentres = workcentre_features.loc[workcentre_features[config.snapshot_ap_col].eq(snapshot_ap)].copy()

        major_hotspots = (
            tasks.loc[high_risk]
            .groupby(config.programme_col)[config.activity_id_col]
            .count()
            .sort_values(ascending=False)
            .head(3)
        )
        pressured_wc = (
            workcentres.sort_values("workcentre_pressure_score", ascending=False)[config.workcentre_col].head(3).tolist()
            if "workcentre_pressure_score" in workcentres
            else []
        )
        least_credible_programmes = (
            programmes.sort_values(["planning_stability_score", "programme_volatility_score"], ascending=[True, False])[config.programme_col]
            .head(3)
            .tolist()
            if "planning_stability_score" in programmes
            else []
        )
        action_mix = (
            tasks.groupby("recommendation_type")[config.activity_id_col]
            .count()
            .sort_values(ascending=False)
            .head(4)
            if "recommendation_type" in tasks
            else pd.Series(dtype=float)
        )
        next_best_actions = (
            tasks.loc[open_actions]
            .sort_values(["action_priority_rank", "predicted_future_slip_probability", "predicted_future_slip_size_days"], ascending=[True, False, False])
            .head(3)
            if "action_priority_rank" in tasks
            else tasks.loc[high_risk].sort_values("predicted_future_slip_probability", ascending=False).head(3)
        )
        top_actions = "; ".join(
            [
                f"{row[config.activity_id_col]}: {row.get('recommendation_type', 'Review')} ({row.get('owner_role', 'Planner')})"
                for _, row in next_best_actions.iterrows()
            ]
        )

        rows.append(
            {
                config.snapshot_ap_col: snapshot_ap,
                "overall_open_tasks": len(tasks),
                "high_risk_tasks": int(high_risk.sum()),
                "medium_or_high_risk_tasks": int(medium_or_high.sum()),
                "committed_tasks_at_risk": committed_at_risk_count,
                "open_actions": int(open_actions.sum()),
                "high_risk_rate": float(high_risk.mean()) if len(tasks) else 0.0,
                "committed_at_risk_rate": committed_at_risk_count / committed_count if committed_count else 0.0,
                "major_hotspots": "; ".join([f"{idx}: {val}" for idx, val in major_hotspots.items()]),
                "most_pressured_work_centres": "; ".join(pressured_wc),
                "least_credible_programmes": "; ".join(least_credible_programmes),
                "priority_actions": top_actions,
                "action_mix": "; ".join([f"{idx}: {val}" for idx, val in action_mix.items()]),
                "avg_predicted_slip_probability": tasks["predicted_future_slip_probability"].mean(),
                "avg_predicted_slip_size_days": tasks["predicted_future_slip_size_days"].mean(),
                "executive_readout": (
                    f"{int(high_risk.sum())} high-risk forecast movements, "
                    f"{committed_at_risk_count} committed tasks at risk, "
                    f"{int(open_actions.sum())} open actions."
                ),
                "model_output_note": (
                    "Forecast-change decision support only: high risk means the snapshot forecast is likely to move later, "
                    "not that the task is necessarily late to baseline."
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(config.snapshot_ap_col, key=lambda s: s.map(parse_ap_code))


def create_powerbi_report_guide() -> pd.DataFrame:
    """Create a short guide table that explains how each report page should be read."""

    rows = [
        {
            "page_name": "Executive Summary",
            "primary_question": "Where should senior leaders focus first?",
            "recommended_visuals": "KPI cards, high-risk trend, committed work at risk, top hotspots, priority actions.",
            "decision": "Escalate the few programmes/work centres where forecast credibility and committed exposure overlap.",
            "interpretation_note": "High risk means likely future forecast movement, not guaranteed baseline lateness.",
        },
        {
            "page_name": "Programme Planning View",
            "primary_question": "Which programmes are planning credibly and which are drifting?",
            "recommended_visuals": "Programme archetype mix, planning stability, volatility, drift and high-risk task counts.",
            "decision": "Challenge repeated slippage or volatile replanning; monitor credible recovery separately from unmanaged drift.",
            "interpretation_note": "Programme archetypes are transparent behavioural rules, supported by clustering as a secondary lens.",
        },
        {
            "page_name": "Work Centre Delivery View",
            "primary_question": "Which work centres are stable, overloaded, or inconsistent?",
            "recommended_visuals": "Demand-capacity heatmap, utilisation trend, overload flags, pressure score, risky task counts.",
            "decision": "Rebalance load or add short-term cover where pressure threatens committed or high-risk work.",
            "interpretation_note": "Work-centre pressure explains execution conditions; it is not by itself proof of task slippage.",
        },
        {
            "page_name": "Task Confidence Explainer",
            "primary_question": "Which open tasks are most likely to slip further and why?",
            "recommended_visuals": "Ranked task table, probability, expected slip days, top drivers, recommendation and owner.",
            "decision": "Prioritise act-now items, then review medium-risk tasks with large predicted slip exposure.",
            "interpretation_note": "Predictions use only information available at the snapshot and exclude Activity ID from model features.",
        },
        {
            "page_name": "Recommendation View",
            "primary_question": "What action should happen next and who should own it?",
            "recommended_visuals": "Action queue, recommendation type, owner role, priority, action status and hotspot matrix.",
            "decision": "Convert insight into an owner-led queue: protect, rebalance, escalate, review, validate or monitor.",
            "interpretation_note": "Recommendations are decision support and should be confirmed with operational context before action.",
        },
        {
            "page_name": "Combined Behaviour Diagnosis",
            "primary_question": "Is the risk mainly a planning credibility issue, a delivery pressure issue, or both?",
            "recommended_visuals": "Programme archetype by work-centre archetype matrix, observed slip rate and latest risk exposure.",
            "decision": "Use the combined pattern to route intervention to planning discipline, capacity management, or both.",
            "interpretation_note": "This is the product thesis: delivery risk comes from the interaction of task, programme and work centre signals.",
        },
        {
            "page_name": "Clustering & Outlier Layer",
            "primary_question": "Do unsupervised patterns reveal unusual programmes or work centres worth investigating?",
            "recommended_visuals": "Programme and work-centre cluster scatterplots, cluster counts, archetype-by-cluster heatmaps, and outlier table.",
            "decision": "Use clusters as a secondary storytelling lens to challenge or confirm the rule-based archetypes.",
            "interpretation_note": "Clusters and outliers support investigation only; they do not replace the supervised risk score or transparent archetype rules.",
        },
    ]
    return pd.DataFrame(rows)


def create_powerbi_relationships(config: Config) -> pd.DataFrame:
    """Create a compact relationship guide for Power BI model building."""

    rows = [
        {
            "from_table": "executive_summary_snapshot",
            "from_column": config.snapshot_ap_col,
            "to_table": "task_snapshot_scored",
            "to_column": config.snapshot_ap_col,
            "relationship_type": "one-to-many",
            "cross_filter_direction": "single",
            "active": "yes",
            "purpose": "Use the executive snapshot row as high-level snapshot context for scored task detail.",
            "review_note": "Valid because executive_summary_snapshot has exactly one row per Snapshot AP.",
        },
        {
            "from_table": "programme_snapshot_features",
            "from_column": PROGRAMME_SNAPSHOT_KEY_COL,
            "to_table": "task_snapshot_scored",
            "to_column": PROGRAMME_SNAPSHOT_KEY_COL,
            "relationship_type": "one-to-many",
            "cross_filter_direction": "single",
            "active": "yes",
            "purpose": "Connect tasks to programme behaviour at the same snapshot.",
            "review_note": f"Use the materialised key built from {config.snapshot_ap_col} and {config.programme_col}; Power BI cannot relate on multiple columns directly.",
        },
        {
            "from_table": "workcentre_snapshot_features",
            "from_column": WORKCENTRE_SNAPSHOT_KEY_COL,
            "to_table": "task_snapshot_scored",
            "to_column": WORKCENTRE_SNAPSHOT_KEY_COL,
            "relationship_type": "one-to-many",
            "cross_filter_direction": "single",
            "active": "yes",
            "purpose": "Connect tasks to work-centre pressure at the same snapshot.",
            "review_note": f"Use the materialised key built from {config.snapshot_ap_col}, {config.dbu_col}, {config.cost_centre_col}, and {config.workcentre_col}.",
        },
        {
            "from_table": "clustering_summary",
            "from_column": "entity_type + cluster",
            "to_table": "programme_snapshot_features / workcentre_snapshot_features",
            "to_column": "entity-specific cluster label",
            "relationship_type": "disconnected reference",
            "cross_filter_direction": "none",
            "active": "no",
            "purpose": "Use cluster descriptions as tooltip or reference context; do not replace rule-based archetypes.",
            "review_note": "Keep disconnected: clustering_summary also contains model-selection rows and duplicate entity/cluster summaries.",
        },
        {
            "from_table": "model_metrics",
            "from_column": "model_type + split + metric_name",
            "to_table": "report pages",
            "to_column": "card or tooltip",
            "relationship_type": "disconnected reference",
            "cross_filter_direction": "none",
            "active": "no",
            "purpose": "Show model quality and ranking performance without filtering operational pages unexpectedly.",
            "review_note": "Use measures or filtered visuals rather than model relationships.",
        },
    ]
    return pd.DataFrame(rows)


def create_powerbi_relationship_diagram(config: Config) -> str:
    """Create a Mermaid relationship diagram for the generated Power BI model."""

    return f"""# Power BI Relationship Diagram

```mermaid
flowchart LR
    exec["executive_summary_snapshot<br/>1 row per Snapshot AP"]
    prog["programme_snapshot_features<br/>1 row per ProgrammeSnapshotKey"]
    work["workcentre_snapshot_features<br/>1 row per WorkCentreSnapshotKey"]
    task["task_snapshot_scored<br/>many rows per snapshot/programme/work centre"]
    cluster["clustering_summary<br/>disconnected reference"]
    metrics["model_metrics<br/>disconnected reference"]

    exec -- "1:* {config.snapshot_ap_col}<br/>active, single direction" --> task
    prog -- "1:* {PROGRAMME_SNAPSHOT_KEY_COL}<br/>active, single direction" --> task
    work -- "1:* {WORKCENTRE_SNAPSHOT_KEY_COL}<br/>active, single direction" --> task
    cluster -. "tooltip/reference only" .-> prog
    cluster -. "tooltip/reference only" .-> work
    metrics -. "cards/tooltips only" .-> task
```

## Relationship Notes

- Build Power BI relationships from the one-side tables into `task_snapshot_scored`.
- Use single-direction filtering to keep report pages predictable.
- `ProgrammeSnapshotKey` is built from `{config.snapshot_ap_col}` and `{config.programme_col}`.
- `WorkCentreSnapshotKey` is built from `{config.snapshot_ap_col}`, `{config.dbu_col}`, `{config.cost_centre_col}`, and `{config.workcentre_col}`.
- Keep `clustering_summary` and `model_metrics` disconnected; they are reference/interpretation tables, not operational filters.
"""


def create_generated_data_dictionary(dictionary_summary: pd.DataFrame, leakage_audit: pd.DataFrame) -> pd.DataFrame:
    """Create a concise generated dictionary for the Power BI output tables."""

    definitions = [
        ("task_snapshot_scored", "Activity ID", "Task identifier retained for reporting, never used as a model feature."),
        ("task_snapshot_scored", "Snapshot AP", "Accounting period of the rolling snapshot."),
        ("task_snapshot_scored", "predicted_future_slip_probability", "Predicted probability that the snapshot forecast finish will move later in a future snapshot."),
        ("task_snapshot_scored", "predicted_future_slip_size_days", "Predicted future forecast slip size in days."),
        ("task_snapshot_scored", "top_3_risk_drivers", "Local model or business-rule explanation drivers."),
        ("task_snapshot_scored", "recommendation", "Rule-based recommended action for planners or delivery leads."),
        ("task_snapshot_scored", "recommendation_type", "Action category used for Power BI filtering and action queues."),
        ("task_snapshot_scored", "owner_role", "Suggested role most likely to own the next action."),
        ("task_snapshot_scored", "action_priority", "Plain-language triage priority for the recommended action."),
        ("task_snapshot_scored", "action_status", "Operational status bucket: open action, monitor, or no escalation."),
        ("task_snapshot_scored", "combined_behaviour_diagnosis", "Human-readable diagnosis combining programme planning behaviour and work-centre delivery behaviour."),
        ("task_snapshot_scored", "risk_interpretation", "Plain-language interpretation of the risk probability as forecast-credibility risk."),
        ("task_snapshot_scored", "model_output_note", "Governance note clarifying that the score predicts future forecast movement, not guaranteed lateness."),
        ("task_snapshot_scored", PROGRAMME_SNAPSHOT_KEY_COL, "Materialised relationship key for joining scored tasks to programme snapshot features in Power BI."),
        ("task_snapshot_scored", WORKCENTRE_SNAPSHOT_KEY_COL, "Materialised relationship key for joining scored tasks to work-centre snapshot features in Power BI."),
        ("programme_snapshot_features", PROGRAMME_SNAPSHOT_KEY_COL, "Unique Power BI relationship key at snapshot and programme grain."),
        ("programme_snapshot_features", "programme_archetype", "Transparent rule-based programme planning behaviour segment."),
        ("programme_snapshot_features", "programme_archetype_confidence", "Confidence band from the points-based programme archetype rule engine."),
        ("programme_snapshot_features", "programme_archetype_reason", "Human-readable reasons behind the assigned programme archetype."),
        ("programme_snapshot_features", "programme_cluster", "Secondary KMeans cluster label for storytelling; not used by the supervised model."),
        ("workcentre_snapshot_features", WORKCENTRE_SNAPSHOT_KEY_COL, "Unique Power BI relationship key at snapshot, DBU, cost-centre, and work-centre grain."),
        ("workcentre_snapshot_features", "workcentre_archetype_rule", "Transparent rule-based work-centre behaviour segment."),
        ("workcentre_snapshot_features", "workcentre_archetype_confidence", "Confidence band from the points-based work-centre archetype rule engine."),
        ("workcentre_snapshot_features", "workcentre_archetype_reason", "Human-readable reasons behind the assigned work-centre archetype."),
        ("workcentre_snapshot_features", "workcentre_pressure_score", "Composite score from utilisation, overload frequency, and demand/capacity gaps."),
        ("executive_summary_snapshot", "major_hotspots", "Top programmes by high-risk task count in the snapshot."),
        ("executive_summary_snapshot", "executive_readout", "Short human-readable summary of the snapshot risk and action picture."),
        ("executive_summary_snapshot", "priority_actions", "Top action queue items for the snapshot, including suggested owner role."),
        ("powerbi_report_guide", "primary_question", "The business question each suggested Power BI page should answer."),
        ("powerbi_relationships", "purpose", "Suggested relationship purpose for Power BI model building."),
        ("model_metrics", "metric_value", "Evaluation metric value for selected supervised models."),
        ("clustering_summary", "description", "Cluster selection or cluster theme summary."),
        ("data_quality_checks", "check", "Data sense-check name used before modelling and reporting."),
        ("data_quality_checks", "count", "Number of rows or records affected by the data sense check."),
        ("data_quality_checks", "interpretation", "Business interpretation of the data sense-check result."),
        ("data_dictionary_generated", "definition", "Definition of an output column or governance note."),
    ]

    generated = pd.DataFrame(definitions, columns=["source_table", "output_column_name", "definition"])
    if not dictionary_summary.empty:
        source_defs = dictionary_summary.rename(columns={"field_name": "output_column_name"})
        source_defs = source_defs.assign(source_table="source_data_dictionary")
        source_defs = source_defs[["source_table", "output_column_name", "definition"]]
        generated = pd.concat([generated, source_defs], ignore_index=True)

    audit_defs = leakage_audit.assign(
        source_table="leakage_audit",
        output_column_name=lambda x: x["column_or_check"],
        definition=lambda x: x["status"] + " - " + x["reason"],
    )[["source_table", "output_column_name", "definition"]]
    generated = pd.concat([generated, audit_defs], ignore_index=True)
    return generated.drop_duplicates(["source_table", "output_column_name"])


# ## Main orchestration
# 
# The `main()` function runs the complete workflow end to end and saves the CSV outputs.
# 

# In[ ]:


def main(config: Config = CONFIG) -> None:
    """Run the full Delivery Confidence Assistant MVP pipeline."""

    # Stage 1: load raw source files exactly as supplied.
    activity_raw, capacity_raw, dictionary_sheets = read_inputs(config)

    # Stage 2: print diagnostics before transformations so data quality issues are visible early.
    inspect_dataframe(activity_raw, "activity", config.snapshot_ap_col)
    inspect_dataframe(capacity_raw, "capacity", config.snapshot_ap_col)
    inspect_repeated_snapshots(activity_raw, config)
    inspect_join_feasibility(activity_raw, capacity_raw, config)
    dictionary_summary = summarise_data_dictionary(dictionary_sheets, config)

    # Stage 3: type coercion, open-row logic, data quality checks, and future target creation.
    print_section("Cleaning and target engineering")
    activity = clean_activity(activity_raw, config)
    capacity = clean_capacity(capacity_raw, config)
    data_quality_checks = build_data_quality_checks(activity, capacity, config)
    activity = build_future_targets(activity, config)
    activity = create_activity_history_features(activity, config)
    print(f"Open non-deleted model-scope rows: {(activity['is_open_snapshot'] & ~activity['is_deleted']).sum():,}")
    print(f"Positive future-slip target rate in model scope: {activity.loc[activity['is_open_snapshot'] & ~activity['is_deleted'], config.target_class_col].mean():.1%}")

    # Stage 4: create behavioural features at programme and work-centre levels, then join to tasks.
    print_section("Programme and work-centre feature engineering")
    programme_features = create_programme_features(activity, config)
    workcentre_features = create_workcentre_features(capacity, config)
    programme_features, workcentre_features, clustering_summary = run_clustering_layers(programme_features, workcentre_features, config)
    feature_df = join_feature_layers(activity, programme_features, workcentre_features, config)

    # Add unsupervised labels after supervised feature construction. They are
    # retained in outputs and explanations but deliberately excluded from X.
    feature_df = feature_df.merge(
        programme_features[[config.snapshot_ap_col, config.programme_col, "programme_cluster", "programme_outlier_flag"]],
        on=[config.snapshot_ap_col, config.programme_col],
        how="left",
    )
    feature_df = feature_df.merge(
        workcentre_features[
            [
                config.snapshot_ap_col,
                config.dbu_col,
                config.cost_centre_col,
                config.workcentre_col,
                "workcentre_cluster",
                "workcentre_outlier_flag",
            ]
        ],
        on=[config.snapshot_ap_col, config.dbu_col, config.cost_centre_col, config.workcentre_col],
        how="left",
    )

    # Stage 5: choose model inputs, audit leakage controls, and split by accounting period.
    model_scope = prepare_supervised_scope(feature_df)
    numeric_features, categorical_features, feature_cols = build_feature_lists(model_scope, config)
    leakage_audit = leakage_audit_table(config, feature_cols)
    splits = split_model_data(model_scope, config)

    # Stage 6: tune challenger models and select the classifier/regressor used for scoring.
    print_section("Model training and validation")
    classifier, classifier_name, classifier_threshold, classifier_tuning = tune_classifiers(
        splits, numeric_features, categorical_features, feature_cols, config
    )
    regressor, regressor_name, regressor_tuning = tune_regressors(
        splits, numeric_features, categorical_features, feature_cols, config
    )
    print("Classification tuning summary:")
    print(classifier_tuning.sort_values("selection_score", ascending=False).head(8).to_string(index=False))
    print("\nRegression tuning summary:")
    print(regressor_tuning.sort_values("selection_score", ascending=True).head(8).to_string(index=False))
    print(f"\nSelected classifier: {classifier_name} at threshold {classifier_threshold:.2f}")
    print(f"Selected regressor: {regressor_name}")

    model_metrics = evaluate_selected_models(
        classifier,
        classifier_name,
        classifier_threshold,
        regressor,
        regressor_name,
        splits,
        feature_cols,
        config,
    )

    # Use the validation split for model explanation diagnostics after model selection.
    validation = splits["validation"]
    importance = global_feature_importance(classifier, classifier_name, validation, feature_cols, config.target_class_col, config)
    if not importance.empty:
        importance_path = config.output_dir / "global_feature_importance.csv"
        config.output_dir.mkdir(parents=True, exist_ok=True)
        importance.to_csv(importance_path, index=False)
        print("\nTop global feature importance:")
        print(importance.head(20).to_string(index=False))

    # Stage 7: score all current model-scope rows and attach explanations/recommendations.
    scored_tasks = score_all_open_tasks(
        classifier,
        classifier_name,
        classifier_threshold,
        regressor,
        regressor_name,
        model_scope,
        feature_cols,
        config,
    )

    # Stage 8: write Power BI-ready tables and supporting documentation CSVs.
    output_paths = create_powerbi_outputs(
        scored_tasks,
        programme_features,
        workcentre_features,
        model_metrics,
        clustering_summary,
        data_quality_checks,
        dictionary_summary,
        leakage_audit,
        config,
    )

    print_section("Concise build summary")
    print("Built Delivery Confidence Assistant MVP:")
    print("- Data understanding, cleaning, target engineering, and leakage audit")
    print("- Rolling task, programme, work-centre, and interaction features")
    print("- Classification model for future forecast slip probability")
    print("- Regression model for expected future slip size in days")
    print("- Rule-based programme/work-centre segmentation, clustering, outliers, explanations, and recommendations")
    print("\nOutputs saved:")
    for name, path in output_paths.items():
        print(f"- {name}: {path}")
    print(f"- global_feature_importance.csv: {config.output_dir / 'global_feature_importance.csv'}")
    print("\nNotable assumptions:")
    print("- Open-at-snapshot is inferred from positive Remaining Hours because live actual finish is descriptive/current-state.")
    print("- P12 terminal rows are scored but excluded from evaluation metrics where no later snapshot is available.")
    print("- Repeated Activity IDs can span splits in this rolling-snapshot deployment simulation, but Activity ID is excluded from X.")



# ## Run The MVP Pipeline
# 
# Running this cell creates the modelled outputs in `powerbi_outputs/`. The terminal summary lists the selected models, assumptions, and saved files.
# 

# In[ ]:


main()


# ## Create Power BI Page Images
# 
# The visual renderer uses the generated CSV outputs to create static page-reference images. These are intended as build guidance for Power BI, not as a replacement for the interactive report.
# 

# In[ ]:


get_ipython().run_line_magic('run', 'create_powerbi_page_visuals.py')


# ## Ask Questions Of Outputs And Assumptions
# 
# This lightweight assistant loads the generated Power BI CSV outputs and creates a compact evidence pack for an LLM. Set `OPENAI_API_KEY` to use the LLM path, or leave it unset to use the built-in deterministic fallback for common questions about risk, assumptions, metrics, and data quality.
# 

# In[ ]:


import os
from IPython.display import Markdown, display


# Mapping of logical table names to generated CSV filenames used by the assistant and control panel.
OUTPUT_TABLES = {
    "task_snapshot_scored": "task_snapshot_scored.csv",
    "programme_snapshot_features": "programme_snapshot_features.csv",
    "workcentre_snapshot_features": "workcentre_snapshot_features.csv",
    "executive_summary_snapshot": "executive_summary_snapshot.csv",
    "model_metrics": "model_metrics.csv",
    "clustering_summary": "clustering_summary.csv",
    "data_quality_checks": "data_quality_checks.csv",
    "data_dictionary_generated": "data_dictionary_generated.csv",
    "powerbi_report_guide": "powerbi_report_guide.csv",
    "powerbi_relationships": "powerbi_relationships.csv",
    "global_feature_importance": "global_feature_importance.csv",
}


# These guardrails are injected into LLM context and displayed to keep recommendations bounded.
ASSUMPTIONS_AND_GUARDRAILS = [
    "The score predicts future movement of the snapshot-held Forecast Finish Date, not guaranteed lateness to baseline.",
    "Open-at-snapshot is inferred mainly from positive Remaining Hours because live actual finish is descriptive/current-state.",
    "Activity ID is retained for reporting but excluded from supervised model features to reduce leakage.",
    "Forecast Finish Date Live fields are descriptive only and excluded from the primary supervised model.",
    "Training, validation, and test splits are time-based by accounting period rather than random.",
    "P12 terminal rows are scored for reporting but excluded from evaluation metrics where no later snapshot exists.",
    "Recommendations are rule-based triage aids; planners should verify logic, scope, resource, and data-quality context before acting.",
]


def load_delivery_outputs(config: Config = CONFIG) -> dict[str, pd.DataFrame]:
    """Load the generated CSV outputs used by the question-answering assistant."""

    # `outputs` is the in-memory table bundle consumed by Q&A, actions, previews, and email notifications.
    outputs: dict[str, pd.DataFrame] = {}
    # `missing` keeps a user-readable list of files that were expected but not generated yet.
    missing: list[Path] = []
    for table_name, filename in OUTPUT_TABLES.items():
        path = config.output_dir / filename
        if path.exists():
            outputs[table_name] = pd.read_csv(path)
        else:
            missing.append(path)

    if missing:
        print("Some output tables were not found. Run main() first if these are needed:")
        for path in missing:
            print(f"- {path}")
    return outputs


def _format_columns(df: pd.DataFrame, max_cols: int = 24) -> str:
    cols = list(df.columns)
    if len(cols) <= max_cols:
        return ", ".join(cols)
    return ", ".join(cols[:max_cols]) + f", ... (+{len(cols) - max_cols} more)"


def _safe_value_counts(df: pd.DataFrame, col: str, limit: int = 8) -> str:
    if col not in df.columns:
        return ""
    counts = df[col].fillna("<missing>").astype(str).value_counts().head(limit)
    return "; ".join(f"{idx}: {val}" for idx, val in counts.items())


def _summarise_numeric(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return ""
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        return ""
    return (
        f"{col}: mean={values.mean():.3f}, median={values.median():.3f}, "
        f"min={values.min():.3f}, max={values.max():.3f}"
    )


def build_delivery_assistant_context(outputs: dict[str, pd.DataFrame], max_rows_per_table: int = 5) -> str:
    """Create compact, auditable context for the LLM from generated output tables."""

    sections: list[str] = []
    sections.append("Delivery Confidence Assistant evidence pack")
    sections.append("\nAssumptions and guardrails:\n- " + "\n- ".join(ASSUMPTIONS_AND_GUARDRAILS))

    dictionary = outputs.get("data_dictionary_generated", pd.DataFrame())
    if not dictionary.empty:
        dict_cols = [col for col in ["source_table", "output_column_name", "definition"] if col in dictionary.columns]
        if dict_cols:
            sections.append("\nGenerated data dictionary excerpt:\n" + dictionary[dict_cols].head(60).to_string(index=False))

    for table_name, df in outputs.items():
        section = [f"\nTable: {table_name}", f"Rows: {len(df):,}; Columns: {len(df.columns):,}", f"Columns: {_format_columns(df)}"]
        for col in [
            "Snapshot AP",
            "risk_band",
            "action_priority",
            "action_status",
            "recommendation_type",
            "programme_archetype",
            "workcentre_archetype_rule",
            "metric_name",
            "check",
        ]:
            vc = _safe_value_counts(df, col)
            if vc:
                section.append(f"{col} distribution: {vc}")
        for col in [
            "predicted_future_slip_probability",
            "predicted_future_slip_size_days",
            "high_risk_rate",
            "committed_tasks_at_risk",
            "count",
            "value",
        ]:
            summary = _summarise_numeric(df, col)
            if summary:
                section.append(summary)
        if max_rows_per_table > 0:
            sample = df.head(max_rows_per_table).copy()
            sample = sample.loc[:, sample.columns[: min(12, len(sample.columns))]]
            section.append("Sample rows:\n" + sample.to_string(index=False))
        sections.append("\n".join(section))
    return "\n".join(sections)


def answer_delivery_question_without_llm(question: str, outputs: dict[str, pd.DataFrame]) -> str:
    """Rule-based fallback for common questions when no LLM API key is configured."""

    q = question.lower()
    lines: list[str] = []
    tasks = outputs.get("task_snapshot_scored", pd.DataFrame())
    exec_summary = outputs.get("executive_summary_snapshot", pd.DataFrame())
    metrics = outputs.get("model_metrics", pd.DataFrame())
    quality = outputs.get("data_quality_checks", pd.DataFrame())
    importance = outputs.get("global_feature_importance", pd.DataFrame())

    if any(term in q for term in ["assumption", "guardrail", "leakage", "caveat", "limitation"]):
        lines.append("Key assumptions and guardrails:")
        lines.extend(f"- {item}" for item in ASSUMPTIONS_AND_GUARDRAILS)

    if not tasks.empty and any(term in q for term in ["risk", "high", "slip", "task", "priority", "action"]):
        lines.append("Task risk summary:")
        if "risk_band" in tasks.columns:
            risk_counts = tasks["risk_band"].fillna("<missing>").value_counts()
            lines.append("- Risk bands: " + "; ".join(f"{idx}: {val}" for idx, val in risk_counts.items()))
        if "action_priority" in tasks.columns:
            priority_counts = tasks["action_priority"].fillna("<missing>").value_counts()
            lines.append("- Action priorities: " + "; ".join(f"{idx}: {val}" for idx, val in priority_counts.items()))
        top_cols = [
            col
            for col in [
                "Activity ID",
                "Activity Description",
                "Snapshot AP",
                "P6 Level 2 Org",
                "Work Centre Code",
                "risk_band",
                "predicted_future_slip_probability",
                "predicted_future_slip_size_days",
                "top_3_risk_drivers",
                "recommendation",
            ]
            if col in tasks.columns
        ]
        if "predicted_future_slip_probability" in tasks.columns and top_cols:
            top_tasks = tasks.sort_values("predicted_future_slip_probability", ascending=False).head(5)
            lines.append("Top scored tasks by predicted slip probability:")
            lines.append(top_tasks[top_cols].to_string(index=False))

    if not exec_summary.empty and any(term in q for term in ["executive", "snapshot", "hotspot", "overview", "summary"]):
        cols = [col for col in ["Snapshot AP", "overall_open_tasks", "high_risk_tasks", "committed_tasks_at_risk", "major_hotspots", "top_action_queue"] if col in exec_summary.columns]
        if cols:
            lines.append("Executive snapshot summary:")
            lines.append(exec_summary[cols].tail(5).to_string(index=False))

    if not metrics.empty and any(term in q for term in ["metric", "performance", "model", "accuracy", "precision", "recall", "auc", "mae"]):
        metric_cols = [col for col in ["model_family", "model_name", "split", "metric_name", "value", "threshold"] if col in metrics.columns]
        if metric_cols:
            lines.append("Model metrics excerpt:")
            lines.append(metrics[metric_cols].head(20).to_string(index=False))

    if not importance.empty and any(term in q for term in ["driver", "feature", "importance", "why"]):
        cols = [col for col in ["feature", "importance", "direction", "model_name"] if col in importance.columns]
        if cols:
            lines.append("Top global drivers:")
            lines.append(importance[cols].head(10).to_string(index=False))

    if not quality.empty and any(term in q for term in ["quality", "data issue", "check", "sense"]):
        cols = [col for col in ["area", "check", "count", "share_of_rows", "interpretation"] if col in quality.columns]
        if cols:
            lines.append("Data quality checks:")
            lines.append(quality[cols].head(20).to_string(index=False))

    if not lines:
        available = ", ".join(outputs.keys()) if outputs else "no loaded outputs"
        lines.append(f"I loaded {available}. Try asking about high-risk tasks, model metrics, assumptions, feature drivers, executive hotspots, or data quality checks.")
    return "\n\n".join(lines)


def ask_delivery_confidence_assistant(
    question: str,
    outputs: dict[str, pd.DataFrame] | None = None,
    config: Config = CONFIG,
    model: str | None = None,
    max_context_chars: int = 45_000,
    display_answer: bool = True,
) -> str:
    """
    Ask a plain-English question about generated output data or modelling assumptions.

    If OPENAI_API_KEY is set and the `openai` package is installed, this uses a small LLM call.
    Otherwise it falls back to deterministic pandas summaries for common operational questions.
    """

    outputs = outputs or load_delivery_outputs(config)
    context = build_delivery_assistant_context(outputs)[:max_context_chars]
    model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI

            client = OpenAI()
            response = client.responses.create(
                model=model,
                input=[
                    {
                        "role": "system",
                        "content": (
                            "You are a delivery confidence analyst. Answer only from the supplied evidence pack. "
                            "Be concise, cite table names or column names where helpful, and distinguish model outputs from assumptions. "
                            "If the evidence is insufficient, say what output table or field would be needed."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Evidence pack:\n{context}\n\nQuestion: {question}",
                    },
                ],
            )
            answer = response.output_text
        except Exception as exc:
            answer = (
                f"LLM call failed, so I used the local fallback instead. Error: {exc}\n\n"
                + answer_delivery_question_without_llm(question, outputs)
            )
    else:
        answer = answer_delivery_question_without_llm(question, outputs)

    if display_answer:
        display(Markdown(answer))
    return answer


# In[ ]:


# Load the generated outputs once, then ask questions in plain English.
delivery_outputs = load_delivery_outputs(CONFIG)

ask_delivery_confidence_assistant(
    "What are the main assumptions and which high-risk tasks should planners look at first?",
    delivery_outputs,
)

# Other useful questions:
# ask_delivery_confidence_assistant("Which programmes are the biggest hotspots in the latest snapshot?", delivery_outputs)
# ask_delivery_confidence_assistant("How did the model perform on validation and test data?", delivery_outputs)
# ask_delivery_confidence_assistant("What data quality issues should I mention before using the dashboard?", delivery_outputs)
# ask_delivery_confidence_assistant("What are the strongest global drivers of future slip risk?", delivery_outputs)


# ## Action Agents For Work Centre Owners And Project Managers
# 
# These scripts convert the `recommendation_type`, `owner_role`, and `action_priority` fields into governed action packs. They do not silently change source systems; instead they create auditable draft actions that a work centre owner, project manager, planner, or project controls lead can approve before implementation.
# 

# In[ ]:


ACTION_AGENT_PLAYBOOK = pd.DataFrame(
    [
        {
            "recommendation_type": "Protect committed work",
            "agent_name": "CommittedWorkProtectionAgent",
            "primary_owner": "Project Manager",
            "supporting_owner": "Work Centre Owner",
            "purpose": "Protect committed tasks by freeing constrained work-centre capacity and confirming recovery ownership.",
            "draft_change": "Create a committed-work protection request with candidate lower-priority tasks to defer or resequence.",
            "approval_gate": "Project Manager approval plus Work Centre Owner capacity confirmation.",
        },
        {
            "recommendation_type": "Escalate programme",
            "agent_name": "ProgrammeEscalationAgent",
            "primary_owner": "Project Manager",
            "supporting_owner": "Planner",
            "purpose": "Escalate repeated programme forecast drift and trigger a planning-credibility review.",
            "draft_change": "Create an escalation brief covering affected tasks, drift drivers, and requested recovery decision.",
            "approval_gate": "Project Manager approval before escalation pack is issued.",
        },
        {
            "recommendation_type": "Review task plan",
            "agent_name": "TaskPlanReviewAgent",
            "primary_owner": "Project Manager",
            "supporting_owner": "Planner",
            "purpose": "Review task logic, remaining effort, milestone path, and resource assumptions.",
            "draft_change": "Create a task-plan review checklist and request updated forecast assumptions from the planner.",
            "approval_gate": "Planner update reviewed by Project Manager or Project Controls.",
        },
        {
            "recommendation_type": "Rebalance capacity",
            "agent_name": "CapacityRebalanceAgent",
            "primary_owner": "Work Centre Owner",
            "supporting_owner": "Project Manager",
            "purpose": "Reduce overload by moving demand, adding short-term cover, or agreeing priority trade-offs.",
            "draft_change": "Create a capacity rebalance proposal for overloaded work centres and affected tasks.",
            "approval_gate": "Work Centre Owner confirms feasibility; Project Manager approves project impact.",
        },
        {
            "recommendation_type": "Review recovery plan",
            "agent_name": "RecoveryPlanAgent",
            "primary_owner": "Project Manager",
            "supporting_owner": "Project Controls",
            "purpose": "Check recovery options where negative float or material slip exposure is visible.",
            "draft_change": "Create a recovery-plan action with options, constraints, and next decision date.",
            "approval_gate": "Project Manager approval, with Project Controls evidence attached.",
        },
        {
            "recommendation_type": "Validate forecast",
            "agent_name": "ForecastValidationAgent",
            "primary_owner": "Project Manager",
            "supporting_owner": "Planner",
            "purpose": "Validate large expected slip movements before they become committed planning assumptions.",
            "draft_change": "Create a forecast validation request asking for rationale, evidence, and updated finish confidence.",
            "approval_gate": "Planner response accepted by Project Manager or Project Controls.",
        },
        {
            "recommendation_type": "Monitor",
            "agent_name": "MonitoringAgent",
            "primary_owner": "Project Manager",
            "supporting_owner": "Planner",
            "purpose": "Keep emerging risks visible without creating unnecessary intervention churn.",
            "draft_change": "Create a watch-list item for the next snapshot review.",
            "approval_gate": "No change to plan; review in normal controls.",
        },
        {
            "recommendation_type": "Normal controls",
            "agent_name": "NormalControlsAgent",
            "primary_owner": "Project Manager",
            "supporting_owner": "Planner",
            "purpose": "Leave low-risk tasks in standard governance unless local context says otherwise.",
            "draft_change": "No active change request; retain evidence for audit trail.",
            "approval_gate": "No approval needed.",
        },
    ]
)


def _first_present(columns: list[str], candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def _task_label(row: pd.Series) -> str:
    task_id = row.get("Activity ID", "<unknown task>")
    description = row.get("Activity Description", "")
    if pd.isna(description) or str(description).strip() == "":
        return str(task_id)
    return f"{task_id} - {description}"


def _plain_number(value: Any, decimals: int = 1) -> str:
    try:
        if pd.isna(value):
            return "not available"
        return f"{float(value):.{decimals}f}"
    except Exception:
        return str(value)


def build_recommended_action_queue(outputs: dict[str, pd.DataFrame], config: Config = CONFIG) -> pd.DataFrame:
    """Build one governed action row per scored task recommendation."""

    # Source table produced by `create_powerbi_outputs()`; each row is a scored task snapshot.
    tasks = outputs.get("task_snapshot_scored", pd.DataFrame()).copy()
    if tasks.empty:
        return pd.DataFrame()

    if "recommendation_type" not in tasks.columns:
        raise ValueError("task_snapshot_scored must contain recommendation_type. Run the MVP pipeline first.")

    # Attach governance metadata so recommendations become auditable owner action rows.
    queue = tasks.merge(ACTION_AGENT_PLAYBOOK, on="recommendation_type", how="left")
    # Fallback owner fields keep every row routeable even if a new recommendation type is introduced.
    queue["agent_name"] = queue["agent_name"].fillna("ManualReviewAgent")
    queue["primary_owner"] = queue["primary_owner"].fillna(queue.get("owner_role", "Project Manager"))
    queue["supporting_owner"] = queue["supporting_owner"].fillna("Planner")
    # Human-readable task label is reused in action packs and email subject/body content.
    queue["task_label"] = queue.apply(_task_label, axis=1)

    # Older output files may not have action fields; defaults preserve backwards compatibility.
    if "action_priority_rank" not in queue.columns:
        queue["action_priority_rank"] = 4
    if "action_priority" not in queue.columns:
        queue["action_priority"] = "4 - Normal controls"
    if "action_status" not in queue.columns:
        queue["action_status"] = np.where(queue["action_priority_rank"].le(2), "Open action", "Monitor")

    # Stable action IDs make CSV exports, draft changes, and email logs traceable.
    queue["action_id"] = [f"ACT-{i:05d}" for i in range(1, len(queue) + 1)]
    # Implementation mode separates real interventions from watch-list items.
    queue["implementation_mode"] = np.where(queue["action_status"].eq("Open action"), "Draft for approval", "Track only")
    # Evidence string gives owners the minimum context needed before opening the full report.
    queue["latest_evidence"] = queue.apply(
        lambda row: (
            f"Risk band: {row.get('risk_band', 'not available')}; "
            f"probability: {_plain_number(row.get('predicted_future_slip_probability', np.nan), 2)}; "
            f"expected slip days: {_plain_number(row.get('predicted_future_slip_size_days', np.nan), 1)}; "
            f"drivers: {row.get('top_3_risk_drivers', 'not available')}"
        ),
        axis=1,
    )
    # Draft instruction is the owner-facing next-step text included in action packs and emails.
    queue["draft_instruction"] = queue.apply(create_agent_instruction, axis=1)

    # Column order is deliberate: identifiers first, then ownership, status, evidence, and instruction.
    preferred_cols = [
        "action_id",
        config.snapshot_ap_col,
        config.programme_col,
        config.dbu_col,
        config.cost_centre_col,
        config.workcentre_col,
        "task_label",
        "recommendation_type",
        "agent_name",
        "primary_owner",
        "supporting_owner",
        "action_priority_rank",
        "action_priority",
        "action_status",
        "implementation_mode",
        "latest_evidence",
        "draft_change",
        "approval_gate",
        "recommendation",
        "draft_instruction",
    ]
    # Preserve export generation if optional columns are absent from older scored-task files.
    cols = [col for col in preferred_cols if col in queue.columns]
    return queue[cols].sort_values(["action_priority_rank", config.snapshot_ap_col, "action_id"], kind="mergesort")


def create_agent_instruction(row: pd.Series) -> str:
    """Create a specific, owner-facing instruction for the recommended action."""

    # Variables below feed the text templates; keep names business-readable for easy editing.
    action_type = row.get("recommendation_type", "Manual review")
    task = row.get("task_label", _task_label(row))
    workcentre = row.get("Work Centre Code", "the affected work centre")
    programme = row.get("P6 Level 2 Org", "the affected programme")
    evidence = row.get("latest_evidence", row.get("top_3_risk_drivers", "Review model evidence"))

    templates = {
        "Protect committed work": (
            f"For {task}, prepare a protection decision: confirm committed milestone impact, identify lower-priority work in {workcentre} "
            f"that can be deferred, and request approval from the Project Manager and Work Centre Owner. Evidence: {evidence}."
        ),
        "Escalate programme": (
            f"For {programme}, prepare an escalation brief for {task}: summarise forecast drift, planning credibility concern, "
            f"and the recovery decision required this period. Evidence: {evidence}."
        ),
        "Review task plan": (
            f"For {task}, ask the planner to review task breakdown, logic links, remaining effort, resource assumptions, "
            f"and near-term milestone dates. Evidence: {evidence}."
        ),
        "Rebalance capacity": (
            f"For {workcentre}, draft a capacity rebalance proposal covering {task}: quantify overload, candidate demand moves, "
            f"short-term cover options, and project impact. Evidence: {evidence}."
        ),
        "Review recovery plan": (
            f"For {task}, prepare recovery options with schedule impact, constraints, owner, and next decision date. Evidence: {evidence}."
        ),
        "Validate forecast": (
            f"For {task}, request forecast validation evidence from the delivery lead and planner before accepting the projected slip. Evidence: {evidence}."
        ),
        "Monitor": (
            f"Place {task} on the watch list for the next snapshot review and confirm whether the risk indicators improve or deteriorate. Evidence: {evidence}."
        ),
        "Normal controls": (
            f"Keep {task} in normal controls. No intervention is proposed from current indicators. Evidence: {evidence}."
        ),
    }
    return templates.get(action_type, f"Manually review {task}. Evidence: {evidence}.")


def create_workcentre_owner_action_pack(action_queue: pd.DataFrame, config: Config = CONFIG) -> pd.DataFrame:
    """Create a work-centre-owner view focused on capacity and committed-work interventions."""

    if action_queue.empty:
        return pd.DataFrame()

    wc_actions = action_queue.loc[
        action_queue["recommendation_type"].isin(["Protect committed work", "Rebalance capacity"])
        | action_queue["primary_owner"].astype(str).str.contains("Work Centre", case=False, na=False)
        | action_queue["supporting_owner"].astype(str).str.contains("Work Centre", case=False, na=False)
    ].copy()

    if wc_actions.empty:
        return wc_actions

    wc_actions["owner_decision_needed"] = wc_actions["recommendation_type"].map(
        {
            "Protect committed work": "Confirm what lower-priority demand can move and whether extra cover is feasible.",
            "Rebalance capacity": "Approve a rebalance option: move demand, add cover, resequence work, or escalate constraint.",
        }
    ).fillna("Confirm work-centre feasibility and constraint owner.")
    wc_actions["suggested_next_step"] = wc_actions.apply(
        lambda row: f"Review {row.get('task_label', 'task')} in {row.get(config.workcentre_col, 'work centre')} and respond with feasible capacity action.",
        axis=1,
    )
    return wc_actions


def create_project_manager_action_pack(action_queue: pd.DataFrame, config: Config = CONFIG) -> pd.DataFrame:
    """Create a project-manager view focused on approvals, escalations, and plan changes."""

    if action_queue.empty:
        return pd.DataFrame()

    pm_actions = action_queue.loc[
        action_queue["recommendation_type"].isin(
            ["Protect committed work", "Escalate programme", "Review task plan", "Review recovery plan", "Validate forecast"]
        )
        | action_queue["primary_owner"].astype(str).str.contains("Project Manager|Programme Manager", case=False, na=False)
    ].copy()

    if pm_actions.empty:
        return pm_actions

    pm_actions["manager_decision_needed"] = pm_actions["recommendation_type"].map(
        {
            "Protect committed work": "Approve priority trade-off and confirm committed milestone protection route.",
            "Escalate programme": "Approve escalation and assign recovery owner.",
            "Review task plan": "Confirm planner review outcome and decide whether the baseline/forecast needs update.",
            "Review recovery plan": "Select recovery option or accept residual risk with rationale.",
            "Validate forecast": "Accept or challenge the forecast once evidence is supplied.",
        }
    ).fillna("Review proposed action and decide whether to approve, defer, or reject.")
    pm_actions["suggested_next_step"] = pm_actions.apply(
        lambda row: f"Use {row.get('agent_name', 'ManualReviewAgent')} output for {row.get('task_label', 'task')} and record approve/defer/reject decision.",
        axis=1,
    )
    return pm_actions


def build_draft_change_register(action_queue: pd.DataFrame, config: Config = CONFIG) -> pd.DataFrame:
    """Create an auditable change-request register from open recommended actions."""

    if action_queue.empty:
        return pd.DataFrame()

    open_actions = action_queue.loc[action_queue["action_status"].isin(["Open action", "Monitor"])].copy()
    if open_actions.empty:
        return pd.DataFrame()

    register = pd.DataFrame(
        {
            "change_request_id": open_actions["action_id"].str.replace("ACT", "CR", regex=False),
            "source_action_id": open_actions["action_id"],
            "snapshot_ap": open_actions.get(config.snapshot_ap_col, pd.Series(index=open_actions.index, dtype=object)),
            "programme": open_actions.get(config.programme_col, pd.Series(index=open_actions.index, dtype=object)),
            "workcentre": open_actions.get(config.workcentre_col, pd.Series(index=open_actions.index, dtype=object)),
            "task_label": open_actions["task_label"],
            "change_type": open_actions["recommendation_type"],
            "raised_by_agent": open_actions["agent_name"],
            "assigned_owner": open_actions["primary_owner"],
            "approval_required_from": open_actions["approval_gate"],
            "proposed_change": open_actions["draft_change"],
            "evidence": open_actions["latest_evidence"],
            "status": np.where(open_actions["implementation_mode"].eq("Draft for approval"), "Draft awaiting approval", "Watch list"),
        }
    )
    return register


def create_recommended_action_outputs(outputs: dict[str, pd.DataFrame], config: Config = CONFIG) -> dict[str, pd.DataFrame]:
    """Create owner action packs and save them into the output folder as CSV files."""

    action_queue = build_recommended_action_queue(outputs, config)
    packs = {
        "recommended_action_queue": action_queue,
        "workcentre_owner_action_pack": create_workcentre_owner_action_pack(action_queue, config),
        "project_manager_action_pack": create_project_manager_action_pack(action_queue, config),
        "draft_change_register": build_draft_change_register(action_queue, config),
        "action_agent_playbook": ACTION_AGENT_PLAYBOOK,
    }

    config.output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in packs.items():
        df.to_csv(config.output_dir / f"{name}.csv", index=False)
    return packs


def preview_recommended_action_agents(outputs: dict[str, pd.DataFrame], config: Config = CONFIG, top_n: int = 10) -> None:
    """Display the highest-priority draft actions for work centre owners and project managers."""

    packs = create_recommended_action_outputs(outputs, config)
    action_queue = packs["recommended_action_queue"]
    if action_queue.empty:
        display(Markdown("No recommended actions were available. Run `main()` and load the generated outputs first."))
        return

    display(Markdown("### Action agent playbook"))
    display(ACTION_AGENT_PLAYBOOK[["recommendation_type", "agent_name", "primary_owner", "supporting_owner", "approval_gate"]])

    display(Markdown("### Highest-priority draft actions"))
    cols = [
        col
        for col in [
            "action_id",
            "action_priority",
            "recommendation_type",
            "agent_name",
            "primary_owner",
            "supporting_owner",
            "task_label",
            "draft_instruction",
        ]
        if col in action_queue.columns
    ]
    display(action_queue[cols].head(top_n))

    saved = "\n".join(f"- `{config.output_dir / (name + '.csv')}`" for name in packs)
    display(Markdown(f"Saved governed action outputs:\n{saved}"))


# In[ ]:


# Build governed action packs from the generated outputs.
# This creates CSVs for work centre owners, project managers, and a draft change register.
# Run after `delivery_outputs = load_delivery_outputs(CONFIG)`.

# action_packs = create_recommended_action_outputs(delivery_outputs, CONFIG)
# preview_recommended_action_agents(delivery_outputs, CONFIG, top_n=10)


# ## Email Notifications For Actionable Issues
# Use these helper functions after generating the action-agent packs to email the relevant key users about open actions. SMTP credentials are read from environment variables, and dry_run=True previews emails without sending them.
# 

# In[ ]:


def _normalise_email_list(value: Any) -> list[str]:
    """Return a clean list of email addresses from a string or iterable."""

    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, str):
        raw_values = re.split(r"[;,]", value)
    else:
        try:
            raw_values = list(value)
        except TypeError:
            raw_values = [value]
    emails = [str(item).strip() for item in raw_values if str(item).strip()]
    return list(dict.fromkeys(emails))


def _lookup_action_recipients(row: pd.Series, recipient_map: dict[str, Any]) -> list[str]:
    """
    Resolve recipients for an action row.

    The map can use role names, recommendation types, work-centre codes, programme
    names, or the special key "default". This keeps the notification routing simple
    while still allowing local ownership rules.
    """

    lookup_values = [
        row.get("primary_owner"),
        row.get("supporting_owner"),
        row.get("recommendation_type"),
        row.get("Work Centre Code"),
        row.get("P6 Level 2 Org"),
        "default",
    ]
    recipients: list[str] = []
    for value in lookup_values:
        if pd.isna(value):
            continue
        recipients.extend(_normalise_email_list(recipient_map.get(str(value).strip())))
    return list(dict.fromkeys(recipients))


def _smtp_config_from_env() -> dict[str, Any]:
    """Read SMTP configuration from environment variables."""

    return {
        "host": os.getenv("SMTP_HOST", "").strip(),
        "port": int(os.getenv("SMTP_PORT", "587")),
        "username": os.getenv("SMTP_USERNAME", "").strip(),
        "password": os.getenv("SMTP_PASSWORD", ""),
        "from_addr": os.getenv("SMTP_FROM", os.getenv("SMTP_USERNAME", "")).strip(),
        "use_tls": os.getenv("SMTP_USE_TLS", "true").strip().lower() not in {"0", "false", "no"},
    }


def _build_action_email_body(owner_key: str, actions: pd.DataFrame, config: Config = CONFIG, max_rows: int = 12) -> str:
    """Create a plain-text issue notification email body."""

    lines = [
        f"Delivery Confidence Assistant action notification for {owner_key}",
        "",
        f"There are {len(actions):,} issue(s) requiring attention.",
        "These are decision-support recommendations; please verify local delivery context before actioning changes.",
        "",
    ]
    for _, row in actions.head(max_rows).iterrows():
        probability = _plain_number(row.get("predicted_future_slip_probability", row.get("classification_risk_score", np.nan)), 2)
        slip_days = _plain_number(row.get("predicted_future_slip_size_days", np.nan), 1)
        lines.extend(
            [
                f"Action: {row.get('action_id', '<no action id>')}",
                f"Task: {row.get('task_label', '<unknown task>')}",
                f"Priority: {row.get('action_priority', '<not set>')}",
                f"Recommendation: {row.get('recommendation_type', '<not set>')}",
                f"Programme: {row.get(config.programme_col, '<not available>')}",
                f"Work centre: {row.get(config.workcentre_col, '<not available>')}",
                f"Probability / expected slip: {probability} / {slip_days} days",
                f"Evidence: {row.get('latest_evidence', row.get('top_3_risk_drivers', '<not available>'))}",
                f"Next step: {row.get('draft_instruction', row.get('recommendation', '<not available>'))}",
                "",
            ]
        )
    if len(actions) > max_rows:
        lines.append(f"Additional actions not shown in this email: {len(actions) - max_rows:,}")
    return "\n".join(lines)


def send_action_issue_emails(
    action_packs: dict[str, pd.DataFrame] | None = None,
    outputs: dict[str, pd.DataFrame] | None = None,
    recipient_map: dict[str, Any] | None = None,
    config: Config = CONFIG,
    include_monitor_items: bool = False,
    dry_run: bool = True,
) -> pd.DataFrame:
    """
    Email key users when generated action packs contain issues to action.

    Set `dry_run=False` to send. SMTP settings are read from these environment
    variables: SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD, SMTP_FROM,
    and SMTP_USE_TLS. The returned dataframe is an auditable send log.
    """

    # If the caller passes raw output tables, create action packs here before building emails.
    if action_packs is None:
        if outputs is None:
            outputs = load_delivery_outputs(config)
        action_packs = create_recommended_action_outputs(outputs, config)

    # `recipient_map` translates roles/work-centres/programmes into email addresses.
    recipient_map = recipient_map or {}
    # `action_queue` is the governed list of issues that may need notification.
    action_queue = action_packs.get("recommended_action_queue", pd.DataFrame()).copy()
    if action_queue.empty:
        print("No recommended actions were available for email notification.")
        return pd.DataFrame()

    # Send only true open actions by default; monitor items can be included for a broader watch-list email.
    actionable_statuses = ["Open action"]
    if include_monitor_items:
        actionable_statuses.append("Monitor")
    # `actionable` is the filtered set that will be routed to recipients.
    actionable = action_queue.loc[action_queue["action_status"].isin(actionable_statuses)].copy()
    if actionable.empty:
        print("No open action issues matched the email notification filter.")
        return pd.DataFrame()

    # Resolve row-level recipients before grouping emails, so each issue can route by owner or domain.
    actionable["email_recipients"] = actionable.apply(lambda row: _lookup_action_recipients(row, recipient_map), axis=1)
    # `missing` is reported but not fatal; unmapped actions remain visible in the CSV action queue.
    missing = actionable.loc[actionable["email_recipients"].map(len).eq(0)]
    if not missing.empty:
        print(f"{len(missing):,} actionable issue(s) have no mapped email recipient and will be skipped.")

    # `sendable` contains only rows with at least one resolved email address.
    sendable = actionable.loc[actionable["email_recipients"].map(len).gt(0)].copy()
    if sendable.empty:
        return pd.DataFrame()

    import smtplib
    from email.message import EmailMessage

    # SMTP values stay outside the notebook so credentials are not committed or exported.
    smtp_config = _smtp_config_from_env()
    if not dry_run and (not smtp_config["host"] or not smtp_config["from_addr"]):
        raise ValueError("Set SMTP_HOST and SMTP_FROM or SMTP_USERNAME before sending emails.")

    # `log_rows` becomes the audit table saved after dry-runs or real sends.
    log_rows: list[dict[str, Any]] = []
    # Group by recipient so each user receives one digest rather than one email per task.
    grouped = sendable.explode("email_recipients").groupby("email_recipients", dropna=False)

    smtp = None
    try:
        if not dry_run:
            smtp = smtplib.SMTP(smtp_config["host"], smtp_config["port"], timeout=30)
            if smtp_config["use_tls"]:
                smtp.starttls()
            if smtp_config["username"] and smtp_config["password"]:
                smtp.login(smtp_config["username"], smtp_config["password"])

        for recipient, actions in grouped:
            recipient = str(recipient).strip()
            if not recipient:
                continue
            subject = f"Delivery Confidence: {len(actions):,} issue(s) requiring action"
            body = _build_action_email_body(recipient, actions, config)
            if dry_run:
                status = "dry_run"
                print(f"DRY RUN: would send to {recipient}: {subject}")
            else:
                message = EmailMessage()
                message["Subject"] = subject
                message["From"] = smtp_config["from_addr"]
                message["To"] = recipient
                message.set_content(body)
                smtp.send_message(message)
                status = "sent"
            log_rows.append(
                {
                    "recipient": recipient,
                    "status": status,
                    "action_count": len(actions),
                    "action_ids": "; ".join(actions["action_id"].astype(str)),
                    "subject": subject,
                }
            )
    finally:
        if smtp is not None:
            smtp.quit()

    send_log = pd.DataFrame(log_rows)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    send_log.to_csv(config.output_dir / "action_issue_email_log.csv", index=False)
    return send_log


# ## Interactive Control Panel
# 
# Run this cell to launch a simple notebook GUI for the MVP. It lets a user set input/output paths and thresholds, run the pipeline, load output data, ask the LLM assistant, generate action-agent packs, and preview/export the generated tables without editing the workflow code.
# 

# In[ ]:


def launch_delivery_confidence_control_panel(config: Config = CONFIG) -> Any:
    """
    Launch a notebook GUI for controlling the Delivery Confidence Assistant MVP.

    The panel requires ipywidgets in the active notebook kernel. It keeps all
    actions human-triggered: users choose paths, run the model, ask the LLM, and
    generate action-agent outputs from explicit buttons.
    """

    try:
        import ipywidgets as widgets
        from dataclasses import replace
        from IPython.display import clear_output, display
    except Exception as exc:
        print("The interactive control panel needs ipywidgets and IPython display support in the notebook kernel.")
        print("Install with: pip install ipywidgets")
        print(f"Import error: {exc}")
        return None

    # Shared UI state: current config, loaded report outputs, and generated action packs.
    state: dict[str, Any] = {"config": config, "outputs": None, "action_packs": None}

    # Common widget styling keeps labels aligned across the path, threshold, and LLM controls.
    style = {"description_width": "150px"}
    layout_wide = widgets.Layout(width="100%")
    layout_half = widgets.Layout(width="48%")

    # Input/output widgets feed `make_config_from_controls()` before each run or load action.
    activity_path = widgets.Text(value=str(config.activity_path), description="Activity CSV", style=style, layout=layout_wide)
    capacity_path = widgets.Text(value=str(config.capacity_path), description="Capacity CSV", style=style, layout=layout_wide)
    dictionary_path = widgets.Text(value=str(config.data_dictionary_path), description="Dictionary XLSX", style=style, layout=layout_wide)
    output_dir = widgets.Text(value=str(config.output_dir), description="Output folder", style=style, layout=layout_wide)

    # Threshold controls let users rerun risk scoring without editing the Config class.
    high_risk = widgets.FloatSlider(
        value=config.high_risk_threshold,
        min=0.05,
        max=0.95,
        step=0.05,
        description="High risk >=",
        readout_format=".2f",
        style=style,
        layout=layout_wide,
    )
    medium_risk = widgets.FloatSlider(
        value=config.medium_risk_threshold,
        min=0.05,
        max=0.90,
        step=0.05,
        description="Medium risk >=",
        readout_format=".2f",
        style=style,
        layout=layout_wide,
    )
    slip_days = widgets.FloatText(value=config.expected_slip_escalation_days, description="Escalate days", style=style, layout=layout_half)
    low_float = widgets.FloatText(value=config.low_float_days, description="Low float days", style=style, layout=layout_half)
    overload = widgets.FloatText(value=config.overload_utilisation_threshold, description="Overload util.", style=style, layout=layout_half)
    severe_overload = widgets.FloatText(value=config.severe_overload_utilisation_threshold, description="Severe util.", style=style, layout=layout_half)

    # LLM widgets update environment variables only when the user clicks Ask LLM.
    model_name = widgets.Text(value=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), description="LLM model", style=style, layout=layout_half)
    api_key = widgets.Password(value=os.getenv("OPENAI_API_KEY", ""), description="OpenAI key", style=style, layout=layout_half)
    question = widgets.Textarea(
        value="Which actions should work centre owners and project managers prioritise first?",
        description="Question",
        style=style,
        layout=widgets.Layout(width="100%", height="95px"),
    )

    # Preview controls inspect generated outputs or action packs without opening CSV files manually.
    table_picker = widgets.Dropdown(options=["No outputs loaded"], description="Preview table", style=style, layout=layout_half)
    preview_rows = widgets.IntSlider(value=10, min=3, max=50, step=1, description="Rows", style=style, layout=layout_half)

    # Buttons are deliberately explicit: the notebook does not run models, ask LLMs, or create actions silently.
    run_pipeline_btn = widgets.Button(description="Run MVP Pipeline", icon="play", button_style="primary")
    load_outputs_btn = widgets.Button(description="Load Outputs", icon="folder-open")
    ask_llm_btn = widgets.Button(description="Ask LLM", icon="comments", button_style="success")
    action_agents_btn = widgets.Button(description="Generate Action Agents", icon="tasks", button_style="warning")
    preview_btn = widgets.Button(description="Preview Table", icon="table")
    refresh_btn = widgets.Button(description="Refresh Table List", icon="refresh")

    # Status and output panes provide lightweight operational feedback in the notebook UI.
    status = widgets.HTML(value="<b>Status:</b> Ready")
    log_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd", padding="8px", max_height="420px", overflow="auto"))
    preview_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd", padding="8px", max_height="420px", overflow="auto"))

    def set_status(message: str) -> None:
        status.value = f"<b>Status:</b> {message}"

    def make_config_from_controls() -> Config:
        if high_risk.value <= medium_risk.value:
            raise ValueError("High risk threshold must be greater than medium risk threshold.")
        # Return a new immutable Config rather than mutating the notebook-level CONFIG object.
        return replace(
            config,
            activity_path=Path(activity_path.value),
            capacity_path=Path(capacity_path.value),
            data_dictionary_path=Path(dictionary_path.value),
            output_dir=Path(output_dir.value),
            high_risk_threshold=float(high_risk.value),
            medium_risk_threshold=float(medium_risk.value),
            expected_slip_escalation_days=float(slip_days.value),
            low_float_days=float(low_float.value),
            overload_utilisation_threshold=float(overload.value),
            severe_overload_utilisation_threshold=float(severe_overload.value),
        )

    def refresh_table_options() -> None:
        # Options are rebuilt from both loaded outputs and generated action-agent packs.
        options: list[str] = []
        outputs = state.get("outputs") or {}
        action_packs = state.get("action_packs") or {}
        options.extend([f"output:{name}" for name in outputs.keys()])
        options.extend([f"agent:{name}" for name in action_packs.keys()])
        table_picker.options = options or ["No outputs loaded"]

    def on_run_pipeline(_button: Any) -> None:
        with log_output:
            clear_output(wait=True)
            try:
                run_config = make_config_from_controls()
                state["config"] = run_config
                set_status("Running MVP pipeline...")
                print("Running main() with selected inputs and thresholds. This may take a little while.")
                main(run_config)
                state["outputs"] = load_delivery_outputs(run_config)
                refresh_table_options()
                set_status("Pipeline complete and outputs loaded")
            except Exception as exc:
                set_status("Pipeline failed")
                print(f"Pipeline failed: {exc}")

    def on_load_outputs(_button: Any) -> None:
        with log_output:
            clear_output(wait=True)
            try:
                run_config = make_config_from_controls()
                state["config"] = run_config
                state["outputs"] = load_delivery_outputs(run_config)
                refresh_table_options()
                loaded = ", ".join(state["outputs"].keys()) if state["outputs"] else "none"
                set_status("Outputs loaded")
                print(f"Loaded output tables: {loaded}")
            except Exception as exc:
                set_status("Load failed")
                print(f"Load failed: {exc}")

    def on_ask_llm(_button: Any) -> None:
        with log_output:
            clear_output(wait=True)
            try:
                if api_key.value:
                    os.environ["OPENAI_API_KEY"] = api_key.value
                if model_name.value:
                    os.environ["OPENAI_MODEL"] = model_name.value
                outputs = state.get("outputs") or load_delivery_outputs(state.get("config", config))
                state["outputs"] = outputs
                refresh_table_options()
                set_status("Asking assistant...")
                ask_delivery_confidence_assistant(question.value, outputs=outputs, config=state.get("config", config), model=model_name.value)
                set_status("Assistant answered")
            except Exception as exc:
                set_status("Assistant failed")
                print(f"Assistant failed: {exc}")

    def on_action_agents(_button: Any) -> None:
        with log_output:
            clear_output(wait=True)
            try:
                outputs = state.get("outputs") or load_delivery_outputs(state.get("config", config))
                state["outputs"] = outputs
                set_status("Generating action-agent packs...")
                state["action_packs"] = create_recommended_action_outputs(outputs, state.get("config", config))
                refresh_table_options()
                preview_recommended_action_agents(outputs, state.get("config", config), top_n=int(preview_rows.value))
                set_status("Action-agent packs generated")
            except Exception as exc:
                set_status("Action-agent generation failed")
                print(f"Action-agent generation failed: {exc}")

    def on_preview(_button: Any) -> None:
        with preview_output:
            clear_output(wait=True)
            selected = table_picker.value
            if selected == "No outputs loaded":
                print("No table is loaded yet. Click Load Outputs or Run MVP Pipeline first.")
                return
            source, name = selected.split(":", 1)
            tables = state.get("outputs") if source == "output" else state.get("action_packs")
            df = (tables or {}).get(name, pd.DataFrame())
            print(f"{selected}: {len(df):,} rows x {len(df.columns):,} columns")
            display(df.head(int(preview_rows.value)))

    run_pipeline_btn.on_click(on_run_pipeline)
    load_outputs_btn.on_click(on_load_outputs)
    ask_llm_btn.on_click(on_ask_llm)
    action_agents_btn.on_click(on_action_agents)
    preview_btn.on_click(on_preview)
    refresh_btn.on_click(lambda _button: refresh_table_options())

    paths_box = widgets.VBox([activity_path, capacity_path, dictionary_path, output_dir])
    thresholds_box = widgets.VBox([high_risk, medium_risk, widgets.HBox([slip_days, low_float]), widgets.HBox([overload, severe_overload])])
    llm_box = widgets.VBox([widgets.HBox([model_name, api_key]), question, widgets.HBox([ask_llm_btn, action_agents_btn])])
    run_box = widgets.HBox([run_pipeline_btn, load_outputs_btn, refresh_btn])
    preview_box = widgets.VBox([widgets.HBox([table_picker, preview_rows, preview_btn]), preview_output])

    panel = widgets.VBox(
        [
            widgets.HTML("<h3>Delivery Confidence Assistant Control Panel</h3>"),
            status,
            widgets.Accordion(children=[paths_box, thresholds_box, llm_box, preview_box]),
            run_box,
            log_output,
        ]
    )
    panel.children[2].set_title(0, "Inputs and outputs")
    panel.children[2].set_title(1, "Risk thresholds")
    panel.children[2].set_title(2, "LLM and action agents")
    panel.children[2].set_title(3, "Preview tables")

    display(panel)
    refresh_table_options()
    return panel


# Launch the GUI. If ipywidgets is missing, this prints the install instruction instead.
delivery_control_panel = launch_delivery_confidence_control_panel(CONFIG)

