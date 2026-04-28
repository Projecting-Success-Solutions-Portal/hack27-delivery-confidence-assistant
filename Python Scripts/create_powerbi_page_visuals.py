"""
Render static Power BI-style page images from Delivery Confidence Assistant outputs.

The visuals are generated from the CSVs in `powerbi_outputs`, not from invented
mock data. They are intended as page design references for building the report
in Power BI.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, Wedge


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "powerbi_outputs"
VISUAL_DIR = OUTPUT_DIR / "page_visuals"

NAVY = "#15324A"
TEAL = "#0E7C86"
LIGHT_TEAL = "#DDEFF0"
AMBER = "#E5A100"
RED = "#C43C39"
GREEN = "#2E7D32"
GREY = "#6B7280"
LIGHT_GREY = "#EEF2F5"
MID_GREY = "#CBD5E1"
INK = "#1F2933"
WHITE = "#FFFFFF"

RISK_COLORS = {"High": RED, "Medium": AMBER, "Low": TEAL}
FIVE_CARD_SPANS = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24)]
DISPLAY_NAMES = {
    "Activity ID": "Activity",
    "P6 Level 2 Org": "Programme",
    "Work Centre Code": "Work Centre",
    "risk_band": "Risk",
    "predicted_future_slip_probability": "Slip Prob",
    "predicted_future_slip_size_days": "Slip Days",
    "recommendation": "Recommendation",
    "recommendation_type": "Action Type",
    "owner_role": "Owner",
    "action_priority": "Priority",
    "action_status": "Status",
    "combined_behaviour_diagnosis": "Diagnosis",
    "programme_archetype": "Archetype",
    "programme_archetype_confidence": "Confidence",
    "programme_archetype_reason": "Reason",
    "workcentre_archetype_rule": "Archetype",
    "workcentre_archetype_confidence": "Confidence",
    "workcentre_archetype_reason": "Reason",
    "planning_stability_score": "Stability",
    "high_risk_task_count": "High Risk",
    "committed_exposure_rate": "Committed Exposure",
    "Utilisation": "Utilisation",
    "recent_overload_frequency": "Recent Overload",
    "programme_archetype": "Programme Behaviour",
    "workcentre_archetype_rule": "Work Centre Behaviour",
    "open_task_count": "Open Tasks",
    "committed_at_risk": "Committed At Risk",
    "actual_future_slip_rate": "Observed Slip Rate",
    "actual_future_slip_rate_pct": "Observed Slip %",
    "programme_cluster": "Programme Cluster",
    "workcentre_cluster": "Work Centre Cluster",
    "programme_outlier_flag": "Programme Outlier",
    "workcentre_outlier_flag": "Work Centre Outlier",
}


def ap_sort_key(value: object) -> int:
    """Sort YYYY-P## accounting-period labels."""

    text = str(value)
    if "-P" not in text:
        return 0
    year, period = text.split("-P", 1)
    return int(year) * 100 + int(period)


def clean_numeric(series: pd.Series) -> pd.Series:
    """Coerce a series to numeric with NaNs preserved."""

    return pd.to_numeric(series, errors="coerce")


def load_outputs() -> dict[str, pd.DataFrame]:
    """Load all required output tables."""

    tables = {
        "tasks": pd.read_csv(OUTPUT_DIR / "task_snapshot_scored.csv"),
        "programmes": pd.read_csv(OUTPUT_DIR / "programme_snapshot_features.csv"),
        "workcentres": pd.read_csv(OUTPUT_DIR / "workcentre_snapshot_features.csv"),
        "executive": pd.read_csv(OUTPUT_DIR / "executive_summary_snapshot.csv"),
        "metrics": pd.read_csv(OUTPUT_DIR / "model_metrics.csv"),
        "quality": pd.read_csv(OUTPUT_DIR / "data_quality_checks.csv"),
        "clusters": pd.read_csv(OUTPUT_DIR / "clustering_summary.csv"),
    }
    optional_tables = {
        "guide": OUTPUT_DIR / "powerbi_report_guide.csv",
        "relationships": OUTPUT_DIR / "powerbi_relationships.csv",
    }
    for key, path in optional_tables.items():
        if path.exists():
            tables[key] = pd.read_csv(path)

    for df in tables.values():
        if "Snapshot AP" in df.columns:
            df["Snapshot AP"] = df["Snapshot AP"].astype(str)

    task_numeric = [
        "classification_risk_score",
        "predicted_future_slip_probability",
        "predicted_future_slip_size_days",
        "predicted_future_slip_class",
        "future_slip_size_days",
        "action_priority_rank",
        "Remaining Hours",
        "Total Float Live",
    ]
    for col in task_numeric:
        if col in tables["tasks"].columns:
            tables["tasks"][col] = clean_numeric(tables["tasks"][col])

    programme_numeric = [
        "open_task_count",
        "high_risk_task_count",
        "committed_task_at_risk_count",
        "avg_predicted_slip_probability",
        "avg_predicted_slip_size_days",
        "planning_stability_score",
        "forecast_movement_frequency",
        "prop_open_tasks_drifting_later",
        "programme_volatility_score",
        "avg_forecast_drift_days",
        "deleted_activity_rate",
        "committed_exposure_rate",
    ]
    for col in programme_numeric:
        if col in tables["programmes"].columns:
            tables["programmes"][col] = clean_numeric(tables["programmes"][col])

    workcentre_numeric = [
        "Utilisation",
        "Capacity Variance Hrs",
        "Forecast Capacity Hrs",
        "Forecast Demand Hrs",
        "Actual Capacity Hrs",
        "Actual Demand Hrs",
        "workcentre_pressure_score",
        "recent_overload_frequency",
        "high_risk_task_count",
        "committed_task_at_risk_count",
        "avg_predicted_slip_probability",
        "avg_predicted_slip_size_days",
        "forecast_demand_capacity_gap_hrs",
        "actual_demand_capacity_gap_hrs",
        "overload_flag",
        "severe_overload_flag",
    ]
    for col in workcentre_numeric:
        if col in tables["workcentres"].columns:
            tables["workcentres"][col] = clean_numeric(tables["workcentres"][col])

    for col in [
        "overall_open_tasks",
        "high_risk_tasks",
        "medium_or_high_risk_tasks",
        "committed_tasks_at_risk",
        "open_actions",
        "high_risk_rate",
        "committed_at_risk_rate",
        "avg_predicted_slip_size_days",
    ]:
        if col in tables["executive"].columns:
            tables["executive"][col] = clean_numeric(tables["executive"][col])

    return tables


def latest_snapshot(df: pd.DataFrame) -> str:
    """Return latest Snapshot AP in a dataframe."""

    return sorted(df["Snapshot AP"].dropna().unique(), key=ap_sort_key)[-1]


def setup_page(title: str, subtitle: str) -> tuple[plt.Figure, GridSpec]:
    """Create a 16:9 dashboard canvas."""

    fig = plt.figure(figsize=(19.2, 10.8), dpi=150, facecolor=WHITE)
    fig.text(0.025, 0.965, "Delivery Confidence Assistant", fontsize=16, fontweight="bold", color=NAVY)
    fig.text(0.025, 0.925, title, fontsize=28, fontweight="bold", color=INK)
    fig.text(0.025, 0.895, subtitle, fontsize=11, color=GREY)
    fig.add_artist(Rectangle((0, 0.875), 1, 0.003, transform=fig.transFigure, color=LIGHT_GREY, ec="none"))
    gs = GridSpec(18, 24, figure=fig, left=0.025, right=0.985, top=0.86, bottom=0.045, wspace=0.75, hspace=1.05)
    return fig, gs


def style_panel(ax: plt.Axes, title: str | None = None) -> None:
    """Apply dashboard panel styling."""

    ax.set_facecolor(WHITE)
    for spine in ax.spines.values():
        spine.set_color(MID_GREY)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=GREY, labelsize=8)
    if title:
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)


def add_card(fig: plt.Figure, ax: plt.Axes, label: str, value: str, accent: str = TEAL, note: str = "") -> None:
    """Draw a KPI card."""

    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=WHITE, ec=MID_GREY, lw=1.0))
    ax.add_patch(Rectangle((0, 0), 0.025, 1, transform=ax.transAxes, fc=accent, ec="none"))
    ax.text(0.07, 0.70, label, transform=ax.transAxes, fontsize=9, color=GREY, fontweight="bold")
    value_font_size = 15 if "\n" in str(value) or len(str(value)) > 18 else 21
    ax.text(0.07, 0.36, value, transform=ax.transAxes, fontsize=value_font_size, color=INK, fontweight="bold")
    if note:
        ax.text(0.07, 0.13, note, transform=ax.transAxes, fontsize=8, color=GREY)


def draw_table(
    ax: plt.Axes,
    df: pd.DataFrame,
    cols: list[str],
    title: str,
    max_rows: int = 8,
    col_widths: list[float] | None = None,
) -> None:
    """Draw a compact table inside an axis."""

    ax.axis("off")
    style_panel(ax, title)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    table_df = df.loc[:, [c for c in cols if c in df.columns]].head(max_rows).copy()
    for col in table_df.columns:
        table_df[col] = table_df[col].map(lambda x: wrap_text(format_cell(x), 26))
    table_df = table_df.rename(columns=DISPLAY_NAMES)
    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 0.90],
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.2)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(LIGHT_GREY)
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color(WHITE)
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#FAFBFC" if row % 2 == 0 else WHITE)


def format_cell(value: object) -> str:
    """Format table cell values."""

    if pd.isna(value):
        return ""
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:,.0f}"
        return f"{value:.2f}"
    return str(value)


def wrap_text(text: str, width: int) -> str:
    """Wrap text for table cells."""

    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False)) if len(text) > width else text


def save_page(fig: plt.Figure, filename: str) -> Path:
    """Save a page image."""

    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    path = VISUAL_DIR / filename
    fig.savefig(path, facecolor=WHITE, bbox_inches="tight")
    plt.close(fig)
    return path


def horizontal_bar(ax: plt.Axes, labels: Iterable[str], values: Iterable[float], colors: Iterable[str], title: str) -> None:
    """Draw a tidy horizontal bar chart."""

    labels = list(labels)
    values = list(values)
    y = np.arange(len(labels))
    ax.barh(y, values, color=list(colors), height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.8)
    style_panel(ax, title)


def draw_matrix_heatmap(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    title: str,
    cmap: str = "YlOrRd",
    value_fmt: str = ".0f",
    max_rows: int = 12,
) -> None:
    """Draw a compact heatmap using matplotlib only."""

    pivot = pivot.copy().head(max_rows)
    data = pivot.fillna(0).to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=7)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if data.shape[0] * data.shape[1] <= 120:
                ax.text(j, i, format(data[i, j], value_fmt), ha="center", va="center", fontsize=6, color=INK)
    style_panel(ax, title)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)


def create_executive_summary(tables: dict[str, pd.DataFrame]) -> Path:
    """Render executive summary page."""

    tasks = tables["tasks"]
    executive = tables["executive"].sort_values("Snapshot AP", key=lambda s: s.map(ap_sort_key))
    programmes = tables["programmes"]
    workcentres = tables["workcentres"]
    latest = latest_snapshot(tasks)
    latest_tasks = tasks[tasks["Snapshot AP"] == latest]
    latest_programmes = programmes[programmes["Snapshot AP"] == latest]
    latest_workcentres = workcentres[workcentres["Snapshot AP"] == latest]
    latest_exec_rows = executive[executive["Snapshot AP"] == latest]
    latest_exec = latest_exec_rows.iloc[0] if not latest_exec_rows.empty else pd.Series(dtype=object)

    fig, gs = setup_page(
        "Executive Summary",
        f"Latest snapshot {latest}: where committed work is under threat and where action is needed first.",
    )

    kpis = [
        ("Open Tasks", f"{len(latest_tasks):,}", TEAL, "scored open snapshots"),
        ("High Risk Tasks", f"{latest_tasks['risk_band'].eq('High').sum():,}", RED, "risk band = High"),
        ("Committed At Risk", f"{(latest_tasks['risk_band'].eq('High') & latest_tasks['is_committed'].astype(str).eq('True')).sum():,}", AMBER, "high risk and committed"),
        ("Open Actions", f"{int(latest_exec.get('open_actions', latest_tasks['risk_band'].eq('High').sum())):,}", RED, "act now or review"),
        ("Avg Expected Slip", f"{latest_tasks['predicted_future_slip_size_days'].mean():.1f}d", NAVY, "future slip size"),
    ]
    for i, (label, value, color, note) in enumerate(kpis):
        start, end = FIVE_CARD_SPANS[i]
        add_card(fig, fig.add_subplot(gs[0:3, start:end]), label, value, color, note)

    ax_trend = fig.add_subplot(gs[4:10, 0:11])
    ax_trend.plot(executive["Snapshot AP"], executive["high_risk_tasks"], marker="o", color=RED, lw=2.5, label="High risk tasks")
    ax_trend.plot(executive["Snapshot AP"], executive["committed_tasks_at_risk"], marker="o", color=AMBER, lw=2.5, label="Committed at risk")
    observed = (
        tasks[tasks["label_known"].astype(str).eq("True")]
        .groupby("Snapshot AP")["slips_further_than_snapshot_forecast"]
        .apply(lambda s: clean_numeric(s).fillna(0).sum())
        .reindex(executive["Snapshot AP"])
        .fillna(0)
    )
    ax_trend.plot(executive["Snapshot AP"], observed, marker="s", color=NAVY, lw=1.8, linestyle="--", label="Observed future slips")
    ax_trend.fill_between(range(len(executive)), executive["high_risk_tasks"], color=RED, alpha=0.08)
    ax_trend.set_xticks(range(len(executive)))
    ax_trend.set_xticklabels(executive["Snapshot AP"], rotation=45, ha="right")
    ax_trend.set_ylabel("Tasks")
    ax_trend.legend(frameon=False, fontsize=8)
    ax_trend.grid(axis="y", color=LIGHT_GREY)
    style_panel(ax_trend, "Risk Trend By Snapshot")

    hotspot = latest_programmes.sort_values("high_risk_task_count", ascending=False).head(8)
    ax_hotspot = fig.add_subplot(gs[4:10, 12:18])
    horizontal_bar(
        ax_hotspot,
        hotspot["P6 Level 2 Org"],
        hotspot["high_risk_task_count"],
        [RED] * len(hotspot),
        "Programme Hotspots",
    )
    ax_hotspot.set_xlabel("High risk tasks")

    pressure = latest_workcentres.sort_values("workcentre_pressure_score", ascending=False).head(8)
    ax_wc = fig.add_subplot(gs[4:10, 19:24])
    horizontal_bar(
        ax_wc,
        pressure["Work Centre Code"],
        pressure["workcentre_pressure_score"],
        [AMBER if v < 0.85 else RED for v in pressure["workcentre_pressure_score"]],
        "Most Pressured Work Centres",
    )
    ax_wc.set_xlabel("Pressure score")

    if "action_priority_rank" in latest_tasks.columns:
        top_actions = latest_tasks.sort_values(
            ["action_priority_rank", "predicted_future_slip_probability", "predicted_future_slip_size_days"],
            ascending=[True, False, False],
        )
    else:
        top_actions = latest_tasks.sort_values(
            ["predicted_future_slip_probability", "predicted_future_slip_size_days"],
            ascending=False,
        )
    ax_table = fig.add_subplot(gs[11:18, 0:24])
    table_cols = [
        "Activity ID",
        "P6 Level 2 Org",
        "Work Centre Code",
        "risk_band",
        "action_priority",
        "owner_role",
        "recommendation_type",
        "combined_behaviour_diagnosis",
    ]
    table_cols = [col for col in table_cols if col in top_actions.columns]
    draw_table(
        ax_table,
        top_actions,
        table_cols,
        "Top Intervention Queue",
        max_rows=6,
        col_widths=[0.08, 0.12, 0.12, 0.07, 0.13, 0.11, 0.16, 0.21][: len(table_cols)],
    )
    return save_page(fig, "01_executive_summary.png")


def create_programme_planning_view(tables: dict[str, pd.DataFrame]) -> Path:
    """Render programme planning page."""

    programmes = tables["programmes"].sort_values("Snapshot AP", key=lambda s: s.map(ap_sort_key))
    tasks = tables["tasks"]
    latest = latest_snapshot(programmes)
    latest_programmes = programmes[programmes["Snapshot AP"] == latest].copy()

    fig, gs = setup_page(
        "Programme Planning View",
        "Planning credibility, drift, volatility, committed exposure, clusters, and rule-based archetype reasons.",
    )

    kpis = [
        ("Planning Stability", f"{latest_programmes['planning_stability_score'].mean():.2f}", TEAL, "average score"),
        ("Movement Frequency", f"{latest_programmes['forecast_movement_frequency'].mean():.1%}", AMBER, "forecast changes"),
        ("Tasks Drifting Later", f"{latest_programmes['prop_open_tasks_drifting_later'].mean():.1%}", RED, "open task share"),
        ("Deleted Activity Rate", f"{latest_programmes['deleted_activity_rate'].mean():.1%}", GREY, "volatility signal"),
        ("Committed Exposure", f"{latest_programmes['committed_exposure_rate'].mean():.1%}", NAVY, "open committed share"),
    ]
    for i, (label, value, color, note) in enumerate(kpis):
        start, end = FIVE_CARD_SPANS[i]
        add_card(fig, fig.add_subplot(gs[0:3, start:end]), label, value, color, note)

    ax_scatter = fig.add_subplot(gs[4:11, 0:12])
    archetypes = latest_programmes["programme_archetype"].fillna("unknown")
    color_map = {
        "stable planning": TEAL,
        "gradual drift": AMBER,
        "repeated slippage": RED,
        "volatile replanning": NAVY,
        "late recovery": GREEN,
    }
    colors = archetypes.map(color_map).fillna(GREY)
    sizes = 80 + latest_programmes["open_task_count"].fillna(0) * 6
    ax_scatter.scatter(
        latest_programmes["programme_volatility_score"],
        latest_programmes["avg_forecast_drift_days"],
        s=sizes,
        c=colors,
        alpha=0.78,
        edgecolor=WHITE,
        linewidth=1.2,
    )
    for _, row in latest_programmes.iterrows():
        ax_scatter.text(row["programme_volatility_score"] + 0.15, row["avg_forecast_drift_days"], row["P6 Level 2 Org"], fontsize=8)
    ax_scatter.axhline(0, color=MID_GREY, lw=1)
    ax_scatter.set_xlabel("Programme volatility score")
    ax_scatter.set_ylabel("Average forecast drift days")
    ax_scatter.grid(color=LIGHT_GREY)
    style_panel(ax_scatter, "Programme Drift vs Volatility")

    pivot = programmes.pivot_table(
        index="P6 Level 2 Org",
        columns="Snapshot AP",
        values="high_risk_task_count",
        aggfunc="sum",
    )
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    ax_heat = fig.add_subplot(gs[4:11, 13:24])
    draw_matrix_heatmap(ax_heat, pivot, "High Risk Task Count By Programme And Snapshot", cmap="YlOrRd")

    ax_table = fig.add_subplot(gs[12:18, 0:24])
    draw_table(
        ax_table,
        latest_programmes.sort_values(["high_risk_task_count", "committed_exposure_rate"], ascending=False),
        [
            "P6 Level 2 Org",
            "programme_archetype",
            "programme_archetype_confidence",
            "programme_archetype_reason",
            "planning_stability_score",
            "high_risk_task_count",
            "committed_exposure_rate",
        ],
        "Programme Action Matrix",
        max_rows=8,
        col_widths=[0.12, 0.12, 0.10, 0.34, 0.11, 0.10, 0.11],
    )
    return save_page(fig, "02_programme_planning_view.png")


def create_workcentre_delivery_view(tables: dict[str, pd.DataFrame]) -> Path:
    """Render work-centre delivery page."""

    workcentres = tables["workcentres"].sort_values("Snapshot AP", key=lambda s: s.map(ap_sort_key))
    latest = latest_snapshot(workcentres)
    latest_wc = workcentres[workcentres["Snapshot AP"] == latest].copy()

    fig, gs = setup_page(
        "Work Centre Delivery View",
        "Capacity pressure, overload behaviour, constrained work centres, and risky-task concentration.",
    )

    severe = latest_wc["severe_overload_flag"].fillna(0).gt(0).sum()
    overloaded = latest_wc["overload_flag"].fillna(0).gt(0).sum()
    high_risk_constrained = latest_wc.loc[
        latest_wc["workcentre_archetype_rule"].isin(["overloaded", "chronically constrained"]),
        "high_risk_task_count",
    ].sum()
    kpis = [
        ("Avg Utilisation", f"{latest_wc['Utilisation'].mean():.1%}", TEAL, "latest snapshot"),
        ("Overloaded Centres", f"{overloaded:,}", AMBER, "utilisation >= 100%"),
        ("Severe Overload", f"{severe:,}", RED, "utilisation >= 115%"),
        ("Capacity Variance", f"{latest_wc['Capacity Variance Hrs'].sum():,.0f}h", NAVY, "actual capacity less demand"),
        ("High Risk In Constraint", f"{high_risk_constrained:,.0f}", RED, "risky tasks"),
    ]
    for i, (label, value, color, note) in enumerate(kpis):
        start, end = FIVE_CARD_SPANS[i]
        add_card(fig, fig.add_subplot(gs[0:3, start:end]), label, value, color, note)

    top_wc = workcentres.groupby("Work Centre Code")["high_risk_task_count"].sum().sort_values(ascending=False).head(12).index
    pivot = workcentres[workcentres["Work Centre Code"].isin(top_wc)].pivot_table(
        index="Work Centre Code",
        columns="Snapshot AP",
        values="Utilisation",
        aggfunc="mean",
    )
    pivot = pivot.loc[top_wc]
    ax_heat = fig.add_subplot(gs[4:11, 0:10])
    draw_matrix_heatmap(ax_heat, pivot, "Utilisation Heatmap", cmap="YlOrRd", value_fmt=".1f", max_rows=12)

    ax_combo = fig.add_subplot(gs[4:11, 11:17])
    agg = workcentres.groupby("Snapshot AP").agg(
        forecast_capacity=("Forecast Capacity Hrs", "sum"),
        forecast_demand=("Forecast Demand Hrs", "sum"),
        actual_capacity=("Actual Capacity Hrs", "sum"),
        actual_demand=("Actual Demand Hrs", "sum"),
    ).reset_index().sort_values("Snapshot AP", key=lambda s: s.map(ap_sort_key))
    x = np.arange(len(agg))
    ax_combo.plot(x, agg["forecast_capacity"], color=TEAL, lw=2.0, marker="o", label="Forecast capacity")
    ax_combo.plot(x, agg["forecast_demand"], color=AMBER, lw=2.0, marker="o", label="Forecast demand")
    ax_combo.plot(x, agg["actual_capacity"], color=NAVY, lw=1.8, linestyle="--", marker="s", label="Actual capacity")
    ax_combo.plot(x, agg["actual_demand"], color=RED, lw=1.8, linestyle="--", marker="s", label="Actual demand")
    ax_combo.set_xticks(x)
    ax_combo.set_xticklabels(agg["Snapshot AP"], rotation=45, ha="right")
    ax_combo.set_ylabel("Hours")
    ax_combo.legend(frameon=False, fontsize=7)
    ax_combo.grid(axis="y", color=LIGHT_GREY)
    style_panel(ax_combo, "Demand vs Capacity Over Time")

    ax_scatter = fig.add_subplot(gs[4:11, 18:24])
    archetype_colors = latest_wc["workcentre_archetype_rule"].map(
        {
            "reliable delivery": TEAL,
            "improving": GREEN,
            "inconsistent": AMBER,
            "overloaded": RED,
            "chronically constrained": NAVY,
        }
    ).fillna(GREY)
    ax_scatter.scatter(
        latest_wc["workcentre_pressure_score"],
        latest_wc["avg_predicted_slip_probability"],
        s=80 + latest_wc["high_risk_task_count"].fillna(0) * 25,
        c=archetype_colors,
        alpha=0.78,
        edgecolor=WHITE,
        linewidth=1.0,
    )
    ax_scatter.set_xlabel("Pressure score")
    ax_scatter.set_ylabel("Avg predicted slip probability")
    ax_scatter.grid(color=LIGHT_GREY)
    style_panel(ax_scatter, "Pressure vs Task Risk")

    ax_table = fig.add_subplot(gs[12:18, 0:24])
    draw_table(
        ax_table,
        latest_wc.sort_values(["workcentre_pressure_score", "high_risk_task_count"], ascending=False),
        [
            "Work Centre Code",
            "workcentre_archetype_rule",
            "workcentre_archetype_confidence",
            "workcentre_archetype_reason",
            "Utilisation",
            "recent_overload_frequency",
            "high_risk_task_count",
        ],
        "Work Centre Pressure Detail",
        max_rows=8,
        col_widths=[0.12, 0.13, 0.10, 0.38, 0.08, 0.10, 0.09],
    )
    return save_page(fig, "03_workcentre_delivery_view.png")


def create_task_confidence_explainer(tables: dict[str, pd.DataFrame]) -> Path:
    """Render task confidence explainer page."""

    tasks = tables["tasks"].copy()
    latest = latest_snapshot(tasks)
    latest_tasks = tasks[tasks["Snapshot AP"] == latest].copy()
    if "action_priority_rank" in latest_tasks.columns:
        ranked = latest_tasks.sort_values(
            ["action_priority_rank", "predicted_future_slip_probability", "predicted_future_slip_size_days"],
            ascending=[True, False, False],
        )
    else:
        ranked = latest_tasks.sort_values(
            ["predicted_future_slip_probability", "predicted_future_slip_size_days"],
            ascending=False,
        )
    selected = ranked.iloc[0]

    fig, gs = setup_page(
        "Task Confidence Explainer",
        "Why a selected task is at risk, how large the expected slip is, and what action should happen next.",
    )

    ax_list = fig.add_subplot(gs[1:18, 0:8])
    draw_table(
        ax_list,
        ranked,
        ["Activity ID", "P6 Level 2 Org", "Work Centre Code", "risk_band", "predicted_future_slip_probability", "predicted_future_slip_size_days"],
        "Ranked Task Risk List",
        max_rows=13,
        col_widths=[0.13, 0.18, 0.20, 0.12, 0.19, 0.18],
    )

    ax_detail = fig.add_subplot(gs[0:8, 9:16])
    ax_detail.axis("off")
    ax_detail.add_patch(Rectangle((0, 0), 1, 1, transform=ax_detail.transAxes, fc=WHITE, ec=MID_GREY, lw=1.0))
    ax_detail.text(0.04, 0.88, "Selected Task", fontsize=13, fontweight="bold", color=INK, transform=ax_detail.transAxes)
    fields = [
        ("Activity", selected["Activity ID"]),
        ("Description", selected.get("Activity Description", "")),
        ("Programme", selected["P6 Level 2 Org"]),
        ("Work Centre", selected["Work Centre Code"]),
        ("Risk Band", selected["risk_band"]),
        ("Priority", selected.get("action_priority", "")),
        ("Expected Slip", f"{selected['predicted_future_slip_size_days']:.1f} days"),
    ]
    y = 0.76
    for label, value in fields:
        ax_detail.text(0.04, y, label, fontsize=8, color=GREY, fontweight="bold", transform=ax_detail.transAxes)
        ax_detail.text(0.28, y, wrap_text(str(value), 42), fontsize=9, color=INK, transform=ax_detail.transAxes)
        y -= 0.105

    ax_timeline = fig.add_subplot(gs[9:13, 9:16])
    dates = pd.to_datetime(
        [selected.get("Baseline Finish Date"), selected.get("Forecast Finish Date")],
        errors="coerce",
    )
    labels = ["Baseline", "Snapshot Forecast"]
    yvals = [1, 1]
    ax_timeline.plot(dates, yvals, color=MID_GREY, lw=2)
    ax_timeline.scatter(dates, yvals, s=[160, 180], color=[TEAL, RED], edgecolor=WHITE, linewidth=1.2, zorder=3)
    for date, label in zip(dates, labels):
        if pd.notna(date):
            ax_timeline.text(date, 1.05, label, ha="center", fontsize=8, color=INK)
    ax_timeline.set_yticks([])
    ax_timeline.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_timeline.set_ylim(0.8, 1.25)
    style_panel(ax_timeline, "Forecast vs Baseline Timeline")

    ax_gauge = fig.add_subplot(gs[0:8, 17:24])
    ax_gauge.axis("off")
    prob = float(selected["predicted_future_slip_probability"])
    ax_gauge.add_patch(Wedge((0.5, 0.36), 0.42, 180, 360, width=0.10, transform=ax_gauge.transAxes, fc=LIGHT_GREY, ec="none"))
    ax_gauge.add_patch(Wedge((0.5, 0.36), 0.42, 180, 180 + 180 * prob, width=0.10, transform=ax_gauge.transAxes, fc=RISK_COLORS.get(selected["risk_band"], TEAL), ec="none"))
    ax_gauge.text(0.5, 0.36, f"{prob:.0%}", ha="center", va="center", fontsize=30, fontweight="bold", color=INK, transform=ax_gauge.transAxes)
    ax_gauge.text(0.5, 0.12, "Predicted Future Slip Probability", ha="center", fontsize=10, color=GREY, transform=ax_gauge.transAxes)
    ax_gauge.add_patch(Rectangle((0, 0), 1, 1, transform=ax_gauge.transAxes, fc="none", ec=MID_GREY, lw=1.0))

    ax_drivers = fig.add_subplot(gs[9:13, 17:24])
    driver_text = str(selected.get("top_3_risk_drivers", ""))
    drivers = [d.strip() for d in driver_text.split(";") if d.strip()][:3]
    if not drivers:
        drivers = ["No strong driver"]
    values = list(range(len(drivers), 0, -1))
    horizontal_bar(ax_drivers, drivers, values, [RED, AMBER, TEAL][: len(drivers)], "Top Risk Drivers")
    ax_drivers.set_xticks([])

    ax_rec = fig.add_subplot(gs[14:18, 9:24])
    ax_rec.axis("off")
    ax_rec.add_patch(Rectangle((0, 0), 1, 1, transform=ax_rec.transAxes, fc="#FFF8E8", ec=AMBER, lw=1.2))
    ax_rec.text(0.03, 0.78, "Recommended Action", fontsize=14, fontweight="bold", color=INK, transform=ax_rec.transAxes)
    ax_rec.text(0.03, 0.54, wrap_text(str(selected["recommendation"]), 120), fontsize=12, color=INK, transform=ax_rec.transAxes)
    ax_rec.text(
        0.03,
        0.27,
        f"{selected.get('recommendation_type', 'Action')} | Owner: {selected.get('owner_role', 'Planner')}",
        fontsize=10,
        color=INK,
        transform=ax_rec.transAxes,
    )
    ax_rec.text(
        0.03,
        0.11,
        wrap_text(str(selected.get("combined_behaviour_diagnosis", "")), 120),
        fontsize=9,
        color=GREY,
        transform=ax_rec.transAxes,
    )
    return save_page(fig, "04_task_confidence_explainer.png")


def recommendation_type(text: object) -> str:
    """Classify recommendation text into an action type."""

    value = str(text).lower()
    if "protect" in value:
        return "Protect committed work"
    if "escalate" in value:
        return "Escalate programme"
    if "rebalance" in value or "capacity" in value:
        return "Rebalance capacity"
    if "review" in value:
        return "Review task plan"
    if "monitor" in value:
        return "Monitor"
    return "Validate forecast"


def create_recommendation_action_view(tables: dict[str, pd.DataFrame]) -> Path:
    """Render recommendation action page."""

    tasks = tables["tasks"].copy()
    latest = latest_snapshot(tasks)
    latest_tasks = tasks[tasks["Snapshot AP"] == latest].copy()
    if "recommendation_type" not in latest_tasks.columns:
        latest_tasks["recommendation_type"] = latest_tasks["recommendation"].map(recommendation_type)
    if "action_status" not in latest_tasks.columns:
        latest_tasks["action_status"] = np.where(latest_tasks["risk_band"].eq("High"), "Open action", "Monitor")
    if "owner_role" not in latest_tasks.columns:
        latest_tasks["owner_role"] = np.select(
            [
                latest_tasks["recommendation_type"].eq("Rebalance capacity"),
                latest_tasks["recommendation_type"].eq("Escalate programme"),
                latest_tasks["recommendation_type"].eq("Protect committed work"),
            ],
            ["Work Centre Lead", "Programme Manager", "Delivery Lead"],
            default="Planner",
        )
    if "action_priority_rank" not in latest_tasks.columns:
        latest_tasks["action_priority_rank"] = np.where(latest_tasks["risk_band"].eq("High"), 2, 3)
    if "action_priority" not in latest_tasks.columns:
        latest_tasks["action_priority"] = np.where(latest_tasks["risk_band"].eq("High"), "2 - Review this period", "3 - Monitor closely")
    action_queue = latest_tasks.sort_values(
        ["action_priority_rank", "predicted_future_slip_probability", "predicted_future_slip_size_days"],
        ascending=[True, False, False],
    )

    fig, gs = setup_page(
        "Recommendation Action View",
        "A prioritised action queue translating risk predictions into practical interventions.",
    )

    high = latest_tasks["risk_band"].eq("High")
    open_action = latest_tasks["action_status"].eq("Open action")
    kpis = [
        ("Actions Required", f"{len(latest_tasks):,}", TEAL, "open scored tasks"),
        ("Open Actions", f"{open_action.sum():,}", RED, "act now or review"),
        ("Committed To Protect", f"{(high & latest_tasks['is_committed'].astype(str).eq('True')).sum():,}", AMBER, "committed and high risk"),
        ("Capacity Actions", f"{latest_tasks['recommendation_type'].eq('Rebalance capacity').sum():,}", NAVY, "rebalance/load actions"),
        ("Expected Slip Exposure", f"{latest_tasks['predicted_future_slip_size_days'].sum():,.0f}d", RED, "sum predicted slip"),
    ]
    for i, (label, value, color, note) in enumerate(kpis):
        start, end = FIVE_CARD_SPANS[i]
        add_card(fig, fig.add_subplot(gs[0:3, start:end]), label, value, color, note)

    ax_bar = fig.add_subplot(gs[4:10, 0:8])
    rec_counts = latest_tasks.groupby(["recommendation_type", "risk_band"]).size().unstack(fill_value=0)
    for risk in ["Low", "Medium", "High"]:
        if risk not in rec_counts.columns:
            rec_counts[risk] = 0
    rec_counts = rec_counts[["Low", "Medium", "High"]].sort_values("High", ascending=True)
    left = np.zeros(len(rec_counts))
    y = np.arange(len(rec_counts))
    for risk in ["Low", "Medium", "High"]:
        ax_bar.barh(y, rec_counts[risk], left=left, color=RISK_COLORS[risk], label=risk)
        left += rec_counts[risk].to_numpy()
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(rec_counts.index, fontsize=8)
    ax_bar.set_xlabel("Tasks")
    ax_bar.legend(frameon=False, fontsize=8, loc="lower right")
    style_panel(ax_bar, "Actions By Recommendation Type")

    hotspot = latest_tasks.pivot_table(
        index="P6 Level 2 Org",
        columns="Work Centre Code",
        values="Activity ID",
        aggfunc="count",
        fill_value=0,
    )
    hotspot = hotspot.loc[hotspot.sum(axis=1).sort_values(ascending=False).head(6).index]
    hotspot = hotspot[hotspot.sum(axis=0).sort_values(ascending=False).head(8).index]
    ax_hot = fig.add_subplot(gs[4:10, 9:17])
    draw_matrix_heatmap(ax_hot, hotspot, "Programme x Work Centre Action Hotspots", cmap="YlOrRd", value_fmt=".0f", max_rows=8)

    ax_status = fig.add_subplot(gs[4:10, 18:24])
    status_counts = latest_tasks["action_status"].value_counts()
    colors = [RED if label == "Open action" else AMBER if label == "Monitor" else TEAL for label in status_counts.index]
    ax_status.pie(status_counts.values, labels=status_counts.index, autopct="%1.0f%%", startangle=90, colors=colors, textprops={"fontsize": 9})
    style_panel(ax_status, "Action Status")

    ax_table = fig.add_subplot(gs[11:18, 0:24])
    draw_table(
        ax_table,
        action_queue,
        [
            "Activity ID",
            "P6 Level 2 Org",
            "Work Centre Code",
            "risk_band",
            "action_priority",
            "recommendation_type",
            "owner_role",
            "combined_behaviour_diagnosis",
        ],
        "Action Queue",
        max_rows=7,
        col_widths=[0.08, 0.11, 0.12, 0.07, 0.12, 0.14, 0.11, 0.25],
    )
    return save_page(fig, "05_recommendation_action_view.png")


def create_combined_behaviour_diagnosis(tables: dict[str, pd.DataFrame]) -> Path:
    """Render the combined programme/work-centre behaviour diagnosis page."""

    tasks = tables["tasks"].copy()
    latest = latest_snapshot(tasks)
    latest_tasks = tasks[tasks["Snapshot AP"] == latest].copy()
    latest_tasks["is_committed_bool"] = latest_tasks["is_committed"].astype(str).eq("True")
    latest_tasks["is_high_risk"] = latest_tasks["risk_band"].eq("High")
    latest_tasks["committed_at_risk"] = (latest_tasks["is_committed_bool"] & latest_tasks["is_high_risk"]).astype(int)

    labelled_tasks = tasks[tasks["label_known"].astype(str).eq("True")].copy()
    labelled_tasks["actual_future_slip"] = clean_numeric(labelled_tasks["slips_further_than_snapshot_forecast"]).fillna(0)
    observed_combo = (
        labelled_tasks.groupby(["programme_archetype", "workcentre_archetype_rule"], dropna=False)
        .agg(
            actual_future_slip_rate=("actual_future_slip", "mean"),
            labelled_task_count=("Activity ID", "count"),
        )
        .reset_index()
    )

    combo = (
        latest_tasks.groupby(["programme_archetype", "workcentre_archetype_rule"], dropna=False)
        .agg(
            open_task_count=("Activity ID", "count"),
            high_risk_task_count=("is_high_risk", "sum"),
            committed_at_risk=("committed_at_risk", "sum"),
            avg_predicted_slip_probability=("predicted_future_slip_probability", "mean"),
            avg_predicted_slip_size_days=("predicted_future_slip_size_days", "mean"),
        )
        .reset_index()
    )
    combo = combo.merge(observed_combo, on=["programme_archetype", "workcentre_archetype_rule"], how="left")
    combo["actual_future_slip_rate"] = combo["actual_future_slip_rate"].fillna(0)
    combo["actual_future_slip_rate_pct"] = combo["actual_future_slip_rate"] * 100
    combo["labelled_task_count"] = combo["labelled_task_count"].fillna(0)
    combo["diagnosis"] = combo.apply(combined_diagnosis_text, axis=1)

    fig, gs = setup_page(
        "Combined Behaviour Diagnosis",
        "Task risk diagnosed through the interaction of programme planning behaviour and work-centre delivery behaviour.",
    )

    highest = combo.sort_values(["high_risk_task_count", "committed_at_risk"], ascending=False).head(1)
    highest_text = "None"
    if not highest.empty:
        highest_text = f"{short_label(highest.iloc[0]['programme_archetype'])} + {short_label(highest.iloc[0]['workcentre_archetype_rule'])}"
    kpis = [
        ("Behaviour Combinations", f"{len(combo):,}", TEAL, "latest snapshot"),
        ("Highest Concern Pair", wrap_text(highest_text, 24), RED, "by high-risk count"),
        ("High Risk Tasks", f"{latest_tasks['is_high_risk'].sum():,}", RED, "latest snapshot"),
        ("Committed At Risk", f"{latest_tasks['committed_at_risk'].sum():,}", AMBER, "high risk + committed"),
        ("Observed Slip Rate", f"{labelled_tasks['actual_future_slip'].mean():.0%}", NAVY, "labelled history"),
    ]
    for i, (label, value, color, note) in enumerate(kpis):
        start, end = FIVE_CARD_SPANS[i]
        add_card(fig, fig.add_subplot(gs[0:3, start:end]), label, value, color, note)

    high_risk_pivot = combo.pivot_table(
        index="programme_archetype",
        columns="workcentre_archetype_rule",
        values="high_risk_task_count",
        aggfunc="sum",
        fill_value=0,
    )
    row_order = ["stable planning", "gradual drift", "repeated slippage", "volatile replanning", "late recovery"]
    col_order = ["reliable delivery", "improving", "inconsistent", "overloaded", "chronically constrained"]
    high_risk_pivot = high_risk_pivot.reindex(
        index=[r for r in row_order if r in high_risk_pivot.index],
        columns=[c for c in col_order if c in high_risk_pivot.columns],
    ).fillna(0)
    ax_heat = fig.add_subplot(gs[4:11, 0:10])
    draw_matrix_heatmap(ax_heat, high_risk_pivot, "High-Risk Tasks By Behaviour Combination", cmap="YlOrRd", value_fmt=".0f", max_rows=8)
    ax_heat.set_xlabel("Work-centre delivery behaviour")
    ax_heat.set_ylabel("Programme planning behaviour")

    slip_pivot = combo.pivot_table(
        index="programme_archetype",
        columns="workcentre_archetype_rule",
        values="actual_future_slip_rate",
        aggfunc="mean",
        fill_value=0,
    )
    slip_pivot = slip_pivot.reindex(index=high_risk_pivot.index, columns=high_risk_pivot.columns).fillna(0)
    ax_slip = fig.add_subplot(gs[4:11, 11:17])
    draw_matrix_heatmap(ax_slip, slip_pivot * 100, "Observed Future-Slip Rate (%)", cmap="YlGnBu", value_fmt=".0f", max_rows=8)

    ax_bubble = fig.add_subplot(gs[4:11, 18:24])
    x = combo["avg_predicted_slip_probability"].fillna(0)
    y = combo["avg_predicted_slip_size_days"].fillna(0)
    size = 120 + combo["open_task_count"].fillna(0) * 25
    colors = np.where(combo["committed_at_risk"].gt(0), RED, np.where(combo["high_risk_task_count"].gt(0), AMBER, TEAL))
    ax_bubble.scatter(x, y, s=size, c=colors, alpha=0.72, edgecolor=WHITE, linewidth=1.1)
    for _, row in combo.iterrows():
        label = f"{short_label(row['programme_archetype'])}+{short_label(row['workcentre_archetype_rule'])}"
        ax_bubble.text(row["avg_predicted_slip_probability"] + 0.005, row["avg_predicted_slip_size_days"], label, fontsize=7, color=INK)
    ax_bubble.set_xlabel("Avg predicted slip probability")
    ax_bubble.set_ylabel("Avg predicted slip days")
    ax_bubble.grid(color=LIGHT_GREY)
    style_panel(ax_bubble, "Risk Severity By Behaviour Pair")

    ax_table = fig.add_subplot(gs[12:18, 0:24])
    draw_table(
        ax_table,
        combo.sort_values(["high_risk_task_count", "committed_at_risk", "avg_predicted_slip_size_days"], ascending=False),
        [
            "programme_archetype",
            "workcentre_archetype_rule",
            "open_task_count",
            "high_risk_task_count",
            "committed_at_risk",
            "actual_future_slip_rate_pct",
            "diagnosis",
        ],
        "Behaviour Diagnosis And Suggested Interpretation",
        max_rows=8,
        col_widths=[0.14, 0.15, 0.08, 0.09, 0.10, 0.10, 0.34],
    )
    return save_page(fig, "06_combined_behaviour_diagnosis.png")


def create_clustering_outlier_view(tables: dict[str, pd.DataFrame]) -> Path:
    """Render the secondary clustering and outlier analysis page."""

    programmes = tables["programmes"].copy()
    workcentres = tables["workcentres"].copy()
    clusters = tables.get("clusters", pd.DataFrame()).copy()
    latest = latest_snapshot(programmes)
    programmes["programme_cluster_label"] = "Cluster " + programmes["programme_cluster"].fillna("NA").astype(str)
    workcentres["workcentre_cluster_label"] = "Cluster " + workcentres["workcentre_cluster"].fillna("NA").astype(str)
    programmes["programme_outlier_bool"] = programmes["programme_outlier_flag"].astype(str).str.lower().isin(["true", "1"])
    workcentres["workcentre_outlier_bool"] = workcentres["workcentre_outlier_flag"].astype(str).str.lower().isin(["true", "1"])
    latest_prog = programmes[programmes["Snapshot AP"] == latest].copy()
    latest_wc = workcentres[workcentres["Snapshot AP"] == latest].copy()

    fig, gs = setup_page(
        "Clustering & Outlier Layer",
        "A secondary analytical lens that groups similar behaviours and highlights unusual programme or work-centre snapshots.",
    )

    prog_outliers = int(programmes["programme_outlier_bool"].sum())
    wc_outliers = int(workcentres["workcentre_outlier_bool"].sum())
    prog_k = programmes["programme_cluster_label"].nunique()
    wc_k = workcentres["workcentre_cluster_label"].nunique()
    best_prog = clusters[(clusters.get("entity_type", "") == "programme") & (clusters.get("cluster", "") == "model_selection")] if not clusters.empty else pd.DataFrame()
    best_wc = clusters[(clusters.get("entity_type", "") == "workcentre") & (clusters.get("cluster", "") == "model_selection")] if not clusters.empty else pd.DataFrame()
    prog_sil = clean_numeric(best_prog["silhouette_score"]).max() if not best_prog.empty else np.nan
    wc_sil = clean_numeric(best_wc["silhouette_score"]).max() if not best_wc.empty else np.nan

    kpis = [
        ("Programme Clusters", f"{prog_k:,}", TEAL, "all snapshots"),
        ("Work Centre Clusters", f"{wc_k:,}", NAVY, "all snapshots"),
        ("Programme Outliers", f"{prog_outliers:,}", RED if prog_outliers else TEAL, "snapshot rows"),
        ("Work Centre Outliers", f"{wc_outliers:,}", RED if wc_outliers else TEAL, "snapshot rows"),
        ("Best Silhouette", f"P {prog_sil:.2f} | WC {wc_sil:.2f}", AMBER, "model selection"),
    ]
    for i, (label, value, color, note) in enumerate(kpis):
        start, end = FIVE_CARD_SPANS[i]
        add_card(fig, fig.add_subplot(gs[0:3, start:end]), label, value, color, note)

    ax_prog = fig.add_subplot(gs[4:10, 0:8])
    prog_groups = programmes.groupby("programme_cluster_label", dropna=False)
    cluster_colors = plt.cm.Set2(np.linspace(0, 1, max(len(prog_groups), 1)))
    for color, (cluster, group) in zip(cluster_colors, prog_groups):
        ax_prog.scatter(
            group["planning_stability_score"],
            group["programme_volatility_score"],
            s=45 + group["high_risk_task_count"].fillna(0) * 8,
            color=color,
            edgecolor=WHITE,
            linewidth=0.7,
            alpha=0.58,
            label=cluster,
        )
    ax_prog.scatter(
        latest_prog["planning_stability_score"],
        latest_prog["programme_volatility_score"],
        s=120,
        facecolors="none",
        edgecolors=INK,
        linewidth=1.4,
        label="Latest snapshot",
    )
    prog_out = programmes.loc[programmes["programme_outlier_bool"]]
    ax_prog.scatter(prog_out["planning_stability_score"], prog_out["programme_volatility_score"], s=120, marker="x", color=RED, linewidth=1.8, label="Outlier")
    for _, row in latest_prog.iterrows():
        ax_prog.text(row["planning_stability_score"] + 0.01, row["programme_volatility_score"], str(row["P6 Level 2 Org"]).replace("Programme ", "P"), fontsize=7, color=INK)
    ax_prog.set_xlabel("Planning stability score")
    ax_prog.set_ylabel("Programme volatility score")
    ax_prog.grid(color=LIGHT_GREY)
    ax_prog.legend(frameon=False, fontsize=7, loc="best")
    style_panel(ax_prog, "Programme Clusters: Stability vs Volatility")

    ax_wc = fig.add_subplot(gs[4:10, 9:17])
    wc_groups = workcentres.groupby("workcentre_cluster_label", dropna=False)
    wc_colors = plt.cm.Paired(np.linspace(0, 1, max(len(wc_groups), 1)))
    for color, (cluster, group) in zip(wc_colors, wc_groups):
        ax_wc.scatter(
            group["Utilisation"],
            group["workcentre_pressure_score"],
            s=35 + group["high_risk_task_count"].fillna(0) * 6,
            color=color,
            edgecolor=WHITE,
            linewidth=0.5,
            alpha=0.48,
            label=cluster,
        )
    ax_wc.scatter(
        latest_wc["Utilisation"],
        latest_wc["workcentre_pressure_score"],
        s=95,
        facecolors="none",
        edgecolors=INK,
        linewidth=1.2,
        label="Latest snapshot",
    )
    wc_out = workcentres.loc[workcentres["workcentre_outlier_bool"]]
    if not wc_out.empty:
        ax_wc.scatter(wc_out["Utilisation"], wc_out["workcentre_pressure_score"], s=85, marker="x", color=RED, linewidth=1.5, label="Outlier")
    ax_wc.axvline(1.0, color=RED, linestyle="--", linewidth=1.0, alpha=0.65)
    ax_wc.set_xlabel("Utilisation")
    ax_wc.set_ylabel("Pressure score")
    ax_wc.grid(color=LIGHT_GREY)
    ax_wc.legend(frameon=False, fontsize=7, loc="best")
    style_panel(ax_wc, "Work Centre Clusters: Utilisation vs Pressure")

    ax_counts = fig.add_subplot(gs[4:10, 18:24])
    prog_counts = programmes["programme_cluster_label"].value_counts().rename("Programmes")
    wc_counts = workcentres["workcentre_cluster_label"].value_counts().rename("Work centres")
    counts = pd.concat([prog_counts, wc_counts], axis=1).fillna(0).sort_index()
    y = np.arange(len(counts))
    ax_counts.barh(y - 0.18, counts["Programmes"], height=0.32, color=TEAL, label="Programmes")
    ax_counts.barh(y + 0.18, counts["Work centres"], height=0.32, color=NAVY, label="Work centres")
    ax_counts.set_yticks(y)
    ax_counts.set_yticklabels(counts.index, fontsize=8)
    ax_counts.set_xlabel("Snapshot entities")
    ax_counts.legend(frameon=False, fontsize=8)
    style_panel(ax_counts, "Cluster Counts")

    prog_matrix = programmes.pivot_table(
        index="programme_archetype",
        columns="programme_cluster_label",
        values="P6 Level 2 Org",
        aggfunc="count",
        fill_value=0,
    )
    ax_prog_matrix = fig.add_subplot(gs[11:18, 0:7])
    draw_matrix_heatmap(ax_prog_matrix, prog_matrix, "Programme Archetype x Cluster", cmap="YlGnBu", value_fmt=".0f", max_rows=7)

    wc_matrix = workcentres.pivot_table(
        index="workcentre_archetype_rule",
        columns="workcentre_cluster_label",
        values="Work Centre Code",
        aggfunc="count",
        fill_value=0,
    )
    ax_wc_matrix = fig.add_subplot(gs[11:18, 8:15])
    draw_matrix_heatmap(ax_wc_matrix, wc_matrix, "Work Centre Archetype x Cluster", cmap="YlOrRd", value_fmt=".0f", max_rows=7)

    prog_outlier_table = programmes.loc[programmes["programme_outlier_bool"]].assign(entity_type="Programme")
    prog_outlier_table = prog_outlier_table.rename(
        columns={
            "P6 Level 2 Org": "entity",
            "programme_cluster_label": "cluster_label",
            "programme_archetype": "archetype",
            "programme_volatility_score": "outlier_signal",
        }
    )[["entity_type", "Snapshot AP", "entity", "cluster_label", "archetype", "high_risk_task_count", "outlier_signal"]]
    wc_outlier_table = workcentres.loc[workcentres["workcentre_outlier_bool"]].assign(entity_type="Work Centre")
    wc_outlier_table = wc_outlier_table.rename(
        columns={
            "Work Centre Code": "entity",
            "workcentre_cluster_label": "cluster_label",
            "workcentre_archetype_rule": "archetype",
            "workcentre_pressure_score": "outlier_signal",
        }
    )[["entity_type", "Snapshot AP", "entity", "cluster_label", "archetype", "high_risk_task_count", "outlier_signal"]]
    outliers = pd.concat([prog_outlier_table, wc_outlier_table], ignore_index=True)
    if outliers.empty:
        outliers = pd.DataFrame(
            [
                {
                    "entity_type": "None",
                    "Snapshot AP": "",
                    "entity": "No outlier snapshots",
                    "cluster_label": "",
                    "archetype": "",
                    "high_risk_task_count": 0,
                    "outlier_signal": 0,
                }
            ]
        )
    ax_outliers = fig.add_subplot(gs[11:18, 16:24])
    draw_table(
        ax_outliers,
        outliers.sort_values(["Snapshot AP", "entity_type", "high_risk_task_count", "outlier_signal"], ascending=[False, True, False, False]),
        ["entity_type", "Snapshot AP", "entity", "cluster_label", "archetype", "high_risk_task_count", "outlier_signal"],
        "Outlier Snapshots",
        max_rows=8,
        col_widths=[0.13, 0.12, 0.16, 0.13, 0.22, 0.11, 0.13],
    )
    return save_page(fig, "07_clustering_outlier_layer.png")


def short_label(value: object) -> str:
    """Create a tiny label for bubble annotations."""

    text = str(value)
    return "".join(word[0].upper() for word in text.split()[:2])


def combined_diagnosis_text(row: pd.Series) -> str:
    """Business interpretation for programme/work-centre behaviour combinations."""

    programme = str(row.get("programme_archetype", ""))
    workcentre = str(row.get("workcentre_archetype_rule", ""))
    committed = int(row.get("committed_at_risk", 0))
    high_risk = int(row.get("high_risk_task_count", 0))

    if programme in ["repeated slippage", "volatile replanning"] and workcentre in ["overloaded", "chronically constrained"]:
        return "Highest concern: planning credibility and delivery capacity are both under pressure."
    if programme in ["repeated slippage", "volatile replanning", "gradual drift"] and workcentre == "reliable delivery":
        return "Planning credibility problem: delivery route looks stable but forecasts keep drifting."
    if programme == "stable planning" and workcentre in ["overloaded", "chronically constrained"]:
        return "Delivery pressure problem: credible plan is exposed to constrained execution capacity."
    if programme == "late recovery" or workcentre == "improving":
        return "Recovery pattern: monitor closely and protect priority work while improvement remains fragile."
    if committed > 0:
        return "Committed exposure: protect priority work and confirm near-term mitigation."
    if high_risk > 0:
        return "Emerging risk: review drivers and monitor the next snapshot."
    return "Low concern: planning and delivery behaviours look manageable."


def main() -> None:
    """Render all page visuals."""

    tables = load_outputs()
    paths = [
        create_executive_summary(tables),
        create_programme_planning_view(tables),
        create_workcentre_delivery_view(tables),
        create_task_confidence_explainer(tables),
        create_recommendation_action_view(tables),
        create_combined_behaviour_diagnosis(tables),
        create_clustering_outlier_view(tables),
    ]
    index = pd.DataFrame(
        {
            "page": [
                "Executive Summary",
                "Programme Planning View",
                "Work Centre Delivery View",
                "Task Confidence Explainer",
                "Recommendation Action View",
                "Combined Behaviour Diagnosis",
                "Clustering & Outlier Layer",
            ],
            "image_path": [str(path) for path in paths],
        }
    )
    index.to_csv(VISUAL_DIR / "visual_index.csv", index=False)
    print("Created page visuals:")
    for path in paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
