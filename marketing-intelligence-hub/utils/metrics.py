"""Performance marketing KPI formulas, diagnostics, and interactive Plotly charts."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

NUMERIC_COLUMNS = ["impressions", "clicks", "ad_spend", "conversions", "revenue"]
THEME_COLORS = ["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value)) or (isinstance(value, float) and math.isnan(value))
    except TypeError:
        return False


def safe_divide(
    numerator: Optional[float],
    denominator: Optional[float],
    multiplier: float = 1.0,
) -> Optional[float]:
    """Safely divide numerator by denominator; return None for zero or missing values."""
    if _is_missing(numerator) or _is_missing(denominator):
        return None
    den = float(denominator)
    if den == 0.0:
        return None
    return (float(numerator) / den) * multiplier


def calculate_kpis(
    impressions: Optional[float],
    clicks: Optional[float],
    ad_spend: Optional[float],
    conversions: Optional[float],
    revenue: Optional[float],
) -> Dict[str, Optional[float]]:
    """Calculate CTR, CPC, CPM, CPA, Conversion Rate, and ROAS safely."""
    return {
        "ctr": safe_divide(clicks, impressions, multiplier=100.0),
        "cpc": safe_divide(ad_spend, clicks),
        "cpm": safe_divide(ad_spend, impressions, multiplier=1000.0),
        "cpa": safe_divide(ad_spend, conversions),
        "conversion_rate": safe_divide(conversions, clicks, multiplier=100.0),
        "roas": safe_divide(revenue, ad_spend),
    }


def _series_safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
    multiplier: float = 1.0,
) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce").astype(float)
    den = pd.to_numeric(denominator, errors="coerce").astype(float)
    valid = num.notna() & den.notna() & (den != 0.0)
    result = pd.Series(np.nan, index=num.index, dtype=float)
    result.loc[valid] = (num.loc[valid] / den.loc[valid]) * multiplier
    return result


def enrich_campaign_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with derived CTR, CPC, CPM, CPA, Conversion Rate, and ROAS."""
    if df is None or df.empty:
        cols = list(df.columns) if df is not None else []
        extra = [c for c in ["ctr", "cpc", "cpm", "cpa", "conversion_rate", "roas"] if c not in cols]
        return pd.DataFrame(columns=cols + extra)

    out = df.copy()
    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce") if col in out.columns else np.nan

    out["ctr"] = _series_safe_divide(out["clicks"], out["impressions"], multiplier=100.0)
    out["cpc"] = _series_safe_divide(out["ad_spend"], out["clicks"])
    out["cpm"] = _series_safe_divide(out["ad_spend"], out["impressions"], multiplier=1000.0)
    out["cpa"] = _series_safe_divide(out["ad_spend"], out["conversions"])
    out["conversion_rate"] = _series_safe_divide(out["conversions"], out["clicks"], multiplier=100.0)
    out["roas"] = _series_safe_divide(out["revenue"], out["ad_spend"])
    return out


def infer_provenance(df: pd.DataFrame) -> str:
    """Classify dataset provenance as sample_simulated, uploaded_actual, or mixed."""
    if df is None or df.empty or "data_source" not in df.columns:
        return "sample_simulated"
    sources = {str(v).strip().lower() for v in df["data_source"].dropna().unique()}
    if not sources or sources == {"sample_simulated"}:
        return "sample_simulated"
    if sources == {"uploaded_actual"}:
        return "uploaded_actual"
    return "mixed"


def aggregate_by_dimension(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Aggregate raw volume metrics by `group_cols` and recompute exact KPIs."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=group_cols + NUMERIC_COLUMNS + ["ctr", "cpc", "cpm", "cpa", "conversion_rate", "roas"]
        )
    clean = df.copy()
    for col in NUMERIC_COLUMNS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce").fillna(0.0)
    grouped = clean.groupby(group_cols, dropna=False, as_index=False)[NUMERIC_COLUMNS].sum()
    return enrich_campaign_metrics(grouped)


def summarize_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Produce a structured summary of portfolio KPIs, breakdowns, and trends."""
    if df is None or df.empty:
        return {
            "row_count": 0,
            "data_provenance": "none",
            "totals": {col: 0.0 for col in NUMERIC_COLUMNS},
            "kpis": calculate_kpis(0, 0, 0, 0, 0),
            "by_channel": [],
            "by_campaign": [],
            "trends": [],
        }

    clean = df.copy()
    for col in NUMERIC_COLUMNS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce").fillna(0.0)

    totals = {col: round(float(clean[col].sum()), 2) for col in NUMERIC_COLUMNS}
    kpis = calculate_kpis(
        impressions=totals["impressions"],
        clicks=totals["clicks"],
        ad_spend=totals["ad_spend"],
        conversions=totals["conversions"],
        revenue=totals["revenue"],
    )
    rounded_kpis = {k: (round(v, 4) if v is not None else None) for k, v in kpis.items()}

    by_channel_df = aggregate_by_dimension(clean, ["channel"]) if "channel" in clean.columns else pd.DataFrame()
    by_campaign_df = (
        aggregate_by_dimension(clean, ["campaign_name", "channel"])
        if {"campaign_name", "channel"}.issubset(clean.columns)
        else pd.DataFrame()
    )

    trends: List[str] = []
    if "date" in clean.columns and clean["date"].notna().any():
        daily = aggregate_by_dimension(clean, ["date"]).sort_values("date")
        if len(daily) >= 4:
            mid = len(daily) // 2
            first_half = daily.iloc[:mid]
            second_half = daily.iloc[mid:]
            roas_1 = safe_divide(first_half["revenue"].sum(), first_half["ad_spend"].sum())
            roas_2 = safe_divide(second_half["revenue"].sum(), second_half["ad_spend"].sum())
            ctr_1 = safe_divide(first_half["clicks"].sum(), first_half["impressions"].sum(), 100.0)
            ctr_2 = safe_divide(second_half["clicks"].sum(), second_half["impressions"].sum(), 100.0)
            if roas_1 is not None and roas_2 is not None:
                delta = ((roas_2 - roas_1) / roas_1 * 100.0) if roas_1 != 0 else 0.0
                trends.append(
                    f"Portfolio ROAS shifted from {roas_1:.2f}x (first half) to {roas_2:.2f}x (second half) ({delta:+.1f}%)."
                )
            if ctr_1 is not None and ctr_2 is not None:
                trends.append(f"Portfolio CTR moved from {ctr_1:.2f}% to {ctr_2:.2f}%.")

    def _clean_records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
        return [] if frame.empty else frame.replace({np.nan: None}).to_dict(orient="records")

    return {
        "row_count": int(len(clean)),
        "data_provenance": infer_provenance(clean),
        "totals": totals,
        "kpis": rounded_kpis,
        "by_channel": _clean_records(by_channel_df),
        "by_campaign": _clean_records(by_campaign_df),
        "trends": trends,
    }


def detect_underperforming_campaigns(
    df: pd.DataFrame,
    min_roas_threshold: float = 2.0,
    min_ctr_threshold: float = 1.0,
    max_cpa_multiplier: float = 1.35,
) -> Dict[str, Any]:
    """Identify underperforming campaigns and top performers using observed metrics."""
    if df is None or df.empty:
        return {
            "portfolio_avg_cpa": None,
            "underperformers": [],
            "top_performers": [],
            "budget_shift_candidates": [],
        }

    camp_df = aggregate_by_dimension(df, ["campaign_name", "channel"])
    portfolio_avg_cpa = safe_divide(float(camp_df["ad_spend"].sum()), float(camp_df["conversions"].sum()))

    underperformers: List[Dict[str, Any]] = []
    top_performers: List[Dict[str, Any]] = []

    for _, row in camp_df.iterrows():
        issues: List[str] = []
        roas = None if pd.isna(row["roas"]) else float(row["roas"])
        ctr = None if pd.isna(row["ctr"]) else float(row["ctr"])
        cpa = None if pd.isna(row["cpa"]) else float(row["cpa"])
        spend = float(row["ad_spend"])
        conversions = float(row["conversions"])

        if spend > 0 and conversions == 0:
            issues.append("Zero conversions recorded despite active ad spend")
        if roas is not None and roas < min_roas_threshold:
            issues.append(f"ROAS {roas:.2f}x below target {min_roas_threshold:.2f}x")
        if ctr is not None and ctr < min_ctr_threshold:
            issues.append(f"CTR {ctr:.2f}% below benchmark {min_ctr_threshold:.2f}%")
        if (
            cpa is not None
            and portfolio_avg_cpa is not None
            and portfolio_avg_cpa > 0
            and cpa > portfolio_avg_cpa * max_cpa_multiplier
        ):
            issues.append(
                f"CPA ${cpa:.2f} exceeds {max_cpa_multiplier:.2f}x portfolio average (${portfolio_avg_cpa:.2f})"
            )

        record = {
            "campaign_name": row["campaign_name"],
            "channel": row["channel"],
            "ad_spend": round(spend, 2),
            "revenue": round(float(row["revenue"]), 2),
            "conversions": int(conversions),
            "roas": round(roas, 2) if roas is not None else None,
            "cpa": round(cpa, 2) if cpa is not None else None,
            "ctr": round(ctr, 2) if ctr is not None else None,
            "issues": issues,
        }
        if issues:
            underperformers.append(record)
        elif roas is not None and roas >= min_roas_threshold:
            top_performers.append(record)

    top_performers.sort(key=lambda r: (r["roas"] or 0.0), reverse=True)
    underperformers.sort(key=lambda r: len(r["issues"]), reverse=True)

    shift_candidates: List[Dict[str, Any]] = []
    if underperformers and top_performers:
        best = top_performers[0]
        for weak in underperformers[:3]:
            if weak["ad_spend"] > 0 and weak["campaign_name"] != best["campaign_name"]:
                pct = 20.0 if (weak["roas"] or 0.0) < 1.2 else 15.0
                shift_candidates.append(
                    {
                        "from_campaign": weak["campaign_name"],
                        "to_campaign": best["campaign_name"],
                        "shift_percentage": pct,
                        "estimated_dollars_shifted": round(weak["ad_spend"] * (pct / 100.0), 2),
                        "rationale": (
                            f"Reallocate {pct:.0f}% from {weak['campaign_name']} (ROAS={weak['roas']}x) "
                            f"toward {best['campaign_name']} (ROAS={best['roas']}x)."
                        ),
                        "requires_human_approval": True,
                    }
                )

    return {
        "portfolio_avg_cpa": round(portfolio_avg_cpa, 2) if portfolio_avg_cpa is not None else None,
        "underperformers": underperformers,
        "top_performers": top_performers,
        "budget_shift_candidates": shift_candidates,
    }


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#64748B"),
    )
    fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False), template="plotly_white", height=340)
    return fig


def plot_spend_vs_revenue_by_channel(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Ad Spend and Revenue across channels."""
    if df is None or df.empty:
        return _empty_figure("No campaign data available for channel comparison.")
    channel_df = aggregate_by_dimension(df, ["channel"])
    melted = channel_df.melt(id_vars=["channel"], value_vars=["ad_spend", "revenue"], var_name="Metric", value_name="USD")
    melted["Metric"] = melted["Metric"].map({"ad_spend": "Ad Spend", "revenue": "Revenue"})
    fig = px.bar(
        melted,
        x="channel",
        y="USD",
        color="Metric",
        barmode="group",
        title="Ad Spend vs. Revenue by Channel",
        color_discrete_sequence=["#2563EB", "#10B981"],
        template="plotly_white",
    )
    fig.update_layout(xaxis_title="Channel", yaxis_title="Amount (USD)", legend_title="")
    return fig


def plot_daily_performance_trend(df: pd.DataFrame) -> go.Figure:
    """Line chart of daily Ad Spend and Revenue."""
    if df is None or df.empty or "date" not in df.columns:
        return _empty_figure("No daily time-series data available.")
    daily = aggregate_by_dimension(df, ["date"]).sort_values("date")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=daily["date"], y=daily["ad_spend"], mode="lines+markers", name="Ad Spend ($)", line=dict(color="#2563EB", width=2.5))
    )
    fig.add_trace(
        go.Scatter(x=daily["date"], y=daily["revenue"], mode="lines+markers", name="Revenue ($)", line=dict(color="#10B981", width=2.5))
    )
    fig.update_layout(title="Daily Ad Spend & Revenue Trend", xaxis_title="Date", yaxis_title="Amount (USD)", template="plotly_white", hovermode="x unified")
    return fig


def plot_campaign_roas_bar(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart ranking campaigns by ROAS."""
    if df is None or df.empty:
        return _empty_figure("No campaign data available for ROAS comparison.")
    camp = aggregate_by_dimension(df, ["campaign_name", "channel"]).dropna(subset=["roas"])
    if camp.empty:
        return _empty_figure("ROAS cannot be computed (zero ad spend across campaigns).")
    camp = camp.sort_values("roas", ascending=True)
    fig = px.bar(
        camp,
        x="roas",
        y="campaign_name",
        color="channel",
        orientation="h",
        title="Campaign ROAS Comparison (Return on Ad Spend)",
        color_discrete_sequence=THEME_COLORS,
        template="plotly_white",
    )
    fig.add_vline(x=2.0, line_dash="dash", line_color="#EF4444", annotation_text="2.0x Target")
    fig.update_layout(xaxis_title="ROAS (x)", yaxis_title="")
    return fig


def plot_ctr_vs_cpa_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot showing CTR (%) vs CPA ($) sized by Ad Spend."""
    if df is None or df.empty:
        return _empty_figure("No campaign data available for CTR vs. CPA scatter.")
    camp = aggregate_by_dimension(df, ["campaign_name", "channel"]).dropna(subset=["ctr", "cpa"])
    if camp.empty:
        return _empty_figure("Insufficient clicks or conversions to plot CTR vs. CPA.")
    fig = px.scatter(
        camp,
        x="ctr",
        y="cpa",
        size="ad_spend",
        color="channel",
        hover_name="campaign_name",
        title="Campaign Efficiency: CTR (%) vs. CPA ($)",
        color_discrete_sequence=THEME_COLORS,
        template="plotly_white",
    )
    fig.update_layout(xaxis_title="CTR (%)", yaxis_title="CPA (USD)")
    return fig
