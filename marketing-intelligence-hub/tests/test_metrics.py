"""Unit tests for KPI calculations, zero denominators, diagnostics, and charts."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HUB_ROOT = Path(__file__).resolve().parent.parent
if str(HUB_ROOT) not in sys.path:
    sys.path.insert(0, str(HUB_ROOT))

from utils.metrics import (
    calculate_kpis,
    detect_underperforming_campaigns,
    enrich_campaign_metrics,
    plot_campaign_roas_bar,
    plot_ctr_vs_cpa_scatter,
    plot_daily_performance_trend,
    plot_spend_vs_revenue_by_channel,
    summarize_dataset,
)


def test_calculate_kpis_exact_formulas() -> None:
    kpis = calculate_kpis(
        impressions=10000,
        clicks=500,
        ad_spend=250.0,
        conversions=25,
        revenue=1000.0,
    )
    assert kpis["ctr"] == pytest.approx(5.0)
    assert kpis["cpc"] == pytest.approx(0.5)
    assert kpis["cpm"] == pytest.approx(25.0)
    assert kpis["cpa"] == pytest.approx(10.0)
    assert kpis["conversion_rate"] == pytest.approx(5.0)
    assert kpis["roas"] == pytest.approx(4.0)


def test_calculate_kpis_zero_and_missing_safe() -> None:
    zero = calculate_kpis(0, 0, 0.0, 0, 0.0)
    assert all(v is None for v in zero.values())

    missing = calculate_kpis(None, float("nan"), 100.0, None, 300.0)
    assert missing["ctr"] is None
    assert missing["cpc"] is None
    assert missing["cpm"] is None
    assert missing["cpa"] is None
    assert missing["conversion_rate"] is None
    assert missing["roas"] == pytest.approx(3.0)


def test_enrich_summarize_diagnostics_and_charts() -> None:
    df = pd.DataFrame(
        [
            {
                "date": "2026-11-01",
                "campaign_name": "Winner",
                "channel": "Google Ads",
                "impressions": 10000,
                "clicks": 500,
                "ad_spend": 500.0,
                "conversions": 50,
                "revenue": 2500.0,
                "data_source": "uploaded_actual",
            },
            {
                "date": "2026-11-01",
                "campaign_name": "ZeroCampaign",
                "channel": "Meta Ads",
                "impressions": 0,
                "clicks": 0,
                "ad_spend": 0.0,
                "conversions": 0,
                "revenue": 0.0,
                "data_source": "uploaded_actual",
            },
            {
                "date": "2026-11-02",
                "campaign_name": "Underperformer",
                "channel": "Meta Ads",
                "impressions": 12000,
                "clicks": 40,
                "ad_spend": 400.0,
                "conversions": 1,
                "revenue": 100.0,
                "data_source": "uploaded_actual",
            },
        ]
    )
    enriched = enrich_campaign_metrics(df)
    assert math.isnan(enriched.loc[1, "ctr"])
    assert enriched.loc[0, "roas"] == pytest.approx(5.0)

    summary = summarize_dataset(df)
    assert summary["data_provenance"] == "uploaded_actual"

    diag = detect_underperforming_campaigns(df, min_roas_threshold=2.0, min_ctr_threshold=1.0)
    assert any(u["campaign_name"] == "Underperformer" for u in diag["underperformers"])
    assert diag["budget_shift_candidates"][0]["requires_human_approval"] is True

    # Ensure all Plotly chart builders return Figure objects safely.
    assert len(plot_spend_vs_revenue_by_channel(df).data) > 0
    assert len(plot_daily_performance_trend(df).data) > 0
    assert len(plot_campaign_roas_bar(df).data) > 0
    assert len(plot_ctr_vs_cpa_scatter(df).data) > 0
