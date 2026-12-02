"""Unit tests for all 8 specialist agents, orchestrator, SQLite DB, safety, and UI smoke checks."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Type, TypeVar

import pandas as pd
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

HUB_ROOT = Path(__file__).resolve().parent.parent
if str(HUB_ROOT) not in sys.path:
    sys.path.insert(0, str(HUB_ROOT))

from agents.orchestrator import AGENT_REGISTRY, MasterOrchestrator, create_agent
from utils.database import DatabaseManager
from utils.llm_client import (
    AnalyticsOutput,
    ContentOutput,
    MarketResearchOutput,
    OptimizationOutput,
    OrchestratorPlan,
    OrchestratorSynthesis,
    PaidAdsOutput,
    ReportingOutput,
    SEOOutput,
    StrategistOutput,
    validate_agent_output,
)

T = TypeVar("T", bound=BaseModel)


class MockGeminiClient:
    model = "mock-gemini-2.5-flash"
    is_configured = True

    @staticmethod
    def _sample_for(schema_cls: Type[T]) -> T:
        samples = {
            StrategistOutput: {
                "executive_summary": "Full-funnel Q1 demand strategy.",
                "campaign_objectives": [{"objective": "Pipeline", "kpi": "CPA", "target_note": "<$45", "timeframe": "Q1"}],
                "target_audiences": [
                    {
                        "segment_name": "Performance Leads",
                        "demographics_and_firmographics": "Mid-market B2B",
                        "pain_points": ["Attribution gaps"],
                        "value_proposition": "Unified KPI clarity",
                        "preferred_channels": ["Google Ads", "LinkedIn Ads"],
                    }
                ],
                "strategic_pillars": ["Search capture"],
                "channel_mix_rationale": [
                    {"channel": "Google Ads", "role_in_funnel": "BOFU", "suggested_share_pct": 60.0, "rationale": "High intent"}
                ],
                "assumptions_and_gaps": ["Verify CRM LTV"],
            },
            MarketResearchOutput: {
                "market_overview": "Mid-market marketing analytics landscape.",
                "data_basis_notice": "Analytical hypotheses only.",
                "competitor_landscape": [
                    {
                        "competitor_name": "Incumbent Suite",
                        "positioning_notes": "Enterprise focus",
                        "strengths_hypothesis": ["Broad ecosystem"],
                        "potential_gaps": ["Slow setup"],
                        "evidence_basis": "analytical_hypothesis",
                    }
                ],
                "customer_segments": [
                    {"segment_name": "Growth Teams", "needs": ["Fast ROAS"], "buying_triggers": ["Rising CPA"], "common_objections": ["Time"]}
                ],
                "positioning_recommendations": ["Lead with safety governance"],
                "research_verification_steps": ["Inspect G2 reviews"],
            },
            SEOOutput: {
                "seo_summary": "Commercial & BOFU keyword plan.",
                "keyword_clusters": [
                    {
                        "cluster_name": "Attribution",
                        "primary_keyword": "marketing attribution software",
                        "secondary_keywords": ["roas dashboard"],
                        "search_intent": "commercial",
                        "funnel_stage": "BOFU",
                        "priority": "high",
                    }
                ],
                "on_page_recommendations": [{"area": "Headers", "recommendation": "Add schema", "impact": "high", "effort": "low"}],
                "technical_seo_checklist": ["Core Web Vitals"],
                "content_gap_opportunities": ["CPA calculator"],
            },
            ContentOutput: {
                "content_strategy_note": "Direct response.",
                "ad_copy_variants": [
                    {
                        "platform": "Google Search",
                        "angle": "ROAS",
                        "headline": "Cut Wasted Ad Spend",
                        "primary_text": "Track CTR, CPA, and ROAS safely.",
                        "cta": "Start Trial",
                        "compliance_note": "No unverified numeric claims.",
                    }
                ],
                "social_posts": [
                    {
                        "platform": "LinkedIn",
                        "content_format": "Post",
                        "hook": "Stop guessing channel ROAS.",
                        "body": "Compare campaign efficiency side-by-side.",
                        "hashtags": ["#Marketing"],
                        "cta": "Learn more",
                    }
                ],
                "landing_page": {
                    "hero_headline": "Turn Ad Spend Into Measurable Revenue",
                    "hero_subheadline": "AI intelligence with human approval gates.",
                    "value_bullets": ["Exact KPI formulas"],
                    "proof_placeholder_note": "[Insert verified testimonial]",
                    "primary_cta": "Book Demo",
                    "faq_items": [{"question": "Auto-spend?", "answer": "Never."}],
                },
            },
            PaidAdsOutput: {
                "paid_strategy_summary": "Google & Meta plan.",
                "google_ads_plan": {
                    "platform": "Google Ads",
                    "campaign_objective": "Conversions",
                    "bidding_strategy": "Target CPA",
                    "recommended_monthly_budget_usd": 9000.0,
                    "audience_and_keyword_targeting": ["Exact match"],
                    "ad_variations": [
                        {
                            "variation_name": "RSA 1",
                            "format_type": "RSA",
                            "hook_or_headline": "Unify ROAS",
                            "targeting_angle": "High intent",
                            "recommended_cta": "Start Trial",
                        }
                    ],
                    "measurement_notes": "Enhanced conversions",
                },
                "meta_ads_plan": {
                    "platform": "Meta Ads",
                    "campaign_objective": "Lead Gen",
                    "bidding_strategy": "Lowest Cost",
                    "recommended_monthly_budget_usd": 6000.0,
                    "audience_and_keyword_targeting": ["Retargeting 30d"],
                    "ad_variations": [
                        {
                            "variation_name": "Carousel 1",
                            "format_type": "Carousel",
                            "hook_or_headline": "Cut CPA Waste",
                            "targeting_angle": "Warm traffic",
                            "recommended_cta": "Learn More",
                        }
                    ],
                    "measurement_notes": "CAPI",
                },
                "budget_split_rationale": "60/40 split.",
                "requires_human_approval": True,
                "proposed_actions": [
                    {
                        "action_type": "draft_campaign",
                        "channel": "Google Ads",
                        "target_entity": "Search Draft",
                        "description": "Stage draft for human approval",
                        "estimated_budget_impact": "$9,000/mo draft",
                        "risk_level": "medium",
                        "requires_human_approval": True,
                    }
                ],
            },
            AnalyticsOutput: {
                "analytics_summary": "Search leads ROAS.",
                "data_source_label": "Sample / Simulated Dataset",
                "kpi_findings": [{"metric_name": "ROAS", "observed_value": "2.65x", "interpretation": "Healthy", "status": "healthy"}],
                "performance_trends": ["Steady performance."],
                "top_performing_segments": ["Google_Search_Brand_Core"],
                "underperforming_areas": ["Meta_Display_Cold_Broad_Test"],
                "data_quality_notes": ["Simulated dataset."],
            },
            OptimizationOutput: {
                "optimization_summary": "Reallocate from broad display.",
                "underperforming_campaigns": [
                    {
                        "campaign_name": "Meta_Display_Cold_Broad_Test",
                        "channel": "Meta Ads",
                        "observed_issues": ["Low ROAS"],
                        "root_cause_hypothesis": "Broad targeting",
                        "recommended_action": "Reduce 20%",
                    }
                ],
                "budget_reallocation_proposals": [
                    {
                        "from_campaign": "Meta_Display_Cold_Broad_Test",
                        "to_campaign": "Google_Search_Brand_Core",
                        "shift_percentage": 20.0,
                        "rationale": "Focus on top ROAS",
                        "requires_human_approval": True,
                    }
                ],
                "ab_test_experiments": [
                    {
                        "experiment_name": "Headline Test",
                        "hypothesis": "ROAS framing lifts CVR",
                        "control": "Generic",
                        "variant": "ROAS-focused",
                        "primary_metric": "CVR",
                        "recommended_duration_days": 14,
                    }
                ],
                "proposed_actions": [
                    {
                        "action_type": "budget_reallocation",
                        "channel": "Meta Ads",
                        "target_entity": "Meta_Display_Cold_Broad_Test",
                        "description": "Shift 20% budget",
                        "estimated_budget_impact": "-20%",
                        "risk_level": "low",
                        "requires_human_approval": True,
                    }
                ],
            },
            ReportingOutput: {
                "report_title": "Executive Performance Report",
                "data_provenance_statement": "Sample / Simulated Dataset",
                "executive_summary": "Search strong; broad display weak.",
                "key_highlights": ["Brand search top performer."],
                "key_risks_and_anomalies": ["Cold display high CPA."],
                "actionable_recommendations": [
                    {
                        "priority": "P0",
                        "owner_role": "Media Buyer",
                        "recommendation": "Review 20% shift",
                        "expected_outcome": "Higher ROAS",
                        "requires_human_approval": True,
                    }
                ],
                "next_30_day_roadmap": ["Week 1: Review approvals"],
            },
            OrchestratorPlan: {
                "intent_summary": "Full campaign optimization & reporting",
                "selected_agents": ["paid_ads", "analytics", "optimisation", "reporting"],
                "delegation_rationale": "Covers media plan, metrics, shifts, and report.",
                "needs_campaign_data": True,
            },
            OrchestratorSynthesis: {
                "executive_recommendation": "Review proposed budget shift after human approval.",
                "unified_action_plan": ["Approve 20% budget shift"],
                "cross_agent_conflicts_or_gaps": [],
                "human_approval_summary": "Queued for human approval.",
                "safety_disclosures": ["Sample / Simulated Dataset.", "No autonomous spend."],
            },
        }
        return schema_cls.model_validate(samples[schema_cls])

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        temperature: float = 0.2,
    ) -> T:
        return self._sample_for(response_schema)


def test_all_eight_agents_and_prompts() -> None:
    mock_client = MockGeminiClient()
    assert len(AGENT_REGISTRY) == 8
    for key in AGENT_REGISTRY:
        agent = create_agent(key, llm_client=mock_client)  # type: ignore[arg-type]
        assert agent.system_prompt.strip()
        res = agent.run("Analyze and recommend.", context={"data_provenance": "sample_simulated"})
        assert res.success is True, f"{key} failed: {res.error}"
        assert res.output is not None


def test_orchestrator_database_and_safety(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "hub.db")
    seeded = db.seed_if_empty()
    assert seeded > 0

    orch = MasterOrchestrator(llm_client=MockGeminiClient(), db_manager=db)  # type: ignore[arg-type]
    resp = orch.run("Optimize our ads and build a performance report.")
    assert resp.validation_report.is_valid is True
    assert list(resp.agent_results.keys()) == ["paid_ads", "analytics", "optimisation", "reporting"]
    assert len(db.get_recent_agent_runs()) == 1
    assert len(db.list_approvals("pending_approval")) == len(resp.queued_approvals)

    # Safety clamp check
    unsafe_paid = MockGeminiClient._sample_for(PaidAdsOutput).model_dump()
    unsafe_paid["requires_human_approval"] = False
    unsafe_paid["google_ads_plan"]["recommended_monthly_budget_usd"] = -100.0
    validated, _ = validate_agent_output("paid_ads", unsafe_paid, PaidAdsOutput)
    assert validated["requires_human_approval"] is True
    assert validated["google_ads_plan"]["recommended_monthly_budget_usd"] == 0.0

    # Actual CSV import provenance check
    actual_df = pd.DataFrame(
        [
            {
                "date": "2026-11-10",
                "campaign_name": "Real_Search",
                "channel": "Google Ads",
                "impressions": 1000,
                "clicks": 50,
                "ad_spend": 75.0,
                "conversions": 5,
                "revenue": 400.0,
            }
        ]
    )
    assert db.import_actual_csv(actual_df) == 1
    assert set(db.get_campaigns_df()["data_source"].unique()) == {"uploaded_actual"}


def test_streamlit_hub_app_boots() -> None:
    at = AppTest.from_file(str(HUB_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Hub app.py raised: {at.exception}"
