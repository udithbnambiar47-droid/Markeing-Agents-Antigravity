"""Main 9-page Streamlit Dashboard for Marketing Intelligence Hub."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from agents.orchestrator import AGENT_REGISTRY, MasterOrchestrator, create_agent
from utils.database import DatabaseManager
from utils.llm_client import AgentExecutionResult, GeminiClient
from utils.metrics import (
    aggregate_by_dimension,
    detect_underperforming_campaigns,
    enrich_campaign_metrics,
    infer_provenance,
    plot_campaign_roas_bar,
    plot_ctr_vs_cpa_scatter,
    plot_daily_performance_trend,
    plot_spend_vs_revenue_by_channel,
    summarize_dataset,
)

st.set_page_config(
    page_title="Marketing Intelligence Hub",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def get_default_model() -> str:
    """Use GEMINI_MODEL if it is a supported model, otherwise the first in the list."""
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model if env_model in GEMINI_MODELS else GEMINI_MODELS[0]


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def get_db() -> DatabaseManager:
    if "hub_db" not in st.session_state:
        db = DatabaseManager()
        db.seed_if_empty()
        st.session_state["hub_db"] = db
    return st.session_state["hub_db"]


def get_llm_client() -> GeminiClient:
    session_key = st.session_state.get("hub_api_key", "").strip()
    model = st.session_state.get("hub_model", get_default_model())
    return GeminiClient(api_key=session_key if session_key else None, model=model)


def get_orchestrator() -> MasterOrchestrator:
    return MasterOrchestrator(llm_client=get_llm_client(), db_manager=get_db())


def _fmt_currency(val: Optional[float]) -> str:
    return "N/A" if val is None or pd.isna(val) else f"${val:,.2f}"


def _fmt_pct(val: Optional[float]) -> str:
    return "N/A" if val is None or pd.isna(val) else f"{val:.2f}%"


def _fmt_ratio(val: Optional[float]) -> str:
    return "N/A" if val is None or pd.isna(val) else f"{val:.2f}x"


def render_provenance_banner(provenance: str) -> None:
    if provenance == "uploaded_actual":
        st.success("**Data Source: Actual Uploaded Campaign Data** — Metrics reflect user-uploaded CSV records.")
    elif provenance == "mixed":
        st.warning("**Data Source: Mixed (Actual + Sample/Simulated)** — Dataset contains both uploaded and simulated rows.")
    else:
        st.info(
            "**Data Source: Sample / Simulated Dataset** — Synthetic benchmark data for testing. "
            "Upload your own CSV on *Campaign Analytics* to analyze actual performance."
        )


def render_api_guard(client: GeminiClient) -> bool:
    if client.is_configured:
        return True
    st.warning(
        "Gemini API key is not configured. Add `GEMINI_API_KEY` in `.env` or enter a temporary session key "
        "in the sidebar to invoke AI agents."
    )
    return False


def render_kpi_strip(summary: Dict[str, Any]) -> None:
    totals = summary.get("totals", {})
    kpis = summary.get("kpis", {})
    r1 = st.columns(4)
    r1[0].metric("Total Ad Spend", _fmt_currency(totals.get("ad_spend")))
    r1[1].metric("Total Revenue", _fmt_currency(totals.get("revenue")))
    r1[2].metric("ROAS", _fmt_ratio(kpis.get("roas")))
    r1[3].metric("Conversions", f"{int(totals.get('conversions', 0)):,}")

    r2 = st.columns(5)
    r2[0].metric("CTR", _fmt_pct(kpis.get("ctr")))
    r2[1].metric("CPC", _fmt_currency(kpis.get("cpc")))
    r2[2].metric("CPM", _fmt_currency(kpis.get("cpm")))
    r2[3].metric("CPA", _fmt_currency(kpis.get("cpa")))
    r2[4].metric("Conversion Rate", _fmt_pct(kpis.get("conversion_rate")))


def render_agent_meta(result: AgentExecutionResult) -> None:
    status = "Completed" if result.success else "Failed"
    st.caption(
        f"Agent: **{result.agent_name}** | Status: **{status}** | "
        f"Model: `{result.model_used}` | Latency: `{result.latency_ms:.0f} ms`"
    )
    for w in result.validation_warnings:
        st.warning(w)
    if result.error:
        st.error(result.error)
    if result.output is not None:
        with st.expander("Structured JSON Output", expanded=False):
            st.json(result.output)


def render_approval_queue(db: DatabaseManager) -> None:
    st.subheader("Human Approval Queue (Safety Gate)")
    st.caption("No ads are published or budgets spent automatically. Review and approve actions manually.")
    status_filter = st.selectbox(
        "Filter Queue Status",
        ["pending_approval", "approved_for_manual_execution", "rejected", "all"],
        index=0,
        key="hub_approval_filter",
    )
    items = db.list_approvals(status=status_filter)
    if not items:
        st.info("No action items match the selected filter.")
        return

    for item in items:
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**#{item['id']} — {item['action_type']}** (`{item['channel']}`) · `{item['target_entity']}`")
            c2.markdown(f"**Status:** `{item['status']}`")
            st.write(item["description"])
            st.caption(f"Source: `{item['source_agent']}` | Impact: `{item['estimated_budget_impact']}` | Risk: `{item['risk_level']}`")
            if item["status"] == "pending_approval":
                note = st.text_input("Reviewer Note", value=item.get("reviewer_note", ""), key=f"hub_note_{item['id']}")
                b1, b2, _ = st.columns([1, 1, 3])
                if b1.button("Approve", key=f"hub_app_{item['id']}", type="primary"):
                    db.update_approval_status(item["id"], "approved_for_manual_execution", note)
                    st.rerun()
                if b2.button("Reject", key=f"hub_rej_{item['id']}"):
                    db.update_approval_status(item["id"], "rejected", note)
                    st.rerun()


# ---------------------------------------------------------------------------
# 9 Dashboard Pages
# ---------------------------------------------------------------------------

def page_overview() -> None:
    st.title("Marketing Overview")
    st.caption("Portfolio KPI telemetry, channel contribution, and human-approval governance.")
    db = get_db()
    df = db.get_campaigns_df()
    summary = summarize_dataset(df)
    render_provenance_banner(summary["data_provenance"])

    channels = ["All"] + sorted(df["channel"].dropna().unique().tolist()) if not df.empty else ["All"]
    selected = st.selectbox("Channel Filter", channels, index=0)
    filtered = df if selected == "All" else df[df["channel"] == selected]
    render_kpi_strip(summarize_dataset(filtered))

    st.divider()
    c1, c2 = st.columns(2)
    c1.plotly_chart(plot_spend_vs_revenue_by_channel(filtered), use_container_width=True)
    c2.plotly_chart(plot_daily_performance_trend(filtered), use_container_width=True)
    st.plotly_chart(plot_campaign_roas_bar(filtered), use_container_width=True)

    camp_table = aggregate_by_dimension(filtered, ["campaign_name", "channel"])
    if not camp_table.empty:
        st.subheader("Campaign Performance Summary")
        st.dataframe(camp_table.round(2), use_container_width=True, hide_index=True)

    st.divider()
    render_approval_queue(db)


def page_assistant() -> None:
    st.title("AI Marketing Assistant")
    st.caption("Master Orchestrator: routes requests, delegates to specialist agents, validates outputs, and synthesizes recommendations.")
    db = get_db()
    df = db.get_campaigns_df()
    render_provenance_banner(infer_provenance(df))
    client = get_llm_client()
    has_key = render_api_guard(client)

    with st.form("hub_orch_form"):
        prompt = st.text_area(
            "Marketing Request",
            placeholder="e.g., Launch a Q1 B2B SaaS growth campaign with $15,000/month budget and optimize underperforming ads.",
            height=100,
        )
        c1, c2 = st.columns(2)
        product = c1.text_input("Product / Brand", value="Antigravity Cloud Suite")
        geo = c1.text_input("Target Geography", value="North America & UK")
        budget = c2.number_input("Monthly Budget (USD)", min_value=0, value=15000, step=500)
        goal = c2.text_input("Primary Goal", value="Maximize conversions with ROAS >= 2.5x")
        mode = st.radio("Routing Mode", ["Automatic Routing", "Manual Agent Selection"], horizontal=True)
        # Always shown: widgets inside a form don't rerun the page when the radio changes.
        manual_agents = st.multiselect(
            "Specialist Agents (used in Manual mode)",
            list(AGENT_REGISTRY.keys()),
            default=["strategist", "paid_ads", "analytics", "optimisation"],
        )
        submitted = st.form_submit_button("Run Master Orchestrator", type="primary", disabled=not has_key)

    if submitted and prompt.strip():
        selected = manual_agents if mode == "Manual Agent Selection" else None
        orch = get_orchestrator()
        with st.spinner("Running Master Orchestrator..."):
            resp = orch.run(
                request=prompt,
                business_context={"product": product, "geo": geo, "budget_usd": budget, "goal": goal},
                campaign_df=df,
                override_agents=selected,
                persist_run=True,
            )
        st.session_state["hub_last_orch"] = resp

    resp = st.session_state.get("hub_last_orch")
    if resp is not None:
        st.divider()
        st.subheader("Unified Recommendation")
        if resp.synthesis:
            st.info(resp.synthesis.executive_recommendation)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Unified Action Plan**")
                for step in resp.synthesis.unified_action_plan:
                    st.markdown(f"- {step}")
            with c2:
                st.markdown("**Safety & Human Approval**")
                st.write(resp.synthesis.human_approval_summary)
                for disc in resp.synthesis.safety_disclosures:
                    st.markdown(f"- {disc}")
        st.markdown(f"**Delegated Agents:** `{', '.join(resp.plan.selected_agents)}`")
        if resp.queued_approvals:
            st.warning(f"{len(resp.queued_approvals)} proposed action(s) added to the Human Approval Queue.")
        if resp.agent_results:
            tabs = st.tabs([r.agent_name for r in resp.agent_results.values()])
            for tab, r in zip(tabs, resp.agent_results.values()):
                with tab:
                    render_agent_meta(r)


def page_market_research() -> None:
    st.title("Market Research")
    st.caption("Competitor positioning, customer segments, and market hypotheses.")
    client = get_llm_client()
    has_key = render_api_guard(client)

    with st.form("hub_research_form"):
        product_desc = st.text_area("Product Description", value="AI performance marketing analytics & optimization platform.")
        competitors = st.text_input("Known Competitors (optional)", placeholder="e.g., HubSpot, Triple Whale")
        target = st.text_input("Target Market", value="Mid-market B2B SaaS and E-commerce teams")
        focus = st.text_area("Research Question", value="Analyze competitor positioning gaps and priority customer segments.")
        submitted = st.form_submit_button("Run Market Research Agent", type="primary", disabled=not has_key)

    if submitted:
        res = create_agent("research", llm_client=client).run(
            task=focus,
            context={"product": product_desc, "competitors": competitors or "None provided", "target_market": target},
        )
        st.session_state["hub_research_res"] = res

    res = st.session_state.get("hub_research_res")
    if res is not None:
        render_agent_meta(res)
        if res.output:
            out = res.output
            st.info(f"**Data Basis Notice:** {out.get('data_basis_notice', '')}")
            st.write(out.get("market_overview", ""))
            for comp in out.get("competitor_landscape", []):
                with st.container(border=True):
                    st.markdown(f"**{comp['competitor_name']}** (`{comp['evidence_basis']}`)")
                    st.write(comp["positioning_notes"])
            for seg in out.get("customer_segments", []):
                with st.container(border=True):
                    st.markdown(f"**{seg['segment_name']}**")
                    st.write("Needs: " + "; ".join(seg.get("needs", [])))


def page_seo() -> None:
    st.title("SEO Intelligence")
    st.caption("Keyword clustering, search intent analysis, and technical/on-page SEO recommendations.")
    client = get_llm_client()
    has_key = render_api_guard(client)

    with st.form("hub_seo_form"):
        topic = st.text_input("Product / Topic", value="B2B Marketing Attribution Platform")
        seeds = st.text_input("Seed Keywords", value="marketing attribution software, roas analytics, paid ads optimization")
        goal = st.text_area("SEO Goal", value="Build intent-mapped keyword clusters and prioritized on-page improvements.")
        submitted = st.form_submit_button("Run SEO Agent", type="primary", disabled=not has_key)

    if submitted:
        res = create_agent("seo", llm_client=client).run(
            task=goal,
            context={"topic": topic, "seed_keywords": [s.strip() for s in seeds.split(",") if s.strip()]},
        )
        st.session_state["hub_seo_res"] = res

    res = st.session_state.get("hub_seo_res")
    if res is not None:
        render_agent_meta(res)
        if res.output:
            out = res.output
            st.write(out.get("seo_summary", ""))
            if out.get("keyword_clusters"):
                st.dataframe(pd.DataFrame(out["keyword_clusters"]), use_container_width=True, hide_index=True)
            if out.get("on_page_recommendations"):
                st.dataframe(pd.DataFrame(out["on_page_recommendations"]), use_container_width=True, hide_index=True)


def page_content() -> None:
    st.title("Content Studio")
    st.caption("Generate ad copy variants, social media posts, and landing page copy.")
    client = get_llm_client()
    has_key = render_api_guard(client)

    with st.form("hub_content_form"):
        offer = st.text_input("Offer / Product", value="14-day free trial of Marketing Intelligence Hub")
        audience = st.text_input("Target Audience", value="Performance marketers managing multi-channel ad spend")
        brief = st.text_area("Creative Brief", value="Highlight unified CTR/CPA/ROAS analytics and human-in-the-loop safety.")
        submitted = st.form_submit_button("Generate Content Assets", type="primary", disabled=not has_key)

    if submitted:
        res = create_agent("content", llm_client=client).run(
            task=brief,
            context={"offer": offer, "audience": audience},
        )
        st.session_state["hub_content_res"] = res

    res = st.session_state.get("hub_content_res")
    if res is not None:
        render_agent_meta(res)
        if res.output:
            out = res.output
            t1, t2, t3 = st.tabs(["Ad Copy", "Social Posts", "Landing Page"])
            with t1:
                for v in out.get("ad_copy_variants", []):
                    with st.container(border=True):
                        st.markdown(f"**{v['platform']}** — {v['headline']}")
                        st.write(v["primary_text"])
                        st.caption(f"CTA: `{v['cta']}` | {v['compliance_note']}")
            with t2:
                for p in out.get("social_posts", []):
                    with st.container(border=True):
                        st.markdown(f"**{p['platform']}** ({p['content_format']}) — {p['hook']}")
                        st.write(p["body"])
            with t3:
                lp = out.get("landing_page", {})
                st.subheader(lp.get("hero_headline", ""))
                st.write(lp.get("hero_subheadline", ""))
                for b in lp.get("value_bullets", []):
                    st.markdown(f"- {b}")
                st.info(lp.get("proof_placeholder_note", ""))


def page_paid_ads() -> None:
    st.title("Paid Advertising Strategy")
    st.caption("Design Google Ads and Meta Ads strategies, budgets, and ad variations (requires human approval).")
    db = get_db()
    df = db.get_campaigns_df()
    summary = summarize_dataset(df)
    render_provenance_banner(summary["data_provenance"])
    client = get_llm_client()
    has_key = render_api_guard(client)

    with st.form("hub_paid_form"):
        budget = st.number_input("Monthly Budget (USD)", min_value=500, value=20000, step=500)
        product = st.text_input("Product", value="Marketing Intelligence Hub")
        notes = st.text_area("Campaign Notes", value="Focus on Google Search high-intent and Meta Retargeting/Lookalikes.")
        submitted = st.form_submit_button("Generate Paid Ads Strategy", type="primary", disabled=not has_key)

    if submitted:
        res = create_agent("paid_ads", llm_client=client).run(
            task=f"Create Google Ads & Meta Ads plan for {product} (${budget}/mo). {notes}",
            context={"budget_usd": budget, "campaign_dataset_summary": summary},
            data_provenance=summary["data_provenance"],
        )
        st.session_state["hub_paid_res"] = res
        if res.output and res.output.get("proposed_actions"):
            db.enqueue_approval_actions([{"source_agent": "paid_ads", **a} for a in res.output["proposed_actions"]])

    res = st.session_state.get("hub_paid_res")
    if res is not None:
        render_agent_meta(res)
        if res.output:
            out = res.output
            st.warning("Proposed campaigns are queued as `pending_approval`. No spend occurs automatically.")
            st.write(out.get("paid_strategy_summary", ""))
            c1, c2 = st.columns(2)
            for col, title, key in [(c1, "Google Ads Plan", "google_ads_plan"), (c2, "Meta Ads Plan", "meta_ads_plan")]:
                plan = out.get(key, {})
                with col:
                    with st.container(border=True):
                        st.subheader(title)
                        st.write(f"Budget: `${plan.get('recommended_monthly_budget_usd', 0):,.2f}` | Bidding: `{plan.get('bidding_strategy', '')}`")
                        for var in plan.get("ad_variations", []):
                            st.markdown(f"- **{var['variation_name']}**: {var['hook_or_headline']} (`{var['recommended_cta']}`)")


def page_campaign_analytics() -> None:
    st.title("Campaign Analytics")
    st.caption("CTR, CPC, CPM, CPA, Conversion Rate, and ROAS analytics with CSV upload and AI insights.")
    db = get_db()

    with st.expander("Upload Actual Campaign CSV or Reset Sample Dataset", expanded=False):
        uploaded = st.file_uploader("Upload Actual CSV", type=["csv"])
        c1, c2 = st.columns(2)
        if uploaded is not None:
            try:
                up_df = pd.read_csv(uploaded)
                if c1.button("Import Actual Data", type="primary"):
                    n = db.import_actual_csv(up_df, replace_existing=True)
                    st.success(f"Imported {n} actual rows.")
                    st.rerun()
            except Exception as exc:
                st.error(f"CSV error: {exc}")
        if c2.button("Reset to Sample Simulated Data"):
            db.reset_to_sample_data()
            st.rerun()

    df = db.get_campaigns_df()
    summary = summarize_dataset(df)
    render_provenance_banner(summary["data_provenance"])
    render_kpi_strip(summary)

    st.divider()
    c1, c2 = st.columns(2)
    c1.plotly_chart(plot_spend_vs_revenue_by_channel(df), use_container_width=True)
    c2.plotly_chart(plot_daily_performance_trend(df), use_container_width=True)
    c3, c4 = st.columns(2)
    c3.plotly_chart(plot_campaign_roas_bar(df), use_container_width=True)
    c4.plotly_chart(plot_ctr_vs_cpa_scatter(df), use_container_width=True)

    with st.expander("Enriched Campaign Data"):
        st.dataframe(enrich_campaign_metrics(df).round(2), use_container_width=True, hide_index=True)

    st.divider()
    client = get_llm_client()
    has_key = render_api_guard(client)
    q = st.text_input("Analytics Question", value="Summarize KPI trends, best channels, and weak segments.")
    if st.button("Run Marketing Analytics Agent", type="primary", disabled=not has_key):
        res = create_agent("analytics", llm_client=client).run(
            task=q,
            context={"campaign_dataset_summary": summary},
            data_provenance=summary["data_provenance"],
        )
        st.session_state["hub_analytics_res"] = res

    res = st.session_state.get("hub_analytics_res")
    if res is not None:
        render_agent_meta(res)
        if res.output:
            st.info(f"**Data Source Label:** {res.output.get('data_source_label', '')}")
            st.write(res.output.get("analytics_summary", ""))
            if res.output.get("kpi_findings"):
                st.dataframe(pd.DataFrame(res.output["kpi_findings"]), use_container_width=True, hide_index=True)


def page_campaign_optimisation() -> None:
    st.title("Campaign Optimisation")
    st.caption("Identify underperforming campaigns, recommend budget reallocations, design A/B tests, and approve changes.")
    db = get_db()
    df = db.get_campaigns_df()
    summary = summarize_dataset(df)
    render_provenance_banner(summary["data_provenance"])

    c1, c2, c3 = st.columns(3)
    min_roas = c1.slider("Min ROAS (x)", 0.5, 5.0, 2.0, 0.25)
    min_ctr = c2.slider("Min CTR (%)", 0.2, 5.0, 1.0, 0.1)
    max_cpa_mult = c3.slider("Max CPA Multiplier", 1.0, 3.0, 1.35, 0.05)

    diag = detect_underperforming_campaigns(df, min_roas, min_ctr, max_cpa_mult)
    if diag["underperformers"]:
        st.warning(f"Detected {len(diag['underperformers'])} underperforming campaign(s).")
        st.dataframe(pd.DataFrame(diag["underperformers"]), use_container_width=True, hide_index=True)
    if diag["budget_shift_candidates"]:
        st.markdown("**Rule-Based Budget Shift Candidates**")
        st.dataframe(pd.DataFrame(diag["budget_shift_candidates"]), use_container_width=True, hide_index=True)

    st.divider()
    client = get_llm_client()
    has_key = render_api_guard(client)
    goal = st.text_input("Optimisation Prompt", value="Recommend budget shifts and A/B tests for underperforming campaigns.")
    if st.button("Run Campaign Optimisation Agent", type="primary", disabled=not has_key):
        res = create_agent("optimisation", llm_client=client).run(
            task=goal,
            context={"campaign_dataset_summary": summary, "campaign_diagnostics": diag},
            data_provenance=summary["data_provenance"],
        )
        st.session_state["hub_opt_res"] = res
        if res.output:
            queued = [
                {
                    "source_agent": "optimisation",
                    "action_type": "budget_reallocation",
                    "channel": "Paid Media",
                    "target_entity": f"{p['from_campaign']} -> {p['to_campaign']}",
                    "description": f"Shift {p['shift_percentage']}%: {p['rationale']}",
                    "estimated_budget_impact": f"{p['shift_percentage']}% shift",
                    "risk_level": "medium",
                }
                for p in res.output.get("budget_reallocation_proposals", [])
            ] + [{"source_agent": "optimisation", **a} for a in res.output.get("proposed_actions", [])]
            if queued:
                db.enqueue_approval_actions(queued)

    res = st.session_state.get("hub_opt_res")
    if res is not None:
        render_agent_meta(res)
        if res.output:
            st.write(res.output.get("optimization_summary", ""))
            if res.output.get("ab_test_experiments"):
                st.dataframe(pd.DataFrame(res.output["ab_test_experiments"]), use_container_width=True, hide_index=True)

    st.divider()
    render_approval_queue(db)


def page_reports() -> None:
    st.title("Reports")
    st.caption("Executive performance summaries, exportable reports, and orchestrator run logs.")
    db = get_db()
    df = db.get_campaigns_df()
    summary = summarize_dataset(df)
    diag = detect_underperforming_campaigns(df)
    render_provenance_banner(summary["data_provenance"])

    client = get_llm_client()
    has_key = render_api_guard(client)
    focus = st.text_input("Report Focus", value="Generate an executive performance report with risks and a 30-day roadmap.")
    if st.button("Generate Executive Report", type="primary", disabled=not has_key):
        res = create_agent("reporting", llm_client=client).run(
            task=focus,
            context={"campaign_dataset_summary": summary, "campaign_diagnostics": diag},
            data_provenance=summary["data_provenance"],
        )
        st.session_state["hub_report_res"] = res

    res = st.session_state.get("hub_report_res")
    if res is not None:
        render_agent_meta(res)
        if res.output:
            out = res.output
            st.subheader(out.get("report_title", "Performance Report"))
            st.info(f"**Provenance:** {out.get('data_provenance_statement', '')}")
            st.write(out.get("executive_summary", ""))
            if out.get("actionable_recommendations"):
                st.dataframe(pd.DataFrame(out["actionable_recommendations"]), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Report (JSON)",
                data=json.dumps(out, indent=2),
                file_name="marketing_report.json",
                mime="application/json",
            )

    st.divider()
    st.subheader("Recent Orchestrator Runs")
    runs = db.get_recent_agent_runs(limit=10)
    if not runs:
        st.info("No orchestrator runs logged yet.")
    else:
        for run in runs:
            with st.expander(f"Run #{run['id']} · {run['created_at']} · {run['data_provenance']}"):
                st.write(run["request_text"])
                st.caption(f"Agents: {', '.join(run['orchestrator_plan'].get('selected_agents', []))}")


# ---------------------------------------------------------------------------
# Sidebar & Navigation
# ---------------------------------------------------------------------------

db = get_db()
with st.sidebar:
    st.markdown("## Marketing Intelligence Hub")
    st.caption("Multi-Agent Performance Marketing Platform")
    st.divider()
    st.text_input("Session Gemini API Key Override", type="password", key="hub_api_key")
    st.selectbox(
        "Gemini Model",
        GEMINI_MODELS,
        index=GEMINI_MODELS.index(get_default_model()),
        key="hub_model",
    )
    client = get_llm_client()
    st.write(f"- AI Agents Ready: **{'Yes' if client.is_configured else 'Needs API Key'}**")
    st.write("- Autonomous Ad Spend: **Disabled**")
    st.write(f"- Pending Approvals: **{len(db.list_approvals('pending_approval'))}**")

pages = [
    st.Page(page_overview, title="Marketing Overview", url_path="overview", default=True),
    st.Page(page_assistant, title="AI Marketing Assistant", url_path="assistant"),
    st.Page(page_market_research, title="Market Research", url_path="market-research"),
    st.Page(page_seo, title="SEO Intelligence", url_path="seo-intelligence"),
    st.Page(page_content, title="Content Studio", url_path="content-studio"),
    st.Page(page_paid_ads, title="Paid Advertising Strategy", url_path="paid-advertising"),
    st.Page(page_campaign_analytics, title="Campaign Analytics", url_path="campaign-analytics"),
    st.Page(page_campaign_optimisation, title="Campaign Optimisation", url_path="campaign-optimisation"),
    st.Page(page_reports, title="Reports", url_path="reports"),
]
st.navigation(pages).run()
