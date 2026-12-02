"""Central Master Orchestrator coordinating all eight specialist marketing agents."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Type

import pandas as pd

from agents.analytics import MarketingAnalyticsAgent
from agents.content import ContentMarketingAgent
from agents.optimisation import CampaignOptimisationAgent
from agents.paid_ads import PaidAdvertisingAgent
from agents.reporting import ReportingAgent
from agents.research import MarketResearchAgent
from agents.seo import SEOAgent
from agents.strategist import MarketingStrategistAgent
from utils.database import DatabaseManager
from utils.llm_client import (
    AGENT_KEYS,
    AgentExecutionResult,
    BaseMarketingAgent,
    GeminiClient,
    LLMError,
    OrchestratorPlan,
    OrchestratorResponse,
    OrchestratorSynthesis,
    ValidationIssue,
    build_validation_report,
    extract_proposed_actions,
    get_logger,
)
from utils.metrics import (
    detect_underperforming_campaigns,
    infer_provenance,
    summarize_dataset,
)

logger = get_logger(__name__)

AGENT_REGISTRY: Dict[str, Type[BaseMarketingAgent]] = {
    "strategist": MarketingStrategistAgent,
    "research": MarketResearchAgent,
    "seo": SEOAgent,
    "content": ContentMarketingAgent,
    "paid_ads": PaidAdvertisingAgent,
    "analytics": MarketingAnalyticsAgent,
    "optimisation": CampaignOptimisationAgent,
    "reporting": ReportingAgent,
}

EXECUTION_ORDER: tuple[str, ...] = (
    "research",
    "strategist",
    "seo",
    "paid_ads",
    "content",
    "analytics",
    "optimisation",
    "reporting",
)

ROUTER_SYSTEM_PROMPT = (
    "You are the Master Marketing Orchestrator. Given a marketing request, select the relevant specialist agents "
    "from these exact keys:\n"
    "- strategist: Marketing strategy, objectives, target audiences, channel mix\n"
    "- research: Competitor research, customer segments, market positioning\n"
    "- seo: Keyword strategies, search intent, SEO improvements\n"
    "- content: Ad copy, social media content, landing page content\n"
    "- paid_ads: Google Ads and Meta Ads campaign strategies, budgets, ad variations\n"
    "- analytics: Campaign dataset KPIs (CTR, CPC, CPM, CPA, ROAS, CVR) and trends\n"
    "- optimisation: Underperforming campaigns, budget allocation changes, A/B testing\n"
    "- reporting: Campaign summaries and actionable performance reports\n"
    "Respond strictly as JSON matching OrchestratorPlan."
)

SYNTHESIS_SYSTEM_PROMPT = (
    "You are the Master Marketing Orchestrator synthesizing specialist agent outputs into a unified marketing recommendation.\n"
    "Never fabricate metrics, clearly disclose dataset provenance, and explicitly state that human approval is required "
    "before any external campaign or budget action."
)


def create_agent(agent_key: str, llm_client: Optional[GeminiClient] = None) -> BaseMarketingAgent:
    """Instantiate a specialist agent by key."""
    if agent_key not in AGENT_REGISTRY:
        raise ValueError(f"Unknown agent key '{agent_key}'. Available: {sorted(AGENT_REGISTRY)}")
    return AGENT_REGISTRY[agent_key](llm_client=llm_client)


class MasterOrchestrator:
    """Understands requests, routes to specialist agents, validates outputs, and synthesizes recommendations."""

    def __init__(
        self,
        llm_client: Optional[GeminiClient] = None,
        db_manager: Optional[DatabaseManager] = None,
    ) -> None:
        self.llm_client = llm_client or GeminiClient()
        self.db_manager = db_manager
        self.agents: Dict[str, BaseMarketingAgent] = {
            key: cls(llm_client=self.llm_client) for key, cls in AGENT_REGISTRY.items()
        }

    @staticmethod
    def _order_agents(selected: List[str]) -> List[str]:
        valid = [k for k in selected if k in AGENT_REGISTRY]
        if not valid:
            valid = ["strategist", "analytics", "reporting"]
        return [k for k in EXECUTION_ORDER if k in valid]

    @staticmethod
    def fallback_route(request: str) -> OrchestratorPlan:
        """Deterministic keyword router used when LLM routing is skipped or unavailable."""
        text = request.lower()
        keyword_map = {
            "research": ["competitor", "market", "segment", "positioning", "research", "landscape"],
            "strategist": ["strategy", "strategic", "launch", "objective", "funnel", "audience", "plan"],
            "seo": ["seo", "keyword", "search intent", "organic", "ranking", "serp"],
            "content": ["copy", "content", "social", "landing page", "headline", "creative", "post"],
            "paid_ads": ["google ads", "meta ads", "facebook", "instagram", "paid", "ppc", "budget"],
            "analytics": ["analytics", "ctr", "cpc", "cpm", "cpa", "roas", "conversion rate", "kpi", "metrics"],
            "optimisation": ["optimize", "optimise", "underperform", "reallocate", "a/b", "ab test", "waste"],
            "reporting": ["report", "summary", "executive", "brief", "roadmap"],
        }
        selected = [key for key, words in keyword_map.items() if any(w in text for w in words)]
        if not selected:
            selected = ["strategist", "paid_ads", "analytics", "reporting"]
        ordered = MasterOrchestrator._order_agents(selected)
        return OrchestratorPlan(
            intent_summary=f"Routed request: {request[:140]}",
            selected_agents=ordered,
            delegation_rationale="Selected specialist agents matching marketing domain intent.",
            needs_campaign_data=any(k in ordered for k in ("analytics", "optimisation", "reporting", "paid_ads")),
        )

    def plan_execution(self, request: str, override_agents: Optional[List[str]] = None) -> OrchestratorPlan:
        """Identify relevant specialist agents via Gemini routing or manual overrides."""
        if override_agents:
            return OrchestratorPlan(
                intent_summary=f"User-selected specialist workflow: {request[:140]}",
                selected_agents=self._order_agents(override_agents),
                delegation_rationale="Executed user-selected specialist agents in dependency order.",
                needs_campaign_data=True,
            )
        try:
            plan = self.llm_client.generate_structured(
                system_prompt=ROUTER_SYSTEM_PROMPT,
                user_prompt=f"User Request:\n{request}\n\nAvailable keys: {list(AGENT_KEYS)}",
                response_schema=OrchestratorPlan,
                temperature=0.1,
            )
            plan.selected_agents = self._order_agents(plan.selected_agents)
            return plan
        except LLMError as exc:
            logger.warning("LLM routing fallback triggered: %s", exc)
            return self.fallback_route(request)

    def run(
        self,
        request: str,
        business_context: Optional[Dict[str, Any]] = None,
        campaign_df: Optional[pd.DataFrame] = None,
        override_agents: Optional[List[str]] = None,
        persist_run: bool = True,
    ) -> OrchestratorResponse:
        """Delegate tasks, collect & validate outputs, queue approvals, and unify recommendations."""
        if campaign_df is None and self.db_manager is not None:
            campaign_df = self.db_manager.get_campaigns_df()

        data_provenance = infer_provenance(campaign_df) if campaign_df is not None else "sample_simulated"
        dataset_summary = summarize_dataset(campaign_df) if campaign_df is not None else {}
        diagnostics = detect_underperforming_campaigns(campaign_df) if campaign_df is not None else {}

        plan = self.plan_execution(request=request, override_agents=override_agents)
        agent_results: Dict[str, AgentExecutionResult] = {}
        collected_outputs: Dict[str, Dict[str, Any]] = {}
        all_issues: List[ValidationIssue] = []

        shared_context: Dict[str, Any] = {
            "business_context": business_context or {},
            "data_provenance": data_provenance,
            "campaign_dataset_summary": dataset_summary,
            "campaign_diagnostics": diagnostics,
            "prior_agent_outputs": {},
        }

        for agent_key in plan.selected_agents:
            result = self.agents[agent_key].run(
                task=request,
                context=shared_context,
                data_provenance=data_provenance,
            )
            agent_results[agent_key] = result
            for warn in result.validation_warnings:
                all_issues.append(ValidationIssue(agent_name=agent_key, severity="warning", message=warn))
            if not result.success and result.error:
                all_issues.append(ValidationIssue(agent_name=agent_key, severity="error", message=result.error))
            if result.output is not None:
                collected_outputs[agent_key] = result.output
                shared_context["prior_agent_outputs"][agent_key] = result.output

        proposed_actions = extract_proposed_actions(collected_outputs)
        validation_report = build_validation_report(issues=all_issues, proposed_actions=proposed_actions)

        queued_approvals: List[Dict[str, Any]] = []
        if persist_run and self.db_manager is not None and proposed_actions:
            ids = self.db_manager.enqueue_approval_actions(proposed_actions)
            for action, row_id in zip(proposed_actions, ids):
                queued_approvals.append({"id": row_id, "status": "pending_approval", **action})
        else:
            queued_approvals = [{"id": None, "status": "pending_approval", **a} for a in proposed_actions]

        synthesis = self._synthesize(
            request=request,
            plan=plan,
            collected_outputs=collected_outputs,
            agent_results=agent_results,
            data_provenance=data_provenance,
            queued_approvals=queued_approvals,
        )

        if persist_run and self.db_manager is not None:
            try:
                self.db_manager.log_agent_run(
                    request_text=request,
                    orchestrator_plan=plan.model_dump(),
                    agent_results={k: v.model_dump() for k, v in agent_results.items()},
                    synthesis=synthesis.model_dump() if synthesis else None,
                    data_provenance=data_provenance,
                )
            except Exception as exc:
                logger.warning("Failed to log orchestrator run: %s", exc)

        return OrchestratorResponse(
            request=request,
            plan=plan,
            agent_results=agent_results,
            synthesis=synthesis,
            validation_report=validation_report,
            queued_approvals=queued_approvals,
            data_provenance=data_provenance,
        )

    def _synthesize(
        self,
        request: str,
        plan: OrchestratorPlan,
        collected_outputs: Dict[str, Dict[str, Any]],
        agent_results: Dict[str, AgentExecutionResult],
        data_provenance: str,
        queued_approvals: List[Dict[str, Any]],
    ) -> OrchestratorSynthesis:
        if not collected_outputs:
            errors = [f"{res.agent_name}: {res.error}" for res in agent_results.values() if res.error]
            return OrchestratorSynthesis(
                executive_recommendation="No specialist agent succeeded. Verify GEMINI_API_KEY and retry.",
                unified_action_plan=errors or ["Configure GEMINI_API_KEY in .env or sidebar."],
                cross_agent_conflicts_or_gaps=["All delegated agent calls failed."],
                human_approval_summary="No external actions queued.",
                safety_disclosures=[f"Dataset provenance: {data_provenance}.", "Autonomous spend disabled."],
            )

        prompt = (
            f"Request: {request}\nData Provenance: {data_provenance}\n"
            f"Delegated Agents: {plan.selected_agents}\nQueued Approvals: {len(queued_approvals)}\n\n"
            f"Specialist Outputs:\n```json\n{json.dumps(collected_outputs, indent=2, default=str)}\n```"
        )
        try:
            synthesis = self.llm_client.generate_structured(
                system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                user_prompt=prompt,
                response_schema=OrchestratorSynthesis,
                temperature=0.2,
            )
            if not any("approval" in d.lower() for d in synthesis.safety_disclosures):
                synthesis.safety_disclosures.append("Human approval is required before any external campaign action.")
            if not any("simulated" in d.lower() or "actual" in d.lower() for d in synthesis.safety_disclosures):
                label = "Sample / Simulated Dataset" if data_provenance == "sample_simulated" else data_provenance
                synthesis.safety_disclosures.append(f"Dataset provenance: {label}.")
            return synthesis
        except LLMError as exc:
            logger.warning("Synthesis fallback triggered: %s", exc)
            return OrchestratorSynthesis(
                executive_recommendation=f"Completed {len(collected_outputs)}/{len(plan.selected_agents)} specialist agents.",
                unified_action_plan=[f"Review {agent_results[k].agent_name} output." for k in collected_outputs],
                cross_agent_conflicts_or_gaps=[f"Synthesis fallback: {exc}"],
                human_approval_summary=f"{len(queued_approvals)} action(s) queued as pending_approval.",
                safety_disclosures=[f"Dataset provenance: {data_provenance}.", "No autonomous ad spend."],
            )
