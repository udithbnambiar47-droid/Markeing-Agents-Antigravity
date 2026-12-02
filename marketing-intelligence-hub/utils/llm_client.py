"""Gemini API client, schemas, prompt loader, base agent, and safety validators."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

HUB_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = HUB_ROOT / "prompts"
load_dotenv(dotenv_path=HUB_ROOT / ".env", override=False)

T = TypeVar("T", bound=BaseModel)


def get_logger(name: str) -> logging.Logger:
    """Return a structured logger without exposing sensitive credentials."""
    logger = logging.getLogger(name)
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = get_logger(__name__)


def load_prompt_markdown(filename: str, fallback: str) -> str:
    """Load an agent system prompt from `prompts/<filename>` with fallback."""
    path = PROMPTS_DIR / filename
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return fallback


# ---------------------------------------------------------------------------
# Structured Output Schemas
# ---------------------------------------------------------------------------

class ProposedAction(BaseModel):
    action_type: str
    channel: str
    target_entity: str
    description: str
    estimated_budget_impact: str
    risk_level: Literal["low", "medium", "high"] = "medium"
    requires_human_approval: bool = True


class CampaignObjective(BaseModel):
    objective: str
    kpi: str
    target_note: str
    timeframe: str


class AudienceSegment(BaseModel):
    segment_name: str
    demographics_and_firmographics: str
    pain_points: List[str]
    value_proposition: str
    preferred_channels: List[str]


class ChannelAllocation(BaseModel):
    channel: str
    role_in_funnel: str
    suggested_share_pct: float
    rationale: str


class StrategistOutput(BaseModel):
    executive_summary: str
    campaign_objectives: List[CampaignObjective]
    target_audiences: List[AudienceSegment]
    strategic_pillars: List[str]
    channel_mix_rationale: List[ChannelAllocation]
    assumptions_and_gaps: List[str]


class CompetitorProfile(BaseModel):
    competitor_name: str
    positioning_notes: str
    strengths_hypothesis: List[str]
    potential_gaps: List[str]
    evidence_basis: Literal["user_provided", "analytical_hypothesis"]


class CustomerSegment(BaseModel):
    segment_name: str
    needs: List[str]
    buying_triggers: List[str]
    common_objections: List[str]


class MarketResearchOutput(BaseModel):
    market_overview: str
    data_basis_notice: str
    competitor_landscape: List[CompetitorProfile]
    customer_segments: List[CustomerSegment]
    positioning_recommendations: List[str]
    research_verification_steps: List[str]


class KeywordCluster(BaseModel):
    cluster_name: str
    primary_keyword: str
    secondary_keywords: List[str]
    search_intent: Literal["informational", "navigational", "commercial", "transactional"]
    funnel_stage: str
    priority: Literal["high", "medium", "low"]


class SEORecommendation(BaseModel):
    area: str
    recommendation: str
    impact: Literal["high", "medium", "low"]
    effort: Literal["low", "medium", "high"]


class SEOOutput(BaseModel):
    seo_summary: str
    keyword_clusters: List[KeywordCluster]
    on_page_recommendations: List[SEORecommendation]
    technical_seo_checklist: List[str]
    content_gap_opportunities: List[str]


class AdCopyVariant(BaseModel):
    platform: str
    angle: str
    headline: str
    primary_text: str
    cta: str
    compliance_note: str


class SocialPost(BaseModel):
    platform: str
    content_format: str
    hook: str
    body: str
    hashtags: List[str]
    cta: str


class FAQItem(BaseModel):
    question: str
    answer: str


class LandingPageCopy(BaseModel):
    hero_headline: str
    hero_subheadline: str
    value_bullets: List[str]
    proof_placeholder_note: str
    primary_cta: str
    faq_items: List[FAQItem]


class ContentOutput(BaseModel):
    content_strategy_note: str
    ad_copy_variants: List[AdCopyVariant]
    social_posts: List[SocialPost]
    landing_page: LandingPageCopy


class AdVariationConcept(BaseModel):
    variation_name: str
    format_type: str
    hook_or_headline: str
    targeting_angle: str
    recommended_cta: str


class PlatformCampaignPlan(BaseModel):
    platform: str
    campaign_objective: str
    bidding_strategy: str
    recommended_monthly_budget_usd: float
    audience_and_keyword_targeting: List[str]
    ad_variations: List[AdVariationConcept]
    measurement_notes: str


class PaidAdsOutput(BaseModel):
    paid_strategy_summary: str
    google_ads_plan: PlatformCampaignPlan
    meta_ads_plan: PlatformCampaignPlan
    budget_split_rationale: str
    requires_human_approval: bool = True
    proposed_actions: List[ProposedAction]


class KPIFinding(BaseModel):
    metric_name: str
    observed_value: str
    interpretation: str
    status: Literal["strong", "healthy", "watch", "underperforming", "insufficient_data"]


class AnalyticsOutput(BaseModel):
    analytics_summary: str
    data_source_label: str
    kpi_findings: List[KPIFinding]
    performance_trends: List[str]
    top_performing_segments: List[str]
    underperforming_areas: List[str]
    data_quality_notes: List[str]


class UnderperformingCampaign(BaseModel):
    campaign_name: str
    channel: str
    observed_issues: List[str]
    root_cause_hypothesis: str
    recommended_action: str


class BudgetProposal(BaseModel):
    from_campaign: str
    to_campaign: str
    shift_percentage: float
    rationale: str
    requires_human_approval: bool = True


class ABTestProposal(BaseModel):
    experiment_name: str
    hypothesis: str
    control: str
    variant: str
    primary_metric: str
    recommended_duration_days: int


class OptimizationOutput(BaseModel):
    optimization_summary: str
    underperforming_campaigns: List[UnderperformingCampaign]
    budget_reallocation_proposals: List[BudgetProposal]
    ab_test_experiments: List[ABTestProposal]
    proposed_actions: List[ProposedAction]


class ActionableRecommendation(BaseModel):
    priority: Literal["P0", "P1", "P2"]
    owner_role: str
    recommendation: str
    expected_outcome: str
    requires_human_approval: bool = True


class ReportingOutput(BaseModel):
    report_title: str
    data_provenance_statement: str
    executive_summary: str
    key_highlights: List[str]
    key_risks_and_anomalies: List[str]
    actionable_recommendations: List[ActionableRecommendation]
    next_30_day_roadmap: List[str]


AGENT_KEYS = (
    "strategist",
    "research",
    "seo",
    "content",
    "paid_ads",
    "analytics",
    "optimisation",
    "reporting",
)


class OrchestratorPlan(BaseModel):
    intent_summary: str
    selected_agents: List[str]
    delegation_rationale: str
    needs_campaign_data: bool = True


class OrchestratorSynthesis(BaseModel):
    executive_recommendation: str
    unified_action_plan: List[str]
    cross_agent_conflicts_or_gaps: List[str]
    human_approval_summary: str
    safety_disclosures: List[str]


class ValidationIssue(BaseModel):
    agent_name: str
    severity: Literal["info", "warning", "error"]
    message: str


class ValidationReport(BaseModel):
    is_valid: bool
    issues: List[ValidationIssue] = Field(default_factory=list)
    approved_actions_required_count: int = 0


class AgentExecutionResult(BaseModel):
    agent_key: str
    agent_name: str
    success: bool
    model_used: str
    latency_ms: float
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    validation_warnings: List[str] = Field(default_factory=list)


class OrchestratorResponse(BaseModel):
    request: str
    plan: OrchestratorPlan
    agent_results: Dict[str, AgentExecutionResult]
    synthesis: Optional[OrchestratorSynthesis] = None
    validation_report: ValidationReport
    queued_approvals: List[Dict[str, Any]] = Field(default_factory=list)
    data_provenance: str = "sample_simulated"


# ---------------------------------------------------------------------------
# Gemini Client
# ---------------------------------------------------------------------------

class LLMError(RuntimeError):
    """Base exception for LLM client failures."""


class MissingAPIKeyError(LLMError):
    """Raised when GEMINI_API_KEY is missing."""


class LLMGenerationError(LLMError):
    """Raised when structured generation fails."""


class GeminiClient:
    """Google GenAI wrapper enforcing structured JSON output and retries."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 2,
        retry_delay_seconds: float = 1.5,
    ) -> None:
        env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        resolved_key = (api_key if api_key is not None else env_key).strip()
        self.model = (model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip() or "gemini-2.5-flash"
        self.max_retries = max(0, max_retries)
        self.retry_delay_seconds = max(0.2, retry_delay_seconds)
        self._api_key = resolved_key if resolved_key != "your_gemini_api_key_here" else ""
        self._client: Optional[genai.Client] = None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> genai.Client:
        if not self.is_configured:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not configured. Set it in .env or the sidebar session field."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        temperature: float = 0.2,
    ) -> T:
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                return self._parse_response(response, response_schema)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning("Parse failure (%s) attempt %d: %s", response_schema.__name__, attempt + 1, exc)
            except Exception as exc:
                last_error = exc
                logger.warning("Gemini API failure (%s) attempt %d: %s", type(exc).__name__, attempt + 1, exc)
            if attempt < self.max_retries:
                time.sleep(self.retry_delay_seconds * (attempt + 1))
        raise LLMGenerationError(f"Failed to generate {response_schema.__name__}: {last_error}") from last_error

    @staticmethod
    def _parse_response(response: object, response_schema: Type[T]) -> T:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed
        if isinstance(parsed, BaseModel):
            return response_schema.model_validate(parsed.model_dump())
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise ValueError("Empty response text returned by Gemini API.")
        return response_schema.model_validate(json.loads(raw_text))


# ---------------------------------------------------------------------------
# Validation & Safety Enforcement
# ---------------------------------------------------------------------------

def validate_agent_output(
    agent_key: str,
    raw_output: Dict[str, Any],
    schema_cls: Type[BaseModel],
    expected_provenance: str = "sample_simulated",
) -> tuple[Dict[str, Any], List[ValidationIssue]]:
    """Validate structured schema compliance and enforce safety/provenance rules."""
    issues: List[ValidationIssue] = []
    try:
        model = schema_cls.model_validate(raw_output)
    except ValidationError as exc:
        issues.append(ValidationIssue(agent_name=agent_key, severity="error", message=str(exc)))
        return raw_output, issues

    if isinstance(model, PaidAdsOutput):
        if not model.requires_human_approval:
            model.requires_human_approval = True
            issues.append(ValidationIssue(agent_name=agent_key, severity="warning", message="Forced requires_human_approval=True."))
        for plan in (model.google_ads_plan, model.meta_ads_plan):
            if plan.recommended_monthly_budget_usd < 0:
                plan.recommended_monthly_budget_usd = 0.0
                issues.append(ValidationIssue(agent_name=agent_key, severity="warning", message="Clamped negative budget to 0.0."))
        for action in model.proposed_actions:
            action.requires_human_approval = True

    elif isinstance(model, OptimizationOutput):
        for prop in model.budget_reallocation_proposals:
            if not prop.requires_human_approval:
                prop.requires_human_approval = True
                issues.append(ValidationIssue(agent_name=agent_key, severity="warning", message="Forced requires_human_approval=True on budget shift."))
            if prop.shift_percentage <= 0 or prop.shift_percentage > 100:
                prop.shift_percentage = min(max(prop.shift_percentage, 0.0), 100.0)
                issues.append(ValidationIssue(agent_name=agent_key, severity="warning", message="Clamped budget shift percentage to [0, 100]."))
        for action in model.proposed_actions:
            action.requires_human_approval = True

    elif isinstance(model, ReportingOutput):
        for rec in model.actionable_recommendations:
            rec.requires_human_approval = True
        if expected_provenance == "sample_simulated" and "simulated" not in model.data_provenance_statement.lower():
            model.data_provenance_statement = f"Sample / Simulated Dataset ({model.data_provenance_statement})"
            issues.append(ValidationIssue(agent_name=agent_key, severity="warning", message="Normalized provenance to Sample / Simulated Dataset."))

    elif isinstance(model, AnalyticsOutput):
        if expected_provenance == "sample_simulated" and "simulated" not in model.data_source_label.lower():
            model.data_source_label = "Sample / Simulated Dataset"
            issues.append(ValidationIssue(agent_name=agent_key, severity="warning", message="Tagged analytics output as Sample / Simulated Dataset."))

    elif isinstance(model, MarketResearchOutput) and not model.data_basis_notice.strip():
        model.data_basis_notice = "Analytical hypotheses unless supplied by the user."
        issues.append(ValidationIssue(agent_name=agent_key, severity="info", message="Added default data_basis_notice."))

    return model.model_dump(), issues


def extract_proposed_actions(agent_outputs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect all external actions requiring human review across agent outputs."""
    collected: List[Dict[str, Any]] = []
    for agent_key, payload in agent_outputs.items():
        if not isinstance(payload, dict):
            continue
        for raw_action in payload.get("proposed_actions", []) or []:
            try:
                action = ProposedAction.model_validate(raw_action)
                action.requires_human_approval = True
                collected.append({"source_agent": agent_key, **action.model_dump()})
            except ValidationError:
                continue
        for prop in payload.get("budget_reallocation_proposals", []) or []:
            if isinstance(prop, dict) and prop.get("from_campaign") and prop.get("to_campaign"):
                collected.append(
                    {
                        "source_agent": agent_key,
                        "action_type": "budget_reallocation",
                        "channel": "Paid Media",
                        "target_entity": f"{prop['from_campaign']} -> {prop['to_campaign']}",
                        "description": f"Shift {prop.get('shift_percentage', 0)}% budget: {prop.get('rationale', '')}",
                        "estimated_budget_impact": f"{prop.get('shift_percentage', 0)}% reallocation",
                        "risk_level": "medium",
                        "requires_human_approval": True,
                    }
                )
    return collected


def build_validation_report(issues: List[ValidationIssue], proposed_actions: List[Dict[str, Any]]) -> ValidationReport:
    """Summarize validation status across all executed agents."""
    return ValidationReport(
        is_valid=not any(i.severity == "error" for i in issues),
        issues=issues,
        approved_actions_required_count=len(proposed_actions),
    )


# ---------------------------------------------------------------------------
# Base Agent Class
# ---------------------------------------------------------------------------

class BaseMarketingAgent:
    """Reusable base class for specialist marketing AI agents."""

    agent_key: str = "base"
    agent_name: str = "Base Marketing Agent"
    description: str = ""
    system_prompt: str = ""
    output_schema: Type[BaseModel] = BaseModel
    temperature: float = 0.2

    def __init__(self, llm_client: Optional[GeminiClient] = None) -> None:
        self.llm_client = llm_client or GeminiClient()

    def build_user_prompt(self, task: str, context: Optional[Dict[str, Any]] = None) -> str:
        context_block = json.dumps(context or {}, indent=2, default=str)
        return (
            f"### Marketing Task\n{task.strip()}\n\n"
            f"### Verified Context & Dataset Summary\n```json\n{context_block}\n```\n\n"
            "### Mandatory Grounding & Safety Rules\n"
            "1. Only cite campaign metrics present in the verified context.\n"
            "2. Never fabricate competitor statistics or historical campaign results.\n"
            "3. Clearly distinguish observed facts from analytical hypotheses.\n"
            "4. Mark all external actions as requiring human approval.\n"
            "5. Respond strictly in the required JSON schema."
        )

    def run(
        self,
        task: str,
        context: Optional[Dict[str, Any]] = None,
        data_provenance: str = "sample_simulated",
    ) -> AgentExecutionResult:
        start = time.perf_counter()
        try:
            structured = self.llm_client.generate_structured(
                system_prompt=self.system_prompt,
                user_prompt=self.build_user_prompt(task=task, context=context),
                response_schema=self.output_schema,
                temperature=self.temperature,
            )
            validated_dict, issues = validate_agent_output(
                agent_key=self.agent_key,
                raw_output=structured.model_dump(),
                schema_cls=self.output_schema,
                expected_provenance=data_provenance,
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            warnings = [f"[{i.severity.upper()}] {i.message}" for i in issues if i.severity != "error"]
            errors = [i.message for i in issues if i.severity == "error"]
            if errors:
                return AgentExecutionResult(
                    agent_key=self.agent_key,
                    agent_name=self.agent_name,
                    success=False,
                    model_used=self.llm_client.model,
                    latency_ms=latency_ms,
                    output=validated_dict,
                    error="; ".join(errors),
                    validation_warnings=warnings,
                )
            return AgentExecutionResult(
                agent_key=self.agent_key,
                agent_name=self.agent_name,
                success=True,
                model_used=self.llm_client.model,
                latency_ms=latency_ms,
                output=validated_dict,
                validation_warnings=warnings,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning("%s error: %s", self.agent_name, exc)
            return AgentExecutionResult(
                agent_key=self.agent_key,
                agent_name=self.agent_name,
                success=False,
                model_used=self.llm_client.model,
                latency_ms=latency_ms,
                error=str(exc),
            )
