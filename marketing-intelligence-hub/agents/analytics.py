"""6. Marketing Analytics Agent."""

from __future__ import annotations

from utils.llm_client import AnalyticsOutput, BaseMarketingAgent, load_prompt_markdown

_FALLBACK_PROMPT = (
    "You are a Lead Marketing Data Analyst. Interpret CTR, CPC, CPM, CPA, Conversion Rate, and ROAS "
    "strictly from the verified dataset summary, identify trends, and tag data_source_label accurately."
)


class MarketingAnalyticsAgent(BaseMarketingAgent):
    agent_key = "analytics"
    agent_name = "Marketing Analytics Agent"
    description = (
        "Analyzes campaign datasets, interprets CTR, CPC, CPM, CPA, ROAS, and conversion rate, "
        "and identifies performance trends."
    )
    output_schema = AnalyticsOutput
    temperature = 0.15
    system_prompt = load_prompt_markdown("analytics_prompt.md", _FALLBACK_PROMPT)
