"""2. Market Research Agent."""

from __future__ import annotations

from utils.llm_client import BaseMarketingAgent, MarketResearchOutput, load_prompt_markdown

_FALLBACK_PROMPT = (
    "You are a Senior Market Research Analyst. Analyze competitor positioning, identify customer segments, "
    "and distinguish user-provided facts from analytical hypotheses without fabricating data."
)


class MarketResearchAgent(BaseMarketingAgent):
    agent_key = "research"
    agent_name = "Market Research Agent"
    description = (
        "Conducts competitor positioning analysis, identifies customer segments, "
        "and frames differentiation hypotheses without fabricating data."
    )
    output_schema = MarketResearchOutput
    temperature = 0.25
    system_prompt = load_prompt_markdown("research_prompt.md", _FALLBACK_PROMPT)
