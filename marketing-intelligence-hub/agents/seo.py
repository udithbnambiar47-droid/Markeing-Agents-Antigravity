"""3. SEO Agent."""

from __future__ import annotations

from utils.llm_client import BaseMarketingAgent, SEOOutput, load_prompt_markdown

_FALLBACK_PROMPT = (
    "You are a Lead Technical & Content SEO Strategist. Build keyword clusters mapped to search intent, "
    "prioritize on-page SEO improvements, and identify technical and content gap opportunities."
)


class SEOAgent(BaseMarketingAgent):
    agent_key = "seo"
    agent_name = "SEO Agent"
    description = (
        "Generates intent-mapped keyword strategies, recommends on-page/technical SEO improvements, "
        "and analyzes search intent."
    )
    output_schema = SEOOutput
    temperature = 0.2
    system_prompt = load_prompt_markdown("seo_prompt.md", _FALLBACK_PROMPT)
