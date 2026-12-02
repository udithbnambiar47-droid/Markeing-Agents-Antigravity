"""1. Marketing Strategist Agent."""

from __future__ import annotations

from utils.llm_client import BaseMarketingAgent, StrategistOutput, load_prompt_markdown

_FALLBACK_PROMPT = (
    "You are the Principal Marketing Strategist. Define SMART campaign objectives, "
    "target audience segments, strategic pillars, and balanced channel mix allocations."
)


class MarketingStrategistAgent(BaseMarketingAgent):
    agent_key = "strategist"
    agent_name = "Marketing Strategist Agent"
    description = (
        "Develops marketing strategies, defines measurable campaign objectives, "
        "and recommends target audiences and channel mix."
    )
    output_schema = StrategistOutput
    temperature = 0.25
    system_prompt = load_prompt_markdown("strategist_prompt.md", _FALLBACK_PROMPT)
