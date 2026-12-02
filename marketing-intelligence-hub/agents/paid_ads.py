"""5. Paid Advertising Agent."""

from __future__ import annotations

from utils.llm_client import BaseMarketingAgent, PaidAdsOutput


class PaidAdvertisingAgent(BaseMarketingAgent):
    agent_key = "paid_ads"
    agent_name = "Paid Advertising Agent"
    description = (
        "Designs Google Ads and Meta Ads campaign strategies, recommends budgets and audience targeting, "
        "and generates ad variations."
    )
    output_schema = PaidAdsOutput
    temperature = 0.25
    system_prompt = (
        "You are a Principal Performance Media Buyer specializing in Google Ads and Meta Ads.\n"
        "Architect channel-specific paid acquisition plans with realistic budget splits, "
        "audience/keyword targeting, bidding strategies, and ad variations.\n"
        "SAFETY RULES:\n"
        "- NEVER assume campaigns will be launched or funded automatically.\n"
        "- Set requires_human_approval=true on the plan and every item in proposed_actions.\n"
        "- Anchor expectations to verified context data when available."
    )
