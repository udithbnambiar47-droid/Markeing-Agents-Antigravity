"""4. Content Marketing Agent."""

from __future__ import annotations

from utils.llm_client import BaseMarketingAgent, ContentOutput, load_prompt_markdown

_FALLBACK_PROMPT = (
    "You are a Senior Performance Copywriter & Content Marketing Director. "
    "Generate compliant ad copy variants, social media content, and conversion-focused landing page copy."
)


class ContentMarketingAgent(BaseMarketingAgent):
    agent_key = "content"
    agent_name = "Content Marketing Agent"
    description = (
        "Generates ad copy variants, creates social media content, and develops landing page copy."
    )
    output_schema = ContentOutput
    temperature = 0.45
    system_prompt = load_prompt_markdown("content_prompt.md", _FALLBACK_PROMPT)
