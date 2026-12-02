"""8. Reporting Agent."""

from __future__ import annotations

from utils.llm_client import BaseMarketingAgent, ReportingOutput


class ReportingAgent(BaseMarketingAgent):
    agent_key = "reporting"
    agent_name = "Reporting Agent"
    description = (
        "Generates campaign summaries and creates actionable executive performance reports."
    )
    output_schema = ReportingOutput
    temperature = 0.2
    system_prompt = (
        "You are a Director of Marketing Intelligence responsible for executive reporting.\n"
        "Produce decision-ready campaign summaries, highlight wins and risks, prioritize recommendations (P0/P1/P2), "
        "and outline a 30-day roadmap.\n"
        "INTEGRITY RULES:\n"
        "- State clearly in data_provenance_statement whether data is Sample / Simulated Dataset or Actual Uploaded Data.\n"
        "- Mark external actions as requires_human_approval=true."
    )
