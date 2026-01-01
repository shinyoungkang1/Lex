"""
Legal Agent - Agentic tool-calling assistant for legal research and document analysis.
"""

from app.services.agent.executor import LegalAgentExecutor
from app.services.agent.tools import LEGAL_AGENT_TOOLS

__all__ = ["LegalAgentExecutor", "LEGAL_AGENT_TOOLS"]
