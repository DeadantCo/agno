"""
AnySearch Tools
=============================

Demonstrates AnySearch tools for web search, vertical search, batch search and page extraction.

No API key is required: anonymous requests run on AnySearch's daily free quota.
Set ANYSEARCH_API_KEY to switch to the paid quota.
Docs: https://www.anysearch.com/docs
"""

import asyncio

from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno.tools.anysearch import AnySearchTools

# ---------------------------------------------------------------------------
# Create Agents
# ---------------------------------------------------------------------------

# Example 1: General web search, batch search and extraction
agent = Agent(
    model=OpenAIResponses(id="gpt-5.6-luna"),
    tools=[AnySearchTools()],
    instructions=["Search the web and cite the source URL for every claim."],
    markdown=True,
)

# Example 2: Vertical search. The agent lists sub-domains first, then calls search with a tag and params.
vertical_agent = Agent(
    model=OpenAIResponses(id="gpt-5.6-luna"),
    tools=[AnySearchTools(enable_batch_search=False, enable_extract=False)],
    instructions=[
        "For finance questions call get_sub_domains first to find the tag and the params it requires.",
        "Then call search with that tag and params.",
    ],
    markdown=True,
)

# ---------------------------------------------------------------------------
# Run Agents
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Sync
    agent.print_response(
        "What is the latest stable release of CPython? Cite the source."
    )

    # Vertical search
    vertical_agent.print_response("What is the current stock quote for AAPL?")

    # Async
    asyncio.run(
        agent.aprint_response("Compare the latest releases of FastAPI and Flask.")
    )
