"""
Web Context Provider with AnySearch
===================================

`AnySearchBackend` speaks directly to AnySearch's HTTP API. Four tools:
`web_search(query, tag, params)` for general or vertical search,
`web_search_batch(queries)` for one to five independent searches,
`web_extract(url)` for a page's clean content, and
`web_sub_domains(domains)` to list vertical sub-domains and their required params.

It is keyless: anonymous traffic runs on AnySearch's daily free quota, and
`ANYSEARCH_API_KEY` switches to the paid quota. The backend can also back the
knowledge readers' page fetching (`extractor_id="anysearch"`).

Requires:
    OPENAI_API_KEY
    ANYSEARCH_API_KEY   (optional, https://www.anysearch.com/docs)
"""

from __future__ import annotations

import asyncio

from agno.agent import Agent
from agno.context.web import AnySearchBackend, WebContextProvider
from agno.models.openai import OpenAIResponses

# ---------------------------------------------------------------------------
# Create the provider
# ---------------------------------------------------------------------------
backend = AnySearchBackend()  # reads ANYSEARCH_API_KEY from env when set
web = WebContextProvider(backend=backend, model=OpenAIResponses(id="gpt-5.6-luna"))

# ---------------------------------------------------------------------------
# Create the Agent
# ---------------------------------------------------------------------------
agent = Agent(
    model=OpenAIResponses(id="gpt-5.6-luna"),
    tools=web.get_tools(),
    instructions=web.instructions() + "\nAlways cite URLs inline.",
    markdown=True,
)


# ---------------------------------------------------------------------------
# Run the Agent
# ---------------------------------------------------------------------------
async def main() -> None:
    print(web.status())
    await agent.aprint_response(
        "What is the latest stable release of CPython? Cite the source."
    )


if __name__ == "__main__":
    asyncio.run(main())
