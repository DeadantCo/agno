"""AnySearchBackend — web research via AnySearch (https://www.anysearch.com/docs).

Exposes four tools:

- `web_search(query, tag, params)` — general or vertical search.
- `web_search_batch(queries)` — one to five independent searches.
- `web_extract(url)` — one URL's clean content.
- `web_sub_domains(domains)` — vertical sub-domains and their required params.

Auth is optional: anonymous traffic runs on AnySearch's daily free quota and
`ANYSEARCH_API_KEY` (or `api_key`) switches to the paid quota.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import httpx

from agno.context.backend import ContextBackend
from agno.context.provider import Status
from agno.tools import tool
from agno.tools.anysearch import DEFAULT_BASE_URL, AnySearchClient, AnySearchError, AnySearchTools

_MAX_EXTRACT_CHARS = 50_000


class AnySearchBackend(ContextBackend):
    """Backend for `WebContextProvider` backed by the AnySearch HTTP API."""

    extractor_id = "anysearch"
    fetch_batch_limit = 1  # the extract endpoint takes one URL per request

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        max_results: int = 5,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.client = AnySearchClient(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            async_transport=async_transport,
        )
        self.api_key: str = self.client.api_key or ""
        self._toolkit = AnySearchTools(client=self.client, max_results=max_results, timeout=int(timeout))

    def status(self) -> Status:
        if self.api_key:
            return Status(ok=True, detail="anysearch.com (api key)")
        return Status(ok=True, detail="anysearch.com (anonymous free quota)")

    async def astatus(self) -> Status:
        return await asyncio.to_thread(self.status)

    # ------------------------------------------------------------------
    # Page fetching (knowledge readers fetch through this)
    # ------------------------------------------------------------------

    def _page_from_extract(self, url: str, data: Dict[str, Any], max_chars: int) -> Any:
        from agno.knowledge.reader.page_fetcher import FetchedPage

        content = data.get("content") or data.get("text") or data.get("markdown") or ""
        if not isinstance(content, str):
            content = str(content)
        if content:
            title = data.get("title")
            return FetchedPage(
                url=url,
                content=content[:max_chars],
                title=title if isinstance(title, str) else None,
                extractor=self.extractor_id,
            )
        return FetchedPage(url=url, error="empty", extractor=self.extractor_id)

    def _page_from_error(self, url: str, e: Exception) -> Any:
        from agno.knowledge.reader.page_fetcher import FetchedPage, RateLimited

        if isinstance(e, AnySearchError) and e.status_code == 429:
            raise RateLimited(str(e), retry_after=e.retry_after) from e
        return FetchedPage(url=url, error=f"{type(e).__name__}: {e}"[:300], extractor=self.extractor_id)

    def fetch_many(self, urls: List[str], *, max_chars: int = _MAX_EXTRACT_CHARS) -> List[Any]:
        pages = []
        for url in urls:
            try:
                data = self.client.post("/v1/extract", {"url": url})
            except Exception as e:
                pages.append(self._page_from_error(url, e))
                continue
            pages.append(self._page_from_extract(url, data, max_chars))
        return pages

    async def afetch_many(self, urls: List[str], *, max_chars: int = _MAX_EXTRACT_CHARS) -> List[Any]:
        pages = []
        for url in urls:
            try:
                data = await self.client.apost("/v1/extract", {"url": url})
            except Exception as e:
                pages.append(self._page_from_error(url, e))
                continue
            pages.append(self._page_from_extract(url, data, max_chars))
        return pages

    def get_tools(self) -> list:
        toolkit = self._toolkit

        @tool(name="web_search")
        async def web_search(
            query: str,
            tag: Optional[str] = None,
            params: Optional[Dict[str, Any]] = None,
            max_results: Optional[int] = None,
        ) -> str:
            """Search the web, or run a vertical search when a tag is given.

            Args:
                query: What you're trying to find.
                tag: Vertical sub-domain tag, for example "finance.quote". Omit for general web search.
                params: Typed params the tag requires, for example {"type": "stock", "symbol": "AAPL"}.
                    Use web_sub_domains to see which params a tag needs.
                max_results: Upper bound on results.

            Returns:
                JSON with the search results, or `{error}`.
            """
            return await toolkit.asearch(query, tag=tag, params=params, max_results=max_results)

        @tool(name="web_search_batch")
        async def web_search_batch(queries: List[Dict[str, Any]]) -> str:
            """Run one to five independent searches in one call.

            Args:
                queries: One to five objects, each with a "query" and optionally "tag", "params"
                    and "max_results". A failing entry does not affect the others.

            Returns:
                JSON `{results: [{query, result | error}, ...]}` in input order.
            """
            return await toolkit.abatch_search(queries)

        @tool(name="web_extract")
        async def web_extract(url: str) -> str:
            """Fetch a URL's clean content as text.

            Args:
                url: The URL to fetch.

            Returns:
                JSON with the page content, or `{error}`.
            """
            return await toolkit.aextract(url)

        @tool(name="web_sub_domains")
        async def web_sub_domains(domains: List[str]) -> str:
            """List the vertical sub-domains, and the params each requires, for one to five capability domains.

            Args:
                domains: One to five capability domains, for example ["finance"].

            Returns:
                JSON `{results: [{domain, sub_domains | error}, ...]}`.
            """
            return await toolkit.aget_sub_domains(domains)

        return [web_search, web_search_batch, web_extract, web_sub_domains]
