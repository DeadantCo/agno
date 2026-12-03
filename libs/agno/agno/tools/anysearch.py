import asyncio
import json
from os import getenv
from typing import Any, Dict, List, Optional

import httpx

from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error

DEFAULT_BASE_URL = "https://api.anysearch.com"
MAX_BATCH_SIZE = 5
MAX_SUB_DOMAIN_REQUESTS = 5


class AnySearchError(Exception):
    """An AnySearch request failed. `status_code` and `retry_after` are set when the server sent them."""

    def __init__(self, message: str, status_code: Optional[int] = None, retry_after: Optional[float] = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class AnySearchClient:
    """Minimal httpx client for the AnySearch HTTP API.

    Auth is optional: without an API key requests run on the anonymous daily free quota.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.api_key: Optional[str] = api_key or getenv("ANYSEARCH_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport
        self._async_transport = async_transport

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "agno"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _parse(response: httpx.Response) -> Dict[str, Any]:
        if response.status_code >= 400:
            retry_after: Optional[float] = None
            try:
                retry_after = float(response.headers.get("retry-after"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                retry_after = None
            detail = response.text[:300]
            raise AnySearchError(
                f"AnySearch returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
                retry_after=retry_after,
            )
        try:
            data = response.json()
        except ValueError as e:
            raise AnySearchError(f"AnySearch returned a non-JSON response: {response.text[:200]}") from e
        return data if isinstance(data, dict) else {"results": data}

    def post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.post(f"{self.base_url}{path}", headers=self._headers(), json=payload)
        except httpx.HTTPError as e:
            raise AnySearchError(f"AnySearch request failed: {type(e).__name__}: {e}") from e
        return self._parse(response)

    async def apost(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._async_transport) as client:
                response = await client.post(f"{self.base_url}{path}", headers=self._headers(), json=payload)
        except httpx.HTTPError as e:
            raise AnySearchError(f"AnySearch request failed: {type(e).__name__}: {e}") from e
        return self._parse(response)


def search_payload(
    query: str,
    tag: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    max_results: Optional[int] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"query": query}
    if tag:
        payload["tag"] = tag
    if params:
        payload["params"] = params
    if max_results:
        payload["max_results"] = max_results
    return payload


def _error_json(e: Exception) -> str:
    return json.dumps({"error": f"{type(e).__name__}: {e}"})


class AnySearchTools(Toolkit):
    """
    AnySearchTools is a toolkit for web search, page extraction and vertical search with AnySearch.

    Vertical search selects a capability with a `tag` (for example `finance.quote`) and passes the
    typed `params` that tag requires (for example `{"type": "stock", "symbol": "AAPL"}`). Use
    `get_sub_domains` to list the available tags and their required params.

    API reference: https://www.anysearch.com/docs

    Args:
        api_key (Optional[str]): AnySearch API key. If not provided, uses the ANYSEARCH_API_KEY env var.
            The key is optional: anonymous requests run on the daily free quota and a key switches to the paid quota.
        base_url (str): AnySearch API base URL.
        max_results (int): Default number of results per search. Default is 5.
        timeout (int): Request timeout in seconds. Default is 30.
        enable_search (bool): Enable the `search` tool. Default is True.
        enable_batch_search (bool): Enable the `batch_search` tool. Default is True.
        enable_extract (bool): Enable the `extract` tool. Default is True.
        enable_get_sub_domains (bool): Enable the `get_sub_domains` tool. Default is True.
        all (bool): If True, enable every tool regardless of the individual flags.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        max_results: int = 5,
        timeout: int = 30,
        enable_search: bool = True,
        enable_batch_search: bool = True,
        enable_extract: bool = True,
        enable_get_sub_domains: bool = True,
        all: bool = False,
        client: Optional[AnySearchClient] = None,
        **kwargs,
    ):
        self.max_results = max_results
        self.timeout = timeout
        self.client = client or AnySearchClient(api_key=api_key, base_url=base_url, timeout=timeout)
        self.api_key = self.client.api_key

        tools: List[Any] = []
        async_tools: List[Any] = []
        if all or enable_search:
            tools.append(self.search)
            async_tools.append((self.asearch, "search"))
        if all or enable_batch_search:
            tools.append(self.batch_search)
            async_tools.append((self.abatch_search, "batch_search"))
        if all or enable_extract:
            tools.append(self.extract)
            async_tools.append((self.aextract, "extract"))
        if all or enable_get_sub_domains:
            tools.append(self.get_sub_domains)
            async_tools.append((self.aget_sub_domains, "get_sub_domains"))

        super().__init__(name="anysearch_tools", tools=tools, async_tools=async_tools, **kwargs)

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        tag: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        max_results: Optional[int] = None,
    ) -> str:
        """Search the web, or run a vertical search when a tag is given.

        Args:
            query (str): The search query.
            tag (Optional[str]): Vertical sub-domain tag, for example "finance.quote". Omit for general web search.
            params (Optional[Dict[str, Any]]): Typed params the tag requires, for example {"type": "stock", "symbol": "AAPL"}.
                Use get_sub_domains to see which params a tag needs.
            max_results (Optional[int]): Maximum number of results. Defaults to the toolkit setting.

        Returns:
            str: JSON with the search results, or {"error": ...}.
        """
        try:
            payload = search_payload(query, tag, params, max_results or self.max_results)
            log_debug(f"AnySearch search query={query} tag={tag}")
            return json.dumps(self.client.post("/v1/search", payload))
        except Exception as e:
            log_error(f"AnySearch search failed: {e}")
            return _error_json(e)

    async def asearch(
        self,
        query: str,
        tag: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        max_results: Optional[int] = None,
    ) -> str:
        """Search the web, or run a vertical search when a tag is given.

        Args:
            query (str): The search query.
            tag (Optional[str]): Vertical sub-domain tag, for example "finance.quote". Omit for general web search.
            params (Optional[Dict[str, Any]]): Typed params the tag requires, for example {"type": "stock", "symbol": "AAPL"}.
                Use get_sub_domains to see which params a tag needs.
            max_results (Optional[int]): Maximum number of results. Defaults to the toolkit setting.

        Returns:
            str: JSON with the search results, or {"error": ...}.
        """
        try:
            payload = search_payload(query, tag, params, max_results or self.max_results)
            log_debug(f"AnySearch search query={query} tag={tag}")
            return json.dumps(await self.client.apost("/v1/search", payload))
        except Exception as e:
            log_error(f"AnySearch search failed: {e}")
            return _error_json(e)

    # ------------------------------------------------------------------
    # batch_search
    # ------------------------------------------------------------------

    def _batch_entries(self, queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not isinstance(queries, list) or not 1 <= len(queries) <= MAX_BATCH_SIZE:
            raise ValueError(f"queries must hold between 1 and {MAX_BATCH_SIZE} entries")
        return queries

    def _entry_payload(self, entry: Any) -> Dict[str, Any]:
        if not isinstance(entry, dict) or not entry.get("query"):
            raise ValueError("each entry needs a 'query'")
        return search_payload(
            str(entry["query"]),
            entry.get("tag"),
            entry.get("params"),
            entry.get("max_results") or self.max_results,
        )

    def batch_search(self, queries: List[Dict[str, Any]]) -> str:
        """Run one to five independent searches in one call. A failing entry does not affect the others.

        Args:
            queries (List[Dict[str, Any]]): One to five entries. Each entry is an object with a "query"
                and optionally "tag", "params" and "max_results", as for the search tool.

        Returns:
            str: JSON {"results": [...]} with one item per entry in input order, each holding
                the query and either its "result" or its "error".
        """
        try:
            entries = self._batch_entries(queries)
        except Exception as e:
            return _error_json(e)
        items: List[Dict[str, Any]] = []
        for entry in entries:
            query = entry.get("query") if isinstance(entry, dict) else None
            try:
                items.append({"query": query, "result": self.client.post("/v1/search", self._entry_payload(entry))})
            except Exception as e:
                log_error(f"AnySearch batch entry failed: {e}")
                items.append({"query": query, "error": f"{type(e).__name__}: {e}"})
        return json.dumps({"results": items})

    async def abatch_search(self, queries: List[Dict[str, Any]]) -> str:
        """Run one to five independent searches in one call. A failing entry does not affect the others.

        Args:
            queries (List[Dict[str, Any]]): One to five entries. Each entry is an object with a "query"
                and optionally "tag", "params" and "max_results", as for the search tool.

        Returns:
            str: JSON {"results": [...]} with one item per entry in input order, each holding
                the query and either its "result" or its "error".
        """
        try:
            entries = self._batch_entries(queries)
        except Exception as e:
            return _error_json(e)

        async def run_one(entry: Any) -> Dict[str, Any]:
            query = entry.get("query") if isinstance(entry, dict) else None
            try:
                return {"query": query, "result": await self.client.apost("/v1/search", self._entry_payload(entry))}
            except Exception as e:
                log_error(f"AnySearch batch entry failed: {e}")
                return {"query": query, "error": f"{type(e).__name__}: {e}"}

        items = await asyncio.gather(*(run_one(entry) for entry in entries))
        return json.dumps({"results": list(items)})

    # ------------------------------------------------------------------
    # extract
    # ------------------------------------------------------------------

    def extract(self, url: str) -> str:
        """Fetch one URL and return its clean content.

        Args:
            url (str): The URL to extract.

        Returns:
            str: JSON with the page content, or {"error": ...}.
        """
        try:
            return json.dumps(self.client.post("/v1/extract", {"url": url}))
        except Exception as e:
            log_error(f"AnySearch extract failed for {url}: {e}")
            return _error_json(e)

    async def aextract(self, url: str) -> str:
        """Fetch one URL and return its clean content.

        Args:
            url (str): The URL to extract.

        Returns:
            str: JSON with the page content, or {"error": ...}.
        """
        try:
            return json.dumps(await self.client.apost("/v1/extract", {"url": url}))
        except Exception as e:
            log_error(f"AnySearch extract failed for {url}: {e}")
            return _error_json(e)

    # ------------------------------------------------------------------
    # get_sub_domains
    # ------------------------------------------------------------------

    @staticmethod
    def _domains(domains: List[str]) -> List[str]:
        if not isinstance(domains, list) or not 1 <= len(domains) <= MAX_SUB_DOMAIN_REQUESTS:
            raise ValueError(f"domains must hold between 1 and {MAX_SUB_DOMAIN_REQUESTS} entries")
        return domains

    def get_sub_domains(self, domains: List[str]) -> str:
        """List the vertical sub-domains, and the params each requires, for one to five capability domains.

        Args:
            domains (List[str]): One to five capability domains, for example ["finance"].

        Returns:
            str: JSON {"results": [...]} with one item per domain holding its "sub_domains" or an "error".
        """
        try:
            names = self._domains(domains)
        except Exception as e:
            return _error_json(e)
        items: List[Dict[str, Any]] = []
        for name in names:
            try:
                items.append({"domain": name, "sub_domains": self.client.post("/v1/sub_domains", {"domain": name})})
            except Exception as e:
                log_error(f"AnySearch get_sub_domains failed for {name}: {e}")
                items.append({"domain": name, "error": f"{type(e).__name__}: {e}"})
        return json.dumps({"results": items})

    async def aget_sub_domains(self, domains: List[str]) -> str:
        """List the vertical sub-domains, and the params each requires, for one to five capability domains.

        Args:
            domains (List[str]): One to five capability domains, for example ["finance"].

        Returns:
            str: JSON {"results": [...]} with one item per domain holding its "sub_domains" or an "error".
        """
        try:
            names = self._domains(domains)
        except Exception as e:
            return _error_json(e)

        async def run_one(name: str) -> Dict[str, Any]:
            try:
                return {"domain": name, "sub_domains": await self.client.apost("/v1/sub_domains", {"domain": name})}
            except Exception as e:
                log_error(f"AnySearch get_sub_domains failed for {name}: {e}")
                return {"domain": name, "error": f"{type(e).__name__}: {e}"}

        items = await asyncio.gather(*(run_one(name) for name in names))
        return json.dumps({"results": list(items)})
