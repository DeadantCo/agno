import httpx

from agno.tools.anysearch import AnySearchTools


def test_anysearch_tools_registers_sync_and_async_tools():
    tools = AnySearchTools(api_key="test_key")
    names = {"search", "batch_search", "extract", "get_sub_domains"}
    assert names <= set(tools.functions)
    assert names <= set(tools.async_functions)


def test_anysearch_backend_exported_from_context_web():
    from agno.context.web import AnySearchBackend

    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert AnySearchBackend is not None and transport is not None


# ---------------------------------------------------------------------------
# Behaviour tests (httpx.MockTransport, no network)
# ---------------------------------------------------------------------------
import asyncio  # noqa: E402
import json  # noqa: E402

import pytest  # noqa: E402

from agno.context.web import AnySearchBackend  # noqa: E402
from agno.knowledge.reader.page_fetcher import RateLimited  # noqa: E402
from agno.tools.anysearch import AnySearchClient  # noqa: E402


def _handler(seen):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.path, body, request.headers.get("authorization")))
        if request.url.path == "/v1/search":
            if body["query"] == "boom":
                return httpx.Response(500, text="server exploded")
            return httpx.Response(200, json={"results": [{"title": body["query"]}]})
        if request.url.path == "/v1/extract":
            if body["url"] == "https://limited.example":
                return httpx.Response(429, headers={"retry-after": "7"}, text="slow down")
            if body["url"] == "https://empty.example":
                return httpx.Response(200, json={"content": ""})
            return httpx.Response(200, json={"url": body["url"], "title": "T", "content": "page body"})
        if request.url.path == "/v1/sub_domains":
            return httpx.Response(200, json={"sub_domains": [{"tag": f"{body['domain']}.quote"}]})
        return httpx.Response(404, text="nope")

    return handler


def _tools(seen, api_key=None):
    client = AnySearchClient(
        api_key=api_key,
        transport=httpx.MockTransport(_handler(seen)),
        async_transport=httpx.MockTransport(_handler(seen)),
    )
    return AnySearchTools(client=client)


def test_search_sends_tag_and_params_and_is_keyless_by_default(monkeypatch):
    monkeypatch.delenv("ANYSEARCH_API_KEY", raising=False)
    seen = []
    out = json.loads(
        _tools(seen).search("AAPL", tag="finance.quote", params={"type": "stock", "symbol": "AAPL"}, max_results=3)
    )
    assert out["results"][0]["title"] == "AAPL"
    path, body, auth = seen[0]
    assert path == "/v1/search"
    assert body == {
        "query": "AAPL",
        "tag": "finance.quote",
        "params": {"type": "stock", "symbol": "AAPL"},
        "max_results": 3,
    }
    assert auth is None


def test_api_key_is_sent_as_bearer(monkeypatch):
    monkeypatch.delenv("ANYSEARCH_API_KEY", raising=False)
    seen = []
    _tools(seen, api_key="secret").search("q")
    assert seen[0][2] == "Bearer secret"


def test_http_error_is_returned_not_raised():
    out = json.loads(_tools([]).search("boom"))
    assert "HTTP 500" in out["error"]


def test_batch_search_isolates_failures():
    out = json.loads(_tools([]).batch_search([{"query": "ok"}, {"query": "boom"}, {"nope": 1}]))
    results = out["results"]
    assert "result" in results[0]
    assert "error" in results[1]
    assert "error" in results[2]


def test_batch_search_rejects_bad_sizes():
    assert "error" in json.loads(_tools([]).batch_search([]))
    assert "error" in json.loads(_tools([]).batch_search([{"query": "q"}] * 6))


def test_extract_and_sub_domains():
    seen = []
    tools = _tools(seen)
    assert json.loads(tools.extract("https://a.example"))["content"] == "page body"
    out = json.loads(tools.get_sub_domains(["finance", "weather"]))
    assert [r["domain"] for r in out["results"]] == ["finance", "weather"]
    assert "error" in json.loads(tools.get_sub_domains([]))


def test_async_tools_match_sync_results():
    async def run():
        tools = _tools([])
        assert json.loads(await tools.asearch("q"))["results"][0]["title"] == "q"
        batch = json.loads(await tools.abatch_search([{"query": "ok"}, {"query": "boom"}]))
        assert "result" in batch["results"][0] and "error" in batch["results"][1]
        assert json.loads(await tools.aextract("https://a.example"))["title"] == "T"
        subs = json.loads(await tools.aget_sub_domains(["finance"]))
        assert subs["results"][0]["domain"] == "finance"

    asyncio.run(run())


def test_tool_flags_limit_registration():
    tools = AnySearchTools(enable_batch_search=False, enable_extract=False, enable_get_sub_domains=False)
    assert set(tools.functions) == {"search"}
    assert set(tools.async_functions) == {"search"}
    assert set(AnySearchTools(all=True).functions) == {"search", "batch_search", "extract", "get_sub_domains"}


def _backend():
    seen = []
    return AnySearchBackend(
        transport=httpx.MockTransport(_handler(seen)), async_transport=httpx.MockTransport(_handler(seen))
    )


def test_backend_contract_and_status(monkeypatch):
    monkeypatch.delenv("ANYSEARCH_API_KEY", raising=False)
    backend = _backend()
    assert backend.extractor_id == "anysearch"
    assert backend.fetch_batch_limit == 1
    assert backend.status().ok
    assert {t.name for t in backend.get_tools()} == {
        "web_search",
        "web_search_batch",
        "web_extract",
        "web_sub_domains",
    }


def test_backend_fetch_many_sync_and_async():
    backend = _backend()
    page = backend.fetch_many(["https://a.example"])[0]
    assert page.ok and page.content == "page body" and page.title == "T" and page.extractor == "anysearch"
    assert backend.fetch_many(["https://empty.example"])[0].error == "empty"
    apage = asyncio.run(backend.afetch_many(["https://a.example"]))[0]
    assert apage.ok and apage.content == "page body"


def test_backend_fetch_many_rate_limited():
    backend = _backend()
    with pytest.raises(RateLimited) as exc:
        backend.fetch_many(["https://limited.example"])
    assert exc.value.retry_after == 7.0
    with pytest.raises(RateLimited):
        asyncio.run(backend.afetch_many(["https://limited.example"]))
