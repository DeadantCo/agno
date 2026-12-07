# AnySearch maintenance notes

Files: `tools/anysearch.py` (toolkit and shared httpx client) and `context/web/anysearch.py` (`AnySearchBackend`).
The backend wraps the toolkit's async methods and uses the same `AnySearchClient`, so endpoint changes happen in one place.

## Endpoints

All calls are `POST` with a JSON body against `https://api.anysearch.com` (override with `base_url`).

| Path | Body | Used by |
|---|---|---|
| `/v1/search` | `{query, tag?, params?, max_results?}` | `search`, `batch_search`, `web_search`, `web_search_batch` |
| `/v1/extract` | `{url}` | `extract`, `web_extract`, `fetch_many` / `afetch_many` |
| `/v1/sub_domains` | `{domain}` | `get_sub_domains`, `web_sub_domains` |

`batch_search` and `get_sub_domains` issue one request per entry (at most five), so a failing entry never affects the others.
Async variants run the entries concurrently.

## Auth

Optional. Without a key, requests run on AnySearch's anonymous daily free quota. `ANYSEARCH_API_KEY` or `api_key`
sends `Authorization: Bearer <key>` and uses the paid quota.

## Error policy

- Toolkit and backend tools never raise. HTTP errors, transport errors and bad arguments come back as `{"error": "..."}`.
- `fetch_many` / `afetch_many` report per-page problems on the `FetchedPage` (`error=...`), except HTTP 429, which raises
  `RateLimited` (with `retry_after` from the `Retry-After` header) so the knowledge reader can back off.
- `fetch_batch_limit = 1`: the extract endpoint takes one URL per request.
