"""Web search with Tavily."""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from urllib.parse import urlsplit

import requests
from tavily import TavilyClient
from tavily import errors as tavily_errors

logger = logging.getLogger(__name__)

RESULTS_PER_QUERY = 5
MAX_SOURCES = 10
MAX_QUERY_CHARS = 380
MAX_PAGE_CHARS = 3000  # page text kept per source, on top of Tavily's excerpt
SEARCH_TIMEOUT_SECONDS = 30
SEARCH_ATTEMPTS = 3
MAX_RETRY_WAIT_SECONDS = 20


class ResearchError(Exception):
    """A failure whose message is safe to show to the user."""


def search_web(queries: list[str]) -> tuple[list[list[dict]], list[str]]:
    """Run every query. Returns one result list per query, plus the queries that failed.

    Raises ResearchError only when no query succeeded.
    """
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY") or None)

    def run(query: str) -> list[dict] | ResearchError:
        try:
            return _search_once_with_retries(client, query)
        except ResearchError as error:
            logger.warning("Search failed: %s", error)
            return error

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(run, queries))

    succeeded = [outcome for outcome in outcomes if isinstance(outcome, list)]
    if not succeeded:
        raise next(outcome for outcome in outcomes if isinstance(outcome, ResearchError))
    failed = [q for q, outcome in zip(queries, outcomes) if isinstance(outcome, ResearchError)]
    return succeeded, failed


def collect_sources(results_per_query: list[list[dict]]) -> list[dict]:
    """Merge results into one numbered list without duplicate pages.

    Takes the best result of each query first, then the second best, and so on,
    so that one broad query cannot crowd out the others.
    """
    sources: list[dict] = []
    seen: set[str] = set()
    for rank in zip_longest(*results_per_query):
        for result in rank:
            if result is None or len(sources) == MAX_SOURCES:
                continue
            url = (result.get("url") or "").strip()
            excerpt = (result.get("content") or "").strip()
            page = (result.get("raw_content") or "").strip()[:MAX_PAGE_CHARS]
            parts = urlsplit(url)
            page_key = f"{parts.netloc.lower()}{parts.path.rstrip('/')}?{parts.query}"
            if parts.scheme not in ("http", "https") or page_key in seen or not (excerpt or page):
                continue
            seen.add(page_key)
            sources.append(
                {
                    "id": len(sources) + 1,
                    "title": " ".join((result.get("title") or parts.netloc).split()),
                    "url": url,
                    "domain": parts.netloc.lower().removeprefix("www."),
                    "text": f"{excerpt}\n\n{page}".strip(),
                }
            )
    return sources


def _search_once_with_retries(client: TavilyClient, query: str) -> list[dict]:
    for attempt in range(1, SEARCH_ATTEMPTS + 1):
        try:
            response = client.search(
                query[:MAX_QUERY_CHARS],
                search_depth="basic",
                max_results=RESULTS_PER_QUERY,
                include_raw_content="markdown",
                timeout=SEARCH_TIMEOUT_SECONDS,
            )
            return response.get("results", [])
        except tavily_errors.InvalidAPIKeyError as error:
            raise ResearchError("Tavily rejected the API key. Check TAVILY_API_KEY.") from error
        except tavily_errors.ForbiddenError as error:
            raise ResearchError(
                "Tavily refused the search, usually because the plan's credits are used up. "
                "Check your usage at app.tavily.com."
            ) from error
        except tavily_errors.BadRequestError as error:
            raise ResearchError("Tavily could not process the search query.") from error
        except (
            tavily_errors.UsageLimitExceededError,
            tavily_errors.TimeoutError,
            requests.RequestException,
        ) as error:
            wait = getattr(error, "retry_after_seconds", None) or 2**attempt
            if attempt < SEARCH_ATTEMPTS and wait <= MAX_RETRY_WAIT_SECONDS:
                time.sleep(wait)
                continue
            if isinstance(error, tavily_errors.UsageLimitExceededError):
                hint = "" if os.getenv("TAVILY_API_KEY") else " Adding a free TAVILY_API_KEY raises the limit."
                raise ResearchError(f"The Tavily search limit was reached. Try again later.{hint}") from error
            raise ResearchError("The web search service could not be reached. Try again shortly.") from error
    raise AssertionError("unreachable")
