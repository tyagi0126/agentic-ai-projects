"""Research tools for the Researcher agent. Both use free public APIs that need no key.

AutoGen turns these async functions into tools: the type hints and
docstrings become the JSON schema that the LLM sees.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

HEADERS = {"User-Agent": "agentic-ai-projects-research-team/1.0 (educational demo)"}
ATOM = "{http://www.w3.org/2005/Atom}"


async def _http_get(url: str, params: dict | None = None) -> httpx.Response:
    async with httpx.AsyncClient(headers=HEADERS, timeout=20, follow_redirects=True) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp


async def search_wikipedia(query: str, max_results: int = 3) -> str:
    """Search Wikipedia and return the title, URL and summary of the top articles."""
    try:
        resp = await _http_get(
            "https://en.wikipedia.org/w/api.php",
            {"action": "query", "list": "search", "srsearch": query, "srlimit": max_results, "format": "json"},
        )
        titles = [hit["title"] for hit in resp.json().get("query", {}).get("search", [])]
        if not titles:
            return f"No Wikipedia results for {query!r}."
        out = []
        for title in titles:
            summary = (await _http_get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}")).json()
            url = summary.get("content_urls", {}).get("desktop", {}).get("page", "")
            out.append(f"### {title}\nURL: {url}\n{summary.get('extract', '')}")
        return "\n\n".join(out)
    except httpx.HTTPError as exc:
        return f"Wikipedia search failed: {exc}"


async def search_arxiv(query: str, max_results: int = 3) -> str:
    """Search arXiv for recent research papers. Returns title, authors, date, URL and abstract."""
    try:
        resp = await _http_get(
            "https://export.arxiv.org/api/query",
            {"search_query": f"all:{query}", "max_results": max_results, "sortBy": "relevance"},
        )
        root = ET.fromstring(resp.text)
        out = []
        for entry in root.findall(f"{ATOM}entry"):
            title = " ".join(entry.findtext(f"{ATOM}title", "").split())
            authors = ", ".join(a.findtext(f"{ATOM}name", "") for a in entry.findall(f"{ATOM}author")[:3])
            published = entry.findtext(f"{ATOM}published", "")[:10]
            url = entry.findtext(f"{ATOM}id", "")
            abstract = " ".join(entry.findtext(f"{ATOM}summary", "").split())[:800]
            out.append(f"### {title}\nAuthors: {authors} | Published: {published}\nURL: {url}\n{abstract}")
        return "\n\n".join(out) or f"No arXiv results for {query!r}."
    except (httpx.HTTPError, ET.ParseError) as exc:
        return f"arXiv search failed: {exc}"
