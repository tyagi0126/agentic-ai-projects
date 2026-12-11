"""Research tools: web search, Wikipedia, arXiv and page fetching.

* Every tool returns ``Source`` objects and never raises to the agent. Failures become events, and the run carries on with
  the sources that did work.
* ``fetch_page`` has an **SSRF guard**: only http(s) URLs to public IP addresses. An LLM-chosen URL must never reach
  ``localhost``, the cloud metadata endpoint or your private network.
* Web search uses Tavily when ``TAVILY_API_KEY`` is set, otherwise DuckDuckGo (``ddgs``). No key is required.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlparse

import httpx

USER_AGENT = "AutonomousResearchAgent/1.0 (portfolio demo; contact via repository)"
TIMEOUT = httpx.Timeout(15.0)


@dataclass
class Source:
    title: str
    url: str
    snippet: str
    kind: str  # web | wikipedia | arxiv
    content: str = ""  # full text, when fetched


class ToolError(RuntimeError):
    pass


# ---------------------------------------------------------------------------- SSRF guard
def assert_public_url(url: str, resolver: Callable[[str], list[str]] | None = None) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError(f"Refusing non-http(s) URL: {url!r}")
    resolve = resolver or (lambda host: [ai[4][0] for ai in socket.getaddrinfo(host, None)])
    try:
        addresses = resolve(parsed.hostname)
    except OSError as e:
        raise ToolError(f"Cannot resolve {parsed.hostname}") from e
    for addr in addresses:
        ip = ipaddress.ip_address(addr)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise ToolError(f"Refusing URL that resolves to a non-public address ({addr})")


def html_to_text(html: str, limit: int = 4000) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n"))
    text = "\n".join(line.strip() for line in text.splitlines() if len(line.strip()) > 30)
    return text[:limit]


# ---------------------------------------------------------------------------- toolbox
class ToolBox:
    """The agent's tools. Tests inject a fake with the same interface."""

    def __init__(self, client: Optional[httpx.Client] = None, fetch_top: int = 2):
        self.client = client or httpx.Client(timeout=TIMEOUT, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        self.fetch_top = fetch_top

    def search(self, source: str, query: str, k: int = 4) -> list[Source]:
        fn = {"web": self.web_search, "wikipedia": self.wikipedia, "arxiv": self.arxiv}.get(source)
        if fn is None:
            raise ToolError(f"Unknown source {source!r}")
        return fn(query, k)

    # ----- web
    def web_search(self, query: str, k: int = 4) -> list[Source]:
        if os.getenv("TAVILY_API_KEY"):
            r = self.client.post("https://api.tavily.com/search", json={"query": query, "max_results": k},
                                 headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"})
            r.raise_for_status()
            results = [Source(x.get("title", ""), x["url"], x.get("content", "")[:500], "web") for x in r.json().get("results", [])]
        else:
            try:
                from ddgs import DDGS

                raw = DDGS().text(query, max_results=k)
            except Exception as e:  # ddgs raises when the engine returns nothing or blocks the client
                raise ToolError(f"web search failed: {e}") from e
            results = [Source(x.get("title", ""), x["href"], x.get("body", "")[:500], "web") for x in raw if x.get("href")]
        for s in results[: self.fetch_top]:  # read the top pages, because snippets are too thin to extract facts from
            s.content = self.fetch_page(s.url)
        return results

    def fetch_page(self, url: str) -> str:
        try:
            assert_public_url(url)
            r = self.client.get(url)
            r.raise_for_status()
            if "html" not in r.headers.get("content-type", "html"):
                return ""
            return html_to_text(r.text)
        except (ToolError, httpx.HTTPError):
            return ""

    # ----- wikipedia
    def wikipedia(self, query: str, k: int = 3) -> list[Source]:
        r = self.client.get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": k, "prop": "extracts|info",
            "exintro": 1, "explaintext": 1, "inprop": "url", "format": "json"})
        r.raise_for_status()
        pages = sorted((r.json().get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
        return [Source(p["title"], p["fullurl"], p.get("extract", "")[:500], "wikipedia", p.get("extract", "")[:4000]) for p in pages]

    # ----- arxiv
    def arxiv(self, query: str, k: int = 4) -> list[Source]:
        r = self.client.get("https://export.arxiv.org/api/query", params={
            "search_query": f"all:{query}", "max_results": k, "sortBy": "relevance"})
        r.raise_for_status()
        return parse_arxiv(r.text)


def parse_arxiv(xml_text: str) -> list[Source]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(xml_text).findall("a:entry", ns):
        title = " ".join((e.findtext("a:title", "", ns) or "").split())
        summary = " ".join((e.findtext("a:summary", "", ns) or "").split())
        published = (e.findtext("a:published", "", ns) or "")[:10]
        url = e.findtext("a:id", "", ns) or ""
        out.append(Source(f"{title} ({published})", url, summary[:500], "arxiv", summary))
    return out
