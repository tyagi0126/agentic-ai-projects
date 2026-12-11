import httpx
import pytest

from research_agent.store import RunStore
from research_agent.tools import ToolBox, ToolError, assert_public_url, html_to_text, parse_arxiv

ARXIV = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-02T00:00:00Z</published>
    <title>Sulfide Solid
      Electrolytes at Scale</title>
    <summary>  We study   interfacial stability.  </summary>
  </entry>
</feed>"""


@pytest.mark.parametrize("url,addr", [
    ("http://localhost/admin", "127.0.0.1"),
    ("http://metadata.internal/latest", "169.254.169.254"),
    ("https://intranet.corp/", "10.0.0.5"),
    ("http://v6.local/", "::1"),
])
def test_ssrf_guard_blocks_non_public_addresses(url, addr):
    with pytest.raises(ToolError):
        assert_public_url(url, resolver=lambda host: [addr])


def test_ssrf_guard_allows_public_and_rejects_other_schemes():
    assert_public_url("https://example.org/page", resolver=lambda host: ["93.184.215.14"])
    with pytest.raises(ToolError):
        assert_public_url("file:///etc/passwd", resolver=lambda host: ["93.184.215.14"])


def test_fetch_page_never_reaches_a_private_address():
    hits = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: hits.append(r) or httpx.Response(200, text="secret")))
    assert ToolBox(client).fetch_page("http://127.0.0.1:8080/") == ""
    assert hits == []


def test_parse_arxiv_normalises_whitespace():
    [s] = parse_arxiv(ARXIV)
    assert s.title == "Sulfide Solid Electrolytes at Scale (2024-01-02)"
    assert s.url == "http://arxiv.org/abs/2401.00001v1" and s.content == "We study interfacial stability." and s.kind == "arxiv"


def test_html_to_text_strips_boilerplate():
    html = ("<html><nav>Home | About | Contact us today please</nav><script>var x = 'tracking code here';</script>"
            "<p>Solid-state cells replace the liquid electrolyte with a solid one.</p><footer>Copyright notice text here</footer></html>")
    assert html_to_text(html) == "Solid-state cells replace the liquid electrolyte with a solid one."


def test_wikipedia_search_uses_descriptive_user_agent():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ua"] = request.headers["user-agent"]
        return httpx.Response(200, json={"query": {"pages": {
            "2": {"index": 2, "title": "B", "fullurl": "https://en.wikipedia.org/wiki/B", "extract": "bee"},
            "1": {"index": 1, "title": "A", "fullurl": "https://en.wikipedia.org/wiki/A", "extract": "ay"}}}})

    from research_agent.tools import USER_AGENT
    box = ToolBox(httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": USER_AGENT}))
    assert [s.title for s in box.search("wikipedia", "solid state battery")] == ["A", "B"]
    assert "AutonomousResearchAgent" in seen["ua"]
    with pytest.raises(ToolError):
        box.search("bing", "x")


def test_inbox_delivers_each_message_once(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    store.send("r1", "focus on Europe")
    store.send("r2", "other run")
    assert [m["text"] for m in store.receive("r1")] == ["focus on Europe"]
    assert store.receive("r1") == []
