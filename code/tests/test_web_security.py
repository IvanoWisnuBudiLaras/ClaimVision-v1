"""URL guard and HTML parser security tests."""

from __future__ import annotations

import pytest

from claimvision.learning import WebSecurityError
from claimvision.learning.web_parser import extract_knowledge, parse_search_results
from claimvision.learning.web_security import UrlGuard


def _resolver(host: str, port: int) -> tuple[str, ...]:
    assert port == 443
    return ("127.0.0.1",) if host == "internal.example" else ("93.184.216.34",)


@pytest.mark.parametrize(
    "url",
    (
        "http://safe.example/a",
        "https://user:password@safe.example/a",
        "https://safe.example:8443/a",
        "https://localhost/a",
        "https://internal.example/a",
        "file:///etc/passwd",
    ),
)
def test_url_guard_rejects_unsafe_destinations(url: str) -> None:
    """Schemes, credentials, ports, local names, and private IPs stay blocked."""
    with pytest.raises(WebSecurityError):
        UrlGuard(_resolver).validate(url)


def test_url_guard_normalizes_safe_url_and_removes_fragment() -> None:
    """Canonical public URLs preserve path/query but never retain fragments."""
    result = UrlGuard(_resolver).validate("https://SAFE.example/path?q=1#ignored")
    assert result == "https://safe.example/path?q=1"


def test_search_parser_unwraps_deduplicates_and_filters_results() -> None:
    """Only unique safe DDG result targets become validated records."""
    html = b"""
      <div class="result"><a class="result__a"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fsafe.example%2Fdamage">
       Damage guide</a><span class="result__snippet"> Inspect dents </span></div>
      <div class="result"><a class="result__a"
       href="https://safe.example/damage">Duplicate</a></div>
      <div class="result"><a class="result__a"
       href="https://internal.example/private">Unsafe</a></div>
    """
    records = parse_search_results(html, UrlGuard(_resolver).validate, 5)
    assert len(records) == 1
    assert records[0].title == "Damage guide"
    assert records[0].snippet == "Inspect dents"
    assert records[0].url == "https://safe.example/damage"


def test_page_parser_removes_active_chrome_and_marks_text_untrusted() -> None:
    """Scripts and navigation never enter retained internet knowledge."""
    html = b"""
      <html><head><title>Damage Research</title><script>attack()</script></head>
      <body><nav>Menu</nav><main><h1>Dent evidence</h1>
      <p>Inspect shape and reflection.</p></main><footer>Legal</footer></body></html>
    """
    result = extract_knowledge(html, "https://safe.example/guide", 20)
    assert result.title == "Damage Research"
    assert result.text == "Dent evidence Inspec"
    assert result.truncated is True
    assert result.untrusted is True
    assert len(result.content_sha256) == 64
    assert "attack" not in result.text
