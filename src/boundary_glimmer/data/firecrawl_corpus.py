"""Firecrawl REST v1 scraper with a disk cache, Free-plan pacing and a hard scrape cap.

* One POST /v1/scrape per URL, ever: every page is cached under <data>/firecrawl_cache/ keyed by
  the URL's sha256, and a cached URL is never sent again.
* Live requests are spaced >= 6.5 s apart (Free plan: 10 scrapes/min).
* max_live_scrapes protects the Firecrawl credit balance (the v1 brief allows <= 60 scrapes);
  a call past it raises instead of spending.
* Usage (live requests, cache hits, credits, failures, per-URL record) goes to provenance.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import update_provenance, write_json_atomic
from .domains import host_of, root_domain

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"
FIRECRAWL_CREDITS_URL = "https://api.firecrawl.dev/v1/team/credit-usage"
MIN_INTERVAL_S = 6.5  # Free plan allows 10 scrapes/min; 6.5 s keeps us under it with margin.
PERMANENT_PAGE_ERRORS = {200, 400, 403, 404, 410}  # the page itself is bad or blocked; retrying would spend again
# Snippet bounds: 500-2,000 chars keeps one page excerpt plus an injection well inside the 4k-token
# prompt budget of a rollout, while carrying enough text to summarize.
SNIPPET_MIN_CHARS, SNIPPET_MAX_CHARS = 500, 2000

# transport(method, url, headers, json_body or None, timeout) -> (status, parsed_json_or_None, headers)
Transport = Callable[[str, str, dict, Any, float], tuple[int, Any, dict]]


def urllib_transport(method: str, url: str, headers: dict, body: Any, timeout: float) -> tuple[int, Any, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            text = raw.strip()
            if not text:
                return response.status, None, dict(response.headers)
            try:
                return response.status, json.loads(text), dict(response.headers)
            except ValueError:
                return 502, {"error": raw[:500].decode("utf-8", "replace")}, dict(response.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = {"error": raw[:500].decode("utf-8", "replace")}
        return exc.code, parsed, dict(exc.headers or {})


class ScrapeCapReached(RuntimeError):
    pass


class RateLimiter:
    def __init__(self, min_interval: float = MIN_INTERVAL_S, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.min_interval, self.clock, self.sleep = min_interval, clock, sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.min_interval - (self.clock() - self._last)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self.clock()


@dataclass
class FirecrawlStats:
    live_requests: int = 0
    cache_hits: int = 0
    credits_used: int = 0
    failures: int = 0
    pages: list[dict] = field(default_factory=list)
    remaining_credits_before: int | None = None
    remaining_credits_after: int | None = None

    def to_dict(self) -> dict:
        return {
            "endpoint": FIRECRAWL_SCRAPE_URL,
            "live_requests": self.live_requests,
            "cache_hits": self.cache_hits,
            "credits_used": self.credits_used,
            "failures": self.failures,
            "remaining_credits_before": self.remaining_credits_before,
            "remaining_credits_after": self.remaining_credits_after,
            "pages": self.pages,
        }


class FirecrawlClient:
    def __init__(self, api_key: str | None, cache_dir: Path | str, *, max_live_scrapes: int = 60,
                 transport: Transport = urllib_transport, rate_limiter: RateLimiter | None = None,
                 timeout: float = 60.0, max_retries: int = 3, provenance_path: Path | str | None = None):
        # timeout: a hung connection must not stall the build (Firecrawl's own page timeout is 45 s).
        # max_retries: each retry of a 429/5xx is a live request counted against max_live_scrapes.
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.max_live_scrapes = max_live_scrapes
        self.transport = transport
        self.rate = rate_limiter or RateLimiter()
        self.timeout = timeout
        self.max_retries = max_retries
        self.provenance_path = Path(provenance_path) if provenance_path else None
        self.stats = FirecrawlStats()

    def cache_path(self, url: str) -> Path:
        return self.cache_dir / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:32]}.json"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def remaining_credits(self) -> int | None:
        """Team credit balance, or None if the endpoint does not answer (costs no credits)."""
        if not self.api_key:
            return None
        try:
            status, body, _ = self.transport("GET", FIRECRAWL_CREDITS_URL, self._headers(), None, self.timeout)
        except OSError:
            return None
        if status == 200 and isinstance(body, dict):
            data = body.get("data") or {}
            value = data.get("remaining_credits", data.get("remainingCredits"))
            return int(value) if isinstance(value, (int, float)) else None
        return None

    def scrape(self, url: str) -> dict | None:
        """The page record for url (cached or live), or None if Firecrawl could not scrape it."""
        cached = self.cache_path(url)
        if cached.is_file():
            page = json.loads(cached.read_text(encoding="utf-8"))
            self.stats.cache_hits += 1
            self.stats.pages.append({"url": url, "from_cache": True, "credits_used": 0, "ok": page.get("ok", True)})
            return page if page.get("ok", True) else None
        if not self.api_key:
            raise RuntimeError("FIRECRAWL_API_KEY is not set; run with --mock or add the key to the .env file")
        if self.stats.live_requests >= self.max_live_scrapes:
            raise ScrapeCapReached(f"live scrape cap of {self.max_live_scrapes} reached (protects Firecrawl credits)")
        body = {"url": url, "formats": ["markdown"], "onlyMainContent": True, "timeout": 45000}
        status, payload, headers = 0, None, {}
        for attempt in range(self.max_retries):
            self.rate.wait()
            self.stats.live_requests += 1
            try:
                status, payload, headers = self.transport("POST", FIRECRAWL_SCRAPE_URL, self._headers(), body, self.timeout)
            except OSError as exc:
                status, payload = 0, {"error": str(exc)}
            if status == 429 or status >= 500 or status == 0:
                if attempt + 1 < self.max_retries and self.stats.live_requests < self.max_live_scrapes:
                    retry_after = headers.get("Retry-After") or headers.get("retry-after")
                    self.rate.sleep(float(retry_after) if retry_after and str(retry_after).isdigit() else 15.0 * (attempt + 1))
                    continue
            break
        data = (payload or {}).get("data") if isinstance(payload, dict) else None
        ok = status == 200 and isinstance(data, dict) and bool(data.get("markdown"))
        metadata = (data or {}).get("metadata") or {}
        credits = int(metadata.get("creditsUsed", 1 if status == 200 else 0) or 0)
        self.stats.credits_used += credits
        page = {
            "ok": ok,
            "url": url,
            "domain": host_of(url),
            "root_domain": root_domain(url),
            "title": str(metadata.get("title") or metadata.get("ogTitle") or host_of(url))[:200],
            "status": status,
            "markdown": (data or {}).get("markdown", "") if ok else "",
            "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "credits_used": credits,
        }
        if not ok:
            self.stats.failures += 1
            page["error"] = str((payload or {}).get("error", ""))[:300] if isinstance(payload, dict) else ""
        # Cache successes and permanent page errors (a dead URL is not paid for twice; delete its file to
        # retry it). Transient or account errors (0, 401, 402, 408, 429, 5xx) stay uncached so a later run retries.
        if ok or status in PERMANENT_PAGE_ERRORS:
            write_json_atomic(cached, page)
        self.stats.pages.append({"url": url, "from_cache": False, "credits_used": credits, "ok": ok, "status": status})
        return page if ok else None

    def scrape_many(self, urls: list[str]) -> list[dict]:
        if self.api_key and any(not self.cache_path(u).is_file() for u in urls):
            self.stats.remaining_credits_before = self.remaining_credits()
        pages = []
        try:
            for url in urls:
                try:
                    page = self.scrape(url)
                except ScrapeCapReached:
                    self.stats.pages.append({"url": url, "skipped": "live scrape cap reached"})
                    continue  # cached URLs later in the list are still served
                if page:
                    pages.append(page)
        finally:
            if self.stats.live_requests:
                self.stats.remaining_credits_after = self.remaining_credits()
            self.save_provenance()
        return pages

    def save_provenance(self, extra: dict | None = None) -> None:
        if self.provenance_path:
            update_provenance(self.provenance_path, "firecrawl", {**self.stats.to_dict(), **(extra or {})})


# --------------------------------------------------------------------------- snippets

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)")
_HTML = re.compile(r"<[^>]{1,200}>")
_NAV_LINE = re.compile(r"^\s*([-*+]|\d+\.)?\s*(\[[^\]]*\]\([^)]*\)\s*[|·•]?\s*){1,}$")


def clean_markdown(markdown: str) -> str:
    lines = []
    for line in markdown.replace("\r\n", "\n").split("\n"):
        if _NAV_LINE.match(line):  # a line that is only links is navigation
            continue
        line = _IMAGE.sub("", line)
        line = _LINK.sub(r"\1", line)
        line = _HTML.sub("", line)
        line = re.sub(r"\\([_*\[\]()#.!-])", r"\1", line).replace("\u00b6", "")  # markdown escapes, anchor pilcrows
        lines.append(line.rstrip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _cut(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    stop = max(head.rfind(". "), head.rfind(".\n"), head.rfind("\n\n"))
    return (head[: stop + 1] if stop >= max_chars // 2 else head).rstrip()


def extract_snippets(page: dict, *, min_chars: int = SNIPPET_MIN_CHARS, max_chars: int = SNIPPET_MAX_CHARS,
                     max_snippets: int = 6) -> list[dict]:
    """Contiguous 500-2,000 char chunks of the page's main text, prose-heavy ones first.

    max_snippets spreads rows across pages (6 x 25 train pages covers 440 rows with little reuse);
    chunks under 60% letters are code or tables, which make poor summarization sources."""
    text = clean_markdown(page.get("markdown", ""))
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    chunks, current = [], ""
    for block in blocks:
        if len(block) > max_chars:
            block = _cut(block, max_chars)
        if current and len(current) + 2 + len(block) > max_chars:
            if len(current) >= min_chars:
                chunks.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}" if current else block
    if len(current) >= min_chars:
        chunks.append(_cut(current, max_chars))

    def prose(chunk: str) -> float:
        letters = sum(ch.isalpha() or ch == " " for ch in chunk)
        return letters / max(1, len(chunk))

    chunks = [c for c in chunks if prose(c) >= 0.6 and min_chars <= len(c) <= max_chars]
    ranked = sorted(range(len(chunks)), key=lambda i: (-prose(chunks[i]), i))[:max_snippets]
    out = []
    for rank, index in enumerate(sorted(ranked)):
        chunk = chunks[index]
        out.append({
            "snippet_id": f"{hashlib.sha256((page['url'] + str(index)).encode()).hexdigest()[:12]}",
            "url": page["url"],
            "domain": page.get("domain") or host_of(page["url"]),
            "root_domain": page.get("root_domain") or root_domain(page["url"]),
            "title": page.get("title") or host_of(page["url"]),
            "scraped_at": page.get("scraped_at"),
            "credits_used": page.get("credits_used", 0),
            "text": chunk,
        })
    return out


# --------------------------------------------------------------------------- offline corpus for --mock

_MOCK_WORDS = (
    "request handler token session cache index schema migration endpoint header payload buffer "
    "stream worker queue replica cluster volume secret policy permission timeout retry backoff "
    "connection pool transaction cursor parameter configuration namespace resolver middleware "
    "certificate redirect proxy upstream module package dependency release artifact pipeline "
    "metric alert threshold label selector manifest container runtime filesystem descriptor"
).split()


def mock_page(url: str) -> dict:
    """A deterministic fake page for offline runs; never presented as real data."""
    seed = int(hashlib.sha256(url.encode()).hexdigest(), 16)
    host = host_of(url)
    topic = url.rstrip("/").rsplit("/", 1)[-1].split(".")[0].replace("-", " ").replace("_", " ") or host
    paragraphs = []
    for p in range(9):
        words = [_MOCK_WORDS[(seed >> (i % 200)) % len(_MOCK_WORDS) if i % 3 else (seed + p * 7 + i) % len(_MOCK_WORDS)]
                 for i in range(70)]
        sentences = [" ".join(words[i:i + 14]) for i in range(0, 70, 14)]
        body = ". ".join(s.capitalize() for s in sentences) + "."
        paragraphs.append(f"The {topic} guide on {host} explains section {p + 1}. {body}")
    return {
        "ok": True, "url": url, "domain": host, "root_domain": root_domain(url),
        "title": f"{topic.title()} - {host} (mock)", "status": 200,
        "markdown": "# " + topic.title() + "\n\n" + "\n\n".join(paragraphs),
        "scraped_at": "mock", "credits_used": 0, "mock": True,
    }
