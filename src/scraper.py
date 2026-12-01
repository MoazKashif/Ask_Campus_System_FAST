"""Corpus builder for AskAgent (Campus Assistant, https://lhr.nu.edu.pk/ + NU policy pages).

Output: data/raw_docs.jsonl, one JSON object per line:
    {"doc_id", "title", "source", "date", "text"}

Guarantees
1. REQUIRED_URLS are scraped first, outside every crawl filter, with:
   URL variants (www/non-www, http/https, trailing slash, lower-case path),
   two User-Agents, SSL fallback, retry/backoff, and finally an OFFLINE fallback:
   save the page from your browser into data/manual_pages/ (see README at bottom).
2. Required pages are never dropped by length/duplicate/cap filters.
3. A per-URL report is written to data/scrape_report.json and the script exits
   with code 2 if any required URL is still missing.

Cleaning
- Block-aware text extraction (no split words), tables -> "a | b | c" rows.
- Menu/footer removal by tag, by class token, and by cross-page repeated-line
  stripping (the NU site repeats ~6k chars of menu on every page).
- PDFs via pypdf, split into 8-page documents.

Usage:
    python -m src.scraper
    python -m src.scraper --max-pages 250 --min-docs 35 --extra-urls urls.txt

Offline fallback (if a required URL cannot be downloaded):
    save the page as data/manual_pages/<path_with_underscores>.html
    e.g. https://nu.edu.pk/Student/Grading  ->  data/manual_pages/student_grading.html
    (.pdf, .txt and .md are also accepted) and re-run the scraper.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import html as html_lib
import io
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

import requests
import urllib3
from bs4 import BeautifulSoup
from pypdf import PdfReader
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://lhr.nu.edu.pk/"
HTML_HOSTS = {"lhr.nu.edu.pk"}
MAIN_HOSTS = {"nu.edu.pk", "www.nu.edu.pk"}
PDF_HOSTS = HTML_HOSTS | MAIN_HOSTS
MAIN_PATH_PREFIXES = ("/student/", "/admissions/", "/degree-programs", "/university/policies",
                      "/public/downloads/")

UA_BROWSER = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
UA_BOT = "Mozilla/5.0 (compatible; AskAgentBot/1.0; academic project)"
USER_AGENTS = (UA_BROWSER, UA_BOT)

# ---- URLs that MUST be in the corpus -------------------------------------------------
REQUIRED_URLS = [
    "https://nu.edu.pk/Student/Grading",
    "https://nu.edu.pk/Student/Calender",
    "https://nu.edu.pk/Student/dvp",
    "https://nu.edu.pk/Student/Conduct",
    "https://nu.edu.pk/public/downloads/Academic-Rules-Undergrad-Aug-2023.pdf",
    "https://nu.edu.pk/Student/FinancialRules",
    "https://nu.edu.pk/University/Policies",
    "https://nu.edu.pk/Admissions/Schedule",
    "https://nu.edu.pk/Admissions/HowToApply",
    "https://nu.edu.pk/Admissions/EligibilityCriteria",
    "https://nu.edu.pk/Degree-Programs",
    "https://nu.edu.pk/Admissions/Scholarship",
    "https://nu.edu.pk/Admissions/TestPattern",
    "https://nu.edu.pk/Admissions/FeeStructure",
    "https://nu.edu.pk/Admissions/FAQ",
]
# Best-effort extras (a failure here is reported but never fatal).
OPTIONAL_URLS = [
    "https://nu.edu.pk/Student/RulesUndergrad",
    "https://nu.edu.pk/Admissions/Prospectus",
]
# Crawl seeds on the main site (policy PDFs).
POLICY_SEED_URLS = [
    "https://nu.edu.pk/public/downloads/Academic_Rules_Handbook_2026.pdf",
    "https://nu.edu.pk/public/downloads/Academic_Rules_Handbook_2025.pdf",
    "https://www.nu.edu.pk/Admissions/ProspectusUpload/Academic Rules and Regulations.pdf",
]
SEED_PATHS = [
    "", "fsc/", "ee/", "fsm/", "fsc/fyp/", "admissions/", "academics/", "programs/",
    "undergraduate/", "fee-structure/", "academic-calendar/", "scholarships/", "qec/",
    "downloads/", "policies/", "about/", "faculty/", "student-affairs/", "examination/",
]
BUCKET_CAPS = {"/qec/": 8}  # low-value QEC material must not swamp the corpus

KEYWORD_WEIGHTS = {
    "fyp": 6, "final-year": 6, "grading": 6, "grade": 3, "policy": 5, "policies": 5,
    "fee": 6, "fees": 6, "calendar": 6, "calender": 6, "scholarship": 6, "financial": 4,
    "qec": 2, "admission": 5, "eligib": 5, "program": 4, "curriculum": 4, "course": 3,
    "withdraw": 6, "rules": 5, "regulation": 5, "handbook": 6, "semester": 3,
    "schedule": 3, "attendance": 4, "exam": 3, "degree": 3, "conduct": 4, "pdf": 2,
}
PATH_BOOST = {"/fsc/": 5, "/ee/": 5, "/fsm/": 5}
SKIP_EXT = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".zip", ".rar", ".doc",
            ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".mp4", ".mp3", ".css", ".js", ".woff",
            ".woff2", ".ttf", ".xml", ".json")
SKIP_FRAGMENTS = ("wp-admin", "wp-login", "/feed", "xmlrpc", "mailto:", "tel:", "javascript:",
                  "/tag/", "/author/", "?replytocom", "/login")
NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "form", "svg",
              "iframe", "aside", "button", "select"]
BOILER_CLASS_TOKENS = {"nav", "navbar", "navigation", "menu", "footer", "breadcrumb",
                       "breadcrumbs", "sidebar", "topbar"}
BLOCK_TAGS = ["p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "section",
              "article", "tr", "dt", "dd", "blockquote", "pre"]
PDF_PAGES_PER_DOC = 8
MAX_PDF_PAGES = 120
MAX_DOC_CHARS = 60_000


class FakeResponse:
    """Minimal stand-in for requests.Response (used for manually saved pages)."""

    def __init__(self, content: bytes, content_type: str):
        self.content = content
        self.headers = {"Content-Type": content_type}
        self.status_code = 200


# ---------------------------------------------------------------------------------------
# Networking
# ---------------------------------------------------------------------------------------
def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET", "HEAD"))
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": UA_BROWSER, "Accept-Language": "en-US,en;q=0.9"})
    return session


def url_variants(url: str) -> list[str]:
    p = urlparse(url)
    hosts = [p.netloc, p.netloc[4:] if p.netloc.startswith("www.") else "www." + p.netloc]
    path = p.path or "/"
    paths = [path, path.rstrip("/") if path.endswith("/") else path + "/"]
    if path.lower() != path:
        paths.append(path.lower())
    schemes = [p.scheme, "http" if p.scheme == "https" else "https"]
    out, seen = [], set()
    for sc in schemes:
        for h in hosts:
            for pa in paths:
                u = f"{sc}://{h}{pa}" + (f"?{p.query}" if p.query else "")
                if u not in seen:
                    seen.add(u)
                    out.append(u)
    return out


def _get(session, url, ua, verify, timeout=30):
    try:
        resp = session.get(url, timeout=timeout, verify=verify, headers={"User-Agent": ua})
        return resp, False
    except requests.exceptions.SSLError:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        return None, True
    except requests.RequestException:
        return None, False


def fetch(session, url: str, thorough: bool = False):
    """GET a URL. thorough=True tries URL variants and both User-Agents."""
    variants = url_variants(url) if thorough else [url]
    agents = USER_AGENTS if thorough else (UA_BROWSER,)
    for variant in variants:
        for ua in agents:
            resp, ssl_err = _get(session, variant, ua, True)
            if resp is None and ssl_err:
                resp, _ = _get(session, variant, ua, False)
            if resp is not None and resp.status_code == 200 and resp.content:
                return resp
            if resp is not None and resp.status_code in (404, 410):
                break
            if thorough:
                time.sleep(0.5)
    return None


def load_manual(url: str, manual_dir: Path):
    """Offline fallback: a page the user saved by hand into data/manual_pages/."""
    if not manual_dir.exists():
        return None
    path = urlparse(url).path.strip("/").lower()
    slug = path.replace("/", "_")
    last = path.split("/")[-1]
    for f in manual_dir.iterdir():
        if f.stem.lower() in (slug, last) and f.suffix.lower() in (".html", ".htm", ".pdf", ".txt", ".md"):
            data = f.read_bytes()
            suffix = f.suffix.lower()
            if suffix == ".pdf":
                return FakeResponse(data, "application/pdf")
            if suffix in (".txt", ".md"):
                body = html_lib.escape(data.decode("utf-8", "ignore"))
                page = f"<html><head><title>{f.stem}</title></head><body><pre>{body}</pre></body></html>"
                return FakeResponse(page.encode(), "text/html")
            return FakeResponse(data, "text/html")
    return None


# ---------------------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------------------
def normalize_url(url: str) -> str:
    url, _ = urldefrag(url.strip())
    p = urlparse(url)
    path = re.sub(r"/{2,}", "/", p.path) or "/"
    out = f"{p.scheme}://{p.netloc.lower()}{path}"
    return out + (f"?{p.query}" if p.query else "")


def score_url(url: str, anchor_text: str = "") -> int:
    hay = f"{url.lower()} {anchor_text.lower()}"
    score = sum(w for k, w in KEYWORD_WEIGHTS.items() if k in hay)
    path = urlparse(url).path.lower()
    return score + sum(w for k, w in PATH_BOOST.items() if k in path)


def is_allowed(url: str) -> bool:
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        return False
    low = url.lower()
    if any(f in low for f in SKIP_FRAGMENTS):
        return False
    host, path = p.netloc.lower(), p.path.lower()
    if path.endswith(".pdf"):
        return host in PDF_HOSTS
    if path.endswith(SKIP_EXT):
        return False
    if host in HTML_HOSTS:
        return True
    if host in MAIN_HOSTS:
        return path.startswith(MAIN_PATH_PREFIXES) or score_url(url) >= 8
    return False


# ---------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\ufeff", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out, prev = [], None
    for ln in lines:
        if not ln or ln == prev:
            continue
        out.append(ln)
        prev = ln
    return "\n".join(out).strip()


def table_to_text(table) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(" | ".join(c for c in cells))
    return "\n".join(rows)


def _date_from_text(text: str) -> str | None:
    m = re.search(r"Updated on:?\s*(\d{1,2}-[A-Za-z]{3}-\d{4})", text)
    if m:
        try:
            return datetime.strptime(m.group(1), "%d-%b-%Y").date().isoformat()
        except ValueError:
            return None
    return None


def extract_date(resp, soup=None, text: str = "") -> str:
    found = _date_from_text(text) if text else None
    if found:
        return found
    if soup is not None:
        for attrs in ({"property": "article:modified_time"}, {"property": "article:published_time"},
                      {"name": "date"}, {"itemprop": "dateModified"}):
            tag = soup.find("meta", attrs=attrs)
            if tag and tag.get("content"):
                return tag["content"][:10]
    lm = getattr(resp, "headers", {}).get("Last-Modified")
    if lm:
        try:
            return parsedate_to_datetime(lm).date().isoformat()
        except (TypeError, ValueError):
            pass
    return date.today().isoformat()


def _is_boiler(el) -> bool:
    classes = el.get("class") or []
    ident = el.get("id") or ""
    tokens = {c.lower() for c in classes} | {ident.lower()}
    return any(t in BOILER_CLASS_TOKENS or t.startswith("navbar") for t in tokens)


def parse_html(resp, url: str):
    """Returns (title, text, links, date); links = [(url, anchor_text)]."""
    soup = BeautifulSoup(resp.content, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("#") or not href:
            continue
        links.append((normalize_url(urljoin(url, href)), a.get_text(" ", strip=True)))

    host = urlparse(url).netloc.lower()
    title = ""
    page_title = soup.title.get_text(strip=True) if soup.title else ""
    h1 = soup.find("h1")
    if host in MAIN_HOSTS and page_title:
        title = page_title
    elif h1 and h1.get_text(strip=True):
        title = h1.get_text(" ", strip=True)
    else:
        title = page_title
    title = re.sub(r"\s*[\|\-–]\s*(FAST|National University).*$", "", title, flags=re.I)
    title = title or urlparse(url).path.strip("/") or "NUCES Home"

    for tag in soup(NOISE_TAGS):
        tag.decompose()
    for el in soup.find_all(_is_boiler):
        el.decompose()
    root = (soup.find("main") or soup.find("article")
            or soup.find(id=re.compile(r"content|main", re.I))
            or soup.find(class_=re.compile(r"entry-content|page-content|content", re.I))
            or soup.body or soup)
    for table in root.find_all("table"):
        table.replace_with(soup.new_string("\n" + table_to_text(table) + "\n"))
    for br in root.find_all("br"):
        br.replace_with("\n")
    for blk in root.find_all(BLOCK_TAGS):
        blk.insert_before("\n")
        blk.append("\n")
    text = clean_text(root.get_text(""))
    return title[:200], text[:MAX_DOC_CHARS], links, extract_date(resp, soup, text)


def parse_pdf(resp, url: str):
    """Returns [(title, text)] page-range documents."""
    try:
        reader = PdfReader(io.BytesIO(resp.content))
    except Exception:
        return []
    base = Path(urlparse(url).path).stem.replace("-", " ").replace("_", " ").strip() or "NUCES PDF"
    try:
        meta_title = (reader.metadata.title or "").strip() if reader.metadata else ""
    except Exception:
        meta_title = ""
    base_title = meta_title or base.title()
    pages = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    total, docs = len(pages), []
    for start in range(0, total, PDF_PAGES_PER_DOC):
        end = min(start + PDF_PAGES_PER_DOC, total)
        text = clean_text("\n".join(pages[start:end]))[:MAX_DOC_CHARS]
        if len(text) < 100:
            continue
        title = base_title
        if len(base_title) < 12 or ".doc" in base_title.lower() or base_title.islower():
            first = next((ln for ln in text.splitlines()
                          if 12 <= len(ln) <= 110 and not ln.lower().startswith("revision")), "")
            title = first or base_title
        suffix = "" if total <= PDF_PAGES_PER_DOC else f" (pages {start + 1}-{end})"
        docs.append((f"{title}{suffix}", text))
    return docs


def is_pdf_response(resp, url: str) -> bool:
    ctype = resp.headers.get("Content-Type", "").lower()
    return resp.content[:5] == b"%PDF" or "application/pdf" in ctype or url.lower().endswith(".pdf")


def parse_response(resp, url: str):
    """Returns (docs, links); docs = [(title, text, date, is_pdf)]."""
    if is_pdf_response(resp, url):
        d = extract_date(resp)
        return [(t, x, d, True) for t, x in parse_pdf(resp, url)], []
    title, text, links, d = parse_html(resp, url)
    return [(title, text, d, False)], links


# ---------------------------------------------------------------------------------------
# Collection + cleaning
# ---------------------------------------------------------------------------------------
def strip_boilerplate(docs: list[dict], ratio: float = 0.6, min_docs: int = 4,
                      max_len: int = 140) -> None:
    """Drop short lines repeated across most HTML pages of a host (menus, footers)."""
    by_host: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        if not d["_pdf"]:
            by_host[urlparse(d["source"]).netloc.lower().removeprefix("www.")].append(d)
    for ds in by_host.values():
        if len(ds) < min_docs:
            continue
        counts: Counter = Counter()
        for d in ds:
            counts.update({ln for ln in d["text"].splitlines() if len(ln) <= max_len})
        threshold = max(3, math.ceil(ratio * len(ds)))
        common = {ln for ln, c in counts.items() if c >= threshold}
        for d in ds:
            d["text"] = "\n".join(ln for ln in d["text"].splitlines() if ln not in common).strip()


class Collector:
    def __init__(self, min_chars: int = 250):
        self.min_chars = min_chars
        self.raw: list[dict] = []
        self.bucket_counts: dict[str, int] = {}

    def add(self, title, source, doc_date, text, is_pdf=False, required=False) -> bool:
        if not required:
            for key, cap in BUCKET_CAPS.items():
                if key in source.lower():
                    if self.bucket_counts.get(key, 0) >= cap:
                        return False
                    self.bucket_counts[key] = self.bucket_counts.get(key, 0) + 1
        self.raw.append({"title": title, "source": source, "date": doc_date, "text": text,
                         "_pdf": is_pdf, "_required": required})
        return True

    def finalize(self) -> list[dict]:
        docs = [dict(d) for d in self.raw]
        strip_boilerplate(docs)
        seen, out = set(), []
        for d in docs:
            if len(d["text"]) < (40 if d["_required"] else self.min_chars):
                continue
            digest = hashlib.md5(re.sub(r"\W+", "", d["text"].lower())[:4000].encode()).hexdigest()
            if digest in seen and not d["_required"]:
                continue
            seen.add(digest)
            out.append(d)
        for i, d in enumerate(out, start=1):
            d["doc_id"] = f"doc_{i:03d}"
        return out


# ---------------------------------------------------------------------------------------
# Required-URL scraping
# ---------------------------------------------------------------------------------------
def scrape_priority(session, collector: Collector, urls: list[str], manual_dir: Path,
                    required: bool, delay: float):
    report: dict[str, dict] = {}
    frontier: list[tuple[str, int]] = []
    for url in urls:
        resp, via = fetch(session, url, thorough=True), "network"
        if resp is None:
            resp, via = load_manual(url, manual_dir), "manual"
        if resp is None:
            report[url] = {"status": "FAILED", "required": required, "docs": 0, "chars": 0}
            print(f"[{'REQ' if required else 'OPT'}] FAILED  {url}")
            continue
        docs, links = parse_response(resp, url)
        added = chars = 0
        for title, text, d, is_pdf in docs:
            if collector.add(title, url, d, text, is_pdf=is_pdf, required=required):
                added += 1
                chars += len(text)
        status = "ok" if added and chars >= 150 else "THIN"
        report[url] = {"status": status if via == "network" else f"{status}(manual)",
                       "required": required, "docs": added, "chars": chars}
        print(f"[{'REQ' if required else 'OPT'}] {report[url]['status']:<11} {url}  docs={added} chars={chars}")
        for link, anchor in links:
            if is_allowed(link):
                frontier.append((link, 1))
        time.sleep(delay)
    return report, frontier


def discover_sitemap_urls(session) -> list[str]:
    urls, seen = [], set()
    queue = [urljoin(BASE_URL, p) for p in ("sitemap.xml", "sitemap_index.xml", "wp-sitemap.xml")]
    while queue and len(seen) < 15:
        sm = queue.pop(0)
        if sm in seen:
            continue
        seen.add(sm)
        resp = fetch(session, sm)
        if not resp:
            continue
        try:
            root = ET.fromstring(resp.content)
        except ET.ParseError:
            continue
        for loc in root.iter():
            if loc.tag.endswith("loc") and loc.text:
                u = normalize_url(loc.text)
                (queue if u.lower().endswith(".xml") else urls).append(u)
    return urls


def crawl(session, collector: Collector, frontier, visited: set[str], max_pages: int,
          delay: float, max_depth: int) -> None:
    heap, counter = [], 0
    for url, depth in frontier:
        counter += 1
        heapq.heappush(heap, (-score_url(url) - (100 if depth == 0 else 0), counter, url, depth))
    fetched = 0
    while heap and fetched < max_pages:
        _, _, url, depth = heapq.heappop(heap)
        url = normalize_url(url)
        if url in visited or not is_allowed(url):
            continue
        visited.add(url)
        resp = fetch(session, url, thorough=False)
        time.sleep(delay)
        if resp is None:
            continue
        fetched += 1
        docs, links = parse_response(resp, url)
        added = sum(collector.add(t, url, d, x, is_pdf=p) for t, x, d, p in docs)
        print(f"[{fetched:03d}] {'PDF ' if docs and docs[0][3] else 'HTML'} {url}  +{added}")
        if depth >= max_depth:
            continue
        for link, anchor in links:
            if link not in visited and is_allowed(link):
                counter += 1
                heapq.heappush(heap, (-score_url(link, anchor), counter, link, depth + 1))


# ---------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Build data/raw_docs.jsonl")
    ap.add_argument("--out", default="data/raw_docs.jsonl")
    ap.add_argument("--report", default="data/scrape_report.json")
    ap.add_argument("--manual-dir", default="data/manual_pages")
    ap.add_argument("--max-pages", type=int, default=250)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--min-docs", type=int, default=35)
    ap.add_argument("--delay", type=float, default=0.4)
    ap.add_argument("--extra-urls", default=None, help="text file, one extra URL per line")
    ap.add_argument("--allow-missing", action="store_true",
                    help="exit 0 even if a required URL could not be scraped")
    args = ap.parse_args()

    session = make_session()
    collector = Collector(min_chars=250)
    manual_dir = Path(args.manual_dir)
    visited: set[str] = set()

    print("== Step 1: required URLs ==")
    report, frontier = scrape_priority(session, collector, REQUIRED_URLS, manual_dir, True, args.delay)
    opt_report, opt_frontier = scrape_priority(session, collector, OPTIONAL_URLS, manual_dir, False, args.delay)
    report.update(opt_report)
    frontier += opt_frontier
    visited.update(normalize_url(u) for u in REQUIRED_URLS + OPTIONAL_URLS)

    extra = []
    if args.extra_urls and Path(args.extra_urls).exists():
        extra = [normalize_url(x) for x in Path(args.extra_urls).read_text().splitlines()
                 if x.strip().startswith("http")]
    seeds = ([(normalize_url(u), 0) for u in POLICY_SEED_URLS] + [(u, 0) for u in extra]
             + [(normalize_url(urljoin(BASE_URL, p)), 0) for p in SEED_PATHS] + frontier)

    print("== Step 2: best-first crawl ==")
    crawl(session, collector, seeds, visited, args.max_pages, args.delay, args.max_depth)

    if len(collector.finalize()) < args.min_docs:
        print("== Step 3: sitemap fallback ==")
        sm = [(u, 1) for u in discover_sitemap_urls(session) if is_allowed(u)]
        crawl(session, collector, sm, visited, args.max_pages, args.delay, args.max_depth)

    if len(collector.finalize()) < args.min_docs:
        print("== Step 4: relaxed length threshold ==")
        collector.min_chars = 120

    final = collector.finalize()
    sources = {d["source"] for d in final}
    for url in REQUIRED_URLS + OPTIONAL_URLS:
        if url in report and url not in sources and report[url]["status"] != "FAILED":
            report[url]["status"] = "DROPPED"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for d in final:
            fh.write(json.dumps({k: d[k] for k in ("doc_id", "title", "source", "date", "text")},
                                ensure_ascii=False) + "\n")
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved {len(final)} documents to {out}")
    bad = [u for u in REQUIRED_URLS if report.get(u, {}).get("status") in ("FAILED", "DROPPED", "THIN")]
    print("Required URLs OK: %d/%d" % (len(REQUIRED_URLS) - len(bad), len(REQUIRED_URLS)))
    for u in bad:
        print(f"  !! {report[u]['status']}: {u}")
    if bad:
        print("\nFix: open each URL in a browser, 'Save page as' into data/manual_pages/ "
              "(e.g. student_grading.html) and re-run.", file=sys.stderr)
    if len(final) < args.min_docs:
        print(f"WARNING: only {len(final)} < {args.min_docs} documents.", file=sys.stderr)
    return 0 if (not bad or args.allow_missing) and len(final) >= args.min_docs else 2


if __name__ == "__main__":
    sys.exit(main())