"""Save public web pages as clean text for Nexa's knowledge base (and later RAG).

Usage: python -m agent.knowledge.fetch_site                 (the Idara Al Khair site, default)
       python -m agent.knowledge.fetch_site --refresh       (download again)

Each page becomes knowledge/<site>/<slug>.md with a small header (source URL, fetch date, content
hash), then the visible text: headings kept as markdown, scripts/styles/navigation removed, and
lines repeated on every page (menus, footer) stripped so they don't drown the real content.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import httpx

from config.settings import PROJECT_DIR

IAK_PAGES = [
    "https://iak.ngo/", "https://iak.ngo/about", "https://iak.ngo/careers", "https://iak.ngo/contact",
    "https://iak.ngo/contact/volunteer-form", "https://iak.ngo/donate", "https://iak.ngo/gallery",
    "https://iak.ngo/partners", "https://iak.ngo/partners/thaakat-foundation", "https://iak.ngo/privacy-policy",
    "https://iak.ngo/projects/community-support-program", "https://iak.ngo/projects/disaster-relief-program",
    "https://iak.ngo/projects/education-schools-colleges", "https://iak.ngo/projects/food-support-program",
    "https://iak.ngo/projects/grow-a-legacy", "https://iak.ngo/projects/help-a-dream",
    "https://iak.ngo/projects/it-institute", "https://iak.ngo/projects/medical-center",
    "https://iak.ngo/projects/north-city-hospital", "https://iak.ngo/projects/shop",
    "https://iak.ngo/projects/technical-training-centers", "https://iak.ngo/projects/tharparkar-water-wells",
]
SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "head"}
BLOCK_TAGS = {"p", "div", "section", "article", "li", "br", "tr", "td", "th", "h1", "h2", "h3", "h4",
              "h5", "h6", "header", "footer", "nav", "ul", "ol", "table", "blockquote", "figcaption",
              "button", "a", "span", "label", "dt", "dd"}


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._current: list[str] = []
        self._skip = 0
        self._heading = ""

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag in BLOCK_TAGS:
            self._flush()
            if re.fullmatch(r"h[1-6]", tag):
                self._heading = "#" * int(tag[1]) + " "

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag in BLOCK_TAGS:
            self._flush()
            if re.fullmatch(r"h[1-6]", tag):
                self._heading = ""

    def handle_data(self, data):
        if not self._skip:
            self._current.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self._current)).strip()
        self._current = []
        if text:
            self.lines.append(self._heading + text if self._heading else text)

    def text_lines(self) -> list[str]:
        self._flush()
        out: list[str] = []
        for line in self.lines:  # drop immediate duplicates (nested blocks repeat their text)
            if not out or out[-1] != line:
                out.append(line)
        return out


def slug(url: str) -> str:
    path = re.sub(r"^https?://[^/]+/?", "", url).strip("/")
    return re.sub(r"[^a-z0-9]+", "-", path.lower()).strip("-") or "home"


def fetch(urls: list[str], folder: Path, refresh: bool = False) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    pages: dict[str, list[str]] = {}
    with httpx.Client(follow_redirects=True, timeout=30, headers={"User-Agent": "Nexa-knowledge/1.0"}) as client:
        for url in urls:
            target = folder / f"{slug(url)}.md"
            if target.exists() and not refresh:
                continue
            response = client.get(url)
            response.raise_for_status()
            parser = TextExtractor()
            parser.feed(response.text)
            pages[url] = parser.text_lines()
            time.sleep(0.5)  # be polite to the server
    if not pages:
        return sorted(folder.glob("*.md"))
    # Lines on most pages (menu, footer, newsletter box) are boilerplate.
    counts = Counter(line for lines in pages.values() for line in set(lines))
    common = {line for line, n in counts.items() if len(pages) >= 4 and n >= 0.6 * len(pages) and len(line) < 200}
    written = []
    for url, lines in pages.items():
        body = "\n\n".join(line for line in lines if line not in common)
        digest = hashlib.sha256(body.encode()).hexdigest()[:12]
        header = f"---\nsource: {url}\nfetched: {time.strftime('%Y-%m-%d')}\nsha256: {digest}\n---\n\n"
        path = folder / f"{slug(url)}.md"
        path.write_text(header + body + "\n", encoding="utf-8")
        written.append(path)
    if common:
        (folder / "_shared.md").write_text(
            "---\nsource: lines found on most pages of the site (menu, footer, contact box)\n"
            f"fetched: {time.strftime('%Y-%m-%d')}\n---\n\n" + "\n\n".join(sorted(common)) + "\n", encoding="utf-8")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    folder = PROJECT_DIR / "knowledge" / "iak"
    paths = fetch(IAK_PAGES, folder, refresh=args.refresh)
    for path in paths:
        print(f"{path.relative_to(PROJECT_DIR)}  ({len(path.read_text(encoding='utf-8')):,} chars)")


if __name__ == "__main__":
    main()
