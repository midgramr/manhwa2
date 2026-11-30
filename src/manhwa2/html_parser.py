"""Extract chapter image URLs from a supported comic-viewer page."""

import sys
import urllib.request
from urllib.parse import urlparse

from bs4 import BeautifulSoup

SUPPORTED_DOMAINS = ("toptoon.com",)


def is_supported(url: str) -> bool:
    """Whether the URL's host belongs to a supported domain."""
    host = urlparse(url).netloc.split("@")[-1].split(":")[0].lower()
    return any(host == domain or host.endswith(f".{domain}") for domain in SUPPORTED_DOMAINS)


def chapter_pdf_name(url: str) -> str:
    """The output PDF name for a chapter URL, e.g. The_era_of_the_jobless_1.pdf."""
    parts = [part for part in urlparse(url).path.split("/") if part]
    # /comic/ep_view/<title>/<chapter>/<slug>
    title, chapter = parts[-3], parts[-2]
    return f"{title}_{chapter}.pdf"


def extract_image_urls(url: str) -> list[str]:
    """Download the page and return its document images in page order.

    The first page is an ``img.document_img`` carrying ``src``; every following
    page is a ``div.document_img`` carrying ``data-src``.
    """
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        html = response.read().decode("utf-8", errors="replace")

    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []

    first_img = soup.select_one("img.document_img")
    if first_img and first_img.get("src"):
        urls.append(first_img["src"])

    urls.extend(
        div["data-src"] for div in soup.select("div.document_img") if div.get("data-src")
    )
    return urls


def parse_stdin() -> tuple[str, list[str]]:
    """Read a chapter URL from stdin and return it with its image URLs."""
    url = input("Enter manhwa URL: ").strip()
    if not is_supported(url):
        print(f"Unsupported domain: {url}")
        raise SystemExit(1)

    urls = extract_image_urls(url)
    if not urls:
        print(f"No images found at: {url}")
        raise SystemExit(1)
    return url, urls


if __name__ == "__main__":
    _url, _urls = parse_stdin()
    print("\n".join(_urls))
