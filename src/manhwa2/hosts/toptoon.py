"""Toptoon chapter naming and image extraction."""

from urllib.parse import urlparse

from bs4 import BeautifulSoup

DOMAINS = ("toptoon.com",)


def html_name(url: str) -> str:
    """The output HTML name for a chapter URL, e.g. The_era_of_the_jobless_1.html."""
    parts = [part for part in urlparse(url).path.split("/") if part]
    # /comic/ep_view/<title>/<chapter>/<slug>
    title, chapter = parts[-3], parts[-2]
    return f"{title}_{chapter}.html"


def image_urls(html: str) -> list[str]:
    """Page images in page order.

    The first page is an ``img.document_img`` carrying ``src``; every following
    page is a ``div.document_img`` carrying ``data-src``.
    """
    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []

    first_img = soup.select_one("img.document_img")
    if first_img and first_img.get("src"):
        urls.append(first_img["src"])

    urls.extend(
        div["data-src"] for div in soup.select("div.document_img") if div.get("data-src")
    )
    return urls
