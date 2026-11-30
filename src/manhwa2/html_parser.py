"""Extract chapter image URLs from a supported comic-viewer page."""

import urllib.request
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlparse

from manhwa2.hosts import toptoon


def _domain(url: str) -> str:
    """The URL's host, lowercased and stripped of userinfo and port."""
    return urlparse(url).netloc.split("@")[-1].split(":")[0].lower()


@dataclass(frozen=True)
class Host:
    """A supported domain's PDF naming and image-extraction logic."""

    pdf_name: Callable[[str], str]
    image_urls: Callable[[str], list[str]]


HOSTS: dict[str, Host] = {
    "toptoon.com": Host(pdf_name=toptoon.pdf_name, image_urls=toptoon.image_urls),
}


def _host_for(url: str) -> Host | None:
    """The host entry matching a URL's domain or one of its subdomains."""
    domain = _domain(url)
    return next(
        (
            host
            for host_domain, host in HOSTS.items()
            if domain == host_domain or domain.endswith(f".{host_domain}")
        ),
        None,
    )


def is_supported(url: str) -> bool:
    """Whether the URL's host belongs to a supported domain."""
    return _host_for(url) is not None


def chapter_pdf_name(url: str) -> str:
    """The output PDF name for a chapter URL, e.g. The_era_of_the_jobless_1.pdf."""
    host = _host_for(url)
    if host is None:
        raise ValueError(f"Unsupported domain: {url}")
    return host.pdf_name(url)


def extract_image_urls(url: str) -> list[str]:
    """Download the page and return its document images in page order."""
    host = _host_for(url)
    if host is None:
        raise ValueError(f"Unsupported domain: {url}")

    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        html = response.read().decode("utf-8", errors="replace")

    return host.image_urls(html)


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
