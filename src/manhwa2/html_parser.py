"""Extract chapter image URLs from a supported comic-viewer page."""

import urllib.request

from manhwa2.hosts import cache_key, host_for, normalize_url


def is_supported(url: str) -> bool:
    """Whether the URL's host belongs to a supported domain."""
    return host_for(url) is not None


def chapter_html_name(url: str) -> str:
    """The cached output HTML name for a chapter URL, e.g. The_era_of_the_jobless_1-<key>.html."""
    host = host_for(url)
    if host is None:
        raise ValueError(f"Unsupported domain: {url}")
    name = host.html_name(normalize_url(url))
    stem = name.removesuffix(".html")
    return f"{stem}-{cache_key(url)}.html"


def extract_image_urls(url: str) -> list[str]:
    """Download the page and return its document images in page order."""
    host = host_for(url)
    if host is None:
        raise ValueError(f"Unsupported domain: {url}")

    request = urllib.request.Request(
        normalize_url(url), headers={"User-Agent": "Mozilla/5.0"}
    )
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
