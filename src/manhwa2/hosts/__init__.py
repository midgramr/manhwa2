"""Per-domain chapter naming and image extraction."""

import hashlib
import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlparse, urlunparse


@dataclass(frozen=True)
class Host:
    """A supported domain's HTML naming and image-extraction logic."""

    html_name: Callable[[str], str]
    image_urls: Callable[[str], list[str]]


def _discover() -> dict[str, Host]:
    """Build the registry from every public module in this package.

    Each module exposes DOMAINS plus html_name/image_urls, so dropping a new
    file in this directory is all it takes to support a site.
    """
    hosts: dict[str, Host] = {}
    for module_info in pkgutil.iter_modules(__path__):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        host = Host(html_name=module.html_name, image_urls=module.image_urls)
        for domain in module.DOMAINS:
            hosts[domain] = host
    return hosts


HOSTS: dict[str, Host] = _discover()


def normalize_url(url: str) -> str:
    """Add an https:// scheme when the URL has none."""
    return url if "://" in url else f"https://{url}"


def canonical_url(url: str) -> str:
    """Normalize a chapter URL for cache lookup.

    Strips the scheme, ``www.`` prefix, default port, query, trailing slash and
    fragment so equivalent inputs map to the same chapter.
    """
    parsed = urlparse(normalize_url(url))
    host = parsed.netloc.lower().split("@")[-1].removeprefix("www.")
    host = host.removesuffix(":80").removesuffix(":443")
    path = parsed.path.rstrip("/")
    return urlunparse(("", host, path, "", "", ""))


def cache_key(url: str) -> str:
    """A short stable hash of a chapter URL's canonical form."""
    return hashlib.sha256(canonical_url(url).encode()).hexdigest()[:16]


def host_for(url: str) -> Host | None:
    """The host entry matching a URL's domain or one of its subdomains.

    Accepts bare domains (no scheme) and an optional ``www.`` prefix.
    """
    netloc = urlparse(normalize_url(url)).netloc
    domain = netloc.split("@")[-1].split(":")[0].lower().removeprefix("www.")
    return next(
        (
            host
            for host_domain, host in HOSTS.items()
            if domain == host_domain.removeprefix("www.")
            or domain.endswith(f".{host_domain.removeprefix('www.')}")
        ),
        None,
    )
