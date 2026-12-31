"""Section chapters into raw training crops, skipping segmentation, OCR and translation."""

import typer
from PIL import Image

from manhwa2.config import TRAINING_RAW_DIR
from manhwa2.hosts import host_for, normalize_url
from manhwa2.html_parser import extract_image_urls, is_supported
from manhwa2.sections import download_panels, section_panel

app = typer.Typer()


def _chapter_slug(url: str) -> str:
    """The per-chapter output folder name, e.g. The_era_of_the_jobless_1."""
    host = host_for(url)
    if host is None:
        raise ValueError(f"Unsupported domain: {url}")
    return host.html_name(normalize_url(url)).removesuffix(".html")


def save_raw_sections(urls: list[str], verbose: bool = False) -> None:
    """Section each chapter URL and write its crops under training/raw."""
    for url in urls:
        if not is_supported(url):
            typer.echo(f"Unsupported domain: {url}", err=True)
            continue

        image_urls = extract_image_urls(url)
        if not image_urls:
            typer.echo(f"No images found at: {url}", err=True)
            continue

        if verbose:
            print(f"Sectioning {url}")

        images = [
            Image.open(stream).convert("RGB") for stream in download_panels(image_urls)
        ]
        sections = section_panel(images)

        out_dir = TRAINING_RAW_DIR / _chapter_slug(url)
        out_dir.mkdir(parents=True, exist_ok=True)
        for index, section in enumerate(sections):
            section.save(out_dir / f"section_{index:03d}.png")

        if verbose:
            print(f"  {len(sections)} sections -> {out_dir}")


@app.command()
def main(
    urls: list[str] = typer.Argument(..., help="One or more chapter URLs to section."),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        is_flag=True,
        help="Print progress messages.",
    ),
) -> None:
    """Section the chapters at the given URLs and save the crops under training/raw."""
    save_raw_sections(urls, verbose=verbose)


if __name__ == "__main__":
    app()
