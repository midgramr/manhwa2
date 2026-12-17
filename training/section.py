"""Section chapters into raw training crops, skipping segmentation, OCR and translation."""

import typer
from PIL import Image

from manhwa2.config import TRAINING_RAW_DIR
from manhwa2.html_parser import chapter_pdf_name, extract_image_urls, is_supported
from manhwa2.preprocessing import download_panels, section_panel

app = typer.Typer()


def _chapter_slug(url: str) -> str:
    """The per-chapter output folder name, e.g. The_era_of_the_jobless_1."""
    return chapter_pdf_name(url).removesuffix(".pdf")


def save_raw_sections(urls: list[str], verbose: bool = False) -> None:
    """Run sectioning for every chapter URL and write the crops under debug/training/raw."""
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
    """Section the chapters at the given URLs and save raw sections under debug/training/raw."""
    save_raw_sections(urls, verbose=verbose)


if __name__ == "__main__":
    app()
