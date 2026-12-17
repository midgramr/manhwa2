from pathlib import Path

import typer
from PIL import Image

from manhwa2.config import DEVICE, PATCHED_DIR
from manhwa2.drawing import patch_sections, save_pdf
from manhwa2.html_parser import chapter_pdf_name, extract_image_urls, is_supported
from manhwa2.preprocessing import clear_debug_output, download_panels, parse_bubbles
from manhwa2.translation import translate_chapter

app = typer.Typer()


@app.command()
def main(
    url: str,
    debug: bool = typer.Option(
        False,
        "--debug",
        is_flag=True,
        help="Save the bubble inferences, sections and source/translation pairs to debug/detections as well as the patched PDF.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        is_flag=True,
        help="Print progress messages.",
    ),
    output: Path = typer.Option(
        PATCHED_DIR,
        "--output",
        "-o",
        help="Directory to write the translated PDF to.",
    ),
) -> None:
    """Translate the chapter at URL and save the translated PDF to the output directory."""
    if verbose:
        print("Inference device:", DEVICE)

    if not is_supported(url):
        typer.echo(f"Unsupported domain: {url}", err=True)
        raise typer.Exit(1)

    urls = extract_image_urls(url)
    if not urls:
        typer.echo(f"No images found at: {url}", err=True)
        raise typer.Exit(1)

    images = [Image.open(stream).convert("RGB") for stream in download_panels(urls)]

    if debug:
        clear_debug_output()

    if verbose:
        print("Parsing bubbles...")
    parsed = parse_bubbles(images, debug=debug)

    if verbose:
        print("Translating chapter...")
    translations = translate_chapter(parsed.sections, debug=debug)

    if verbose:
        print("Patching sections...")
    sections = patch_sections(parsed.sections, translations, debug=debug)

    save_pdf(sections, output / chapter_pdf_name(url))


if __name__ == "__main__":
    app()
