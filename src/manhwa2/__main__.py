import webbrowser
from pathlib import Path

import typer
from PIL import Image

from manhwa2.config import DEVICE, CACHE_DIR, new_debug_run
from manhwa2.drawing import patch_sections
from manhwa2.html_parser import chapter_html_name, extract_image_urls, is_supported
from manhwa2.ocr import parse_bubbles
from manhwa2.presentation import save_html
from manhwa2.sections import download_panels
from manhwa2.translate import translate_chapter

app = typer.Typer()


@app.command()
def main(
    url: str,
    debug: bool = typer.Option(
        False,
        "--debug",
        is_flag=True,
        help="Save the bubble inferences, sections and source/translation pairs to debug/ as well as the patched HTML page.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        is_flag=True,
        help="Print progress messages.",
    ),
    bubble_inference_only: bool = typer.Option(
        False,
        "--bubble-inference-only",
        is_flag=True,
        help="Only run bubble inference and OCR, save the detections and OCR text to debug/detections and debug/text, then exit.",
    ),
    output: Path = typer.Option(
        CACHE_DIR,
        "--output",
        "-o",
        help="Directory to write the translated HTML page to.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        is_flag=True,
        help="Ignore any cached HTML page and regenerate it.",
    ),
) -> None:
    """Translate the chapter at URL and save the translated HTML page to the output directory."""
    if verbose:
        print("Inference device:", DEVICE)

    if not is_supported(url):
        typer.echo(f"Unsupported domain: {url}", err=True)
        raise typer.Exit(1)

    html_path = output / chapter_html_name(url)
    if not overwrite and html_path.exists():
        if verbose:
            print("Serving cached page:", html_path)
        webbrowser.open(html_path.resolve().as_uri())
        return

    urls = extract_image_urls(url)
    if not urls:
        typer.echo(f"No images found at: {url}", err=True)
        raise typer.Exit(1)

    images = [Image.open(stream).convert("RGB") for stream in download_panels(urls)]

    if debug or bubble_inference_only:
        new_debug_run()

    if bubble_inference_only:
        if verbose:
            print("Running bubble inference...")
        parse_bubbles(images, debug=True)
        return

    if verbose:
        print("Parsing bubbles...")
    parsed = parse_bubbles(images, debug=debug)

    if verbose:
        print("Translating chapter...")
    translations = translate_chapter(parsed.texts, debug=debug)

    if verbose:
        print("Patching sections...")
    sections = patch_sections(parsed.sections, translations, debug=debug)

    save_html(sections, html_path)
    webbrowser.open(html_path.resolve().as_uri())


if __name__ == "__main__":
    app()
