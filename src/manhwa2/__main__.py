import typer
from PIL import Image

from manhwa2.config import DATA_DIR, DEVICE
from manhwa2.drawing import patch_sections, save_pdf
from manhwa2.html_parser import chapter_pdf_name, extract_image_urls, is_supported
from manhwa2.preprocessing import download_panels, parse_bubbles
from manhwa2.translation import translate_chapter

app = typer.Typer()


@app.command()
def main(
    url: str,
    debug: bool = typer.Option(
        False,
        "--debug",
        is_flag=True,
        help="Save the initial bubble inferences and sections, then stop before translating or patching.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        is_flag=True,
        help="Print progress messages.",
    ),
) -> None:
    """Translate the chapter at URL and save the translated PDF to data/."""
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

    if verbose:
        print("Parsing bubbles...")
    parsed = parse_bubbles(images, debug=debug)

    if debug:
        if verbose:
            print("Debug mode: saved inferences and sections, skipping translation and patching.")
        return

    if verbose:
        print("Translating chapter...")
    translations = translate_chapter(parsed.texts)

    if verbose:
        print("Patching sections...")
    sections = patch_sections(parsed.sections, translations)

    save_pdf(sections, DATA_DIR / chapter_pdf_name(url))


if __name__ == "__main__":
    app()
