import typer
from PIL import Image

from manhwa2.html_parser import chapter_pdf_name, extract_image_urls, is_supported
from manhwa2.pipeline import (
    DATA_DIR,
    download_panels,
    parse_bubbles,
    patch_sections,
    save_pdf,
    translate_chapter,
)

app = typer.Typer()


@app.command()
def main(url: str) -> None:
    """Translate the chapter at URL and save the translated PDF to data/."""
    if not is_supported(url):
        typer.echo(f"Unsupported domain: {url}", err=True)
        raise typer.Exit(1)

    urls = extract_image_urls(url)
    if not urls:
        typer.echo(f"No images found at: {url}", err=True)
        raise typer.Exit(1)

    images = [Image.open(stream).convert("RGB") for stream in download_panels(urls)]

    print("Parsing bubbles...")
    parsed = parse_bubbles(images)

    print("Translating chapter...")
    translations = translate_chapter(parsed.texts)

    print("Patching sections...")
    sections = patch_sections(parsed.sections, translations)

    save_pdf(sections, DATA_DIR / chapter_pdf_name(url))


if __name__ == "__main__":
    app()
