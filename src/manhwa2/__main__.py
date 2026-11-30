from PIL import Image

from manhwa2.html_parser import chapter_pdf_name, parse_stdin
from manhwa2.pipeline import (
    DATA_DIR,
    download_panels,
    parse_bubbles,
    patch_panel,
    save_pdf,
    translate_chapter,
)


def main() -> None:
    """Translate the chapter whose URL is read from stdin."""
    url, urls = parse_stdin()
    images = [Image.open(stream).convert("RGB") for stream in download_panels(urls)]

    print("Parsing bubbles...")
    parsed = parse_bubbles(images)

    print("Translating chapter...")
    translations = translate_chapter(parsed.texts)

    print("Patching panels...")
    panels = patch_panel(parsed.panels, translations)

    save_pdf(panels, DATA_DIR / chapter_pdf_name(url))


if __name__ == "__main__":
    main()
