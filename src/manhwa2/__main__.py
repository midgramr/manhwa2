from PIL import Image

from manhwa2.pipeline import (
    ROOT,
    download_panels,
    parse_bubbles,
    patch_panel,
    save_pdf,
    translate_chapter,
)


def main() -> None:
    """Translate the chapter whose URLs are read from tests/url.txt, one per line."""
    urls = [
        line.strip()
        for line in (ROOT / "tests" / "url.txt").read_text().splitlines()
        if line.strip()
    ]
    images = [Image.open(stream).convert("RGB") for stream in download_panels(urls)]

    print("Parsing bubbles...")
    parsed = parse_bubbles(images)

    print("Translating chapter...")
    translations = translate_chapter(parsed.texts)

    print("Patching panels...")
    panels = patch_panel(parsed.panels, translations)

    save_pdf(panels)


if __name__ == "__main__":
    main()
