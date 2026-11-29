from PIL import Image

from manhwa2.pipeline import (
    OUTPUT_DIR,
    ROOT,
    download_panels,
    parse_bubbles,
    patch_panel,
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

    parsed = parse_bubbles(images)
    translations = translate_chapter(parsed.texts)
    panels = patch_panel(parsed.panels, translations)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for index, panel in enumerate(panels):
        panel.save(OUTPUT_DIR / f"{index:03d}-patched.png")


if __name__ == "__main__":
    main()
