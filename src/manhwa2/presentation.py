import base64
import textwrap
from io import BytesIO
from pathlib import Path

from PIL import Image

from manhwa2.config import HTML_PATH


def save_html(sections: list[Image.Image], path: Path = HTML_PATH) -> None:
    """Write every patched section into a single HTML page, top to bottom, in order."""
    if not sections:
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    images = []
    for section in sections:
        buffer = BytesIO()
        section.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        images.append(f'<img src="data:image/png;base64,{encoded}" alt="">')

    document = textwrap.dedent(
        f"""\
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>{path.stem}</title>
        <style>
          body {{ margin: 0; background: #111; }}
          img {{ display: block; width: 100%; max-width: 900px; margin: 0 auto; }}
        </style>
        </head>
        <body>
        {"".join(images)}
        </body>
        </html>
        """
    )
    path.write_text(document, encoding="utf-8")
