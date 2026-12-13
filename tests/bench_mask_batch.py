"""Benchmark crop_bubbles batch sizes on the panels in tests/url.txt.

Segmentation is done once up front so the timings isolate the mask model's
batched `predict` call. Run with: uv run python tests/bench_mask_batch.py
"""

import statistics
import time
from io import BytesIO

from PIL import Image

from manhwa2.config import DEVICE, MASK_BATCH, ROOT, SEG_IMGSZ, SEG_MODEL
from manhwa2.models import load_model
from manhwa2.preprocessing import crop_bubbles, download_panels, section_panel

BATCH_SIZES = [1, 2, 4, 8, 16, 32]
REPEATS = 3
CACHE_DIR = ROOT / "data" / "bench_cache"


def load_images() -> list[Image.Image]:
    urls = [
        line.strip()
        for line in (ROOT / "tests" / "url.txt").read_text().splitlines()
        if line.strip()
    ]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = sorted(CACHE_DIR.glob("*.jpg"))
    if len(cached) == len(urls):
        return [Image.open(path).convert("RGB") for path in cached]

    streams = download_panels(urls)
    images = []
    for index, stream in enumerate(streams):
        data = stream.getvalue()
        (CACHE_DIR / f"{index:03d}.jpg").write_bytes(data)
        images.append(Image.open(BytesIO(data)).convert("RGB"))
    return images


def time_batch(sections: list[Image.Image], batch_size: int) -> float:
    """Return seconds per section for one pass at the given batch size."""
    start = time.perf_counter()
    for offset in range(0, len(sections), batch_size):
        crop_bubbles(sections[offset:offset + batch_size])
    return time.perf_counter() - start


def main() -> None:
    images = load_images()
    sections = section_panel(images)
    print(f"device={DEVICE} imgsz={SEG_IMGSZ} panels={len(images)} sections={len(sections)}")

    load_model(SEG_MODEL)

    # Warm up so the first measured batch size isn't paying lazy-init costs.
    crop_bubbles(sections[:max(BATCH_SIZES)])

    for batch_size in BATCH_SIZES:
        try:
            timings = [time_batch(sections, batch_size) for _ in range(REPEATS)]
        except RuntimeError as exc:
            print(f"batch={batch_size:>3}  failed: {exc}")
            continue
        median = statistics.median(timings)
        per_section = median / len(sections)
        print(
            f"batch={batch_size:>3}  total={median:6.2f}s  "
            f"per_section={per_section * 1000:7.1f}ms  "
            f"sections/s={len(sections) / median:6.1f}"
        )

    print(f"current MASK_BATCH={MASK_BATCH}")


if __name__ == "__main__":
    main()
