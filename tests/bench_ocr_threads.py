"""Benchmark ocrmac.OCR across thread-pool sizes on the saved bubble crops.

Each crop in debug/crops is run through the same parse_text path the pipeline
uses, once per worker count, to see whether Vision releases the GIL (and uses
enough CPU) for threading to help, and where throughput saturates.

Run with: uv run python tests/bench_ocr_threads.py
"""

import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from ocrmac import ocrmac

from manhwa2.config import CROP_DIR


def parse_text(image: Image.Image) -> list[str]:
    """Mirror pipeline.parse_text: Vision OCR with detail=False.

    Note: pipeline.parse_text is currently broken (it unpacks 3-tuples that
    detail=False does not return), so the bench calls ocrmac directly to
    measure the same underlying inference.
    """
    lines = ocrmac.OCR(image, detail=False).recognize()
    return " ".join(lines).strip()

WORKER_COUNTS = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 100]
REPEATS = 5


def time_workers(crops: list[Image.Image], workers: int) -> float:
    """Return seconds to OCR every crop with a pool of `workers` threads."""
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(parse_text, crops))
    return time.perf_counter() - start


def main() -> None:
    paths = sorted(CROP_DIR.glob("*.png"), key=lambda p: int(p.stem))
    crops = [Image.open(path).convert("RGB") for path in paths]
    print(f"crops={len(crops)} threads={WORKER_COUNTS} repeats={REPEATS}")

    parse_text(crops[0])  # warm up Vision/ObjC lazy init

    results = []
    for workers in WORKER_COUNTS:
        timings = [time_workers(crops, workers) for _ in range(REPEATS)]
        median = statistics.median(timings)
        results.append((workers, median, len(crops) / median))
        print(
            f"workers={workers:>3}  total={median:6.2f}s  "
            f"per_crop={median / len(crops) * 1000:7.1f}ms  "
            f"crops/s={len(crops) / median:6.1f}"
        )

    baseline = next(total for workers, total, _ in results if workers == 1)
    best = max(results, key=lambda row: row[2])
    print(f"\nbest: workers={best[0]}  speedup_vs_1={baseline / best[1]:.2f}x")


if __name__ == "__main__":
    main()
