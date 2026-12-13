"""Count speech bubbles per chapter with each downloaded segmentation model.

Downloads each chapter's panels (caching them under data/eval_cache so reruns
and cross-model comparisons use identical inputs), then runs the real pipeline
sectioning + segmentation path for every model and reports the bubble count per
chapter.

Every model ships its own inference configuration -- the class index whose name
is a speech bubble, and the image size it was trained at -- so a single global
SEG_* setting cannot drive them all. The per-model configuration lives in one
JSON file per model under ``models/configs/`` (read from each checkpoint's
``task``/``names`` metadata and training ``imgsz``, plus the URL of the model
card and the source file to fetch it from). Any checkpoint missing from
``models/bin/`` is downloaded from its configured source on first run; the two
safetensors-only sources are rebuilt into an Ultralytics ``.pt`` first. The
sectioning model is held fixed for every run so the segmentation models see
byte-identical sections and their counts are comparable.

Results are written to data/evals/<model>.json plus a combined summary.json.

Run with: uv run python tests/eval_bubbles.py [--model NAME ...] [--conf C]
"""

import argparse
import json
import statistics
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

from PIL import Image

import manhwa2.preprocessing as preprocessing
from manhwa2.config import BOX_CONF, BOX_IMGSZ, BOX_MODEL, DEVICE, MASK_BATCH, ROOT
from manhwa2.html_parser import chapter_pdf_name, extract_image_urls
from manhwa2.models import ModelConfig, ensure_model_exists, load_model_configs
from manhwa2.preprocessing import crop_bubbles, download_panels, section_panel

CACHE_DIR = ROOT / "data" / "eval_cache"
EVAL_DIR = ROOT / "data" / "evals"

CHAPTERS = [
    "https://mangaforfree.com/manga/a-quiet-cat/chapter-33-raw/",
    "https://mangaforfree.com/manga/a-hard-scrub-until-you-quiver/chapter-2-raw/",
    "https://toptoon.com/comic/ep_view/The_era_of_the_jobless/1/rent",
]


def load_images(url: str) -> list[Image.Image]:
    """Panels for a chapter, served from the on-disk cache when complete."""
    cache = CACHE_DIR / Path(chapter_pdf_name(url)).stem
    cached = sorted(cache.glob("*.jpg"))

    try:
        urls = extract_image_urls(url)
    except Exception as exc:
        if cached:
            print(f"  page fetch failed ({exc}); using {len(cached)} cached panels")
            return [Image.open(path).convert("RGB") for path in cached]
        raise

    if urls and len(cached) == len(urls):
        return [Image.open(path).convert("RGB") for path in cached]

    if cached:
        for path in cached:
            path.unlink()

    streams = download_panels(urls)
    cache.mkdir(parents=True, exist_ok=True)
    images = []
    for index, stream in enumerate(streams):
        data = stream.getvalue()
        (cache / f"{index:03d}.jpg").write_bytes(data)
        images.append(Image.open(BytesIO(data)).convert("RGB"))
    return images


def apply_config(cfg: ModelConfig, args: argparse.Namespace) -> None:
    """Point the segmentation globals at one model's configuration."""
    preprocessing.SEG_MODEL = cfg.name
    preprocessing.SEG_BUBBLE_CLASS = cfg.bubble_class
    preprocessing.SEG_CONF = cfg.conf if args.conf is None else args.conf
    preprocessing.SEG_IOU = cfg.iou if args.iou is None else args.iou
    preprocessing.SEG_IMGSZ = cfg.imgsz if args.imgsz is None else args.imgsz


def count_bubbles(sections: list[Image.Image], debug: bool = False) -> tuple[int, list[float]]:
    """Run segmentation over pre-cut sections, returning bubble count and confidences."""
    total = 0
    confidences: list[float] = []
    for start in range(0, len(sections), MASK_BATCH):
        for bubbles in crop_bubbles(
            sections[start:start + MASK_BATCH], base_index=start, debug=debug
        ):
            total += len(bubbles)
            confidences.extend(bubble["confidence"] for bubble in bubbles)
    return total, confidences


def confidence_stats(confidences: list[float]) -> dict[str, float] | None:
    if not confidences:
        return None
    return {
        "min": min(confidences),
        "mean": statistics.mean(confidences),
        "max": max(confidences),
    }


def evaluate(
    cfg: ModelConfig,
    chapters: list[tuple[str, list[Image.Image], list[Image.Image]]],
    args: argparse.Namespace,
) -> dict:
    """Evaluate one model over every chapter and return its result record."""
    resolved = ModelConfig(
        name=cfg.name,
        task=cfg.task,
        bubble_class=cfg.bubble_class,
        imgsz=cfg.imgsz if args.imgsz is None else args.imgsz,
        conf=cfg.conf if args.conf is None else args.conf,
        iou=cfg.iou if args.iou is None else args.iou,
        note=cfg.note,
        source=cfg.source,
        file=cfg.file,
        arch=cfg.arch,
    )
    apply_config(cfg, args)

    print(
        f"model={resolved.name} conf={resolved.conf} iou={resolved.iou} "
        f"imgsz={resolved.imgsz} class={resolved.bubble_class} device={DEVICE}"
    )

    # A checkpoint without a speech-bubble class cannot be a bubble counter;
    # record it as inapplicable rather than running useless inference.
    if cfg.bubble_class is None:
        print(f"  skipped: {cfg.note}")
        return {
            "model": resolved.name,
            "task": resolved.task,
            "applicable": False,
            "reason": cfg.note,
            "config": asdict(resolved),
            "sectioning": {"model": BOX_MODEL, "conf": BOX_CONF, "imgsz": BOX_IMGSZ},
            "chapters": [],
            "total_bubbles": None,
            "total_confidence": None,
        }

    chapter_results = []
    grand_total = 0
    all_confidences: list[float] = []
    for url, images, sections in chapters:
        total, confidences = count_bubbles(sections, debug=args.debug)
        grand_total += total
        all_confidences.extend(confidences)

        stats = confidence_stats(confidences)
        stats_text = ""
        if stats:
            stats_text = f"  conf min/mean/max={stats['min']:.2f}/{stats['mean']:.2f}/{stats['max']:.2f}"
        print(
            f"  {Path(chapter_pdf_name(url)).stem}: panels={len(images)} "
            f"sections={len(sections)} bubbles={total}{stats_text}"
        )

        chapter_results.append(
            {
                "url": url,
                "chapter": Path(chapter_pdf_name(url)).stem,
                "panels": len(images),
                "sections": len(sections),
                "bubbles": total,
                "confidence": stats,
            }
        )

    print(f"  TOTAL bubbles={grand_total}")

    return {
        "model": resolved.name,
        "task": resolved.task,
        "applicable": True,
        "config": asdict(resolved),
        "sectioning": {"model": BOX_MODEL, "conf": BOX_CONF, "imgsz": BOX_IMGSZ},
        "chapters": chapter_results,
        "total_bubbles": grand_total,
        "total_confidence": confidence_stats(all_confidences),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls", nargs="*", default=CHAPTERS, help="chapter URLs to evaluate")
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="only evaluate this model (filename in models/bin/); repeatable",
    )
    parser.add_argument("--conf", type=float, help="override SEG_CONF for every model")
    parser.add_argument("--iou", type=float, help="override SEG_IOU for every model")
    parser.add_argument("--imgsz", type=int, help="override SEG_IMGSZ for every model")
    parser.add_argument("--debug", action="store_true", help="save inference overlays to data/debug")
    args = parser.parse_args()

    model_configs = load_model_configs()
    selected = args.models or list(model_configs)
    unknown = [name for name in selected if name not in model_configs]
    if unknown:
        parser.error(f"unknown model(s): {', '.join(unknown)}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch any missing checkpoints -- including the fixed sectioner -- before
    # anything tries to load them, so a fresh checkout bootstraps itself.
    print("Ensuring model checkpoints exist...")
    for name in dict.fromkeys([*selected, BOX_MODEL]):
        cfg = model_configs.get(name)
        if cfg and cfg.bubble_class is not None:
            ensure_model_exists(cfg)

    # Panels are shared, and sectioning depends only on BOX_MODEL, so cut the
    # sections once per chapter and let every segmentation model reuse them.
    print("Loading chapters and sectioning...")
    chapters: list[tuple[str, list[Image.Image], list[Image.Image]]] = []
    for url in args.urls:
        images = load_images(url)
        sections = section_panel(images, debug=args.debug)
        print(f"  {Path(chapter_pdf_name(url)).stem}: panels={len(images)} sections={len(sections)}")
        chapters.append((url, images, sections))

    summary = []
    for name in selected:
        cfg = model_configs[name]
        record = evaluate(cfg, chapters, args)
        out_path = EVAL_DIR / f"{Path(name).stem}.json"
        out_path.write_text(json.dumps(record, indent=2))
        print(f"  wrote {out_path.relative_to(ROOT)}")
        summary.append(
            {
                "model": record["model"],
                "task": record["task"],
                "applicable": record["applicable"],
                "bubble_class": record["config"]["bubble_class"],
                "imgsz": record["config"]["imgsz"],
                "conf": record["config"]["conf"],
                "iou": record["config"]["iou"],
                "total_bubbles": record["total_bubbles"],
                "chapters": [
                    {"chapter": c["chapter"], "bubbles": c["bubbles"], "confidence": c["confidence"]}
                    for c in record["chapters"]
                ],
            }
        )

    (EVAL_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {EVAL_DIR.relative_to(ROOT)}/summary.json")


if __name__ == "__main__":
    main()
