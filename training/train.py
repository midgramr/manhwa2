"""Fine-tune the speech-bubble segmentation model on the Roboflow dataset."""

from pathlib import Path

import typer
from ultralytics import YOLO

from manhwa2.config import MODELS_BIN_DIR, ROOT

DATASET = ROOT / "training" / "dataset" / "data.yaml"
RUNS_DIR = ROOT / "training" / "runs"

app = typer.Typer()


@app.command()
def main(
    model: Path = typer.Option(
        MODELS_BIN_DIR / "speech-bubble-seg.pt",
        help="Checkpoint to fine-tune.",
    ),
    name: str = typer.Option("speech-bubble-seg", help="Run name under training/runs."),
) -> None:
    """Fine-tune MODEL for 100 epochs at 640px on MPS and write the run to training/runs."""
    # batch=-1 (auto) is CUDA-only; on MPS Ultralytics falls back to 16, which OOMs
    # the 18 GB box, so cap at the largest batch that fits the Metal allocator.
    YOLO(str(model)).train(
        data=str(DATASET),
        epochs=100,
        imgsz=640,
        patience=20,
        batch=8,
        device="mps",
        project=str(RUNS_DIR),
        name=name,
    )


if __name__ == "__main__":
    app()
