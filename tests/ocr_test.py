from ocrmac import ocrmac
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent

for i in range(100):
    CROP = ROOT / "data" / "crops" / f"{i}.png"

    # subprocess.run(["kitten", "icat", str(CROP)])

    result = ocrmac.OCR(
        image=str(CROP),
        recognition_level="accurate",
        language_preference=["ko-KR"]
    ).recognize()
    print(result)
