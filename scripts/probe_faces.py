"""One-off: Haar hit rate across every fixture clip at 320x180."""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASCADE = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))


def frames(path: Path) -> np.ndarray:
    width, height = 320, 180
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-vf", f"scale={width}:{height}:flags=bilinear,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    count = len(raw) // frame_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape((count, height, width, 3))


def main() -> None:
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    missed = 0
    checked = 0
    multi = 0
    for clip in manifest["clips"]:
        pixels = frames(ROOT / "fixtures" / clip["file"])
        hits = 0
        samples = list(range(0, len(pixels), 24))
        for index in samples:
            gray = cv2.cvtColor(pixels[index], cv2.COLOR_RGB2GRAY)
            found = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            checked += 1
            if len(found) == 0:
                missed += 1
            else:
                hits += 1
                if len(found) > 1:
                    multi += 1
        print(f"{clip['id']} frames {len(pixels)} sampled {len(samples)} hits {hits}")
    print(f"checked {checked} missed {missed} multi {multi}")


if __name__ == "__main__":
    main()
