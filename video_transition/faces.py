"""Face-region difference at a cut.

A frontal-face detector crops the head out of each of the two frames at the
join. Difference and SSIM are then the same measures as the whole frame, on
that crop. There are no landmarks, no pose, and no motion. The numbers sit
beside the audio score and do not change the ranking.

The detector is OpenCV's bundled Haar cascade. It is the lightest option that
finds the face on these talking-head recordings without a separate model
download. OpenCV 5 dropped the cascade files, so the dependency stays on
OpenCV 4.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from video_transition.frames import compare_images
from video_transition.media import MediaError

# 320x180 is one sixth of 1920x1080. On the fixture clips the Haar detector
# finds one face at this size and misses some of them at 160x90.
FACE_WIDTH = 320
FACE_HEIGHT = 180
# Both crops are resized to this square so the two faces can be compared
# even when the detected boxes differ in size.
FACE_CROP = 64
# Haar boxes sit on the skin. This fraction of the box is added on every side
# so a slightly different box still covers the same head.
FACE_PAD = 0.25
_MIN_FACE = 30

FACE_DESCRIPTION = (
    "OpenCV 4 Haar frontal face (haarcascade_frontalface_default) on a "
    "320x180 frame; largest box if several are found; each box padded by "
    "25 percent of its size and resized to 64x64; mean absolute RGB "
    "difference and Rec. 709 luma SSIM on that crop; scores.face is 1 minus "
    "SSIM; a frame with no face leaves the face numbers unmeasured; "
    "not used for rank"
)

_CASCADE = None


def score_face_pair(outgoing: np.ndarray, incoming: np.ndarray) -> dict:
    """Face difference of two 320x180 RGB frames.

    Each frame is cropped to its own detection. The crops are resized to the
    same square, so a face that only moved is still compared as a face. If
    either frame has no face, the scores are null and `missing` says which side.
    """
    _check_face_frame(outgoing)
    _check_face_frame(incoming)
    out_box = largest_face(outgoing)
    in_box = largest_face(incoming)
    result = {
        "mean_abs_diff": None,
        "ssim": None,
        "visual": None,
        "outgoing_box": _box_list(out_box),
        "incoming_box": _box_list(in_box),
        "missing": None,
    }
    if out_box is None or in_box is None:
        missing = []
        if out_box is None:
            missing.append("outgoing")
        if in_box is None:
            missing.append("incoming")
        result["missing"] = missing
        return result
    out_crop = _crop(outgoing, out_box)
    in_crop = _crop(incoming, in_box)
    stats = compare_images(out_crop, in_crop)
    result["mean_abs_diff"] = stats["mean_abs_diff"]
    result["ssim"] = stats["ssim"]
    result["visual"] = stats["visual"]
    return result


def largest_face(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Largest frontal face as x, y, width, height. None when nothing is found."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    found = _cascade().detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(_MIN_FACE, _MIN_FACE),
    )
    if len(found) == 0:
        return None
    box = max(found, key=lambda item: int(item[2]) * int(item[3]))
    return int(box[0]), int(box[1]), int(box[2]), int(box[3])


def _cascade() -> cv2.CascadeClassifier:
    global _CASCADE
    if _CASCADE is None:
        path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        loaded = cv2.CascadeClassifier(path)
        if loaded.empty():
            raise MediaError(f"the face cascade could not be read from {path}")
        _CASCADE = loaded
    return _CASCADE


def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = box
    pad_x = int(round(width * FACE_PAD))
    pad_y = int(round(height * FACE_PAD))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(frame.shape[1], x + width + pad_x)
    y1 = min(frame.shape[0], y + height + pad_y)
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (FACE_CROP, FACE_CROP), interpolation=cv2.INTER_LINEAR)


def _check_face_frame(frame: np.ndarray) -> None:
    expected = (FACE_HEIGHT, FACE_WIDTH, 3)
    if frame.shape != expected or frame.dtype != np.uint8:
        raise MediaError(
            f"a face frame must be uint8 {expected}, got {frame.dtype} {frame.shape}"
        )


def _box_list(box: tuple[int, int, int, int] | None) -> list[int] | None:
    if box is None:
        return None
    return [box[0], box[1], box[2], box[3]]
