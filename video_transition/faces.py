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

import math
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
# Median of this many detections on the kept side of the cut. Five frames is
# about 0.2 s, enough to settle Haar jitter and short enough to stay on one
# side of the join.
HEAD_SMOOTH = 5
_MIN_FACE = 30

FACE_DESCRIPTION = (
    "OpenCV 4 Haar frontal face (haarcascade_frontalface_default) on a "
    "320x180 frame; largest box if several are found; each box padded by "
    "25 percent of its size and resized to 64x64; mean absolute RGB "
    "difference and Rec. 709 luma SSIM on that crop; scores.face is 1 minus "
    "SSIM; a frame with no face leaves the face numbers unmeasured; "
    "not used for rank"
)

HEAD_DESCRIPTION = (
    "head position from the same Haar boxes, median of up to 5 frames on the "
    "kept side of the join (backward from the last outgoing frame, forward "
    "from the first incoming frame); center shift and size change divided by "
    "the mean face size, so 1 is one face-width; head_jump is the hypotenuse "
    "of those two and is not a rank; shared crop applies the smoothed outgoing "
    "box to both frames, then the same 64x64 difference and SSIM; a missing "
    "box leaves that part unmeasured; not used for rank"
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


def measure_head(frames: np.ndarray, outgoing_index: int, incoming_index: int) -> dict:
    """How far the head moved between two frame indices.

    Each side uses the median box of up to five frames that stay on that side
    of the join, so one jittery detection does not become a jump. The shift
    and the size change are divided by the mean face size. The shared crop
    puts the outgoing box on both frames, so a move shows up as a difference
    instead of being cropped away.
    """
    out_box = _smooth_box(frames, outgoing_index, -1)
    in_box = _smooth_box(frames, incoming_index, 1)
    result = {
        "head_dx": None,
        "head_dy": None,
        "head_shift": None,
        "head_scale": None,
        "head_jump": None,
        "shared_mean_abs_diff": None,
        "shared_ssim": None,
        "shared_visual": None,
        "outgoing_box": _box_list(out_box),
        "incoming_box": _box_list(in_box),
        "missing": None,
    }
    missing = []
    if out_box is None:
        missing.append("outgoing")
    if in_box is None:
        missing.append("incoming")
    if missing:
        result["missing"] = missing
    if out_box is not None and in_box is not None:
        result.update(_displacement(out_box, in_box))
    if (
        out_box is not None
        and out_box[2] >= 1
        and out_box[3] >= 1
        and 0 <= incoming_index < len(frames)
        and 0 <= outgoing_index < len(frames)
    ):
        shared = compare_images(_crop(frames[outgoing_index], out_box), _crop(frames[incoming_index], out_box))
        result["shared_mean_abs_diff"] = shared["mean_abs_diff"]
        result["shared_ssim"] = shared["ssim"]
        result["shared_visual"] = shared["visual"]
    return result


def _displacement(out_box: tuple[int, int, int, int], in_box: tuple[int, int, int, int]) -> dict:
    """Center shift and size change, each in units of the mean face size."""
    out_side = math.sqrt(out_box[2] * out_box[3])
    in_side = math.sqrt(in_box[2] * in_box[3])
    mean_side = (out_side + in_side) / 2
    if mean_side <= 0:
        return {}
    dx = ((in_box[0] + in_box[2] / 2) - (out_box[0] + out_box[2] / 2)) / mean_side
    dy = ((in_box[1] + in_box[3] / 2) - (out_box[1] + out_box[3] / 2)) / mean_side
    shift = math.hypot(dx, dy)
    scale = abs(in_side - out_side) / mean_side
    return {
        "head_dx": round(dx, 4),
        "head_dy": round(dy, 4),
        "head_shift": round(shift, 4),
        "head_scale": round(scale, 4),
        "head_jump": round(math.hypot(shift, scale), 4),
    }


def _smooth_box(frames: np.ndarray, index: int, direction: int) -> tuple[int, int, int, int] | None:
    """Median box walking `direction` from `index`, staying on that side."""
    boxes = []
    for step in range(HEAD_SMOOTH):
        frame_index = index + direction * step
        if frame_index < 0 or frame_index >= len(frames):
            continue
        box = largest_face(frames[frame_index])
        if box is not None:
            boxes.append(box)
    if not boxes:
        return None
    stacked = np.median(np.array(boxes, dtype=np.float64), axis=0)
    return tuple(int(round(value)) for value in stacked)  # type: ignore[return-value]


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
