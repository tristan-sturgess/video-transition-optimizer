"""Expression and head pose at a cut.

MediaPipe Face Landmarker reads the two frames that meet. Blendshape deltas
become three scores: gaze, mouth, and the rest of the expression. The face
transformation matrix becomes the head score. None of them change the audio
rank. The picture search orders by a provisional sum of the four scores.
That sum is not computed here.

The model file is downloaded on first use into the user cache, outside this
repository and outside samples/.
"""

from __future__ import annotations

import math
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from video_transition.media import MediaError

# 320x180 is one sixth of 1920x1080. The landmarker reads this size.
FACE_WIDTH = 320
FACE_HEIGHT = 180
# Both references are uncalibrated. 15 degrees sits next to the largest
# one-second turn in the fixture clips, 16.6 degrees on
# semantic-similarity-uh-before-example. 3.5 is the largest one-second
# translation in those clips, 3.4 on semantic-similarity-aside-vectors.
# The noisiest adjacent step in the set is a translation of 1.2.
ROTATION_REFERENCE_DEG = 15.0
TRANSLATION_REFERENCE = 3.5
WEIGHT = 1.0

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

GAZE = (
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
)
MOUTH = (
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
)
EXPRESSION = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "noseSneerLeft",
    "noseSneerRight",
)
COEFFICIENTS = GAZE + MOUTH + EXPRESSION

EXPRESSION_DESCRIPTION = (
    "MediaPipe Face Landmarker blendshapes on a 320x180 frame, each frame "
    "detected on its own; delta is incoming minus outgoing; "
    "scores.gaze, scores.mouth, and scores.expression are "
    "1 - exp(-sum(weight * delta^2)) with weight 1; "
    "gaze is the 8 eyeLook coefficients; "
    "mouth is the 23 mouth coefficients plus jawForward, jawLeft, jawOpen, "
    "and jawRight; expression is brows, blink, squint, eyeWide, cheeks, and "
    "nose sneer; _neutral is excluded; a missing face leaves the scores "
    "unmeasured; not used for rank"
)

POSE_DESCRIPTION = (
    "Face Landmarker 4x4 transformation matrix; rotation_delta_deg is the "
    "angle between the two rotations; translation_delta is the distance "
    "between the two translations in the matrix units; scores.head is "
    f"1 - exp(-(rotation/{ROTATION_REFERENCE_DEG:g})^2 - "
    f"(translation/{TRANSLATION_REFERENCE:g})^2); the references are "
    "uncalibrated; a missing face leaves the score unmeasured; not used for rank"
)

_LANDMARKER = None


def model_path() -> Path:
    """Where the landmarker file is kept. Not in the repository."""
    return Path.home() / ".cache" / "video-transition" / "face_landmarker.task"


def ensure_model() -> Path:
    """Download the landmarker once. A later call reuses the file."""
    path = model_path()
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".download")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "video-transition"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    except (OSError, urllib.error.URLError) as exc:
        temporary.unlink(missing_ok=True)
        raise MediaError(
            f"Could not download the face landmarker model from {MODEL_URL} to {path}: {exc}"
        ) from exc
    if not temporary.is_file() or temporary.stat().st_size < 1_000_000:
        temporary.unlink(missing_ok=True)
        raise MediaError(f"the face landmarker download to {path} is incomplete")
    temporary.replace(path)
    return path


def group_score(deltas: dict[str, float], names: tuple[str, ...]) -> float | None:
    """Normalized weighted sum of squared deltas. One large delta raises it.

    Every weight is 1. Quiet coefficients add almost nothing, so a larger
    group does not shrink a real change. The result is in 0..1. A coefficient
    that was not measured makes the whole group unmeasured.
    """
    total = 0.0
    for name in names:
        if name not in deltas:
            return None
        total += WEIGHT * deltas[name] ** 2
    return round(1.0 - math.exp(-total), 4)


def pose_delta(outgoing: np.ndarray, incoming: np.ndarray) -> dict:
    """Rotation angle, translation distance, and the head score.

    Each matrix is 4x4. The upper 3x3 is turned into a rotation, and the last
    column is the translation. The references are provisional.
    """
    rotation_out, translation_out = _rigid(outgoing)
    rotation_in, translation_in = _rigid(incoming)
    relative = rotation_in @ rotation_out.T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.degrees(math.acos(cosine))
    if angle < 1e-6:
        angle = 0.0
    translation = float(np.linalg.norm(translation_in - translation_out))
    score = 1.0 - math.exp(
        -((angle / ROTATION_REFERENCE_DEG) ** 2 + (translation / TRANSLATION_REFERENCE) ** 2)
    )
    return {
        "rotation_delta_deg": round(angle, 4),
        "translation_delta": round(translation, 4),
        "head": round(score, 4),
    }


def compare_faces(
    outgoing: np.ndarray, incoming: np.ndarray, detail: tuple[str, ...] = ()
) -> dict:
    """Scores for two 320x180 RGB frames. Missing faces stay null."""
    _check_frame(outgoing)
    _check_frame(incoming)
    return score_faces(_read_face(outgoing), _read_face(incoming), detail)


def score_faces(
    outgoing: dict | None, incoming: dict | None, detail: tuple[str, ...] = ()
) -> dict:
    """Same scores as `compare_faces`, from faces `_read_face` already returned.

    `None` means that frame had no face. A delta is the incoming value minus
    the outgoing value.
    """
    result = _empty()
    missing = []
    if outgoing is None:
        missing.append("outgoing")
    if incoming is None:
        missing.append("incoming")
    if outgoing is not None:
        result["outgoing_landmark_box"] = outgoing["box"]
    if incoming is not None:
        result["incoming_landmark_box"] = incoming["box"]
    if missing:
        result["missing"] = missing
        return result
    assert outgoing is not None and incoming is not None
    deltas = {
        name: incoming["blendshapes"][name] - outgoing["blendshapes"][name]
        for name in COEFFICIENTS
        if name in outgoing["blendshapes"] and name in incoming["blendshapes"]
    }
    absent = [name for name in COEFFICIENTS if name not in deltas]
    result["missing_coefficients"] = absent
    result["gaze"] = group_score(deltas, GAZE)
    result["mouth"] = group_score(deltas, MOUTH)
    result["expression"] = group_score(deltas, EXPRESSION)
    if outgoing["matrix"] is not None and incoming["matrix"] is not None:
        result.update(pose_delta(outgoing["matrix"], incoming["matrix"]))
    else:
        result["missing_pose"] = True
    if "blendshapes" in detail:
        result["blendshapes"] = {
            "outgoing": _round_map(outgoing["blendshapes"]),
            "incoming": _round_map(incoming["blendshapes"]),
            "deltas": _round_map(deltas),
        }
    if "landmarks" in detail:
        result["landmarks"] = {
            "outgoing": outgoing["landmarks"],
            "incoming": incoming["landmarks"],
        }
    return result


def _empty() -> dict:
    return {
        "gaze": None,
        "mouth": None,
        "expression": None,
        "head": None,
        "rotation_delta_deg": None,
        "translation_delta": None,
        "outgoing_landmark_box": None,
        "incoming_landmark_box": None,
        "missing": None,
        "missing_coefficients": [],
        "missing_pose": False,
    }


def _read_face(frame: np.ndarray) -> dict | None:
    """One face, or None. Blendshapes are keyed by the canonical names."""
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
    detected = _landmarker().detect(image)
    if not detected.face_landmarks:
        return None
    points = detected.face_landmarks[0]
    landmarks = [
        [round(float(point.x), 5), round(float(point.y), 5), round(float(point.z), 5)]
        for point in points
    ]
    blendshapes: dict[str, float] = {}
    if detected.face_blendshapes:
        for category in detected.face_blendshapes[0]:
            name = _canonical_name(category.index, category.category_name)
            if name in _COEFFICIENT_SET:
                blendshapes[name] = float(category.score)
    matrix = None
    if detected.facial_transformation_matrixes:
        matrix = np.array(detected.facial_transformation_matrixes[0], dtype=np.float64, copy=True)
    return {
        "blendshapes": blendshapes,
        "landmarks": landmarks,
        "matrix": matrix,
        "box": _box(landmarks, frame.shape[1], frame.shape[0]),
    }


def _landmarker():
    global _LANDMARKER
    if _LANDMARKER is not None:
        return _LANDMARKER
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise MediaError(
            "MediaPipe is not installed. Run uv sync from the repository. "
            "See the setup section in README.md."
        ) from exc
    path = ensure_model()
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    _LANDMARKER = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    return _LANDMARKER


def _canonical_name(index: int | None, category_name: str | None) -> str:
    if index is not None and index in _BY_INDEX:
        return _BY_INDEX[index]
    return category_name or ""


def _box(landmarks: list[list[float]], width: int, height: int) -> list[int]:
    xs = [point[0] * width for point in landmarks]
    ys = [point[1] * height for point in landmarks]
    x0 = max(0, math.floor(min(xs)))
    y0 = max(0, math.floor(min(ys)))
    x1 = min(width, math.ceil(max(xs)))
    y1 = min(height, math.ceil(max(ys)))
    return [x0, y0, max(0, x1 - x0), max(0, y1 - y0)]


def _rigid(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if matrix.shape != (4, 4):
        raise MediaError(f"a face matrix must be 4x4, got {matrix.shape}")
    block = matrix[:3, :3]
    translation = matrix[:3, 3].copy()
    u_factor, _, vt = np.linalg.svd(block)
    rotation = u_factor @ vt
    if np.linalg.det(rotation) < 0:
        u_factor = u_factor.copy()
        u_factor[:, -1] *= -1
        rotation = u_factor @ vt
    return rotation, translation


def _round_map(values: dict[str, float]) -> dict[str, float]:
    return {name: round(float(values[name]), 4) for name in sorted(values)}


def _check_frame(frame: np.ndarray) -> None:
    expected = (FACE_HEIGHT, FACE_WIDTH, 3)
    if frame.shape != expected or frame.dtype != np.uint8:
        raise MediaError(
            f"a face frame must be uint8 {expected}, got {frame.dtype} {frame.shape}"
        )


def _index_names() -> dict[int, str]:
    """Blendshape index to the camelCase name the model uses. Neutral is 0."""
    names = {
        "eyeLookUpLeft": 17,
        "eyeLookUpRight": 18,
        "eyeLookDownLeft": 11,
        "eyeLookDownRight": 12,
        "eyeLookInLeft": 13,
        "eyeLookInRight": 14,
        "eyeLookOutLeft": 15,
        "eyeLookOutRight": 16,
        "jawForward": 23,
        "jawLeft": 24,
        "jawOpen": 25,
        "jawRight": 26,
        "mouthClose": 27,
        "mouthDimpleLeft": 28,
        "mouthDimpleRight": 29,
        "mouthFrownLeft": 30,
        "mouthFrownRight": 31,
        "mouthFunnel": 32,
        "mouthLeft": 33,
        "mouthLowerDownLeft": 34,
        "mouthLowerDownRight": 35,
        "mouthPressLeft": 36,
        "mouthPressRight": 37,
        "mouthPucker": 38,
        "mouthRight": 39,
        "mouthRollLower": 40,
        "mouthRollUpper": 41,
        "mouthShrugLower": 42,
        "mouthShrugUpper": 43,
        "mouthSmileLeft": 44,
        "mouthSmileRight": 45,
        "mouthStretchLeft": 46,
        "mouthStretchRight": 47,
        "mouthUpperUpLeft": 48,
        "mouthUpperUpRight": 49,
        "browDownLeft": 1,
        "browDownRight": 2,
        "browInnerUp": 3,
        "browOuterUpLeft": 4,
        "browOuterUpRight": 5,
        "cheekPuff": 6,
        "cheekSquintLeft": 7,
        "cheekSquintRight": 8,
        "eyeBlinkLeft": 9,
        "eyeBlinkRight": 10,
        "eyeSquintLeft": 19,
        "eyeSquintRight": 20,
        "eyeWideLeft": 21,
        "eyeWideRight": 22,
        "noseSneerLeft": 50,
        "noseSneerRight": 51,
    }
    return {index: name for name, index in names.items()}


_BY_INDEX = _index_names()
_COEFFICIENT_SET = set(COEFFICIENTS)
if set(_BY_INDEX.values()) != _COEFFICIENT_SET:
    raise RuntimeError("blendshape indexes do not match the scored coefficients")
