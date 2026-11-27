"""Whole-frame difference at a cut.

The picture score looks at the two frames a viewer would see meet: the last
frame that stays before the outgoing cut, and the first frame that stays at
the incoming cut. Both are the whole frame, scaled down. Nothing here looks
for a face. The audio search reports the numbers and does not change its
ranking. The picture search reports the same numbers and does not order by them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from video_transition.media import MediaError

FRAME_WIDTH = 160
FRAME_HEIGHT = 90
# 11x11 Gaussian, sigma 1.5, is the window from Wang et al., SSIM (2004).
_SSIM_SIZE = 11
_SSIM_SIGMA = 1.5
_SSIM_L = 255.0
_SSIM_K1 = 0.01
_SSIM_K2 = 0.03
# Rec. 709 luma. The sample recordings are 1080p.
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

VISUAL_DESCRIPTION = (
    "160x90 whole frame, bilinear, no face crop; "
    "the last frame before the outgoing cut against the first frame at the "
    "incoming cut; mean absolute RGB difference on a 0-255 scale and Rec. 709 "
    "luma SSIM with an 11x11 Gaussian window, sigma 1.5; "
    "scores.visual is 1 minus SSIM, lower is more alike; not used for rank"
)


def read_downscaled_video(
    path: Path,
    through_frame: int,
    *,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> np.ndarray:
    """Frames 0 through `through_frame`, inclusive, as RGB of the given size.

    The default size is the 160x90 whole-frame measurement. Face detection
    asks for 320x180. One ffmpeg decode from the start of the file, scaled
    while decoding. If the file ends sooner, the array is shorter. Frame i
    is index i.
    """
    if width < 1 or height < 1:
        raise MediaError(f"frame size {width}x{height} is not usable")
    if through_frame < 0:
        raise MediaError(f"frame {through_frame} is before the start of the file")
    frame_bytes = width * height * 3
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        f"scale={width}:{height}:flags=bilinear,format=rgb24",
        "-frames:v",
        str(through_frame + 1),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as exc:
        raise MediaError(
            "Could not run ffmpeg. Install FFmpeg and make sure ffmpeg is on PATH. "
            "See the setup section in README.md."
        ) from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        detail = detail or f"exit code {proc.returncode}"
        raise MediaError(f"ffmpeg could not read the video from {path}: {detail}")
    raw = proc.stdout
    if len(raw) < frame_bytes or len(raw) % frame_bytes != 0:
        raise MediaError(
            f"ffmpeg returned {len(raw)} bytes of video from {path}, "
            f"which is not a whole number of {width}x{height} frames"
        )
    count = len(raw) // frame_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape((count, height, width, 3))


def compare_frames(outgoing: np.ndarray, incoming: np.ndarray) -> dict:
    """Mean absolute RGB difference and luma SSIM of two 160x90 frames.

    `visual` is 1 - SSIM, so a lower number is a more similar pair. Identical
    frames score 0. The value is not calibrated and is not a probability.
    """
    _check_frame(outgoing)
    _check_frame(incoming)
    return compare_images(outgoing, incoming)


def compare_images(left: np.ndarray, right: np.ndarray) -> dict:
    """Same difference and SSIM as `compare_frames`, for any matching RGB pair.

    Both images must be uint8 RGB and at least 11 pixels on a side, which is
    the SSIM window. The whole-frame path uses 160x90. The face crop uses 64x64.
    """
    if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
        raise MediaError(
            f"the two pictures must be the same RGB shape, got {left.shape} and {right.shape}"
        )
    if left.dtype != np.uint8 or min(left.shape[0], left.shape[1]) < _SSIM_SIZE:
        raise MediaError(
            f"a picture must be uint8 RGB and at least {_SSIM_SIZE} pixels on a side, "
            f"got {left.dtype} {left.shape}"
        )
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16))
    mad = float(difference.mean())
    ssim = _ssim(_luma(left), _luma(right))
    visual = min(1.0, max(0.0, 1.0 - ssim))
    return {
        "mean_abs_diff": round(mad, 3),
        "ssim": round(ssim, 4),
        "visual": round(visual, 4),
    }


def _check_frame(frame: np.ndarray) -> None:
    expected = (FRAME_HEIGHT, FRAME_WIDTH, 3)
    if frame.shape != expected or frame.dtype != np.uint8:
        raise MediaError(
            f"a downscaled frame must be uint8 {expected}, got {frame.dtype} {frame.shape}"
        )


def _luma(frame: np.ndarray) -> np.ndarray:
    return frame.astype(np.float64) @ _LUMA


def _ssim(left: np.ndarray, right: np.ndarray) -> float:
    kernel = _gaussian_kernel(_SSIM_SIZE, _SSIM_SIGMA)
    mu_left = _blur(left, kernel)
    mu_right = _blur(right, kernel)
    left_sq = _blur(left * left, kernel)
    right_sq = _blur(right * right, kernel)
    cross = _blur(left * right, kernel)
    var_left = np.maximum(left_sq - mu_left * mu_left, 0.0)
    var_right = np.maximum(right_sq - mu_right * mu_right, 0.0)
    cov = cross - mu_left * mu_right
    c1 = (_SSIM_K1 * _SSIM_L) ** 2
    c2 = (_SSIM_K2 * _SSIM_L) ** 2
    numerator = (2.0 * mu_left * mu_right + c1) * (2.0 * cov + c2)
    denominator = (mu_left * mu_left + mu_right * mu_right + c1) * (var_left + var_right + c2)
    return float((numerator / denominator).mean())


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    offset = np.arange(size) - size // 2
    kernel = np.exp(-0.5 * (offset / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def _blur(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Separable convolution with the kernel reflected at the edges."""
    pad = kernel.size // 2
    horizontal = np.pad(image, ((0, 0), (pad, pad)), mode="reflect")
    blurred = sum(kernel[i] * horizontal[:, i : i + image.shape[1]] for i in range(kernel.size))
    vertical = np.pad(blurred, ((pad, pad), (0, 0)), mode="reflect")
    return sum(kernel[i] * vertical[i : i + image.shape[0], :] for i in range(kernel.size))
