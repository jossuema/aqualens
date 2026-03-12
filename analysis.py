"""
analysis.py — Pure OpenCV helper functions for fast fish-density estimation.

All functions are stateless and fully typed.  They implement the "Phase 1"
heuristics: convert to grayscale, apply a Median Blur, threshold, find
contours, and score each frame based on contour geometry that is more
likely to be a fish than a bubble.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Frame = NDArray[np.uint8]       # H×W×3 BGR image
GrayFrame = NDArray[np.uint8]   # H×W single-channel image
Mask = NDArray[np.uint8]        # H×W binary mask (0 or 255)
Polygon = NDArray[np.int32]     # N×1×2 polygon vertices


# ---------------------------------------------------------------------------
# Constants (tuneable defaults)
# ---------------------------------------------------------------------------
_MEDIAN_KSIZE: int = 7          # Median blur kernel size (must be odd)
_THRESH_BLOCK: int = 35         # Adaptive threshold block size
_THRESH_C: int = 10             # Adaptive threshold constant
_MIN_CONTOUR_AREA: int = 120    # Minimum area to consider (filters tiny bubbles)
_MAX_CONTOUR_AREA: int = 50_000 # Maximum area (filters huge noise blobs)
_MIN_ASPECT_RATIO: float = 1.8  # Min width/height — fish are elongated
_BUBBLE_CIRCULARITY: float = 0.80  # Circularity above this → likely a bubble


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_roi_mask(
    shape: tuple[int, int],
    polygon_points: list[tuple[int, int]],
) -> Mask:
    """Build a binary exclusion mask from a user-drawn polygon.

    Pixels *inside* the polygon are set to **0** (excluded).
    Pixels *outside* are set to **255** (included in analysis).

    Parameters
    ----------
    shape:
        (height, width) of the frame.
    polygon_points:
        List of (x, y) vertices defining the exclusion zone.

    Returns
    -------
    Mask
        Binary mask with the same spatial dimensions as the frame.
    """
    mask: Mask = np.full(shape, 255, dtype=np.uint8)
    if len(polygon_points) < 3:
        return mask  # Not enough points to form a polygon
    pts: Polygon = np.array(polygon_points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 0)
    return mask


def preprocess_frame(
    frame: Frame,
    roi_mask: Mask | None = None,
) -> GrayFrame:
    """Convert a BGR frame to a denoised grayscale image, applying an
    optional ROI exclusion mask.

    Parameters
    ----------
    frame:
        Input BGR image (H×W×3).
    roi_mask:
        Optional binary mask.  Pixels with value 0 are zeroed out in the
        result, effectively excluding them from downstream analysis.

    Returns
    -------
    GrayFrame
        Pre-processed single-channel image.
    """
    gray: GrayFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, _MEDIAN_KSIZE)
    if roi_mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=roi_mask)
    return gray


def estimate_fish_score(gray: GrayFrame) -> float:
    """Estimate a "fish suspicion score" from a pre-processed grayscale frame.

    The pipeline:
        1. Adaptive threshold → binary image highlighting bright/dark blobs.
        2. Find external contours.
        3. For each contour, compute area, aspect ratio, and circularity.
        4. Discard contours that are too small, too large, too circular
           (likely bubbles), or not elongated enough (likely not a fish).
        5. Sum the areas of qualifying contours as the score.

    A higher score means the frame likely contains more (or larger) fish.

    Parameters
    ----------
    gray:
        Pre-processed single-channel image.

    Returns
    -------
    float
        Non-negative suspicion score.
    """
    # Adaptive threshold to handle uneven underwater lighting
    binary: GrayFrame = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        _THRESH_BLOCK,
        _THRESH_C,
    )

    # Morphological close to merge nearby blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )

    score: float = 0.0

    for cnt in contours:
        area: float = cv2.contourArea(cnt)

        # ---- Area filter ----
        if area < _MIN_CONTOUR_AREA or area > _MAX_CONTOUR_AREA:
            continue

        # ---- Bounding-rect aspect ratio ----
        _, _, w, h = cv2.boundingRect(cnt)
        if h == 0:
            continue
        aspect: float = w / h if w > h else h / w  # always >= 1

        # ---- Circularity filter (bubble rejection) ----
        perimeter: float = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity: float = 4.0 * np.pi * area / (perimeter * perimeter)

        if circularity > _BUBBLE_CIRCULARITY:
            continue  # Too round → probably a bubble

        # ---- Elongation check ----
        if aspect < _MIN_ASPECT_RATIO:
            continue  # Not elongated enough for a fish

        score += area

    return score


def draw_score_overlay(
    frame: Frame,
    score: float,
    frame_idx: int,
) -> Frame:
    """Draw the fish-suspicion score on a frame copy (non-destructive).

    Parameters
    ----------
    frame:
        Original BGR frame.
    score:
        Fish suspicion score to display.
    frame_idx:
        Frame index for context.

    Returns
    -------
    Frame
        A copy of the frame with text overlay.
    """
    vis: Frame = frame.copy()
    text = f"Frame {frame_idx}  |  Score: {score:.0f}"
    cv2.putText(
        vis, text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA,
    )
    return vis
