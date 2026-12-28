"""Shared valid-image-pixel mask for semantic-sky fallbacks."""
from __future__ import annotations

import cv2
import numpy as np


def valid_pixel_mask(rgb: np.ndarray) -> np.ndarray:
    """Return 0/255 where any channel is greater than one.

    Keep the original NumPy conversion for nonstandard depths and channels.
    """
    if (rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3
            and rgb.shape[0] > 0 and rgb.shape[1] > 0):
        return cv2.bitwise_not(cv2.inRange(rgb, (0, 0, 0), (1, 1, 1)))
    return ((rgb.max(axis=2) > 1) * 255).astype(np.uint8)
