"""Compact-star reduction using only the signed original/continuum pair."""
from __future__ import annotations

import cv2
import numpy as np


# Includes the widest stellar guard and every local filter used to build it.
PAIRED_STAR_HALO = 40

_LUMA = np.array([[.2126, .7152, .0722]], np.float32)


def _smoothstep(value):
    x = np.clip(value, 0, 1)
    return x*x*(3-2*x)


def _spread(field, radius):
    return cv2.dilate(field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))


def reduce_paired_stars(residual, original_rgb, amount, *, weight, step=1, dense_field=False,
                        attenuation_only=False, protect_landmarks=False):
    """Reduce positive RGB wings and cores only where the residual has a PSF.

    The result is still a signed residual. All original negative residuals
    and unclassified signal are retained. The render may add it to any
    enhanced version of the continuum without changing the classification.
    """
    if amount <= 0 or not np.any(weight > 0):
        return np.zeros(weight.shape, np.float32) if attenuation_only else residual

    step = max(1., float(step))
    luma = cv2.transform(residual, _LUMA)
    peak = cv2.GaussianBlur(luma, (0, 0), max(.47, .60/step))
    core = cv2.GaussianBlur(luma, (0, 0), max(.7, 1.5/step))
    surroundings = cv2.GaussianBlur(luma, (0, 0), max(1.3, 4.8/step))
    contrast = peak-surroundings
    noise = cv2.GaussianBlur(np.abs(luma-peak), (0, 0), max(2., 7./step))
    floor = np.maximum(.0035 if dense_field else .005, (1.65 if dense_field else 4.0)*noise)
    # Both axes must bend around a local maximum. This leaves long filaments
    # and broad shifts from imperfect starless subtraction in the residual.
    xx = -cv2.Sobel(core, cv2.CV_32F, 2, 0, ksize=3)
    yy = -cv2.Sobel(core, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(core, cv2.CV_32F, 1, 1, ksize=3)
    anisotropy = cv2.magnitude(xx-yy, 2*xy)
    roundness = (xx+yy-anisotropy)/np.maximum(xx+yy+anisotropy, 1e-6)
    concentration = (peak-core)/np.maximum(contrast, 1e-6)
    maxima = (peak >= _spread(peak, 1)) & (contrast > floor) & (peak > floor)
    if dense_field:
        seed = (_smoothstep((contrast/floor-.89)/.45) * _smoothstep((roundness-.01)/.14) *
                _smoothstep((concentration-.025)/.10) * maxima)
    else:
        seed = (_smoothstep((contrast/floor-1)/1.1) * _smoothstep((roundness-.13)/.32) *
                _smoothstep((concentration-.082)/.16) * maxima)
    if not np.any(seed):
        return np.zeros(weight.shape, np.float32) if attenuation_only else residual

    zone = cv2.GaussianBlur(_spread(seed, max(1, round(6/step))), (0, 0), max(.5, 1.3/step))
    # Bright stars, including strongly colored/clipped ones, keep their full
    # original PSF. The guard reads the pair itself, so diffuse highlights
    # or exposure settings cannot change which stars are protected.
    brightness = original_rgb.max(axis=2)
    measured_peak = residual.max(axis=2)
    if dense_field:
        bright = _smoothstep((brightness-.66)/.17) * _smoothstep((measured_peak-.265)/.23)
    else:
        bright = _smoothstep((brightness-.52)/.15) * _smoothstep((measured_peak-.19)/.15)
    if protect_landmarks:
        bright = np.maximum(bright, _smoothstep((brightness-.52)/.17) *
                            _smoothstep((measured_peak-.16)/.17))
    radius = 10 if dense_field else 19
    protect = cv2.GaussianBlur(_spread(bright, max(1, round(radius/step))), (0, 0), max(.5, 1.8/step))
    # Use a common RGB factor on positive signal so warm and cool stars
    # retain their color. A gentle knee on the faintest wings keeps the
    # subtraction above the observed continuum in every positive channel.
    amplitude = _spread(np.where(maxima, peak, 0), max(1, round(8/step)))
    shoulder = 1-_smoothstep((luma/np.maximum(amplitude, .005)-.28)/.63)
    support = _smoothstep((luma-.001)/np.maximum(floor*.6, .002))
    profile = (.96+.03*shoulder) if dense_field else (.55+.23*shoulder)
    if protect_landmarks:
        profile = .30+.50*shoulder
    attenuation = amount*weight*zone*(1-protect)*support*profile
    if attenuation_only:
        return attenuation
    return residual - np.maximum(residual, 0)*attenuation[..., None]
