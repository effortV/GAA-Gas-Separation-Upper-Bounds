"""Minimal pure-NumPy linear and logarithmic pixel-to-physical axis calibration (Section 2.2)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AxisCalibration:
    """Affine calibration mapping pixel coordinate px -> physical value (or log10 value)."""

    slope: float
    intercept: float
    log_scale: bool = False
    r_squared: float = 1.0


def fit_axis_calibration(
    pixel_coords: np.ndarray,
    tick_values: np.ndarray,
    log_scale: bool = False,
) -> AxisCalibration:
    """Fit least-squares affine transform from axis tick pixel coordinates to physical values."""
    px = np.asarray(pixel_coords, dtype=float)
    vals = np.asarray(tick_values, dtype=float)
    if px.size < 2 or px.size != vals.size:
        raise ValueError("Need at least two paired (pixel, tick_value) points.")
    if log_scale:
        if np.any(vals <= 0):
            raise ValueError("Logarithmic axis ticks must be strictly positive.")
        y = np.log10(vals)
    else:
        y = vals
    slope, intercept = np.polyfit(px, y, 1)
    y_hat = slope * px + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return AxisCalibration(slope=float(slope), intercept=float(intercept), log_scale=log_scale, r_squared=r2)


def pixels_to_physical(pixel_coords: np.ndarray, cal: AxisCalibration) -> np.ndarray:
    """Convert marker pixel coordinates to physical values: a*px+b (linear) or 10**(a*px+b) (log)."""
    px = np.asarray(pixel_coords, dtype=float)
    lin = cal.slope * px + cal.intercept
    return np.power(10.0, lin) if cal.log_scale else lin
