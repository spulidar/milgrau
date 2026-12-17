"""Shared constants and grid helpers for opt-in Level 1 diagnostics.

Kept as an acyclic leaf module so ``level1.cloud_mask``, ``level1.pbl_diagnostic``,
``viz.cloud_mask``, and ``viz.pbl`` share flag definitions and uniform vertical
rebinning utilities without circular imports.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

# Cloud-mask 2D detection quality bitmask (uint8)
BIT_MISSING_RCS: int = 1 << 0
BIT_SATURATED_PC: int = 1 << 1
BIT_INVALID_ATMOSPHERE: int = 1 << 2
BIT_OUTSIDE_SEARCH_REGION: int = 1 << 3
BIT_NONPOSITIVE_BASELINE: int = 1 << 4
BIT_ZERO_NOISE_SCALE: int = 1 << 5

# Cloud-mask 1D profile exclusion reason bitmask (uint8)
REASON_HIGH_CLOUD: int = 1 << 0
REASON_OPAQUE: int = 1 << 1
REASON_DILATED_NEIGHBOR: int = 1 << 2
REASON_UNSCREENED_PROFILE: int = 1 << 3
REASON_LOW_CLOUD: int = 1 << 4

# Cloud-mask and opacity state enums
CLOUD_UNSCREENED: int = -1
CLOUD_CLEAR: int = 0
CLOUD_DETECTED: int = 1
CLOUD_AEROSOL_OR_PBL: int = 2

OPACITY_INDETERMINATE: int = -1
OPACITY_NON_OPAQUE: int = 0
OPACITY_OPAQUE: int = 1

# PBL diagnostic per-profile quality bitmask (uint8)
PBL_BIT_MISSING_SIGNAL: int = 1 << 0
PBL_BIT_LOW_CONFIDENCE: int = 1 << 1
PBL_BIT_NEAR_LOWER_BOUND: int = 1 << 2
PBL_BIT_NEAR_UPPER_BOUND: int = 1 << 3
PBL_BIT_CLOUD_CAPPED: int = 1 << 4
PBL_BIT_ELEVATED_LAYER_PRESENT: int = 1 << 5


def altitude_meters_agl(ds: xr.Dataset, *, error_cls: type[Exception] = ValueError) -> np.ndarray:
    """Return 1D strictly increasing altitude grid in meters AGL."""
    if "altitude" not in ds.coords:
        raise error_cls("Level 1 dataset lacks altitude coordinate.")
    altitude = np.asarray(ds["altitude"].values, dtype=np.float64)
    if altitude.ndim != 1 or altitude.size < 2 or not np.all(np.isfinite(altitude)):
        raise error_cls("Level 1 altitude coordinate must be a finite 1D array with >= 2 bins.")
    units = str(ds["altitude"].attrs.get("units", ds.attrs.get("Altitude_units", "m"))).strip().lower()
    if units in {"km", "kilometer", "kilometers"}:
        altitude = altitude * 1000.0
    elif units not in {"", "m", "meter", "meters", "m agl", "m a.g.l."}:
        raise error_cls(f"Unsupported Level 1 altitude units: {units!r}.")
    if not np.all(np.diff(altitude) > 0.0):
        raise error_cls("Level 1 altitude coordinate must be strictly increasing.")
    return altitude


def rebin_factor_and_slice(
    altitude_m: np.ndarray,
    rebin_resolution_m: float,
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[int, int, float]:
    """Return ``(rebin_factor, usable_native_bins, native_dz_m)`` for uniform vertical rebinning."""
    diffs = np.diff(altitude_m)
    native_dz = float(np.median(diffs))
    if not np.isfinite(native_dz) or native_dz <= 0.0:
        raise error_cls("Cannot determine positive vertical bin spacing from altitude grid.")
    factor = max(1, int(round(float(rebin_resolution_m) / native_dz)))
    usable = (altitude_m.size // factor) * factor
    if usable < factor:
        raise error_cls(
            f"Altitude grid ({altitude_m.size} bins) is shorter than rebin factor {factor}."
        )
    return factor, usable, native_dz


def rebin_mean_with_support(
    values: np.ndarray,
    factor: int,
    min_valid_fraction: float,
) -> np.ndarray:
    """Average the last axis in uniform blocks of ``factor`` bins with support control."""
    usable = (values.shape[-1] // factor) * factor
    reshaped = values[..., :usable].reshape(*values.shape[:-1], -1, factor)
    finite = np.isfinite(reshaped)
    counts = np.count_nonzero(finite, axis=-1)
    min_count = max(1, int(np.ceil(float(min_valid_fraction) * factor)))
    totals = np.where(finite, reshaped, 0.0).sum(axis=-1, dtype=np.float64)
    return np.divide(
        totals,
        counts,
        out=np.full(counts.shape, np.nan, dtype=np.float64),
        where=counts >= min_count,
    )


def contiguous_time_runs(
    times_ns: np.ndarray,
    max_gap_seconds: float,
    *,
    segment_ids: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Split profile indices into contiguous runs without bridging temporal gaps."""
    n_prof = int(times_ns.size)
    if n_prof == 0:
        return []
    max_gap_ns = int(round(float(max_gap_seconds) * 1e9))
    runs: list[tuple[int, int]] = []
    start = 0
    for idx in range(n_prof - 1):
        dt_ns = int(times_ns[idx + 1] - times_ns[idx])
        segment_break = segment_ids is not None and str(segment_ids[idx + 1]) != str(segment_ids[idx])
        if dt_ns < 0 or dt_ns > max_gap_ns or segment_break:
            runs.append((start, idx + 1))
            start = idx + 1
    runs.append((start, n_prof))
    return runs


__all__ = [
    "BIT_INVALID_ATMOSPHERE",
    "BIT_MISSING_RCS",
    "BIT_NONPOSITIVE_BASELINE",
    "BIT_OUTSIDE_SEARCH_REGION",
    "BIT_SATURATED_PC",
    "BIT_ZERO_NOISE_SCALE",
    "CLOUD_AEROSOL_OR_PBL",
    "CLOUD_CLEAR",
    "CLOUD_DETECTED",
    "CLOUD_UNSCREENED",
    "OPACITY_INDETERMINATE",
    "OPACITY_NON_OPAQUE",
    "OPACITY_OPAQUE",
    "PBL_BIT_CLOUD_CAPPED",
    "PBL_BIT_ELEVATED_LAYER_PRESENT",
    "PBL_BIT_LOW_CONFIDENCE",
    "PBL_BIT_MISSING_SIGNAL",
    "PBL_BIT_NEAR_LOWER_BOUND",
    "PBL_BIT_NEAR_UPPER_BOUND",
    "REASON_DILATED_NEIGHBOR",
    "REASON_HIGH_CLOUD",
    "REASON_LOW_CLOUD",
    "REASON_OPAQUE",
    "REASON_UNSCREENED_PROFILE",
    "altitude_meters_agl",
    "contiguous_time_runs",
    "rebin_factor_and_slice",
    "rebin_mean_with_support",
]
