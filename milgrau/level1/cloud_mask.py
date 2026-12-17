"""Opt-in Level 1 2D cloud-mask and opacity diagnostic module.

Implements the scientifically corrected Level 1 time-altitude cloud detector and
profile-selection diagnostic derived from Giovanni Souza's v1 prototype
(``mascara_nuvens.py``, 5 November 2026), with:

- Explicit separation of 2D cloud detection, high-altitude opacity testing, and
  per-profile exclusion policies;
- Strict ASL-to-AGL tropopause conversion using station altitude metadata and
  explicit ``Tropopause_CPT_Valid`` support (with legacy ``-999.0`` fallback);
- Clean uniform vertical rebinning in meters with NaN and PC saturation
  propagation (no zero-filling of missing observations);
- Temporal-gap-aware 2D connected-component persistence and gap/segment-aware
  profile dilation;
- Tri-state opacity reporting (clear / opaque / indeterminate) with minimum
  neighbor-reference support;
- Atomic NetCDF output (``*_L1_cloudmask.nc``) with contract validation and
  FAIR provenance.

This module is strictly opt-in and does not modify canonical Level 1 or Level 2
products when disabled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.ndimage import label as ndimage_label
import xarray as xr

from milgrau.config.primitives import (
    require_allowed_keys,
    require_boolean,
    require_exact_keys,
    require_finite,
    require_integer,
    require_mapping,
    require_text,
)
from milgrau.io.contracts import validate_level1_contract
from milgrau.io.logging_utils import bind_log_context
from milgrau.io.paths import (
    cloud_mask_diagnostic_figure_path,
    cloud_mask_quicklook_figure_path,
    level1_cloud_mask_output_path,
    logging_session_id,
)
from milgrau.operations import ExecutionResult
from milgrau.provenance import (
    file_sha256,
    source_code_provenance,
    write_netcdf_provenance,
)
from milgrau.scientific import (
    LEVEL1_CLOUD_MASK_METHOD_VERSION,
    LEVEL1_CLOUD_MASK_SCHEMA_VERSION,
    LEVEL1_CLOUD_MASK_SUPPORTED_SCHEMA_VERSIONS,
)

# 2D detection quality bitmask (uint8)
BIT_MISSING_RCS: int = 1 << 0
BIT_SATURATED_PC: int = 1 << 1
BIT_INVALID_ATMOSPHERE: int = 1 << 2
BIT_OUTSIDE_SEARCH_REGION: int = 1 << 3
BIT_NONPOSITIVE_BASELINE: int = 1 << 4
BIT_ZERO_NOISE_SCALE: int = 1 << 5

# 1D profile exclusion reason bitmask (uint8)
REASON_HIGH_CLOUD: int = 1 << 0
REASON_OPAQUE: int = 1 << 1
REASON_DILATED_NEIGHBOR: int = 1 << 2
REASON_UNSCREENED_PROFILE: int = 1 << 3
REASON_LOW_CLOUD: int = 1 << 4

# Tri-state/four-state values for cloud_mask and opacity_state
CLOUD_UNSCREENED: int = -1
CLOUD_CLEAR: int = 0
CLOUD_DETECTED: int = 1
CLOUD_AEROSOL_OR_PBL: int = 2

OPACITY_INDETERMINATE: int = -1
OPACITY_NON_OPAQUE: int = 0
OPACITY_OPAQUE: int = 1

PROTOTYPE_REFERENCE = (
    "mascara_nuvens.py v1 (2026-11-05, Giovanni Souza; corrected ASL->AGL, "
    "NaN/saturation propagation, gap-aware persistence/dilation, tri-state opacity)"
)


class CloudMaskConfigurationError(ValueError):
    """Raised when opt-in Level 1 cloud-mask settings are incomplete or invalid."""


class CloudMaskInputError(ValueError):
    """Raised when a Level 1 dataset cannot supply required cloud-mask inputs."""


@dataclass(frozen=True, slots=True)
class CloudMaskDetectionConfig:
    channel: str
    rebin_resolution_m: float
    min_rebin_valid_fraction: float
    max_altitude_m: float
    min_altitude_m: float
    smooth_bins: int
    baseline_half_window_bins: int
    baseline_percentile: float
    baseline_factor: float
    noise_sigma_threshold: float
    min_vertical_bins: int
    min_persistence_profiles: int
    max_persistence_gap_seconds: float
    tropopause_default_agl_m: float
    tropopause_margin_m: float


@dataclass(frozen=True, slots=True)
class CloudMaskOpacityConfig:
    ref_low_altitude_m: float
    ref_high_altitude_m: float
    neighbor_half_window_minutes: float
    prefer_night_reference: bool
    reference_percentile: float
    min_reference_profiles: int
    min_reference_snr: float
    opaque_fraction_threshold: float


@dataclass(frozen=True, slots=True)
class CloudMaskProfileSelectionConfig:
    high_cloud_altitude_m: float
    dilation_profiles: int
    max_dilation_gap_seconds: float
    exclude_low_clouds: bool


@dataclass(frozen=True, slots=True)
class CloudMaskFigureConfig:
    enabled: bool
    generate_diagnostic_panel: bool
    generate_quicklook_aligned_mask: bool


@dataclass(frozen=True, slots=True)
class CloudMaskAerosolFilterConfig:
    enabled: bool
    lower_troposphere_max_altitude_m: float
    lower_troposphere_min_temp_c: float
    pbl_top_margin_m: float
    min_pbl_containment_fraction: float
    min_lower_cloud_contrast: float
    min_lower_cloud_temporal_var: float
    min_short_component_base_grad_km_inv: float
    preserve_opaque_fraction: float


@dataclass(frozen=True, slots=True)
class CloudMaskConfig:
    enabled: bool
    detection: CloudMaskDetectionConfig | None = None
    opacity: CloudMaskOpacityConfig | None = None
    profile_selection: CloudMaskProfileSelectionConfig | None = None
    figures: CloudMaskFigureConfig | None = None
    aerosol_filter: CloudMaskAerosolFilterConfig | None = None


def candidate_cloud_mask_recipe() -> dict[str, Any]:
    """Return an explicit candidate recipe matching the corrected v1 parameters.

    This helper is intended for explicit evaluation workflows and tests; it is
    never silently substituted by :func:`resolve_cloud_mask_config`.
    """
    return {
        "enabled": True,
        "detection": {
            "channel": "532.PC",
            "rebin_resolution_m": 60.0,
            "min_rebin_valid_fraction": 0.5,
            "max_altitude_m": 30000.0,
            "min_altitude_m": 600.0,
            "smooth_bins": 3,
            "baseline_half_window_bins": 25,
            "baseline_percentile": 20.0,
            "baseline_factor": 4.0,
            "noise_sigma_threshold": 5.0,
            "min_vertical_bins": 2,
            "min_persistence_profiles": 2,
            "max_persistence_gap_seconds": 600.0,
            "tropopause_default_agl_m": 16500.0,
            "tropopause_margin_m": 500.0,
        },
        "opacity": {
            "ref_low_altitude_m": 15500.0,
            "ref_high_altitude_m": 18500.0,
            "neighbor_half_window_minutes": 60.0,
            "prefer_night_reference": True,
            "reference_percentile": 90.0,
            "min_reference_profiles": 3,
            "min_reference_snr": 5.0,
            "opaque_fraction_threshold": 0.30,
        },
        "profile_selection": {
            "high_cloud_altitude_m": 9000.0,
            "dilation_profiles": 1,
            "max_dilation_gap_seconds": 600.0,
            "exclude_low_clouds": False,
        },
        "figures": {
            "enabled": True,
            "generate_diagnostic_panel": True,
            "generate_quicklook_aligned_mask": True,
        },
        "aerosol_filter": {
            "enabled": True,
            "lower_troposphere_max_altitude_m": 6000.0,
            "lower_troposphere_min_temp_c": -10.0,
            "pbl_top_margin_m": 150.0,
            "min_pbl_containment_fraction": 0.60,
            "min_lower_cloud_contrast": 5.0,
            "min_lower_cloud_temporal_var": 0.08,
            "min_short_component_base_grad_km_inv": 15.0,
            "preserve_opaque_fraction": 0.30,
        },
    }


def _cm_mapping(value: Any, label: str) -> Mapping[str, Any]:
    return require_mapping(value, label, error_cls=CloudMaskConfigurationError)


def _cm_exact_keys(section: Mapping[str, Any], required: set[str], label: str) -> None:
    require_exact_keys(section, required, label, error_cls=CloudMaskConfigurationError)


def _cm_finite(
    value: Any,
    label: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    return require_finite(
        value,
        label,
        positive=positive,
        nonnegative=nonnegative,
        error_cls=CloudMaskConfigurationError,
    )


def _cm_int(value: Any, label: str, *, minimum: int = 0) -> int:
    return require_integer(value, label, minimum=minimum, error_cls=CloudMaskConfigurationError)


def _cm_bool(value: Any, label: str) -> bool:
    return require_boolean(value, label, error_cls=CloudMaskConfigurationError)


def _cm_text(value: Any, label: str) -> str:
    return require_text(value, label, error_cls=CloudMaskConfigurationError)


def _cm_fraction(value: Any, label: str, *, allow_zero: bool = False) -> float:
    val = _cm_finite(value, label, nonnegative=allow_zero, positive=not allow_zero)
    if val > 1.0:
        raise CloudMaskConfigurationError(f"Configuration {label} must be <= 1.0.")
    return val


def _cm_percentile(value: Any, label: str) -> float:
    val = _cm_finite(value, label, nonnegative=True)
    if val > 100.0:
        raise CloudMaskConfigurationError(f"Configuration {label} must be between 0 and 100.")
    return val


def _resolve_detection_config(section: Mapping[str, Any]) -> CloudMaskDetectionConfig:
    label = "level1.cloud_mask.detection"
    _cm_exact_keys(
        section,
        {
            "channel",
            "rebin_resolution_m",
            "min_rebin_valid_fraction",
            "max_altitude_m",
            "min_altitude_m",
            "smooth_bins",
            "baseline_half_window_bins",
            "baseline_percentile",
            "baseline_factor",
            "noise_sigma_threshold",
            "min_vertical_bins",
            "min_persistence_profiles",
            "max_persistence_gap_seconds",
            "tropopause_default_agl_m",
            "tropopause_margin_m",
        },
        label,
    )
    min_alt = _cm_finite(section["min_altitude_m"], f"{label}.min_altitude_m", nonnegative=True)
    max_alt = _cm_finite(section["max_altitude_m"], f"{label}.max_altitude_m", positive=True)
    if max_alt <= min_alt:
        raise CloudMaskConfigurationError(f"{label}.max_altitude_m must exceed min_altitude_m.")
    smooth_bins = _cm_int(section["smooth_bins"], f"{label}.smooth_bins", minimum=1)
    if smooth_bins % 2 == 0:
        raise CloudMaskConfigurationError(f"{label}.smooth_bins must be an odd positive integer.")
    factor = _cm_finite(section["baseline_factor"], f"{label}.baseline_factor", positive=True)
    if factor <= 1.0:
        raise CloudMaskConfigurationError(f"{label}.baseline_factor must exceed 1.0.")
    tropo_default = _cm_finite(
        section["tropopause_default_agl_m"], f"{label}.tropopause_default_agl_m", positive=True
    )
    tropo_margin = _cm_finite(
        section["tropopause_margin_m"], f"{label}.tropopause_margin_m", nonnegative=True
    )
    if tropo_default - tropo_margin <= min_alt:
        raise CloudMaskConfigurationError(
            f"{label}.tropopause_default_agl_m - tropopause_margin_m must exceed min_altitude_m."
        )
    return CloudMaskDetectionConfig(
        channel=_cm_text(section["channel"], f"{label}.channel"),
        rebin_resolution_m=_cm_finite(
            section["rebin_resolution_m"], f"{label}.rebin_resolution_m", positive=True
        ),
        min_rebin_valid_fraction=_cm_fraction(
            section["min_rebin_valid_fraction"], f"{label}.min_rebin_valid_fraction"
        ),
        max_altitude_m=max_alt,
        min_altitude_m=min_alt,
        smooth_bins=smooth_bins,
        baseline_half_window_bins=_cm_int(
            section["baseline_half_window_bins"], f"{label}.baseline_half_window_bins", minimum=1
        ),
        baseline_percentile=_cm_percentile(
            section["baseline_percentile"], f"{label}.baseline_percentile"
        ),
        baseline_factor=factor,
        noise_sigma_threshold=_cm_finite(
            section["noise_sigma_threshold"], f"{label}.noise_sigma_threshold", positive=True
        ),
        min_vertical_bins=_cm_int(
            section["min_vertical_bins"], f"{label}.min_vertical_bins", minimum=1
        ),
        min_persistence_profiles=_cm_int(
            section["min_persistence_profiles"], f"{label}.min_persistence_profiles", minimum=1
        ),
        max_persistence_gap_seconds=_cm_finite(
            section["max_persistence_gap_seconds"],
            f"{label}.max_persistence_gap_seconds",
            positive=True,
        ),
        tropopause_default_agl_m=tropo_default,
        tropopause_margin_m=tropo_margin,
    )


def _resolve_opacity_config(section: Mapping[str, Any]) -> CloudMaskOpacityConfig:
    label = "level1.cloud_mask.opacity"
    _cm_exact_keys(
        section,
        {
            "ref_low_altitude_m",
            "ref_high_altitude_m",
            "neighbor_half_window_minutes",
            "prefer_night_reference",
            "reference_percentile",
            "min_reference_profiles",
            "min_reference_snr",
            "opaque_fraction_threshold",
        },
        label,
    )
    low = _cm_finite(section["ref_low_altitude_m"], f"{label}.ref_low_altitude_m", positive=True)
    high = _cm_finite(section["ref_high_altitude_m"], f"{label}.ref_high_altitude_m", positive=True)
    if high <= low:
        raise CloudMaskConfigurationError(f"{label}.ref_high_altitude_m must exceed ref_low_altitude_m.")
    return CloudMaskOpacityConfig(
        ref_low_altitude_m=low,
        ref_high_altitude_m=high,
        neighbor_half_window_minutes=_cm_finite(
            section["neighbor_half_window_minutes"],
            f"{label}.neighbor_half_window_minutes",
            positive=True,
        ),
        prefer_night_reference=_cm_bool(
            section["prefer_night_reference"], f"{label}.prefer_night_reference"
        ),
        reference_percentile=_cm_percentile(
            section["reference_percentile"], f"{label}.reference_percentile"
        ),
        min_reference_profiles=_cm_int(
            section["min_reference_profiles"], f"{label}.min_reference_profiles", minimum=1
        ),
        min_reference_snr=_cm_finite(
            section["min_reference_snr"], f"{label}.min_reference_snr", nonnegative=True
        ),
        opaque_fraction_threshold=_cm_fraction(
            section["opaque_fraction_threshold"], f"{label}.opaque_fraction_threshold"
        ),
    )


def _resolve_profile_selection_config(section: Mapping[str, Any]) -> CloudMaskProfileSelectionConfig:
    label = "level1.cloud_mask.profile_selection"
    _cm_exact_keys(
        section,
        {
            "high_cloud_altitude_m",
            "dilation_profiles",
            "max_dilation_gap_seconds",
            "exclude_low_clouds",
        },
        label,
    )
    return CloudMaskProfileSelectionConfig(
        high_cloud_altitude_m=_cm_finite(
            section["high_cloud_altitude_m"], f"{label}.high_cloud_altitude_m", positive=True
        ),
        dilation_profiles=_cm_int(
            section["dilation_profiles"], f"{label}.dilation_profiles", minimum=0
        ),
        max_dilation_gap_seconds=_cm_finite(
            section["max_dilation_gap_seconds"],
            f"{label}.max_dilation_gap_seconds",
            positive=True,
        ),
        exclude_low_clouds=_cm_bool(section["exclude_low_clouds"], f"{label}.exclude_low_clouds"),
    )


def _resolve_figure_config(section: Mapping[str, Any]) -> CloudMaskFigureConfig:
    label = "level1.cloud_mask.figures"
    _cm_exact_keys(
        section,
        {"enabled", "generate_diagnostic_panel", "generate_quicklook_aligned_mask"},
        label,
    )
    return CloudMaskFigureConfig(
        enabled=_cm_bool(section["enabled"], f"{label}.enabled"),
        generate_diagnostic_panel=_cm_bool(
            section["generate_diagnostic_panel"], f"{label}.generate_diagnostic_panel"
        ),
        generate_quicklook_aligned_mask=_cm_bool(
            section["generate_quicklook_aligned_mask"], f"{label}.generate_quicklook_aligned_mask"
        ),
    )


def _resolve_aerosol_filter_config(section: Mapping[str, Any]) -> CloudMaskAerosolFilterConfig:
    label = "level1.cloud_mask.aerosol_filter"
    if "enabled" not in section:
        raise CloudMaskConfigurationError(f"Configuration {label}.enabled is required.")
    enabled = _cm_bool(section["enabled"], f"{label}.enabled")
    allowed = {
        "enabled",
        "lower_troposphere_max_altitude_m",
        "lower_troposphere_min_temp_c",
        "pbl_top_margin_m",
        "min_pbl_containment_fraction",
        "min_lower_cloud_contrast",
        "min_lower_cloud_temporal_var",
        "min_short_component_base_grad_km_inv",
        "preserve_opaque_fraction",
    }
    if not enabled:
        require_allowed_keys(
            section,
            required={"enabled"},
            allowed=allowed,
            label=label,
            error_cls=CloudMaskConfigurationError,
        )
        return CloudMaskAerosolFilterConfig(
            enabled=False,
            lower_troposphere_max_altitude_m=6000.0,
            lower_troposphere_min_temp_c=-10.0,
            pbl_top_margin_m=150.0,
            min_pbl_containment_fraction=0.60,
            min_lower_cloud_contrast=5.0,
            min_lower_cloud_temporal_var=0.08,
            min_short_component_base_grad_km_inv=15.0,
            preserve_opaque_fraction=0.30,
        )
    _cm_exact_keys(section, allowed, label)
    return CloudMaskAerosolFilterConfig(
        enabled=True,
        lower_troposphere_max_altitude_m=_cm_finite(
            section["lower_troposphere_max_altitude_m"],
            f"{label}.lower_troposphere_max_altitude_m",
            positive=True,
        ),
        lower_troposphere_min_temp_c=_cm_finite(
            section["lower_troposphere_min_temp_c"],
            f"{label}.lower_troposphere_min_temp_c",
        ),
        pbl_top_margin_m=_cm_finite(
            section["pbl_top_margin_m"], f"{label}.pbl_top_margin_m", nonnegative=True
        ),
        min_pbl_containment_fraction=_cm_fraction(
            section["min_pbl_containment_fraction"], f"{label}.min_pbl_containment_fraction"
        ),
        min_lower_cloud_contrast=_cm_finite(
            section["min_lower_cloud_contrast"], f"{label}.min_lower_cloud_contrast", positive=True
        ),
        min_lower_cloud_temporal_var=_cm_finite(
            section["min_lower_cloud_temporal_var"],
            f"{label}.min_lower_cloud_temporal_var",
            nonnegative=True,
        ),
        min_short_component_base_grad_km_inv=_cm_finite(
            section["min_short_component_base_grad_km_inv"],
            f"{label}.min_short_component_base_grad_km_inv",
            positive=True,
        ),
        preserve_opaque_fraction=_cm_fraction(
            section["preserve_opaque_fraction"], f"{label}.preserve_opaque_fraction"
        ),
    )


def resolve_cloud_mask_config(config: Mapping[str, Any]) -> CloudMaskConfig:
    """Resolve explicit opt-in ``level1.cloud_mask`` configuration."""
    level1 = config.get("level1")
    if not isinstance(level1, Mapping) or "cloud_mask" not in level1:
        return CloudMaskConfig(enabled=False)

    section = _cm_mapping(level1["cloud_mask"], "level1.cloud_mask")
    if "enabled" not in section:
        raise CloudMaskConfigurationError("Configuration level1.cloud_mask.enabled is required.")
    enabled = _cm_bool(section["enabled"], "level1.cloud_mask.enabled")
    if not enabled:
        require_allowed_keys(
            section,
            required={"enabled"},
            allowed={"enabled", "detection", "opacity", "profile_selection", "figures", "aerosol_filter"},
            label="level1.cloud_mask",
            error_cls=CloudMaskConfigurationError,
        )
        return CloudMaskConfig(enabled=False)

    require_allowed_keys(
        section,
        required={"enabled", "detection", "opacity", "profile_selection", "figures"},
        allowed={"enabled", "detection", "opacity", "profile_selection", "figures", "aerosol_filter"},
        label="level1.cloud_mask",
        error_cls=CloudMaskConfigurationError,
    )
    aerosol_filter = (
        _resolve_aerosol_filter_config(
            _cm_mapping(section["aerosol_filter"], "level1.cloud_mask.aerosol_filter")
        )
        if "aerosol_filter" in section
        else CloudMaskAerosolFilterConfig(
            enabled=False,
            lower_troposphere_max_altitude_m=6000.0,
            lower_troposphere_min_temp_c=-10.0,
            pbl_top_margin_m=150.0,
            min_pbl_containment_fraction=0.60,
            min_lower_cloud_contrast=5.0,
            min_lower_cloud_temporal_var=0.08,
            min_short_component_base_grad_km_inv=15.0,
            preserve_opaque_fraction=0.30,
        )
    )
    return CloudMaskConfig(
        enabled=True,
        detection=_resolve_detection_config(
            _cm_mapping(section["detection"], "level1.cloud_mask.detection")
        ),
        opacity=_resolve_opacity_config(
            _cm_mapping(section["opacity"], "level1.cloud_mask.opacity")
        ),
        profile_selection=_resolve_profile_selection_config(
            _cm_mapping(section["profile_selection"], "level1.cloud_mask.profile_selection")
        ),
        figures=_resolve_figure_config(
            _cm_mapping(section["figures"], "level1.cloud_mask.figures")
        ),
        aerosol_filter=aerosol_filter,
    )


def _altitude_meters_agl(ds: xr.Dataset) -> np.ndarray:
    """Return 1D strictly increasing altitude grid in meters AGL."""
    if "altitude" not in ds.coords:
        raise CloudMaskInputError("Level 1 dataset lacks altitude coordinate.")
    altitude = np.asarray(ds["altitude"].values, dtype=np.float64)
    if altitude.ndim != 1 or altitude.size < 2 or not np.all(np.isfinite(altitude)):
        raise CloudMaskInputError("Level 1 altitude coordinate must be a finite 1D array with >= 2 bins.")
    units = str(ds["altitude"].attrs.get("units", ds.attrs.get("Altitude_units", "m"))).strip().lower()
    if units in {"km", "kilometer", "kilometers"}:
        altitude = altitude * 1000.0
    elif units not in {"", "m", "meter", "meters", "m agl", "m a.g.l."}:
        raise CloudMaskInputError(f"Unsupported Level 1 altitude units: {units!r}.")
    if not np.all(np.diff(altitude) > 0.0):
        raise CloudMaskInputError("Level 1 altitude coordinate must be strictly increasing.")
    return altitude


def _station_altitude_m(ds: xr.Dataset, config: Mapping[str, Any] | None = None) -> tuple[float, str]:
    """Return station elevation in meters ASL for ASL->AGL tropopause conversion."""
    raw = ds.attrs.get("thermodynamic_station_altitude_m")
    if raw is not None:
        try:
            value = float(raw)
            if np.isfinite(value):
                return value, "dataset_attr:thermodynamic_station_altitude_m"
        except (TypeError, ValueError):
            pass
    if isinstance(config, Mapping):
        catalog = config.get("_station_catalog")
        if isinstance(catalog, Mapping):
            station = catalog.get("station")
            if isinstance(station, Mapping) and station.get("altitude_m") is not None:
                try:
                    value = float(station["altitude_m"])
                    if np.isfinite(value):
                        return value, "station_catalog:station.altitude_m"
                except (TypeError, ValueError):
                    pass
    return 0.0, "unavailable_assumed_zero"


def _rebin_factor_and_slice(
    altitude_m: np.ndarray,
    rebin_resolution_m: float,
) -> tuple[int, int, float]:
    """Return (rebin_factor, usable_native_bins, native_dz_m) for uniform vertical rebinning."""
    diffs = np.diff(altitude_m)
    native_dz = float(np.median(diffs))
    if not np.isfinite(native_dz) or native_dz <= 0.0:
        raise CloudMaskInputError("Cannot determine positive vertical bin spacing from altitude grid.")
    factor = max(1, int(round(float(rebin_resolution_m) / native_dz)))
    usable = (altitude_m.size // factor) * factor
    if usable < factor:
        raise CloudMaskInputError(
            f"Altitude grid ({altitude_m.size} bins) is shorter than rebin factor {factor}."
        )
    return factor, usable, native_dz


def _rebin_mean_with_support(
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


def _rebin_any_flag(mask: np.ndarray, factor: int) -> np.ndarray:
    usable = (mask.shape[-1] // factor) * factor
    reshaped = mask[..., :usable].reshape(*mask.shape[:-1], -1, factor)
    return np.any(reshaped, axis=-1)


def _nan_aware_rolling_mean(values: np.ndarray, width: int) -> np.ndarray:
    """Centered NaN-aware moving mean along the last axis without zero-padding."""
    if width <= 1:
        return values.astype(np.float64, copy=True)
    half = width // 2
    padded = np.pad(values, ((0, 0), (half, half)), mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=-1)
    finite = np.isfinite(windows)
    counts = np.count_nonzero(finite, axis=-1)
    min_count = (width + 1) // 2
    totals = np.where(finite, windows, 0.0).sum(axis=-1, dtype=np.float64)
    return np.divide(
        totals,
        counts,
        out=np.full(values.shape, np.nan, dtype=np.float64),
        where=counts >= min_count,
    )


def _local_percentile_and_noise(
    ratio: np.ndarray,
    ratio_sm: np.ndarray,
    region: np.ndarray,
    *,
    half_window_bins: int,
    baseline_percentile: float,
    smooth_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered NaN-aware local baseline percentile and MAD noise scale."""
    n_prof, n_bins = ratio.shape
    win = 2 * half_window_bins + 1

    # Local baseline percentile computed strictly over in-region finite values.
    ratio_region = np.where(region, ratio_sm, np.nan)
    padded_base = np.pad(
        ratio_region, ((0, 0), (half_window_bins, half_window_bins)), mode="constant", constant_values=np.nan
    )
    win_base = np.lib.stride_tricks.sliding_window_view(padded_base, win, axis=-1)
    valid_base = np.isfinite(win_base).any(axis=-1)
    baseline = np.full((n_prof, n_bins), np.nan, dtype=np.float64)
    if valid_base.any():
        baseline[valid_base] = np.nanpercentile(win_base[valid_base], baseline_percentile, axis=-1)

    # First-difference robust noise scale, preserving NaN across gaps.
    diff = np.full((n_prof, n_bins), np.nan, dtype=np.float64)
    if n_bins > 1:
        diff[:, 1:] = ratio[:, 1:] - ratio[:, :-1]
    diff_region = np.where(region, diff, np.nan)
    padded_diff = np.pad(
        diff_region, ((0, 0), (half_window_bins, half_window_bins)), mode="constant", constant_values=np.nan
    )
    win_diff = np.lib.stride_tricks.sliding_window_view(padded_diff, win, axis=-1)
    valid_diff = np.isfinite(win_diff).sum(axis=-1) >= 3
    sigma = np.full((n_prof, n_bins), np.nan, dtype=np.float64)
    if valid_diff.any():
        samples = win_diff[valid_diff]
        med = np.nanmedian(samples, axis=-1)
        mad = np.nanmedian(np.abs(samples - med[:, None]), axis=-1)
        sigma[valid_diff] = 1.4826 * mad / np.sqrt(2.0) / np.sqrt(float(smooth_bins))

    return baseline, sigma


def _filter_vertical_runs(mask: np.ndarray, min_bins: int) -> np.ndarray:
    """Keep only contiguous vertical True segments with length >= ``min_bins``."""
    if min_bins <= 1:
        return mask.copy()
    n_prof, n_bins = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    for prof_idx in range(n_prof):
        row = mask[prof_idx]
        if not row.any():
            continue
        padded = np.concatenate(([False], row, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
        for start, stop in edges:
            if stop - start >= min_bins:
                out[prof_idx, start:stop] = True
    return out


def _contiguous_time_runs(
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


def _filter_temporal_persistence(
    cloud_2d: np.ndarray,
    times_ns: np.ndarray,
    *,
    min_profiles: int,
    max_gap_seconds: float,
) -> np.ndarray:
    """Keep 8-connected cloud components spanning >= ``min_profiles`` without bridging gaps."""
    if min_profiles <= 1:
        return cloud_2d.copy()
    out = np.zeros_like(cloud_2d, dtype=bool)
    structure = np.ones((3, 3), dtype=int)
    for start, stop in _contiguous_time_runs(times_ns, max_gap_seconds):
        sub = cloud_2d[start:stop]
        if not sub.any():
            continue
        labels, n_components = ndimage_label(sub, structure=structure)
        for comp in range(1, n_components + 1):
            comp_mask = labels == comp
            prof_indices = np.where(comp_mask)[0]
            if int(prof_indices.max() - prof_indices.min() + 1) >= min_profiles:
                out[start:stop][comp_mask] = True
    return out


def _resolve_tropopause_ceiling_agl(
    ds: xr.Dataset,
    nearest_atm_idx: np.ndarray,
    *,
    station_altitude_m: float,
    detection: CloudMaskDetectionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cpt_agl_m, search_ceiling_m, fallback_used) per lidar profile."""
    n_prof = nearest_atm_idx.size
    cpt_agl = np.full(n_prof, detection.tropopause_default_agl_m, dtype=np.float64)
    fallback_used = np.ones(n_prof, dtype=np.int8)

    if "Tropopause_CPT_km" in ds:
        cpt_km_atm = np.asarray(ds["Tropopause_CPT_km"].values, dtype=np.float64)
        valid_atm = np.isfinite(cpt_km_atm) & (cpt_km_atm > 5.0)
        if "Tropopause_CPT_Valid" in ds:
            explicit_valid = np.asarray(ds["Tropopause_CPT_Valid"].values, dtype=np.int8) == 1
            valid_atm = valid_atm & explicit_valid

        for idx in range(n_prof):
            atm_i = int(nearest_atm_idx[idx])
            if valid_atm[atm_i]:
                candidate_agl = float(cpt_km_atm[atm_i] * 1000.0 - station_altitude_m)
                if candidate_agl - detection.tropopause_margin_m > detection.min_altitude_m:
                    cpt_agl[idx] = candidate_agl
                    fallback_used[idx] = 0

    search_ceiling = np.minimum(detection.max_altitude_m, cpt_agl - detection.tropopause_margin_m)
    return cpt_agl, search_ceiling, fallback_used


def _compute_opacity_window_error(
    ds_l1: xr.Dataset,
    channel: str,
    altitude_m: np.ndarray,
    sat_native: np.ndarray,
    opacity: CloudMaskOpacityConfig,
) -> np.ndarray:
    """Propagate uncorrelated shot error plus correlated background SE in the opacity window."""
    n_prof = int(ds_l1.sizes["time"])
    win = (altitude_m >= opacity.ref_low_altitude_m) & (altitude_m <= opacity.ref_high_altitude_m)
    if not win.any():
        return np.full(n_prof, np.nan, dtype=np.float64)

    err_uncorr = np.zeros(n_prof, dtype=np.float64)
    if "range_corrected_signal_error" in ds_l1:
        err_native = np.asarray(
            ds_l1["range_corrected_signal_error"].sel(channel=channel).transpose("time", "altitude").values,
            dtype=np.float64,
        )[:, win]
        err_native = np.where(sat_native[:, win], np.nan, err_native)
        valid = np.isfinite(err_native) & (err_native >= 0.0)
        cnt = np.count_nonzero(valid, axis=1)
        sum_sq = np.where(valid, err_native**2, 0.0).sum(axis=1, dtype=np.float64)
        err_uncorr = np.divide(
            np.sqrt(sum_sq),
            cnt,
            out=np.full(n_prof, np.nan, dtype=np.float64),
            where=cnt > 0,
        )

    err_bg_corr = np.zeros(n_prof, dtype=np.float64)
    if "background_standard_error" in ds_l1:
        bg_se = np.asarray(
            ds_l1["background_standard_error"].sel(channel=channel).values,
            dtype=np.float64,
        )
        r2_mean = float(np.mean(altitude_m[win] ** 2))
        err_bg_corr = np.where(np.isfinite(bg_se) & (bg_se >= 0.0), bg_se * r2_mean, 0.0)

    return np.sqrt(err_uncorr**2 + err_bg_corr**2)


def _compute_opacity_diagnostics(
    rcs_rebin: np.ndarray,
    h_m: np.ndarray,
    times_ns: np.ndarray,
    solar_regime: np.ndarray,
    opacity: CloudMaskOpacityConfig,
    *,
    window_error: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute high-altitude opacity ratio, reference SNR, and tri-state flag per profile."""
    n_prof = rcs_rebin.shape[0]
    ref_window = (h_m >= opacity.ref_low_altitude_m) & (h_m <= opacity.ref_high_altitude_m)
    signal_ref = np.full(n_prof, np.nan, dtype=np.float64)
    if ref_window.any():
        slice_ref = rcs_rebin[:, ref_window]
        finite_ref = np.isfinite(slice_ref)
        counts = np.count_nonzero(finite_ref, axis=1)
        totals = np.where(finite_ref, slice_ref, 0.0).sum(axis=1, dtype=np.float64)
        signal_ref = np.divide(
            totals,
            counts,
            out=np.full(n_prof, np.nan, dtype=np.float64),
            where=counts > 0,
        )

    half_ns = int(round(opacity.neighbor_half_window_minutes * 60.0 * 1e9))
    is_night = solar_regime == "night"
    finite_sig = np.isfinite(signal_ref)

    ratio = np.full(n_prof, np.nan, dtype=np.float64)
    ref_value = np.full(n_prof, np.nan, dtype=np.float64)
    ref_snr = np.full(n_prof, np.nan, dtype=np.float64)
    ref_count = np.zeros(n_prof, dtype=np.int16)
    state = np.full(n_prof, OPACITY_INDETERMINATE, dtype=np.int8)

    for idx in range(n_prof):
        in_window = (np.abs(times_ns - times_ns[idx]) <= half_ns) & finite_sig
        candidates = in_window
        if opacity.prefer_night_reference:
            night_candidates = in_window & is_night
            if int(np.count_nonzero(night_candidates)) >= opacity.min_reference_profiles:
                candidates = night_candidates
        n_cand = int(np.count_nonzero(candidates))
        ref_count[idx] = np.int16(min(n_cand, np.iinfo(np.int16).max))
        if n_cand < opacity.min_reference_profiles:
            continue
        cand_sig = signal_ref[candidates]
        p_ref = float(np.percentile(cand_sig, opacity.reference_percentile))
        ref_value[idx] = p_ref

        # Combine physical propagated error (shot + correlated background SE) with
        # robust first-difference empirical scatter so pure daytime solar noise
        # never triggers false opaque flags.
        noise_terms: list[float] = []
        if window_error is not None:
            cand_err = window_error[candidates]
            fin_err = cand_err[np.isfinite(cand_err) & (cand_err > 0.0)]
            if fin_err.size > 0:
                noise_terms.append(float(np.median(fin_err)))
        if cand_sig.size >= 5:
            diffs = np.diff(cand_sig)
            diffs = diffs[np.isfinite(diffs)]
            if diffs.size >= 4:
                med_d = float(np.median(diffs))
                emp_sig = 1.4826 * float(np.median(np.abs(diffs - med_d))) / np.sqrt(2.0)
                if np.isfinite(emp_sig) and emp_sig > 0.0:
                    noise_terms.append(emp_sig)

        eff_noise = max(noise_terms) if noise_terms else 0.0
        if np.isfinite(p_ref) and p_ref > 0.0:
            if eff_noise > 0.0:
                snr_val = p_ref / eff_noise
            else:
                snr_val = float("inf")
            ref_snr[idx] = snr_val
            if snr_val < opacity.min_reference_snr:
                continue
            if np.isfinite(signal_ref[idx]):
                ratio[idx] = signal_ref[idx] / p_ref
                state[idx] = (
                    OPACITY_OPAQUE if ratio[idx] < opacity.opaque_fraction_threshold else OPACITY_NON_OPAQUE
                )

    return ratio, ref_value, ref_snr, ref_count, state


def _resolve_pbl_context_m(
    ds_l1: xr.Dataset,
    *,
    pbl_ds: xr.Dataset | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(pbl_height_m, pbl_cloud_cap_m, source_label)`` for lower-troposphere screening."""
    n_prof = int(ds_l1.sizes["time"])
    nan_arr = np.full(n_prof, np.nan, dtype=np.float64)
    if pbl_ds is not None and "pbl_height_km" in pbl_ds and pbl_ds.sizes.get("time", 0) == n_prof:
        pbl_m = np.asarray(pbl_ds["pbl_height_km"].values, dtype=np.float64) * 1000.0
        cap_m = (
            np.asarray(pbl_ds["pbl_cloud_cap_altitude_m"].values, dtype=np.float64)
            if "pbl_cloud_cap_altitude_m" in pbl_ds
            else nan_arr
        )
        return pbl_m, cap_m, "external_pbl_diagnostic"

    try:
        from milgrau.level1.pbl_diagnostic import (
            candidate_pbl_diagnostic_recipe,
            compute_level1_pbl_diagnostic,
            resolve_pbl_diagnostic_config,
        )

        pbl_cfg = resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}})
        computed = compute_level1_pbl_diagnostic(ds_l1, pbl_cfg)
        return (
            np.asarray(computed["pbl_height_km"].values, dtype=np.float64) * 1000.0,
            np.asarray(computed["pbl_cloud_cap_altitude_m"].values, dtype=np.float64),
            f"wct_tracked:{computed.attrs.get('pbl_reference_channel', '')}",
        )
    except Exception:
        pass

    if "PBL_Height_km" in ds_l1 and ds_l1["PBL_Height_km"].size == n_prof:
        return (
            np.asarray(ds_l1["PBL_Height_km"].values, dtype=np.float64) * 1000.0,
            nan_arr,
            "level1_legacy_pbl",
        )
    return nan_arr, nan_arr, "unavailable"


def _classify_lower_troposphere_components(
    persistent_cloud: np.ndarray,
    rcs_rebin: np.ndarray,
    temp_c_rebin: np.ndarray,
    h_m: np.ndarray,
    times_ns: np.ndarray,
    opacity_state: np.ndarray,
    pbl_height_m: np.ndarray,
    pbl_cloud_cap_m: np.ndarray,
    *,
    max_gap_seconds: float,
    aerosol_filter: CloudMaskAerosolFilterConfig | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate genuine clouds from smooth warm-lower-troposphere PBL/smoke layers.

    High/cold layers (``top >= lower_troposphere_max_altitude_m`` or
    ``T <= lower_troposphere_min_temp_c``) and optically opaque layers are
    always retained as clouds.
    """
    if aerosol_filter is None or not aerosol_filter.enabled or not persistent_cloud.any():
        return persistent_cloud.copy(), np.zeros_like(persistent_cloud, dtype=bool)

    cloud_out = persistent_cloud.copy()
    aerosol_out = np.zeros_like(persistent_cloud, dtype=bool)
    dz_km = float(np.median(np.diff(h_m))) / 1000.0
    structure = np.ones((3, 3), dtype=int)

    for start, stop in _contiguous_time_runs(times_ns, max_gap_seconds):
        sub = persistent_cloud[start:stop]
        if not sub.any():
            continue
        labels, n_components = ndimage_label(sub, structure=structure)
        for comp in range(1, n_components + 1):
            local_t, z_idx = np.where(labels == comp)
            if local_t.size == 0:
                continue
            prof_indices = np.unique(local_t) + start
            top_per_prof = np.array(
                [float(h_m[z_idx[local_t == (pi - start)].max()]) for pi in prof_indices],
                dtype=np.float64,
            )
            med_top_m = float(np.median(top_per_prof))
            temp_vals = temp_c_rebin[local_t + start, z_idx]
            med_temp_c = float(np.nanmedian(temp_vals)) if np.isfinite(temp_vals).any() else float("nan")

            # Never filter cold/high clouds (cirrus, mid-level ice/mixed-phase clouds)
            if med_top_m >= aerosol_filter.lower_troposphere_max_altitude_m:
                continue
            if np.isfinite(med_temp_c) and med_temp_c <= aerosol_filter.lower_troposphere_min_temp_c:
                continue

            # Never filter optically opaque low clouds
            opaque_frac = float(np.mean(opacity_state[prof_indices] == OPACITY_OPAQUE))
            if opaque_frac >= aerosol_filter.preserve_opaque_fraction:
                continue

            in_pbl_flags: list[bool] = []
            pob_list: list[float] = []
            peak_list: list[float] = []
            bgrad_list: list[float] = []

            for pi in prof_indices:
                z_p = z_idx[local_t == (pi - start)]
                b_i, t_i = int(z_p.min()), int(z_p.max())
                t_m = float(h_m[t_i])

                in_pbl = bool(
                    np.isfinite(pbl_height_m[pi])
                    and not np.isfinite(pbl_cloud_cap_m[pi])
                    and (t_m <= float(pbl_height_m[pi]) + aerosol_filter.pbl_top_margin_m)
                )
                in_pbl_flags.append(in_pbl)

                layer_slice = rcs_rebin[pi, b_i : t_i + 1]
                fin_layer = layer_slice[np.isfinite(layer_slice)]
                if fin_layer.size == 0:
                    continue
                pk = float(np.max(fin_layer))
                peak_list.append(pk)

                lo_b = max(0, b_i - 6)
                hi_b = max(0, b_i - 1)
                if hi_b > lo_b:
                    below = rcs_rebin[pi, lo_b:hi_b]
                    fin_below = below[np.isfinite(below) & (below > 0.0)]
                    if fin_below.size > 0:
                        pob_list.append(pk / float(np.median(fin_below)))

                g_lo = max(1, b_i - 3)
                g_hi = min(h_m.size - 1, b_i + 3)
                seg = rcs_rebin[pi, g_lo - 1 : g_hi + 1]
                if np.all(np.isfinite(seg) & (seg > 0.0)):
                    bgrad_list.append(float(np.max(np.diff(np.log(seg)) / dz_km)))

            pbl_frac = float(np.mean(in_pbl_flags)) if in_pbl_flags else 0.0
            med_pob = float(np.nanmedian(pob_list)) if pob_list else float("nan")
            pk_arr = np.asarray(peak_list, dtype=np.float64)
            dt_var = (
                float(np.nanmedian(np.abs(np.diff(pk_arr))) / np.nanmedian(pk_arr))
                if pk_arr.size >= 3 and np.nanmedian(pk_arr) > 0.0
                else float("nan")
            )
            med_bgrad = float(np.nanmedian(bgrad_list)) if bgrad_list else float("nan")

            is_pbl_layer = (
                pbl_frac >= aerosol_filter.min_pbl_containment_fraction
                and np.isfinite(med_pob)
                and med_pob < aerosol_filter.min_lower_cloud_contrast
            )
            is_smooth_aerosol_plume = (
                np.isfinite(med_pob)
                and med_pob < aerosol_filter.min_lower_cloud_contrast
                and (
                    (np.isfinite(dt_var) and dt_var < aerosol_filter.min_lower_cloud_temporal_var)
                    or (
                        not np.isfinite(dt_var)
                        and np.isfinite(med_bgrad)
                        and med_bgrad < aerosol_filter.min_short_component_base_grad_km_inv
                    )
                )
            )
            if is_pbl_layer or is_smooth_aerosol_plume:
                comp_mask = labels == comp
                cloud_out[start:stop][comp_mask] = False
                aerosol_out[start:stop][comp_mask] = True

    return cloud_out, aerosol_out


def _compute_profile_selection(
    cloud_mask: np.ndarray,
    h_m: np.ndarray,
    times_ns: np.ndarray,
    segment_ids: np.ndarray | None,
    opacity_state: np.ndarray,
    screenable: np.ndarray,
    region: np.ndarray,
    selection: CloudMaskProfileSelectionConfig,
) -> dict[str, np.ndarray]:
    """Derive per-profile cloud summaries and gap/segment-aware exclusion flags."""
    n_prof = cloud_mask.shape[0]
    layer_count = np.zeros(n_prof, dtype=np.int16)
    base_m = np.full(n_prof, np.nan, dtype=np.float32)
    top_m = np.full(n_prof, np.nan, dtype=np.float32)
    has_high = np.zeros(n_prof, dtype=np.int8)
    has_low_only = np.zeros(n_prof, dtype=np.int8)
    is_opaque = (opacity_state == OPACITY_OPAQUE).astype(np.int8)

    region_counts = np.count_nonzero(region, axis=1)
    screened_counts = np.count_nonzero(screenable & region, axis=1)
    screened_fraction = np.divide(
        screened_counts,
        region_counts,
        out=np.zeros(n_prof, dtype=np.float32),
        where=region_counts > 0,
    ).astype(np.float32)

    for idx in range(n_prof):
        detected = cloud_mask[idx] == CLOUD_DETECTED
        if not detected.any():
            continue
        padded = np.concatenate(([False], detected, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
        layer_count[idx] = np.int16(edges.shape[0])
        h_cloud = h_m[detected]
        base_m[idx] = np.float32(h_cloud[0])
        top_m[idx] = np.float32(h_cloud[-1])
        if float(h_cloud[-1]) >= selection.high_cloud_altitude_m:
            has_high[idx] = 1
        else:
            has_low_only[idx] = 1

    reason = np.zeros(n_prof, dtype=np.uint8)
    reason[has_high == 1] |= REASON_HIGH_CLOUD
    reason[is_opaque == 1] |= REASON_OPAQUE
    unscreened = screened_counts == 0
    reason[unscreened] |= REASON_UNSCREENED_PROFILE
    if selection.exclude_low_clouds:
        reason[has_low_only == 1] |= REASON_LOW_CLOUD

    direct_bad = (has_high == 1) | (is_opaque == 1)
    if selection.exclude_low_clouds:
        direct_bad = direct_bad | (has_low_only == 1)

    dilated = direct_bad.copy()
    if selection.dilation_profiles > 0 and direct_bad.any():
        for start, stop in _contiguous_time_runs(
            times_ns, selection.max_dilation_gap_seconds, segment_ids=segment_ids
        ):
            sub_bad = direct_bad[start:stop]
            if not sub_bad.any():
                continue
            sub_out = sub_bad.copy()
            for local_i in np.flatnonzero(sub_bad):
                lo = max(0, int(local_i) - selection.dilation_profiles)
                hi = min(stop - start, int(local_i) + selection.dilation_profiles + 1)
                sub_out[lo:hi] = True
            dilated[start:stop] = sub_out

    dilated_only = dilated & ~direct_bad
    reason[dilated_only] |= REASON_DILATED_NEIGHBOR
    excluded = (dilated | unscreened).astype(np.int8)

    has_aerosol_or_pbl = np.any(cloud_mask == CLOUD_AEROSOL_OR_PBL, axis=1).astype(np.int8)

    return {
        "cloud_layer_count": layer_count,
        "cloud_base_altitude_m": base_m,
        "cloud_top_altitude_m": top_m,
        "profile_has_high_cloud": has_high,
        "profile_has_low_cloud_only": has_low_only,
        "profile_has_aerosol_or_pbl_layer": has_aerosol_or_pbl,
        "profile_is_opaque": is_opaque,
        "profile_screened_fraction": screened_fraction,
        "profile_excluded": excluded,
        "profile_exclusion_reason": reason,
    }


def compute_level1_cloud_mask(
    ds_l1: xr.Dataset,
    cloud_config: CloudMaskConfig,
    *,
    config: Mapping[str, Any] | None = None,
    pbl_ds: xr.Dataset | None = None,
    source_level1_path: str | Path | None = None,
    source_level1_sha256: str | None = None,
) -> xr.Dataset:
    """Compute the 2D Level 1 cloud mask and opacity diagnostic Dataset."""
    if not cloud_config.enabled or cloud_config.detection is None or cloud_config.opacity is None or cloud_config.profile_selection is None:
        raise CloudMaskConfigurationError("Cloud mask configuration must be enabled with complete settings.")

    det = cloud_config.detection
    opa = cloud_config.opacity
    sel = cloud_config.profile_selection

    if "time" not in ds_l1.coords or ds_l1.sizes.get("time", 0) == 0:
        raise CloudMaskInputError("Level 1 dataset has no time profiles.")
    if "channel" not in ds_l1.coords or "range_corrected_signal" not in ds_l1:
        raise CloudMaskInputError("Level 1 dataset lacks channel or range_corrected_signal.")

    available_channels = [str(ch) for ch in ds_l1["channel"].values]
    if det.channel not in available_channels:
        raise CloudMaskInputError(
            f"Configured cloud-mask channel {det.channel!r} is absent from Level 1 channels {available_channels}."
        )
    if "channel_correction_success" in ds_l1:
        ch_ok = int(ds_l1["channel_correction_success"].sel(channel=det.channel).values)
        if ch_ok != 1:
            raise CloudMaskInputError(
                f"Configured cloud-mask channel {det.channel!r} failed Level 1 correction."
            )

    if "atmosphere_time" not in ds_l1.coords or ds_l1.sizes.get("atmosphere_time", 0) == 0:
        raise CloudMaskInputError("Level 1 dataset lacks atmosphere_time coordinate.")
    for atm_var in ("Atmospheric_Pressure_hPa", "Atmospheric_Temperature_K"):
        if atm_var not in ds_l1:
            raise CloudMaskInputError(f"Level 1 dataset lacks required atmospheric variable {atm_var!r}.")

    altitude_m = _altitude_meters_agl(ds_l1)
    factor, _usable, native_dz_m = _rebin_factor_and_slice(altitude_m, det.rebin_resolution_m)
    effective_dz_m = native_dz_m * factor

    times = pd.to_datetime(ds_l1["time"].values)
    times_ns = times.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    atm_times_ns = pd.to_datetime(ds_l1["atmosphere_time"].values).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    nearest_atm_idx = np.abs(times_ns[:, None] - atm_times_ns[None, :]).argmin(axis=1)

    rcs_native = np.asarray(
        ds_l1["range_corrected_signal"].sel(channel=det.channel).transpose("time", "altitude").values,
        dtype=np.float64,
    )
    sat_native = np.zeros_like(rcs_native, dtype=bool)
    if "pc_saturation_mask" in ds_l1:
        sat_native = (
            np.asarray(
                ds_l1["pc_saturation_mask"].sel(channel=det.channel).transpose("time", "altitude").values,
                dtype=np.int8,
            )
            != 0
        )
    rcs_clean_native = np.where(sat_native, np.nan, rcs_native)

    h_rebin = _rebin_mean_with_support(altitude_m, factor, 1.0)
    keep_alt = h_rebin <= det.max_altitude_m
    if not keep_alt.any():
        raise CloudMaskInputError("No rebinned altitude bins fall within detection.max_altitude_m.")
    h_m = h_rebin[keep_alt]

    rcs_rebin = _rebin_mean_with_support(rcs_clean_native, factor, det.min_rebin_valid_fraction)[:, keep_alt]
    sat_rebin = _rebin_any_flag(sat_native, factor)[:, keep_alt]

    pressure = np.asarray(ds_l1["Atmospheric_Pressure_hPa"].transpose("atmosphere_time", "altitude").values, dtype=np.float64)
    temperature = np.asarray(ds_l1["Atmospheric_Temperature_K"].transpose("atmosphere_time", "altitude").values, dtype=np.float64)
    valid_atm_native = np.isfinite(pressure) & np.isfinite(temperature) & (pressure > 0.0) & (temperature > 0.0)
    p_over_t_native = np.divide(
        pressure,
        temperature,
        out=np.full_like(pressure, np.nan, dtype=np.float64),
        where=valid_atm_native,
    )
    p_over_t_atm_rebin = _rebin_mean_with_support(p_over_t_native, factor, det.min_rebin_valid_fraction)[:, keep_alt]
    p_over_t = p_over_t_atm_rebin[nearest_atm_idx, :]
    temp_c_atm_rebin = (
        _rebin_mean_with_support(
            np.where(valid_atm_native, temperature - 273.15, np.nan),
            factor,
            det.min_rebin_valid_fraction,
        )[:, keep_alt]
    )
    temp_c_rebin = temp_c_atm_rebin[nearest_atm_idx, :]

    station_alt_m, station_alt_source = _station_altitude_m(ds_l1, config=config)
    cpt_agl_m, search_ceiling_m, tropo_fallback = _resolve_tropopause_ceiling_agl(
        ds_l1, nearest_atm_idx, station_altitude_m=station_alt_m, detection=det
    )
    region = (h_m[None, :] >= det.min_altitude_m) & (h_m[None, :] <= search_ceiling_m[:, None])

    valid_rcs = np.isfinite(rcs_rebin)
    valid_atm = np.isfinite(p_over_t) & (p_over_t > 0.0)
    ratio = np.divide(
        rcs_rebin,
        p_over_t,
        out=np.full_like(rcs_rebin, np.nan, dtype=np.float64),
        where=valid_rcs & valid_atm,
    )
    ratio_sm = _nan_aware_rolling_mean(ratio, det.smooth_bins)
    baseline, sigma = _local_percentile_and_noise(
        ratio,
        ratio_sm,
        region,
        half_window_bins=det.baseline_half_window_bins,
        baseline_percentile=det.baseline_percentile,
        smooth_bins=det.smooth_bins,
    )

    quality_flags = np.zeros(rcs_rebin.shape, dtype=np.uint8)
    quality_flags[~valid_rcs] |= BIT_MISSING_RCS
    quality_flags[sat_rebin] |= BIT_SATURATED_PC
    quality_flags[~valid_atm] |= BIT_INVALID_ATMOSPHERE
    quality_flags[~region] |= BIT_OUTSIDE_SEARCH_REGION
    nonpos_base = region & np.isfinite(baseline) & (baseline <= 0.0)
    quality_flags[nonpos_base] |= BIT_NONPOSITIVE_BASELINE
    zero_sigma = region & np.isfinite(sigma) & (sigma <= 0.0)
    quality_flags[zero_sigma] |= BIT_ZERO_NOISE_SCALE

    screenable = region & np.isfinite(ratio_sm) & np.isfinite(baseline) & (baseline > 0.0) & np.isfinite(sigma)
    above = (
        screenable
        & (ratio_sm > det.baseline_factor * baseline)
        & ((ratio_sm - baseline) > det.noise_sigma_threshold * sigma)
    )
    vertical_ok = _filter_vertical_runs(above, det.min_vertical_bins)
    persistent_cloud = _filter_temporal_persistence(
        vertical_ok,
        times_ns,
        min_profiles=det.min_persistence_profiles,
        max_gap_seconds=det.max_persistence_gap_seconds,
    )

    solar_regime = (
        np.asarray(ds_l1["solar_regime"].values).astype(str)
        if "solar_regime" in ds_l1
        else np.full(times.size, "unknown", dtype=object)
    )
    segment_ids = (
        np.asarray(ds_l1["segment_id"].values).astype(str)
        if "segment_id" in ds_l1
        else None
    )

    opacity_window_error = _compute_opacity_window_error(
        ds_l1, det.channel, altitude_m, sat_native, opa
    )
    opacity_ratio, opacity_ref, opacity_ref_snr, opacity_count, opacity_state = (
        _compute_opacity_diagnostics(
            rcs_rebin,
            h_m,
            times_ns,
            solar_regime,
            opa,
            window_error=opacity_window_error,
        )
    )

    pbl_height_m, pbl_cloud_cap_m, pbl_context_source = (
        _resolve_pbl_context_m(ds_l1, pbl_ds=pbl_ds)
        if (cloud_config.aerosol_filter is not None and cloud_config.aerosol_filter.enabled)
        else (np.full(times.size, np.nan), np.full(times.size, np.nan), "disabled")
    )
    final_cloud, aerosol_or_pbl = _classify_lower_troposphere_components(
        persistent_cloud,
        rcs_rebin,
        temp_c_rebin,
        h_m,
        times_ns,
        opacity_state,
        pbl_height_m,
        pbl_cloud_cap_m,
        max_gap_seconds=det.max_persistence_gap_seconds,
        aerosol_filter=cloud_config.aerosol_filter,
    )

    cloud_mask = np.full(rcs_rebin.shape, CLOUD_UNSCREENED, dtype=np.int8)
    cloud_mask[screenable] = CLOUD_CLEAR
    cloud_mask[aerosol_or_pbl] = CLOUD_AEROSOL_OR_PBL
    cloud_mask[final_cloud] = CLOUD_DETECTED

    profile_stats = _compute_profile_selection(
        cloud_mask, h_m, times_ns, segment_ids, opacity_state, screenable, region, sel
    )

    data_vars: dict[str, Any] = {
        "cloud_mask": (
            ("time", "altitude"),
            cloud_mask,
            {
                "long_name": "2D time-altitude cloud and lower-troposphere aerosol/PBL mask",
                "flag_values": np.array(
                    [CLOUD_UNSCREENED, CLOUD_CLEAR, CLOUD_DETECTED, CLOUD_AEROSOL_OR_PBL],
                    dtype=np.int8,
                ),
                "flag_meanings": "unscreened clear cloud aerosol_or_pbl",
            },
        ),
        "cloud_detection_quality_flags": (
            ("time", "altitude"),
            quality_flags,
            {
                "long_name": "Bitmask of Level 1 cloud detection data-quality and screening conditions",
                "flag_masks": np.array(
                    [
                        BIT_MISSING_RCS,
                        BIT_SATURATED_PC,
                        BIT_INVALID_ATMOSPHERE,
                        BIT_OUTSIDE_SEARCH_REGION,
                        BIT_NONPOSITIVE_BASELINE,
                        BIT_ZERO_NOISE_SCALE,
                    ],
                    dtype=np.uint8,
                ),
                "flag_meanings": (
                    "missing_rcs saturated_pc invalid_atmosphere "
                    "outside_search_region nonpositive_baseline zero_noise_scale"
                ),
            },
        ),
        "rebinned_range_corrected_signal": (
            ("time", "altitude"),
            rcs_rebin.astype(np.float32),
            {
                "long_name": f"Uniformly rebinned range-corrected signal ({det.channel})",
                "units": str(ds_l1["range_corrected_signal"].attrs.get("units", "a.u. m^2")),
            },
        ),
        "tropopause_cpt_agl_m": (
            ("time",),
            cpt_agl_m.astype(np.float32),
            {"long_name": "Effective cold-point tropopause height above ground level", "units": "m"},
        ),
        "tropopause_search_ceiling_m": (
            ("time",),
            search_ceiling_m.astype(np.float32),
            {"long_name": "Upper altitude bound for cloud detection (AGL)", "units": "m"},
        ),
        "tropopause_fallback_used": (
            ("time",),
            tropo_fallback,
            {
                "long_name": "Indicator that default tropopause height was used",
                "flag_values": np.array([0, 1], dtype=np.int8),
                "flag_meanings": "observed_or_reanalysis_cpt default_fallback",
            },
        ),
        "opacity_signal_ratio": (
            ("time",),
            opacity_ratio.astype(np.float32),
            {
                "long_name": (
                    f"Ratio of mean RCS ({opa.ref_low_altitude_m / 1000.0:g}-"
                    f"{opa.ref_high_altitude_m / 1000.0:g} km) to local reference percentile"
                ),
                "units": "1",
            },
        ),
        "opacity_reference_signal": (
            ("time",),
            opacity_ref.astype(np.float32),
            {
                "long_name": "Local neighbor reference RCS in opacity window",
                "units": str(ds_l1["range_corrected_signal"].attrs.get("units", "a.u. m^2")),
            },
        ),
        "opacity_reference_snr": (
            ("time",),
            opacity_ref_snr.astype(np.float32),
            {
                "long_name": "Effective signal-to-noise ratio of local opacity reference",
                "units": "1",
            },
        ),
        "opacity_reference_count": (
            ("time",),
            opacity_count,
            {"long_name": "Number of valid neighbor profiles used for opacity reference", "units": "1"},
        ),
        "opacity_state": (
            ("time",),
            opacity_state,
            {
                "long_name": "High-altitude opacity classification",
                "flag_values": np.array(
                    [OPACITY_INDETERMINATE, OPACITY_NON_OPAQUE, OPACITY_OPAQUE], dtype=np.int8
                ),
                "flag_meanings": "indeterminate non_opaque opaque",
            },
        ),
        "cloud_layer_count": (
            ("time",),
            profile_stats["cloud_layer_count"],
            {"long_name": "Number of contiguous detected cloud layers in profile", "units": "1"},
        ),
        "cloud_base_altitude_m": (
            ("time",),
            profile_stats["cloud_base_altitude_m"],
            {"long_name": "Lowest detected cloud base altitude (AGL)", "units": "m"},
        ),
        "cloud_top_altitude_m": (
            ("time",),
            profile_stats["cloud_top_altitude_m"],
            {"long_name": "Highest detected cloud top altitude (AGL)", "units": "m"},
        ),
        "profile_has_high_cloud": (
            ("time",),
            profile_stats["profile_has_high_cloud"],
            {
                "long_name": f"Profile has detected cloud at or above {sel.high_cloud_altitude_m:g} m AGL",
                "flag_values": np.array([0, 1], dtype=np.int8),
                "flag_meanings": "false true",
            },
        ),
        "profile_has_low_cloud_only": (
            ("time",),
            profile_stats["profile_has_low_cloud_only"],
            {
                "long_name": f"Profile has detected cloud strictly below {sel.high_cloud_altitude_m:g} m AGL",
                "flag_values": np.array([0, 1], dtype=np.int8),
                "flag_meanings": "false true",
            },
        ),
        "profile_has_aerosol_or_pbl_layer": (
            ("time",),
            profile_stats["profile_has_aerosol_or_pbl_layer"],
            {
                "long_name": "Profile has warm lower-troposphere aerosol/smoke/PBL layer reclassified from cloud",
                "flag_values": np.array([0, 1], dtype=np.int8),
                "flag_meanings": "false true",
            },
        ),
        "profile_is_opaque": (
            ("time",),
            profile_stats["profile_is_opaque"],
            {
                "long_name": "Profile classified as optically opaque by high-altitude signal ratio",
                "flag_values": np.array([0, 1], dtype=np.int8),
                "flag_meanings": "false true",
            },
        ),
        "profile_screened_fraction": (
            ("time",),
            profile_stats["profile_screened_fraction"],
            {"long_name": "Fraction of in-region altitude bins successfully screened", "units": "1"},
        ),
        "profile_excluded": (
            ("time",),
            profile_stats["profile_excluded"],
            {
                "long_name": "Profile excluded by candidate cloud/opacity screening policy",
                "flag_values": np.array([0, 1], dtype=np.int8),
                "flag_meanings": "retained excluded",
            },
        ),
        "profile_exclusion_reason": (
            ("time",),
            profile_stats["profile_exclusion_reason"],
            {
                "long_name": "Bitmask of profile exclusion reasons",
                "flag_masks": np.array(
                    [
                        REASON_HIGH_CLOUD,
                        REASON_OPAQUE,
                        REASON_DILATED_NEIGHBOR,
                        REASON_UNSCREENED_PROFILE,
                        REASON_LOW_CLOUD,
                    ],
                    dtype=np.uint8,
                ),
                "flag_meanings": "high_cloud opaque dilated_neighbor unscreened_profile low_cloud",
            },
        ),
        "solar_regime": (
            ("time",),
            solar_regime.astype(str),
            {"long_name": "Solar regime copied from source Level 1 profile"},
        ),
    }
    if segment_ids is not None:
        data_vars["segment_id"] = (
            ("time",),
            segment_ids.astype(str),
            {"long_name": "Solar-regime segment identifier copied from source Level 1"},
        )

    code_identity = source_code_provenance()
    attrs: dict[str, Any] = {
        "Processing_level": "Level 1 diagnostic: 2D cloud mask and opacity screening",
        "Pipeline": "LIPANCORA-CloudMask",
        "Session_ID": str(ds_l1.attrs.get("Session_ID", "")),
        "cloud_mask_schema_version": LEVEL1_CLOUD_MASK_SCHEMA_VERSION,
        "cloud_mask_method_version": LEVEL1_CLOUD_MASK_METHOD_VERSION,
        "cloud_mask_reference_prototype": PROTOTYPE_REFERENCE,
        "cloud_mask_channel": det.channel,
        "cloud_mask_native_vertical_resolution_m": float(native_dz_m),
        "cloud_mask_rebin_factor": int(factor),
        "cloud_mask_effective_vertical_resolution_m": float(effective_dz_m),
        "cloud_mask_station_altitude_m": float(station_alt_m),
        "cloud_mask_station_altitude_source": station_alt_source,
        "cloud_mask_pbl_context_source": pbl_context_source,
        "cloud_mask_molecular_proxy": "P/T proportional to molecular number density (omits two-way molecular transmittance)",
        "cloud_mask_configuration_json": json.dumps(asdict(cloud_config), sort_keys=True),
        "source_code_sha256": str(code_identity.get("source_code_sha256", "")),
        "source_repository_revision": str(code_identity.get("source_repository_revision", "")),
    }
    if source_level1_path is not None:
        attrs["Input_Level1_File"] = Path(source_level1_path).name
    if source_level1_sha256:
        attrs["source_level1_sha256"] = source_level1_sha256
    for passthrough in (
        "Station_Profile",
        "station_profile_id",
        "instrument_calibration_id",
        "level1_atmosphere_mode",
        "thermodynamic_sources_present",
        "thermodynamic_profile_source_type",
    ):
        if passthrough in ds_l1.attrs:
            attrs[passthrough] = ds_l1.attrs[passthrough]

    ds_out = xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": ("time", times.to_numpy(dtype="datetime64[ns]")),
            "altitude": (
                "altitude",
                h_m,
                {
                    "units": "m",
                    "long_name": "Uniformly rebinned altitude above ground level",
                },
            ),
        },
        attrs=attrs,
    )
    return ds_out


CLOUD_MASK_REQUIRED_VARS: tuple[str, ...] = (
    "cloud_mask",
    "cloud_detection_quality_flags",
    "rebinned_range_corrected_signal",
    "tropopause_cpt_agl_m",
    "tropopause_search_ceiling_m",
    "tropopause_fallback_used",
    "opacity_signal_ratio",
    "opacity_reference_signal",
    "opacity_reference_snr",
    "opacity_reference_count",
    "opacity_state",
    "cloud_layer_count",
    "cloud_base_altitude_m",
    "cloud_top_altitude_m",
    "profile_has_high_cloud",
    "profile_has_low_cloud_only",
    "profile_has_aerosol_or_pbl_layer",
    "profile_is_opaque",
    "profile_screened_fraction",
    "profile_excluded",
    "profile_exclusion_reason",
    "solar_regime",
)


def validate_cloud_mask_contract(ds: xr.Dataset) -> None:
    """Validate structure, coordinates, flags and schema version of a cloud-mask Dataset."""
    schema = str(ds.attrs.get("cloud_mask_schema_version", "")).strip()
    if schema not in LEVEL1_CLOUD_MASK_SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported cloud_mask_schema_version {schema!r}; expected one of "
            f"{sorted(LEVEL1_CLOUD_MASK_SUPPORTED_SCHEMA_VERSIONS)}."
        )
    for coord in ("time", "altitude"):
        if coord not in ds.coords:
            raise KeyError(f"Cloud mask dataset lacks required coordinate {coord!r}.")
    missing = [name for name in CLOUD_MASK_REQUIRED_VARS if name not in ds]
    if missing:
        raise KeyError(f"Cloud mask dataset lacks required variable(s): {missing}")
    if ds["cloud_mask"].dims != ("time", "altitude"):
        raise ValueError(f"cloud_mask must have dims ('time', 'altitude'); got {ds['cloud_mask'].dims}.")
    values = np.asarray(ds["cloud_mask"].values, dtype=np.int8)
    if not np.all(np.isin(values, (CLOUD_UNSCREENED, CLOUD_CLEAR, CLOUD_DETECTED, CLOUD_AEROSOL_OR_PBL))):
        raise ValueError("cloud_mask contains values outside {-1, 0, 1, 2}.")
    opacity_vals = np.asarray(ds["opacity_state"].values, dtype=np.int8)
    if not np.all(np.isin(opacity_vals, (OPACITY_INDETERMINATE, OPACITY_NON_OPAQUE, OPACITY_OPAQUE))):
        raise ValueError("opacity_state contains values outside {-1, 0, 1}.")


def write_cloud_mask_netcdf(
    ds_mask: xr.Dataset,
    output_path: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    source_attrs: Mapping[str, Any] | None = None,
) -> Path:
    """Write and validate a cloud-mask NetCDF atomically via temp-file + reopen + replace."""
    validate_cloud_mask_contract(ds_mask)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp.nc", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        encoding = {
            name: {"zlib": True, "complevel": 4}
            for name in ds_mask.data_vars
            if ds_mask[name].dtype.kind in {"i", "u", "f"}
        }
        ds_mask.to_netcdf(tmp_path, encoding=encoding)
        if isinstance(config, Mapping) and ("_config_file" in config or "_station_config_path" in config):
            write_netcdf_provenance(tmp_path, config, source_attrs=source_attrs)
        with xr.open_dataset(tmp_path, cache=False) as reopened:
            validate_cloud_mask_contract(reopened)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _expected_cloud_mask_figure_paths(
    output_path: Path,
    cloud_config: CloudMaskConfig,
    config: Mapping[str, Any],
) -> list[Path]:
    fig_cfg = cloud_config.figures
    if fig_cfg is None or not fig_cfg.enabled or cloud_config.detection is None:
        return []
    from milgrau.viz.config import resolve_visualization_config
    from milgrau.viz.quicklooks import channel_file_token
    from milgrau.viz.style import get_output_settings

    resolved_viz = resolve_visualization_config(config)
    output_format, _dpi = get_output_settings(dict(config))
    fig_dir = output_path.parent / "figures"
    prefix = output_path.name[: -len("_L1_cloudmask.nc")]
    token = channel_file_token(cloud_config.detection.channel)
    expected: list[Path] = []
    if fig_cfg.generate_diagnostic_panel:
        expected.append(
            cloud_mask_diagnostic_figure_path(fig_dir, prefix, token, output_format)
        )
    if fig_cfg.generate_quicklook_aligned_mask:
        expected.append(
            cloud_mask_quicklook_figure_path(
                fig_dir,
                prefix,
                token,
                max(resolved_viz.altitude_ranges_km),
                output_format,
            )
        )
    return expected


def cloud_mask_output_is_current(
    level1_path: str | Path,
    output_path: str | Path,
    cloud_config: CloudMaskConfig,
    config: Mapping[str, Any],
) -> bool:
    """Return whether an existing ``*_L1_cloudmask.nc`` matches source L1 and recipe."""
    target = Path(output_path)
    if not target.is_file():
        return False
    expected_config_json = json.dumps(asdict(cloud_config), sort_keys=True)
    try:
        l1_sha = file_sha256(level1_path)
        with xr.open_dataset(target, cache=False) as existing:
            validate_cloud_mask_contract(existing)
            if str(existing.attrs.get("source_level1_sha256", "")).strip() != l1_sha:
                return False
            if str(existing.attrs.get("cloud_mask_schema_version", "")).strip() != LEVEL1_CLOUD_MASK_SCHEMA_VERSION:
                return False
            if str(existing.attrs.get("cloud_mask_method_version", "")).strip() != LEVEL1_CLOUD_MASK_METHOD_VERSION:
                return False
            if str(existing.attrs.get("cloud_mask_configuration_json", "")).strip() != expected_config_json:
                return False
        for fig_path in _expected_cloud_mask_figure_paths(target, cloud_config, config):
            if not fig_path.is_file():
                return False
        return True
    except Exception:
        return False


def run_level1_cloud_mask(
    level1_path: str | Path,
    config: Mapping[str, Any],
    logger: logging.Logger | None = None,
    *,
    output_dir: str | Path | None = None,
    root_dir: str | Path | None = None,
) -> ExecutionResult:
    """Run the opt-in Level 1 cloud-mask diagnostic and optional figures on one L1 file."""
    started_at = time.perf_counter()
    path = Path(level1_path)
    session_id = logging_session_id(path)
    log = bind_log_context(
        logger or logging.getLogger("milgrau.level1.cloud_mask"),
        stage="cloud_mask",
        session_id=session_id,
    )
    cloud_config = resolve_cloud_mask_config(config)
    if not cloud_config.enabled:
        return ExecutionResult.skipped(
            "level1.cloud_mask",
            "Level 1 cloud-mask diagnostic disabled by configuration",
            input_path=path,
            metadata={"pipeline": "L1", "session_id": session_id},
        )

    out_path = level1_cloud_mask_output_path(path, output_dir=output_dir)
    incremental = bool(config.get("processing", {}).get("incremental", False))
    if incremental and cloud_mask_output_is_current(path, out_path, cloud_config, config):
        return ExecutionResult.skipped(
            "level1.cloud_mask",
            f"Current {out_path.name}",
            input_path=path,
            output_path=out_path,
            duration_seconds=time.perf_counter() - started_at,
            metadata={"pipeline": "L1", "session_id": session_id},
        )
    root = Path.cwd() if root_dir is None else Path(root_dir)
    try:
        l1_sha = file_sha256(path)
        with xr.open_dataset(path, cache=False) as ds_l1:
            validate_level1_contract(ds_l1)
            source_attrs = dict(ds_l1.attrs)
            ds_mask = compute_level1_cloud_mask(
                ds_l1,
                cloud_config,
                config=config,
                source_level1_path=path,
                source_level1_sha256=l1_sha,
            )
        write_cloud_mask_netcdf(ds_mask, out_path, config=config, source_attrs=source_attrs)

        figures_generated: list[str] = []
        diagnostic_figure: str = ""
        quicklook_figure: str = ""
        fig_cfg = cloud_config.figures
        if fig_cfg is not None and fig_cfg.enabled:
            from milgrau.viz.cloud_mask import (
                plot_cloud_mask_diagnostic,
                plot_cloud_mask_quicklook,
            )

            fig_dir = out_path.parent / "figures"
            prefix = out_path.name[: -len("_L1_cloudmask.nc")]
            if fig_cfg.generate_diagnostic_panel:
                diag_path = plot_cloud_mask_diagnostic(
                    ds_mask,
                    output_folder=fig_dir,
                    file_name_prefix=prefix,
                    config=dict(config),
                    root_dir=root,
                    opaque_threshold=cloud_config.opacity.opaque_fraction_threshold
                    if cloud_config.opacity is not None
                    else 0.30,
                )
                diagnostic_figure = str(diag_path)
                figures_generated.append(diagnostic_figure)
            if fig_cfg.generate_quicklook_aligned_mask:
                ql_path = plot_cloud_mask_quicklook(
                    ds_mask,
                    output_folder=fig_dir,
                    file_name_prefix=prefix,
                    config=dict(config),
                    root_dir=root,
                )
                quicklook_figure = str(ql_path)
                figures_generated.append(quicklook_figure)

        n_prof = int(ds_mask.sizes["time"])
        n_high = int(np.count_nonzero(ds_mask["profile_has_high_cloud"].values == 1))
        n_opaque = int(np.count_nonzero(ds_mask["profile_is_opaque"].values == 1))
        n_low = int(np.count_nonzero(ds_mask["profile_has_low_cloud_only"].values == 1))
        n_aero = int(np.count_nonzero(ds_mask["profile_has_aerosol_or_pbl_layer"].values == 1))
        n_excl = int(np.count_nonzero(ds_mask["profile_excluded"].values == 1))
        log.info(
            "cloud mask complete | profiles=%d high=%d opaque=%d low_only=%d aerosol_pbl=%d excluded=%d",
            n_prof,
            n_high,
            n_opaque,
            n_low,
            n_aero,
            n_excl,
        )
        return ExecutionResult.success(
            "level1.cloud_mask",
            f"Generated {out_path.name}",
            input_path=path,
            output_path=out_path,
            duration_seconds=time.perf_counter() - started_at,
            metadata={
                "pipeline": "L1",
                "session_id": session_id,
                "profiles": n_prof,
                "high_cloud_profiles": n_high,
                "opaque_profiles": n_opaque,
                "low_cloud_only_profiles": n_low,
                "aerosol_or_pbl_profiles": n_aero,
                "excluded_profiles": n_excl,
                "figures_generated": len(figures_generated),
                "diagnostic_figure": diagnostic_figure,
                "quicklook_figure": quicklook_figure,
            },
        )
    except Exception as exc:
        log.warning("cloud mask failed: %s", exc)
        return ExecutionResult.failure(
            "level1.cloud_mask",
            f"Level 1 cloud-mask diagnostic failed: {exc}",
            fatal=False,
            input_path=path,
            output_path=out_path,
            cause=exc,
            include_traceback=True,
            duration_seconds=time.perf_counter() - started_at,
            metadata={"pipeline": "L1", "session_id": session_id},
        )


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
    "CloudMaskAerosolFilterConfig",
    "CloudMaskConfig",
    "CloudMaskConfigurationError",
    "CloudMaskDetectionConfig",
    "CloudMaskFigureConfig",
    "CloudMaskInputError",
    "CloudMaskOpacityConfig",
    "CloudMaskProfileSelectionConfig",
    "OPACITY_INDETERMINATE",
    "OPACITY_NON_OPAQUE",
    "OPACITY_OPAQUE",
    "REASON_DILATED_NEIGHBOR",
    "REASON_HIGH_CLOUD",
    "REASON_LOW_CLOUD",
    "REASON_OPAQUE",
    "REASON_UNSCREENED_PROFILE",
    "candidate_cloud_mask_recipe",
    "cloud_mask_output_is_current",
    "compute_level1_cloud_mask",
    "resolve_cloud_mask_config",
    "run_level1_cloud_mask",
    "validate_cloud_mask_contract",
    "write_cloud_mask_netcdf",
]
