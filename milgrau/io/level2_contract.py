"""Contract validator for current MILGRAU Level 2 files."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import xarray as xr

from milgrau.scientific import LEVEL2_PRODUCT_SCHEMA_VERSION


_REQUIRED_VARIABLES: tuple[str, ...] = (
    "solar_elevation_deg",
    "Segment_Label",
    "Segment_Regime",
    "Segment_Start_Time_UTC",
    "Segment_End_Time_UTC",
    "effective_vertical_resolution_m",
    "source_bin_count",
    "molecular_backscatter",
    "molecular_extinction",
    "lidar_ratio_assumed_sr",
    "lidar_ratio_std_sr",
    "range_corrected_signal_block",
    "range_corrected_signal_error_block",
    "aerosol_backscatter_nominal_block",
    "aerosol_extinction_nominal_block",
    "aerosol_backscatter_mc_mean",
    "aerosol_backscatter_mc_std",
    "aerosol_backscatter_mc_q025",
    "aerosol_backscatter_mc_q975",
    "aerosol_extinction_mc_mean",
    "aerosol_extinction_mc_std",
    "aerosol_extinction_mc_q025",
    "aerosol_extinction_mc_q975",
    "mc_valid_fraction",
    "aerosol_backscatter_mean",
    "aerosol_extinction_mean",
    "temporal_support_count",
    "temporal_support_fraction",
    "retrieval_top_altitude_m",
    "rayleigh_reference_altitude_m_block",
    "rayleigh_reference_search_min_altitude_m_block",
    "rayleigh_reference_search_max_altitude_m_block",
    "rayleigh_reference_search_range_index_block",
    "rayleigh_reference_fallback_used_block",
    "rayleigh_reference_relative_slope_block",
    "rayleigh_reference_relative_variance_block",
    "rayleigh_reference_valid_fraction_block",
    "rayleigh_reference_diagnostic_cost_block",
    "rayleigh_reference_snr_median_block",
    "rayleigh_reference_effective_resolution_m_block",
    "rayleigh_reference_source_bin_count_block",
    "contiguous_path_top_altitude_m_block",
    "selection_success_fraction_block",
    "selected_reference_altitude_m_mc",
    "selected_reference_search_min_altitude_m_mc",
    "selected_reference_search_max_altitude_m_mc",
    "selected_reference_search_range_index_mc",
    "kfs_backward_valid_flag",
    "kfs_forward_valid_flag",
    "kfs_backward_endpoint_altitude_m",
    "kfs_forward_endpoint_altitude_m",
    "kfs_backward_endpoint_altitude_m_mc",
    "kfs_forward_endpoint_altitude_m_mc",
    "retrieval_input_valid_flag",
    "retrieval_input_invalid_reason",
    "retrieval_success_flag",
    "retrieval_success_fraction",
    "signal_source_flag",
    "gluing_attempted_flag",
    "gluing_success_flag",
    "single_channel_fallback_flag",
    "gluing_start_altitude_m",
    "gluing_split_altitude_m",
    "gluing_stop_altitude_m",
    "gluing_slope",
    "gluing_intercept",
    "gluing_correlation",
    "gluing_relative_rmse",
    "gluing_relative_bias",
    "requested_wavelengths",
    "processed_wavelengths",
    "failed_wavelengths",
)

_REQUIRED_COORDS: tuple[str, ...] = (
    "block_time",
    "block_start_utc",
    "block_end_utc",
    "segment_id",
    "solar_regime",
    "wavelength",
    "altitude",
    "residual_fraction",
    "mc_iteration",
)

_BINARY_FLAGS: tuple[str, ...] = (
    "retrieval_input_valid_flag",
    "retrieval_success_flag",
    "rayleigh_reference_fallback_used_block",
    "gluing_attempted_flag",
    "gluing_success_flag",
    "single_channel_fallback_flag",
    "kfs_backward_valid_flag",
    "kfs_forward_valid_flag",
)

_DIMENSION_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("block_time",), ("solar_elevation_deg",)),
    (
        ("segments",),
        ("Segment_Label", "Segment_Regime", "Segment_Start_Time_UTC", "Segment_End_Time_UTC"),
    ),
    (
        ("wavelength", "altitude"),
        (
            "effective_vertical_resolution_m",
            "source_bin_count",
            "aerosol_backscatter_mean",
            "aerosol_extinction_mean",
            "temporal_support_count",
            "temporal_support_fraction",
        ),
    ),
    (
        ("block_time", "wavelength", "altitude"),
        (
            "molecular_backscatter",
            "molecular_extinction",
            "range_corrected_signal_block",
            "range_corrected_signal_error_block",
            "aerosol_backscatter_nominal_block",
            "aerosol_extinction_nominal_block",
        ),
    ),
    (
        ("block_time", "wavelength", "residual_fraction", "altitude"),
        (
            "aerosol_backscatter_mc_mean",
            "aerosol_backscatter_mc_std",
            "aerosol_backscatter_mc_q025",
            "aerosol_backscatter_mc_q975",
            "aerosol_extinction_mc_mean",
            "aerosol_extinction_mc_std",
            "aerosol_extinction_mc_q025",
            "aerosol_extinction_mc_q975",
            "mc_valid_fraction",
        ),
    ),
    (
        ("block_time", "wavelength"),
        (
            "rayleigh_reference_altitude_m_block",
            "rayleigh_reference_search_min_altitude_m_block",
            "rayleigh_reference_search_max_altitude_m_block",
            "rayleigh_reference_search_range_index_block",
            "rayleigh_reference_fallback_used_block",
            "rayleigh_reference_relative_slope_block",
            "rayleigh_reference_relative_variance_block",
            "rayleigh_reference_valid_fraction_block",
            "rayleigh_reference_diagnostic_cost_block",
            "rayleigh_reference_snr_median_block",
            "rayleigh_reference_effective_resolution_m_block",
            "rayleigh_reference_source_bin_count_block",
            "contiguous_path_top_altitude_m_block",
            "selection_success_fraction_block",
            "kfs_backward_valid_flag",
            "kfs_forward_valid_flag",
            "kfs_backward_endpoint_altitude_m",
            "kfs_forward_endpoint_altitude_m",
            "retrieval_input_valid_flag",
            "retrieval_input_invalid_reason",
            "retrieval_success_flag",
            "signal_source_flag",
            "gluing_attempted_flag",
            "gluing_success_flag",
            "single_channel_fallback_flag",
            "gluing_start_altitude_m",
            "gluing_split_altitude_m",
            "gluing_stop_altitude_m",
            "gluing_slope",
            "gluing_intercept",
            "gluing_correlation",
            "gluing_relative_rmse",
            "gluing_relative_bias",
            "lidar_ratio_assumed_sr",
            "lidar_ratio_std_sr",
        ),
    ),
    (
        ("block_time", "wavelength", "mc_iteration"),
        (
            "selected_reference_altitude_m_mc",
            "selected_reference_search_min_altitude_m_mc",
            "selected_reference_search_max_altitude_m_mc",
            "selected_reference_search_range_index_mc",
        ),
    ),
    (
        ("block_time", "wavelength", "residual_fraction", "mc_iteration"),
        (
            "kfs_backward_endpoint_altitude_m_mc",
            "kfs_forward_endpoint_altitude_m_mc",
        ),
    ),
    (
        ("wavelength",),
        ("retrieval_top_altitude_m", "retrieval_success_fraction"),
    ),
)


def _require_names(ds: xr.Dataset, names: Iterable[str], *, coords: bool = False) -> None:
    source = ds.coords if coords else ds
    missing = [name for name in names if name not in source]
    if missing:
        kind = "coordinate" if coords else "variable"
        raise KeyError(f"Level 2 Level 2 lacks required {kind}(s): {missing}")


def _require_dims(ds: xr.Dataset, name: str, expected: tuple[str, ...]) -> None:
    observed = ds[name].dims
    if observed != expected:
        raise ValueError(f"Level 2 {name} must have dimensions {expected}; got {observed}.")


def _finite_mean(values: np.ndarray, axis: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    count = np.count_nonzero(finite, axis=axis)
    total = np.sum(np.where(finite, array, 0.0), axis=axis)
    out = np.full(np.asarray(total).shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=out, where=count > 0)
    return out


def _same_with_nan(left: np.ndarray, right: np.ndarray, *, atol: float = 0.0) -> bool:
    return bool(
        np.allclose(
            np.asarray(left, dtype=np.float64),
            np.asarray(right, dtype=np.float64),
            rtol=0.0,
            atol=atol,
            equal_nan=True,
        )
    )


def _validate_dimensions(ds: xr.Dataset) -> None:
    """Validate schema tag, required names/coords, and variable dimensions."""
    if str(ds.attrs.get("level2_product_schema_version", "")) != LEVEL2_PRODUCT_SCHEMA_VERSION:
        raise ValueError(f"Level 2 requires schema {LEVEL2_PRODUCT_SCHEMA_VERSION}.")
    _require_names(ds, _REQUIRED_VARIABLES)
    _require_names(ds, _REQUIRED_COORDS, coords=True)
    for expected_dims, names in _DIMENSION_GROUPS:
        for name in names:
            _require_dims(ds, name, expected_dims)


def _validate_segments_and_coordinates(ds: xr.Dataset) -> np.ndarray:
    """Validate solar segments, progressive altitude grid, and residual fractions."""
    block_segment = np.asarray(ds["segment_id"].values).astype(str)
    block_regime = np.asarray(ds["solar_regime"].values).astype(str)
    block_elevation = np.asarray(ds["solar_elevation_deg"].values, dtype=np.float64)
    labels = np.asarray(ds["Segment_Label"].values).astype(str)
    segment_regimes = np.asarray(ds["Segment_Regime"].values).astype(str)
    if block_segment.shape != (ds.sizes.get("block_time", 0),):
        raise ValueError("Level 2 segment_id must contain one value per block_time.")
    if block_regime.shape != block_segment.shape or set(block_regime) - {"day", "night"}:
        raise ValueError("Level 2 solar_regime must contain one day/night value per block_time.")
    if block_elevation.shape != block_segment.shape or not np.all(np.isfinite(block_elevation)):
        raise ValueError("Level 2 solar_elevation_deg must be finite for every block_time.")
    mapping = {label: regime for label, regime in zip(labels, segment_regimes, strict=True)}
    if any(segment not in mapping for segment in block_segment):
        raise ValueError("Level 2 segment_id contains values absent from Segment_Label.")
    if any(
        mapping[segment] != regime
        for segment, regime in zip(block_segment, block_regime, strict=True)
    ):
        raise ValueError("Level 2 segment_id and solar_regime disagree with the segment table.")
    if not str(ds.attrs.get("Solar_Position_Algorithm", "")).strip():
        raise ValueError("Level 2 lacks Solar_Position_Algorithm provenance.")
    try:
        solar_threshold = float(ds.attrs["Solar_Day_Night_Threshold_deg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Level 2 lacks a valid Solar_Day_Night_Threshold_deg attribute.") from exc
    if not np.isfinite(solar_threshold):
        raise ValueError("Level 2 Solar_Day_Night_Threshold_deg must be finite.")

    altitude = np.asarray(ds["altitude"].values, dtype=np.float64)
    if (
        altitude.ndim != 1
        or altitude.size < 2
        or np.any(~np.isfinite(altitude))
        or np.any(np.diff(altitude) <= 0.0)
    ):
        raise ValueError("Level 2 altitude must be finite, 1D, and strictly increasing.")
    resolution = np.asarray(ds["effective_vertical_resolution_m"].values, dtype=np.float64)
    source_count = np.asarray(ds["source_bin_count"].values, dtype=np.int64)
    if np.any(~np.isfinite(resolution)) or np.any(resolution <= 0.0):
        raise ValueError("effective_vertical_resolution_m must be finite and positive.")
    if np.any(source_count <= 0):
        raise ValueError("source_bin_count must be positive for every progressive cell.")

    residual = np.asarray(ds["residual_fraction"].values, dtype=np.float64)
    if (
        residual.ndim != 1
        or residual.size == 0
        or np.any(~np.isfinite(residual))
        or np.any(residual < 0.0)
    ):
        raise ValueError("residual_fraction must contain finite non-negative scenarios.")
    if not np.any(residual == 0.0) or np.unique(residual).size != residual.size:
        raise ValueError("residual_fraction must include unique nominal f=0.")
    return altitude


def _validate_support_and_branches(ds: xr.Dataset, altitude: np.ndarray) -> np.ndarray:
    """Validate binary flags, KFS branch invariants, and temporal support summaries."""
    for name in _BINARY_FLAGS:
        if not np.isin(np.asarray(ds[name].values), (0, 1)).all():
            raise ValueError(f"{name} must contain only 0 or 1.")

    if str(ds.attrs.get("integration_mode", "")).strip().lower() != "two_sided":
        raise ValueError("Productive integration_mode must be 'two_sided'.")
    forward_valid = np.asarray(ds["kfs_forward_valid_flag"].values, dtype=np.int8)
    forward_endpoint = np.asarray(ds["kfs_forward_endpoint_altitude_m"].values, dtype=np.float64)
    retrieval_success = np.asarray(ds["retrieval_success_flag"].values, dtype=np.int8)
    backward_valid = np.asarray(ds["kfs_backward_valid_flag"].values, dtype=np.int8)
    if not np.array_equal(retrieval_success, backward_valid):
        raise ValueError("retrieval_success_flag must equal nominal backward-branch validity.")
    backward_endpoint = np.asarray(ds["kfs_backward_endpoint_altitude_m"].values, dtype=np.float64)
    if np.any((retrieval_success == 1) & ~np.isfinite(backward_endpoint)):
        raise ValueError("Every successful retrieval requires a finite backward endpoint.")
    if np.any((forward_valid == 1) & ~np.isfinite(forward_endpoint)):
        raise ValueError("Every valid forward branch requires a finite forward endpoint.")
    if not _same_with_nan(ds["retrieval_success_fraction"].values, np.mean(retrieval_success == 1, axis=0)):
        raise ValueError("retrieval_success_fraction must equal the successful block fraction.")

    nominal_beta = np.asarray(ds["aerosol_backscatter_nominal_block"].values, dtype=np.float64)
    expected_support = np.count_nonzero(np.isfinite(nominal_beta), axis=0).astype(np.int32)
    observed_support = np.asarray(ds["temporal_support_count"].values, dtype=np.int32)
    if not np.array_equal(observed_support, expected_support):
        raise ValueError(
            "temporal_support_count must equal finite nominal block support at each altitude."
        )
    expected_fraction = expected_support.astype(np.float64) / float(ds.sizes["block_time"])
    if not _same_with_nan(ds["temporal_support_fraction"].values, expected_fraction):
        raise ValueError("temporal_support_fraction must equal temporal_support_count / block count.")
    if not _same_with_nan(ds["aerosol_backscatter_mean"].values, _finite_mean(nominal_beta, axis=0)):
        raise ValueError("aerosol_backscatter_mean must be the finite-only nominal block mean.")
    nominal_alpha = np.asarray(ds["aerosol_extinction_nominal_block"].values, dtype=np.float64)
    if not _same_with_nan(ds["aerosol_extinction_mean"].values, _finite_mean(nominal_alpha, axis=0)):
        raise ValueError("aerosol_extinction_mean must be the finite-only nominal block mean.")

    top = np.asarray(ds["retrieval_top_altitude_m"].values, dtype=np.float64)
    for wavelength_index in range(ds.sizes["wavelength"]):
        support = np.flatnonzero(observed_support[wavelength_index] > 0)
        expected_top = float(altitude[support[-1]]) if support.size else np.nan
        if not np.isclose(top[wavelength_index], expected_top, rtol=0.0, atol=1.0e-9, equal_nan=True):
            raise ValueError(
                "retrieval_top_altitude_m must match the highest altitude with period support."
            )
    return retrieval_success


def _validate_reference_and_completeness(ds: xr.Dataset, retrieval_success: np.ndarray) -> None:
    """Validate MC/reference diagnostics and wavelength completeness metadata."""
    for name, message in (
        ("mc_valid_fraction", "mc_valid_fraction must lie between 0 and 1 where finite."),
        (
            "selection_success_fraction_block",
            "selection_success_fraction_block must lie between 0 and 1 where finite.",
        ),
        (
            "rayleigh_reference_valid_fraction_block",
            "rayleigh_reference_valid_fraction_block must lie between 0 and 1.",
        ),
    ):
        values = np.asarray(ds[name].values, dtype=np.float64)
        finite = np.isfinite(values)
        if np.any((values[finite] < 0.0) | (values[finite] > 1.0)):
            raise ValueError(message)

    references = np.asarray(ds["rayleigh_reference_altitude_m_block"].values, dtype=np.float64)
    if np.any((retrieval_success == 1) & ~np.isfinite(references)):
        raise ValueError("Every successful Level 2 block requires a finite selected reference altitude.")
    selected_resolution = np.asarray(
        ds["rayleigh_reference_effective_resolution_m_block"].values, dtype=np.float64
    )
    selected_source_count = np.asarray(
        ds["rayleigh_reference_source_bin_count_block"].values, dtype=np.int64
    )
    if np.any((retrieval_success == 1) & (~np.isfinite(selected_resolution) | (selected_resolution <= 0.0))):
        raise ValueError("Every successful reference requires a positive effective resolution.")
    if np.any((retrieval_success == 1) & (selected_source_count <= 0)):
        raise ValueError("Every successful reference requires a positive native source-bin count.")

    requested = tuple(int(v) for v in np.asarray(ds["requested_wavelengths"].values).tolist())
    wavelength = tuple(int(v) for v in np.asarray(ds["wavelength"].values).tolist())
    processed = tuple(int(v) for v in np.asarray(ds["processed_wavelengths"].values).tolist())
    failed = tuple(int(v) for v in np.asarray(ds["failed_wavelengths"].values).tolist())
    if requested != wavelength:
        raise ValueError("Schema-4 wavelength coordinate must equal requested_wavelengths exactly.")
    expected_processed = tuple(
        wavelength[i] for i in range(len(wavelength)) if np.any(retrieval_success[:, i] == 1)
    )
    expected_failed = tuple(v for v in wavelength if v not in expected_processed)
    if processed != expected_processed or failed != expected_failed:
        raise ValueError("processed_wavelengths/failed_wavelengths must match Level 2 block success.")
    expected_completeness = "complete" if not failed else "partial"
    expected_status = "success" if not failed else "partial"
    if str(ds.attrs.get("product_completeness", "")) != expected_completeness:
        raise ValueError("product_completeness is inconsistent with wavelength support.")
    if str(ds.attrs.get("product_status", "")) != expected_status:
        raise ValueError("product_status is inconsistent with wavelength support.")


def validate_level2_contract(ds: xr.Dataset) -> None:
    """Validate Level 2 dimensions and scientific support semantics."""
    _validate_dimensions(ds)
    altitude = _validate_segments_and_coordinates(ds)
    retrieval_success = _validate_support_and_branches(ds, altitude)
    _validate_reference_and_completeness(ds, retrieval_success)


__all__ = ["validate_level2_contract"]
