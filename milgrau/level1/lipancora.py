"""LIPANCORA Level 1 pipeline orchestration."""

from __future__ import annotations

import gc
import logging
import os
import time
from pathlib import Path
from typing import Any, Final, Mapping

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr

from milgrau.incremental import output_is_current, stage_provenance_attrs
from milgrau.io.contracts import validate_level1_contract
from milgrau.io.filesystem import ensure_directories
from milgrau.io.logging_utils import bind_log_context
from milgrau.io.paths import (
    LEVEL0_SUFFIX,
    level1_output_path,
    logging_session_id,
    processed_data_root,
)
from milgrau.operations import ExecutionResult, ExecutionStatus, ExecutionSummary
from milgrau.level1.common import (
    diagnostic_vector,
    incremental_enabled,
    level0_dark_current_available,
)
from milgrau.level1.config import (
    Level1Config,
    resolve_channel_calibration,
    resolve_level1_config,
    validate_level1_config,
)
from milgrau.level1.corrections import apply_instrumental_corrections
from milgrau.level1.diagnostics import LEVEL1_SIGNAL_VARIABLE_ATTRS, finalize_correction_dataset
from milgrau.level1.figures import generate_level1_figures
from milgrau.level1.ingestion import load_and_prepare_level0
from milgrau.level1.pbl import build_pbl_height_dataarray
from milgrau.level1.thermodynamics import integrate_thermodynamics
from milgrau.provenance import file_sha256, write_netcdf_provenance

SPEED_OF_LIGHT_M_S: Final[float] = 299_792_458.0
_STREAMING_TIME_CHUNK: Final[int] = 128
_STREAMING_ALTITUDE_CHUNK: Final[int] = 4000
_STREAMING_SIGNAL_SPECS: Final[tuple[tuple[str, str, Any], ...]] = (
    ("signal_pre_background", "f4", np.float32(np.nan)),
    ("signal_pre_background_error", "f4", np.float32(np.nan)),
    ("corrected_signal", "f4", np.float32(np.nan)),
    ("corrected_signal_error", "f4", np.float32(np.nan)),
    ("range_corrected_signal", "f4", np.float32(np.nan)),
    ("range_corrected_signal_error", "f4", np.float32(np.nan)),
    ("pc_saturation_mask", "i1", None),
)


def _bin_time_us(z_arr: np.ndarray) -> float:
    if len(z_arr) < 2:
        raise ValueError("Altitude grid must contain at least two bins.")
    dz = float(z_arr[1] - z_arr[0])
    if dz <= 0.0 or not np.isfinite(dz):
        raise ValueError(f"Invalid altitude step: {dz}")
    return (2.0 * dz / SPEED_OF_LIGHT_M_S) * 1e6


def _channel_laser_shots(ds: xr.Dataset, channel_index: int) -> xr.DataArray:
    shots = ds["Laser_Shots"].isel(channel=channel_index).astype(np.float64)
    if shots.dims != ("time",):
        raise ValueError(f"Laser_Shots channel slice must have dimensions ('time',); got {shots.dims}.")
    values = np.asarray(shots.values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("Laser_Shots contains non-finite or non-positive values for the selected channel.")
    return shots.assign_coords(time=ds.time)


def _native_channel_grid(ds: xr.Dataset, channel_index: int) -> np.ndarray:
    dz = float(ds["Raw_Data_Range_Resolution"].isel(channel=channel_index).values)
    if not np.isfinite(dz) or dz <= 0.0:
        raise ValueError(f"Invalid native range resolution for channel index {channel_index}: {dz}")
    return (np.arange(ds.sizes["altitude"], dtype=np.float64) + 0.5) * dz


def _background_mask(channel_name: str, z_da: xr.DataArray, level1_config: Level1Config) -> xr.DataArray:
    bg_low = level1_config.background.start_altitude_m
    bg_high = level1_config.background.stop_altitude_m
    bg_mask = (z_da >= bg_low) & (z_da <= bg_high)
    if int(bg_mask.sum().values) < 2:
        raise ValueError(
            f"Channel {channel_name}: configured Level 1 background window "
            f"{bg_low:.1f}-{bg_high:.1f} m contains fewer than 2 native bins."
        )
    return bg_mask


def _dark_current_profile(
    ds: xr.Dataset,
    channel_index: int,
    source_z_arr: np.ndarray,
) -> tuple[xr.DataArray | None, xr.DataArray | None, bool]:
    if not level0_dark_current_available(ds, channel_index):
        return None, None, False
    dc_data = ds["Background_Profile"].isel(channel=channel_index).load()
    if dc_data.sizes.get("time_bck", 0) <= 0:
        return None, None, False
    dc_mean = dc_data.mean(dim="time_bck", skipna=True)
    if not np.isfinite(dc_mean.values).any():
        return None, None, False
    count = max(ds.sizes.get("time_bck", 1), 1)
    dc_err = dc_data.std(dim="time_bck", skipna=True) / np.sqrt(count)
    dc_mean = dc_mean.rename({"altitude": "range"}).assign_coords(range=source_z_arr)
    dc_err = dc_err.rename({"altitude": "range"}).assign_coords(range=source_z_arr)
    return dc_mean, dc_err, True


def _same_grid(source: xr.DataArray, target_z_arr: np.ndarray) -> bool:
    source_range = np.asarray(source["range"].values, dtype=np.float64)
    return source_range.shape == target_z_arr.shape and np.allclose(source_range, target_z_arr, rtol=0.0, atol=1e-9)


def _interpolate_numeric(data: xr.DataArray, target_z_arr: np.ndarray) -> xr.DataArray:
    if _same_grid(data, target_z_arr):
        return data
    return data.interp(range=target_z_arr)


def _interpolate_mask(data: xr.DataArray, target_z_arr: np.ndarray) -> xr.DataArray:
    if _same_grid(data, target_z_arr):
        return data.astype(bool)
    return data.astype(np.float32).interp(range=target_z_arr, method="nearest").fillna(0.0) >= 0.5


def _channel_result_dataset(
    channel_name: str,
    corrected: xr.DataArray,
    corrected_error: xr.DataArray,
    rcs: xr.DataArray,
    rcs_error: xr.DataArray,
    diagnostics: Mapping[str, Any],
    target_z_arr: np.ndarray,
) -> xr.Dataset:
    pre_background = _interpolate_numeric(
        diagnostics["signal_pre_background"], target_z_arr
    )
    pre_background_error = _interpolate_numeric(
        diagnostics["signal_pre_background_error"], target_z_arr
    )
    corrected = _interpolate_numeric(corrected, target_z_arr)
    corrected_error = _interpolate_numeric(corrected_error, target_z_arr)
    rcs = _interpolate_numeric(rcs, target_z_arr)
    rcs_error = _interpolate_numeric(rcs_error, target_z_arr)
    pc_saturation_mask = _interpolate_mask(diagnostics["pc_saturation_mask"], target_z_arr)
    return xr.Dataset(
        {
            "signal_pre_background": pre_background.rename({"range": "altitude"}).assign_coords(channel=channel_name).astype(np.float32),
            "signal_pre_background_error": pre_background_error.rename({"range": "altitude"}).assign_coords(channel=channel_name).astype(np.float32),
            "corrected_signal": corrected.rename({"range": "altitude"}).assign_coords(channel=channel_name).astype(np.float32),
            "corrected_signal_error": corrected_error.rename({"range": "altitude"}).assign_coords(channel=channel_name).astype(np.float32),
            "range_corrected_signal": rcs.rename({"range": "altitude"}).assign_coords(channel=channel_name).astype(np.float32),
            "range_corrected_signal_error": rcs_error.rename({"range": "altitude"}).assign_coords(channel=channel_name).astype(np.float32),
            "pc_saturation_mask": pc_saturation_mask.rename({"range": "altitude"}).assign_coords(channel=channel_name).astype(np.int8),
        }
    )


def _channel_diagnostic_record(ds: xr.Dataset, channel_name: str, diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "channel": channel_name,
        "deadtime_correction_applied": int(diagnostics["deadtime_correction_applied"]),
        "deadtime_clipping_fraction": diagnostic_vector(diagnostics, "deadtime_clipping_fraction", ds.time),
        "deadtime_raw_clipping_fraction": diagnostic_vector(diagnostics, "deadtime_raw_clipping_fraction", ds.time),
        "pc_observed_rate_mhz_max": diagnostic_vector(diagnostics, "pc_observed_rate_mhz_max", ds.time),
        "pc_saturation_fraction": diagnostic_vector(diagnostics, "pc_saturation_fraction", ds.time),
        "deadtime_min_denominator_observed": float(diagnostics["deadtime_min_denominator_observed"]),
        "deadtime_raw_min_denominator_observed": float(diagnostics["deadtime_raw_min_denominator_observed"]),
        "deadtime_min_denominator_allowed": float(diagnostics["deadtime_min_denominator_allowed"]),
        "pc_saturation_characterized": int(diagnostics["pc_saturation_characterized"]),
        "pc_saturation_rate_limit_mhz": float(diagnostics["pc_saturation_rate_limit_mhz"]),
        "bin_shift_bins": int(diagnostics["bin_shift_bins"]),
        "bin_shift_invalid_fraction": diagnostic_vector(diagnostics, "bin_shift_invalid_fraction", ds.time),
        "background_estimate": diagnostic_vector(diagnostics, "background_estimate", ds.time),
        "background_standard_error": diagnostic_vector(diagnostics, "background_standard_error", ds.time),
        "background_robust_scale": diagnostic_vector(diagnostics, "background_robust_scale", ds.time),
        "background_valid_bins": diagnostic_vector(diagnostics, "background_valid_bins", ds.time),
        "background_outlier_fraction": diagnostic_vector(diagnostics, "background_outlier_fraction", ds.time),
        "background_estimator": str(diagnostics["background_estimator"]),
    }


def _correct_single_channel(
    ds: xr.Dataset,
    source_z_arr: np.ndarray,
    target_z_arr: np.ndarray,
    channel_index: int,
    channel_name: str,
    shots: xr.DataArray,
    bin_time_us: float,
    config: Mapping[str, Any],
    level1_config: Level1Config,
) -> tuple[xr.Dataset, dict[str, Any], bool]:
    calibration = resolve_channel_calibration(config, ds, channel_name)
    z_da = xr.DataArray(source_z_arr, dims=["range"], coords={"range": source_z_arr}, attrs={"units": "m"})
    sig = (
        ds["Raw_Lidar_Data"]
        .isel(channel=channel_index)
        .load()
        .rename({"altitude": "range"})
        .assign_coords(range=source_z_arr)
    )
    bg_mask = _background_mask(channel_name, z_da, level1_config)
    is_photon = calibration.detector_mode == "photon_counting"
    dc_prof, dc_err, dark_current_used = _dark_current_profile(ds, channel_index, source_z_arr)
    corrected, corrected_error, rcs, rcs_error, diagnostics = apply_instrumental_corrections(
        sig=sig,
        z_da=z_da,
        shots=shots,
        bin_time_us=bin_time_us,
        deadtime=calibration.deadtime_us,
        shift=calibration.bin_shift_bins,
        bg_offset=calibration.background_offset,
        is_photon=is_photon,
        bg_mask=bg_mask,
        dc_prof=dc_prof,
        dc_err=dc_err,
        deadtime_min_denominator=level1_config.photon_counting.deadtime_min_denominator,
        pc_saturation_max_rate_mhz=calibration.saturation_max_rate_mhz,
        background_minimum_valid_bins=level1_config.background.minimum_valid_bins,
        background_outlier_sigma=level1_config.background.outlier_sigma,
        return_diagnostics=True,
    )
    channel_dataset = _channel_result_dataset(channel_name, corrected, corrected_error, rcs, rcs_error, diagnostics, target_z_arr)
    diagnostic_record = _channel_diagnostic_record(ds, channel_name, diagnostics)
    diagnostic_record["calibration_assumed_neutral"] = int(calibration.assumed_neutral)
    return channel_dataset, diagnostic_record, dark_current_used


def _propagate_level0_time_context(
    final_ds: xr.Dataset,
    ds_raw: xr.Dataset,
) -> xr.Dataset:
    """Copy authoritative solar/segment context from Level 0 without recomputation."""
    required = (
        "solar_elevation_deg",
        "solar_regime",
        "segment_id",
        "Segment_Label",
        "Segment_Regime",
        "Segment_Start_Time_UTC",
        "Segment_End_Time_UTC",
    )
    missing = [name for name in required if name not in ds_raw]
    if missing:
        raise KeyError(
            f"Level 0 lacks required solar/segment context for Level 1: {missing}"
        )
    result = final_ds.copy()
    for name in required:
        result[name] = ds_raw[name]
    for attr in (
        "Solar_Day_Night_Threshold_deg",
        "Solar_Position_Algorithm",
        "Segment_Count",
    ):
        if attr in ds_raw.attrs:
            result.attrs[attr] = ds_raw.attrs[attr]
    return result


def _processing_metadata(input_file: Path) -> dict[str, str]:
    return {
        "Processing_level": (
            "Level 1: raw PC observed-rate QA from acquired counts and Laser_Shots(time,channel); current productive PC order "
            "Dark Current then calibrated DeadTime with explicit numerical clipping QA; physical PC saturation only when "
            "characterized; then Bin Shift, configured Background subtraction, native-grid correction and common-grid "
            "interpolation, preserved pre-background signal, robust median/MAD background correction, corrected signal, "
            "Range Corrected Signal, uncertainty propagation, PBL, canonical thermodynamic "
            "atmosphere, Tropopause"
        ),
        "Pipeline": "MILGRAU/LIPANCORA",
        "Input_Level0_File": input_file.name,
        "Altitude_units": "m",
        "Altitude_grid_convention": "range-bin centers on finest native Raw_Data_Range_Resolution",
    }


def _level1_encoding(ds: xr.Dataset) -> dict[str, dict[str, int | bool]]:
    """Compress numeric Level 1 arrays; leave VLEN/object strings unencoded."""
    return {
        var: {"zlib": True, "complevel": 4}
        for var in ds.data_vars
        if ds[var].ndim > 0 and ds[var].dtype.kind not in {"O", "S", "U"}
    }


def _make_level1_netcdf_safe(ds: xr.Dataset) -> xr.Dataset:
    if "time" not in ds.coords:
        return ds
    time_index = pd.to_datetime(ds["time"].values)
    if getattr(time_index, "tz", None) is not None:
        time_index = time_index.tz_convert("UTC").tz_localize(None)
    return ds.assign_coords(time=time_index.to_numpy())


def _discover_level0_files(config: Mapping[str, Any]) -> list[Path]:
    in_dir = processed_data_root(config)
    discovered: list[Path] = []
    for path in sorted(in_dir.rglob(f"*{LEVEL0_SUFFIX}")):
        if "figures" in path.parts:
            continue
        discovered.append(path)
    return discovered


def _finalize_scc_after_level1(
    source_level0: Path, level1_file: Path,
    config: Mapping[str, Any], logger: logging.Logger,
) -> list[str]:
    """Finalize SCC staging only after science L1 succeeded or was verified current."""
    if (
        config.get("scc", {}).get("enabled") is not True
        or config.get("_scc_catalog", {}).get("scc_policy", {})
        .get("sounding", {}).get("enabled") is not True
    ):
        return []
    from milgrau.scc.sounding_finalize import finalize_session_soundings

    return finalize_session_soundings(source_level0, level1_file, config, logger)


def _optional_scc_sounding_issue(
    source_level0: Path, level1_file: Path,
    config: Mapping[str, Any], logger: logging.Logger,
) -> str | None:
    """Report an SCC staging issue without invalidating an already valid scientific L1."""
    try:
        _finalize_scc_after_level1(source_level0, level1_file, config, logger)
    except Exception as exc:
        logger.error(
            "SCC sounding not upload-ready; scientific L1 remains valid: %s",
            exc, exc_info=True,
        )
        return f"{type(exc).__name__}: {exc}"
    return None


def _existing_l1_atmosphere_info(path: Path) -> dict[str, Any] | None:
    """Inspect existing Level 1 atmospheric mode and sources without loading signal arrays."""
    if not path.is_file():
        return None
    try:
        with xr.open_dataset(path, cache=False) as existing:
            source_priority = [
                part.strip().lower()
                for part in str(existing.attrs.get("thermodynamic_source_priority", "")).split(",")
                if part.strip()
            ]
            sources_present = {
                part.strip().lower()
                for part in str(existing.attrs.get("thermodynamic_sources_present", "")).split(",")
                if part.strip()
            }
            explicit_mode = str(existing.attrs.get("level1_atmosphere_mode", "")).strip()
            if explicit_mode in {"standard", "radiosonde_only"}:
                mode = explicit_mode
            elif "radiosonde" in source_priority and "era5" not in source_priority:
                mode = "radiosonde_only"
            else:
                mode = "standard"
            has_era5 = "era5" in sources_present or (
                not sources_present and mode == "standard" and "era5" in source_priority
            )
            return {
                "mode": mode,
                "sources_present": sources_present,
                "has_era5": has_era5,
            }
    except (OSError, ValueError, KeyError, RuntimeError):
        return None


def _archive_previous_level1_revision(
    save_path: Path,
    previous_info: Mapping[str, Any],
    logger: logging.Logger,
) -> Path:
    """Archive an existing Level 1 NetCDF before replacing it with a different atmosphere mode."""
    import shutil

    revisions_dir = save_path.parent / ".revisions"
    ensure_directories(revisions_dir)
    previous_sha = file_sha256(save_path)
    previous_mode = str(previous_info.get("mode", "unknown")).strip() or "unknown"
    archive_path = revisions_dir / f"{save_path.stem}.{previous_mode}.{previous_sha[:12]}.l1rev.nc"
    if not archive_path.is_file():
        tmp_archive = revisions_dir / f".{archive_path.name}.{os.getpid()}.tmp"
        try:
            shutil.copy2(save_path, tmp_archive)
            os.replace(tmp_archive, archive_path)
        finally:
            _unlink_quietly(tmp_archive)
    bind_log_context(logger, stage="archive").info(
        "archived previous %s L1 revision -> %s",
        previous_mode,
        archive_path.name,
    )
    return archive_path


def _level1_target_path(level0_file: str | Path, config: Mapping[str, Any]) -> Path:
    """Use the canonical L1 path in both modes; science provenance distinguishes them."""
    return level1_output_path(level0_file, config)


def _l1_mode_matches_requested(path: Path, config: Mapping[str, Any]) -> bool:
    """A cached radiosonde L1 is never current for ERA5, or vice versa."""
    try:
        with xr.open_dataset(path, cache=False) as existing:
            source_priority = str(
                existing.attrs.get("thermodynamic_source_priority", "")
            ).split(",")
            explicit_mode = str(existing.attrs.get("level1_atmosphere_mode", "")).strip()
            stored_radiosonde = (
                explicit_mode == "radiosonde_only"
                if explicit_mode else ("radiosonde" in source_priority and "era5" not in source_priority)
            )
            requested_radiosonde = config.get("_radiosonde_only_mode", False) is True
            if stored_radiosonde != requested_radiosonde:
                return False
            # An opportunistic queue fallback is a valid L1, but a normal
            # ERA5-enabled run should be able to upgrade it when CDS recovers.
            if (
                not requested_radiosonde
                and config.get("_era5_network_allowed", True)
                and str(existing.attrs.get("cds_queue_state", "")) == "high"
            ):
                return False
            return True
    except (OSError, ValueError, KeyError):
        return False


def _dataset_satisfies_level1_contract(ds: xr.Dataset) -> bool:
    try:
        validate_level1_contract(ds)
        return True
    except Exception:
        return False


def _files_requiring_level1(
    files: list[Path],
    config: Mapping[str, Any],
    logger: logging.Logger,
) -> tuple[list[Path], list[ExecutionResult]]:
    incremental = incremental_enabled(config)
    files_to_process: list[Path] = []
    skipped_results: list[ExecutionResult] = []
    for file_path in files:
        session_id = logging_session_id(file_path)
        output_path = _level1_target_path(file_path, config)
        is_current = False
        if incremental and output_path.exists():
            if _l1_mode_matches_requested(output_path, config):
                is_current = output_is_current(
                    output_path,
                    [file_path],
                    config=config,
                    stage="level1",
                    source_sha256_attr="source_level0_sha256",
                    open_dataset_check=_dataset_satisfies_level1_contract,
                )
        if is_current:
            file_logger = bind_log_context(logger, session_id=session_id)
            bind_log_context(file_logger, stage="skip").info("up to date | %s", output_path.name)
            scc_issue = _optional_scc_sounding_issue(
                file_path, output_path, config,
                bind_log_context(file_logger, stage="scc_sounding"),
            )
            metadata = {"pipeline": "L1", "session_id": session_id}
            if scc_issue is not None:
                metadata["scc_staging_error"] = scc_issue
            skipped_results.append(
                ExecutionResult.skipped(
                    "level1.incremental",
                    "Level 1 is up to date",
                    input_path=file_path,
                    output_path=output_path,
                    metadata=metadata,
                )
            )
            config_file = config.get("_config_file")
            figure_root = (
                Path(str(config_file)).expanduser().resolve().parent
                if isinstance(config_file, str) and config_file.strip()
                else Path.cwd()
            )
            skipped_results.append(
                generate_level1_figures(
                    output_path,
                    config,
                    bind_log_context(file_logger, stage="figures"),
                    root_dir=figure_root,
                )
            )
            continue
        files_to_process.append(file_path)
    return files_to_process, skipped_results


def _log_correction_summary(
    logger: logging.Logger,
    *,
    succeeded_count: int,
    total_count: int,
    neutral_channels: list[str],
    clipped_channels: list[str],
    uncharacterized_pc: list[str],
    failed_channels: list[str],
) -> None:
    corrections_logger = bind_log_context(logger, stage="corrections")
    corrections_logger.info("%d/%d channels", succeeded_count, total_count)
    if neutral_channels:
        bind_log_context(logger, stage="calibration").warning("neutral assumed: %s", ", ".join(neutral_channels))
    if clipped_channels:
        bind_log_context(logger, stage="deadtime").warning("clipped: %s", ", ".join(clipped_channels))
    if uncharacterized_pc:
        bind_log_context(logger, stage="saturation").warning("uncharacterized PC: %s", ", ".join(uncharacterized_pc))
    if failed_channels:
        corrections_logger.warning("failed: %s", ", ".join(failed_channels))


def _stream_physical_corrections_to_netcdf(
    ds: xr.Dataset,
    z_arr: np.ndarray,
    config: Mapping[str, Any],
    logger: logging.Logger,
    target_path: Path,
) -> tuple[xr.Dataset, xr.DataArray | None, bool, bool]:
    """Correct channels one at a time, streaming 3D arrays directly to NetCDF4.

    This avoids holding all corrected channels in RAM simultaneously or
    duplicating them during ``xr.concat``, keeping peak memory bounded to a
    single channel even for high-cadence sessions with thousands of profiles.
    """
    level1_config = resolve_level1_config(config)
    pbl_config = level1_config.pbl
    pbl_logger = bind_log_context(logger, stage="pbl")

    n_time = int(ds.sizes.get("time", 0))
    n_alt = int(z_arr.size)
    use_chunks = n_time > 0 and n_alt > 0
    chunksizes = (
        1,
        min(n_time, _STREAMING_TIME_CHUNK),
        min(n_alt, _STREAMING_ALTITUDE_CHUNK),
    )

    succeeded_channels: list[str] = []
    status_records: list[tuple[str, int, int]] = []
    diagnostic_records: list[dict[str, Any]] = []
    failed_channels: list[str] = []
    uncharacterized_pc: list[str] = []
    neutral_channels: list[str] = []
    clipped_channels: list[str] = []

    pbl_da: xr.DataArray | None = None
    pbl_ref_seen = False
    pbl_ref_failed = False

    with nc.Dataset(str(target_path), "w", format="NETCDF4") as nc_out:
        nc_out.createDimension("channel", None)
        nc_out.createDimension("time", n_time)
        nc_out.createDimension("altitude", n_alt)

        signal_vars: dict[str, nc.Variable] = {}
        for var_name, dtype, fill_value in _STREAMING_SIGNAL_SPECS:
            create_kwargs: dict[str, Any] = {
                "zlib": True,
                "complevel": 4,
                "shuffle": True,
            }
            if use_chunks:
                create_kwargs["chunksizes"] = chunksizes
            if fill_value is not None:
                create_kwargs["fill_value"] = fill_value
            variable = nc_out.createVariable(
                var_name,
                dtype,
                ("channel", "time", "altitude"),
                **create_kwargs,
            )
            variable.setncatts(LEVEL1_SIGNAL_VARIABLE_ATTRS[var_name])
            signal_vars[var_name] = variable

        for ch_idx, ch_name in enumerate(ds.channel.values.astype(str)):
            if ch_name == pbl_config.reference_channel:
                pbl_ref_seen = True
            channel_logger = bind_log_context(logger, stage=ch_name)
            channel_dataset: xr.Dataset | None = None
            try:
                source_z_arr = _native_channel_grid(ds, ch_idx)
                bin_time_us = _bin_time_us(source_z_arr)
                shots = _channel_laser_shots(ds, ch_idx)
                if not np.allclose(source_z_arr, z_arr, rtol=0.0, atol=1e-9):
                    channel_logger.debug(
                        "native dz=%.6f m -> common dz=%.6f m",
                        source_z_arr[1] - source_z_arr[0],
                        z_arr[1] - z_arr[0],
                    )
                channel_dataset, diagnostic_record, dark_current_used = _correct_single_channel(
                    ds=ds,
                    source_z_arr=source_z_arr,
                    target_z_arr=z_arr,
                    channel_index=ch_idx,
                    channel_name=ch_name,
                    shots=shots,
                    bin_time_us=bin_time_us,
                    config=config,
                    level1_config=level1_config,
                )
                out_idx = len(succeeded_channels)
                for var_name, _dtype, _fill_value in _STREAMING_SIGNAL_SPECS:
                    values = channel_dataset[var_name].transpose("time", "altitude").values
                    signal_vars[var_name][out_idx, :, :] = values

                if ch_name == pbl_config.reference_channel:
                    rcs_matrix = channel_dataset["range_corrected_signal"].transpose("time", "altitude").values
                    pbl_da = build_pbl_height_dataarray(
                        rcs_matrix,
                        z_arr,
                        ds.time,
                        pbl_config,
                        pbl_logger,
                    )

                succeeded_channels.append(ch_name)
                status_records.append((ch_name, 1, int(dark_current_used)))
                diagnostic_records.append(diagnostic_record)
                clip_fraction = float(diagnostic_record["deadtime_clipping_fraction"].max(skipna=True).values)
                if clip_fraction > 0.0:
                    clipped_channels.append(f"{ch_name}({100.0 * clip_fraction:.2f}%)")
                if not bool(diagnostic_record["pc_saturation_characterized"]) and ch_name.upper().endswith(".PC"):
                    uncharacterized_pc.append(ch_name)
                if bool(diagnostic_record["calibration_assumed_neutral"]):
                    neutral_channels.append(ch_name)
                channel_logger.debug("corrected successfully | dark_current=%s", dark_current_used)
            except Exception as exc:
                if ch_name == pbl_config.reference_channel:
                    pbl_ref_failed = True
                status_records.append((ch_name, 0, 0))
                failed_channels.append(ch_name)
                channel_logger.debug("correction failed: %s", exc, exc_info=True)
            finally:
                channel_dataset = None
                gc.collect()

    if not succeeded_channels:
        raise RuntimeError("All channels failed during instrumental correction.")

    _log_correction_summary(
        logger,
        succeeded_count=len(succeeded_channels),
        total_count=ds.sizes.get("channel", 0),
        neutral_channels=neutral_channels,
        clipped_channels=clipped_channels,
        uncharacterized_pc=uncharacterized_pc,
        failed_channels=failed_channels,
    )

    meta_ds = xr.Dataset(
        coords={
            "time": ds.time,
            "channel": np.asarray(succeeded_channels, dtype=object),
            "altitude": ("altitude", z_arr),
        }
    )
    meta_ds = finalize_correction_dataset(meta_ds, status_records, diagnostic_records)
    return meta_ds, pbl_da, pbl_ref_seen, pbl_ref_failed


def _copy_netcdf_metadata(meta_path: Path, target_path: Path) -> None:
    """Copy coordinates, diagnostics, atmosphere and global attrs into target_path."""
    with nc.Dataset(str(meta_path), "r") as src, nc.Dataset(str(target_path), "a") as dst:
        src.set_auto_mask(False)
        dst.set_auto_mask(False)
        for dim_name, dim in src.dimensions.items():
            if dim_name not in dst.dimensions:
                dst.createDimension(dim_name, None if dim.isunlimited() else len(dim))

        for var_name, src_var in src.variables.items():
            if var_name in dst.variables:
                continue
            is_vlen_str = src_var.dtype is str or src_var.dtype == str
            create_kwargs: dict[str, Any] = {}
            if not is_vlen_str:
                filters = src_var.filters() or {}
                if filters.get("zlib"):
                    create_kwargs["zlib"] = True
                    create_kwargs["complevel"] = int(filters.get("complevel", 4))
                    create_kwargs["shuffle"] = bool(filters.get("shuffle", True))
                if "_FillValue" in src_var.ncattrs():
                    create_kwargs["fill_value"] = src_var.getncattr("_FillValue")
            dst_var = dst.createVariable(
                var_name,
                str if is_vlen_str else src_var.dtype,
                src_var.dimensions,
                **create_kwargs,
            )
            var_attrs = {
                attr: src_var.getncattr(attr)
                for attr in src_var.ncattrs()
                if attr != "_FillValue"
            }
            if var_attrs:
                dst_var.setncatts(var_attrs)
            if src_var.ndim == 0:
                dst_var.assignValue(src_var.getValue())
            else:
                dst_var[:] = src_var[:]

        global_attrs = {attr: src.getncattr(attr) for attr in src.ncattrs()}
        if global_attrs:
            dst.setncatts(global_attrs)


def _unlink_quietly(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def apply_all_physical_corrections(
    ds: xr.Dataset,
    z_arr: np.ndarray,
    config: Mapping[str, Any],
    logger: logging.Logger,
) -> xr.Dataset:
    """Apply corrections on native channel grids and log only aggregate operator events."""
    level1_config = resolve_level1_config(config)
    channel_datasets = []
    status_records = []
    diagnostic_records = []
    failed_channels: list[str] = []
    uncharacterized_pc: list[str] = []
    neutral_channels: list[str] = []
    clipped_channels: list[str] = []

    for ch_idx, ch_name in enumerate(ds.channel.values.astype(str)):
        channel_logger = bind_log_context(logger, stage=ch_name)
        try:
            source_z_arr = _native_channel_grid(ds, ch_idx)
            bin_time_us = _bin_time_us(source_z_arr)
            shots = _channel_laser_shots(ds, ch_idx)
            if not np.allclose(source_z_arr, z_arr, rtol=0.0, atol=1e-9):
                channel_logger.debug(
                    "native dz=%.6f m -> common dz=%.6f m",
                    source_z_arr[1] - source_z_arr[0],
                    z_arr[1] - z_arr[0],
                )
            channel_dataset, diagnostic_record, dark_current_used = _correct_single_channel(
                ds=ds,
                source_z_arr=source_z_arr,
                target_z_arr=z_arr,
                channel_index=ch_idx,
                channel_name=ch_name,
                shots=shots,
                bin_time_us=bin_time_us,
                config=config,
                level1_config=level1_config,
            )
            channel_datasets.append(channel_dataset)
            status_records.append((ch_name, 1, int(dark_current_used)))
            diagnostic_records.append(diagnostic_record)
            clip_fraction = float(diagnostic_record["deadtime_clipping_fraction"].max(skipna=True).values)
            if clip_fraction > 0.0:
                clipped_channels.append(f"{ch_name}({100.0 * clip_fraction:.2f}%)")
            if not bool(diagnostic_record["pc_saturation_characterized"]) and ch_name.upper().endswith(".PC"):
                uncharacterized_pc.append(ch_name)
            if bool(diagnostic_record["calibration_assumed_neutral"]):
                neutral_channels.append(ch_name)
            channel_logger.debug("corrected successfully | dark_current=%s", dark_current_used)
        except Exception as exc:
            status_records.append((ch_name, 0, 0))
            failed_channels.append(ch_name)
            channel_logger.debug("correction failed: %s", exc, exc_info=True)

    if not channel_datasets:
        raise RuntimeError("All channels failed during instrumental correction.")

    _log_correction_summary(
        logger,
        succeeded_count=len(channel_datasets),
        total_count=ds.sizes.get("channel", 0),
        neutral_channels=neutral_channels,
        clipped_channels=clipped_channels,
        uncharacterized_pc=uncharacterized_pc,
        failed_channels=failed_channels,
    )

    final_ds = xr.concat(channel_datasets, dim="channel")
    return finalize_correction_dataset(final_ds, status_records, diagnostic_records)


def process_single_file(args: tuple[str | Path, Mapping[str, Any], logging.Logger]) -> ExecutionResult:
    nc_path, config, logger = args
    started_at = time.perf_counter()
    nc_file = Path(nc_path)
    session_id = logging_session_id(nc_file)
    file_logger = bind_log_context(logger, session_id=session_id)
    save_path: Path | None = None
    staging_path: Path | None = None
    meta_path: Path | None = None
    ds_raw: xr.Dataset | None = None
    stage = "level1.initialize"
    try:
        stage = "level1.configuration"
        validate_level1_config(config)
        level1_config = resolve_level1_config(config)
        stage = "level1.output_path"
        save_path = _level1_target_path(nc_file, config)
        requested_mode = (
            "radiosonde_only" if config.get("_radiosonde_only_mode", False) else "standard"
        )
        previous_l1_info = _existing_l1_atmosphere_info(save_path)
        if (
            requested_mode == "radiosonde_only"
            and previous_l1_info is not None
            and previous_l1_info.get("has_era5")
            and not config.get("_force_overwrite", False)
        ):
            message = (
                f"Refusing to overwrite existing ERA5 Level 1 ({save_path.name}) "
                "with --radiosonde-only without --force."
            )
            bind_log_context(file_logger, stage="mode_guard").error("%s", message)
            return ExecutionResult.failure(
                "level1.mode_guard",
                message,
                fatal=False,
                input_path=nc_file,
                output_path=save_path,
                cause=PermissionError(message),
                duration_seconds=time.perf_counter() - started_at,
                metadata={
                    "pipeline": "L1",
                    "session_id": session_id,
                    "existing_atmosphere_mode": str(previous_l1_info.get("mode", "standard")),
                    "requested_atmosphere_mode": requested_mode,
                },
            )
        ensure_directories(save_path.parent)
        pid = os.getpid()
        staging_path = save_path.parent / f".{save_path.name}.{pid}.tmp.nc"
        meta_path = save_path.parent / f".{save_path.name}.{pid}.meta.tmp.nc"

        stage = "level1.ingestion"
        source_level0_sha256 = file_sha256(nc_file)
        ds_raw, z_arr = load_and_prepare_level0(
            nc_file,
            bind_log_context(file_logger, stage="ingestion"),
            config=config,
            lazy=True,
        )
        source_provenance = dict(ds_raw.attrs)
        bind_log_context(file_logger, stage="start").info("%d channels", ds_raw.sizes.get("channel", 0))

        stage = "level1.corrections"
        meta_ds, pbl_da, pbl_ref_seen, pbl_ref_failed = _stream_physical_corrections_to_netcdf(
            ds_raw,
            z_arr,
            config,
            file_logger,
            staging_path,
        )
        channel_count = int(meta_ds.sizes.get("channel", 0))

        stage = "level1.session_context"
        meta_ds = _propagate_level0_time_context(meta_ds, ds_raw)

        stage = "level1.pbl"
        pbl_logger = bind_log_context(file_logger, stage="pbl")
        if pbl_da is not None:
            meta_ds["PBL_Height_km"] = pbl_da
        elif not pbl_ref_seen:
            pbl_logger.warning("unavailable | reference channel %s absent", level1_config.pbl.reference_channel)
        elif pbl_ref_failed:
            pbl_logger.warning("unavailable | %s correction failed", level1_config.pbl.reference_channel)

        stage = "level1.thermodynamics"
        meta_ds = integrate_thermodynamics(meta_ds, config, bind_log_context(file_logger, stage="atmosphere"))
        meta_ds.attrs.update(source_provenance)
        meta_ds.attrs.update(_processing_metadata(nc_file))
        meta_ds.attrs["level1_atmosphere_mode"] = (
            "radiosonde_only" if config.get("_radiosonde_only_mode", False)
            else "standard"
        )
        meta_ds = _make_level1_netcdf_safe(meta_ds)
        provenance_source = {**source_provenance, **dict(meta_ds.attrs)}

        ds_raw.close()
        ds_raw = None

        stage = "level1.write"
        meta_ds.to_netcdf(meta_path, encoding=_level1_encoding(meta_ds))
        meta_ds.close()
        meta_ds = None
        _copy_netcdf_metadata(meta_path, staging_path)
        _unlink_quietly(meta_path)
        meta_path = None

        stage = "level1.validation"
        with xr.open_dataset(staging_path, cache=False) as staged_ds:
            validate_level1_contract(staged_ds)

        stage = "level1.write"
        from milgrau.scientific import (
            LEVEL1_METHOD_VERSION,
            LEVEL1_PRODUCT_SCHEMA_VERSION,
        )

        provenance_attrs = write_netcdf_provenance(
            staging_path,
            config,
            source_attrs=provenance_source,
            extra_attrs={
                "level1_product_schema_version": LEVEL1_PRODUCT_SCHEMA_VERSION,
                "level1_method_version": LEVEL1_METHOD_VERSION,
                **stage_provenance_attrs(
                    "level1",
                    config,
                    source_sha256=source_level0_sha256,
                ),
            },
        )
        archived_revision: Path | None = None
        if (
            previous_l1_info is not None
            and save_path.is_file()
            and previous_l1_info.get("mode") != requested_mode
        ):
            archived_revision = _archive_previous_level1_revision(
                save_path, previous_l1_info, file_logger,
            )
        os.replace(staging_path, save_path)
        staging_path = None
        gc.collect()

        bind_log_context(file_logger, stage="provenance").debug(
            "MILGRAU=%s | config=%s | station=%s | profile=%s | calibration=%s",
            provenance_attrs.get("software_version", "-"),
            provenance_attrs.get("processing_configuration_file", "-"),
            provenance_attrs.get("station_configuration_file", "-"),
            provenance_attrs.get("station_profile_id", "-"),
            provenance_attrs.get("instrument_calibration_id", "-"),
        )

        config_file = config.get("_config_file")
        figure_root = (
            Path(str(config_file)).expanduser().resolve().parent
            if isinstance(config_file, str) and config_file.strip()
            else Path.cwd()
        )
        figure_result = generate_level1_figures(
            save_path,
            config,
            bind_log_context(file_logger, stage="figures"),
            root_dir=figure_root,
        )
        scc_issue = _optional_scc_sounding_issue(
            nc_file, save_path, config,
            bind_log_context(file_logger, stage="scc_sounding"),
        )
        metadata = {
            "pipeline": "L1",
            "session_id": session_id,
            "channel_count": channel_count,
            "figure_status": figure_result.status.value,
            "atmosphere_mode": requested_mode,
        }
        if archived_revision is not None:
            metadata["archived_previous_revision"] = str(archived_revision)
        if scc_issue is not None:
            metadata["scc_staging_error"] = scc_issue
        return ExecutionResult.success(
            "level1.complete",
            "Level 1 generated",
            input_path=nc_file,
            output_path=save_path,
            duration_seconds=time.perf_counter() - started_at,
            metadata=metadata,
        )
    except Exception as exc:
        return ExecutionResult.failure(
            stage,
            "Level 1 processing failed",
            input_path=nc_file,
            output_path=save_path,
            cause=exc,
            include_traceback=True,
            duration_seconds=time.perf_counter() - started_at,
            metadata={"pipeline": "L1", "session_id": session_id},
        )
    finally:
        if ds_raw is not None:
            ds_raw.close()
        _unlink_quietly(meta_path)
        _unlink_quietly(staging_path)
        gc.collect()


def process_level_1(config: Mapping[str, Any], logger: logging.Logger) -> ExecutionSummary:
    validate_level1_config(config)
    in_dir = processed_data_root(config)
    files = _discover_level0_files(config)
    if not files:
        bind_log_context(logger, stage="discovery").warning("no Level 0 files found | %s", in_dir)
        return ExecutionSummary.from_results(
            [ExecutionResult.skipped("level1.discovery", "No Level 0 NetCDF files found", input_path=in_dir, metadata={"pipeline": "L1"})]
        )
    files_to_process, skipped_results = _files_requiring_level1(files, config, logger)
    if not files_to_process:
        bind_log_context(logger, stage="summary").info(
            "all Level 1 scientific products are current; figures checked"
        )
        return ExecutionSummary.from_results(skipped_results)
    bind_log_context(logger, stage="queue").info(
        "%d files to process | %d skipped", len(files_to_process), len(skipped_results)
    )
    results = list(skipped_results)
    for file_path in files_to_process:
        session_id = logging_session_id(file_path)
        file_logger = bind_log_context(logger, session_id=session_id)
        result = process_single_file((str(file_path), config, file_logger))
        if result.status is ExecutionStatus.OK:
            duration = 0.0 if result.duration_seconds is None else result.duration_seconds
            channel_count = int(result.metadata.get("channel_count", 0))
            bind_log_context(file_logger, stage="done").info(
                "%d channels | %s | %.1f s", channel_count, result.output_path.name if result.output_path else "no output", duration
            )
        elif result.status is ExecutionStatus.ERROR:
            bind_log_context(file_logger, stage=result.stage.removeprefix("level1.")).error(
                "%s | %s", result.message, result.cause or "unknown failure"
            )
            if result.traceback:
                file_logger.debug("failure traceback\n%s", result.traceback)
        results.append(result)
        gc.collect()
    return ExecutionSummary.from_results(results)
