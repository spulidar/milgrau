"""Tests for LIPANCORA Level 1 pipeline helpers."""

from __future__ import annotations

from pathlib import Path
import logging

import numpy as np
import pandas as pd
import xarray as xr

from milgrau.io.contracts import validate_level1_contract
from milgrau.level1.ingestion import load_and_prepare_level0
from milgrau.level1.lipancora import (
    _discover_level0_files,
    _level1_target_path,
    _make_level1_netcdf_safe,
    _l1_mode_matches_requested,
    apply_all_physical_corrections,
    process_single_file,
)
from milgrau.level1.pbl import estimate_pbl_timeseries
from milgrau.operations import ExecutionStatus
from milgrau.provenance import netcdf_provenance_is_complete


def _config(tmp_path: Path) -> dict:
    """Return a minimal Level 1 config rooted at one temp processed-data tree."""
    return {"directories": {"processed_data": str(tmp_path / "processed")}}


def test_discover_level0_files_ignores_figure_artifacts(tmp_path: Path) -> None:
    """Only session-root Level 0 products should be discovered."""
    session_id = "spu_20240902-2100Z_20240903-0400Z"
    root = tmp_path / "processed" / "spu" / "2024" / "09" / session_id
    root.mkdir(parents=True)
    level0 = root / f"{session_id}_L0.nc"
    level0.write_text("raw", encoding="utf-8")
    (root / f"{session_id}_L1.nc").write_text("l1", encoding="utf-8")
    figures = root / "figures"
    figures.mkdir()
    (figures / f"{session_id}_L0.nc").write_text("artifact", encoding="utf-8")

    discovered = _discover_level0_files(_config(tmp_path))

    assert discovered == [level0]


def test_make_level1_netcdf_safe_removes_timezone_from_time_coord() -> None:
    """Timezone-aware UTC coordinates should be converted to NetCDF-safe naive UTC."""
    ds = xr.Dataset(coords={"time": pd.date_range("2024-01-01T00:00:00Z", periods=2, freq="5min", tz="UTC")})

    safe = _make_level1_netcdf_safe(ds)

    assert str(safe["time"].dtype).startswith("datetime64")
    assert pd.to_datetime(safe["time"].values).tz is None


def test_radiosonde_only_uses_normal_level1_filename(tmp_path: Path) -> None:
    config = _config(tmp_path)
    level0 = tmp_path / "external_L0.nc"
    canonical = _level1_target_path(level0, config)
    assert canonical.name == "external_L0_L1.nc"
    alternate = _level1_target_path(
        level0, {**config, "_radiosonde_only_mode": True},
    )
    assert alternate.name == "external_L0_L1.nc"
    assert alternate == canonical
    assert _level1_target_path(level0, config) == canonical


def test_radiosonde_only_canonical_session_overwrites_canonical_name(tmp_path: Path) -> None:
    session = "spu_20240902-2100Z_20240903-0400Z"
    config = {
        "directories": {"processed_data": str(tmp_path)},
        "_station_catalog": {"station": {"id": "spu"}},
    }
    input_path = tmp_path / (session + "_L0.nc")
    output = _level1_target_path(
        input_path, {**config, "_radiosonde_only_mode": True},
    )
    assert output.name == session + "_L1.nc"
    assert output == _level1_target_path(input_path, config)


def test_incremental_source_mode_requires_recomputation_when_switched(
    tmp_path: Path, monkeypatch,
) -> None:
    import logging
    from milgrau.level1 import lipancora as module

    l0 = tmp_path / "example_L0.nc"
    l0.write_bytes(b"raw")
    existing = module._level1_target_path(l0, _config(tmp_path))
    xr.Dataset(attrs={
        "level1_atmosphere_mode": "radiosonde_only",
        "thermodynamic_source_priority": "radiosonde",
    }).to_netcdf(existing)
    config = {"processing": {"incremental": True}, **_config(tmp_path)}
    assert not _l1_mode_matches_requested(existing, config)
    assert _l1_mode_matches_requested(existing, {
        **config, "_radiosonde_only_mode": True,
    })
    monkeypatch.setattr(module, "incremental_enabled", lambda _cfg: True)
    monkeypatch.setattr(module, "output_is_current", lambda *a, **kw: True)
    selected, skipped = module._files_requiring_level1(
        [l0], config, logging.getLogger("test.mode.standard"),
    )
    assert selected == [l0]
    assert skipped == []

    # Replacing the radiosonde data with ERA5 requires recomputation when
    # the operator switches back to the normal LIPANCORA mode.
    xr.Dataset(attrs={
        "level1_atmosphere_mode": "standard",
        "thermodynamic_source_priority": "era5,ussa76",
    }).to_netcdf(existing)
    radio_mode = {**config, "_radiosonde_only_mode": True}
    selected, skipped = module._files_requiring_level1(
        [l0], radio_mode, logging.getLogger("test.mode.radiosonde"),
    )
    assert selected == [l0]
    assert skipped == []


def _write_synthetic_level0_for_streaming(path: Path) -> Path:
    rng = np.random.default_rng(42)
    n_time, n_channels, n_points = 4, 3, 200
    dz = 150.0  # spans 75 m .. 29925 m so 29-30 km background has ~7 bins
    z = (np.arange(n_points, dtype=np.float64) + 0.5) * dz
    raw = np.empty((n_time, n_channels, n_points), dtype=np.float64)
    # 532.AN: smooth exponential + slight noise + constant background
    raw[:, 0, :] = 120.0 * np.exp(-z / 2500.0) + 1.5 + rng.normal(0.0, 0.05, size=(n_time, n_points))
    # 532.PC: integer-like counts
    raw[:, 1, :] = np.maximum(
        0.0,
        np.round(400.0 * np.exp(-z / 3000.0) + 2.0 + rng.normal(0.0, 0.5, size=(n_time, n_points))),
    )
    # 355.PC: counts with higher signal
    raw[:, 2, :] = np.maximum(
        0.0,
        np.round(250.0 * np.exp(-z / 2800.0) + 1.0 + rng.normal(0.0, 0.4, size=(n_time, n_points))),
    )
    dark = np.zeros((3, n_channels, n_points), dtype=np.float64)
    dark[:, 0, :] = 0.2 + rng.normal(0.0, 0.01, size=(3, n_points))
    dark[:, 1, :] = 0.5
    dark[:, 2, :] = 0.3

    ds = xr.Dataset(
        data_vars={
            "Surface_Temperature_C": (("weather_time",), np.array([21.0])),
            "Surface_Pressure_hPa": (("weather_time",), np.array([930.0])),
            "Surface_Relative_Humidity_percent": (("weather_time",), np.array([55.0])),
            "Surface_Cloud_Cover_percent": (("weather_time",), np.array([10.0])),
            "Surface_Wind_Speed_kmh": (("weather_time",), np.array([8.0])),
            "solar_elevation_deg": (("time",), np.array([-10.0, -9.0, -8.0, -7.0])),
            "solar_regime": (("time",), np.array(["night", "night", "night", "night"], dtype=object)),
            "segment_id": (("time",), np.array(["seg00", "seg00", "seg00", "seg00"], dtype=object)),
            "Segment_Label": (("segments",), np.array(["seg00"], dtype=object)),
            "Segment_Regime": (("segments",), np.array(["night"], dtype=object)),
            "Segment_Start_Time_UTC": (("segments",), np.array([1704067200], dtype=np.int64)),
            "Segment_End_Time_UTC": (("segments",), np.array([1704067440], dtype=np.int64)),
            "Raw_Data_Start_Time": (("time", "nb_of_time_scales"), np.array([[0], [60], [120], [180]], dtype=np.int32)),
            "Raw_Data_Stop_Time": (("time", "nb_of_time_scales"), np.array([[60], [120], [180], [240]], dtype=np.int32)),
            "Raw_Data_Range_Resolution": (("channels",), np.array([dz, dz, dz], dtype=np.float64)),
            "Laser_Pointing_Angle": (("scan_angles",), np.array([0.0])),
            "Laser_Pointing_Angle_of_Profiles": (("time", "nb_of_time_scales"), np.zeros((n_time, 1), dtype=np.int32)),
            "Laser_Shots": (("time", "channels"), np.full((n_time, n_channels), 600, dtype=np.int32)),
            "Molecular_Calc": ((), np.array(0, dtype=np.int32)),
            "id_timescale": (("channels",), np.zeros(n_channels, dtype=np.int32)),
            "channel_string": (("channels",), np.array(["532.AN", "532.PC", "355.PC"], dtype=object)),
            "DAQ_Range": (("channels",), np.array([500.0, np.nan, np.nan])),
            "Raw_Lidar_Data": (("time", "channels", "points"), raw),
            "Background_Profile": (("time_bck", "channels", "points"), dark),
            "Background_Profile_Available": (("channels",), np.array([1, 1, 1], dtype=np.int8)),
            "Background_Laser_Shots": (("time_bck", "channels"), np.full((3, n_channels), 600, dtype=np.int32)),
            "Raw_Bck_Start_Time": (("time_bck", "nb_of_time_scales"), np.array([[0], [60], [120]], dtype=np.int32)),
            "Raw_Bck_Stop_Time": (("time_bck", "nb_of_time_scales"), np.array([[60], [120], [180]], dtype=np.int32)),
        },
        coords={"weather_time": pd.date_range("2024-01-01T00:00:00", periods=1, freq="1h")},
        attrs={
            "Session_ID": "spu_20240101-0000Z_20240101-0004Z",
            "Station_Profile": "test-profile",
            "RawData_Start_Date": "20240101",
            "RawData_Start_Time_UT": "000000",
            "RawData_Stop_Time_UT": "000400",
            "RawBck_Start_Date": "20240101",
            "RawBck_Start_Time_UT": "000000",
            "RawBck_Stop_Time_UT": "000300",
            "Solar_Day_Night_Threshold_deg": -3.0,
            "Solar_Position_Algorithm": "synthetic-test-fixture",
            "Segment_Count": 1,
        },
    )
    ds.to_netcdf(path)
    return path


def _streaming_level1_config(tmp_path: Path, *, missing_calibration_policy: str = "neutral_with_warning") -> dict:
    cfg_file = tmp_path / "config.yaml"
    station_file = tmp_path / "station.yaml"
    cfg_file.write_text("project:\n  name: MILGRAU\n", encoding="utf-8")
    station_file.write_text("station:\n  id: spu\n", encoding="utf-8")
    missing_cal: dict[str, object] = {"policy": missing_calibration_policy}
    if missing_calibration_policy == "neutral_with_warning":
        missing_cal["neutral_values"] = {
            "deadtime_us": 0.0,
            "bin_shift_bins": 0,
            "background_offset": 0.0,
        }
    return {
        "_config_file": str(cfg_file),
        "_station_config_path": str(station_file),
        "directories": {"processed_data": str(tmp_path / "processed")},
        "processing": {"incremental": False},
        "visualization": {"level1_figures": {"enabled": False}},
        "level1": {
            "background": {
                "start_altitude_m": 28500.0,
                "stop_altitude_m": 29999.0,
                "estimator": "median_mad",
                "minimum_valid_bins": 5,
                "outlier_sigma": 4.5,
            },
            "photon_counting": {"deadtime_min_denominator": 0.05},
            "pbl": {
                "reference_channel": "532.AN",
                "min_search_altitude_m": 500.0,
                "max_search_altitude_m": 4000.0,
                "smooth_bins": 5,
            },
            "missing_channel_calibration": missing_cal,
            "atmosphere": {
                "time_resolution_minutes": 60,
                "source_priority": ["ussa76"],
                "external_profile_outside_coverage": "ussa76",
            },
        },
        "_station_catalog": {
            "station": {
                "id": "spu",
                "timezone": "America/Sao_Paulo",
                "site": {"latitude": -23.5607, "longitude": -46.7398, "station_altitude_m": 766.0},
            },
            "calibrations": {
                "test-cal": {
                    "channels": {
                        "532.AN": {
                            "detector_mode": "analog",
                            "deadtime_us": 0.0,
                            "bin_shift_bins": -2,
                            "background_offset": 0.0,
                        },
                        "532.PC": {
                            "detector_mode": "photon_counting",
                            "deadtime_us": 0.0035,
                            "bin_shift_bins": -1,
                            "background_offset": 0.0,
                            "saturation": {"status": "not_characterized"},
                        },
                        "355.PC": {
                            "detector_mode": "photon_counting",
                            "deadtime_us": 0.0020,
                            "bin_shift_bins": 1,
                            "background_offset": 0.0005,
                            "saturation": {"status": "characterized", "max_rate_mhz": 25.0},
                        },
                    }
                }
            },
            "profiles": [
                {
                    "id": "test-profile",
                    "valid_from": "2020-01-01",
                    "valid_to": None,
                    "calibration_id": "test-cal",
                }
            ],
        },
    }


def test_streaming_process_single_file_matches_in_memory_corrections_exactly(tmp_path: Path) -> None:
    session_id = "spu_20240101-0000Z_20240101-0004Z"
    session_dir = tmp_path / "processed" / "spu" / "2024" / "01" / session_id
    session_dir.mkdir(parents=True)
    l0_path = _write_synthetic_level0_for_streaming(session_dir / f"{session_id}_L0.nc")
    config = _streaming_level1_config(tmp_path)
    logger = logging.getLogger("test.level1.streaming")

    # Verify lazy ingestion leaves Raw_Lidar_Data backed by disk until accessed.
    lazy_ds, _ = load_and_prepare_level0(l0_path, logger, config=config, lazy=True)
    try:
        assert not lazy_ds["Raw_Lidar_Data"]._in_memory
    finally:
        lazy_ds.close()

    # In-memory reference
    eager_ds, z_arr = load_and_prepare_level0(l0_path, logger, config=config, lazy=False)
    ref_ds = apply_all_physical_corrections(eager_ds, z_arr, config, logger)
    ref_ds = estimate_pbl_timeseries(ref_ds, z_arr, config, logger)

    # Streaming pipeline under test
    result = process_single_file((l0_path, config, logger))
    assert result.status is ExecutionStatus.OK, result.cause
    assert result.output_path is not None and result.output_path.is_file()
    assert not list(session_dir.glob("*.tmp.nc"))
    assert netcdf_provenance_is_complete(result.output_path)

    with xr.open_dataset(result.output_path, cache=False) as streamed:
        validate_level1_contract(streamed)
        assert list(streamed["channel"].values.astype(str)) == list(ref_ds["channel"].values.astype(str))
        for var_name in (
            "signal_pre_background",
            "signal_pre_background_error",
            "corrected_signal",
            "corrected_signal_error",
            "range_corrected_signal",
            "range_corrected_signal_error",
            "pc_saturation_mask",
            "PBL_Height_km",
            "background_estimate",
            "background_standard_error",
            "background_robust_scale",
            "background_valid_bins",
            "background_outlier_fraction",
            "deadtime_clipping_fraction",
            "deadtime_raw_clipping_fraction",
            "pc_observed_rate_mhz_max",
            "pc_saturation_fraction",
            "bin_shift_invalid_fraction",
            "channel_correction_success",
            "dark_current_used",
        ):
            np.testing.assert_array_equal(
                streamed[var_name].values,
                ref_ds[var_name].values,
                err_msg=f"Mismatch in {var_name}",
            )


def test_streaming_process_single_file_handles_partial_channel_failure_without_temp_files(tmp_path: Path) -> None:
    session_id = "spu_20240101-0000Z_20240101-0004Z"
    session_dir = tmp_path / "processed" / "spu" / "2024" / "01" / session_id
    session_dir.mkdir(parents=True)
    l0_path = _write_synthetic_level0_for_streaming(session_dir / f"{session_id}_L0.nc")
    config = _streaming_level1_config(tmp_path, missing_calibration_policy="error")
    # Remove calibration for 355.PC so 1 of 3 channels fails while 2 succeed.
    del config["_station_catalog"]["calibrations"]["test-cal"]["channels"]["355.PC"]

    result = process_single_file((l0_path, config, logging.getLogger("test.level1.partial")))
    assert result.status is ExecutionStatus.OK, result.cause
    assert result.metadata["channel_count"] == 2
    assert not list(session_dir.glob("*.tmp.nc"))

    with xr.open_dataset(result.output_path, cache=False) as streamed:
        validate_level1_contract(streamed)
        assert list(streamed["channel"].values.astype(str)) == ["532.AN", "532.PC"]
        assert streamed["range_corrected_signal"].shape[0] == 2


def test_o06_radiosonde_only_blocks_era5_overwrite_without_force_and_archives_on_switch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from milgrau.level1 import thermodynamics
    from milgrau.provenance import file_sha256

    monkeypatch.setattr(thermodynamics, "fetch_wyoming_radiosonde", lambda *_a, **_k: None)

    session_id = "spu_20240101-0000Z_20240101-0004Z"
    session_dir = tmp_path / "processed" / "spu" / "2024" / "01" / session_id
    session_dir.mkdir(parents=True)
    l0_path = _write_synthetic_level0_for_streaming(session_dir / f"{session_id}_L0.nc")
    l1_path = session_dir / f"{session_id}_L1.nc"

    # Seed an existing canonical ERA5 Level 1 at the canonical path.
    xr.Dataset(
        attrs={
            "level1_atmosphere_mode": "standard",
            "thermodynamic_sources_present": "era5",
            "thermodynamic_source_priority": "era5,radiosonde,ussa76",
        }
    ).to_netcdf(l1_path)
    era5_sha = file_sha256(l1_path)

    base_cfg = _streaming_level1_config(tmp_path)
    base_cfg["_station_catalog"]["station"]["radiosonde"] = {
        "station_id": "83779",
        "station_name": "Campo de Marte",
    }
    radio_cfg = {
        **base_cfg,
        "_radiosonde_only_mode": True,
        "level1": {
            **base_cfg["level1"],
            "atmosphere": {
                **base_cfg["level1"]["atmosphere"],
                "source_priority": ["radiosonde", "ussa76"],
                "radiosonde": {
                    "cache_dir": str(tmp_path / "radiosonde_cache"),
                    "synoptic_hours_utc": [0, 12],
                    "selection": "nearest",
                    "max_time_delta_hours": 12.0,
                },
            },
        },
    }

    # Without --force (_force_overwrite), overwriting ERA5 with --radiosonde-only is refused.
    blocked = process_single_file((l0_path, radio_cfg, logging.getLogger("test.o06.block")))
    assert blocked.status is ExecutionStatus.ERROR
    assert blocked.stage == "level1.mode_guard"
    assert file_sha256(l1_path) == era5_sha

    # With _force_overwrite=True, previous ERA5 L1 is archived under .revisions/ before replacement.
    forced_radio = {**radio_cfg, "_force_overwrite": True}
    replaced = process_single_file((l0_path, forced_radio, logging.getLogger("test.o06.force")))
    assert replaced.status is ExecutionStatus.OK, replaced.cause
    archived_era5 = Path(str(replaced.metadata["archived_previous_revision"]))
    assert archived_era5.is_file()
    assert archived_era5.name.endswith(".l1rev.nc")
    assert file_sha256(archived_era5) == era5_sha
    radio_sha = file_sha256(l1_path)
    assert radio_sha != era5_sha

    # Promoting back to standard archives the radiosonde_only revision too.
    promoted = process_single_file((l0_path, base_cfg, logging.getLogger("test.o06.promote")))
    assert promoted.status is ExecutionStatus.OK, promoted.cause
    archived_radio = Path(str(promoted.metadata["archived_previous_revision"]))
    assert archived_radio.is_file()
    assert file_sha256(archived_radio) == radio_sha
