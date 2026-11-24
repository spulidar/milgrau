"""Tests for Level 0 NetCDF writing and station-owned metadata."""

from __future__ import annotations

import logging
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from milgrau.io.contracts import validate_level0_contract
from milgrau.level0 import libids
from milgrau.level0.netcdf import (
    build_level0_netcdf,
    scc_measurement_id,
    validate_lidar_tensors,
)

SESSION_ID = "spu_20240101-0000Z_20240101-0010Z"


def _config() -> dict:
    site = {"latitude": -23.5615, "longitude": -46.7383, "station_altitude_m": 740.0}
    return {
        "physics": {"vertical_resolution_m": 7.5},
        "level0": {"solar_regime": {"day_night_threshold_deg": -3.0}},
        "level1": {"background": {"start_altitude_m": 29000.0, "stop_altitude_m": 29999.0}},
        "_station_catalog": {
            "station": {
                "id": "spu",
                "name": "SPU-Lidar",
                "institution": "IPEN/USP",
                "timezone": "America/Sao_Paulo",
                "site": dict(site),
                "lidar_geometry": {"pointing_angle_deg_from_zenith": 0.0},
            }
        },
        "_resolved_station": {
            "station_id": "spu",
            "station_name": "SPU-Lidar",
            "profile_id": "spu-test",
            "calibration_id": "spu-channel-corrections-v1",
            "timezone": "America/Sao_Paulo",
            "site": dict(site),
            "scc_available": True,
            "scc_configuration_id": 484,
            "scc_configuration_name": "test SCC",
            "channel_ids": {"532.AN": 722, "532.PC": 716},
            "lr_input": {},
        },
    }


def _group_df(tmp_path: Path, include_dark_current: bool = True) -> pd.DataFrame:
    records = [
        {"filepath": str(tmp_path / "meas_0001"), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:05:00Z"), "original_session_id": SESSION_ID, "association_method": "measurement", "dark_current_association_delta_hours": np.nan, "solar_elevation_deg": -35.0, "solar_regime": "night", "segment_id": "seg00", "_profile_index": 0},
        {"filepath": str(tmp_path / "meas_0002"), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:05:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:10:00Z"), "original_session_id": SESSION_ID, "association_method": "measurement", "dark_current_association_delta_hours": np.nan, "solar_elevation_deg": -34.0, "solar_regime": "night", "segment_id": "seg00", "_profile_index": 1},
    ]
    if include_dark_current:
        records.append({"filepath": str(tmp_path / "dark_0001"), "meas_type": "dark_current", "start_time_utc": pd.Timestamp("2023-12-31T23:40:00Z"), "stop_time": pd.Timestamp("2023-12-31T23:45:00Z"), "original_session_id": SESSION_ID, "association_method": "nearest_session", "dark_current_association_delta_hours": 0.5})
    return pd.DataFrame.from_records(records)




def _weather_data(
    temperature_c: float = 23.0,
    pressure_hpa: float = 935.0,
) -> dict:
    return {
        "weather_time": np.array(
            ["2024-01-01T00:00:00", "2024-01-01T01:00:00"],
            dtype="datetime64[ns]",
        ),
        "temperature_c": np.array([temperature_c, temperature_c], dtype=np.float64),
        "pressure_hpa": np.array([pressure_hpa, pressure_hpa], dtype=np.float64),
        "relative_humidity_percent": np.array([60.0, 61.0], dtype=np.float64),
        "cloud_cover_percent": np.array([20.0, 25.0], dtype=np.float64),
        "wind_speed_kmh": np.array([5.0, 6.0], dtype=np.float64),
        "source": "synthetic",
        "cadence": "hourly",
    }

def _lidar_data() -> dict:
    return {
        "channels": ["532.AN", "532.PC"],
        "shots": 1200,
        "laser_shots": np.array([[1200, 2400], [1300, 2600]], dtype=np.int32),
        "channel_metadata": {
            "532.AN": {"is_pc": False, "bin_width_m": 7.5, "daq_range_mV": 500.0},
            "532.PC": {"is_pc": True, "bin_width_m": 15.0, "daq_range_mV": np.nan},
        },
        "tensors": {
            "532.AN": np.ones((2, 4), dtype=np.float64),
            "532.PC": np.ones((2, 4), dtype=np.float64) * 2.0,
        },
    }


def test_scc_measurement_id_uses_utc_start_and_station_code() -> None:
    assert scc_measurement_id(
        pd.Timestamp("2024-09-13T15:49:32Z"), "spu"
    ) == "20240913spu1549"
    assert scc_measurement_id(
        pd.Timestamp("2024-09-13T12:49:32-03:00"), "SPU"
    ) == "20240913spu1549"
    with pytest.raises(ValueError, match="three-character"):
        scc_measurement_id(pd.Timestamp("2024-09-13T15:49:32Z"), "spu-raman")
    with pytest.raises(ValueError, match="timezone-aware"):
        scc_measurement_id(pd.Timestamp("2024-09-13T15:49:32"), "spu")


def test_primary_level0_never_receives_scc_measurement_id(tmp_path: Path) -> None:
    output_path = tmp_path / "primary_L0.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), _config(), logging.getLogger("test.primary"),
    )
    with xr.open_dataset(output_path) as ds:
        assert ds.attrs["Session_ID"] == SESSION_ID
        assert "Measurement_ID" not in ds.attrs


def test_scc_level0_references_only_matching_lr_ancillary(tmp_path: Path) -> None:
    output_path = tmp_path / "test_day_L0_scc.nc"
    config = _config()
    config["_resolved_station"]["lr_input"] = {"532.AN": 0}
    config["_scc_lr_file_name"] = "lr_20240101spu00.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), config, logging.getLogger("test.scc_lr"),
        scc_export=True,
    )
    with xr.open_dataset(output_path) as ds:
        assert ds.attrs["LR_File_Name"] == "lr_20240101spu00.nc"
        assert int(ds["LR_Input"].values[0]) == 0

    primary = tmp_path / "test_L0.nc"
    build_level0_netcdf(
        str(primary), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), config, logging.getLogger("test.scc_lr_primary"),
    )
    with xr.open_dataset(primary) as ds:
        assert "LR_File_Name" not in ds.attrs
        assert "Measurement_ID" not in ds.attrs


def test_validate_lidar_tensors_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        validate_lidar_tensors({"532.AN": np.ones((2, 4)), "532.PC": np.ones((3, 4))}, ["532.AN", "532.PC"])


def test_build_level0_netcdf_writes_resolved_station_and_scc_metadata(tmp_path: Path) -> None:
    output_path = tmp_path / "level0_scc.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), _config(), logging.getLogger("test"),
        scc_export=True,
    )
    with xr.open_dataset(output_path) as ds:
        validate_level0_contract(ds)
        np.testing.assert_array_equal(ds["Laser_Shots"].values, np.array([[1200, 2400], [1300, 2600]], dtype=np.int32))
        np.testing.assert_allclose(ds["Raw_Data_Range_Resolution"].values, np.array([7.5, 15.0]))
        np.testing.assert_allclose(ds["Background_Low"].values, np.array([29000.0, 29000.0]))
        np.testing.assert_allclose(ds["Background_High"].values, np.array([29999.0, 29999.0]))
        np.testing.assert_array_equal(ds["channel_ID"].values, np.array([722, 716]))
        np.testing.assert_allclose(ds["Laser_Pointing_Angle"].values, np.array([0.0]))
        assert ds.attrs["System"] == "SPU-Lidar"
        assert ds.attrs["Station_Profile"] == "spu-test"
        assert ds.attrs["Session_ID"] == SESSION_ID
        assert ds.attrs["Measurement_ID"] == "20240101spu0000"
        assert ds.attrs["measurement_start_time"] == "2024-01-01T00:00:00Z"
        assert ds.attrs["measurement_end_time"] == "2024-01-01T00:10:00Z"
        assert ds.attrs["session_duration_seconds"] == pytest.approx(600.0)
        assert ds.attrs["timezone"] == "America/Sao_Paulo"
        assert ds.attrs["Latitude_degrees_north"] == pytest.approx(-23.5615)
        assert ds.attrs["Longitude_degrees_east"] == pytest.approx(-46.7383)
        assert "DAQ_Range" in ds
        assert ds["Surface_Temperature_C"].dims == ("weather_time",)
        assert ds["Surface_Pressure_hPa"].dims == ("weather_time",)
        assert ds.sizes["weather_time"] == 2
        assert ds["solar_elevation_deg"].dims == ("time",)
        assert ds["solar_regime"].values.astype(str).tolist() == ["night", "night"]
        assert ds["segment_id"].values.astype(str).tolist() == ["seg00", "seg00"]
        assert ds["Segment_Label"].values.astype(str).tolist() == ["seg00"]
        assert ds["Segment_Regime"].values.astype(str).tolist() == ["night"]
        assert ds.attrs["Solar_Day_Night_Threshold_deg"] == pytest.approx(-3.0)
        assert float(ds["Temperature_at_Lidar_Station"].values) == pytest.approx(23.0)
        assert float(ds["Pressure_at_Lidar_Station"].values) == pytest.approx(935.0)
        assert float(ds["DAQ_Range"].isel(channels=0).values) == 500.0
        assert float(ds["DAQ_Range"].isel(channels=1).values) > 1e30





def test_grouped_scc_records_source_segments_and_gap_state(tmp_path: Path) -> None:
    config = _config()
    config["_resolved_station"].update(
        {
            "solar_regime": "day",
            "source_segments": "seg00,seg02",
            "source_segment_count": 2,
            "contains_time_gaps": True,
        }
    )
    group = _group_df(tmp_path, False).copy()
    group["solar_regime"] = "day"
    group["segment_id"] = ["seg00", "seg02"]

    output_path = tmp_path / "grouped_day_scc.nc"
    build_level0_netcdf(
        str(output_path),
        SESSION_ID,
        _lidar_data(),
        group,
        _weather_data(),
        config,
        logging.getLogger("test.grouped_scc"),
        scc_export=True,
    )

    with xr.open_dataset(output_path) as ds:
        assert ds.attrs["Solar_Regime"] == "day"
        assert ds.attrs["Measurement_ID"] == "20240101spu0000"
        assert ds.attrs["Source_Segments"] == "seg00,seg02"
        assert int(ds.attrs["Source_Segment_Count"]) == 2
        assert int(ds.attrs["Contains_Time_Gaps"]) == 1
        assert ds["Segment_Label"].values.astype(str).tolist() == [
            "seg00",
            "seg02",
        ]
        assert ds["Segment_Regime"].values.astype(str).tolist() == [
            "day",
            "day",
        ]


def test_scc_cache_rejects_old_export_without_measurement_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    config["_resolved_station"].update(
        {
            "solar_regime": "night",
            "source_segments": "seg00",
            "source_segment_count": 1,
            "contains_time_gaps": False,
            "scc_channels": ["532.AN", "532.PC"],
        }
    )
    path = tmp_path / "regression_night_L0_scc.nc"
    build_level0_netcdf(
        str(path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), config, logging.getLogger("test.scc_cache"),
        scc_export=True,
    )
    # This test targets only SCC metadata, not the separate provenance check.
    monkeypatch.setattr(libids, "_primary_output_satisfies_contract", lambda _path: True)
    assert libids._scc_output_satisfies_context(
        path, config["_resolved_station"]
    )
    with nc.Dataset(path, "a") as ds:
        ds.delncattr("Measurement_ID")
    assert not libids._scc_output_satisfies_context(
        path, config["_resolved_station"]
    )


def test_pointing_angle_has_no_physics_fallback(tmp_path: Path) -> None:
    output_path = tmp_path / "level0_pointing.nc"
    config = _config()
    config["physics"]["laser_pointing_angle_deg"] = 17.0
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), config, logging.getLogger("test")
    )
    with xr.open_dataset(output_path) as ds:
        np.testing.assert_allclose(ds["Laser_Pointing_Angle"].values, np.array([0.0]))


def test_build_level0_netcdf_requires_station_pointing_geometry(tmp_path: Path) -> None:
    config = _config()
    del config["_station_catalog"]["station"]["lidar_geometry"]
    with pytest.raises(RuntimeError, match="lidar_geometry"):
        build_level0_netcdf(
            str(tmp_path / "missing_geometry.nc"), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
            _weather_data(), config, logging.getLogger("test")
        )


def test_build_level0_netcdf_rejects_missing_native_bin_width_even_with_legacy_vertical_resolution(tmp_path: Path) -> None:
    output_path = tmp_path / "level0_missing_bin_width.nc"
    lidar_data = _lidar_data()
    lidar_data["channel_metadata"]["532.PC"].pop("bin_width_m")
    config = _config()
    config["physics"]["vertical_resolution_m"] = 7.5

    with pytest.raises(RuntimeError, match="range resolution cannot be invented"):
        build_level0_netcdf(
            str(output_path), SESSION_ID, lidar_data, _group_df(tmp_path, False),
            _weather_data(), config, logging.getLogger("test")
        )


def test_build_level0_netcdf_requires_explicit_background_window(tmp_path: Path) -> None:
    config = _config()
    del config["level1"]
    with pytest.raises(RuntimeError, match="level1.*background"):
        build_level0_netcdf(
            str(tmp_path / "missing_background.nc"), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
            _weather_data(), config, logging.getLogger("test")
        )


def test_build_level0_netcdf_rejects_unexplained_time_axis_mismatch(tmp_path: Path) -> None:
    output_path = tmp_path / "level0_mismatch.nc"
    lidar_data = _lidar_data()
    lidar_data["tensors"] = {"532.AN": np.ones((1, 4)), "532.PC": np.ones((1, 4)) * 2.0}
    with pytest.raises(RuntimeError, match="Time axis mismatch"):
        build_level0_netcdf(
            str(output_path), SESSION_ID, lidar_data, _group_df(tmp_path, False),
            _weather_data(), _config(), logging.getLogger("test"),
        )
    assert not output_path.exists()
    assert not list(tmp_path.glob("*.tmp.nc"))


def test_build_level0_netcdf_rejects_missing_resolved_scc_channel_id(tmp_path: Path) -> None:
    config = _config()
    config["_resolved_station"]["channel_ids"] = {"532.AN": 722}
    with pytest.raises(RuntimeError, match="no SCC channel ID"):
        build_level0_netcdf(
            str(tmp_path / "missing_channel_id.nc"), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
            _weather_data(), config, logging.getLogger("test")
        )


def test_legacy_hardware_map_cannot_override_resolved_station_mapping(tmp_path: Path) -> None:
    output_path = tmp_path / "level0_resolved_ids.nc"
    config = _config()
    config["hardware"] = {"name_to_id": {"532.AN": 1, "532.PC": 2}}
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), config, logging.getLogger("test")
    )
    with xr.open_dataset(output_path) as ds:
        np.testing.assert_array_equal(ds["channel_ID"].values, np.array([722, 716]))


def test_missing_surface_weather_is_persisted_as_nan_without_25_940_fallback(tmp_path: Path) -> None:
    output_path = tmp_path / "level0_missing_weather.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(np.nan, np.nan), _config(), logging.getLogger("test")
    )
    with xr.open_dataset(output_path) as ds:
        assert np.isnan(ds["Surface_Temperature_C"].values).all()
        assert np.isnan(ds["Surface_Pressure_hPa"].values).all()
        assert np.isnan(float(ds["Temperature_at_Lidar_Station"].values))
        assert np.isnan(float(ds["Pressure_at_Lidar_Station"].values))


def test_build_level0_netcdf_writes_dark_current_scc_times_and_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import milgrau.level0.netcdf as netcdf_module
    monkeypatch.setattr(
        netcdf_module,
        "parse_licel_group",
        lambda files, logger: {
            "channels": ["532.AN", "532.PC"],
            "tensors": {"532.AN": np.ones((1, 4)) * 0.1, "532.PC": np.ones((1, 4)) * 0.2},
            "laser_shots": np.array([[111, 222]], dtype=np.int32),
        },
    )
    output_path = tmp_path / "level0.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, True),
        _weather_data(), _config(), logging.getLogger("test")
    )
    with xr.open_dataset(output_path) as ds:
        validate_level0_contract(ds)
        assert ds.attrs["RawBck_Start_Date"] == "20231231"
        assert ds.attrs["RawBck_Start_Time_UT"] == "234000"
        assert ds.attrs["RawBck_Stop_Time_UT"] == "234500"
        assert ds.attrs["Dark_Current_Source_File_Count"] == 1
        assert np.array_equal(ds["Background_Profile_Available"].values, np.array([1, 1], dtype=np.int8))
        np.testing.assert_allclose(ds["Background_Laser_Shots"].values, np.array([[111.0, 222.0]]))


def test_build_level0_netcdf_flags_missing_dark_current_channel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import milgrau.level0.netcdf as netcdf_module
    monkeypatch.setattr(
        netcdf_module,
        "parse_licel_group",
        lambda files, logger: {
            "channels": ["532.AN"],
            "tensors": {"532.AN": np.ones((1, 4)) * 0.1},
            "laser_shots": np.array([[111]], dtype=np.int32),
        },
    )
    output_path = tmp_path / "level0_missing_dc_channel.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, True),
        _weather_data(), _config(), logging.getLogger("test")
    )
    with xr.open_dataset(output_path) as ds:
        validate_level0_contract(ds)
        assert np.array_equal(ds["Background_Profile_Available"].values, np.array([1, 0], dtype=np.int8))
        assert np.all(np.isnan(ds["Background_Profile"].isel(channels=1).values))
        assert float(ds["Background_Laser_Shots"].isel(channels=0).values[0]) == 111.0
        assert np.isnan(float(ds["Background_Laser_Shots"].isel(channels=1).values[0]))


def test_build_level0_netcdf_without_dark_current_writes_unavailable_flags(tmp_path: Path) -> None:
    output_path = tmp_path / "level0_no_dc.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), _config(), logging.getLogger("test")
    )
    with xr.open_dataset(output_path) as ds:
        validate_level0_contract(ds)
        assert "Background_Profile" not in ds
        assert "Background_Laser_Shots" not in ds
        assert np.array_equal(ds["Background_Profile_Available"].values, np.array([0, 0], dtype=np.int8))

def test_scc_time_normalization_diagnostics_are_debug_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from milgrau.level0.netcdf import _scc_time_axis

    reference = pd.Timestamp("2024-01-01T00:00:00Z")
    rows = pd.DataFrame(
        {
            "start_time_utc": [reference, reference + pd.Timedelta(seconds=40)],
            "stop_time": [
                reference + pd.Timedelta(seconds=39),
                reference + pd.Timedelta(seconds=81),
            ],
            "qa_nominal_duration_s": [40.0, 40.0],
        }
    )
    logger = logging.getLogger("test.scc.time-log-level")
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        _starts, stops, attrs = _scc_time_axis(
            rows, reference, _config(), logger, label="Measurement",
        )
    np.testing.assert_array_equal(stops, np.array([40, 80], dtype=np.int32))
    assert int(attrs["SCC_Time_Adjusted_Profile_Count"]) == 2
    records = [record for record in caplog.records if "SCC time axis normalized" in record.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG


def _write_o01_licel(path: Path, *, shots: int, pc_payload: list[int], an_payload: list[int]) -> Path:
    from tests.test_licel import _write_synthetic_licel_file

    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_synthetic_licel_file(
        path,
        n_shots=shots,
        channels=[
            {
                "active": 1,
                "is_pc": 0,
                "laser_used": 1,
                "points": len(an_payload),
                "bin_width_m": 7.5,
                "wavelength": "532.0",
                "adc_bits": 12,
                "shots": shots,
                "adc_range_v": 0.5,
                "payload": an_payload,
            },
            {
                "active": 1,
                "is_pc": 1,
                "laser_used": 1,
                "points": len(pc_payload),
                "bin_width_m": 7.5,
                "wavelength": "532.0",
                "adc_bits": 0,
                "shots": shots,
                "adc_range_v": 0.0,
                "payload": pc_payload,
            },
        ],
    )


def _o01_processing_config(tmp_path: Path, *, enable_scc: bool = False) -> dict:
    cfg_file = tmp_path / "config.yaml"
    station_file = tmp_path / "station.yaml"
    cfg_file.write_text("project:\n  name: MILGRAU\n", encoding="utf-8")
    station_file.write_text("station:\n  id: spu\n", encoding="utf-8")
    site = {"latitude": -23.5615, "longitude": -46.7383, "station_altitude_m": 740.0}
    config: dict = {
        "_config_file": str(cfg_file),
        "_station_config_path": str(station_file),
        "directories": {
            "raw_data": str(tmp_path),
            "processed_data": str(tmp_path / "processed"),
            "log_dir": str(tmp_path / "logs"),
        },
        "processing": {
            "incremental": False,
            "spurious_extensions": [],
            "raw_scan_ignore_dirs": [],
            "quarantine_dir": str(tmp_path / "quarantine"),
        },
        "level0": {
            "acquisition_qa": {
                "laser_shot_tolerance_fraction": 0.002,
                "laser_shot_min_tolerance": 1,
                "licel_header_time_jitter_s": 1.0,
            },
            "session": {"max_gap_seconds": 1800.0},
            "solar_regime": {"day_night_threshold_deg": -3.0},
            "dark_current": {"max_association_hours": 12.0},
            "surface_weather": {"missing_policy": "nan"},
        },
        "level1": {"background": {"start_altitude_m": 29000.0, "stop_altitude_m": 29999.0}},
        "_station_catalog": {
            "station": {
                "id": "spu",
                "name": "SPU-Lidar",
                "institution": "IPEN/USP",
                "timezone": "America/Sao_Paulo",
                "site": dict(site),
                "lidar_geometry": {"pointing_angle_deg_from_zenith": 0.0},
                "lidar_ratio_climatology": {
                    "provenance": {"source": "test"},
                    "std_sr": {"532": 10.0},
                    "monthly_sr": {"532": {f"{m:02d}": 55.0 for m in range(1, 13)}},
                },
            },
            "calibrations": {"spu-channel-corrections-v1": {"provenance": {"source": "test"}, "channels": {}}},
            "profiles": [
                {
                    "id": "spu-test",
                    "valid_from": "2020-01-01",
                    "valid_to": None,
                    "calibration_id": "spu-channel-corrections-v1",
                    "site": dict(site),
                }
            ],
        },
    }
    if enable_scc:
        scc_file = tmp_path / "scc.yaml"
        scc_file.write_text("station_id: spu\n", encoding="utf-8")
        config["scc"] = {"enabled": True, "config_file": str(scc_file), "state_dir": str(tmp_path / ".state/scc")}
        config["_scc_config_path"] = str(scc_file)
        config["_scc_catalog"] = {
            "station_id": "spu",
            "scc_policy": {
                "sounding": {"enabled": False, "source": "cached_observation", "missing_policy": "skip"},
                "lr_input": {"source": "climatology_ancillary", "fixed_value": 1, "raman_companions_nm": {"532": []}},
            },
            "products": {634: {"type": "elastic_backscatter", "wavelength_nm": 532, "usecase": 1, "channel_count": 2}},
            "profiles": {
                "spu-test": {
                    "night": {
                        "configuration_id": 484,
                        "product_ids": [634],
                        "name": "test SCC night",
                        "channels": {"532.AN": 722, "532.PC": 716},
                    }
                }
            },
        }
    return config


def test_o01_out_of_order_filenames_preserve_signal_time_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from milgrau.level0 import processing
    from milgrau.operations import ExecutionStatus

    f1 = _write_o01_licel(tmp_path / "z_first.licel", shots=100, an_payload=[10, 20, 30, 40], pc_payload=[1, 2, 3, 4])
    f2 = _write_o01_licel(tmp_path / "a_middle.licel", shots=200, an_payload=[50, 60, 70, 80], pc_payload=[10, 20, 30, 40])
    f3 = _write_o01_licel(tmp_path / "m_last.licel", shots=300, an_payload=[90, 100, 110, 120], pc_payload=[100, 200, 300, 400])

    group_df = pd.DataFrame.from_records([
        {"filepath": str(f1), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:05:00Z")},
        {"filepath": str(f2), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:05:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:10:00Z")},
        {"filepath": str(f3), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:10:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:15:00Z")},
    ])
    monkeypatch.setattr(processing, "fetch_group_weather", lambda *_args: _weather_data())
    session_id = "spu_20240101-0000Z_20240101-0015Z"
    result = processing.process_session_group(
        session_id, group_df, _o01_processing_config(tmp_path), logging.getLogger("test.o01.order"),
    )
    assert result.status is ExecutionStatus.OK, result.cause
    with xr.open_dataset(result.output_path, cache=False) as ds:
        validate_level0_contract(ds)
        np.testing.assert_array_equal(ds["Raw_Data_Start_Time"].values[:, 0], np.array([0, 300, 600], dtype=np.int32))
        np.testing.assert_array_equal(ds["Laser_Shots"].values[:, 1], np.array([100, 200, 300], dtype=np.int32))
        np.testing.assert_array_equal(
            ds["Raw_Lidar_Data"].isel(channels=1).values,
            np.array([[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400]], dtype=np.float64),
        )


def test_o01_truncated_middle_file_aligns_remaining_timestamps_and_excludes_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from milgrau.level0 import processing
    from milgrau.operations import ExecutionStatus

    f1 = _write_o01_licel(tmp_path / "01_first.licel", shots=100, an_payload=[10, 20, 30, 40], pc_payload=[1, 2, 3, 4])
    f2 = _write_o01_licel(tmp_path / "02_middle_bad.licel", shots=200, an_payload=[50, 60, 70, 80], pc_payload=[10, 20, 30, 40])
    f3 = _write_o01_licel(tmp_path / "03_last.licel", shots=300, an_payload=[90, 100, 110, 120], pc_payload=[100, 200, 300, 400])
    f2.write_bytes(f2.read_bytes()[:-8])

    group_df = pd.DataFrame.from_records([
        {"filepath": str(f1), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:05:00Z")},
        {"filepath": str(f2), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:05:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:10:00Z")},
        {"filepath": str(f3), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:10:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:15:00Z")},
    ])
    monkeypatch.setattr(processing, "fetch_group_weather", lambda *_args: _weather_data())
    session_id = "spu_20240101-0000Z_20240101-0015Z"
    result = processing.process_session_group(
        session_id, group_df, _o01_processing_config(tmp_path), logging.getLogger("test.o01.trunc"),
    )
    assert result.status is ExecutionStatus.OK, result.cause
    assert result.metadata["file_count"] == 2
    assert result.metadata["rejected_file_count"] == 1
    with xr.open_dataset(result.output_path, cache=False) as ds:
        validate_level0_contract(ds)
        np.testing.assert_array_equal(ds["Raw_Data_Start_Time"].values[:, 0], np.array([0, 600], dtype=np.int32))
        np.testing.assert_array_equal(ds["Raw_Data_Stop_Time"].values[:, 0], np.array([300, 900], dtype=np.int32))
        np.testing.assert_array_equal(ds["Laser_Shots"].values[:, 1], np.array([100, 300], dtype=np.int32))
        np.testing.assert_array_equal(
            ds["Raw_Lidar_Data"].isel(channels=1).values,
            np.array([[1, 2, 3, 4], [100, 200, 300, 400]], dtype=np.float64),
        )
        assert "02_middle_bad.licel" not in str(ds.attrs["Source_Files"])
        assert int(ds.attrs["Source_File_Count"]) == 2


def test_o01_duplicate_basenames_in_distinct_folders_preserve_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from milgrau.level0 import processing
    from milgrau.operations import ExecutionStatus

    f1 = _write_o01_licel(tmp_path / "dir_b" / "same.licel", shots=100, an_payload=[10, 20, 30, 40], pc_payload=[1, 2, 3, 4])
    f2 = _write_o01_licel(tmp_path / "dir_a" / "same.licel", shots=200, an_payload=[50, 60, 70, 80], pc_payload=[9, 8, 7, 6])

    group_df = pd.DataFrame.from_records([
        {"filepath": str(f1), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:05:00Z")},
        {"filepath": str(f2), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:05:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:10:00Z")},
    ])
    monkeypatch.setattr(processing, "fetch_group_weather", lambda *_args: _weather_data())
    result = processing.process_session_group(
        SESSION_ID, group_df, _o01_processing_config(tmp_path), logging.getLogger("test.o01.dup"),
    )
    assert result.status is ExecutionStatus.OK, result.cause
    with xr.open_dataset(result.output_path, cache=False) as ds:
        validate_level0_contract(ds)
        np.testing.assert_array_equal(ds["Raw_Data_Start_Time"].values[:, 0], np.array([0, 300], dtype=np.int32))
        np.testing.assert_array_equal(ds["Laser_Shots"].values[:, 1], np.array([100, 200], dtype=np.int32))
        np.testing.assert_array_equal(
            ds["Raw_Lidar_Data"].isel(channels=1).values,
            np.array([[1, 2, 3, 4], [9, 8, 7, 6]], dtype=np.float64),
        )


def test_o01_dark_current_and_scc_derivative_preserve_signal_time_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from milgrau.level0 import processing
    from milgrau.operations import ExecutionStatus

    m1 = _write_o01_licel(tmp_path / "z_meas_00.licel", shots=100, an_payload=[10, 20, 30, 40], pc_payload=[1, 2, 3, 4])
    m2 = _write_o01_licel(tmp_path / "b_meas_05_bad.licel", shots=200, an_payload=[50, 60, 70, 80], pc_payload=[10, 20, 30, 40])
    m3 = _write_o01_licel(tmp_path / "a_meas_10.licel", shots=300, an_payload=[90, 100, 110, 120], pc_payload=[100, 200, 300, 400])
    m2.write_bytes(m2.read_bytes()[:-8])

    d1 = _write_o01_licel(tmp_path / "z_dark_30.licel", shots=50, an_payload=[1, 1, 1, 1], pc_payload=[2, 2, 2, 2])
    d2 = _write_o01_licel(tmp_path / "b_dark_35_bad.licel", shots=60, an_payload=[3, 3, 3, 3], pc_payload=[4, 4, 4, 4])
    d3 = _write_o01_licel(tmp_path / "a_dark_40.licel", shots=80, an_payload=[5, 5, 5, 5], pc_payload=[8, 8, 8, 8])
    d2.write_bytes(d2.read_bytes()[:-8])

    group_df = pd.DataFrame.from_records([
        {"filepath": str(m1), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:05:00Z"), "association_method": "measurement", "dark_current_association_delta_hours": np.nan},
        {"filepath": str(m2), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:05:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:10:00Z"), "association_method": "measurement", "dark_current_association_delta_hours": np.nan},
        {"filepath": str(m3), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:10:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:15:00Z"), "association_method": "measurement", "dark_current_association_delta_hours": np.nan},
        {"filepath": str(d1), "meas_type": "dark_current", "start_time_utc": pd.Timestamp("2023-12-31T23:30:00Z"), "stop_time": pd.Timestamp("2023-12-31T23:35:00Z"), "association_method": "nearest_session", "dark_current_association_delta_hours": 0.5},
        {"filepath": str(d2), "meas_type": "dark_current", "start_time_utc": pd.Timestamp("2023-12-31T23:35:00Z"), "stop_time": pd.Timestamp("2023-12-31T23:40:00Z"), "association_method": "nearest_session", "dark_current_association_delta_hours": 0.4},
        {"filepath": str(d3), "meas_type": "dark_current", "start_time_utc": pd.Timestamp("2023-12-31T23:40:00Z"), "stop_time": pd.Timestamp("2023-12-31T23:45:00Z"), "association_method": "nearest_session", "dark_current_association_delta_hours": 0.3},
    ])
    monkeypatch.setattr(processing, "fetch_group_weather", lambda *_args: _weather_data())
    session_id = "spu_20240101-0000Z_20240101-0015Z"
    result = processing.process_session_group(
        session_id,
        group_df,
        _o01_processing_config(tmp_path, enable_scc=True),
        logging.getLogger("test.o01.dark_scc"),
    )
    assert result.status is ExecutionStatus.OK, result.cause
    assert result.metadata["scc_export_count"] == 1

    with xr.open_dataset(result.output_path, cache=False) as ds:
        validate_level0_contract(ds)
        np.testing.assert_array_equal(ds["Raw_Bck_Start_Time"].values[:, 0], np.array([0, 600], dtype=np.int32))
        np.testing.assert_allclose(ds["Background_Laser_Shots"].values[:, 1], np.array([50.0, 80.0]))
        np.testing.assert_array_equal(
            ds["Background_Profile"].isel(channels=1).values,
            np.array([[2, 2, 2, 2], [8, 8, 8, 8]], dtype=np.float64),
        )
        assert int(ds.attrs["Dark_Current_Source_File_Count"]) == 2
        assert "b_dark_35_bad.licel" not in str(ds.attrs["Dark_Current_Source_Files"])
        assert "b_dark_35_bad.licel" not in str(ds.attrs["Source_Files"])
        assert "b_meas_05_bad.licel" not in str(ds.attrs["Source_Files"])

    scc_dir = Path(str(result.metadata["scc_export_paths"]))
    manifest = json.loads((scc_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_measurement_files"] == ["z_meas_00.licel", "a_meas_10.licel"]
    assert manifest["source_profile_indices"] == [0, 1]
    scc_nc = scc_dir / f"{manifest['measurement_id']}.nc"
    with xr.open_dataset(scc_nc, cache=False) as scc_ds:
        validate_level0_contract(scc_ds)
        np.testing.assert_array_equal(scc_ds["Raw_Data_Start_Time"].values[:, 0], np.array([0, 600], dtype=np.int32))
        np.testing.assert_array_equal(scc_ds["Laser_Shots"].values[:, 1], np.array([100, 300], dtype=np.int32))
        np.testing.assert_array_equal(
            scc_ds["Raw_Lidar_Data"].isel(channels=1).values,
            np.array([[1, 2, 3, 4], [100, 200, 300, 400]], dtype=np.float64),
        )
        np.testing.assert_array_equal(scc_ds["Raw_Bck_Start_Time"].values[:, 0], np.array([0, 600], dtype=np.int32))
        np.testing.assert_allclose(scc_ds["Background_Laser_Shots"].values[:, 1], np.array([50.0, 80.0]))


def test_o02_level0_atomic_publish_preserves_previous_file_on_provenance_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from milgrau.level0 import processing
    from milgrau.operations import ExecutionStatus
    from milgrau.provenance import file_sha256, netcdf_provenance_is_complete

    f1 = _write_o01_licel(tmp_path / "m1.licel", shots=100, an_payload=[10, 20, 30, 40], pc_payload=[1, 2, 3, 4])
    group_df = pd.DataFrame.from_records([
        {"filepath": str(f1), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:05:00Z")},
    ])
    config = _o01_processing_config(tmp_path)
    monkeypatch.setattr(processing, "fetch_group_weather", lambda *_args: _weather_data())

    first = processing.process_session_group(
        SESSION_ID, group_df, config, logging.getLogger("test.o02.ok"),
    )
    assert first.status is ExecutionStatus.OK, first.cause
    assert first.output_path is not None and first.output_path.is_file()
    baseline_sha = file_sha256(first.output_path)
    assert netcdf_provenance_is_complete(first.output_path)

    def fail_provenance(*_args, **_kwargs):
        raise OSError("injected provenance failure")

    monkeypatch.setattr(processing, "write_netcdf_provenance", fail_provenance)
    second = processing.process_session_group(
        SESSION_ID, group_df, config, logging.getLogger("test.o02.fail"),
    )
    assert second.status is ExecutionStatus.ERROR
    assert file_sha256(first.output_path) == baseline_sha
    assert netcdf_provenance_is_complete(first.output_path)
    assert not list(first.output_path.parent.glob("*.tmp.nc"))


def test_o02_build_level0_netcdf_preserves_previous_file_on_write_failure(tmp_path: Path) -> None:
    from milgrau.provenance import file_sha256

    output_path = tmp_path / "existing_L0.nc"
    build_level0_netcdf(
        str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), _config(), logging.getLogger("test.o02.direct.ok"),
    )
    baseline_sha = file_sha256(output_path)

    bad_config = _config()
    bad_config["_resolved_station"]["channel_ids"] = {"532.AN": 722}
    with pytest.raises(RuntimeError, match="no SCC channel ID"):
        build_level0_netcdf(
            str(output_path), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
            _weather_data(), bad_config, logging.getLogger("test.o02.direct.fail"),
        )
    assert file_sha256(output_path) == baseline_sha
    assert not list(tmp_path.glob("*.tmp.nc"))


def test_p01_canonical_level0_records_ordered_input_manifest_and_detects_byte_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    from milgrau.level0 import processing
    from milgrau.operations import ExecutionStatus
    from milgrau.provenance import file_sha256

    m1 = _write_o01_licel(tmp_path / "m1.licel", shots=100, an_payload=[10, 20, 30, 40], pc_payload=[1, 2, 3, 4])
    m2 = _write_o01_licel(tmp_path / "m2.licel", shots=100, an_payload=[11, 21, 31, 41], pc_payload=[2, 3, 4, 5])
    dc1 = _write_o01_licel(tmp_path / "dark_01.licel", shots=100, an_payload=[1, 1, 1, 1], pc_payload=[0, 0, 0, 0])

    group_df = pd.DataFrame.from_records([
        {"filepath": str(m1), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:05:00Z")},
        {"filepath": str(m2), "meas_type": "measurements", "start_time_utc": pd.Timestamp("2024-01-01T00:05:00Z"), "stop_time": pd.Timestamp("2024-01-01T00:10:00Z")},
        {"filepath": str(dc1), "meas_type": "dark_current", "start_time_utc": pd.Timestamp("2023-12-31T23:40:00Z"), "stop_time": pd.Timestamp("2023-12-31T23:45:00Z")},
    ])
    config = _o01_processing_config(tmp_path)
    monkeypatch.setattr(processing, "fetch_group_weather", lambda *_args: _weather_data())

    res1 = processing.process_session_group(
        SESSION_ID, group_df, config, logging.getLogger("test.p01.first"),
    )
    assert res1.status is ExecutionStatus.OK, res1.cause
    assert res1.output_path is not None

    with xr.open_dataset(res1.output_path) as ds1:
        names = [str(v) for v in ds1["Input_File_Name"].values]
        roles = [str(v) for v in ds1["Input_File_Role"].values]
        sizes = [int(v) for v in ds1["Input_File_Size_Bytes"].values]
        hashes = [str(v) for v in ds1["Input_File_SHA256"].values]
        manifest_sha_1 = str(ds1.attrs["source_inputs_manifest_sha256"])

    assert names == ["m1.licel", "m2.licel", "dark_01.licel"]
    assert roles == ["measurement", "measurement", "dark_current"]
    assert sizes == [m1.stat().st_size, m2.stat().st_size, dc1.stat().st_size]
    assert hashes == [file_sha256(m1), file_sha256(m2), file_sha256(dc1)]
    assert all("/" not in name and "\\" not in name for name in names)

    # Mutate one byte in m2 while preserving filename and mtime.
    stat_before = m2.stat()
    _write_o01_licel(m2, shots=100, an_payload=[99, 21, 31, 41], pc_payload=[2, 3, 4, 5])
    os.utime(m2, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))

    res2 = processing.process_session_group(
        SESSION_ID, group_df, config, logging.getLogger("test.p01.second"),
    )
    assert res2.status is ExecutionStatus.OK, res2.cause
    with xr.open_dataset(res2.output_path) as ds2:
        hashes2 = [str(v) for v in ds2["Input_File_SHA256"].values]
        manifest_sha_2 = str(ds2.attrs["source_inputs_manifest_sha256"])
    assert hashes2[1] == file_sha256(m2)
    assert hashes2[1] != hashes[1]
    assert manifest_sha_2 != manifest_sha_1

    # SCC export NetCDF must remain strictly SCC-compatible (no extra input_file dim).
    scc_out = tmp_path / "scc_export.nc"
    scc_cfg = _config()
    scc_cfg["_resolved_station"]["scc_available"] = True
    build_level0_netcdf(
        str(scc_out), SESSION_ID, _lidar_data(), _group_df(tmp_path, False),
        _weather_data(), scc_cfg, logging.getLogger("test.p01.scc"), scc_export=True,
    )
    with xr.open_dataset(scc_out) as scc_ds:
        assert "input_file" not in scc_ds.dims
        assert "Input_File_SHA256" not in scc_ds
