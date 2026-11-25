"""End-to-end L0 -> L1 fault-injection, traceability, and atomic-recovery tests (T01)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from milgrau.config.loader import load_config
from milgrau.io.contracts import validate_level0_contract, validate_level1_contract
from milgrau.level0 import processing as l0_processing
from milgrau.level1 import lipancora
from milgrau.operations import ExecutionStatus
from milgrau.provenance import file_sha256, netcdf_provenance_is_complete
from tests.test_licel import _write_synthetic_licel_file

SESSION_ID = "spu_20240101-0000Z_20240101-0010Z"


def _e2e_config(tmp_path: Path) -> dict:
    repo_root = Path(__file__).resolve().parents[1]
    cfg_copy = tmp_path / "config.yaml"
    stn_copy = tmp_path / "station.yaml"
    shutil.copy2(repo_root / "config.yaml", cfg_copy)
    shutil.copy2(repo_root / "station.yaml", stn_copy)
    loaded = load_config(cfg_copy, stn_copy)
    loaded["directories"] = {
        **loaded["directories"],
        "processed_data": str(tmp_path / "processed"),
        "log_dir": str(tmp_path / "logs"),
    }
    loaded["visualization"] = {
        **loaded["visualization"],
        "enabled": False,
    }
    atmosphere = {
        key: value
        for key, value in loaded["level1"]["atmosphere"].items()
        if key not in {"era5", "radiosonde"}
    }
    atmosphere["source_priority"] = ["ussa76"]
    loaded["level1"] = {
        **loaded["level1"],
        "atmosphere": atmosphere,
    }
    loaded["scc"] = {"enabled": False}
    return loaded


def _weather_stub() -> dict:
    return {
        "source": "synthetic",
        "cadence": "hourly",
        "weather_time": np.array(["2024-01-01T00:00:00"], dtype="datetime64[ns]"),
        "temperature_c": np.array([22.0]),
        "pressure_hpa": np.array([930.0]),
        "relative_humidity_percent": np.array([60.0]),
        "cloud_cover_percent": np.array([10.0]),
        "wind_speed_kmh": np.array([5.0]),
    }


@pytest.mark.slow
def test_t01_e2e_l0_to_l1_recovers_from_corrupt_middle_file_and_preserves_hash_chain_on_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise O01 + O02 + O05 + P01 + P03 + P05 + P06 end-to-end across L0 -> L1."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    n_bins = 200
    dz = 150.0  # spans 75 m .. 29925 m so far-range 29-30 km window is valid

    an_p1 = [100 + i for i in range(n_bins)]
    pc_p1 = [10 + (i % 5) for i in range(n_bins)]
    an_p3 = [300 + i for i in range(n_bins)]
    pc_p3 = [30 + (i % 5) for i in range(n_bins)]

    # Deliberately out-of-order filenames + corrupted middle file.
    f1 = raw_dir / "z_first.licel"
    f2_bad = raw_dir / "a_middle_corrupt.licel"
    f3 = raw_dir / "m_last.licel"
    _write_synthetic_licel_file(
        f1,
        n_shots=100,
        channels=[
            {
                "active": 1, "is_pc": 0, "laser_used": 1, "points": n_bins,
                "bin_width_m": dz, "wavelength": "532.0", "adc_bits": 12,
                "shots": 100, "adc_range_v": 0.5, "payload": an_p1,
            },
            {
                "active": 1, "is_pc": 1, "laser_used": 1, "points": n_bins,
                "bin_width_m": dz, "wavelength": "532.0", "adc_bits": 0,
                "shots": 100, "adc_range_v": 0.0, "payload": pc_p1,
            },
        ],
    )
    f2_bad.write_bytes(b"corrupt-truncated-licel-binary")
    _write_synthetic_licel_file(
        f3,
        n_shots=300,
        channels=[
            {
                "active": 1, "is_pc": 0, "laser_used": 1, "points": n_bins,
                "bin_width_m": dz, "wavelength": "532.0", "adc_bits": 12,
                "shots": 300, "adc_range_v": 0.5, "payload": an_p3,
            },
            {
                "active": 1, "is_pc": 1, "laser_used": 1, "points": n_bins,
                "bin_width_m": dz, "wavelength": "532.0", "adc_bits": 0,
                "shots": 300, "adc_range_v": 0.0, "payload": pc_p3,
            },
        ],
    )

    group_df = pd.DataFrame.from_records(
        [
            {
                "filepath": str(f1),
                "meas_type": "measurements",
                "start_time_utc": pd.Timestamp("2024-01-01T00:00:00Z"),
                "stop_time": pd.Timestamp("2024-01-01T00:05:00Z"),
            },
            {
                "filepath": str(f2_bad),
                "meas_type": "measurements",
                "start_time_utc": pd.Timestamp("2024-01-01T00:05:00Z"),
                "stop_time": pd.Timestamp("2024-01-01T00:10:00Z"),
            },
            {
                "filepath": str(f3),
                "meas_type": "measurements",
                "start_time_utc": pd.Timestamp("2024-01-01T00:10:00Z"),
                "stop_time": pd.Timestamp("2024-01-01T00:15:00Z"),
            },
        ]
    )

    config = _e2e_config(tmp_path)
    monkeypatch.setattr(l0_processing, "fetch_group_weather", lambda *_a: _weather_stub())

    l0_res = l0_processing.process_session_group(
        SESSION_ID, group_df, config, logging.getLogger("test.t01.l0"),
    )
    assert l0_res.status is ExecutionStatus.OK, l0_res.cause
    assert l0_res.output_path is not None and l0_res.output_path.is_file()
    assert l0_res.metadata["rejected_file_count"] == 1
    rej_manifest = Path(str(l0_res.metadata["rejection_manifest"]))
    assert rej_manifest.is_file()
    rej_payload = json.loads(rej_manifest.read_text(encoding="utf-8"))
    assert [row["filename"] for row in rej_payload["rejected_files"]] == ["a_middle_corrupt.licel"]

    l0_sha = file_sha256(l0_res.output_path)
    with xr.open_dataset(l0_res.output_path, cache=False) as ds_l0:
        validate_level0_contract(ds_l0)
        # O01: 00:00 (100 shots) and 00:10 (300 shots) keep exact offsets 0 and 600 s.
        assert ds_l0["Raw_Data_Start_Time"].values[:, 0].tolist() == [0, 600]
        assert ds_l0["Laser_Shots"].values[:, 0].tolist() == [100, 300]
        # P01 + P05 + P06
        assert list(ds_l0["Input_File_Name"].values.astype(str)) == ["z_first.licel", "m_last.licel"]
        assert list(ds_l0["Input_File_SHA256"].values.astype(str)) == [file_sha256(f1), file_sha256(f3)]
        assert str(ds_l0.attrs["level0_product_schema_version"]) == "2"
        assert str(ds_l0.attrs["runtime_python_version"])

    # Stage 2: L0 -> L1 streaming + provenance chain
    l1_res = lipancora.process_single_file((l0_res.output_path, config, logging.getLogger("test.t01.l1")))
    assert l1_res.status is ExecutionStatus.OK, l1_res.cause
    assert l1_res.output_path is not None and l1_res.output_path.is_file()
    l1_sha = file_sha256(l1_res.output_path)
    assert netcdf_provenance_is_complete(l1_res.output_path)

    with xr.open_dataset(l1_res.output_path, cache=False) as ds_l1:
        validate_level1_contract(ds_l1)
        assert ds_l1.attrs["source_level0_sha256"] == l0_sha
        assert str(ds_l1.attrs["level1_product_schema_version"]) == "2"
        assert isinstance(ds_l1["pc_saturation_characterized"].attrs["flag_values"], np.ndarray)
        assert "Tropopause_CPT_Valid" in ds_l1

    # Fault injection during L1 provenance write must preserve valid baseline atomically (O02).
    def boom(*_args, **_kwargs):
        raise OSError("injected L1 provenance fault")

    monkeypatch.setattr(lipancora, "write_netcdf_provenance", boom)
    failed = lipancora.process_single_file((l0_res.output_path, config, logging.getLogger("test.t01.l1.fail")))
    assert failed.status is ExecutionStatus.ERROR
    assert file_sha256(l1_res.output_path) == l1_sha
    assert not list(l1_res.output_path.parent.glob("*.tmp.nc"))
