"""Unit and regression tests for opt-in Level 1 WCT + tracked PBL diagnostics."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from milgrau.config.loader import load_config
from milgrau.level1.config import resolve_level1_config
from milgrau.level1.pbl_diagnostic import (
    PBL_BIT_CLOUD_CAPPED,
    PBL_BIT_ELEVATED_LAYER_PRESENT,
    PBL_BIT_LOW_CONFIDENCE,
    PBL_BIT_NEAR_LOWER_BOUND,
    PblDiagnosticConfigurationError,
    PblDiagnosticInputError,
    candidate_pbl_diagnostic_recipe,
    compute_level1_pbl_diagnostic,
    resolve_pbl_diagnostic_config,
    run_level1_pbl_diagnostic,
    validate_pbl_diagnostic_contract,
)
from milgrau.operations import ExecutionStatus


def _viz_config() -> dict:
    return {
        "processing": {"incremental": False},
        "visualization": {
            "output_format": "png",
            "dpi": 72,
            "level1_figures": {"enabled": True},
            "altitude_ranges_km": [5, 15, 30],
            "channels_to_plot": ["1064.AN", "532.AN"],
            "quicklook": {
                "show_pbl": True,
                "show_tropopause": False,
                "mean_profile_smooth_bins": 5,
                "mean_chunk_profiles": 16,
                "max_time_gap_minutes": 10,
                "max_time_samples": 720,
                "max_altitude_bins": 1200,
                "missing_data_color": "lightgray",
                "colormap": "jet",
                "color_scale": "log",
            },
        },
    }


def _synthetic_pbl_level1(
    *,
    pbl_heights_m: np.ndarray | None = None,
    elevated_layer_m: float | None = None,
    channels: list[str] | None = None,
    solar_regime: str = "day",
    sonde_inversion_m: float | None = None,
    sonde_dt_hours: float = 1.0,
    seed: int = 7,
) -> xr.Dataset:
    if pbl_heights_m is None:
        pbl_heights_m = np.linspace(1200.0, 2000.0, 20)
    n_prof = len(pbl_heights_m)
    times = pd.date_range("2025-05-10T12:00:00", periods=n_prof, freq="2min")
    altitude = np.arange(3.75, 10000.0, 7.5, dtype=np.float64)
    ch_list = channels or ["1064.AN", "532.AN"]
    rng = np.random.default_rng(seed)

    rcs = np.zeros((n_prof, len(ch_list), altitude.size), dtype=np.float32)
    for t_i, z_pbl in enumerate(pbl_heights_m):
        # Smooth step drop at z_pbl (width ~60 m)
        step = 1.0 / (1.0 + np.exp((altitude - z_pbl) / 40.0))
        profile = 1.0e5 + 9.0e5 * step
        if elevated_layer_m is not None:
            profile += 5.5e5 * np.exp(-0.5 * ((altitude - elevated_layer_m) / 140.0) ** 2)
        for c_i in range(len(ch_list)):
            noise = rng.normal(0.0, 1.0e4, size=altitude.size)
            rcs[t_i, c_i, :] = np.maximum(profile + noise, 100.0).astype(np.float32)

    # Synthetic radiosonde potential-temperature inversion at sonde_inversion_m
    pressure_hpa = 1013.25 * np.exp(-altitude / 8400.0)
    if sonde_inversion_m is not None:
        # Realistic well-mixed CBL (nearly constant theta below inversion) + sharp inversion
        above_inv = np.maximum(0.0, altitude - sonde_inversion_m)
        theta = 298.0 + 6.0 / (1.0 + np.exp(-(altitude - sonde_inversion_m) / 60.0)) + 0.003 * above_inv
    else:
        theta = 298.0 + 0.003 * altitude
    temp_k = theta * (pressure_hpa / 1000.0) ** 0.2854

    atm_times = pd.date_range("2025-05-10T12:00:00", periods=2, freq="1h")
    ds = xr.Dataset(
        data_vars={
            "corrected_signal": (("time", "channel", "altitude"), rcs / np.maximum(altitude, 1.0) ** 2),
            "corrected_signal_error": (("time", "channel", "altitude"), 0.02 * rcs / np.maximum(altitude, 1.0) ** 2),
            "range_corrected_signal": (("time", "channel", "altitude"), rcs),
            "range_corrected_signal_error": (("time", "channel", "altitude"), 0.02 * rcs),
            "channel_correction_success": (("channel",), np.ones(len(ch_list), dtype=np.int8)),
            "PBL_Height_km": (("time",), (pbl_heights_m / 1000.0).astype(np.float32)),
            "Atmospheric_Temperature_K": (("atmosphere_time", "altitude"), np.vstack([temp_k, temp_k])),
            "Atmospheric_Pressure_hPa": (("atmosphere_time", "altitude"), np.vstack([pressure_hpa, pressure_hpa])),
            "Atmospheric_Source_Type": (("atmosphere_time",), np.array(["era5", "era5"], dtype=object)),
            "Atmospheric_Source_Time_Delta_hours": (("atmosphere_time",), np.zeros(2)),
            "Atmospheric_USSA76_Fallback_Fraction": (("atmosphere_time",), np.zeros(2)),
            "Radiosonde_QA_Temperature_K": (("altitude",), temp_k),
            "Radiosonde_QA_Pressure_hPa": (("altitude",), pressure_hpa),
            "solar_elevation_deg": (("time",), np.full(n_prof, 30.0 if solar_regime == "day" else -25.0)),
            "solar_regime": (("time",), np.full(n_prof, solar_regime, dtype=object)),
            "segment_id": (("time",), np.full(n_prof, "seg00", dtype=object)),
            "Segment_Label": (("segments",), np.array(["seg00"], dtype=object)),
            "Segment_Regime": (("segments",), np.array([solar_regime], dtype=object)),
            "Segment_Start_Time_UTC": (("segments",), np.array([0], dtype=np.int64)),
            "Segment_End_Time_UTC": (("segments",), np.array([1], dtype=np.int64)),
        },
        coords={
            "time": times,
            "channel": np.array(ch_list, dtype=object),
            "altitude": ("altitude", altitude, {"units": "m"}),
            "atmosphere_time": atm_times,
        },
        attrs={
            "Session_ID": "spu_20250510-1200Z_20250510-1240Z",
            "radiosonde_qa_time_delta_hours": sonde_dt_hours,
            "radiosonde_station_id": "83779",
            "radiosonde_qa_target_datetime_utc": "2025-05-10T12:00:00Z",
            "thermodynamic_profile_source_type": "time_resolved",
            "thermodynamic_profile_available": "true",
            "thermodynamic_profile_standard_fallback_fraction": 0.0,
            "Solar_Day_Night_Threshold_deg": -3.0,
            "Solar_Position_Algorithm": "test",
            "Segment_Count": 1,
        },
    )
    return ds


def test_repository_config_keeps_pbl_diagnostic_disabled_by_default() -> None:
    cfg = load_config("config.yaml")
    assert resolve_pbl_diagnostic_config(cfg).enabled is False
    # Canonical Level 1 config remains valid and unchanged
    assert resolve_level1_config(cfg).pbl.reference_channel == "532.AN"


def test_pbl_diagnostic_config_strict_validation() -> None:
    assert resolve_pbl_diagnostic_config({}).enabled is False
    with pytest.raises(PblDiagnosticConfigurationError, match="enabled"):
        resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": {}}})
    with pytest.raises(PblDiagnosticConfigurationError, match="missing"):
        resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": {"enabled": True}}})

    valid = resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}})
    assert valid.enabled is True
    assert valid.channel_priority == ("1064.AN", "532.AN")


def test_channel_priority_selects_1064_and_falls_back_to_532_for_legacy_eras() -> None:
    cfg = resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}})

    ds_modern = _synthetic_pbl_level1(channels=["1064.AN", "532.AN"])
    out_modern = compute_level1_pbl_diagnostic(ds_modern, cfg)
    assert out_modern.attrs["pbl_reference_channel"] == "1064.AN"

    ds_legacy = _synthetic_pbl_level1(channels=["355.AN", "532.AN"])
    out_legacy = compute_level1_pbl_diagnostic(ds_legacy, cfg)
    assert out_legacy.attrs["pbl_reference_channel"] == "532.AN"

    ds_none = _synthetic_pbl_level1(channels=["355.AN"])
    with pytest.raises(PblDiagnosticInputError, match="None of the configured PBL priority channels"):
        compute_level1_pbl_diagnostic(ds_none, cfg)


def test_wct_tracking_follows_growing_pbl_detects_elevated_layer_and_radiosonde_qa() -> None:
    true_pbl = np.linspace(1200.0, 2000.0, 20)
    ds = _synthetic_pbl_level1(
        pbl_heights_m=true_pbl,
        elevated_layer_m=3200.0,
        sonde_inversion_m=1500.0,
        sonde_dt_hours=1.0,
    )
    cfg = resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}})
    out = compute_level1_pbl_diagnostic(ds, cfg)
    validate_pbl_diagnostic_contract(out)

    est_m = out["pbl_height_km"].values * 1000.0
    assert float(np.median(np.abs(est_m - true_pbl))) < 90.0

    # Elevated smoke/residual layer above tracked PBL is reported separately
    sec = out["pbl_secondary_layer_km"].values
    assert np.isfinite(sec).sum() >= 10
    assert np.isclose(float(np.nanmedian(sec)), 3.3, atol=0.35)
    assert ((out["pbl_quality_flags"].values & PBL_BIT_ELEVATED_LAYER_PRESENT) != 0).any()

    # Radiosonde QA reference recorded with temporal match flag
    assert int(out.attrs["radiosonde_qa_temporally_matched"]) == 1
    assert np.isclose(float(out.attrs["radiosonde_pbl_theta_grad_km"]), 1.5, atol=0.15)
    assert np.isclose(float(out.attrs["radiosonde_pbl_parcel_km"]), 1.5, atol=0.25)


def test_tracking_suppresses_single_profile_jump_and_flags_near_overlap() -> None:
    # Steady shallow PBL at 560 m with one corrupted profile having a huge fake step at 3000 m
    true_pbl = np.full(12, 560.0)
    ds = _synthetic_pbl_level1(pbl_heights_m=true_pbl, solar_regime="night")
    alt = ds["altitude"].values
    rcs = ds["range_corrected_signal"].values.copy()
    # Profile 6 has a strong transient step at 3000 m
    rcs[6, 0, :] = np.where(alt < 3000.0, 3.0e6, 1.0e5).astype(np.float32)
    ds["range_corrected_signal"].values = rcs

    cfg = resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}})
    out = compute_level1_pbl_diagnostic(ds, cfg)

    # Untracked jumps to ~3.0 km on profile 6, while Viterbi tracking keeps it continuous near 0.52 km
    assert float(out["pbl_height_untracked_km"].values[6]) > 2.5
    assert float(out["pbl_height_km"].values[6]) < 1.0
    assert ((out["pbl_quality_flags"].values & PBL_BIT_NEAR_LOWER_BOUND) != 0).all()


def test_low_cloud_cap_prevents_cumulus_top_from_hijacking_pbl() -> None:
    true_pbl = np.full(10, 1400.0)
    ds = _synthetic_pbl_level1(pbl_heights_m=true_pbl)
    alt = ds["altitude"].values
    rcs = ds["range_corrected_signal"].values.copy()
    # Inject a sharp optically thick mid/low cloud at 2600-2900 m above a genuine 1400 m PBL
    cloud = (alt >= 2600.0) & (alt <= 2900.0)
    rcs[4:7, 0, cloud] = 2.5e7
    rcs[4:7, 0, alt > 2900.0] = 2.0e4
    ds["range_corrected_signal"].values = rcs

    cfg = resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}})
    out = compute_level1_pbl_diagnostic(ds, cfg)

    assert ((out["pbl_quality_flags"].values[4:7] & PBL_BIT_CLOUD_CAPPED) != 0).all()
    assert np.all(out["pbl_height_km"].values[4:7] <= 2.65)


def test_cumulus_topped_pbl_locks_onto_cloud_base_without_dip_or_scale_collapse() -> None:
    """When a mixed layer extends all the way up to a 100x cumulus at 2.3 km,
    PBL must lock cleanly onto cloud base (~2.3 km) instead of dipping below
    or collapsing WCT confidence to zero."""
    true_pbl = np.full(12, 2300.0)
    ds = _synthetic_pbl_level1(pbl_heights_m=true_pbl)
    alt = ds["altitude"].values
    rcs = ds["range_corrected_signal"].values.copy()
    # Uniform well-mixed sub-cloud aerosol up to 2300 m, then 100x cumulus at 2300-2700 m
    for t_i in range(3, 9):
        sub_cloud = alt < 2300.0
        cloud = (alt >= 2300.0) & (alt <= 2700.0)
        rcs[t_i, 0, sub_cloud] = 1.0e6
        rcs[t_i, 0, cloud] = 1.0e8
        rcs[t_i, 0, alt > 2700.0] = 5.0e4
    ds["range_corrected_signal"].values = rcs

    cfg = resolve_pbl_diagnostic_config({"level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}})
    out = compute_level1_pbl_diagnostic(ds, cfg)

    # Tracked height during cumulus stays anchored near 2.3 km (LCL), no dip below 2.0 km
    assert ((out["pbl_quality_flags"].values[3:9] & PBL_BIT_CLOUD_CAPPED) != 0).all()
    assert ((out["pbl_quality_flags"].values[3:9] & PBL_BIT_LOW_CONFIDENCE) == 0).all()
    assert np.all(out["pbl_height_km"].values[3:9] >= 2.15)
    assert np.all(out["pbl_height_km"].values[3:9] <= 2.40)


def test_runner_opt_in_atomic_write_and_incremental_skip(tmp_path: Path) -> None:
    ds = _synthetic_pbl_level1()
    l1_path = tmp_path / "spu_20250510-1200Z_20250510-1240Z_L1.nc"
    ds.to_netcdf(l1_path)

    disabled = {**_viz_config(), "level1": {"pbl_diagnostic": {"enabled": False}}}
    skipped = run_level1_pbl_diagnostic(l1_path, disabled, logging.getLogger("test.pbl"), output_dir=tmp_path / "out")
    assert skipped.status is ExecutionStatus.SKIPPED

    l1_before = l1_path.read_bytes()
    enabled = {**_viz_config(), "level1": {"pbl_diagnostic": candidate_pbl_diagnostic_recipe()}}
    first = run_level1_pbl_diagnostic(
        l1_path,
        enabled,
        logging.getLogger("test.pbl"),
        output_dir=tmp_path / "out",
        root_dir=tmp_path,
    )
    assert first.status is ExecutionStatus.OK
    assert first.output_path is not None and first.output_path.is_file()
    assert Path(str(first.metadata["figure"])).is_file()
    assert l1_path.read_bytes() == l1_before

    # Incremental second run skips
    inc_cfg = {**enabled, "processing": {"incremental": True}}
    second = run_level1_pbl_diagnostic(
        l1_path,
        inc_cfg,
        logging.getLogger("test.pbl"),
        output_dir=tmp_path / "out",
        root_dir=tmp_path,
    )
    assert second.status is ExecutionStatus.SKIPPED
