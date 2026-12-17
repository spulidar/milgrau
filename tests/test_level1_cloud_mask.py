"""Unit and regression tests for opt-in Level 1 2D cloud-mask diagnostics and plots."""

from __future__ import annotations

import logging
from pathlib import Path

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from milgrau.config.loader import load_config
from milgrau.config.recipe import effective_stage_recipe
from milgrau.level1.cloud_mask import (
    BIT_MISSING_RCS,
    BIT_OUTSIDE_SEARCH_REGION,
    BIT_SATURATED_PC,
    CLOUD_AEROSOL_OR_PBL,
    CLOUD_CLEAR,
    CLOUD_DETECTED,
    CLOUD_UNSCREENED,
    CloudMaskConfigurationError,
    CloudMaskInputError,
    OPACITY_INDETERMINATE,
    OPACITY_NON_OPAQUE,
    OPACITY_OPAQUE,
    REASON_DILATED_NEIGHBOR,
    REASON_HIGH_CLOUD,
    REASON_LOW_CLOUD,
    REASON_OPAQUE,
    candidate_cloud_mask_recipe,
    compute_level1_cloud_mask,
    resolve_cloud_mask_config,
    run_level1_cloud_mask,
    validate_cloud_mask_contract,
    write_cloud_mask_netcdf,
)
from milgrau.level1.config import resolve_level1_config
from milgrau.operations import ExecutionStatus
from milgrau.viz import cloud_mask as cloud_mask_viz
from milgrau.viz import quicklooks


def _viz_config(*, color_scale: str = "log") -> dict:
    return {
        "processing": {"incremental": False},
        "visualization": {
            "output_format": "png",
            "dpi": 72,
            "level1_figures": {"enabled": True},
            "altitude_ranges_km": [5, 15, 30],
            "channels_to_plot": ["532.PC"],
            "quicklook": {
                "show_pbl": False,
                "show_tropopause": False,
                "mean_profile_smooth_bins": 5,
                "mean_chunk_profiles": 16,
                "max_time_gap_minutes": 10,
                "max_time_samples": 720,
                "max_altitude_bins": 1200,
                "missing_data_color": "lightgray",
                "colormap": "jet",
                "color_scale": color_scale,
            },
        },
    }


def _synthetic_level1(
    *,
    times: pd.DatetimeIndex | None = None,
    dz_m: float = 7.5,
    max_alt_m: float = 30000.0,
    station_altitude_m: float = 740.0,
    cpt_asl_km: float = 17.0,
    cpt_valid: int | None = 1,
    solar_regimes: list[str] | None = None,
    segment_ids: list[str] | None = None,
    channel: str = "532.PC",
    channel_success: int = 1,
    seed: int = 42,
) -> xr.Dataset:
    if times is None:
        times = pd.date_range("2025-05-10T02:00:00", periods=10, freq="1min")
    n_prof = len(times)
    altitude = np.arange(dz_m / 2.0, max_alt_m, dz_m, dtype=np.float64)
    n_alt = altitude.size

    # Smooth exponential pressure/temperature and clean molecular-like RCS + tiny noise
    temperature_k = np.maximum(200.0, 290.0 - 0.0065 * np.minimum(altitude, 16000.0))
    pressure_hpa = 1013.25 * np.exp(-altitude / 8000.0)
    p_over_t = pressure_hpa / temperature_k

    rng = np.random.default_rng(seed)
    base_rcs = 1.0e6 * p_over_t[None, :] * (1.0 + rng.normal(0.0, 0.01, size=(n_prof, n_alt)))
    base_rcs = np.maximum(base_rcs, 1.0)
    rcs = base_rcs[:, None, :].astype(np.float32)
    err = (0.02 * rcs).astype(np.float32)

    atm_times = pd.date_range(times[0].floor("h"), periods=2, freq="1h")
    solar = np.array(solar_regimes or ["night"] * n_prof, dtype=object)
    segs = np.array(segment_ids or ["seg00"] * n_prof, dtype=object)
    unique_segs = list(dict.fromkeys(segs.tolist()))
    seg_regimes = [solar[np.flatnonzero(segs == s)[0]] for s in unique_segs]

    data_vars: dict[str, object] = {
        "corrected_signal": (("time", "channel", "altitude"), rcs / np.maximum(altitude, 1.0) ** 2),
        "corrected_signal_error": (("time", "channel", "altitude"), err / np.maximum(altitude, 1.0) ** 2),
        "range_corrected_signal": (("time", "channel", "altitude"), rcs),
        "range_corrected_signal_error": (("time", "channel", "altitude"), err),
        "pc_saturation_mask": (("time", "channel", "altitude"), np.zeros(rcs.shape, dtype=np.int8)),
        "channel_correction_success": (("channel",), np.array([channel_success], dtype=np.int8)),
        "Atmospheric_Temperature_K": (
            ("atmosphere_time", "altitude"),
            np.vstack([temperature_k] * len(atm_times)),
        ),
        "Atmospheric_Pressure_hPa": (
            ("atmosphere_time", "altitude"),
            np.vstack([pressure_hpa] * len(atm_times)),
        ),
        "Atmospheric_Source_Type": (("atmosphere_time",), np.array(["era5"] * len(atm_times), dtype=object)),
        "Atmospheric_Source_Time_Delta_hours": (("atmosphere_time",), np.zeros(len(atm_times))),
        "Atmospheric_USSA76_Fallback_Fraction": (("atmosphere_time",), np.zeros(len(atm_times))),
        "Tropopause_CPT_km": (("atmosphere_time",), np.full(len(atm_times), cpt_asl_km, dtype=np.float64)),
        "solar_elevation_deg": (("time",), np.where(solar == "night", -25.0, 25.0)),
        "solar_regime": (("time",), solar),
        "segment_id": (("time",), segs),
        "Segment_Label": (("segments",), np.array(unique_segs, dtype=object)),
        "Segment_Regime": (("segments",), np.array(seg_regimes, dtype=object)),
        "Segment_Start_Time_UTC": (("segments",), np.arange(len(unique_segs), dtype=np.int64)),
        "Segment_End_Time_UTC": (("segments",), np.arange(1, len(unique_segs) + 1, dtype=np.int64)),
    }
    if cpt_valid is not None:
        data_vars["Tropopause_CPT_Valid"] = (
            ("atmosphere_time",),
            np.full(len(atm_times), cpt_valid, dtype=np.int8),
        )

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": times,
            "channel": np.array([channel], dtype=object),
            "altitude": ("altitude", altitude, {"units": "m"}),
            "atmosphere_time": atm_times,
        },
        attrs={
            "Session_ID": "spu_20250510-0200Z_20250510-0210Z",
            "thermodynamic_station_altitude_m": station_altitude_m,
            "thermodynamic_sources_present": "era5",
            "thermodynamic_profile_source_type": "time_resolved",
            "thermodynamic_profile_available": "true",
            "thermodynamic_profile_standard_fallback_fraction": 0.0,
            "Solar_Day_Night_Threshold_deg": -3.0,
            "Solar_Position_Algorithm": "test",
            "Segment_Count": len(unique_segs),
        },
    )


def test_repository_config_keeps_cloud_mask_disabled_and_quicklook_log() -> None:
    config = load_config("config.yaml")
    cm = resolve_cloud_mask_config(config)
    assert cm.enabled is False

    # Productive Level 1 and Level 2 stage recipes remain valid and unaffected.
    l1_cfg = resolve_level1_config(config)
    assert l1_cfg.background.start_altitude_m == 29000.0
    l2_recipe = effective_stage_recipe("level2", config)
    assert l2_recipe["cloud_screening"] == {"enabled": False}
    viz_recipe = effective_stage_recipe("visualization", config)
    assert viz_recipe["quicklook"]["color_scale"] == "log"


def test_cloud_mask_config_strict_validation() -> None:
    assert resolve_cloud_mask_config({}).enabled is False
    assert resolve_cloud_mask_config({"level1": {"cloud_mask": {"enabled": False}}}).enabled is False

    with pytest.raises(CloudMaskConfigurationError, match="enabled"):
        resolve_cloud_mask_config({"level1": {"cloud_mask": {}}})

    incomplete = {"level1": {"cloud_mask": {"enabled": True}}}
    with pytest.raises(CloudMaskConfigurationError, match="missing"):
        resolve_cloud_mask_config(incomplete)

    bad_smooth = candidate_cloud_mask_recipe()
    bad_smooth["detection"]["smooth_bins"] = 4
    with pytest.raises(CloudMaskConfigurationError, match="odd"):
        resolve_cloud_mask_config({"level1": {"cloud_mask": bad_smooth}})

    valid = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})
    assert valid.enabled is True
    assert valid.detection is not None
    assert valid.detection.rebin_resolution_m == 60.0


def test_clean_session_detects_no_clouds_and_keeps_solar_regime_orthogonal() -> None:
    ds_l1 = _synthetic_level1(solar_regimes=["day"] * 5 + ["night"] * 5)
    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})

    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)
    validate_cloud_mask_contract(ds_mask)

    assert int((ds_mask["cloud_mask"].values == CLOUD_DETECTED).sum()) == 0
    assert int((ds_mask["cloud_mask"].values == CLOUD_CLEAR).sum()) > 0
    assert int((ds_mask["profile_excluded"].values == 1).sum()) == 0
    assert list(ds_mask["solar_regime"].values[:5]) == ["day"] * 5
    assert list(ds_mask["solar_regime"].values[5:]) == ["night"] * 5
    assert np.all(ds_mask["opacity_state"].values == OPACITY_NON_OPAQUE)


def test_cirrus_and_low_cloud_detection_plus_asl_to_agl_tropopause() -> None:
    ds_l1 = _synthetic_level1(station_altitude_m=1000.0, cpt_asl_km=16.0, cpt_valid=1)
    alt = ds_l1["altitude"].values
    rcs = ds_l1["range_corrected_signal"].values.copy()

    # Inject a persistent cirrus layer at 11.0-11.4 km (profiles 2..4)
    cirrus = (alt >= 11000.0) & (alt <= 11400.0)
    rcs[2:5, 0, cirrus] *= 12.0
    # Inject a persistent low cloud at 3.0-3.3 km (profiles 7..8)
    low_cloud = (alt >= 3000.0) & (alt <= 3300.0)
    rcs[7:9, 0, low_cloud] *= 15.0
    # Inject a spike at 14.7 km AGL: above CPT_AGL - 500 m = (16000 - 1000) - 500 = 14500 m,
    # even though it would be BELOW 16000 - 500 = 15500 m if ASL were not converted to AGL!
    above_agl_ceiling = (alt >= 14650.0) & (alt <= 14950.0)
    rcs[0:10, 0, above_agl_ceiling] *= 20.0
    ds_l1["range_corrected_signal"].values = rcs

    recipe = candidate_cloud_mask_recipe()
    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": recipe}})
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)

    # Effective CPT AGL = 15000 m, search ceiling = 14500 m
    np.testing.assert_allclose(ds_mask["tropopause_cpt_agl_m"].values, 15000.0)
    np.testing.assert_allclose(ds_mask["tropopause_search_ceiling_m"].values, 14500.0)
    assert np.all(ds_mask["tropopause_fallback_used"].values == 0)

    h_m = ds_mask["altitude"].values
    # Spike above 14.5 km AGL must stay unscreened (not detected as cloud!)
    above_mask = ds_mask["cloud_mask"].values[:, h_m >= 14600.0]
    assert np.all(above_mask == CLOUD_UNSCREENED)
    assert np.all((ds_mask["cloud_detection_quality_flags"].values[:, h_m >= 14600.0] & BIT_OUTSIDE_SEARCH_REGION) != 0)

    # High cloud at profiles 2..4 excluded (+ dilated neighbors 1 and 5)
    assert list(np.flatnonzero(ds_mask["profile_has_high_cloud"].values == 1)) == [2, 3, 4]
    assert list(np.flatnonzero(ds_mask["profile_excluded"].values == 1)) == [1, 2, 3, 4, 5]
    assert (int(ds_mask["profile_exclusion_reason"].values[1]) & REASON_DILATED_NEIGHBOR) != 0
    assert (int(ds_mask["profile_exclusion_reason"].values[2]) & REASON_HIGH_CLOUD) != 0

    # Low cloud at profiles 7..8 detected but retained by default policy
    assert list(np.flatnonzero(ds_mask["profile_has_low_cloud_only"].values == 1)) == [7, 8]
    assert int(ds_mask["profile_excluded"].values[7]) == 0
    assert int(ds_mask["profile_excluded"].values[8]) == 0

    # When policy opts into excluding low clouds, profiles 7..8 are excluded with REASON_LOW_CLOUD
    recipe["profile_selection"]["exclude_low_clouds"] = True
    cm_cfg_low = resolve_cloud_mask_config({"level1": {"cloud_mask": recipe}})
    ds_mask_low = compute_level1_cloud_mask(ds_l1, cm_cfg_low)
    assert (int(ds_mask_low["profile_exclusion_reason"].values[7]) & REASON_LOW_CLOUD) != 0
    assert int(ds_mask_low["profile_excluded"].values[7]) == 1


def test_tropopause_fallback_for_explicit_invalid_and_legacy_sentinel() -> None:
    ds_explicit = _synthetic_level1(cpt_asl_km=16.5, cpt_valid=0)
    ds_legacy = _synthetic_level1(cpt_asl_km=-999.0, cpt_valid=None)
    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})

    for ds in (ds_explicit, ds_legacy):
        out = compute_level1_cloud_mask(ds, cm_cfg)
        assert np.all(out["tropopause_fallback_used"].values == 1)
        np.testing.assert_allclose(out["tropopause_cpt_agl_m"].values, 16500.0)
        np.testing.assert_allclose(out["tropopause_search_ceiling_m"].values, 16000.0)


def test_temporal_gaps_do_not_bridge_persistence_or_dilation_and_segments_block_dilation() -> None:
    # Gap of 30 minutes between index 2 and index 3; segment switch between index 6 and index 7.
    times = pd.to_datetime(
        [
            "2025-05-10T02:00:00",
            "2025-05-10T02:01:00",
            "2025-05-10T02:02:00",
            "2025-05-10T02:32:00",
            "2025-05-10T02:33:00",
            "2025-05-10T02:34:00",
            "2025-05-10T02:35:00",
            "2025-05-10T02:36:00",
            "2025-05-10T02:37:00",
        ]
    )
    segs = ["seg00"] * 7 + ["seg01"] * 2
    solar = ["night"] * 7 + ["day"] * 2
    ds_l1 = _synthetic_level1(times=times, segment_ids=segs, solar_regimes=solar)
    alt = ds_l1["altitude"].values
    rcs = ds_l1["range_corrected_signal"].values.copy()

    # Single-profile spike right before the 30-min gap (idx 2) and right after (idx 3)
    spike_layer = (alt >= 10000.0) & (alt <= 10300.0)
    rcs[2, 0, spike_layer] *= 15.0
    rcs[3, 0, spike_layer] *= 15.0

    # Persistent high cloud at idx 5..6 (right before segment transition seg00 -> seg01)
    rcs[5:7, 0, spike_layer] *= 15.0
    ds_l1["range_corrected_signal"].values = rcs

    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)

    # Indices 2 and 3 must NOT be merged into a persistent cloud across the 30-min gap
    assert int(ds_mask["cloud_layer_count"].values[2]) == 0
    assert int(ds_mask["cloud_layer_count"].values[3]) == 0

    # Persistent cloud at 5..6 dilates to 4 (same run/segment) but NOT to 7 (different segment)
    assert list(np.flatnonzero(ds_mask["profile_has_high_cloud"].values == 1)) == [5, 6]
    assert list(np.flatnonzero(ds_mask["profile_excluded"].values == 1)) == [4, 5, 6]
    assert int(ds_mask["profile_excluded"].values[7]) == 0


def test_nan_and_pc_saturation_propagate_without_zero_filling() -> None:
    ds_l1 = _synthetic_level1()
    alt = ds_l1["altitude"].values
    rcs = ds_l1["range_corrected_signal"].values.copy()
    sat = ds_l1["pc_saturation_mask"].values.copy()

    # Missing RCS band around 5 km in profile 3
    missing_band = (alt >= 5000.0) & (alt <= 5400.0)
    rcs[3, 0, missing_band] = np.nan
    # Saturated PC band around 7 km in profile 4
    sat_band = (alt >= 7000.0) & (alt <= 7400.0)
    sat[4, 0, sat_band] = 1
    rcs[4, 0, sat_band] = 1.0e12  # huge spike that must be masked by saturation, not detected as cloud!

    ds_l1["range_corrected_signal"].values = rcs
    ds_l1["pc_saturation_mask"].values = sat

    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)
    h_m = ds_mask["altitude"].values

    miss_rebin = (h_m >= 5060.0) & (h_m <= 5340.0)
    assert np.all(ds_mask["cloud_mask"].values[3, miss_rebin] == CLOUD_UNSCREENED)
    assert np.all((ds_mask["cloud_detection_quality_flags"].values[3, miss_rebin] & BIT_MISSING_RCS) != 0)

    sat_rebin = (h_m >= 7060.0) & (h_m <= 7340.0)
    assert np.all(ds_mask["cloud_mask"].values[4, sat_rebin] == CLOUD_UNSCREENED)
    assert np.all((ds_mask["cloud_detection_quality_flags"].values[4, sat_rebin] & BIT_SATURATED_PC) != 0)
    assert int((ds_mask["cloud_mask"].values == CLOUD_DETECTED).sum()) == 0


def test_opacity_detects_attenuated_profiles_and_handles_indeterminate_safely() -> None:
    ds_l1 = _synthetic_level1()
    alt = ds_l1["altitude"].values
    rcs = ds_l1["range_corrected_signal"].values.copy()
    ref_band = (alt >= 15500.0) & (alt <= 18500.0)
    # Profile 4 heavily attenuated (opaque)
    rcs[4, 0, ref_band] *= 0.05
    # Profile 8 completely missing in ref_band -> indeterminate, not falsely non-opaque
    rcs[8, 0, ref_band] = np.nan
    ds_l1["range_corrected_signal"].values = rcs

    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)

    assert int(ds_mask["opacity_state"].values[4]) == OPACITY_OPAQUE
    assert int(ds_mask["profile_is_opaque"].values[4]) == 1
    assert (int(ds_mask["profile_exclusion_reason"].values[4]) & REASON_OPAQUE) != 0
    assert int(ds_mask["opacity_state"].values[8]) == OPACITY_INDETERMINATE
    assert np.isnan(ds_mask["opacity_signal_ratio"].values[8])

    # Too few profiles (< min_reference_profiles) -> all indeterminate safely
    short_l1 = _synthetic_level1(times=pd.date_range("2025-05-10T02:00:00", periods=2, freq="1min"))
    short_mask = compute_level1_cloud_mask(short_l1, cm_cfg)
    assert np.all(short_mask["opacity_state"].values == OPACITY_INDETERMINATE)


def test_opacity_low_snr_daytime_noise_is_marked_indeterminate_not_opaque() -> None:
    """Pure daytime solar background noise at 15.5-18.5 km must never trigger false opaque flags."""
    rng = np.random.default_rng(123)
    times = pd.date_range("2024-09-13T15:50:00", periods=20, freq="1min")
    ds_l1 = _synthetic_level1(times=times, solar_regimes=["day"] * 20)
    alt = ds_l1["altitude"].values
    ref_band = (alt >= 15500.0) & (alt <= 18500.0)
    rcs = ds_l1["range_corrected_signal"].values.copy()
    err = ds_l1["range_corrected_signal_error"].values.copy()

    # Replace 15.5-18.5 km with zero-mean daytime background noise (sigma = 6e6)
    profile_bg_offset = rng.normal(0.0, 6.0e6, size=(20, 1))
    bin_noise = rng.normal(0.0, 3.0e7, size=(20, int(ref_band.sum())))
    rcs[:, 0, ref_band] = (profile_bg_offset + bin_noise).astype(np.float32)
    err[:, 0, ref_band] = 3.0e7
    ds_l1["range_corrected_signal"].values = rcs
    ds_l1["range_corrected_signal_error"].values = err
    # Correlated background standard error per profile matching ~5e6 at 17 km
    r2_mean = float(np.mean(alt[ref_band] ** 2))
    ds_l1["background_standard_error"] = (
        ("time", "channel"),
        np.full((20, 1), 5.0e6 / r2_mean, dtype=np.float32),
    )

    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)

    assert np.all(ds_mask["opacity_state"].values == OPACITY_INDETERMINATE)
    assert int((ds_mask["profile_is_opaque"].values == 1).sum()) == 0
    assert np.all(ds_mask["opacity_reference_snr"].values < 5.0)


def test_lower_troposphere_classifier_separates_smoke_and_pbl_from_real_cumulus() -> None:
    """Dense smooth PBL and stratified smoke plumes are reclassified as aerosol/PBL (2),
    while sharp variable cumulus clouds remain CLOUD_DETECTED (1)."""
    times = pd.date_range("2024-09-13T16:00:00", periods=14, freq="1min")
    ds_l1 = _synthetic_level1(times=times, solar_regimes=["day"] * 14)
    alt = ds_l1["altitude"].values
    rcs = ds_l1["range_corrected_signal"].values.copy()

    # Smooth dense smoke-filled PBL up to 2.5 km across profiles 0..7 (gentle rise, no cloud base)
    pbl_band = alt <= 2500.0
    rcs[0:8, 0, pbl_band] *= 14.0
    # Smooth detached stratified smoke ribbon at 3.6-3.9 km (moderate contrast ~3.5x, tiny dt_var)
    smoke_ribbon = (alt >= 3600.0) & (alt <= 3900.0)
    rcs[1:6, 0, smoke_ribbon] *= 3.8
    # Sharp variable cumulus cloud at 2.4-2.8 km on profiles 9..13 (strong contrast 15-40x, high dt_var)
    cumulus = (alt >= 2400.0) & (alt <= 2800.0)
    for offset, mult in enumerate((15.0, 42.0, 18.0, 50.0, 22.0)):
        rcs[9 + offset, 0, cumulus] *= mult
    ds_l1["range_corrected_signal"].values = rcs
    ds_l1["PBL_Height_km"] = (("time",), np.full(14, 2.55, dtype=np.float32))

    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)
    validate_cloud_mask_contract(ds_mask)

    # Smoke PBL / stratified ribbon profiles (0..7) reclassified as CLOUD_AEROSOL_OR_PBL, zero clouds
    assert int((ds_mask["cloud_mask"].values[0:8] == CLOUD_DETECTED).sum()) == 0
    assert int((ds_mask["cloud_mask"].values[0:8] == CLOUD_AEROSOL_OR_PBL).sum()) > 0
    assert int((ds_mask["profile_has_aerosol_or_pbl_layer"].values[0:8] == 1).sum()) > 0
    assert int((ds_mask["profile_has_low_cloud_only"].values[0:8] == 1).sum()) == 0

    # Real cumulus profiles (9..13) remain CLOUD_DETECTED (1)
    assert int((ds_mask["cloud_mask"].values[9:14] == CLOUD_DETECTED).sum()) > 0
    assert int((ds_mask["profile_has_low_cloud_only"].values[9:14] == 1).sum()) >= 4


def test_uniform_vertical_rebinning_scales_physically_across_native_grids() -> None:
    ds_75 = _synthetic_level1(dz_m=7.5)
    ds_150 = _synthetic_level1(dz_m=15.0)
    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})

    m_75 = compute_level1_cloud_mask(ds_75, cm_cfg)
    m_150 = compute_level1_cloud_mask(ds_150, cm_cfg)

    assert int(m_75.attrs["cloud_mask_rebin_factor"]) == 8
    assert int(m_150.attrs["cloud_mask_rebin_factor"]) == 4
    assert np.isclose(m_75.attrs["cloud_mask_effective_vertical_resolution_m"], 60.0)
    assert np.isclose(m_150.attrs["cloud_mask_effective_vertical_resolution_m"], 60.0)


def test_missing_or_failed_channel_raises_input_error() -> None:
    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})

    ds_wrong_ch = _synthetic_level1(channel="355.PC")
    with pytest.raises(CloudMaskInputError, match="532.PC"):
        compute_level1_cloud_mask(ds_wrong_ch, cm_cfg)

    ds_failed_ch = _synthetic_level1(channel="532.PC", channel_success=0)
    with pytest.raises(CloudMaskInputError, match="failed Level 1 correction"):
        compute_level1_cloud_mask(ds_failed_ch, cm_cfg)


def test_atomic_netcdf_roundtrip_and_runner_opt_in_behavior(tmp_path: Path) -> None:
    ds_l1 = _synthetic_level1()
    l1_path = tmp_path / "spu_20250510-0200Z_20250510-0210Z_L1.nc"
    ds_l1.to_netcdf(l1_path)

    # Disabled config -> SKIPPED and creates no files
    disabled_cfg = {**_viz_config(), "level1": {"cloud_mask": {"enabled": False}}}
    skipped = run_level1_cloud_mask(l1_path, disabled_cfg, logging.getLogger("test.cm"), output_dir=tmp_path / "out")
    assert skipped.status is ExecutionStatus.SKIPPED
    assert not (tmp_path / "out").exists()

    # Enabled config -> writes NetCDF + 2 figures atomically without modifying L1
    l1_bytes_before = l1_path.read_bytes()
    enabled_cfg = {**_viz_config(), "level1": {"cloud_mask": candidate_cloud_mask_recipe()}}
    result = run_level1_cloud_mask(
        l1_path,
        enabled_cfg,
        logging.getLogger("test.cm"),
        output_dir=tmp_path / "out",
        root_dir=tmp_path,
    )
    assert result.status is ExecutionStatus.OK
    assert result.output_path is not None and result.output_path.is_file()
    assert l1_path.read_bytes() == l1_bytes_before
    assert result.metadata["figures_generated"] == 2
    for key in ("diagnostic_figure", "quicklook_figure"):
        fig_path = Path(str(result.metadata[key]))
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 0

    with xr.open_dataset(result.output_path) as reopened:
        validate_cloud_mask_contract(reopened)
        assert reopened.attrs["source_level1_sha256"]
        assert reopened.attrs["Input_Level1_File"] == l1_path.name

    # Standalone write_cloud_mask_netcdf roundtrip check
    target = tmp_path / "roundtrip_L1_cloudmask.nc"
    cm_cfg = resolve_cloud_mask_config(enabled_cfg)
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)
    written = write_cloud_mask_netcdf(ds_mask, target)
    assert written == target and target.is_file()

    # Incremental run skips current cloud mask; force (incremental=False) regenerates
    inc_cfg = {
        **enabled_cfg,
        "processing": {"incremental": True},
    }
    reused = run_level1_cloud_mask(
        l1_path,
        inc_cfg,
        logging.getLogger("test.cm"),
        output_dir=tmp_path / "out",
        root_dir=tmp_path,
    )
    assert reused.status is ExecutionStatus.SKIPPED
    forced = run_level1_cloud_mask(
        l1_path,
        enabled_cfg,
        logging.getLogger("test.cm"),
        output_dir=tmp_path / "out",
        root_dir=tmp_path,
    )
    assert forced.status is ExecutionStatus.OK


@pytest.mark.parametrize(
    "times,time_range_utc",
    [
        (
            pd.to_datetime(
                [
                    "2025-05-10T02:00:00",
                    "2025-05-10T02:02:00",
                    "2025-05-10T02:04:00",
                    "2025-05-10T02:30:00",
                    "2025-05-10T02:32:00",
                ]
            ),
            None,
        ),
        (
            pd.to_datetime(["2025-05-10T02:05:00"]),
            None,
        ),
        (
            pd.to_datetime(["2025-05-10T02:05:00", "2025-05-10T02:10:00"]),
            (pd.Timestamp("2025-05-10T02:00:00"), pd.Timestamp("2025-05-10T03:00:00")),
        ),
    ],
)
def test_cloud_mask_quicklook_matches_rcs_quicklook_axes_exactly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    times: pd.DatetimeIndex,
    time_range_utc: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> None:
    ds_l1 = _synthetic_level1(times=times)
    cfg = _viz_config(color_scale="log")
    cm_cfg = resolve_cloud_mask_config({"level1": {"cloud_mask": candidate_cloud_mask_recipe()}})
    ds_mask = compute_level1_cloud_mask(ds_l1, cm_cfg)

    rcs_captured: dict[str, object] = {}
    mask_captured: dict[str, object] = {}

    def capture_rcs(fig, out_path, dpi):
        del dpi
        ax0 = fig.axes[0]
        rcs_captured["xlim"] = ax0.get_xlim()
        rcs_captured["ylim"] = ax0.get_ylim()
        rcs_captured["pos"] = tuple(ax0.get_position().bounds)
        rcs_captured["norm"] = ax0.collections[0].norm
        plt.close(fig)
        return Path(out_path)

    def capture_mask(fig, out_path, dpi):
        del dpi
        ax0 = fig.axes[0]
        mask_captured["xlim"] = ax0.get_xlim()
        mask_captured["ylim"] = ax0.get_ylim()
        mask_captured["pos"] = tuple(ax0.get_position().bounds)
        plt.close(fig)
        return Path(out_path)

    monkeypatch.setattr(quicklooks, "_save_figure", capture_rcs)
    monkeypatch.setattr(cloud_mask_viz, "_save_figure_atomic", capture_mask)

    ds_plot = ds_l1.assign_coords(altitude=ds_l1["altitude"] / 1000.0)
    quicklooks.plot_quicklook(
        data_slice=ds_plot["range_corrected_signal"].sel(channel="532.PC"),
        error_slice=ds_plot["range_corrected_signal_error"].sel(channel="532.PC"),
        max_altitude=30.0,
        channel_name="532.PC",
        ds=ds_plot,
        output_folder=tmp_path,
        file_name_prefix="spu_test",
        config=cfg,
        root_dir=tmp_path,
        time_range_utc=time_range_utc,
    )
    cloud_mask_viz.plot_cloud_mask_quicklook(
        ds_mask,
        output_folder=tmp_path,
        file_name_prefix="spu_test",
        config=cfg,
        root_dir=tmp_path,
        max_altitude_km=30.0,
        time_range_utc=time_range_utc,
    )

    assert isinstance(rcs_captured["norm"], LogNorm)
    np.testing.assert_allclose(mask_captured["xlim"], rcs_captured["xlim"], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(mask_captured["ylim"], rcs_captured["ylim"], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(mask_captured["pos"], rcs_captured["pos"], rtol=0.0, atol=1e-9)


def test_quicklook_log_scale_falls_back_safely_on_nonpositive_data(tmp_path: Path) -> None:
    times = pd.date_range("2025-05-10T02:00:00", periods=3, freq="1min")
    data = xr.DataArray(
        np.zeros((3, 5), dtype=np.float32),
        dims=("time", "altitude"),
        coords={"time": times, "altitude": np.array([0.5, 1.0, 2.0, 5.0, 10.0])},
    )
    out = quicklooks.plot_quicklook(
        data_slice=data,
        error_slice=data,
        max_altitude=10.0,
        channel_name="532.PC",
        ds=xr.Dataset(coords={"time": times}),
        output_folder=tmp_path,
        file_name_prefix="spu_zero",
        config=_viz_config(color_scale="log"),
        root_dir=tmp_path,
    )
    assert out.is_file() and out.stat().st_size > 0
