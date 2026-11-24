"""Level 1 correction diagnostics and metadata assembly."""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

_BINARY_INT8_FLAG_VALUES = np.array([0, 1], dtype=np.int8)

LEVEL1_SIGNAL_VARIABLE_ATTRS: dict[str, dict[str, Any]] = {
    "signal_pre_background": {
        "long_name": "Instrument-corrected lidar signal before atmospheric-background subtraction",
        "description": (
            "Signal after dark-current, dead-time and bin-shift corrections, preserved before the robust "
            "far-range atmospheric-background estimate is subtracted."
        ),
        "units": "channel native corrected units",
    },
    "signal_pre_background_error": {
        "long_name": "One-sigma uncertainty before atmospheric-background subtraction",
        "units": "channel native corrected units",
    },
    "corrected_signal": {
        "long_name": "Instrumentally corrected lidar signal",
        "description": "Signal after dark-current, dead-time, bin-shift and background corrections before range correction",
        "units": "channel native corrected units",
    },
    "corrected_signal_error": {
        "long_name": "One-sigma uncertainty of instrumentally corrected lidar signal",
        "units": "channel native corrected units",
    },
    "range_corrected_signal": {
        "long_name": "Range Corrected Signal",
        "description": "Instrumentally corrected signal multiplied by range squared",
        "units": "a.u. m^2",
    },
    "range_corrected_signal_error": {
        "long_name": "One-sigma uncertainty of Range Corrected Signal",
        "units": "a.u. m^2",
    },
    "pc_saturation_mask": {
        "long_name": "Photon-counting physical saturation mask",
        "description": (
            "1 only where the observed photon-counting rate before dark-current subtraction exceeds a characterized "
            "detector saturation limit after bin-shift alignment; 0 elsewhere. A zero mask is not evidence of "
            "unsaturated operation when pc_saturation_characterized=0."
        ),
        "flag_values": _BINARY_INT8_FLAG_VALUES,
        "flag_meanings": "not_flagged physically_saturated",
    },
}


def finalize_correction_dataset(
    final_ds: xr.Dataset,
    status_records: list[tuple[str, int, int]],
    diagnostic_records: list[dict[str, object]],
) -> xr.Dataset:
    """Attach correction status and diagnostics to the concatenated Level 1 dataset."""
    for name, attrs in LEVEL1_SIGNAL_VARIABLE_ATTRS.items():
        if name in final_ds:
            final_ds[name].attrs.update(attrs)

    status_map = {name: (ok, dc) for name, ok, dc in status_records}
    final_channels = final_ds.channel.values.astype(str)
    final_ds["channel_correction_success"] = xr.DataArray(
        [status_map.get(ch, (0, 0))[0] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.int8)
    final_ds["dark_current_used"] = xr.DataArray(
        [status_map.get(ch, (0, 0))[1] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.int8)
    final_ds["channel_correction_success"].attrs.update(
        {"flag_values": _BINARY_INT8_FLAG_VALUES, "flag_meanings": "failed success"}
    )
    final_ds["dark_current_used"].attrs.update(
        {"flag_values": _BINARY_INT8_FLAG_VALUES, "flag_meanings": "not_used used"}
    )

    diag_by_channel = {str(record["channel"]): record for record in diagnostic_records}
    final_ds["deadtime_correction_applied"] = xr.DataArray(
        [diag_by_channel[ch]["deadtime_correction_applied"] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.int8)
    final_ds["calibration_assumed_neutral"] = xr.DataArray(
        [diag_by_channel[ch].get("calibration_assumed_neutral", 0) for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.int8)
    final_ds["deadtime_min_denominator_observed"] = xr.DataArray(
        [diag_by_channel[ch]["deadtime_min_denominator_observed"] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.float32)
    final_ds["deadtime_raw_min_denominator_observed"] = xr.DataArray(
        [diag_by_channel[ch]["deadtime_raw_min_denominator_observed"] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.float32)
    final_ds["deadtime_min_denominator_allowed"] = xr.DataArray(
        [diag_by_channel[ch]["deadtime_min_denominator_allowed"] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.float32)
    final_ds["pc_saturation_characterized"] = xr.DataArray(
        [diag_by_channel[ch]["pc_saturation_characterized"] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.int8)
    final_ds["pc_saturation_rate_limit_mhz"] = xr.DataArray(
        [diag_by_channel[ch]["pc_saturation_rate_limit_mhz"] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.float32)
    final_ds["bin_shift_bins"] = xr.DataArray(
        [diag_by_channel[ch]["bin_shift_bins"] for ch in final_channels],
        dims=["channel"],
        coords={"channel": final_channels},
    ).astype(np.int16)

    deadtime_fraction = np.stack([np.asarray(diag_by_channel[ch]["deadtime_clipping_fraction"].values) for ch in final_channels], axis=1)
    raw_deadtime_fraction = np.stack([np.asarray(diag_by_channel[ch]["deadtime_raw_clipping_fraction"].values) for ch in final_channels], axis=1)
    observed_rate_max = np.stack([np.asarray(diag_by_channel[ch]["pc_observed_rate_mhz_max"].values) for ch in final_channels], axis=1)
    pc_saturation_fraction = np.stack([np.asarray(diag_by_channel[ch]["pc_saturation_fraction"].values) for ch in final_channels], axis=1)
    bin_shift_fraction = np.stack([np.asarray(diag_by_channel[ch]["bin_shift_invalid_fraction"].values) for ch in final_channels], axis=1)
    background_estimate = np.stack([np.asarray(diag_by_channel[ch]["background_estimate"].values) for ch in final_channels], axis=1)
    background_standard_error = np.stack([np.asarray(diag_by_channel[ch]["background_standard_error"].values) for ch in final_channels], axis=1)
    background_robust_scale = np.stack([np.asarray(diag_by_channel[ch]["background_robust_scale"].values) for ch in final_channels], axis=1)
    background_valid_bins = np.stack([np.asarray(diag_by_channel[ch]["background_valid_bins"].values) for ch in final_channels], axis=1)
    background_outlier_fraction = np.stack([np.asarray(diag_by_channel[ch]["background_outlier_fraction"].values) for ch in final_channels], axis=1)
    final_ds["deadtime_clipping_fraction"] = xr.DataArray(
        deadtime_fraction,
        dims=["time", "channel"],
        coords={"time": final_ds.time, "channel": final_channels},
    ).astype(np.float32)
    final_ds["deadtime_raw_clipping_fraction"] = xr.DataArray(
        raw_deadtime_fraction,
        dims=["time", "channel"],
        coords={"time": final_ds.time, "channel": final_channels},
    ).astype(np.float32)
    final_ds["pc_observed_rate_mhz_max"] = xr.DataArray(
        observed_rate_max,
        dims=["time", "channel"],
        coords={"time": final_ds.time, "channel": final_channels},
    ).astype(np.float32)
    final_ds["pc_saturation_fraction"] = xr.DataArray(
        pc_saturation_fraction,
        dims=["time", "channel"],
        coords={"time": final_ds.time, "channel": final_channels},
    ).astype(np.float32)
    final_ds["bin_shift_invalid_fraction"] = xr.DataArray(
        bin_shift_fraction,
        dims=["time", "channel"],
        coords={"time": final_ds.time, "channel": final_channels},
    ).astype(np.float32)
    for name, values, dtype in (
        ("background_estimate", background_estimate, np.float32),
        ("background_standard_error", background_standard_error, np.float32),
        ("background_robust_scale", background_robust_scale, np.float32),
        ("background_valid_bins", background_valid_bins, np.int32),
        ("background_outlier_fraction", background_outlier_fraction, np.float32),
    ):
        final_ds[name] = xr.DataArray(
            values,
            dims=["time", "channel"],
            coords={"time": final_ds.time, "channel": final_channels},
        ).astype(dtype)
    final_ds["deadtime_correction_applied"].attrs.update(
        {"flag_values": _BINARY_INT8_FLAG_VALUES, "flag_meanings": "not_applied applied"}
    )
    final_ds["calibration_assumed_neutral"].attrs.update(
        {
            "flag_values": _BINARY_INT8_FLAG_VALUES,
            "flag_meanings": "traceable_calibration neutral_legacy_assumption",
            "description": (
                "Whether this channel used the explicit level1.missing_channel_calibration neutral legacy policy "
                "instead of a traceable station calibration."
            ),
        }
    )
    final_ds["deadtime_clipping_fraction"].attrs.update(
        {
            "units": "1",
            "description": (
                "Fraction of altitude bins where the non-paralyzable dead-time denominator was numerically clipped in "
                "the current productive path after native dark-current subtraction."
            ),
        }
    )
    final_ds["deadtime_raw_clipping_fraction"].attrs.update(
        {
            "units": "1",
            "description": (
                "Diagnostic fraction of altitude bins where the non-paralyzable denominator would fall below the numerical "
                "floor using the directly observed photon-counting rate before dark-current subtraction. This does not by "
                "itself define physical detector saturation."
            ),
        }
    )
    final_ds["deadtime_raw_min_denominator_observed"].attrs.update(
        {
            "units": "1",
            "description": (
                "Minimum non-paralyzable dead-time denominator evaluated from the directly observed photon-counting rate "
                "before dark-current subtraction; NaN for non-PC channels or when dead-time correction is disabled."
            ),
        }
    )
    final_ds["pc_observed_rate_mhz_max"].attrs.update(
        {
            "units": "MHz",
            "description": (
                "Per-profile maximum photon-counting rate calculated directly from acquired counts, Laser_Shots, and native "
                "bin time before dark-current subtraction, dead-time correction, bin shift, or background subtraction; NaN "
                "for non-PC channels."
            ),
        }
    )
    final_ds["pc_saturation_characterized"].attrs.update(
        {
            "flag_values": _BINARY_INT8_FLAG_VALUES,
            "flag_meanings": "not_characterized characterized",
            "description": "Whether a traceable physical photon-counting saturation rate is available for this channel calibration.",
        }
    )
    final_ds["pc_saturation_rate_limit_mhz"].attrs.update(
        {
            "units": "MHz",
            "description": "Characterized physical photon-counting saturation rate; NaN when unavailable or not applicable.",
        }
    )
    final_ds["pc_saturation_fraction"].attrs.update(
        {"units": "1", "description": "Fraction of altitude bins where the characterized physical pc_saturation_mask equals 1."}
    )
    final_ds["bin_shift_invalid_fraction"].attrs.update({"units": "1", "description": "Fraction of altitude bins introduced by bin-shift alignment and marked as NaN."})
    final_ds["bin_shift_bins"].attrs.update({"units": "bins"})
    final_ds["background_estimate"].attrs.update(
        {
            "long_name": "Robust atmospheric-background location estimate",
            "description": "Per-profile median/MAD far-range background estimate subtracted from corrected_signal.",
            "units": "channel native corrected units",
        }
    )
    final_ds["background_standard_error"].attrs.update(
        {
            "long_name": "One-sigma uncertainty of robust background location",
            "description": "Gaussian-equivalent standard error of the median; shared across altitude bins within one profile/channel.",
            "units": "channel native corrected units",
            "uncertainty_correlation": "fully_correlated_across_altitude_for_each_profile_channel",
        }
    )
    final_ds["background_robust_scale"].attrs.update(
        {
            "long_name": "Robust background-window scale",
            "description": "Gaussian-consistent 1.4826*MAD; zero MAD remains zero to preserve robustness to isolated extremes.",
            "units": "channel native corrected units",
        }
    )
    final_ds["background_valid_bins"].attrs.update({"long_name": "Valid bins in robust background estimate", "units": "1"})
    final_ds["background_outlier_fraction"].attrs.update(
        {
            "long_name": "Robust background-window outlier fraction",
            "description": "Fraction beyond the configured MAD-scale threshold; diagnostic only.",
            "units": "1",
        }
    )
    final_ds.attrs["background_estimator"] = str(
        next(iter(diag_by_channel.values()))["background_estimator"]
    )
    final_ds.attrs["neutral_legacy_calibration_channel_count"] = int(final_ds["calibration_assumed_neutral"].sum().item())
    return final_ds
