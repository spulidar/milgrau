"""Tests for the Level 1 -> Level 2 PC saturation-characterization contract."""

from __future__ import annotations

import numpy as np
import xarray as xr

from milgrau.level2.retrieval import _enforce_pc_saturation_characterization
from milgrau.level2.signal_selection import WavelengthBlockInputs


def _inputs() -> WavelengthBlockInputs:
    return WavelengthBlockInputs(
        wavelength_nm=532,
        analog_channel="532.AN",
        photon_channel="532.PC",
        n_time=1,
        n_altitude=3,
        block_time=np.array([np.datetime64("2024-01-01")]),
        block_groups=[np.array([0])],
        block_segment_id=np.array(["seg00"], dtype=object),
        block_solar_regime=np.array(["night"], dtype=object),
        block_solar_elevation_deg=np.array([-20.0], dtype=np.float64),
        gluing_config={},
        molecular_fit_config={},
        analog_block=np.ones((1, 3)),
        analog_error_block=np.ones((1, 3)),
        analog_correction_valid=True,
        photon_block=np.ones((1, 3)),
        photon_error_block=np.ones((1, 3)),
        photon_mask_block=np.zeros((1, 3)),
        photon_correction_valid=True,
    )


def test_uncharacterized_pc_cannot_be_scientifically_accepted_by_level2() -> None:
    ds = xr.Dataset(
        {"pc_saturation_characterized": (("channel",), np.array([0, 0], dtype=np.int8))},
        coords={"channel": ["532.PC", "532.AN"]},
    )

    resolved = _enforce_pc_saturation_characterization(ds, _inputs())

    assert resolved.photon_correction_valid is False
    assert resolved.analog_correction_valid is True


def test_characterized_pc_retains_level1_correction_validity() -> None:
    ds = xr.Dataset(
        {"pc_saturation_characterized": (("channel",), np.array([1, 0], dtype=np.int8))},
        coords={"channel": ["532.PC", "532.AN"]},
    )

    resolved = _enforce_pc_saturation_characterization(ds, _inputs())

    assert resolved.photon_correction_valid is True


def test_old_level1_without_characterization_metadata_is_not_assumed_clear() -> None:
    ds = xr.Dataset(coords={"channel": ["532.PC", "532.AN"]})

    resolved = _enforce_pc_saturation_characterization(ds, _inputs())

    assert resolved.photon_correction_valid is False


def test_a04_malformed_pc_flag_dimensions_raise_instead_of_silently_disabling_channel() -> None:
    import logging
    import pytest
    from milgrau.level2.retrieval import _apply_provisional_pc_deadtime_guard

    ds_bad_sat = xr.Dataset(
        {"pc_saturation_characterized": (("time", "channel"), np.ones((2, 2), dtype=np.int8))},
        coords={"time": [0, 1], "channel": ["532.PC", "532.AN"]},
    )
    with pytest.raises(ValueError, match="pc_saturation_characterized must have dimensions"):
        _enforce_pc_saturation_characterization(ds_bad_sat, _inputs())

    ds_bad_corr = xr.Dataset(
        {
            "pc_saturation_characterized": (("channel",), np.array([0, 0], dtype=np.int8)),
            "channel_correction_success": (("time", "channel"), np.ones((2, 2), dtype=np.int8)),
        },
        coords={"time": [0, 1], "channel": ["532.PC", "532.AN"]},
    )
    with pytest.raises(ValueError, match="channel_correction_success must have dimensions"):
        _apply_provisional_pc_deadtime_guard(ds_bad_corr, _inputs(), {}, logging.getLogger("test.a04"))


def test_a04_missing_channel_in_pc_flag_keeps_conservative_guard() -> None:
    ds = xr.Dataset(
        {"pc_saturation_characterized": (("channel",), np.array([1], dtype=np.int8))},
        coords={"channel": ["355.PC"]},
    )
    resolved = _enforce_pc_saturation_characterization(ds, _inputs())
    assert resolved.photon_correction_valid is False
