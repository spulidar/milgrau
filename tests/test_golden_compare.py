"""Tests for the G03 golden baseline structural & numerical comparison harness."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from milgrau.provenance import file_sha256
from tests.validation_helpers.golden_compare import compare_datasets, compare_netcdf_files


def _sample_dataset() -> xr.Dataset:
    return xr.Dataset(
        data_vars={
            "RCS": (("time", "altitude"), np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]])),
            "retrieval_success_flag": (("time",), np.array([1, 0], dtype=np.int8)),
            "Segment_Regime": (("time",), np.array(["day", "night"], dtype=object)),
        },
        coords={
            "time": np.array(["2024-01-01T00:00:00", "2024-01-01T00:10:00"], dtype="datetime64[ns]"),
            "altitude": np.array([100.0, 200.0, 300.0]),
        },
        attrs={
            "Station_Profile": "spu-raman-2018",
            "processing_timestamp_utc": "2026-11-24T00:00:00Z",
            "source_code_sha256": "a" * 64,
        },
    )


def test_g03_comparator_passes_identical_and_ignores_volatile_attrs() -> None:
    ref = _sample_dataset()
    cand = _sample_dataset()
    cand.attrs["processing_timestamp_utc"] = "2026-11-25T12:00:00Z"
    cand.attrs["source_code_sha256"] = "b" * 64
    cand["RCS"].values[0, 0] += 1.0e-9  # within L1 tolerance 1e-7

    report = compare_datasets(ref, cand, stage="L1")
    assert report.passed, report.format_summary()
    assert report.max_abs_diff_by_var["RCS"] == pytest.approx(1.0e-9)


def test_g03_comparator_catches_nan_vs_zero_flag_flip_and_numeric_drift() -> None:
    ref = _sample_dataset()

    # NaN turned into 0.0 must ALWAYS fail (honest missingness)
    cand_nan = _sample_dataset()
    cand_nan["RCS"].values[0, 2] = 0.0
    rep_nan = compare_datasets(ref, cand_nan, stage="L2")
    assert not rep_nan.passed
    assert any(d.category == "missingness" and d.target == "RCS" for d in rep_nan.differences)

    # Integer/flag flip must ALWAYS fail
    cand_flag = _sample_dataset()
    cand_flag["retrieval_success_flag"].values[1] = 1
    rep_flag = compare_datasets(ref, cand_flag, stage="L2")
    assert not rep_flag.passed
    assert any(d.category == "exact" and d.target == "retrieval_success_flag" for d in rep_flag.differences)

    # Numeric drift above tolerance must fail
    cand_drift = _sample_dataset()
    cand_drift["RCS"].values[1, 0] += 1.0e-4
    rep_drift = compare_datasets(ref, cand_drift, stage="L2")
    assert not rep_drift.passed
    assert any(d.category == "numeric" and d.target == "RCS" for d in rep_drift.differences)

    # Non-volatile scientific attribute drift must fail
    cand_attr = _sample_dataset()
    cand_attr.attrs["Station_Profile"] = "spu-legacy"
    rep_attr = compare_datasets(ref, cand_attr, stage="L0")
    assert not rep_attr.passed
    assert any(d.category == "attr" and d.target == "Station_Profile" for d in rep_attr.differences)


@pytest.mark.slow
def test_g03_local_golden_baseline_manifest_integrity_when_present() -> None:
    """Verify frozen local .golden_baseline/ hashes and self-consistency if installed."""
    root = Path(__file__).resolve().parents[1] / ".golden_baseline"
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Local .golden_baseline/ is not present in this checkout.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert len(manifest["eras"]) >= 3

    for era_name, era_entry in manifest["eras"].items():
        for rel_path, expected_sha in era_entry["input_sha256"].items():
            full = root / rel_path
            assert full.is_file(), f"Missing frozen golden input: {era_name}/{rel_path}"
            assert file_sha256(full) == expected_sha, f"Tampered golden input: {rel_path}"
        for stage_label, output_info in era_entry["outputs"].items():
            full = root / output_info["path"]
            assert full.is_file(), f"Missing golden output: {era_name}/{stage_label}"
            assert file_sha256(full) == output_info["sha256"]
            stage_code = stage_label.split("_", 1)[0].upper()
            report = compare_netcdf_files(full, full, stage=stage_code)
            assert report.passed, report.format_summary()
