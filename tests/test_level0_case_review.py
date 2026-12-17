"""Independent byte accounting, cross-batch identity and recovery blockers."""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from milgrau.level0.processing import _write_scc_exports
from tests.test_inventory import _config
from tests.test_licel import _write_synthetic_licel_file
from tests.validation_helpers import level0_case_review as review_module
from tests.validation_helpers.level0_audit import fingerprint


def _rows(paths):
    return pd.DataFrame([{
        "filepath": str(path), "session_id": "spu_20240101-0000Z_20240101-0005Z",
        "meas_type": "measurements", "qa_status": "accepted",
        "start_time_utc": "2024-01-01T00:00:00Z", "stop_time": "2024-01-01T00:05:00Z",
        "duration": 300.0, "nshots": 6000, "laser_freq": 20,
    } for path in paths])


@pytest.mark.parametrize("separators", [False, True])
def test_reference_decoder_matches_known_counts_without_productive_helpers(tmp_path, separators):
    path = _write_synthetic_licel_file(tmp_path / "source", n_shots=100, channel_separators=separators)
    result = review_module.decode_reference(path)
    np.testing.assert_array_equal(result["arrays"]["532.PC"], [1, 2, 3, 4])
    np.testing.assert_allclose(result["arrays"]["532.AN"], np.array([1, 2, 3, 4]) * 500 / 4095)
    assert result["layout"] == ("CRLF" if separators else "contiguous")
    assert [ch["shots"] for ch in result["channels"]] == [100, 100]


@pytest.mark.parametrize("mutation", ["truncated", "extra", "bad_separator"])
def test_reference_reader_refuses_unaccounted_bytes(tmp_path, mutation):
    path = _write_synthetic_licel_file(tmp_path / "source", channel_separators=True)
    raw = path.read_bytes()
    if mutation == "truncated":
        path.write_bytes(raw[:-5])
    elif mutation == "extra":
        path.write_bytes(raw + b"ignored junk")
    else:
        path.write_bytes(raw[:-2] + b"!!")
    with pytest.raises(ValueError):
        review_module.decode_reference(path)
    result = review_module.check_file(_rows([path]).iloc[0].to_dict())
    assert result["status"] == "decode_error"


def test_group_identity_preserves_baseline_across_batches_and_detects_signal_swap(tmp_path, monkeypatch):
    first = _write_synthetic_licel_file(tmp_path / "z_first", n_shots=6000)
    bad = _write_synthetic_licel_file(tmp_path / "a_incompatible", n_shots=6000)
    bad.write_bytes(bad.read_bytes().replace(b" 7.5 ", b" 15.0 "))
    last = _write_synthetic_licel_file(tmp_path / "m_last", n_shots=6000)
    rows = _rows([first, bad, last])
    result = review_module.check_group_identity(rows, batch_size=1)
    assert result["parsed_paths"] == [str(first), str(last)]
    assert [item["filepath"] for item in result["parse_rejections"]] == [str(bad)]
    assert result["identity_mismatches"] == []

    parser = review_module.parse_licel_group
    def corrupt_tensor(paths, logger):
        group = parser(paths, logger)
        group["tensors"]["532.PC"][0, 0] += 10
        return group
    monkeypatch.setattr(review_module, "parse_licel_group", corrupt_tensor)
    assert review_module.check_group_identity(rows.iloc[:1])["identity_mismatches"] == [str(first)]


def test_subsecond_zero_header_is_explicitly_blocked_at_scc_export(tmp_path):
    rows = pd.DataFrame({
        "meas_type": ["measurements", "measurements"],
        "start_time_utc": ["2024-01-01T00:00:00Z", "2024-01-01T00:00:01Z"],
        "stop_time": ["2024-01-01T00:00:00Z", "2024-01-01T00:00:02Z"],
        "qa_nominal_duration_s": [0.5, 0.5],
    })
    result = review_module.time_diagnostics(rows)
    assert result["scc_nonpositive_duration_profiles"] == 1
    assert result["scc_normalization_attributes"] == {}
    with pytest.raises(ValueError, match="positive profile durations"):
        _write_scc_exports("audit", {}, rows, {}, {"_scc_catalog": {}}, logging.getLogger("test"))
    assert list(tmp_path.iterdir()) == []


def test_complete_case_review_preserves_sources_and_rejects_drift(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    path = _write_synthetic_licel_file(raw / "source", n_shots=6000)
    audit = tmp_path / "audit"
    audit.mkdir()
    rows = _rows([path])
    rows.to_csv(audit / "current_headers.csv", index=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("fixture configuration")
    product = tmp_path / "products" / "baseline.nc"
    product.parent.mkdir()
    product.write_bytes(b"preserve baseline")
    manifest = [fingerprint(path, "measurements"), fingerprint(config_path, "configuration"),
                fingerprint(product, "product")]
    (audit / "input_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(review_module, "load_config", lambda _: _config())
    output = tmp_path / "review"
    result = review_module.review(audit, rows.session_id.tolist(), config_path, output)
    assert result["file_check_counts"] == {"matched": 1}
    assert result["changed_sources"] == []
    assert result["products_preserved"] == 1
    case = json.loads((output / "sessions.json").read_text())[0]
    assert case["group_identity"]["measurements"]["identity_mismatches"] == []
    assert case["scientific_acceptance"] == "pending"
    with pytest.raises(FileExistsError):
        review_module.review(audit, rows.session_id.tolist(), config_path, output)
    path.write_bytes(path.read_bytes() + b"change")
    with pytest.raises(ValueError, match="Source bytes differ"):
        review_module.review(audit, rows.session_id.tolist(), config_path, tmp_path / "another")
