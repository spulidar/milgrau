"""Tests for Licel header and payload parsing helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

import milgrau.io.licel as licel_module
from milgrau.io.licel import parse_licel_group, parse_single_licel_file, read_licel_header


def _write_synthetic_licel_file(
    path: Path,
    *,
    n_shots: int = 100,
    laser_freq: int = 20,
    channels: list[dict] | None = None,
    channel_separators: bool = False,
    standard_global_header: bool = True,
) -> Path:
    if channels is None:
        channels = [
            {"active": 1, "is_pc": 0, "laser_used": 1, "points": 4, "bin_width_m": 7.5, "wavelength": "532.0", "adc_bits": 12, "shots": n_shots, "adc_range_v": 0.5, "payload": [100, 200, 300, 400]},
            {"active": 1, "is_pc": 1, "laser_used": 1, "points": 4, "bin_width_m": 7.5, "wavelength": "532.0", "adc_bits": 0, "shots": n_shots, "adc_range_v": 0.0, "payload": [1, 2, 3, 4]},
        ]
    line1 = "Synthetic Licel header\n"
    line2 = "HEADER 01/01/2024 00:00:00 01/01/2024 00:05:00\n"
    line3 = f"1 {laser_freq} 0 0 {len(channels)}\n" if standard_global_header else f"SYNTH SYS {n_shots} {laser_freq} {len(channels)}\n"
    with path.open("wb") as handle:
        handle.write(line1.encode())
        handle.write(line2.encode())
        handle.write(line3.encode())
        for channel in channels:
            fields = [
                str(channel["active"]), str(channel["is_pc"]), str(channel.get("laser_used", 1)),
                str(channel["points"]), "1", "800", str(channel.get("bin_width_m", 7.5)),
                str(channel["wavelength"]), "0", "0", "0", "0", str(channel["adc_bits"]),
                str(channel.get("shots", n_shots)), str(channel["adc_range_v"]), "BT00",
            ]
            handle.write((" ".join(fields) + "\n").encode())
        handle.write(b"\n")
        active_channels = [channel for channel in channels if channel["active"]]
        if channel_separators:
            for channel in active_channels:
                np.asarray(channel["payload"], dtype="<i4").tofile(handle)
                handle.write(b"\r\n")
        else:
            np.concatenate([np.asarray(channel["payload"], dtype="<i4") for channel in active_channels]).tofile(handle)
    return path


def test_read_licel_header_reads_standard_channel_shots_and_laser_rate(tmp_path: Path) -> None:
    path = _write_synthetic_licel_file(tmp_path / "basic.licel")
    start, stop, duration, n_shots, laser_freq = read_licel_header(str(path), logger=logging.getLogger("test"))
    assert start is not None and stop is not None
    assert duration == 300.0
    assert n_shots == 100
    assert laser_freq == 20


def test_read_licel_header_keeps_legacy_global_shot_fallback(tmp_path: Path) -> None:
    channels = [{"active": 1, "is_pc": 1, "points": 4, "bin_width_m": 7.5, "wavelength": "532.0", "adc_bits": 0, "shots": 0, "adc_range_v": 0.0, "payload": [1, 2, 3, 4]}]
    path = _write_synthetic_licel_file(tmp_path / "legacy.licel", n_shots=100, channels=channels, standard_global_header=False)
    _, _, _, n_shots, laser_freq = read_licel_header(str(path), logger=logging.getLogger("test"))
    assert n_shots == 100
    assert laser_freq == 20


def test_read_licel_header_resolves_rate_for_active_laser_used(tmp_path: Path) -> None:
    channels = [
        {"active": 1, "is_pc": 0, "laser_used": 2, "points": 4, "bin_width_m": 7.5, "wavelength": "532.0", "adc_bits": 12, "shots": 100, "adc_range_v": 0.5, "payload": [10, 20, 30, 40]},
        {"active": 1, "is_pc": 1, "laser_used": 2, "points": 4, "bin_width_m": 7.5, "wavelength": "532.0", "adc_bits": 0, "shots": 100, "adc_range_v": 0.0, "payload": [1, 2, 3, 4]},
    ]
    path = _write_synthetic_licel_file(tmp_path / "laser2.licel", n_shots=100, laser_freq=10, channels=channels)
    # Rewrite global header line 3 with Rate1=10 and Rate2=20.
    raw_bytes = path.read_bytes()
    updated = raw_bytes.replace(b"1 10 0 0 2\n", b"0 10 100 20 2\n", 1)
    path.write_bytes(updated)

    _, _, _, n_shots, laser_freq = read_licel_header(str(path), logger=logging.getLogger("test"))
    assert n_shots == 100
    assert laser_freq == 20
    parsed = parse_single_licel_file(str(path))
    assert parsed["laser_freq"] == 20


def test_read_licel_header_contains_expected_io_failure(tmp_path: Path) -> None:
    missing = tmp_path / "missing.licel"
    assert read_licel_header(str(missing), logger=logging.getLogger("test")) == (None, None, None, None, None)


def test_read_licel_header_propagates_unexpected_runtime_failure(tmp_path: Path, monkeypatch) -> None:
    path = _write_synthetic_licel_file(tmp_path / "runtime.licel")

    def fail_parser(*_args, **_kwargs):
        raise RuntimeError("synthetic parser defect")

    monkeypatch.setattr(licel_module, "_parse_global_header_line", fail_parser)
    with pytest.raises(RuntimeError, match="synthetic parser defect"):
        read_licel_header(str(path), logger=logging.getLogger("test"))


def test_parse_single_licel_file_converts_analog_with_full_adc_span(tmp_path: Path) -> None:
    path = _write_synthetic_licel_file(tmp_path / "single.licel")
    parsed = parse_single_licel_file(str(path))
    assert parsed["shots_by_channel"] == {"532.AN": 100, "532.PC": 100}
    assert parsed["payload_samples_used"] == 8
    expected = np.array([100, 200, 300, 400], dtype=float) / 100.0 * (500.0 / 4095.0)
    np.testing.assert_allclose(parsed["data"]["532.AN"], expected)
    np.testing.assert_array_equal(parsed["data"]["532.PC"], np.array([1.0, 2.0, 3.0, 4.0]))
    analog = next(channel for channel in parsed["channels_meta"] if channel["name"] == "532.AN")
    pc = next(channel for channel in parsed["channels_meta"] if channel["name"] == "532.PC")
    assert analog["daq_range_mV"] == 500.0
    assert analog["bin_width_m"] == 7.5
    assert analog["acquisition_mode"] == 0
    assert np.isnan(pc["daq_range_mV"])
    assert pc["acquisition_mode"] == 1


def test_parse_single_licel_file_consumes_channel_separators(tmp_path: Path) -> None:
    path = _write_synthetic_licel_file(tmp_path / "separated.licel", channel_separators=True)
    parsed = parse_single_licel_file(str(path))
    assert parsed["extra_payload_samples"] == 0
    expected = np.array([100, 200, 300, 400], dtype=float) / 100.0 * (500.0 / 4095.0)
    np.testing.assert_allclose(parsed["data"]["532.AN"], expected)
    np.testing.assert_array_equal(parsed["data"]["532.PC"], np.array([1.0, 2.0, 3.0, 4.0]))


def test_parse_licel_group_preserves_profile_channel_shots_and_metadata(tmp_path: Path) -> None:
    first = _write_synthetic_licel_file(tmp_path / "a.licel", n_shots=100)
    second_channels = [
        {"active": 1, "is_pc": 0, "points": 4, "bin_width_m": 7.5, "wavelength": "532.0", "adc_bits": 12, "shots": 120, "adc_range_v": 0.5, "payload": [100, 200, 300, 400]},
        {"active": 1, "is_pc": 1, "points": 4, "bin_width_m": 7.5, "wavelength": "532.0", "adc_bits": 0, "shots": 240, "adc_range_v": 0.0, "payload": [1, 2, 3, 4]},
    ]
    second = _write_synthetic_licel_file(tmp_path / "b.licel", channels=second_channels)
    parsed = parse_licel_group([str(first), str(second)], logging.getLogger("test"))
    assert parsed["channels"] == ["532.AN", "532.PC"]
    np.testing.assert_array_equal(parsed["laser_shots"], np.array([[100, 100], [120, 240]], dtype=np.int32))
    assert parsed["channel_metadata"]["532.AN"]["daq_range_mV"] == 500.0
    assert parsed["channel_metadata"]["532.AN"]["bin_width_m"] == 7.5


def test_parse_licel_group_skips_incompatible_files(tmp_path: Path) -> None:
    valid_a = _write_synthetic_licel_file(tmp_path / "a.licel")
    valid_b = _write_synthetic_licel_file(tmp_path / "b.licel")
    invalid = _write_synthetic_licel_file(
        tmp_path / "c.licel",
        channels=[{"active": 1, "is_pc": 0, "points": 4, "bin_width_m": 7.5, "wavelength": "355.0", "adc_bits": 12, "shots": 100, "adc_range_v": 0.5, "payload": [1, 2, 3, 4]}],
    )
    parsed = parse_licel_group([str(valid_a), str(invalid), str(valid_b)], logging.getLogger("test"))
    assert parsed["shots"] == 100
    assert parsed["channels"] == ["532.AN", "532.PC"]
    assert parsed["tensors"]["532.AN"].shape == (2, 4)
    assert parsed["laser_shots"].shape == (2, 2)


def test_parse_licel_group_propagates_unexpected_runtime_failure(monkeypatch) -> None:
    def fail_parser(_filepath: str):
        raise RuntimeError("synthetic group parser defect")

    monkeypatch.setattr(licel_module, "parse_single_licel_file", fail_parser)
    with pytest.raises(RuntimeError, match="synthetic group parser defect"):
        parse_licel_group(["synthetic.licel"], logging.getLogger("test"))


def test_invalid_licel_header_details_are_debug_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    missing = tmp_path / "unreadable-licel"
    logger = logging.getLogger("test.licel.invalid-header-level")
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        result = read_licel_header(str(missing), logger=logger)
    assert result == (None, None, None, None, None)
    records = [record for record in caplog.records if "Invalid Licel header skipped" in record.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    assert str(missing) in records[0].getMessage()


def test_licel_parse_count_is_debug_not_info(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    path = _write_synthetic_licel_file(tmp_path / "parse-debug.licel")
    logger = logging.getLogger("test.licel.parser-level")
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        parsed = parse_licel_group([str(path)], logger=logger)
    assert parsed.get("tensors")
    records = [record for record in caplog.records if "Parsing 1 raw binary files" in record.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG


def test_parse_licel_group_preserves_caller_order_and_identities(tmp_path: Path) -> None:
    first = _write_synthetic_licel_file(tmp_path / "z_first.licel", n_shots=100)
    second = _write_synthetic_licel_file(tmp_path / "a_middle.licel", n_shots=200)
    third = _write_synthetic_licel_file(tmp_path / "m_last.licel", n_shots=300)

    ordered = [str(first), str(second), str(third)]
    parsed = parse_licel_group(ordered, logging.getLogger("test.licel.order"))

    np.testing.assert_array_equal(
        parsed["laser_shots"],
        np.array([[100, 100], [200, 200], [300, 300]], dtype=np.int32),
    )
    assert parsed["accepted_files"] == ordered
    assert parsed["accepted_indices"] == [0, 1, 2]
    assert parsed["rejected_files"] == []


def test_parse_licel_group_tracks_accepted_and_rejected_on_truncated_middle(tmp_path: Path) -> None:
    first = _write_synthetic_licel_file(tmp_path / "01_first.licel", n_shots=100)
    middle = _write_synthetic_licel_file(tmp_path / "02_middle.licel", n_shots=200)
    third = _write_synthetic_licel_file(tmp_path / "03_third.licel", n_shots=300)
    # Truncate the middle binary payload so parsing fails cleanly.
    middle.write_bytes(middle.read_bytes()[:-8])

    parsed = parse_licel_group([str(first), str(middle), str(third)], logging.getLogger("test.licel.trunc"))

    np.testing.assert_array_equal(
        parsed["laser_shots"],
        np.array([[100, 100], [300, 300]], dtype=np.int32),
    )
    assert parsed["accepted_files"] == [str(first), str(third)]
    assert parsed["accepted_indices"] == [0, 2]
    assert len(parsed["rejected_files"]) == 1
    assert parsed["rejected_files"][0]["filepath"] == str(middle)
