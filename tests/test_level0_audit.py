"""Evidence accounting and source preservation for the offline historical audit."""

from hashlib import sha256
import json

import pandas as pd
import pytest

from milgrau.level0.config import resolve_level0_config
from tests.test_inventory import _config
from tests.test_licel import _write_synthetic_licel_file
from tests.validation_helpers import level0_audit as audit_module
from tests.validation_helpers.level0_audit import duration_evidence, parse_qa_log, screen_inventory


@pytest.mark.parametrize(
    ("shots", "rate", "duration", "inferred", "status"),
    [
        (10, 20, 1, 0.5, "compatible_with_timestamp_quantization"),
        (10, 20, 0, 0.5, "zero_header_within_jitter"),
        (21, 10, 3, 2.1, "compatible_with_timestamp_quantization"),
        (601, 20, 30, 30.05, "compatible_with_timestamp_quantization"),
        (601, 20, 60, 30.05, "discrepancy_exceeds_jitter"),
        (601, 20, 0, 30.05, "discrepancy_exceeds_jitter"),
        (20, 20, 1, 1, "exact"),
        (10, 20, -1, 0.5, "invalid_exposure_or_header"),
        (10, 0, 1, None, "invalid_exposure_or_header"),
        (0, 20, 1, None, "invalid_exposure_or_header"),
        ("nan", 20, 1, None, "invalid_exposure_or_header"),
        (10, "inf", 1, None, "invalid_exposure_or_header"),
    ],
)
def test_duration_diagnostic_is_not_a_recovery_decision(shots, rate, duration, inferred, status):
    evidence = duration_evidence(shots, rate, duration, 1.0)
    assert evidence["duration_assessment"] == status
    if inferred is None:
        assert evidence["inferred_duration_s"] is None
    else:
        assert evidence["inferred_duration_s"] == pytest.approx(inferred)
    if inferred is not None:
        assert evidence["header_minus_inferred_s"] == pytest.approx(duration - inferred)


def test_wide_jitter_does_not_imply_whole_second_rounding():
    assert duration_evidence(20, 20, 3, 3)["duration_assessment"] == "within_configured_jitter_only"


def test_log_occurrences_preserve_reruns_incomplete_details_and_combined_reasons(tmp_path):
    session = "spu_20240101-0000Z_20240101-0001Z"
    def line(sid, stage, message):
        return f"2026-11-03T15:40:23-03:00 DEBUG L0  {sid}  {stage}  {message}\n"
    detail = (
        "QA rejected Licel: path=/raw/a file | kind=measurements | "
        "reasons=shot_count_outlier,invalid_or_inconsistent_duration | "
        "nshots=601 | header_duration_s=60 | laser_freq_hz=20"
    )
    log = tmp_path / "historical.log"
    log.write_text(
        line("-", "start", "LIBIDS Level 0")
        + line(session, "qa", "1/3 accepted | 2 rejected")
        + line(session, "qa", detail)
        + line("-", "start", "LIBIDS Level 0")
        + line(session, "qa", "0/1 accepted | 1 rejected")
        + line(session, "qa", detail)
        + line(session, "qa", "1/1 accepted | 0 rejected"), encoding="utf-8",
    )
    events, rejects = parse_qa_log(log, 1)
    assert len(events) == 3 and len(rejects) == 2
    assert [e["accepted"] for e in events] == [1, 0, 1]
    assert [e["details_complete"] for e in events] == [False, True, True]
    assert [e["run_start_line"] for e in events] == [1, 4, 4]
    assert len({e["event_id"] for e in events}) == 3
    assert events[0]["reason_counts"] == {
        "shot_count_outlier": 1, "invalid_or_inconsistent_duration": 1,
    }
    assert rejects[0]["header_minus_inferred_s"] == pytest.approx(29.95)
    log.write_text(line(session, "qa", detail), encoding="utf-8")
    events, _ = parse_qa_log(log, 1)
    assert events[0]["accepted"] is None
    assert not events[0]["details_complete"]
    assert not events[0]["totals_consistent"]


def test_mixed_regimes_remain_subject_to_shot_qa_and_dark_is_separate():
    rows = pd.DataFrame([
        {"session_id": "session", "meas_type": kind, "nshots": shots,
         "laser_freq": rate, "duration": duration, "filepath": str(i)}
        for i, (kind, shots, rate, duration) in enumerate([
            ("measurements", 10, 20, 1), ("measurements", 10, 20, 0),
            ("measurements", 601, 20, 30), ("dark_current", 601, 20, 30),
            ("measurements", 10, 10, 1),
        ])
    ])
    rows.loc[5] = {**rows.loc[3], "session_id": None, "filepath": "unassociated"}
    actual = screen_inventory(rows, resolve_level0_config(_config()).acquisition_qa)
    assert actual.qa_status.tolist() == ["accepted", "accepted", "rejected", "accepted", "rejected", "unassociated"]
    assert actual.loc[2, "qa_rejection_reasons"] == "shot_count_outlier"
    assert actual.loc[2, "duration_assessment"] == "compatible_with_timestamp_quantization"
    assert actual.loc[4, "qa_rejection_reasons"] == "laser_frequency_mismatch"


def test_audit_hashes_sources_preserves_products_and_does_not_create_cache(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    products = tmp_path / "products"
    products.mkdir()
    for name, shots, stop in (("short", 10, "00:00:01"), ("zero", 10, "00:00:00"),
                              ("factor_two", 601, "00:01:00")):
        path = _write_synthetic_licel_file(raw / name, n_shots=shots, laser_freq=20)
        path.write_bytes(path.read_bytes().replace(b"00:05:00", stop.encode()))
    (raw / "corrupt").write_bytes(b"unreadable header\n")
    (raw / "ignored.txt").write_text("preserve this too")
    session = "spu_20240101-0000Z_20240101-0001Z"
    product = products / f"{session}_L1.nc"
    product.write_bytes(b"preserved product: never opened for writing")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("synthetic config supplied by fixture")
    config = _config()
    config["_config_file"] = str(config_path)
    config["processing"]["spurious_extensions"] = [".txt"]
    monkeypatch.setattr(audit_module, "load_config", lambda _: config.copy())
    before = {p: sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*") if p.is_file()}
    output = tmp_path / "report"
    summary = audit_module.audit(config_path, [raw], [products], [], output)
    assert summary["changed_sources"] == []
    assert summary["raw_candidates"] == 4
    assert summary["inventoried_headers"] == 3
    assert summary["uninventoried_raw"] == 1
    assert not (tmp_path / ".cache").exists()
    assert config["_config_file"] == str(config_path)
    assert all(sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())
    current = json.loads((output / "current_sessions.json").read_text())
    assert current[0]["counts"] == {"rejected": 1, "accepted": 2}
    assert current[0]["product_paths_by_session_name"] == [str(product)]
    assert json.loads((output / "uninventoried_raw_paths.json").read_text()) == [str(raw / "corrupt")]
    manifest = json.loads((output / "input_manifest.json").read_text())
    assert next(row for row in manifest if row["path"] == str(product))["sha256"] == before[product]
    with pytest.raises(FileExistsError):
        audit_module.audit(config_path, [raw], [products], [], output)
    with pytest.raises(ValueError, match="outside"):
        audit_module.audit(config_path, [raw], [products], [], raw / "report")
    with pytest.raises(FileNotFoundError):
        audit_module.audit(config_path, [tmp_path / "missing"], [], [], tmp_path / "new")


def test_historical_join_requires_explicit_paths_and_matching_header_fields(tmp_path):
    current_path = str(tmp_path / "new" / "a")
    rows = pd.DataFrame([{
        "filepath": current_path, "session_id": "new-session", "meas_type": "measurements",
        "nshots": 10, "laser_freq": 20, "duration": 1,
        "qa_status": "accepted", "qa_rejection_reasons": "",
    }])
    common = {"event_id": "event", "line": 1, "session_id": "old-session",
              "meas_type": "measurements", "nshots": "10", "laser_freq": "20", "duration": "1"}
    rejects = [
        {**common, "filepath": str(tmp_path / "old" / "a")},
        {**common, "filepath": str(tmp_path / "elsewhere" / "a")},
        {**common, "filepath": str(tmp_path / "old" / "a"), "laser_freq": "10"},
        {**common, "filepath": str(tmp_path / "old" / "corrupt")},
    ]
    compared = audit_module.compare_historical_rejections(
        rejects, rows, {current_path, str(tmp_path / "new" / "corrupt")},
        [(tmp_path / "old", tmp_path / "new")],
    )
    assert [r["comparison"] for r in compared] == [
        "candidate_for_review", "raw_unavailable", "header_fields_differ", "uninventoried_raw",
    ]
    assert compared[0]["current_session_id"] == "new-session"
    assert compared[0]["historical_session_id"] == "old-session"


def test_external_source_removal_and_addition_leave_failed_summary(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    source = _write_synthetic_licel_file(raw / "old", n_shots=6000)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("synthetic configuration")
    monkeypatch.setattr(audit_module, "load_config", lambda _: _config())
    original_inventory = audit_module.build_session_inventory

    def inventory_then_external_move(*args, **kwargs):
        result = original_inventory(*args, **kwargs)
        source.rename(raw / "new")
        return result

    monkeypatch.setattr(audit_module, "build_session_inventory", inventory_then_external_move)
    output = tmp_path / "report"
    with pytest.raises(RuntimeError, match="Sources changed"):
        audit_module.audit(config_path, [raw], [], [], output)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["scientific_acceptance"] == "pending"
    assert {row["change"] for row in summary["changed_sources"]} == {
        "unavailable_or_unstable", "no_longer_discovered", "added_after_discovery",
    }
    before = audit_module.fingerprint(raw / "new", "measurements")
    (raw / "new").write_bytes(b"changed bytes")
    assert audit_module.verify_manifest([before], {raw / "new"})[0]["change"] == "content_or_stat_changed"
