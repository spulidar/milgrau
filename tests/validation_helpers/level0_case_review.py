"""Read-only payload/identity review of explicit sessions from a frozen L0 audit.

This standard-header reference decoder is deliberately separate from the
productive parser. It is not a new processing method or instrument calibration.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import io
import json
import logging
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pandas as pd

from milgrau.config import load_config
from milgrau.io.licel import parse_licel_group, parse_single_licel_file
from milgrau.level0.config import resolve_level0_config
from milgrau.level0.netcdf import _align_measurement_rows, _scc_time_axis
from milgrau.level0.quality import filter_laser_shots
from tests.validation_helpers.level0_audit import fingerprint, verify_manifest, write_json


def decode_reference(path: Path) -> dict:
    """Decode strict standard active-channel blocks with exact byte accounting."""
    raw = path.read_bytes()
    stream = io.BytesIO(raw)
    name = stream.readline().decode("ascii").strip()
    timing = stream.readline().decode("ascii").split()
    dates = [i for i, token in enumerate(timing) if token.count("/") == 2]
    if len(dates) != 2:
        raise ValueError("Reference reader requires two explicit header dates")
    start, stop = [datetime.strptime(" ".join(timing[i:i + 2]), "%d/%m/%Y %H:%M:%S") for i in dates]
    global_fields = stream.readline().decode("ascii").split()
    if len(global_fields) != 5:
        raise ValueError("Reference reader supports only five-field standard global headers")
    ls1, rate1, ls2, rate2, count = map(int, global_fields)
    channels = []
    for _ in range(count):
        fields = stream.readline().decode("ascii").split()
        if len(fields) < 16:
            raise ValueError("Reference reader requires explicit channel acquisition fields")
        if int(fields[0]) == 0:
            continue
        mode, laser, points = map(int, fields[1:4])
        wavelength = int(fields[7].split(".")[0])
        if mode not in (0, 1) or laser not in (1, 2) or points <= 0:
            raise ValueError("Unsupported active-channel mode, laser or point count")
        channel = {
            "name": f"{wavelength}.{'PC' if mode else 'AN'}", "mode": mode,
            "laser_used": laser, "points": points, "bin_width_m": float(fields[6]),
            "adc_bits": int(fields[12]), "shots": int(fields[13]),
            "discriminator": float(fields[14]), "hardware_id": fields[15],
            "effective_frequency_hz": (rate1, rate2)[laser - 1],
            "header_hv": fields[5],
        }
        if channel["shots"] <= 0 or channel["effective_frequency_hz"] <= 0:
            raise ValueError("Nonpositive channel shots or selected laser rate")
        channels.append(channel)
    if stream.readline().strip():
        raise ValueError("Missing blank header/payload boundary")
    payload = stream.read()
    expected = sum(4 * ch["points"] for ch in channels)
    if not channels or len({ch["name"] for ch in channels}) != len(channels):
        raise ValueError("Missing or duplicate active channels")
    if len(payload) == expected:
        separator_bytes = 0
    elif len(payload) == expected + 2 * len(channels):
        separator_bytes = 2
    else:
        raise ValueError(f"Unexpected payload length: {len(payload)}; expected {expected} or {expected + 2 * len(channels)}")
    offset, arrays = 0, {}
    for channel in channels:
        size = channel["points"] * 4
        integers = np.asarray(struct.unpack_from(f"<{channel['points']}i", payload, offset), dtype=np.float64)
        offset += size
        if separator_bytes:
            if payload[offset:offset + 2] != b"\r\n":
                raise ValueError("Malformed channel separator")
            offset += 2
        if channel["mode"] == 0:
            if channel["adc_bits"] <= 0 or channel["discriminator"] <= 0:
                raise ValueError("Invalid analog conversion metadata")
            integers = integers * (1000 * channel["discriminator"]) / (
                channel["shots"] * ((1 << channel["adc_bits"]) - 1)
            )
        arrays[channel["name"]] = integers
    return {"sha256": hashlib.sha256(raw).hexdigest(), "header_filename": name,
            "start": start, "stop": stop, "channels": channels, "arrays": arrays,
            "layout": "CRLF" if separator_bytes else "contiguous",
            "global_shots": [ls1, ls2], "global_rates_hz": [rate1, rate2]}


def check_file(row: dict) -> dict:
    path = Path(row["filepath"])
    record = {key: row[key] for key in ("filepath", "session_id", "meas_type", "qa_status")}
    try:
        ref = decode_reference(path)
        parsed = parse_single_licel_file(str(path))
        differences = {}
        arrays_match = set(ref["arrays"]) == set(parsed["data"])
        for name, expected in ref["arrays"].items():
            actual = parsed["data"].get(name)
            if actual is None or actual.shape != expected.shape:
                arrays_match = False
                continue
            differences[name] = float(np.max(np.abs(expected - actual)))
            arrays_match &= bool(np.allclose(expected, actual, rtol=1e-13, atol=1e-12))
        header_matches = (
            pd.Timestamp(ref["start"]).tz_localize("UTC") == pd.Timestamp(row["start_time_utc"])
            and pd.Timestamp(ref["stop"]).tz_localize("UTC") == pd.Timestamp(row["stop_time"])
        )
        shots_match = all(parsed["shots_by_channel"][ch["name"]] == ch["shots"] for ch in ref["channels"])
        rate_matches = all(parsed["laser_freq"] == ch["effective_frequency_hz"] for ch in ref["channels"])
        record.update({
            "status": "matched" if arrays_match and header_matches and shots_match and rate_matches else "mismatch",
            "sha256": ref["sha256"], "layout": ref["layout"],
            "header_filename_matches": ref["header_filename"] == path.name,
            "literal_times_match_inventory": bool(header_matches),
            "shots_match": bool(shots_match), "selected_laser_rate_matches": bool(rate_matches),
            "max_absolute_signal_difference": differences,
            "channels": ref["channels"], "global_shots": ref["global_shots"],
            "global_rates_hz": ref["global_rates_hz"],
        })
    except (OSError, ValueError, UnicodeError, struct.error) as exc:
        record.update(status="decode_error", error=str(exc))
    return record


def check_group_identity(rows: pd.DataFrame, *, batch_size: int = 32) -> dict:
    """Anchor every bounded batch to the first valid file, preserving group QA."""
    logger = logging.getLogger("case.identity")
    paths = rows.filepath.tolist()
    anchor = None
    accepted, rejected, mismatches = [], [], []
    for first in range(0, len(paths), batch_size):
        prefix = [] if anchor is None else [anchor]
        batch_paths = prefix + paths[first:first + batch_size]
        group = parse_licel_group(batch_paths, logger)
        rejected.extend(group["rejected_files"])
        if not group["accepted_files"]:
            continue
        anchor = group["accepted_files"][0] if anchor is None else anchor
        # Use the real writer's filepath alignment, even for a reversed table.
        metadata = rows.set_index("filepath").loc[batch_paths].reset_index()
        metadata["meas_type"] = "measurements"
        aligned, _ = _align_measurement_rows(metadata.iloc[::-1], group,
                                             len(group["accepted_files"]), "audit")
        for i, path in enumerate(group["accepted_files"]):
            if prefix and i == 0:
                continue
            accepted.append(path)
            try:
                ref = decode_reference(Path(path))
            except (OSError, ValueError, UnicodeError, struct.error):
                mismatches.append(path)
                continue
            identity_ok = (
                aligned.iloc[i].filepath == path
                and pd.Timestamp(aligned.iloc[i].start_time_utc) == pd.Timestamp(ref["start"]).tz_localize("UTC")
                and pd.Timestamp(aligned.iloc[i].stop_time) == pd.Timestamp(ref["stop"]).tz_localize("UTC")
                and group["accepted_file_manifest"][i]["sha256"] == ref["sha256"]
            )
            channel_shots = {ch["name"]: ch["shots"] for ch in ref["channels"]}
            for channel_index, name in enumerate(group["channels"]):
                identity_ok &= group["laser_shots"][i, channel_index] == channel_shots[name]
                identity_ok &= np.allclose(group["tensors"][name][i], ref["arrays"][name], rtol=1e-13, atol=1e-12)
            if not identity_ok:
                mismatches.append(path)
    return {"parsed_paths": accepted, "parse_rejections": rejected, "identity_mismatches": mismatches}


def time_diagnostics(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"profiles": 0}
    reference = pd.to_datetime(rows.start_time_utc, utc=True).min()
    starts, stops, attrs = _scc_time_axis(
        rows, reference, {"_resolved_station": {"scc_available": True}},
        logging.getLogger("case.time"), label="Measurement",
    )
    original_start = pd.to_datetime(rows.start_time_utc, utc=True)
    original_stop = pd.to_datetime(rows.stop_time, utc=True)
    return {
        "profiles": len(rows), "scc_nonpositive_duration_profiles": int(np.sum(stops <= starts)),
        "scc_normalization_attributes": {k: v.item() if isinstance(v, np.generic) else v for k, v in attrs.items()},
        "duplicate_start_timestamps": int(original_start.duplicated().sum()),
        "header_overlaps": int((original_start.iloc[1:].reset_index(drop=True) < original_stop.iloc[:-1].reset_index(drop=True)).sum()),
        "span_start_assuming_utc": original_start.min().isoformat(),
        "span_stop_assuming_utc": original_stop.max().isoformat(),
        "absolute_timezone_validated": False,
    }


def review(audit_dir: Path, session_ids: list[str], config_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    inventory_path = audit_dir / "current_headers.csv"
    manifest_path = audit_dir / "input_manifest.json"
    inventory = pd.read_csv(inventory_path)
    manifest = json.loads(manifest_path.read_text())
    for item in manifest:
        if item["kind"] in ("measurements", "dark_current", "product") and output.resolve().is_relative_to(Path(item["path"]).parent):
            raise ValueError("Report must be outside source directories")
    selected = inventory[inventory.session_id.isin(session_ids)].copy()
    if set(selected.session_id) != set(session_ids):
        raise ValueError("A requested session is absent from the frozen inventory")
    selected_paths = set(selected.filepath)
    # Preserve hashes of all previously inventoried products, not only name matches.
    sources = [item for item in manifest if item["path"] in selected_paths or item["kind"] in ("configuration", "product")]
    configuration = next(item for item in sources if item["path"] == str(config_path.resolve()))
    if fingerprint(config_path, "configuration")["sha256"] != configuration["sha256"]:
        raise ValueError("Configuration differs from frozen audit")
    before = [fingerprint(Path(item["path"]), item["kind"]) for item in sources]
    if any(old["sha256"] != new["sha256"] for old, new in zip(sources, before, strict=True)):
        raise ValueError("Source bytes differ from frozen audit; preserve and reinventory first")
    output.mkdir(parents=True)
    write_json(output / "source_manifest.json", before)
    config = load_config(config_path)
    qa = resolve_level0_config(config).acquisition_qa
    write_json(output / "provenance.json", {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "command": sys.argv, "python": sys.version,
        "reference_tolerance": {"rtol": 1e-13, "atol": 1e-12},
        "inputs": [fingerprint(inventory_path, "inventory"), fingerprint(manifest_path, "manifest")],
        "methods": [fingerprint(Path(p), "method") for p in (
            __file__, "milgrau/io/licel.py", "milgrau/level0/netcdf.py", "milgrau/level0/quality.py",
        )],
    })
    checks = []
    for i, row in enumerate(selected.to_dict("records"), 1):
        checks.append(check_file(row))
        if i % 500 == 0:
            logging.info("payload review %d/%d", i, len(selected))
    write_json(output / "file_checks.json", checks)
    sessions = []
    for sid in session_ids:
        rows = selected[selected.session_id == sid].copy()
        accepted = filter_laser_shots(
            rows, logging.getLogger("case.qa"), tolerance_fraction=qa.laser_shot_tolerance_fraction,
            min_shot_tolerance=qa.laser_shot_min_tolerance,
            header_time_jitter_s=qa.licel_header_time_jitter_s,
        )
        if set(accepted.filepath) != set(rows.loc[rows.qa_status == "accepted", "filepath"]):
            raise ValueError("QA differs from frozen inventory")
        grouped = {}
        for kind in ("measurements", "dark_current"):
            # Rejected dark files are inspected diagnostically, never reincluded in QA.
            subset = rows[rows.meas_type == kind] if kind == "dark_current" else accepted[accepted.meas_type == kind]
            subset = subset.sort_values(["start_time_utc", "stop_time", "filepath"])
            grouped[kind] = check_group_identity(subset)
        sessions.append({
            "session_id": sid, "files_reviewed": len(rows),
            "file_check_counts": dict(Counter(x["status"] for x in checks if x["session_id"] == sid)),
            "group_identity": grouped,
            "time_diagnostics": time_diagnostics(accepted[accepted.meas_type == "measurements"].sort_values(["start_time_utc", "stop_time", "filepath"])),
            "scientific_acceptance": "pending",
        })
        logging.info("reviewed %s", sid)
    write_json(output / "sessions.json", sessions)
    changed = verify_manifest(before, {Path(item["path"]) for item in before})
    summary = {"sessions": len(sessions), "files_reviewed": len(checks),
               "file_check_counts": dict(Counter(x["status"] for x in checks)),
               "products_preserved": sum(item["kind"] == "product" for item in sources),
               "changed_sources": changed, "scientific_acceptance": "pending"}
    write_json(output / "summary.json", summary)
    if changed:
        raise RuntimeError("Sources changed during review")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--session", action="append", required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(review(args.audit, args.session, args.config, args.output), indent=2))


if __name__ == "__main__":
    main()
