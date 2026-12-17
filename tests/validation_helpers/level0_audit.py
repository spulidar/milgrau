"""Offline, read-only L0 exposure inventory; reports are private, never products.

Run with ``python -m tests.validation_helpers.level0_audit --help``.
Log evidence is kept separate from current header QA and scientific acceptance.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

from milgrau.config import load_config
from milgrau.io.filesystem import RawFileKind, discover_raw_files
from milgrau.level0.config import resolve_level0_config
from milgrau.level0.inventory import build_session_inventory
from milgrau.level0.quality import _screen_acquisition_rows


SESSION = r"[a-z0-9]+_\d{8}-\d{4}Z_\d{8}-\d{4}Z"
LOG_LINE = re.compile(rf"^(\S+)\s+\w+\s+L0\s+({SESSION}|-)\s+(\w+)\s+(.*)$")
TOTALS = re.compile(r"(\d+)/(\d+) accepted \| (\d+) rejected")
REJECTION = re.compile(
    r"QA rejected Licel: path=(.*?) \| kind=(.*?) \| reasons=(.*?)"
    r" \| nshots=(\S+) \| header_duration_s=(\S+) \| laser_freq_hz=(\S+)$"
)


def duration_evidence(shots, rate, duration, jitter: float) -> dict:
    """Arithmetic diagnostic only; a matching duration does not accept a file."""
    shots, rate, duration = (pd.to_numeric(v, errors="coerce") for v in (shots, rate, duration))
    valid_exposure = all(math.isfinite(v) and v > 0 for v in (shots, rate))
    inferred = float(shots / rate) if valid_exposure else None
    delta = float(duration - inferred) if inferred is not None and math.isfinite(duration) else None
    if delta is None or duration < 0:
        status = "invalid_exposure_or_header"
    elif delta == 0:
        status = "exact"
    elif abs(delta) > jitter:
        status = "discrepancy_exceeds_jitter"
    elif abs(delta) > 1.0:
        status = "within_configured_jitter_only"
    elif duration == 0:
        status = "zero_header_within_jitter"
    else:
        status = "compatible_with_timestamp_quantization"
    return {
        "inferred_duration_s": inferred,
        "header_minus_inferred_s": delta,
        "duration_assessment": status,
    }


def parse_qa_log(path: Path, jitter: float) -> tuple[list[dict], list[dict]]:
    """Keep each QA occurrence, including reruns and incomplete log fragments."""
    events, rejects = [], []
    active = {}
    run_line = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            match = LOG_LINE.match(line.rstrip())
            if not match:
                continue
            timestamp, session, stage, message = match.groups()
            if stage == "start" and message == "LIBIDS Level 0":
                run_line = line_number
                active = {}
            if stage != "qa" or session == "-":
                continue
            totals = TOTALS.fullmatch(message)
            rejection = REJECTION.fullmatch(message)
            if not totals and not rejection:
                continue
            if totals or session not in active:
                event = {
                    "event_id": f"{path.resolve()}:{line_number}",
                    "log_path": str(path.resolve()), "run_start_line": run_line,
                    "line": line_number, "timestamp": timestamp, "session_id": session,
                    "accepted": None, "total": None, "rejected": None,
                    "detail_count": 0, "reason_counts": Counter(),
                    "duration_counts": Counter(),
                }
                events.append(event)
                active[session] = event
            event = active[session]
            if totals:
                event.update(zip(("accepted", "total", "rejected"), map(int, totals.groups())))
            if rejection:
                raw_path, kind, reasons, shots, duration, rate = rejection.groups()
                detail = {
                    "event_id": event["event_id"], "line": line_number,
                    "session_id": session, "filepath": raw_path, "meas_type": kind,
                    "historical_rejection_reasons": reasons, "nshots": shots,
                    "duration": duration, "laser_freq": rate,
                    **duration_evidence(shots, rate, duration, jitter),
                }
                rejects.append(detail)
                event["detail_count"] += 1
                event["reason_counts"].update(reasons.split(","))
                event["duration_counts"].update([detail["duration_assessment"]])
    for event in events:
        event["details_complete"] = event["detail_count"] == event["rejected"]
        event["totals_consistent"] = (
            event["total"] is not None
            and event["accepted"] + event["rejected"] == event["total"]
        )
    return events, rejects


def fingerprint(path: Path, kind: str) -> dict:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Input changed while hashing: {path}")
    return {
        "path": str(path.resolve()), "kind": kind, "size_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns, "sha256": digest.hexdigest(),
    }


def verify_manifest(manifest: list[dict], current_paths: set[Path]) -> list[dict]:
    """Preserve a failure report even if external activity removes an input."""
    changes = []
    original_paths = {Path(row["path"]) for row in manifest}
    for row in manifest:
        try:
            actual = fingerprint(Path(row["path"]), row["kind"])
        except (OSError, RuntimeError) as exc:
            changes.append({"path": row["path"], "change": "unavailable_or_unstable",
                            "error": str(exc)})
        else:
            if actual != row:
                changes.append({"path": row["path"], "change": "content_or_stat_changed",
                                "before": row, "after": actual})
    changes.extend({"path": str(path), "change": "added_after_discovery"}
                   for path in sorted(current_paths - original_paths))
    changes.extend({"path": str(path), "change": "no_longer_discovered"}
                   for path in sorted(original_paths - current_paths))
    return changes


def discover_inputs(config_path, config, settings, raw_roots, product_roots, logs):
    inputs = {config_path.resolve(): "configuration"}
    for key in ("_station_config_path", "_scc_config_path"):
        if key in config:
            inputs[Path(config[key]).resolve()] = "configuration"
    candidates = {}
    for root in raw_roots:
        for candidate in discover_raw_files(root, **asdict(settings.discovery)):
            candidates[candidate.path.resolve()] = candidate.kind
    inputs.update({path: kind.value for path, kind in candidates.items()})
    for root in product_roots:
        inputs.update({path.resolve(): "product" for path in root.rglob("*.nc")})
    inputs.update({path.resolve(): "historical_log" for path in logs})
    return inputs, candidates


def screen_inventory(inventory: pd.DataFrame, qa) -> pd.DataFrame:
    """Reuse productive session/class QA without rewriting its selection policy."""
    if inventory.empty:
        return inventory.copy()
    rows = inventory.copy().reset_index(drop=True)
    rows["qa_status"] = "unassociated"
    rows["qa_rejection_reasons"] = ""
    for (_, _), group in rows.dropna(subset=["session_id"]).groupby(["session_id", "meas_type"]):
        good, bad, _, _ = _screen_acquisition_rows(
            group, tolerance_fraction=qa.laser_shot_tolerance_fraction,
            min_shot_tolerance=qa.laser_shot_min_tolerance,
            header_time_jitter_s=qa.licel_header_time_jitter_s,
        )
        rows.loc[good.index, "qa_status"] = "accepted"
        rows.loc[bad.index, "qa_status"] = "rejected"
        if not bad.empty:
            rows.loc[bad.index, "qa_rejection_reasons"] = bad["qa_rejection_reasons"]
    diagnostics = pd.DataFrame([
        duration_evidence(r.nshots, r.laser_freq, r.duration, qa.licel_header_time_jitter_s)
        for r in rows.itertuples()
    ])
    return pd.concat([rows, diagnostics], axis=1)


def compare_historical_rejections(rejects: list[dict], rows: pd.DataFrame,
                                  raw_paths: set[str], prefix_maps: Sequence[tuple[Path, Path]]) -> list[dict]:
    """Join only explicit paths; matching header fields is not a historical hash."""
    current = {} if rows.empty else rows.set_index("filepath").to_dict(orient="index")
    comparisons = []
    mappings = sorted(prefix_maps, key=lambda pair: len(pair[0].parts), reverse=True)
    for rejected in rejects:
        path = Path(rejected["filepath"])
        mapped = path
        for old, new in mappings:
            if path.is_relative_to(old):
                mapped = new / path.relative_to(old)
                break
        key = str(mapped.resolve())
        evidence = {"event_id": rejected["event_id"], "line": rejected["line"],
                    "historical_session_id": rejected["session_id"],
                    "historical_filepath": str(path), "mapped_filepath": key}
        if key not in current:
            evidence["comparison"] = "uninventoried_raw" if key in raw_paths else "raw_unavailable"
        else:
            row = current[key]
            same_fields = all(
                pd.to_numeric(rejected[field], errors="coerce") == row[field]
                for field in ("nshots", "duration", "laser_freq")
            ) and rejected["meas_type"] == row["meas_type"]
            evidence.update({
                "current_session_id": None if pd.isna(row["session_id"]) else row["session_id"],
                "current_qa_status": row["qa_status"],
                "current_rejection_reasons": row["qa_rejection_reasons"],
                "header_fields_match_log": bool(same_fields),
                "comparison": (
                    "header_fields_differ" if not same_fields
                    else "candidate_for_review" if row["qa_status"] == "accepted"
                    else row["qa_status"]
                ),
            })
        comparisons.append(evidence)
    return comparisons


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit(config_path: Path, raw_roots: list[Path], product_roots: list[Path],
          logs: list[Path], output: Path, *, prefix_maps: Sequence[tuple[Path, Path]] = ()) -> dict:
    """Hash sources first, replay headers without a cache, and report separately."""
    config = load_config(config_path)
    settings = resolve_level0_config(config)
    # The inventory uses _config_file solely to select its writable header cache.
    # Remove it from this private copy: neither existing cache nor log is touched.
    config.pop("_config_file", None)
    for root in raw_roots + product_roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        if output.resolve().is_relative_to(root.resolve()):
            raise ValueError("Report directory must be outside raw and product roots")
    if output.exists():
        raise FileExistsError(f"Preserve the previous report; choose a new output: {output}")
    inputs, candidates = discover_inputs(config_path, config, settings, raw_roots, product_roots, logs)
    logger = logging.getLogger("level0.audit")
    logger.info("hashing %d source/configuration/product/log files", len(inputs))
    manifest = [fingerprint(path, kind) for path, kind in sorted(inputs.items())]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "input_manifest.json", manifest)
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "python": sys.version,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree": subprocess.check_output(["git", "status", "--short"], text=True),
        "method_sources": [fingerprint(p, "method") for p in (
            Path(__file__), Path("milgrau/level0/quality.py"),
            Path("milgrau/level0/inventory.py"), Path("milgrau/io/licel.py"),
        )],
        "level0_settings": asdict(settings),
        "raw_roots": [str(p.resolve()) for p in raw_roots],
        "product_roots": [str(p.resolve()) for p in product_roots],
        "historical_raw_prefix_maps": [[str(old), str(new)] for old, new in prefix_maps],
        "scientific_acceptance": "pending",
        "limitations": [
            "Header QA only; binary payload integrity and signal/time lineage are not validated.",
            "Log frequencies/settings/revisions are historical evidence, not verified raw metadata.",
            "Duration compatibility alone does not establish recovery eligibility.",
            "Product links use exact session IDs in filenames; changed partitions require lineage review.",
        ],
    }
    write_json(output / "provenance.json", provenance)
    events, rejects = [], []
    for path in logs:
        log_events, log_rejects = parse_qa_log(path, settings.acquisition_qa.licel_header_time_jitter_s)
        events.extend(log_events)
        rejects.extend(log_rejects)
    products = [row for row in manifest if row["kind"] == "product"]
    for event in events:
        event["product_paths_by_session_name"] = [
            p["path"] for p in products if Path(p["path"]).name.startswith(event["session_id"] + "_")
        ]
    write_json(output / "historical_events.json", events)
    pd.DataFrame(rejects).to_csv(output / "historical_rejections.csv", index=False)
    source_paths = [str(p) for p, kind in candidates.items() if kind is not RawFileKind.SPURIOUS]
    inventory = build_session_inventory("", config, logger, source_paths=sorted(source_paths))
    rows = screen_inventory(inventory, settings.acquisition_qa)
    rows.to_csv(output / "current_headers.csv", index=False)
    inventoried = set(inventory["filepath"]) if not inventory.empty else set()
    missing = sorted(set(source_paths) - inventoried)
    write_json(output / "uninventoried_raw_paths.json", missing)
    summaries = []
    if not rows.empty:
        for (session, kind), group in rows.groupby(["session_id", "meas_type"], dropna=False):
            reasons = Counter(reason for value in group.qa_rejection_reasons for reason in value.split(",") if reason)
            summaries.append({
                "session_id": None if pd.isna(session) else session, "meas_type": kind,
                "counts": dict(Counter(group.qa_status)), "reason_counts": dict(reasons),
                "duration_counts": dict(Counter(group.duration_assessment)),
                "product_paths_by_session_name": [
                    p["path"] for p in products
                    if not pd.isna(session) and Path(p["path"]).name.startswith(session + "_")
                ],
            })
    write_json(output / "current_sessions.json", summaries)
    comparisons = compare_historical_rejections(rejects, rows, set(source_paths), prefix_maps)
    pd.DataFrame(comparisons).to_csv(output / "historical_vs_current.csv", index=False)
    by_event = {}
    for comparison in comparisons:
        by_event.setdefault(comparison["event_id"], Counter()).update([comparison["comparison"]])
    recovery = [{
        "event_id": event["event_id"], "session_id": event["session_id"],
        "historical_accepted": event["accepted"], "historical_rejected": event["rejected"],
        "comparison_counts": dict(by_event.get(event["event_id"], {})),
        "product_paths_by_session_name": event["product_paths_by_session_name"],
        "scientific_acceptance": "pending",
    } for event in events if event["detail_count"] or event["rejected"]]
    write_json(output / "recovery_review.json", recovery)
    logger.info("verifying source hashes after read-only audit")
    current_inputs, _ = discover_inputs(config_path, config, settings, raw_roots, product_roots, logs)
    changed = verify_manifest(manifest, set(current_inputs))
    result = {
        "input_files": len(manifest), "raw_candidates": len(source_paths),
        "inventoried_headers": len(rows), "uninventoried_raw": len(missing),
        "historical_qa_events": len(events), "historical_rejection_details": len(rejects),
        "products": len(products), "changed_sources": changed,
        "scientific_acceptance": "pending",
    }
    write_json(output / "summary.json", result)
    if changed:
        raise RuntimeError("Sources changed during the audit; inspect summary.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--raw-root", type=Path, action="append", required=True)
    parser.add_argument("--product-root", type=Path, action="append", default=[])
    parser.add_argument("--log", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-raw-map", metavar="OLD=NEW", action="append", default=[],
                        help="Explicit path-prefix relocation for log/raw comparison; no basename matching")
    args = parser.parse_args()
    prefix_maps = []
    for value in args.historical_raw_map:
        if "=" not in value or not all(value.split("=", 1)):
            parser.error("--historical-raw-map requires OLD=NEW")
        old, new = (Path(p).resolve() for p in value.split("=", 1))
        if old in [source for source, _ in prefix_maps]:
            parser.error("Duplicate historical source prefix")
        prefix_maps.append((old, new))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = audit(args.config, args.raw_root, args.product_root, args.log, args.output,
                   prefix_maps=prefix_maps)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
