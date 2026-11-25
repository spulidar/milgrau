"""Radiosonde retrieval, deterministic temporal selection, and caching utilities."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from importlib.metadata import PackageNotFoundError, version as package_version
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd
import requests
from siphon.simplewebservice.wyoming import WyomingUpperAir
from tenacity import retry, stop_after_attempt, wait_exponential

from milgrau.io.igra_archive import load_igra2_cached_sounding
from milgrau.io.paths import resolve_project_path
from milgrau.provenance import file_sha256

_TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_WYOMING_STATUS_PATTERN = re.compile(r"\bServer Error\s*\(\s*(\d{3})\s*:\s*([^)]+)\)", re.IGNORECASE)


def _wyoming_http_status(exc: BaseException) -> int | None:
    """Extract an HTTP status code from a Siphon/requests exception chain."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
        match = _WYOMING_STATUS_PATTERN.search(str(current))
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                pass
        current = current.__cause__ or current.__context__
    return None


def _is_transient_wyoming_error(exc: BaseException) -> bool:
    """Return True only for retryable server/transport failures (never HTTP 404)."""
    status = _wyoming_http_status(exc)
    if status is not None:
        return status in _TRANSIENT_HTTP_STATUS_CODES
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
            return True
        current = current.__cause__ or current.__context__
    return False


def _wyoming_error_summary(exc: BaseException) -> str:
    """Return a concise non-empty diagnostic even when Siphon raises bare ValueError()."""
    direct = " ".join(str(exc).split()).strip()
    if direct:
        return direct
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        cause_text = str(cause)
        match = _WYOMING_STATUS_PATTERN.search(cause_text)
        if match:
            code = match.group(1).strip()
            detail = " ".join(match.group(2).split()).strip()
            return f"HTTP {code}: {detail}"
        status = _wyoming_http_status(cause)
        flat_cause = " ".join(cause_text.split()).strip()
        if status is not None and flat_cause:
            return f"HTTP {status}: {flat_cause}"
        if flat_cause:
            return f"{type(cause).__name__}: {flat_cause}"
        return type(cause).__name__
    return type(exc).__name__


def _request_wyoming_with_retry(
    candidate: datetime,
    station_id: str,
    logger: logging.Logger,
    *,
    max_attempts: int = 3,
    base_delay_s: float = 2.0,
) -> pd.DataFrame:
    """Request one Wyoming sounding, retrying only transient server/network errors."""
    _require_current_siphon()
    for attempt in range(1, max_attempts + 1):
        try:
            return WyomingUpperAir.request_data(candidate, station_id)
        except Exception as exc:
            if attempt >= max_attempts or not _is_transient_wyoming_error(exc):
                raise
            delay = base_delay_s * (2 ** (attempt - 1))
            logger.debug(
                "Wyoming transient failure at %s (attempt %d/%d) | %s | retrying in %.1f s",
                candidate.isoformat(),
                attempt,
                max_attempts,
                _wyoming_error_summary(exc),
                delay,
            )
            time.sleep(delay)
    raise RuntimeError("Wyoming retry loop exhausted unexpectedly.")


def _require_current_siphon() -> str:
    """Require the Wyoming client generation compatible with the current server."""
    try:
        resolved = package_version("siphon")
    except PackageNotFoundError as exc:
        raise RuntimeError("Siphon is not installed; install MILGRAU runtime dependencies.") from exc

    try:
        major, minor = (int(part) for part in resolved.split(".")[:2])
    except (TypeError, ValueError):
        return resolved
    if (major, minor) < (0, 11):
        raise RuntimeError(
            f"Siphon {resolved} is incompatible with the current University of Wyoming "
            "upper-air server; upgrade to siphon>=0.11.0."
        )
    return resolved


def _metadata_file_for(cache_file: Path) -> Path:
    return cache_file.with_suffix(".json")


def _read_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return {}


def _attach_metadata(df: pd.DataFrame, metadata: Mapping[str, Any]) -> pd.DataFrame:
    result = df.copy()
    result.attrs.update(dict(metadata))
    return result


def _as_utc_datetime(value: datetime | pd.Timestamp) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def select_radiosonde_target_datetime(
    measurement_dt_utc: datetime | pd.Timestamp,
    *,
    synoptic_hours_utc: Sequence[int],
    selection: str,
    max_time_delta_hours: float,
) -> datetime | None:
    """Resolve the sounding datetime from an explicit temporal-selection policy."""
    measurement_dt = _as_utc_datetime(measurement_dt_utc)
    if str(selection).strip().lower() != "nearest":
        raise ValueError("Radiosonde selection currently supports only 'nearest'.")

    hours: list[int] = []
    for raw_hour in synoptic_hours_utc:
        if isinstance(raw_hour, bool) or not isinstance(raw_hour, int):
            raise ValueError("Radiosonde synoptic hours must be integers between 0 and 23.")
        hour = int(raw_hour)
        if hour < 0 or hour > 23 or hour in hours:
            raise ValueError("Radiosonde synoptic hours must be unique integers between 0 and 23.")
        hours.append(hour)
    if not hours:
        raise ValueError("At least one radiosonde synoptic hour must be configured.")

    max_delta = float(max_time_delta_hours)
    if not math.isfinite(max_delta) or max_delta <= 0.0:
        raise ValueError("Radiosonde max_time_delta_hours must be positive and finite.")

    base_day = measurement_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    candidates = [
        base_day + timedelta(days=day_offset, hours=hour)
        for day_offset in (-1, 0, 1)
        for hour in sorted(hours)
    ]
    target_dt = min(
        candidates,
        key=lambda candidate: (abs((candidate - measurement_dt).total_seconds()), candidate),
    )
    delta_hours = abs((target_dt - measurement_dt).total_seconds()) / 3600.0
    return target_dt if delta_hours <= max_delta else None


def _synoptic_candidates_within_window(
    measurement_dt: datetime,
    *,
    synoptic_hours_utc: Sequence[int],
    selection: str,
    max_time_delta_hours: float,
) -> list[datetime]:
    """Closest nominal UTC slots to inspect for *actual* cached observations."""
    if str(selection).strip().lower() != "nearest":
        raise ValueError("Radiosonde selection currently supports only 'nearest'.")
    hours = list(synoptic_hours_utc)
    if not hours or any(
        isinstance(h, bool) or not isinstance(h, int) or h < 0 or h > 23
        for h in hours
    ) or len(set(hours)) != len(hours):
        raise ValueError("Radiosonde synoptic hours must be unique integers between 0 and 23.")
    max_delta = float(max_time_delta_hours)
    if not math.isfinite(max_delta) or max_delta <= 0.0:
        raise ValueError("Radiosonde max_time_delta_hours must be positive and finite.")
    day = measurement_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    day_span = math.ceil(max_delta / 24.0) + 1
    candidates = [
        day + timedelta(days=offset, hours=hour)
        for offset in range(-day_span, day_span + 1)
        for hour in hours
    ]
    candidates = [
        stamp for stamp in candidates
        if abs((stamp - measurement_dt).total_seconds()) <= max_delta * 3600
    ]
    return sorted(
        candidates,
        key=lambda stamp: (abs((stamp - measurement_dt).total_seconds()), stamp),
    )


def _cached_sounding(
    cache_root: Path,
    target_dt: datetime,
    measurement_dt: datetime,
    station_id: str,
    logger: logging.Logger,
    base_metadata: Mapping[str, Any],
    *, allow_igra: bool = True,
) -> pd.DataFrame | None:
    """Try validated local CSV, then IGRA2 for one nominal UTC launch."""
    cache_path = cache_root / target_dt.strftime("%Y") / target_dt.strftime("%m")
    cache_filename = f"radiosonde_{station_id}_{target_dt.strftime('%Y%m%d_%H')}Z.csv"
    cache_file = cache_path / cache_filename
    metadata_file = _metadata_file_for(cache_file)
    metadata = {
        **base_metadata,
        "measurement_datetime_utc": measurement_dt.isoformat(),
        "target_datetime_utc": target_dt.isoformat(),
        "time_delta_hours": abs((target_dt - measurement_dt).total_seconds()) / 3600.0,
        "csv_file": cache_file.name,
    }

    # Keep a later Wyoming fetch separate from a previously cached IGRA2
    # observation. They must not overwrite one another or lose sidecars.
    candidates = [cache_file]
    if not allow_igra:
        candidates.insert(0, cache_file.with_name(cache_file.stem + "_wyoming.csv"))
    for candidate_file in candidates:
        if not candidate_file.exists():
            continue
        try:
            cached = pd.read_csv(candidate_file)
            if not {"height", "temperature", "pressure"}.issubset(cached.columns):
                raise ValueError("Required radiosonde columns missing.")
            values = cached.dropna(subset=["height", "temperature", "pressure"])
            if len(values) < 2:
                raise ValueError("Insufficient valid radiosonde levels.")
            sidecar = _read_metadata(_metadata_file_for(candidate_file))
            is_wyoming = (
                sidecar.get("source_type") == "radiosonde"
                and str(sidecar.get("station_id")) == str(station_id)
                and not sidecar.get("historical_archive")
                and "wyoming" in str(sidecar.get("source", "")).lower()
            )
            if allow_igra or is_wyoming:
                logger.debug("radiosonde hourly CSV cache hit: %s", candidate_file.name)
                source_keys = {
                    key: sidecar[key] for key in (
                        "source", "historical_archive", "historical_station_id",
                        "source_type", "download_datetime_utc",
                    ) if key in sidecar
                }
                return _attach_metadata(
                    cached,
                    {
                        **metadata,
                        "csv_file": candidate_file.name,
                        "source_file_sha256": file_sha256(candidate_file),
                        **source_keys,
                    },
                )
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
            logger.warning("radiosonde CSV cache unusable | %s | %s", candidate_file.name, exc)

    if not allow_igra:
        return None
    historical = load_igra2_cached_sounding(cache_root, station_id, target_dt, logger)
    if historical is None:
        return None
    metadata = {**metadata, **dict(historical.attrs)}
    metadata["measurement_datetime_utc"] = measurement_dt.isoformat()
    metadata["time_delta_hours"] = abs((target_dt - measurement_dt).total_seconds()) / 3600.0
    cache_path.mkdir(parents=True, exist_ok=True)
    historical.to_csv(cache_file, index=False)
    metadata["source_file_sha256"] = file_sha256(cache_file)
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.debug("IGRA2 historical radiosonde saved as hourly CSV: %s", cache_filename)
    return _attach_metadata(historical, metadata)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def fetch_wyoming_radiosonde(
    measurement_dt_utc: datetime | pd.Timestamp,
    station_id: str,
    logger: logging.Logger,
    *,
    cache_dir: str | Path,
    synoptic_hours_utc: Sequence[int],
    selection: str,
    max_time_delta_hours: float,
    prefer_wyoming: bool = False,
    missed_targets: set[datetime] | None = None,
) -> Optional[pd.DataFrame]:
    """Get an observed sounding, optionally preferring Wyoming over IGRA2.

    Historical IGRA2 data remains an external operator-supplied cache file;
    it is never downloaded or bundled automatically by MILGRAU.
    """
    measurement_dt = _as_utc_datetime(measurement_dt_utc)
    station_id = str(station_id).strip()
    if not station_id:
        raise ValueError("A non-empty radiosonde station_id is required.")

    candidates = _synoptic_candidates_within_window(
        measurement_dt,
        synoptic_hours_utc=synoptic_hours_utc,
        selection=selection,
        max_time_delta_hours=max_time_delta_hours,
    )
    if not candidates:
        logger.warning("no configured synoptic sounding within %.2f h", float(max_time_delta_hours))
        return None
    cache_root = resolve_project_path(cache_dir)
    default_metadata = {
        "station_id": station_id,
        "measurement_datetime_utc": measurement_dt.isoformat(),
        "temporal_selection": str(selection).strip().lower(),
        "synoptic_hours_utc": ",".join(str(int(hour)) for hour in synoptic_hours_utc),
        "max_time_delta_hours": float(max_time_delta_hours),
        "source": "University of Wyoming Upper Air via Siphon",
        "source_type": "radiosonde",
    }

    if prefer_wyoming:
        # Prefer a previously validated Wyoming CSV, never a cached IGRA2
        # sidecar disguised as a Wyoming response.
        for candidate in candidates:
            local = _cached_sounding(
                cache_root, candidate, measurement_dt, station_id, logger,
                default_metadata, allow_igra=False,
            )
            if local is not None:
                return local
        # Try each nominal launch within the policy window before resorting
        # to historical IGRA2. Failed network attempts do not trigger retries
        # of the entire source chain.
        for candidate in candidates:
            if missed_targets is not None and candidate in missed_targets:
                continue
            try:
                received = _request_wyoming_with_retry(candidate, station_id, logger)
                usable = received.drop_duplicates(subset=["height"], keep="first").sort_values("height")
                if (not {"height", "temperature", "pressure"}.issubset(usable.columns)
                    or len(usable.dropna(subset=["height", "temperature", "pressure"])) < 2):
                    raise ValueError("Wyoming sounding has insufficient valid vertical levels.")
            except Exception as exc:
                if missed_targets is not None:
                    missed_targets.add(candidate)
                logger.warning(
                    "Wyoming unavailable at %s | %s",
                    candidate.isoformat(),
                    _wyoming_error_summary(exc),
                )
                continue
            root = cache_root / candidate.strftime("%Y") / candidate.strftime("%m")
            root.mkdir(parents=True, exist_ok=True)
            name = f"radiosonde_{station_id}_{candidate.strftime('%Y%m%d_%H')}Z.csv"
            output = root / name
            if output.exists():
                # Preserve any prior CSV/sidecar, including legacy files that
                # lack a readable source marker.
                output = output.with_name(output.stem + "_wyoming.csv")
                name = output.name
            metadata = {
                **default_metadata,
                "target_datetime_utc": candidate.isoformat(),
                "time_delta_hours": abs((candidate - measurement_dt).total_seconds()) / 3600.0,
                "csv_file": name,
                "download_datetime_utc": datetime.now(timezone.utc).isoformat(),
            }
            usable.to_csv(output, index=False)
            metadata["source_file_sha256"] = file_sha256(output)
            _metadata_file_for(output).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            return _attach_metadata(usable, metadata)
        for candidate in candidates:
            historical = _cached_sounding(
                cache_root, candidate, measurement_dt, station_id, logger,
                default_metadata, allow_igra=True,
            )
            if historical is not None and historical.attrs.get("historical_archive"):
                return historical
        return None

    # Legacy cache-first path remains for existing direct integrations.
    # SPU IGRA2 often has 12Z-only records. At 19Z, midnight tomorrow is
    # nominally closer but may not exist; reuse the actually observed 12Z
    # profile if it is inside the explicit temporal tolerance.
    for candidate in candidates:
        local = _cached_sounding(
            cache_root, candidate, measurement_dt, station_id, logger,
            default_metadata,
        )
        if local is not None:
            return local

    target_dt = candidates[0]
    cache_path = cache_root / target_dt.strftime("%Y") / target_dt.strftime("%m")
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_filename = f"radiosonde_{station_id}_{target_dt.strftime('%Y%m%d_%H')}Z.csv"
    cache_file = cache_path / cache_filename
    metadata_file = _metadata_file_for(cache_file)
    default_metadata.update({
        "target_datetime_utc": target_dt.isoformat(),
        "time_delta_hours": abs((target_dt - measurement_dt).total_seconds()) / 3600.0,
        "csv_file": cache_file.name,
    })
    siphon_version = _require_current_siphon()
    logger.info(
        "radiosonde target | %sZ | station=%s | Δt=%.2f h | siphon=%s",
        target_dt.strftime("%Y-%m-%d %H:%M"),
        station_id,
        abs((target_dt - measurement_dt).total_seconds()) / 3600.0,
        siphon_version,
    )
    df_raw = WyomingUpperAir.request_data(target_dt, station_id)
    df = df_raw.drop_duplicates(subset=["height"], keep="first").sort_values("height")
    df.to_csv(cache_file, index=False)
    metadata = {
        **default_metadata,
        "download_datetime_utc": datetime.now(timezone.utc).isoformat(),
        "source_file_sha256": file_sha256(cache_file),
    }
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.debug("radiosonde cached: %s", cache_filename)
    return _attach_metadata(df, metadata)
