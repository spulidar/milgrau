"""Read-only product-level session summary helpers shared by CLI and Explorer."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import xarray as xr

from milgrau.io.paths import (
    LEVEL0_SUFFIX,
    LEVEL1_SUFFIX,
    LEVEL2_SUFFIX,
    product_session_id,
    session_id_parts,
)


def level_from_path(path: Path) -> str:
    """Infer short processing level label from a MILGRAU NetCDF filename."""
    name = path.name.lower()
    if "_l2" in name:
        return "L2"
    if "_l1" in name:
        return "L1"
    if "_l0" in name:
        return "L0"
    return "--"


def session_summary(
    path: Path,
    ds: xr.Dataset,
    *,
    timezone_name: str | None = None,
) -> dict[str, Any] | None:
    """Return a compact session-level summary using product metadata and siblings."""
    session_id = str(ds.attrs.get("Session_ID", "")).strip()
    if not session_id:
        try:
            session_id = product_session_id(path)
        except ValueError:
            return None
    try:
        station, start_utc, end_utc = session_id_parts(session_id)
    except ValueError:
        return None

    resolved_timezone = str(timezone_name or ds.attrs.get("timezone", "")).strip()
    if not resolved_timezone:
        for suffix in (LEVEL1_SUFFIX, LEVEL0_SUFFIX):
            sibling = path.parent / f"{session_id}{suffix}"
            if not sibling.is_file() or sibling.resolve() == path.resolve():
                continue
            try:
                with xr.open_dataset(sibling, decode_times=False, cache=False) as sibling_ds:
                    resolved_timezone = str(sibling_ds.attrs.get("timezone", "")).strip()
            except (OSError, ValueError, KeyError, RuntimeError):
                resolved_timezone = ""
            if resolved_timezone:
                break
    if not resolved_timezone:
        resolved_timezone = "UTC"
    try:
        timezone = ZoneInfo(resolved_timezone)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        timezone = ZoneInfo("UTC")
        resolved_timezone = "UTC"
    start_local = start_utc.astimezone(timezone)
    end_local = end_utc.astimezone(timezone)
    duration_seconds = float((end_utc - start_utc).total_seconds())
    total_minutes = int(round(duration_seconds / 60.0))
    hours, minutes = divmod(total_minutes, 60)
    duration = f"{hours}h{minutes:02d}" if hours else f"{minutes}min"

    regimes: list[str] = []
    segments: list[str] = []
    if "Segment_Label" in ds and "Segment_Regime" in ds:
        labels = np.asarray(ds["Segment_Label"].values).astype(str).reshape(-1)
        regime_values = np.asarray(ds["Segment_Regime"].values).astype(str).reshape(-1)
        segments = [
            f"{label} {regime}"
            for label, regime in zip(labels, regime_values, strict=False)
        ]
        regimes = list(dict.fromkeys(regime_values.tolist()))
    elif "solar_regime" in ds:
        values = np.asarray(ds["solar_regime"].values).astype(str).reshape(-1)
        regimes = list(dict.fromkeys(value for value in values if value))

    available_levels: list[str] = []
    for suffix, label in (
        (LEVEL0_SUFFIX, "L0"),
        (LEVEL1_SUFFIX, "L1"),
        (LEVEL2_SUFFIX, "L2"),
    ):
        if (path.parent / f"{session_id}{suffix}").is_file():
            available_levels.append(label)
    highest = available_levels[-1] if available_levels else level_from_path(path)

    figures_dir = path.parent / "figures"
    figures = (
        sorted(item.name for item in figures_dir.iterdir() if item.is_file())
        if figures_dir.is_dir()
        else []
    )
    return {
        "session_id": session_id,
        "station": station.upper(),
        "local_interval": (
            f"{start_local.strftime('%d/%m/%Y %H:%M')} → "
            f"{end_local.strftime('%d/%m/%Y %H:%M')}"
        ),
        "utc_interval": (
            f"{start_utc.strftime('%Y-%m-%d %H:%M')} → "
            f"{end_utc.strftime('%Y-%m-%d %H:%M')} UTC"
        ),
        "timezone": resolved_timezone,
        "duration": duration,
        "regimes": ", ".join(regimes) if regimes else "--",
        "regime_sequence": (
            " → ".join(item.split(" ", 1)[1] for item in segments)
            if segments
            else ", ".join(regimes) if regimes else "--"
        ),
        "segments": " | ".join(segments) if segments else "--",
        "available_levels": ", ".join(available_levels) if available_levels else "--",
        "highest_level": highest,
        "figures": figures,
    }
