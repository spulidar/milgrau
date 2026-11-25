"""Leaf SCC measurement and ancillary naming rules (no NetCDF or staging IO)."""

from __future__ import annotations

import re

import pandas as pd

_MEASUREMENT_ID = re.compile(r"^\d{8}[a-z0-9]{3}\d{4}$")


def scc_measurement_id(start_time_utc: pd.Timestamp, station_code: str) -> str:
    """Build the SCC 15-character ID (UTC date + 3-character station + UTC HHMM).

    This is an upload identity, distinct from MILGRAU's continuous Session_ID.
    """
    code = str(station_code).strip().lower()
    if len(code) != 3 or not code.isascii() or not code.isalnum():
        raise ValueError(
            "SCC Measurement_ID requires a three-character alphanumeric "
            f"station code; received {station_code!r}."
        )
    start = pd.Timestamp(start_time_utc)
    if pd.isna(start) or start.tzinfo is None:
        raise ValueError("SCC Measurement_ID requires a timezone-aware measurement start.")
    start = start.tz_convert("UTC")
    return f"{start:%Y%m%d}{code}{start:%H%M}"


def scc_raw_filename(measurement_id: str) -> str:
    """SCC-defined NetCDF basename, both on disk and as multipart filename."""
    if not _MEASUREMENT_ID.fullmatch(measurement_id):
        raise ValueError(f"Unsafe SCC Measurement_ID: {measurement_id!r}.")
    return f"{measurement_id}.nc"


def scc_lr_file_name(measurement_id: str) -> str:
    """SCC deployment requires lr_YYYYMMDDcccNN.nc (NN is two digits)."""
    scc_raw_filename(measurement_id)  # validate exact ID grammar
    return f"lr_{measurement_id[:11]}{measurement_id[11:13]}.nc"


def scc_sounding_name(identity: str) -> str:
    """SCC Quick Upload requires rs_YYYYMMDDcccNN.nc (two-digit suffix)."""
    scc_raw_filename(identity)  # validate exact station measurement identity
    return f"rs_{identity[:13]}.nc"
