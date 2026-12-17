"""Opt-in Level 1 PBL diagnostic using multi-scale Haar WCT, variance, and temporal tracking.

Provides a scientifically structured, temporally coherent planetary boundary
layer (PBL) diagnostic derived primarily from lidar range-corrected signal:

- Explicit channel priority (default ``1064.AN -> 532.AN``) to leverage 16x
  lower molecular background and lower daytime solar noise at 1064 nm while
  remaining compatible with historical 2015-2019 sessions lacking 1064 nm;
- Multi-scale Haar Wavelet Covariance Transform (WCT; Brooks 2003) on a clean
  uniform vertical grid, avoiding log-derivative noise blow-up at weak upper
  signals;
- Optional daytime temporal-variance (entrainment zone) weighting;
- Dynamic-programming (Viterbi) temporal continuity tracking within gap-free
  runs to eliminate erratic profile-to-profile jumps between nocturnal,
  residual, and elevated aerosol layers;
- Low-cloud capping guard (either from an external ``*_L1_cloudmask.nc`` or
  an internal sharp-base detector) so cumulus tops do not hijack the PBL;
- Multi-layer reporting (``pbl_secondary_layer_km``) and quality bitmasks
  including overlap-caution warnings;
- Independent radiosonde QA reference (parcel method and max potential
  temperature gradient) annotated with temporal-match flags (``|dt| <= 2 h``)
  without replacing the lidar-derived PBL.

This module is strictly opt-in and does not modify canonical ``PBL_Height_km``
in existing Level 1 products.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
import xarray as xr

from milgrau.config.primitives import (
    require_allowed_keys,
    require_boolean,
    require_exact_keys,
    require_finite,
    require_integer,
    require_mapping,
    require_text,
)
from milgrau.io.contracts import validate_level1_contract
from milgrau.io.logging_utils import bind_log_context
from milgrau.io.paths import (
    level1_pbl_diagnostic_output_path,
    logging_session_id,
    pbl_diagnostic_figure_path,
)
from milgrau.level1.diagnostics_common import (
    CLOUD_DETECTED,
    PBL_BIT_CLOUD_CAPPED,
    PBL_BIT_ELEVATED_LAYER_PRESENT,
    PBL_BIT_LOW_CONFIDENCE,
    PBL_BIT_MISSING_SIGNAL,
    PBL_BIT_NEAR_LOWER_BOUND,
    PBL_BIT_NEAR_UPPER_BOUND,
    altitude_meters_agl,
    contiguous_time_runs as _contiguous_time_runs,
    rebin_factor_and_slice,
    rebin_mean_with_support as _rebin_mean_with_support,
)
from milgrau.operations import ExecutionResult
from milgrau.provenance import (
    file_sha256,
    source_code_provenance,
    write_netcdf_provenance,
)
from milgrau.scientific import (
    LEVEL1_PBL_DIAGNOSTIC_METHOD_VERSION,
    LEVEL1_PBL_DIAGNOSTIC_SCHEMA_VERSION,
    LEVEL1_PBL_DIAGNOSTIC_SUPPORTED_SCHEMA_VERSIONS,
)

class PblDiagnosticConfigurationError(ValueError):
    """Raised when opt-in Level 1 PBL diagnostic settings are incomplete or invalid."""


class PblDiagnosticInputError(ValueError):
    """Raised when a Level 1 dataset cannot supply required PBL diagnostic inputs."""


@dataclass(frozen=True, slots=True)
class PblDiagnosticConfig:
    enabled: bool
    channel_priority: tuple[str, ...] = ()
    min_search_altitude_m: float = 400.0
    max_search_altitude_m: float = 4200.0
    overlap_caution_altitude_m: float = 600.0
    vertical_resolution_m: float = 30.0
    min_rebin_valid_fraction: float = 0.5
    dilations_m: tuple[float, ...] = ()
    min_wct_confidence: float = 0.15
    variance_half_window_minutes: float = 5.0
    min_variance_profiles: int = 5
    daytime_variance_weight: float = 0.25
    max_tracking_gap_seconds: float = 600.0
    max_climb_rate_m_per_min: float = 250.0
    step_slack_m: float = 120.0
    jump_penalty_weight: float = 0.18
    min_secondary_separation_m: float = 450.0
    min_secondary_score_ratio: float = 0.45
    cloud_cap_enabled: bool = True
    cloud_spike_grad_km_inv: float = 25.0
    cloud_spike_min_factor: float = 5.0
    radiosonde_parcel_delta_theta_k: float = 0.5
    radiosonde_max_match_hours: float = 2.0
    generate_figure: bool = True


def candidate_pbl_diagnostic_recipe() -> dict[str, Any]:
    """Return an explicit candidate recipe for the WCT + tracking PBL diagnostic."""
    return {
        "enabled": True,
        "channel_priority": ["1064.AN", "532.AN"],
        "min_search_altitude_m": 500.0,
        "max_search_altitude_m": 4200.0,
        "overlap_caution_altitude_m": 650.0,
        "vertical_resolution_m": 30.0,
        "min_rebin_valid_fraction": 0.5,
        "dilations_m": [180.0, 300.0, 450.0],
        "min_wct_confidence": 0.15,
        "variance_half_window_minutes": 5.0,
        "min_variance_profiles": 5,
        "daytime_variance_weight": 0.25,
        "max_tracking_gap_seconds": 600.0,
        "max_climb_rate_m_per_min": 250.0,
        "step_slack_m": 120.0,
        "jump_penalty_weight": 0.18,
        "min_secondary_separation_m": 450.0,
        "min_secondary_score_ratio": 0.45,
        "cloud_cap_enabled": True,
        "cloud_spike_grad_km_inv": 25.0,
        "cloud_spike_min_factor": 5.0,
        "radiosonde_parcel_delta_theta_k": 0.5,
        "radiosonde_max_match_hours": 2.0,
        "generate_figure": True,
    }


def _pbl_map(value: Any, label: str) -> Mapping[str, Any]:
    return require_mapping(value, label, error_cls=PblDiagnosticConfigurationError)


def _pbl_finite(
    value: Any,
    label: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    return require_finite(
        value,
        label,
        positive=positive,
        nonnegative=nonnegative,
        error_cls=PblDiagnosticConfigurationError,
    )


def _pbl_int(value: Any, label: str, *, minimum: int = 1) -> int:
    return require_integer(value, label, minimum=minimum, error_cls=PblDiagnosticConfigurationError)


def _pbl_bool(value: Any, label: str) -> bool:
    return require_boolean(value, label, error_cls=PblDiagnosticConfigurationError)


def _pbl_text(value: Any, label: str) -> str:
    return require_text(value, label, error_cls=PblDiagnosticConfigurationError)


_PBL_DIAG_REQUIRED_KEYS: set[str] = {
    "enabled",
    "channel_priority",
    "min_search_altitude_m",
    "max_search_altitude_m",
    "overlap_caution_altitude_m",
    "vertical_resolution_m",
    "min_rebin_valid_fraction",
    "dilations_m",
    "min_wct_confidence",
    "variance_half_window_minutes",
    "min_variance_profiles",
    "daytime_variance_weight",
    "max_tracking_gap_seconds",
    "max_climb_rate_m_per_min",
    "step_slack_m",
    "jump_penalty_weight",
    "min_secondary_separation_m",
    "min_secondary_score_ratio",
    "cloud_cap_enabled",
    "cloud_spike_grad_km_inv",
    "cloud_spike_min_factor",
    "radiosonde_parcel_delta_theta_k",
    "radiosonde_max_match_hours",
    "generate_figure",
}


def resolve_pbl_diagnostic_config(config: Mapping[str, Any]) -> PblDiagnosticConfig:
    """Resolve explicit opt-in ``level1.pbl_diagnostic`` configuration."""
    level1 = config.get("level1")
    if not isinstance(level1, Mapping) or "pbl_diagnostic" not in level1:
        return PblDiagnosticConfig(enabled=False)

    section = _pbl_map(level1["pbl_diagnostic"], "level1.pbl_diagnostic")
    if "enabled" not in section:
        raise PblDiagnosticConfigurationError("Configuration level1.pbl_diagnostic.enabled is required.")
    enabled = _pbl_bool(section["enabled"], "level1.pbl_diagnostic.enabled")
    if not enabled:
        require_allowed_keys(
            section,
            required={"enabled"},
            allowed=_PBL_DIAG_REQUIRED_KEYS,
            label="level1.pbl_diagnostic",
            error_cls=PblDiagnosticConfigurationError,
        )
        return PblDiagnosticConfig(enabled=False)

    require_exact_keys(
        section,
        _PBL_DIAG_REQUIRED_KEYS,
        "level1.pbl_diagnostic",
        error_cls=PblDiagnosticConfigurationError,
    )
    raw_channels = section["channel_priority"]
    if not isinstance(raw_channels, list) or not raw_channels:
        raise PblDiagnosticConfigurationError(
            "Configuration level1.pbl_diagnostic.channel_priority must be a non-empty list."
        )
    channels = tuple(_pbl_text(ch, f"level1.pbl_diagnostic.channel_priority[{i}]") for i, ch in enumerate(raw_channels))

    raw_dilations = section["dilations_m"]
    if not isinstance(raw_dilations, list) or not raw_dilations:
        raise PblDiagnosticConfigurationError(
            "Configuration level1.pbl_diagnostic.dilations_m must be a non-empty list."
        )
    dilations = tuple(
        _pbl_finite(d, f"level1.pbl_diagnostic.dilations_m[{i}]", positive=True)
        for i, d in enumerate(raw_dilations)
    )

    min_alt = _pbl_finite(section["min_search_altitude_m"], "level1.pbl_diagnostic.min_search_altitude_m", nonnegative=True)
    max_alt = _pbl_finite(section["max_search_altitude_m"], "level1.pbl_diagnostic.max_search_altitude_m", positive=True)
    if max_alt <= min_alt:
        raise PblDiagnosticConfigurationError(
            "level1.pbl_diagnostic.max_search_altitude_m must exceed min_search_altitude_m."
        )
    min_rebin_frac = _pbl_finite(
        section["min_rebin_valid_fraction"], "level1.pbl_diagnostic.min_rebin_valid_fraction", positive=True
    )
    if min_rebin_frac > 1.0:
        raise PblDiagnosticConfigurationError("level1.pbl_diagnostic.min_rebin_valid_fraction must be <= 1.0.")

    return PblDiagnosticConfig(
        enabled=True,
        channel_priority=channels,
        min_search_altitude_m=min_alt,
        max_search_altitude_m=max_alt,
        overlap_caution_altitude_m=_pbl_finite(
            section["overlap_caution_altitude_m"], "level1.pbl_diagnostic.overlap_caution_altitude_m", nonnegative=True
        ),
        vertical_resolution_m=_pbl_finite(
            section["vertical_resolution_m"], "level1.pbl_diagnostic.vertical_resolution_m", positive=True
        ),
        min_rebin_valid_fraction=min_rebin_frac,
        dilations_m=dilations,
        min_wct_confidence=_pbl_finite(
            section["min_wct_confidence"], "level1.pbl_diagnostic.min_wct_confidence", nonnegative=True
        ),
        variance_half_window_minutes=_pbl_finite(
            section["variance_half_window_minutes"], "level1.pbl_diagnostic.variance_half_window_minutes", positive=True
        ),
        min_variance_profiles=_pbl_int(
            section["min_variance_profiles"], "level1.pbl_diagnostic.min_variance_profiles", minimum=2
        ),
        daytime_variance_weight=_pbl_finite(
            section["daytime_variance_weight"], "level1.pbl_diagnostic.daytime_variance_weight", nonnegative=True
        ),
        max_tracking_gap_seconds=_pbl_finite(
            section["max_tracking_gap_seconds"], "level1.pbl_diagnostic.max_tracking_gap_seconds", positive=True
        ),
        max_climb_rate_m_per_min=_pbl_finite(
            section["max_climb_rate_m_per_min"], "level1.pbl_diagnostic.max_climb_rate_m_per_min", positive=True
        ),
        step_slack_m=_pbl_finite(section["step_slack_m"], "level1.pbl_diagnostic.step_slack_m", nonnegative=True),
        jump_penalty_weight=_pbl_finite(
            section["jump_penalty_weight"], "level1.pbl_diagnostic.jump_penalty_weight", nonnegative=True
        ),
        min_secondary_separation_m=_pbl_finite(
            section["min_secondary_separation_m"], "level1.pbl_diagnostic.min_secondary_separation_m", positive=True
        ),
        min_secondary_score_ratio=_pbl_finite(
            section["min_secondary_score_ratio"], "level1.pbl_diagnostic.min_secondary_score_ratio", positive=True
        ),
        cloud_cap_enabled=_pbl_bool(section["cloud_cap_enabled"], "level1.pbl_diagnostic.cloud_cap_enabled"),
        cloud_spike_grad_km_inv=_pbl_finite(
            section["cloud_spike_grad_km_inv"], "level1.pbl_diagnostic.cloud_spike_grad_km_inv", positive=True
        ),
        cloud_spike_min_factor=_pbl_finite(
            section["cloud_spike_min_factor"], "level1.pbl_diagnostic.cloud_spike_min_factor", positive=True
        ),
        radiosonde_parcel_delta_theta_k=_pbl_finite(
            section["radiosonde_parcel_delta_theta_k"], "level1.pbl_diagnostic.radiosonde_parcel_delta_theta_k", positive=True
        ),
        radiosonde_max_match_hours=_pbl_finite(
            section["radiosonde_max_match_hours"], "level1.pbl_diagnostic.radiosonde_max_match_hours", positive=True
        ),
        generate_figure=_pbl_bool(section["generate_figure"], "level1.pbl_diagnostic.generate_figure"),
    )


def _select_pbl_channel(ds_l1: xr.Dataset, priority: tuple[str, ...]) -> str:
    """Return the first available, successfully corrected channel from ``priority``."""
    available = {str(ch) for ch in ds_l1["channel"].values}
    has_flag = "channel_correction_success" in ds_l1
    for candidate in priority:
        if candidate not in available:
            continue
        if has_flag and int(ds_l1["channel_correction_success"].sel(channel=candidate).item()) != 1:
            continue
        return candidate
    raise PblDiagnosticInputError(
        f"None of the configured PBL priority channels {list(priority)} are available and valid "
        f"(present: {sorted(available)})."
    )


def _compute_multiscale_wct(
    rcs: np.ndarray,
    h_m: np.ndarray,
    *,
    min_search_m: float,
    max_search_m: float,
    dilations_m: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless multi-scale Haar WCT on ``rcs(time, altitude)``.

    Returns ``(wct_score, search_mask)`` where ``wct_score`` has the same shape
    as ``rcs`` and positive values denote downward RCS steps (layer tops).
    """
    n_prof, n_bins = rcs.shape
    dz_m = float(np.median(np.diff(h_m)))
    search_mask = (h_m >= min_search_m) & (h_m <= max_search_m)

    # Profile-specific robust dynamic range inside the search window so noise at
    # weak upper altitudes never explodes when normalized.
    scales = np.full(n_prof, np.nan, dtype=np.float64)
    for idx in range(n_prof):
        vals = rcs[idx, search_mask]
        finite = vals[np.isfinite(vals)]
        if finite.size >= 8:
            p05, p95 = np.percentile(finite, [5.0, 95.0])
            span = float(p95 - p05)
            if np.isfinite(span) and span > 0.0:
                scales[idx] = span

    wct_sum = np.zeros((n_prof, n_bins), dtype=np.float64)
    wct_count = np.zeros((n_prof, n_bins), dtype=np.int32)

    for dilation in dilations_m:
        half = max(1, int(round((float(dilation) / 2.0) / dz_m)))
        if 2 * half >= n_bins:
            continue
        valid = np.isfinite(rcs)
        vals = np.where(valid, rcs, 0.0)
        csum = np.concatenate([np.zeros((n_prof, 1), dtype=np.float64), np.cumsum(vals, axis=1)], axis=1)
        ccnt = np.concatenate([np.zeros((n_prof, 1), dtype=np.int32), np.cumsum(valid, axis=1)], axis=1)

        centers = np.arange(half, n_bins - half)
        low_sum = csum[:, centers] - csum[:, centers - half]
        low_cnt = ccnt[:, centers] - ccnt[:, centers - half]
        high_sum = csum[:, centers + half] - csum[:, centers]
        high_cnt = ccnt[:, centers + half] - ccnt[:, centers]

        min_half = max(1, int(np.ceil(0.5 * half)))
        ok = (low_cnt >= min_half) & (high_cnt >= min_half) & np.isfinite(scales[:, None])
        mean_low = np.divide(low_sum, low_cnt, out=np.full_like(low_sum, np.nan), where=low_cnt > 0)
        mean_high = np.divide(high_sum, high_cnt, out=np.full_like(high_sum, np.nan), where=high_cnt > 0)
        w_raw = mean_low - mean_high
        w_norm = np.divide(w_raw, scales[:, None], out=np.full_like(w_raw, np.nan), where=ok)

        wct_sum[:, centers] += np.where(ok, w_norm, 0.0)
        wct_count[:, centers] += ok.astype(np.int32)

    wct = np.divide(
        wct_sum,
        wct_count,
        out=np.full((n_prof, n_bins), np.nan, dtype=np.float64),
        where=wct_count > 0,
    )
    return wct, search_mask


def _compute_temporal_variance_score(
    rcs: np.ndarray,
    times_ns: np.ndarray,
    search_mask: np.ndarray,
    *,
    half_window_minutes: float,
    min_profiles: int,
    max_gap_seconds: float,
) -> np.ndarray:
    """Compute normalized centered temporal standard deviation within contiguous runs."""
    n_prof, n_bins = rcs.shape
    half_ns = int(round(half_window_minutes * 60.0 * 1e9))
    var_score = np.full((n_prof, n_bins), np.nan, dtype=np.float64)

    for start, stop in _contiguous_time_runs(times_ns, max_gap_seconds):
        sub_t = times_ns[start:stop]
        sub_rcs = rcs[start:stop]
        for local_i in range(stop - start):
            neighbors = np.abs(sub_t - sub_t[local_i]) <= half_ns
            if int(np.count_nonzero(neighbors)) < min_profiles:
                continue
            window_rcs = sub_rcs[neighbors]
            finite_cnt = np.count_nonzero(np.isfinite(window_rcs), axis=0)
            row_std = np.full(n_bins, np.nan, dtype=np.float64)
            ok_bins = finite_cnt >= min_profiles
            if ok_bins.any():
                row_std[ok_bins] = np.nanstd(window_rcs[:, ok_bins], axis=0)
            in_search = row_std[search_mask]
            fin = in_search[np.isfinite(in_search)]
            if fin.size >= 5:
                peak = float(np.percentile(fin, 98.0))
                if peak > 0.0:
                    var_score[start + local_i] = np.clip(row_std / peak, 0.0, 1.5)
    return var_score


def _detect_low_cloud_cap_m(
    rcs: np.ndarray,
    h_m: np.ndarray,
    times_ns: np.ndarray,
    cfg: PblDiagnosticConfig,
    *,
    cloud_mask_ds: xr.Dataset | None = None,
) -> np.ndarray:
    """Return per-profile upper search cap (m) when a low cloud sits inside the PBL window."""
    n_prof = rcs.shape[0]
    cap_m = np.full(n_prof, np.nan, dtype=np.float64)
    if not cfg.cloud_cap_enabled:
        return cap_m

    # Prefer explicit external cloud mask when aligned on time
    if cloud_mask_ds is not None and "cloud_mask" in cloud_mask_ds and "altitude" in cloud_mask_ds.coords:
        cm_times = pd.to_datetime(cloud_mask_ds["time"].values).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        if cm_times.size == n_prof and np.array_equal(cm_times, times_ns):
            cm_alt = np.asarray(cloud_mask_ds["altitude"].values, dtype=np.float64)
            cm_vals = np.asarray(cloud_mask_ds["cloud_mask"].values, dtype=np.int8) == CLOUD_DETECTED
            in_search = (cm_alt >= cfg.min_search_altitude_m) & (cm_alt <= cfg.max_search_altitude_m)
            for idx in range(n_prof):
                hits = cm_alt[in_search & cm_vals[idx]]
                if hits.size > 0:
                    cap_m[idx] = float(hits[0])
            return cap_m

    # Internal conservative sharp-cloud-base guard on the uniform grid
    dz_km = float(np.median(np.diff(h_m))) / 1000.0
    in_search = (h_m >= cfg.min_search_altitude_m) & (h_m <= cfg.max_search_altitude_m)
    search_indices = np.flatnonzero(in_search)
    if search_indices.size < 5:
        return cap_m

    for idx in range(n_prof):
        prof = rcs[idx]
        pos = np.where(prof > 0.0, prof, np.nan)
        vals = pos[search_indices]
        finite = vals[np.isfinite(vals)]
        if finite.size < 8:
            continue
        med_val = float(np.median(finite))
        if not np.isfinite(med_val) or med_val <= 0.0:
            continue
        log_prof = np.log(pos)
        grad_up = np.full(h_m.size, np.nan, dtype=np.float64)
        grad_up[1:] = (log_prof[1:] - log_prof[:-1]) / dz_km
        # Sharp upward jump AND strong peak above local median indicates cloud base
        spike = (
            in_search
            & np.isfinite(grad_up)
            & (grad_up >= cfg.cloud_spike_grad_km_inv)
            & np.isfinite(pos)
            & (pos >= cfg.cloud_spike_min_factor * med_val)
        )
        if spike.any():
            first_bin = int(np.flatnonzero(spike)[0])
            # Set cap slightly above the base bin so the cloud base itself is reachable,
            # while blocking the sharp negative attenuation above the cloud peak.
            cap_m[idx] = float(h_m[first_bin])
    return cap_m


def _viterbi_track_run(
    score_run: np.ndarray,
    search_alt_m: np.ndarray,
    times_ns_run: np.ndarray,
    *,
    max_climb_rate_m_per_min: float,
    step_slack_m: float,
    jump_penalty_weight: float,
) -> np.ndarray:
    """Track highest-scoring continuous altitude path through one gap-free run."""
    n_t, n_z = score_run.shape
    path_idx = np.full(n_t, -1, dtype=np.int64)
    if n_t == 0 or n_z == 0:
        return path_idx

    dz_m = float(np.median(np.diff(search_alt_m))) if n_z > 1 else 30.0
    dp = np.full((n_t, n_z), -np.inf, dtype=np.float64)
    backptr = np.full((n_t, n_z), -1, dtype=np.int64)

    valid_t = np.isfinite(score_run).any(axis=1)
    if not valid_t.any():
        return path_idx

    first_valid = int(np.flatnonzero(valid_t)[0])
    dp[first_valid] = np.where(np.isfinite(score_run[first_valid]), score_run[first_valid], -1e6)

    prev_t = first_valid
    for t in range(first_valid + 1, n_t):
        if not valid_t[t]:
            continue
        dt_min = max(float(times_ns_run[t] - times_ns_run[prev_t]) / 60.0e9, 1.0 / 60.0)
        max_step_m = max_climb_rate_m_per_min * dt_min + step_slack_m
        max_bins = max(1, int(np.ceil(max_step_m / max(dz_m, 1.0))))
        row = np.where(np.isfinite(score_run[t]), score_run[t], -1e6)

        for z_cur in range(n_z):
            lo = max(0, z_cur - max_bins)
            hi = min(n_z, z_cur + max_bins + 1)
            dz_vec = np.abs(search_alt_m[z_cur] - search_alt_m[lo:hi])
            penalty = jump_penalty_weight * (dz_vec / max(max_step_m, 1.0)) ** 2
            candidates = dp[prev_t, lo:hi] - penalty
            best_local = int(np.argmax(candidates))
            dp[t, z_cur] = row[z_cur] + float(candidates[best_local])
            backptr[t, z_cur] = lo + best_local
        prev_t = t

    last_valid = int(np.flatnonzero(valid_t)[-1])
    cur_z = int(np.argmax(dp[last_valid]))
    path_idx[last_valid] = cur_z
    t_walk = last_valid
    while t_walk > first_valid:
        prev_z = int(backptr[t_walk, cur_z])
        if prev_z < 0:
            break
        # Find the preceding valid time index
        prev_candidates = np.flatnonzero(valid_t[:t_walk])
        if prev_candidates.size == 0:
            break
        prev_idx = int(prev_candidates[-1])
        path_idx[prev_idx] = prev_z
        cur_z = prev_z
        t_walk = prev_idx
    return path_idx


def _find_secondary_elevated_layer_m(
    wct_row: np.ndarray,
    search_alt_m: np.ndarray,
    primary_alt_m: float,
    primary_score: float,
    *,
    min_separation_m: float,
    min_score_ratio: float,
    min_wct_confidence: float,
) -> float:
    """Return altitude (m) of strongest distinct WCT local peak above ``primary_alt_m``."""
    if not (np.isfinite(primary_alt_m) and np.isfinite(primary_score)):
        return float("nan")
    above = search_alt_m >= (primary_alt_m + min_separation_m)
    if np.count_nonzero(above) < 3:
        return float("nan")
    idx_above = np.flatnonzero(above)
    threshold = max(min_wct_confidence, min_score_ratio * max(primary_score, 0.0))

    best_score = -np.inf
    best_alt = float("nan")
    for k in idx_above:
        if k <= 0 or k >= wct_row.size - 1:
            continue
        val = wct_row[k]
        if not np.isfinite(val) or val < threshold:
            continue
        if np.isfinite(wct_row[k - 1]) and np.isfinite(wct_row[k + 1]):
            if val >= wct_row[k - 1] and val >= wct_row[k + 1] and val > best_score:
                best_score = float(val)
                best_alt = float(search_alt_m[k])
    return best_alt


def _compute_radiosonde_pbl_qa(
    ds_l1: xr.Dataset,
    altitude_m: np.ndarray,
    *,
    parcel_delta_theta_k: float,
    max_match_hours: float,
) -> dict[str, Any]:
    """Compute independent thermodynamic PBL reference from Radiosonde_QA profiles."""
    out: dict[str, Any] = {
        "radiosonde_pbl_parcel_km": float("nan"),
        "radiosonde_pbl_theta_grad_km": float("nan"),
        "radiosonde_qa_time_delta_hours": float("nan"),
        "radiosonde_qa_temporally_matched": 0,
        "radiosonde_station_id": str(ds_l1.attrs.get("radiosonde_station_id", "")),
        "radiosonde_qa_target_datetime_utc": str(ds_l1.attrs.get("radiosonde_qa_target_datetime_utc", "")),
    }
    raw_dt = ds_l1.attrs.get("radiosonde_qa_time_delta_hours")
    if raw_dt is not None:
        try:
            dt_h = float(raw_dt)
            if np.isfinite(dt_h):
                out["radiosonde_qa_time_delta_hours"] = dt_h
                out["radiosonde_qa_temporally_matched"] = int(abs(dt_h) <= max_match_hours)
        except (TypeError, ValueError):
            pass

    if "Radiosonde_QA_Temperature_K" not in ds_l1 or "Radiosonde_QA_Pressure_hPa" not in ds_l1:
        return out

    temp_k = np.asarray(ds_l1["Radiosonde_QA_Temperature_K"].values, dtype=np.float64)
    pres_hpa = np.asarray(ds_l1["Radiosonde_QA_Pressure_hPa"].values, dtype=np.float64)
    valid = (
        np.isfinite(temp_k)
        & np.isfinite(pres_hpa)
        & (temp_k > 150.0)
        & (pres_hpa > 10.0)
        & (altitude_m >= 50.0)
        & (altitude_m <= 4500.0)
    )
    if int(np.count_nonzero(valid)) < 20:
        return out

    z = altitude_m[valid]
    theta = temp_k[valid] * (1000.0 / pres_hpa[valid]) ** 0.2854

    # 1. Parcel method: first altitude above 150 m where theta >= theta_sfc + delta_theta
    low_ref = theta[z <= min(z[0] + 150.0, 300.0)]
    theta_sfc = float(np.median(low_ref)) if low_ref.size else float(theta[0])
    above_150 = z >= 150.0
    cross = above_150 & (theta >= theta_sfc + parcel_delta_theta_k)
    if cross.any():
        out["radiosonde_pbl_parcel_km"] = float(z[int(np.flatnonzero(cross)[0])] / 1000.0)

    # 2. Maximum smoothed potential temperature gradient in [200 m, 4200 m]
    win = min(15, theta.size if theta.size % 2 == 1 else theta.size - 1)
    if win >= 3:
        padded = np.pad(theta, win // 2, mode="edge")
        theta_sm = np.convolve(padded, np.ones(win, dtype=np.float64) / win, mode="valid")
        dtheta_dz = np.gradient(theta_sm, z)
        in_window = (z >= 200.0) & (z <= 4200.0) & np.isfinite(dtheta_dz)
        if in_window.any():
            best_idx = int(np.argmax(dtheta_dz[in_window]))
            if float(dtheta_dz[in_window][best_idx]) > 0.0:
                out["radiosonde_pbl_theta_grad_km"] = float(z[in_window][best_idx] / 1000.0)

    return out


def compute_level1_pbl_diagnostic(
    ds_l1: xr.Dataset,
    pbl_config: PblDiagnosticConfig,
    *,
    cloud_mask_ds: xr.Dataset | None = None,
    source_level1_path: str | Path | None = None,
    source_level1_sha256: str | None = None,
) -> xr.Dataset:
    """Compute the Level 1 multi-scale WCT + temporal-tracking PBL diagnostic Dataset."""
    if not pbl_config.enabled:
        raise PblDiagnosticConfigurationError("PBL diagnostic configuration must be enabled.")
    if "time" not in ds_l1.coords or ds_l1.sizes.get("time", 0) == 0:
        raise PblDiagnosticInputError("Level 1 dataset has no time profiles.")
    if "channel" not in ds_l1.coords or "range_corrected_signal" not in ds_l1:
        raise PblDiagnosticInputError("Level 1 dataset lacks channel or range_corrected_signal.")

    selected_channel = _select_pbl_channel(ds_l1, pbl_config.channel_priority)
    altitude_m = altitude_meters_agl(ds_l1, error_cls=PblDiagnosticInputError)
    factor, _usable, native_dz_m = rebin_factor_and_slice(
        altitude_m, pbl_config.vertical_resolution_m, error_cls=PblDiagnosticInputError
    )
    effective_dz_m = native_dz_m * factor

    times = pd.to_datetime(ds_l1["time"].values)
    times_ns = times.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    n_prof = times.size

    rcs_native = np.asarray(
        ds_l1["range_corrected_signal"].sel(channel=selected_channel).transpose("time", "altitude").values,
        dtype=np.float64,
    )
    h_rebin = _rebin_mean_with_support(altitude_m, factor, 1.0)
    keep_plot = h_rebin <= max(pbl_config.max_search_altitude_m + 1000.0, 5000.0)
    if not keep_plot.any():
        raise PblDiagnosticInputError("No altitude bins fall within the PBL diagnostic altitude window.")
    h_m = h_rebin[keep_plot]
    rcs_rebin = _rebin_mean_with_support(rcs_native, factor, pbl_config.min_rebin_valid_fraction)[:, keep_plot]

    # Detect low-cloud base caps BEFORE computing WCT/variance so 100x cloud
    # spikes never inflate the profile normalization scale or pull WCT negative.
    cloud_cap_m = _detect_low_cloud_cap_m(rcs_rebin, h_m, times_ns, pbl_config, cloud_mask_ds=cloud_mask_ds)
    rcs_for_wct = rcs_rebin.copy()
    for idx in range(n_prof):
        if np.isfinite(cloud_cap_m[idx]):
            rcs_for_wct[idx, h_m >= cloud_cap_m[idx]] = np.nan

    wct, search_mask = _compute_multiscale_wct(
        rcs_for_wct,
        h_m,
        min_search_m=pbl_config.min_search_altitude_m,
        max_search_m=pbl_config.max_search_altitude_m,
        dilations_m=pbl_config.dilations_m,
    )
    search_indices = np.flatnonzero(search_mask)
    if search_indices.size < 3:
        raise PblDiagnosticInputError("Too few rebinned altitude bins inside PBL search range.")
    search_alt_m = h_m[search_indices]

    var_score = _compute_temporal_variance_score(
        rcs_for_wct,
        times_ns,
        search_mask,
        half_window_minutes=pbl_config.variance_half_window_minutes,
        min_profiles=pbl_config.min_variance_profiles,
        max_gap_seconds=pbl_config.max_tracking_gap_seconds,
    )

    solar_regime = (
        np.asarray(ds_l1["solar_regime"].values).astype(str)
        if "solar_regime" in ds_l1
        else np.full(n_prof, "unknown", dtype=object)
    )
    segment_ids = (
        np.asarray(ds_l1["segment_id"].values).astype(str)
        if "segment_id" in ds_l1
        else None
    )

    # Combine WCT + daytime entrainment variance inside search window.
    # For cumulus-topped PBL profiles (cloud_cap_m finite), bins above cloud_cap_m
    # are masked and an LCL candidate peak is placed at cloud_cap_m so well-mixed
    # sub-cloud layers lock cleanly onto cloud base while stronger genuine sub-cloud
    # PBL drops below high/mid clouds still win.
    score_search = wct[:, search_indices].copy()
    var_search = var_score[:, search_indices]
    is_day = solar_regime == "day"
    if pbl_config.daytime_variance_weight > 0.0:
        day_boost = np.where(is_day[:, None] & np.isfinite(var_search), pbl_config.daytime_variance_weight * var_search, 0.0)
        score_search = score_search + day_boost

    lcl_anchor_score = 0.42
    for idx in range(n_prof):
        if np.isfinite(cloud_cap_m[idx]):
            below_or_at = np.flatnonzero(search_alt_m <= cloud_cap_m[idx])
            if below_or_at.size > 0:
                cap_bin = int(below_or_at[-1])
                score_search[idx, cap_bin + 1 :] = np.nan
                existing = score_search[idx, cap_bin]
                score_search[idx, cap_bin] = (
                    max(float(existing), lcl_anchor_score) if np.isfinite(existing) else lcl_anchor_score
                )

    # Untracked peak per profile
    untracked_km = np.full(n_prof, np.nan, dtype=np.float32)
    var_peak_km = np.full(n_prof, np.nan, dtype=np.float32)
    for idx in range(n_prof):
        row = score_search[idx]
        if np.isfinite(row).any():
            best_i = int(np.nanargmax(row))
            if float(row[best_i]) > 0.0:
                untracked_km[idx] = np.float32(search_alt_m[best_i] / 1000.0)
        vrow = var_search[idx]
        if np.isfinite(vrow).any():
            var_peak_km[idx] = np.float32(search_alt_m[int(np.nanargmax(vrow))] / 1000.0)

    # Viterbi temporal tracking within contiguous runs (without bridging gaps)
    tracked_km = np.full(n_prof, np.nan, dtype=np.float32)
    wct_confidence = np.full(n_prof, np.nan, dtype=np.float32)
    secondary_km = np.full(n_prof, np.nan, dtype=np.float32)
    quality_flags = np.zeros(n_prof, dtype=np.uint8)

    for start, stop in _contiguous_time_runs(times_ns, pbl_config.max_tracking_gap_seconds):
        path = _viterbi_track_run(
            score_search[start:stop],
            search_alt_m,
            times_ns[start:stop],
            max_climb_rate_m_per_min=pbl_config.max_climb_rate_m_per_min,
            step_slack_m=pbl_config.step_slack_m,
            jump_penalty_weight=pbl_config.jump_penalty_weight,
        )
        for local_i, z_idx in enumerate(path):
            prof_i = start + local_i
            if z_idx < 0:
                quality_flags[prof_i] |= PBL_BIT_MISSING_SIGNAL
                continue
            raw_wct = wct[prof_i, search_indices[z_idx]]
            eff_score = score_search[prof_i, z_idx]
            is_cloud_capped = bool(np.isfinite(cloud_cap_m[prof_i]))
            if not np.isfinite(raw_wct) and not (is_cloud_capped and np.isfinite(eff_score)):
                quality_flags[prof_i] |= PBL_BIT_MISSING_SIGNAL
                continue
            alt_m_val = float(search_alt_m[z_idx])
            conf_val = float(raw_wct) if np.isfinite(raw_wct) else float(eff_score)
            if is_cloud_capped and abs(alt_m_val - float(cloud_cap_m[prof_i])) <= 2.0 * effective_dz_m:
                conf_val = max(conf_val, float(eff_score)) if np.isfinite(eff_score) else conf_val
            if conf_val <= 0.0:
                quality_flags[prof_i] |= PBL_BIT_LOW_CONFIDENCE
            tracked_km[prof_i] = np.float32(alt_m_val / 1000.0)
            wct_confidence[prof_i] = np.float32(conf_val)
            if conf_val < pbl_config.min_wct_confidence and not is_cloud_capped:
                quality_flags[prof_i] |= PBL_BIT_LOW_CONFIDENCE
            if alt_m_val <= max(pbl_config.overlap_caution_altitude_m, pbl_config.min_search_altitude_m + 60.0):
                quality_flags[prof_i] |= PBL_BIT_NEAR_LOWER_BOUND
            if alt_m_val >= pbl_config.max_search_altitude_m - 120.0:
                quality_flags[prof_i] |= PBL_BIT_NEAR_UPPER_BOUND
            if is_cloud_capped:
                quality_flags[prof_i] |= PBL_BIT_CLOUD_CAPPED

            sec_m = _find_secondary_elevated_layer_m(
                wct[prof_i, search_indices],
                search_alt_m,
                alt_m_val,
                conf_val,
                min_separation_m=pbl_config.min_secondary_separation_m,
                min_score_ratio=pbl_config.min_secondary_score_ratio,
                min_wct_confidence=pbl_config.min_wct_confidence,
            )
            if np.isfinite(sec_m):
                secondary_km[prof_i] = np.float32(sec_m / 1000.0)
                quality_flags[prof_i] |= PBL_BIT_ELEVATED_LAYER_PRESENT

    legacy_pbl = (
        np.asarray(ds_l1["PBL_Height_km"].values, dtype=np.float32)
        if "PBL_Height_km" in ds_l1
        else np.full(n_prof, np.nan, dtype=np.float32)
    )
    sonde_qa = _compute_radiosonde_pbl_qa(
        ds_l1,
        altitude_m,
        parcel_delta_theta_k=pbl_config.radiosonde_parcel_delta_theta_k,
        max_match_hours=pbl_config.radiosonde_max_match_hours,
    )

    data_vars: dict[str, Any] = {
        "pbl_height_km": (
            ("time",),
            tracked_km,
            {"long_name": "Temporally tracked PBL height (multi-scale Haar WCT)", "units": "km"},
        ),
        "pbl_height_untracked_km": (
            ("time",),
            untracked_km,
            {"long_name": "Per-profile untracked WCT/variance peak PBL height", "units": "km"},
        ),
        "pbl_secondary_layer_km": (
            ("time",),
            secondary_km,
            {
                "long_name": "Strongest distinct elevated aerosol/residual layer above tracked PBL",
                "units": "km",
            },
        ),
        "pbl_entrainment_variance_height_km": (
            ("time",),
            var_peak_km,
            {"long_name": "Altitude of maximum temporal RCS variance in PBL search window", "units": "km"},
        ),
        "pbl_legacy_gradient_km": (
            ("time",),
            legacy_pbl,
            {"long_name": "Legacy Level 1 PBL_Height_km copied from source file for comparison", "units": "km"},
        ),
        "pbl_wct_score": (
            ("time",),
            wct_confidence,
            {"long_name": "Dimensionless multi-scale Haar WCT strength at tracked PBL height", "units": "1"},
        ),
        "pbl_cloud_cap_altitude_m": (
            ("time",),
            cloud_cap_m.astype(np.float32),
            {"long_name": "Cloud-base search cap applied to prevent low-cloud hijacking", "units": "m"},
        ),
        "pbl_quality_flags": (
            ("time",),
            quality_flags,
            {
                "long_name": "Bitmask of PBL diagnostic quality and ambiguity conditions",
                "flag_masks": np.array(
                    [
                        PBL_BIT_MISSING_SIGNAL,
                        PBL_BIT_LOW_CONFIDENCE,
                        PBL_BIT_NEAR_LOWER_BOUND,
                        PBL_BIT_NEAR_UPPER_BOUND,
                        PBL_BIT_CLOUD_CAPPED,
                        PBL_BIT_ELEVATED_LAYER_PRESENT,
                    ],
                    dtype=np.uint8,
                ),
                "flag_meanings": (
                    "missing_signal low_confidence near_lower_bound "
                    "near_upper_bound cloud_capped elevated_layer_present"
                ),
            },
        ),
        "rebinned_range_corrected_signal": (
            ("time", "altitude"),
            rcs_rebin.astype(np.float32),
            {
                "long_name": f"Uniformly rebinned range-corrected signal ({selected_channel})",
                "units": str(ds_l1["range_corrected_signal"].attrs.get("units", "a.u. m^2")),
            },
        ),
        "wct_score_2d": (
            ("time", "altitude"),
            wct.astype(np.float32),
            {"long_name": "2D multi-scale dimensionless Haar WCT score", "units": "1"},
        ),
        "solar_regime": (
            ("time",),
            solar_regime.astype(str),
            {"long_name": "Solar regime copied from source Level 1"},
        ),
    }
    if segment_ids is not None:
        data_vars["segment_id"] = (
            ("time",),
            segment_ids.astype(str),
            {"long_name": "Solar-regime segment identifier copied from source Level 1"},
        )

    code_identity = source_code_provenance()
    attrs: dict[str, Any] = {
        "Processing_level": "Level 1 diagnostic: multi-scale WCT + temporally tracked PBL",
        "Pipeline": "LIPANCORA-PBL",
        "Session_ID": str(ds_l1.attrs.get("Session_ID", "")),
        "pbl_diagnostic_schema_version": LEVEL1_PBL_DIAGNOSTIC_SCHEMA_VERSION,
        "pbl_diagnostic_method_version": LEVEL1_PBL_DIAGNOSTIC_METHOD_VERSION,
        "pbl_reference_channel": selected_channel,
        "pbl_channel_priority": ",".join(pbl_config.channel_priority),
        "pbl_native_vertical_resolution_m": float(native_dz_m),
        "pbl_rebin_factor": int(factor),
        "pbl_effective_vertical_resolution_m": float(effective_dz_m),
        "pbl_diagnostic_configuration_json": json.dumps(asdict(pbl_config), sort_keys=True),
        "radiosonde_pbl_parcel_km": sonde_qa["radiosonde_pbl_parcel_km"],
        "radiosonde_pbl_theta_grad_km": sonde_qa["radiosonde_pbl_theta_grad_km"],
        "radiosonde_qa_time_delta_hours": sonde_qa["radiosonde_qa_time_delta_hours"],
        "radiosonde_qa_temporally_matched": int(sonde_qa["radiosonde_qa_temporally_matched"]),
        "radiosonde_station_id": sonde_qa["radiosonde_station_id"],
        "radiosonde_qa_target_datetime_utc": sonde_qa["radiosonde_qa_target_datetime_utc"],
        "source_code_sha256": str(code_identity.get("source_code_sha256", "")),
        "source_repository_revision": str(code_identity.get("source_repository_revision", "")),
    }
    if source_level1_path is not None:
        attrs["Input_Level1_File"] = Path(source_level1_path).name
    if source_level1_sha256:
        attrs["source_level1_sha256"] = source_level1_sha256

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": ("time", times.to_numpy(dtype="datetime64[ns]")),
            "altitude": (
                "altitude",
                h_m,
                {"units": "m", "long_name": "Uniformly rebinned altitude above ground level"},
            ),
        },
        attrs=attrs,
    )


PBL_DIAGNOSTIC_REQUIRED_VARS: tuple[str, ...] = (
    "pbl_height_km",
    "pbl_height_untracked_km",
    "pbl_secondary_layer_km",
    "pbl_entrainment_variance_height_km",
    "pbl_legacy_gradient_km",
    "pbl_wct_score",
    "pbl_cloud_cap_altitude_m",
    "pbl_quality_flags",
    "rebinned_range_corrected_signal",
    "wct_score_2d",
    "solar_regime",
)


def validate_pbl_diagnostic_contract(ds: xr.Dataset) -> None:
    """Validate structure, coordinates, flags and schema version of a PBL diagnostic Dataset."""
    schema = str(ds.attrs.get("pbl_diagnostic_schema_version", "")).strip()
    if schema not in LEVEL1_PBL_DIAGNOSTIC_SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported pbl_diagnostic_schema_version {schema!r}; expected one of "
            f"{sorted(LEVEL1_PBL_DIAGNOSTIC_SUPPORTED_SCHEMA_VERSIONS)}."
        )
    for coord in ("time", "altitude"):
        if coord not in ds.coords:
            raise KeyError(f"PBL diagnostic dataset lacks required coordinate {coord!r}.")
    missing = [name for name in PBL_DIAGNOSTIC_REQUIRED_VARS if name not in ds]
    if missing:
        raise KeyError(f"PBL diagnostic dataset lacks required variable(s): {missing}")
    if ds["pbl_height_km"].dims != ("time",):
        raise ValueError(f"pbl_height_km must have dims ('time',); got {ds['pbl_height_km'].dims}.")


def write_pbl_diagnostic_netcdf(
    ds_pbl: xr.Dataset,
    output_path: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    source_attrs: Mapping[str, Any] | None = None,
) -> Path:
    """Write and validate a PBL diagnostic NetCDF atomically."""
    validate_pbl_diagnostic_contract(ds_pbl)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp.nc", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        encoding = {
            name: {"zlib": True, "complevel": 4}
            for name in ds_pbl.data_vars
            if ds_pbl[name].dtype.kind in {"i", "u", "f"}
        }
        ds_pbl.to_netcdf(tmp_path, encoding=encoding)
        if isinstance(config, Mapping) and ("_config_file" in config or "_station_config_path" in config):
            write_netcdf_provenance(tmp_path, config, source_attrs=source_attrs)
        with xr.open_dataset(tmp_path, cache=False) as reopened:
            validate_pbl_diagnostic_contract(reopened)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def pbl_diagnostic_output_is_current(
    level1_path: str | Path,
    output_path: str | Path,
    pbl_config: PblDiagnosticConfig,
    config: Mapping[str, Any],
) -> bool:
    """Return whether an existing ``*_L1_pbl.nc`` matches source L1 and recipe."""
    target = Path(output_path)
    if not target.is_file():
        return False
    expected_json = json.dumps(asdict(pbl_config), sort_keys=True)
    try:
        l1_sha = file_sha256(level1_path)
        with xr.open_dataset(target, cache=False) as existing:
            validate_pbl_diagnostic_contract(existing)
            if str(existing.attrs.get("source_level1_sha256", "")).strip() != l1_sha:
                return False
            if str(existing.attrs.get("pbl_diagnostic_schema_version", "")).strip() != LEVEL1_PBL_DIAGNOSTIC_SCHEMA_VERSION:
                return False
            if str(existing.attrs.get("pbl_diagnostic_method_version", "")).strip() != LEVEL1_PBL_DIAGNOSTIC_METHOD_VERSION:
                return False
            if str(existing.attrs.get("pbl_diagnostic_configuration_json", "")).strip() != expected_json:
                return False
            channel = str(existing.attrs.get("pbl_reference_channel", "")).strip()
        if pbl_config.generate_figure and channel:
            from milgrau.viz.quicklooks import channel_file_token
            from milgrau.viz.style import get_output_settings

            output_format, _dpi = get_output_settings(dict(config))
            prefix = target.name[: -len("_L1_pbl.nc")]
            fig_path = pbl_diagnostic_figure_path(
                target.parent / "figures", prefix, channel_file_token(channel), output_format
            )
            if not fig_path.is_file():
                return False
        return True
    except Exception:
        return False


def run_level1_pbl_diagnostic(
    level1_path: str | Path,
    config: Mapping[str, Any],
    logger: logging.Logger | None = None,
    *,
    output_dir: str | Path | None = None,
    root_dir: str | Path | None = None,
) -> ExecutionResult:
    """Run the opt-in Level 1 PBL diagnostic and optional comparison figure."""
    started_at = time.perf_counter()
    path = Path(level1_path)
    session_id = logging_session_id(path)
    log = bind_log_context(
        logger or logging.getLogger("milgrau.level1.pbl_diagnostic"),
        stage="pbl_diag",
        session_id=session_id,
    )
    pbl_config = resolve_pbl_diagnostic_config(config)
    if not pbl_config.enabled:
        return ExecutionResult.skipped(
            "level1.pbl_diagnostic",
            "Level 1 PBL diagnostic disabled by configuration",
            input_path=path,
            metadata={"pipeline": "L1", "session_id": session_id},
        )

    out_path = level1_pbl_diagnostic_output_path(path, output_dir=output_dir)
    incremental = bool(config.get("processing", {}).get("incremental", False))
    if incremental and pbl_diagnostic_output_is_current(path, out_path, pbl_config, config):
        return ExecutionResult.skipped(
            "level1.pbl_diagnostic",
            f"Current {out_path.name}",
            input_path=path,
            output_path=out_path,
            duration_seconds=time.perf_counter() - started_at,
            metadata={"pipeline": "L1", "session_id": session_id},
        )

    root = Path.cwd() if root_dir is None else Path(root_dir)
    try:
        l1_sha = file_sha256(path)
        with xr.open_dataset(path, cache=False) as ds_l1:
            validate_level1_contract(ds_l1)
            source_attrs = dict(ds_l1.attrs)
            ds_pbl = compute_level1_pbl_diagnostic(
                ds_l1,
                pbl_config,
                source_level1_path=path,
                source_level1_sha256=l1_sha,
            )
        write_pbl_diagnostic_netcdf(ds_pbl, out_path, config=config, source_attrs=source_attrs)

        fig_path_str = ""
        if pbl_config.generate_figure:
            from milgrau.viz.pbl import plot_pbl_diagnostic

            prefix = out_path.name[: -len("_L1_pbl.nc")]
            fig_path = plot_pbl_diagnostic(
                ds_pbl,
                output_folder=out_path.parent / "figures",
                file_name_prefix=prefix,
                config=dict(config),
                root_dir=root,
            )
            fig_path_str = str(fig_path)

        pbl_vals = ds_pbl["pbl_height_km"].values
        fin = pbl_vals[np.isfinite(pbl_vals)]
        med_km = float(np.median(fin)) if fin.size else float("nan")
        iqr_km = float(np.percentile(fin, 75) - np.percentile(fin, 25)) if fin.size >= 4 else float("nan")
        channel = str(ds_pbl.attrs["pbl_reference_channel"])
        log.info(
            "pbl diagnostic complete | ch=%s med=%.2f km iqr=%.2f km valid=%d/%d",
            channel,
            med_km,
            iqr_km,
            int(fin.size),
            int(pbl_vals.size),
        )
        return ExecutionResult.success(
            "level1.pbl_diagnostic",
            f"Generated {out_path.name}",
            input_path=path,
            output_path=out_path,
            duration_seconds=time.perf_counter() - started_at,
            metadata={
                "pipeline": "L1",
                "session_id": session_id,
                "channel": channel,
                "profiles": int(pbl_vals.size),
                "valid_profiles": int(fin.size),
                "median_pbl_km": round(med_km, 3) if np.isfinite(med_km) else -1.0,
                "iqr_pbl_km": round(iqr_km, 3) if np.isfinite(iqr_km) else -1.0,
                "figure": fig_path_str,
            },
        )
    except Exception as exc:
        log.warning("pbl diagnostic failed: %s", exc)
        return ExecutionResult.failure(
            "level1.pbl_diagnostic",
            f"Level 1 PBL diagnostic failed: {exc}",
            fatal=False,
            input_path=path,
            output_path=out_path,
            cause=exc,
            include_traceback=True,
            duration_seconds=time.perf_counter() - started_at,
            metadata={"pipeline": "L1", "session_id": session_id},
        )


__all__ = [
    "PBL_BIT_CLOUD_CAPPED",
    "PBL_BIT_ELEVATED_LAYER_PRESENT",
    "PBL_BIT_LOW_CONFIDENCE",
    "PBL_BIT_MISSING_SIGNAL",
    "PBL_BIT_NEAR_LOWER_BOUND",
    "PBL_BIT_NEAR_UPPER_BOUND",
    "PblDiagnosticConfig",
    "PblDiagnosticConfigurationError",
    "PblDiagnosticInputError",
    "candidate_pbl_diagnostic_recipe",
    "compute_level1_pbl_diagnostic",
    "pbl_diagnostic_output_is_current",
    "resolve_pbl_diagnostic_config",
    "run_level1_pbl_diagnostic",
    "validate_pbl_diagnostic_contract",
    "write_pbl_diagnostic_netcdf",
]
