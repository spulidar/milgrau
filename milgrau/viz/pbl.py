"""Level 1 PBL diagnostic comparison plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.colors import LogNorm
import matplotlib.dates as mdates
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from milgrau.io.paths import pbl_diagnostic_figure_path
from milgrau.level1.diagnostics_common import (
    PBL_BIT_CLOUD_CAPPED,
    PBL_BIT_ELEVATED_LAYER_PRESENT,
    PBL_BIT_LOW_CONFIDENCE,
    PBL_BIT_MISSING_SIGNAL,
    PBL_BIT_NEAR_LOWER_BOUND,
)
from milgrau.viz.cloud_mask import _save_figure_atomic
from milgrau.viz.config import resolve_visualization_config
from milgrau.viz.quicklooks import (
    _insert_time_gap_markers,
    _single_profile_display_context,
    channel_file_token,
    extract_datetime_strings,
    format_channel_name,
)
from milgrau.viz.style import add_footer_and_logos, get_output_settings


def _pbl_log_bounds(rcs_pos: np.ndarray, altitude_km: np.ndarray) -> tuple[float, float] | None:
    alt_mask = (altitude_km >= 0.3) & (altitude_km <= 5.0)
    sample = rcs_pos[:, alt_mask] if alt_mask.any() else rcs_pos
    finite = sample[np.isfinite(sample) & (sample > 0.0)]
    if finite.size == 0:
        finite = rcs_pos[np.isfinite(rcs_pos) & (rcs_pos > 0.0)]
    if finite.size == 0:
        return None
    v_min, v_max = np.percentile(finite, [5.0, 99.5])
    if not (np.isfinite(v_min) and np.isfinite(v_max) and v_min > 0.0 and v_max > v_min):
        v_min, v_max = float(np.min(finite)), float(np.max(finite))
    if not (np.isfinite(v_min) and np.isfinite(v_max) and v_min > 0.0 and v_max > v_min):
        return None
    return float(v_min), float(v_max)


def plot_pbl_diagnostic(
    ds_pbl: xr.Dataset,
    *,
    output_folder: str | Path,
    file_name_prefix: str,
    config: dict[str, Any],
    root_dir: str | Path,
    max_altitude_km: float = 5.0,
) -> Path:
    """Render a 3-panel Level 1 PBL diagnostic comparison figure (0–5 km AGL)."""
    resolved = resolve_visualization_config(config)
    output_format, dpi = get_output_settings(config)
    date_title, _ = extract_datetime_strings(ds_pbl)
    channel_name = str(ds_pbl.attrs.get("pbl_reference_channel", "532.AN"))
    pretty_channel = format_channel_name(channel_name)

    times = pd.to_datetime(ds_pbl["time"].values)
    altitude_km = np.asarray(ds_pbl["altitude"].values, dtype=np.float64) / 1000.0
    rcs_da = xr.DataArray(
        np.asarray(ds_pbl["rebinned_range_corrected_signal"].values, dtype=np.float64),
        dims=("time", "altitude"),
        coords={"time": times.to_numpy(dtype="datetime64[ns]"), "altitude": altitude_km},
    )
    rcs_disp = _single_profile_display_context(_insert_time_gap_markers(rcs_da, config))
    rcs_vals = np.asarray(rcs_disp.values, dtype=np.float64)
    rcs_pos = np.where(rcs_vals > 0.0, rcs_vals, np.nan)
    t_disp = mdates.date2num(pd.to_datetime(rcs_disp["time"].values).to_pydatetime())
    t_obs = mdates.date2num(times.to_pydatetime())

    tracked_km = np.asarray(ds_pbl["pbl_height_km"].values, dtype=np.float64)
    secondary_km = np.asarray(ds_pbl["pbl_secondary_layer_km"].values, dtype=np.float64)
    legacy_km = np.asarray(ds_pbl["pbl_legacy_gradient_km"].values, dtype=np.float64)
    wct_score = np.asarray(ds_pbl["pbl_wct_score"].values, dtype=np.float64)
    flags = np.asarray(ds_pbl["pbl_quality_flags"].values, dtype=np.uint8)
    solar = np.asarray(ds_pbl["solar_regime"].values).astype(str)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 9.5),
        sharex=True,
        gridspec_kw={"height_ratios": [4.2, 1.3, 0.65]},
    )

    cmap = plt.get_cmap(resolved.quicklook.colormap).with_extremes(
        bad=resolved.quicklook.missing_data_color
    )
    bounds = _pbl_log_bounds(rcs_pos, altitude_km)
    if bounds is not None:
        mesh = axes[0].pcolormesh(
            t_disp,
            altitude_km,
            rcs_pos.T,
            norm=LogNorm(vmin=bounds[0], vmax=bounds[1]),
            cmap=cmap,
            shading="nearest",
            rasterized=True,
        )
    else:
        mesh = axes[0].pcolormesh(
            t_disp,
            altitude_km,
            rcs_vals.T,
            cmap=cmap,
            shading="nearest",
            rasterized=True,
        )
    axes[0].set_facecolor(resolved.quicklook.missing_data_color)
    fig.subplots_adjust(left=0.08, right=0.89, top=0.84, bottom=0.12, hspace=0.28)
    pos0 = axes[0].get_position()
    cax = fig.add_axes([0.905, pos0.y0, 0.015, pos0.height])
    fig.colorbar(mesh, cax=cax, label="RCS [a.u.] (log)")

    # Overlay legacy PBL, tracked WCT PBL, secondary layer, and optional radiosonde QA
    if np.isfinite(legacy_km).any():
        axes[0].plot(
            t_obs,
            legacy_km,
            "o",
            color="#e377c2",
            markeredgecolor="#4a0033",
            markeredgewidth=0.4,
            markersize=3.6,
            alpha=0.85,
            label="Legacy gradient PBL (532.AN)",
        )
    if np.isfinite(secondary_km).any():
        axes[0].plot(
            t_obs,
            secondary_km,
            "o",
            color="#00e5ff",
            markeredgecolor="#00363d",
            markeredgewidth=0.4,
            markersize=3.4,
            alpha=0.9,
            label="Elevated / residual layer",
        )
    if np.isfinite(tracked_km).any():
        axes[0].plot(
            t_obs,
            tracked_km,
            "-",
            color="white",
            linewidth=2.0,
            path_effects=[pe.Stroke(linewidth=4.0, foreground="black"), pe.Normal()],
            label=f"Tracked WCT PBL ({pretty_channel})",
        )

    sonde_parcel = float(ds_pbl.attrs.get("radiosonde_pbl_parcel_km", np.nan))
    sonde_theta = float(ds_pbl.attrs.get("radiosonde_pbl_theta_grad_km", np.nan))
    sonde_dt = float(ds_pbl.attrs.get("radiosonde_qa_time_delta_hours", np.nan))
    sonde_matched = int(ds_pbl.attrs.get("radiosonde_qa_temporally_matched", 0)) == 1
    dt_txt = f"Δt={sonde_dt:+.1f}h" if np.isfinite(sonde_dt) else "Δt=n/a"
    match_txt = "matched" if sonde_matched else "offset"
    if np.isfinite(sonde_parcel) and 0.0 < sonde_parcel <= max_altitude_km:
        axes[0].axhline(
            sonde_parcel,
            color="#ffd700",
            linestyle="--" if sonde_matched else ":",
            linewidth=1.8,
            path_effects=[pe.Stroke(linewidth=3.0, foreground="#332900"), pe.Normal()],
            label=f"Sonde parcel ({sonde_parcel:.2f} km, {dt_txt}, {match_txt})",
        )
    if np.isfinite(sonde_theta) and 0.0 < sonde_theta <= max_altitude_km:
        axes[0].axhline(
            sonde_theta,
            color="#ff9800",
            linestyle="-." if sonde_matched else ":",
            linewidth=1.6,
            path_effects=[pe.Stroke(linewidth=2.8, foreground="#331e00"), pe.Normal()],
            label=f"Sonde max dθ/dz ({sonde_theta:.2f} km, {dt_txt})",
        )

    axes[0].set_ylim(0.0, max_altitude_km)
    axes[0].set_ylabel("Altitude (km a.g.l.)", fontweight="bold")
    fig.suptitle(
        f"Level 1 PBL Diagnostic (WCT + Tracking) — {pretty_channel}\n{file_name_prefix} ({date_title})",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=9.2,
        frameon=True,
        facecolor="#f7f7f7",
        edgecolor="#555555",
        markerscale=1.4,
    )

    # Panel 2: WCT confidence score
    fin_w = np.isfinite(wct_score)
    if fin_w.any():
        axes[1].plot(t_obs[fin_w], wct_score[fin_w], "-k", linewidth=1.3, label="WCT confidence")
    axes[1].axhline(0.15, color="#d62728", linestyle="--", linewidth=1.1, label="Low-confidence guide (0.15)")
    axes[1].set_ylabel("WCT score", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(
        loc="upper right",
        fontsize=9.0,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#555555",
    )

    # Panel 3: quality & regime strip (cloud-capped prioritized ahead of low_confidence)
    palette = {
        "ok_day": "#2ca02c",
        "ok_night": "#1f77b4",
        "elevated": "#17becf",
        "cloud_capped": "#ff7f0e",
        "near_lower": "#bcbd22",
        "low_conf": "#d62728",
        "missing": "#8c8c8c",
    }
    for idx in range(len(t_obs)):
        f = int(flags[idx])
        if (f & PBL_BIT_MISSING_SIGNAL) != 0:
            color = palette["missing"]
        elif (f & PBL_BIT_CLOUD_CAPPED) != 0:
            color = palette["cloud_capped"]
        elif (f & PBL_BIT_LOW_CONFIDENCE) != 0:
            color = palette["low_conf"]
        elif (f & PBL_BIT_NEAR_LOWER_BOUND) != 0:
            color = palette["near_lower"]
        elif (f & PBL_BIT_ELEVATED_LAYER_PRESENT) != 0:
            color = palette["elevated"]
        elif solar[idx] == "day":
            color = palette["ok_day"]
        else:
            color = palette["ok_night"]
        axes[2].axvline(t_obs[idx], color=color, linewidth=2.0)

    axes[2].set_yticks([])
    axes[2].set_xlabel("Time (UTC)", fontweight="bold")
    axes[2].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=9))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    handles = [
        Patch(facecolor=palette["ok_day"], label="Tracked (day)"),
        Patch(facecolor=palette["ok_night"], label="Tracked (night)"),
        Patch(facecolor=palette["elevated"], label="Elevated layer above"),
        Patch(facecolor=palette["cloud_capped"], label="Cloud-capped (LCL)"),
        Patch(facecolor=palette["near_lower"], label="Near overlap (<0.65 km)"),
        Patch(facecolor=palette["low_conf"], label="Low confidence"),
        Patch(facecolor=palette["missing"], label="Missing"),
    ]
    axes[2].legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=len(handles),
        fontsize=8.6,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
    )

    add_footer_and_logos(fig, root_dir, config=config)
    out_path = pbl_diagnostic_figure_path(
        output_folder,
        file_name_prefix,
        channel_file_token(channel_name),
        output_format,
    )
    return _save_figure_atomic(fig, out_path, dpi=dpi)


__all__ = ["plot_pbl_diagnostic"]
