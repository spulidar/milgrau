"""Level 1 cloud-mask diagnostic and quicklook-aligned plotting utilities.

Replaces hardcoded machine paths from the prototype scripts with MILGRAU
configuration, provenance-aware titles, atomic figure saving, and shared
quicklook axis geometry from :mod:`milgrau.viz.quicklooks`.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

from matplotlib.colors import ListedColormap, LogNorm
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from milgrau.io.paths import (
    cloud_mask_diagnostic_figure_path,
    cloud_mask_quicklook_figure_path,
)
from milgrau.level1.diagnostics_common import (
    BIT_MISSING_RCS,
    BIT_SATURATED_PC,
    CLOUD_AEROSOL_OR_PBL,
    CLOUD_DETECTED,
    OPACITY_INDETERMINATE,
    REASON_DILATED_NEIGHBOR,
    REASON_UNSCREENED_PROFILE,
)
from milgrau.viz.config import resolve_visualization_config
from milgrau.viz.quicklooks import (
    QUICKLOOK_FIGSIZE,
    QUICKLOOK_GRIDSPEC_WIDTH_RATIOS,
    QUICKLOOK_GRIDSPEC_WSPACE,
    QUICKLOOK_SUBPLOTS_ADJUST,
    _insert_time_gap_markers,
    _single_profile_display_context,
    channel_file_token,
    extract_datetime_strings,
    format_channel_name,
    quicklook_lower_altitude_km,
    quicklook_time_axis_limits,
)
from milgrau.viz.style import add_footer_and_logos, get_output_settings


def _save_figure_atomic(fig: Any, out_path: str | Path, dpi: int) -> Path:
    """Save a figure atomically via temp file + rename and close it."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.",
        suffix=target.suffix,
        dir=target.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, dpi=dpi)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        plt.close(fig)
    return target


def _safe_log_bounds(rcs_pos: np.ndarray, altitude_km: np.ndarray) -> tuple[float, float] | None:
    alt_mask = altitude_km > 1.0
    sample = rcs_pos[:, alt_mask] if alt_mask.any() else rcs_pos
    finite = sample[np.isfinite(sample) & (sample > 0.0)]
    if finite.size == 0:
        finite = rcs_pos[np.isfinite(rcs_pos) & (rcs_pos > 0.0)]
    if finite.size == 0:
        return None
    v_min, v_max = np.percentile(finite, [2.0, 99.5])
    if not (np.isfinite(v_min) and np.isfinite(v_max) and v_min > 0.0 and v_max > v_min):
        v_min = float(np.min(finite))
        v_max = float(np.max(finite))
    if not (np.isfinite(v_min) and np.isfinite(v_max) and v_min > 0.0 and v_max > v_min):
        return None
    return float(v_min), float(v_max)


def plot_cloud_mask_diagnostic(
    ds_mask: xr.Dataset,
    *,
    output_folder: str | Path,
    file_name_prefix: str,
    config: dict[str, Any],
    root_dir: str | Path,
    opaque_threshold: float = 0.30,
) -> Path:
    """Render the 3-panel Level 1 cloud-mask and opacity diagnostic figure."""
    resolved = resolve_visualization_config(config)
    output_format, dpi = get_output_settings(config)
    date_title, _ = extract_datetime_strings(ds_mask)
    channel_name = str(ds_mask.attrs.get("cloud_mask_channel", "532.PC"))
    pretty_channel = format_channel_name(channel_name)

    times = pd.to_datetime(ds_mask["time"].values)
    altitude_km = np.asarray(ds_mask["altitude"].values, dtype=np.float64) / 1000.0
    rcs_da = xr.DataArray(
        np.asarray(ds_mask["rebinned_range_corrected_signal"].values, dtype=np.float64),
        dims=("time", "altitude"),
        coords={"time": times.to_numpy(dtype="datetime64[ns]"), "altitude": altitude_km},
    )
    rcs_display = _single_profile_display_context(_insert_time_gap_markers(rcs_da, config))
    rcs_vals = np.asarray(rcs_display.values, dtype=np.float64)
    rcs_pos = np.where(rcs_vals > 0.0, rcs_vals, np.nan)
    t_disp = mdates.date2num(pd.to_datetime(rcs_display["time"].values).to_pydatetime())
    t_obs = mdates.date2num(times.to_pydatetime())

    mask_vals = np.asarray(ds_mask["cloud_mask"].values, dtype=np.int8)
    cloud_bool = mask_vals == CLOUD_DETECTED
    aerosol_bool = mask_vals == CLOUD_AEROSOL_OR_PBL
    cpt_agl_km = np.asarray(ds_mask["tropopause_cpt_agl_m"].values, dtype=np.float64) / 1000.0
    ceiling_km = np.asarray(ds_mask["tropopause_search_ceiling_m"].values, dtype=np.float64) / 1000.0
    frac = np.asarray(ds_mask["opacity_signal_ratio"].values, dtype=np.float64)
    opacity_state = np.asarray(ds_mask["opacity_state"].values, dtype=np.int8)
    solar = np.asarray(ds_mask["solar_regime"].values).astype(str)
    has_high = np.asarray(ds_mask["profile_has_high_cloud"].values, dtype=np.int8) == 1
    is_opaque = np.asarray(ds_mask["profile_is_opaque"].values, dtype=np.int8) == 1
    has_low = np.asarray(ds_mask["profile_has_low_cloud_only"].values, dtype=np.int8) == 1
    excluded = np.asarray(ds_mask["profile_excluded"].values, dtype=np.int8) == 1
    reason = np.asarray(ds_mask["profile_exclusion_reason"].values, dtype=np.uint8)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [4.0, 1.4, 0.7]},
    )

    cmap = plt.get_cmap(resolved.quicklook.colormap).with_extremes(
        bad=resolved.quicklook.missing_data_color
    )
    bounds = _safe_log_bounds(rcs_pos, altitude_km)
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
    # Place colorbar in an explicit axes outside the shared 3-panel column so
    # panels 0, 1 and 2 keep identical horizontal alignment.
    fig.subplots_adjust(left=0.08, right=0.89, top=0.85, bottom=0.12, hspace=0.28)
    pos0 = axes[0].get_position()
    cax = fig.add_axes([0.905, pos0.y0, 0.015, pos0.height])
    fig.colorbar(mesh, cax=cax, label="RCS [a.u.] (log)")

    i_prof, i_bin = np.nonzero(cloud_bool)
    if i_prof.size > 0:
        axes[0].plot(t_obs[i_prof], altitude_km[i_bin], ".k", markersize=2.0, label="Detected cloud")
    a_prof, a_bin = np.nonzero(aerosol_bool)
    if a_prof.size > 0:
        axes[0].plot(
            t_obs[a_prof],
            altitude_km[a_bin],
            "+",
            color="#5c3317",
            markersize=2.4,
            alpha=0.8,
            label="Aerosol / PBL (not cloud)",
        )
    axes[0].plot(
        t_obs,
        cpt_agl_km,
        "w--",
        linewidth=1.5,
        path_effects=[pe.Stroke(linewidth=2.8, foreground="black"), pe.Normal()],
        label="Tropopause CPT (AGL)",
    )
    axes[0].plot(
        t_obs,
        ceiling_km,
        "w:",
        linewidth=1.3,
        path_effects=[pe.Stroke(linewidth=2.4, foreground="black"), pe.Normal()],
        label="Search ceiling",
    )
    axes[0].set_ylabel("Altitude (km a.g.l.)", fontweight="bold")
    fig.suptitle(
        f"Level 1 Cloud-Mask Diagnostic — {pretty_channel}\n{file_name_prefix} ({date_title})",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4 if a_prof.size > 0 else 3,
        fontsize=9.0,
        frameon=True,
        facecolor="#f7f7f7",
        edgecolor="#555555",
        markerscale=2.2,
    )

    # Panel 2: high-altitude opacity signal ratio
    finite_frac = np.isfinite(frac)
    if finite_frac.any():
        axes[1].plot(t_obs[finite_frac], frac[finite_frac], ".k", markersize=3, label="Opacity ratio")
    indeterminate = opacity_state == OPACITY_INDETERMINATE
    if indeterminate.any():
        axes[1].plot(
            t_obs[indeterminate],
            np.zeros(int(np.count_nonzero(indeterminate)), dtype=np.float64),
            "x",
            color="#888888",
            markersize=4,
            label="Indeterminate (low SNR / ref)",
        )
    axes[1].axhline(opaque_threshold, color="#d62728", linestyle="--", linewidth=1.2, label="Opaque threshold")
    ymax = 1.5
    if finite_frac.any():
        ymax = max(1.5, min(3.0, float(np.nanpercentile(frac[finite_frac], 98)) * 1.15))
    axes[1].set_ylim(-0.05, ymax)
    axes[1].set_ylabel("Opacity ratio", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(
        loc="upper right",
        fontsize=9.0,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#555555",
    )

    # Panel 3: per-profile decision strip (keeping solar regime visible and explicit)
    palette = {
        "clean_night": "#2ca02c",
        "clean_day": "#a1d99b",
        "low_kept": "#6baed6",
        "high_cloud": "#ff7f0e",
        "opaque": "#d62728",
        "dilated": "#9467bd",
        "unscreened": "#8c8c8c",
    }
    for idx in range(len(t_obs)):
        if (reason[idx] & REASON_UNSCREENED_PROFILE) != 0:
            color = palette["unscreened"]
        elif is_opaque[idx]:
            color = palette["opaque"]
        elif has_high[idx]:
            color = palette["high_cloud"]
        elif excluded[idx] and (reason[idx] & REASON_DILATED_NEIGHBOR) != 0:
            color = palette["dilated"]
        elif excluded[idx]:
            color = palette["opaque"]
        elif has_low[idx]:
            color = palette["low_kept"]
        elif solar[idx] == "night":
            color = palette["clean_night"]
        else:
            color = palette["clean_day"]
        axes[2].axvline(t_obs[idx], color=color, linewidth=2.0)

    axes[2].set_yticks([])
    axes[2].set_xlabel("Time (UTC)", fontweight="bold")
    axes[2].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=9))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    legend_handles = [
        Patch(facecolor=palette["clean_night"], label="Clean (night)"),
        Patch(facecolor=palette["clean_day"], label="Clean (day)"),
        Patch(facecolor=palette["low_kept"], label="Low cloud (kept)"),
        Patch(facecolor=palette["high_cloud"], label="High cloud"),
        Patch(facecolor=palette["opaque"], label="Opaque"),
        Patch(facecolor=palette["dilated"], label="Dilated neighbor"),
        Patch(facecolor=palette["unscreened"], label="Unscreened"),
    ]
    axes[2].legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=len(legend_handles),
        fontsize=8.6,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
    )

    add_footer_and_logos(fig, root_dir, config=config)

    out_path = cloud_mask_diagnostic_figure_path(
        output_folder,
        file_name_prefix,
        channel_file_token(channel_name),
        output_format,
    )
    return _save_figure_atomic(fig, out_path, dpi=dpi)


def plot_cloud_mask_quicklook(
    ds_mask: xr.Dataset,
    *,
    output_folder: str | Path,
    file_name_prefix: str,
    config: dict[str, Any],
    root_dir: str | Path,
    max_altitude_km: float | None = None,
    time_range_utc: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> Path:
    """Render a cloud-mask heatmap aligned pixel-for-pixel with ``plot_quicklook``."""
    resolved = resolve_visualization_config(config)
    output_format, dpi = get_output_settings(config)
    date_title, _ = extract_datetime_strings(ds_mask)
    channel_name = str(ds_mask.attrs.get("cloud_mask_channel", "532.PC"))
    pretty_channel = format_channel_name(channel_name)

    max_alt = float(max(resolved.altitude_ranges_km) if max_altitude_km is None else max_altitude_km)
    lower_alt = quicklook_lower_altitude_km(channel_name)

    times = pd.to_datetime(ds_mask["time"].values)
    altitude_km = np.asarray(ds_mask["altitude"].values, dtype=np.float64) / 1000.0
    cloud_raw = np.asarray(ds_mask["cloud_mask"].values, dtype=np.int8)
    flags = np.asarray(ds_mask["cloud_detection_quality_flags"].values, dtype=np.uint8)
    missing_obs = (flags & (BIT_MISSING_RCS | BIT_SATURATED_PC)) != 0

    # 1.0 = detected cloud (white), 0.0 = non-cloud valid observation (deep blue),
    # NaN = missing/saturated observation or temporal gap (missing_data_color).
    image = np.where(missing_obs, np.nan, np.where(cloud_raw == CLOUD_DETECTED, 1.0, 0.0))
    mask_da = xr.DataArray(
        image.astype(np.float32),
        dims=("time", "altitude"),
        coords={"time": times.to_numpy(dtype="datetime64[ns]"), "altitude": altitude_km},
    )
    # Keep full temporal resolution so brief clouds are never dropped by decimation,
    # while matching the exact xlim produced by plot_quicklook.
    display = _single_profile_display_context(_insert_time_gap_markers(mask_da, config))
    t_all = mdates.date2num(pd.to_datetime(display["time"].values).to_pydatetime())
    t_start, t_end = quicklook_time_axis_limits(
        ds_mask["time"].values,
        config,
        time_range_utc=time_range_utc,
    )

    fig = plt.figure(figsize=QUICKLOOK_FIGSIZE)
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=list(QUICKLOOK_GRIDSPEC_WIDTH_RATIOS),
        wspace=QUICKLOOK_GRIDSPEC_WSPACE,
    )
    ax0 = plt.subplot(gs[0])
    cmap = ListedColormap(["#08306b", "#ffffff"]).with_extremes(
        bad=resolved.quicklook.missing_data_color
    )
    ax0.pcolormesh(
        t_all,
        altitude_km,
        np.asarray(display.values, dtype=np.float64).T,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        shading="nearest",
        rasterized=True,
    )
    ax0.set_facecolor(resolved.quicklook.missing_data_color)
    ax0.set_xlim(t_start, t_end)
    ax0.set_ylim(lower_alt, max_alt)
    ax0.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=9))
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    atm_label = str(ds_mask.attrs.get("thermodynamic_sources_present", "")).strip()
    atm_suffix = f" [{atm_label}]" if atm_label else ""
    ax0.set_title(
        f"Cloud Mask at {pretty_channel} (0 - {max_alt:g} km){atm_suffix}\n{date_title}",
        fontsize=15,
        fontweight="bold",
        loc="center",
    )
    ax0.set_xlabel("Time (UTC)", fontsize=13, fontweight="bold")
    ax0.set_ylabel("Altitude (km a.g.l.)", fontsize=13, fontweight="bold")

    # Right-hand legend panel inside gs[1] so main axis box matches plot_quicklook exactly.
    ax1 = plt.subplot(gs[1], sharey=ax0)
    ax1.axis("off")
    handles = [
        Patch(facecolor="#ffffff", edgecolor="#333333", label="Cloud detected"),
        Patch(facecolor="#08306b", edgecolor="#333333", label="No cloud"),
        Patch(
            facecolor=resolved.quicklook.missing_data_color,
            edgecolor="#333333",
            label="Missing / gap",
        ),
    ]
    ax1.legend(handles=handles, loc="upper left", frameon=True, fontsize=10)

    plt.subplots_adjust(**QUICKLOOK_SUBPLOTS_ADJUST)
    subtitle = None
    if time_range_utc is not None:
        start_utc, end_utc = time_range_utc
        subtitle = (
            f"UTC zoom: {start_utc.strftime('%Y-%m-%d %H:%M')}–"
            f"{end_utc.strftime('%H:%M')}"
        )
    add_footer_and_logos(fig, root_dir, subtitle=subtitle, config=config)

    out_path = cloud_mask_quicklook_figure_path(
        output_folder,
        file_name_prefix,
        channel_file_token(channel_name),
        max_alt,
        output_format,
    )
    return _save_figure_atomic(fig, out_path, dpi=dpi)


__all__ = ["plot_cloud_mask_diagnostic", "plot_cloud_mask_quicklook"]
