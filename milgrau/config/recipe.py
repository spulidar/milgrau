"""Effective stage-recipe inspection and option-to-consumer registry (A05)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from milgrau.level0.config import resolve_level0_config
from milgrau.level1.config import resolve_level1_config
from milgrau.level2.config import (
    get_block_average_minutes,
    get_cloud_screening_config,
    get_gluing_config,
    get_kfs_config,
    get_molecular_fit_config,
    get_wavelengths_to_process,
    incremental_enabled,
)
from milgrau.level2.level2_dataset import get_retrieval_config
from milgrau.viz.config import resolve_visualization_config

STAGE_CONFIG_CONSUMERS: Mapping[str, tuple[str, ...]] = {
    "level0": (
        "directories.{raw_data,processed_data,log_dir}",
        "processing.{spurious_extensions,raw_scan_ignore_dirs,quarantine_dir}",
        "level0.{acquisition_qa,session,solar_regime,dark_current,surface_weather}",
    ),
    "level1": (
        "level1.{background,photon_counting,pbl,missing_channel_calibration,atmosphere}",
    ),
    "level2": (
        "processing.incremental",
        "inversion.{wavelengths_to_process,block_average_minutes,kfs_mode,"
        "monte_carlo_iterations,random_seed,beta_ref_relative_std,aerosol_ref_fraction,"
        "min_lidar_ratio_sr,allow_negative_aerosol,gluing,molecular_fit,"
        "cloud_screening,retrieval,lidar_ratios_sr,lidar_ratio_std_sr}",
    ),
    "visualization": (
        "visualization.{output_format,dpi,altitude_ranges_km,channels_to_plot,quicklook}",
    ),
}


def effective_stage_recipe(stage: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the validated, effective recipe consumed by one MILGRAU stage.

    Unlike raw YAML dictionaries, every value returned here has passed the
    stage's strict resolver with zero hidden scientific defaults.
    """
    normalized = str(stage).strip().lower()
    if normalized == "level0":
        return asdict(resolve_level0_config(config))
    if normalized == "level1":
        return asdict(resolve_level1_config(config))
    if normalized == "level2":
        wavelengths = get_wavelengths_to_process(config)
        retrieval = asdict(get_retrieval_config(config))
        return {
            "incremental": incremental_enabled(config),
            "wavelengths_to_process": wavelengths,
            "block_average_minutes": get_block_average_minutes(config),
            "kfs": get_kfs_config(config),
            "gluing": get_gluing_config(config),
            "molecular_fit": get_molecular_fit_config(config),
            "cloud_screening": get_cloud_screening_config(config),
            "retrieval": retrieval,
        }
    if normalized == "visualization":
        return asdict(resolve_visualization_config(config))
    raise ValueError(
        f"Unknown stage {stage!r}; expected one of {sorted(STAGE_CONFIG_CONSUMERS)}."
    )


__all__ = ["STAGE_CONFIG_CONSUMERS", "effective_stage_recipe"]
