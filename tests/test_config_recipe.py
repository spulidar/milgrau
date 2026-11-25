"""Tests for consolidated config validators and effective stage recipes (A05)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from milgrau.config.loader import load_config
from milgrau.config.recipe import STAGE_CONFIG_CONSUMERS, effective_stage_recipe
from milgrau.level0.config import Level0ConfigurationError
from milgrau.level1.config import Level1ConfigurationError
from milgrau.level2.config import Level2ConfigurationError
from milgrau.level2.high_column import DEFAULT_PATH_START_ALTITUDE_M
from milgrau.viz.config import VisualizationConfigurationError


def _repo_config() -> dict:
    root = Path(__file__).resolve().parents[1]
    return load_config(root / "config.yaml", root / "station.yaml")


def test_a05_effective_stage_recipe_resolves_all_stages() -> None:
    config = _repo_config()
    for stage in STAGE_CONFIG_CONSUMERS:
        recipe = effective_stage_recipe(stage, config)
        assert isinstance(recipe, dict) and recipe

    l2_recipe = effective_stage_recipe("level2", config)
    assert l2_recipe["retrieval"]["path_start_altitude_m"] == DEFAULT_PATH_START_ALTITUDE_M
    assert l2_recipe["kfs"]["kfs_mode"] == "two_sided"

    with pytest.raises(ValueError, match="Unknown stage"):
        effective_stage_recipe("unknown_stage", config)


def test_a05_consolidated_validators_preserve_stage_error_classes_and_strictness() -> None:
    base = _repo_config()

    bad_l0 = deepcopy(base)
    bad_l0["level0"]["unexpected_key"] = 1
    with pytest.raises(Level0ConfigurationError, match="unknown"):
        effective_stage_recipe("level0", bad_l0)

    bad_l1 = deepcopy(base)
    bad_l1["level1"]["background"]["outlier_sigma"] = True
    with pytest.raises(Level1ConfigurationError, match="finite number"):
        effective_stage_recipe("level1", bad_l1)

    bad_l2 = deepcopy(base)
    del bad_l2["inversion"]["gluing"]["window_length_bins"]
    with pytest.raises(Level2ConfigurationError, match="window_length_bins"):
        effective_stage_recipe("level2", bad_l2)

    bad_viz = deepcopy(base)
    bad_viz["visualization"]["dpi"] = 0
    with pytest.raises(VisualizationConfigurationError, match="positive integer"):
        effective_stage_recipe("visualization", bad_viz)
