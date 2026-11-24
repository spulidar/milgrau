"""Tests for simple timestamp-based incremental reuse."""

from __future__ import annotations

import os
from pathlib import Path

from milgrau.incremental import output_is_current


def _set_mtime(path: Path, ns: int) -> None:
    os.utime(path, ns=(ns, ns))


def test_output_must_exist_and_be_nonempty(tmp_path: Path) -> None:
    source = tmp_path / "input.dat"
    source.write_text("input", encoding="utf-8")
    output = tmp_path / "output.dat"

    assert not output_is_current(output, [source], include_code=False)
    output.write_bytes(b"")
    assert not output_is_current(output, [source], include_code=False)


def test_newer_valid_output_is_current(tmp_path: Path) -> None:
    source = tmp_path / "input.dat"
    output = tmp_path / "output.dat"
    source.write_text("input", encoding="utf-8")
    output.write_text("output", encoding="utf-8")
    _set_mtime(source, 1_000_000_000)
    _set_mtime(output, 2_000_000_000)

    assert output_is_current(output, [source], include_code=False)


def test_newer_input_invalidates_output(tmp_path: Path) -> None:
    source = tmp_path / "input.dat"
    output = tmp_path / "output.dat"
    source.write_text("input", encoding="utf-8")
    output.write_text("output", encoding="utf-8")
    _set_mtime(output, 1_000_000_000)
    _set_mtime(source, 2_000_000_000)

    assert not output_is_current(output, [source], include_code=False)


def test_config_file_change_invalidates_output(tmp_path: Path) -> None:
    source = tmp_path / "input.dat"
    config_file = tmp_path / "config.yaml"
    output = tmp_path / "output.dat"
    source.write_text("input", encoding="utf-8")
    config_file.write_text("processing: {}", encoding="utf-8")
    output.write_text("output", encoding="utf-8")
    _set_mtime(source, 1_000_000_000)
    _set_mtime(output, 2_000_000_000)
    _set_mtime(config_file, 3_000_000_000)

    assert not output_is_current(
        output,
        [source],
        config={"_config_file": str(config_file)},
        include_code=False,
    )


def test_integrity_check_can_force_reprocessing(tmp_path: Path) -> None:
    source = tmp_path / "input.dat"
    output = tmp_path / "output.dat"
    source.write_text("input", encoding="utf-8")
    output.write_text("output", encoding="utf-8")
    _set_mtime(source, 1_000_000_000)
    _set_mtime(output, 2_000_000_000)

    assert not output_is_current(
        output,
        [source],
        integrity_check=lambda _path: False,
        include_code=False,
    )


def _write_fake_package(root: Path) -> None:
    files = {
        "level0/libids.py": "def run(): return 0\n",
        "level0/scc_staging.py": "def stage(): return 0\n",
        "level1/corrections.py": "def corr(): return 1\n",
        "level1/figures.py": "def fig1(): return 1\n",
        "level2/retrieval.py": "def inv(): return 2\n",
        "level2/figures.py": "def fig2(): return 2\n",
        "physics/solar.py": "def sol(): return 0\n",
        "viz/style.py": "DPI = 120\n",
        "explorer/app.py": "APP = True\n",
        "cli/lebear.py": "CLI = True\n",
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_stage_code_sha256_isolates_visual_cli_scc_and_unrelated_stages(tmp_path: Path) -> None:
    from milgrau.incremental import stage_code_sha256

    pkg = tmp_path / "pkg"
    _write_fake_package(pkg)
    stage_code_sha256.cache_clear()

    l0_before = stage_code_sha256("level0", pkg)
    l1_before = stage_code_sha256("level1", pkg)
    l2_before = stage_code_sha256("level2", pkg)

    # Touching & editing visual, explorer, CLI, figure, and SCC modules must not invalidate L0/L1/L2.
    (pkg / "viz/style.py").write_text("DPI = 300\n", encoding="utf-8")
    (pkg / "explorer/app.py").write_text("APP = False\n", encoding="utf-8")
    (pkg / "cli/lebear.py").write_text("CLI = False\n", encoding="utf-8")
    (pkg / "level0/scc_staging.py").write_text("def stage(): return 99\n", encoding="utf-8")
    (pkg / "level1/figures.py").write_text("def fig1(): return 99\n", encoding="utf-8")
    (pkg / "level2/figures.py").write_text("def fig2(): return 99\n", encoding="utf-8")
    _set_mtime(pkg / "level1/corrections.py", 9_000_000_000)
    stage_code_sha256.cache_clear()

    assert stage_code_sha256("level0", pkg) == l0_before
    assert stage_code_sha256("level1", pkg) == l1_before
    assert stage_code_sha256("level2", pkg) == l2_before

    # Editing Level 2 science invalidates Level 2 only.
    (pkg / "level2/retrieval.py").write_text("def inv(): return 22\n", encoding="utf-8")
    stage_code_sha256.cache_clear()
    assert stage_code_sha256("level0", pkg) == l0_before
    assert stage_code_sha256("level1", pkg) == l1_before
    assert stage_code_sha256("level2", pkg) != l2_before

    # Editing Level 1 science invalidates Level 1 only (not Level 0).
    (pkg / "level1/corrections.py").write_text("def corr(): return 11\n", encoding="utf-8")
    stage_code_sha256.cache_clear()
    assert stage_code_sha256("level0", pkg) == l0_before
    assert stage_code_sha256("level1", pkg) != l1_before


def test_stage_recipe_sha256_scopes_config_and_station_changes() -> None:
    from copy import deepcopy
    from milgrau.incremental import stage_recipe_sha256

    base = {
        "level0": {"acquisition_qa": {"laser_shot_min_tolerance": 1}},
        "level1": {"background": {"start_altitude_m": 29000.0}},
        "inversion": {"monte_carlo_iterations": 150},
        "visualization": {"dpi": 120},
        "scc": {"enabled": False},
        "_station_catalog": {
            "station": {
                "id": "spu",
                "lidar_ratio_climatology": {"monthly_sr": {"532": {"01": 58.11}}},
            },
            "calibrations": {"v1": {"channels": {"532.PC": {"deadtime_us": 0.0035}}}},
            "profiles": [{"id": "p1", "valid_from": "2020-01-01", "calibration_id": "v1"}],
        },
    }
    l0_base = stage_recipe_sha256("level0", base)
    l1_base = stage_recipe_sha256("level1", base)
    l2_base = stage_recipe_sha256("level2", base)

    # Visualization and SCC edits must not invalidate any scientific stage.
    viz_edited = deepcopy(base)
    viz_edited["visualization"]["dpi"] = 300
    viz_edited["scc"]["enabled"] = True
    assert stage_recipe_sha256("level0", viz_edited) == l0_base
    assert stage_recipe_sha256("level1", viz_edited) == l1_base
    assert stage_recipe_sha256("level2", viz_edited) == l2_base

    # Calibration edit invalidates Level 1, not Level 0 or Level 2 directly.
    cal_edited = deepcopy(base)
    cal_edited["_station_catalog"]["calibrations"]["v1"]["channels"]["532.PC"]["deadtime_us"] = 0.004
    assert stage_recipe_sha256("level0", cal_edited) == l0_base
    assert stage_recipe_sha256("level1", cal_edited) != l1_base
    assert stage_recipe_sha256("level2", cal_edited) == l2_base

    # Lidar ratio / inversion edit invalidates Level 2 only.
    lr_edited = deepcopy(base)
    lr_edited["_station_catalog"]["station"]["lidar_ratio_climatology"]["monthly_sr"]["532"]["01"] = 60.0
    assert stage_recipe_sha256("level0", lr_edited) == l0_base
    assert stage_recipe_sha256("level1", lr_edited) == l1_base
    assert stage_recipe_sha256("level2", lr_edited) != l2_base


def test_level1_stage_reuse_detects_preserved_mtime_byte_change_and_ignores_viz_edit(
    tmp_path: Path,
) -> None:
    import xarray as xr
    from milgrau.incremental import stage_provenance_attrs
    from milgrau.provenance import file_sha256, write_netcdf_provenance

    cfg_file = tmp_path / "config.yaml"
    station_file = tmp_path / "station.yaml"
    cfg_file.write_text("level1: {}\nvisualization:\n  dpi: 120\n", encoding="utf-8")
    station_file.write_text("station:\n  id: spu\n", encoding="utf-8")
    config = {
        "_config_file": str(cfg_file),
        "_station_config_path": str(station_file),
        "level1": {"background": {"start_altitude_m": 29000.0}},
        "visualization": {"dpi": 120},
        "_station_catalog": {"station": {"id": "spu"}, "calibrations": {}, "profiles": []},
    }

    l0 = tmp_path / "spu_20250101-0000Z_20250101-0100Z_L0.nc"
    l1 = tmp_path / "spu_20250101-0000Z_20250101-0100Z_L1.nc"
    xr.Dataset(attrs={"tag": "v1"}).to_netcdf(l0)
    xr.Dataset(attrs={"tag": "l1"}).to_netcdf(l1)
    write_netcdf_provenance(
        l1,
        config,
        extra_attrs=stage_provenance_attrs("level1", config, source_sha256=file_sha256(l0)),
    )

    # Touch config.yaml with a newer visualization change: L1 remains current.
    cfg_file.write_text("level1: {}\nvisualization:\n  dpi: 300\n", encoding="utf-8")
    viz_config = {**config, "visualization": {"dpi": 300}}
    assert output_is_current(
        l1,
        [l0],
        config=viz_config,
        stage="level1",
        source_sha256_attr="source_level0_sha256",
    )

    # Changing Level 1 recipe invalidates L1 even without touching file mtimes.
    l1_recipe_changed = {**config, "level1": {"background": {"start_altitude_m": 28000.0}}}
    assert not output_is_current(
        l1,
        [l0],
        config=l1_recipe_changed,
        stage="level1",
        source_sha256_attr="source_level0_sha256",
    )

    # Changing L0 bytes while preserving mtime invalidates L1 via source_level0_sha256.
    stat_before = l0.stat()
    xr.Dataset(attrs={"tag": "v2-modified-bytes"}).to_netcdf(l0)
    os.utime(l0, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
    assert not output_is_current(
        l1,
        [l0],
        config=config,
        stage="level1",
        source_sha256_attr="source_level0_sha256",
    )


def test_level2_currentness_opens_and_validates_product_only_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import numpy as np
    import xarray as xr
    import milgrau.level2.lebear as lebear
    from milgrau.incremental import stage_provenance_attrs
    from milgrau.level2.gluing import gluing_selection_score_metadata
    from milgrau.provenance import file_sha256, write_netcdf_provenance
    from milgrau.scientific import LEVEL2_PRODUCT_SCHEMA_VERSION, elastic_inversion_algorithm_metadata

    cfg_file = tmp_path / "config.yaml"
    station_file = tmp_path / "station.yaml"
    cfg_file.write_text("inversion: {}\n", encoding="utf-8")
    station_file.write_text("station:\n  id: spu\n", encoding="utf-8")
    config = {
        "_config_file": str(cfg_file),
        "_station_config_path": str(station_file),
        "inversion": {"wavelengths_to_process": [532], "kfs_mode": "two_sided"},
        "_station_catalog": {"station": {"id": "spu"}, "profiles": []},
    }
    l1 = tmp_path / "spu_20250101-0000Z_20250101-0100Z_L1.nc"
    l2 = tmp_path / "spu_20250101-0000Z_20250101-0100Z_L2.nc"
    xr.Dataset(attrs={"tag": "l1"}).to_netcdf(l1)
    xr.Dataset(
        data_vars={
            "requested_wavelengths": (("requested_wavelength",), np.array([532], dtype=np.int32)),
            "processed_wavelengths": (("processed_wavelength",), np.array([532], dtype=np.int32)),
            "failed_wavelengths": (("failed_wavelength",), np.array([], dtype=np.int32)),
        },
        attrs={
            "level2_product_schema_version": LEVEL2_PRODUCT_SCHEMA_VERSION,
            "source_level1_sha256": file_sha256(l1),
            "product_completeness": "complete",
            "product_status": "success",
            **elastic_inversion_algorithm_metadata("two_sided"),
            **gluing_selection_score_metadata(),
        },
    ).to_netcdf(l2)
    write_netcdf_provenance(l2, config, extra_attrs=stage_provenance_attrs("level2", config))

    open_count = 0
    validate_count = 0
    real_open = xr.open_dataset

    def counting_open(*args, **kwargs):
        nonlocal open_count
        open_count += 1
        return real_open(*args, **kwargs)

    def counting_validate(_ds):
        nonlocal validate_count
        validate_count += 1

    monkeypatch.setattr(lebear.xr, "open_dataset", counting_open)
    monkeypatch.setattr(lebear, "validate_level2_contract", counting_validate)
    monkeypatch.setattr(lebear, "get_wavelengths_to_process", lambda _cfg: [532])
    monkeypatch.setattr(lebear, "get_kfs_mode", lambda _cfg: "two_sided")

    assert lebear.level2_output_is_current(l1, l2, config) is True
    assert open_count == 1
    assert validate_count == 1
