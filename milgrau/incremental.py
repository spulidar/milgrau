"""Shared incremental product-reuse checks with stage-scoped identities.

Scientific NetCDF stages (``level0``, ``level1``, ``level2``) derive their
currentness from explicit stage-scoped identities rather than package-wide
source mtimes or full-YAML mtimes:

- ``incremental_stage_code_sha256``: LF-normalized content SHA-256 of only the
  Python modules that affect that stage's science (editing ``viz/``,
  ``explorer/``, ``cli/``, ``scc/``, or an unrelated stage does not invalidate
  scientific products, nor does touching a file without modifying bytes).
- ``incremental_stage_recipe_sha256``: canonical JSON SHA-256 of only the
  configuration and station-catalog sections consumed by that stage (editing
  ``visualization:`` or ``scc:`` does not invalidate scientific products;
  editing ``inversion:`` invalidates Level 2 only).
- Input content/manifest identity: exact SHA-256 for single-file NetCDF inputs
  (``source_level0_sha256`` for Level 1, ``source_level1_sha256`` for Level 2)
  and a deterministic sorted stat manifest (``incremental_stage_inputs_sha256``)
  for multi-file raw Level 0 sessions.

Global ``source_code_sha256`` remains recorded in FAIR provenance for full
repository auditability, decoupled from stage invalidation. Generic callers
without a ``stage`` retain lightweight timestamp-based reuse.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any

import xarray as xr

from milgrau.provenance import (
    dataset_provenance_is_complete,
    file_sha256,
    netcdf_provenance_is_complete,
)

_PACKAGE_ROOT = Path(__file__).resolve().parent

SCIENTIFIC_STAGES: frozenset[str] = frozenset({"level0", "level1", "level2"})
FIGURE_STAGES: frozenset[str] = frozenset({"level1_figures", "level2_figures"})
ALL_STAGES: frozenset[str] = SCIENTIFIC_STAGES | FIGURE_STAGES


def _as_paths(values: Iterable[str | Path]) -> list[Path]:
    return [Path(value).expanduser() for value in values]


def config_dependency_paths(config: Mapping[str, Any] | None) -> list[Path]:
    """Return config/station files recorded by ``load_config`` when available."""
    if not isinstance(config, Mapping):
        return []
    paths: list[Path] = []
    for key in ("_config_file", "_station_config_path"):
        value = config.get(key)
        if value:
            paths.append(Path(str(value)).expanduser())
    return paths


@lru_cache(maxsize=1)
def newest_package_source_mtime_ns() -> int:
    """Return the newest shipped Python-source mtime without hashing source code."""
    newest = 0
    try:
        for path in _PACKAGE_ROOT.rglob("*.py"):
            if path.is_file():
                newest = max(newest, path.stat().st_mtime_ns)
    except OSError:
        return 0
    return newest


def _collect_stage_files(stage: str, root: Path) -> tuple[Path, ...]:
    """Return the sorted Python source files that govern one MILGRAU stage."""
    if stage not in ALL_STAGES:
        raise ValueError(f"Unsupported incremental stage: {stage!r}")

    def _glob(subdir: str, *, exclude_prefixes: tuple[str, ...] = (), exclude_names: frozenset[str] = frozenset()) -> list[Path]:
        base = root / subdir
        if not base.is_dir():
            return []
        result: list[Path] = []
        for path in sorted(base.rglob("*.py")):
            if not path.is_file():
                continue
            if path.name in exclude_names:
                continue
            if any(path.name.startswith(prefix) for prefix in exclude_prefixes):
                continue
            result.append(path)
        return result

    def _explicit(*relative_paths: str) -> list[Path]:
        found: list[Path] = []
        for rel in relative_paths:
            candidate = root / rel
            if candidate.is_file():
                found.append(candidate)
        return found

    if stage == "level0":
        paths = [
            *_glob("level0", exclude_prefixes=("scc_",)),
            *_explicit(
                "config/loader.py",
                "config/station.py",
                "io/contracts.py",
                "io/filesystem.py",
                "io/licel.py",
                "io/paths.py",
                "io/weather.py",
                "physics/solar.py",
                "provenance.py",
                "scientific.py",
            ),
        ]
    elif stage == "level1":
        paths = [
            *_glob("level1", exclude_names=frozenset({"figures.py"})),
            *_glob("physics"),
            *_explicit(
                "config/loader.py",
                "config/station.py",
                "io/contracts.py",
                "io/paths.py",
                "provenance.py",
                "scientific.py",
            ),
        ]
    elif stage == "level2":
        paths = [
            *_glob("level2", exclude_names=frozenset({"figures.py"})),
            *_glob("physics"),
            *_explicit(
                "config/loader.py",
                "config/station.py",
                "io/contracts.py",
                "io/paths.py",
                "provenance.py",
                "scientific.py",
            ),
        ]
    elif stage == "level1_figures":
        paths = [
            *_glob("viz"),
            *_explicit("level1/figures.py", "config/loader.py", "config/station.py"),
        ]
    else:  # level2_figures
        paths = [
            *_glob("viz"),
            *_explicit("level2/figures.py", "config/loader.py", "config/station.py"),
        ]
    return tuple(sorted(set(paths)))


@lru_cache(maxsize=16)
def stage_code_sha256(stage: str, package_root: str | Path | None = None) -> str:
    """Return LF-normalized content SHA-256 of only the modules affecting ``stage``."""
    root = (
        Path(package_root).expanduser().resolve()
        if package_root is not None
        else _PACKAGE_ROOT
    )
    files = _collect_stage_files(stage, root)
    if not files:
        raise FileNotFoundError(f"No Python sources found for stage {stage!r} below {root}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def stage_code_mtime_ns(stage: str, package_root: str | Path | None = None) -> int:
    """Return newest mtime among only the modules governing ``stage``."""
    root = (
        Path(package_root).expanduser().resolve()
        if package_root is not None
        else _PACKAGE_ROOT
    )
    newest = 0
    try:
        for path in _collect_stage_files(stage, root):
            if path.is_file():
                newest = max(newest, path.stat().st_mtime_ns)
    except OSError:
        return 0
    return newest


def _canonical_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonical_json_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _station_slice_for_stage(stage: str, config: Mapping[str, Any]) -> dict[str, Any]:
    catalog = config.get("_station_catalog")
    if not isinstance(catalog, Mapping):
        return {}
    station = catalog.get("station") if isinstance(catalog.get("station"), Mapping) else {}
    profiles = catalog.get("profiles") if isinstance(catalog.get("profiles"), list) else []
    calibrations = catalog.get("calibrations") if isinstance(catalog.get("calibrations"), Mapping) else {}

    if stage == "level0":
        return {
            "station": {
                key: station.get(key)
                for key in ("id", "name", "institution", "timezone", "site", "lidar_geometry")
                if key in station
            },
            "profiles": [
                {
                    key: profile.get(key)
                    for key in ("id", "valid_from", "valid_to", "calibration_id", "site", "laser")
                    if isinstance(profile, Mapping) and key in profile
                }
                for profile in profiles
                if isinstance(profile, Mapping)
            ],
        }
    if stage == "level1":
        return {
            "station": {
                key: station.get(key)
                for key in ("id", "timezone", "site", "lidar_geometry", "radiosonde", "overlap")
                if key in station
            },
            "calibrations": calibrations,
            "profiles": profiles,
        }
    if stage == "level2":
        return {
            "station": {
                key: station.get(key)
                for key in (
                    "id",
                    "timezone",
                    "site",
                    "lidar_geometry",
                    "lidar_ratio_climatology",
                    "overlap",
                )
                if key in station
            },
            "profiles": profiles,
        }
    return {}


def stage_recipe_sha256(stage: str, config: Mapping[str, Any] | None) -> str:
    """Return canonical SHA-256 of only the configuration & station slices affecting ``stage``."""
    if stage not in ALL_STAGES:
        raise ValueError(f"Unsupported incremental stage: {stage!r}")
    cfg = config if isinstance(config, Mapping) else {}
    if stage == "level0":
        payload = {
            "stage": "level0",
            "level0": cfg.get("level0"),
            "station": _station_slice_for_stage("level0", cfg),
        }
    elif stage == "level1":
        payload = {
            "stage": "level1",
            "level1": cfg.get("level1"),
            "runtime_atmosphere_mode": (
                "radiosonde_only" if cfg.get("_radiosonde_only_mode", False) is True else "standard"
            ),
            "station": _station_slice_for_stage("level1", cfg),
        }
    elif stage == "level2":
        payload = {
            "stage": "level2",
            "inversion": cfg.get("inversion"),
            "station": _station_slice_for_stage("level2", cfg),
        }
    else:
        payload = {
            "stage": stage,
            "visualization": cfg.get("visualization"),
        }
    encoded = json.dumps(
        _canonical_json_value(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stage_inputs_fingerprint(input_paths: Iterable[str | Path]) -> str:
    """Return a deterministic stat-based fingerprint for multi-file raw inputs."""
    records: list[tuple[str, int, int]] = []
    for path in _as_paths(input_paths):
        stat = path.stat()
        records.append((path.name, int(stat.st_size), int(stat.st_mtime_ns)))
    records.sort()
    encoded = json.dumps(records, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stage_provenance_attrs(
    stage: str,
    config: Mapping[str, Any] | None,
    *,
    input_paths: Iterable[str | Path] = (),
    source_sha256: str | None = None,
) -> dict[str, str]:
    """Build stage-scoped incremental identity attributes persisted in NetCDF provenance."""
    if stage not in SCIENTIFIC_STAGES:
        raise ValueError(f"stage_provenance_attrs requires a scientific stage; got {stage!r}")
    attrs: dict[str, str] = {
        "incremental_stage": stage,
        "incremental_stage_code_sha256": stage_code_sha256(stage),
        "incremental_stage_recipe_sha256": stage_recipe_sha256(stage, config),
    }
    if stage == "level0":
        paths = _as_paths(input_paths)
        if paths and all(path.is_file() for path in paths):
            attrs["incremental_stage_inputs_sha256"] = stage_inputs_fingerprint(paths)
    elif stage == "level1" and source_sha256:
        attrs["source_level0_sha256"] = str(source_sha256)
    return attrs


def _scientific_stage_is_current(
    output: Path,
    inputs: list[Path],
    *,
    stage: str,
    config: Mapping[str, Any] | None,
    include_code: bool,
    source_sha256: str | None,
    source_sha256_attr: str | None,
    dataset_attrs: Mapping[str, Any] | None,
    provenance_complete: bool | None,
    open_dataset_check: Callable[[xr.Dataset], bool] | None,
    integrity_check: Callable[[Path], bool] | None,
) -> bool:
    for dependency in inputs:
        if not dependency.is_file():
            return False

    expected_code = stage_code_sha256(stage) if include_code else None
    expected_recipe = stage_recipe_sha256(stage, config)
    expected_source_sha = source_sha256
    if expected_source_sha is None and source_sha256_attr and len(inputs) == 1:
        expected_source_sha = file_sha256(inputs[0])
    expected_inputs_fp = stage_inputs_fingerprint(inputs) if stage == "level0" else None

    if dataset_attrs is not None:
        attrs = dataset_attrs
        if provenance_complete is False:
            return False
        if provenance_complete is None and not netcdf_provenance_is_complete(output):
            return False
    else:
        try:
            with xr.open_dataset(output, mask_and_scale=False, cache=False) as ds:
                if not dataset_provenance_is_complete(ds):
                    return False
                if open_dataset_check is not None and not open_dataset_check(ds):
                    return False
                attrs = dict(ds.attrs)
        except Exception:
            return False

    if expected_code is not None and str(attrs.get("incremental_stage_code_sha256", "")) != expected_code:
        return False
    if str(attrs.get("incremental_stage_recipe_sha256", "")) != expected_recipe:
        return False
    if source_sha256_attr and expected_source_sha is not None:
        if str(attrs.get(source_sha256_attr, "")) != expected_source_sha:
            return False
    if expected_inputs_fp is not None:
        if str(attrs.get("incremental_stage_inputs_sha256", "")) != expected_inputs_fp:
            return False

    if integrity_check is not None and not integrity_check(output):
        return False
    return True


def output_is_current(
    output_path: str | Path,
    input_paths: Iterable[str | Path],
    *,
    config: Mapping[str, Any] | None = None,
    extra_dependencies: Iterable[str | Path] = (),
    integrity_check: Callable[[Path], bool] | None = None,
    include_code: bool = True,
    stage: str | None = None,
    source_sha256: str | None = None,
    source_sha256_attr: str | None = None,
    dataset_attrs: Mapping[str, Any] | None = None,
    provenance_complete: bool | None = None,
    open_dataset_check: Callable[[xr.Dataset], bool] | None = None,
) -> bool:
    """Return whether an existing output is safe to reuse incrementally.

    When ``stage`` is a scientific NetCDF stage (``level0``, ``level1``,
    ``level2``), currentness is determined by stage-scoped code content hash,
    stage-scoped canonical recipe hash, exact input content/manifest identity,
    and single-open contract + FAIR provenance verification. Visual or
    unrelated-stage edits never invalidate scientific products.

    When ``stage`` is a figure stage (``level1_figures``, ``level2_figures``),
    code freshness checks only visualization/figure modules.

    Generic callers with ``stage=None`` retain lightweight mtime-based reuse.
    """
    output = Path(output_path).expanduser()
    try:
        if not output.is_file() or output.stat().st_size <= 0:
            return False

        inputs = _as_paths(input_paths)
        if stage in SCIENTIFIC_STAGES:
            return _scientific_stage_is_current(
                output,
                inputs,
                stage=stage,
                config=config,
                include_code=include_code,
                source_sha256=source_sha256,
                source_sha256_attr=source_sha256_attr,
                dataset_attrs=dataset_attrs,
                provenance_complete=provenance_complete,
                open_dataset_check=open_dataset_check,
                integrity_check=integrity_check,
            )

        output_mtime = output.stat().st_mtime_ns
        if stage in FIGURE_STAGES:
            dependencies = [
                *inputs,
                *config_dependency_paths(config),
                *_as_paths(extra_dependencies),
            ]
            for dependency in dependencies:
                if not dependency.is_file():
                    return False
                if dependency.stat().st_mtime_ns > output_mtime:
                    return False
            if include_code:
                stage_mtime = stage_code_mtime_ns(stage)
                if stage_mtime <= 0 or stage_mtime > output_mtime:
                    return False
            if integrity_check is not None and not integrity_check(output):
                return False
            return True

        dependencies = [
            *inputs,
            *config_dependency_paths(config),
            *_as_paths(extra_dependencies),
        ]
        for dependency in dependencies:
            if not dependency.is_file():
                return False
            if dependency.stat().st_mtime_ns > output_mtime:
                return False

        if include_code:
            source_mtime = newest_package_source_mtime_ns()
            if source_mtime <= 0 or source_mtime > output_mtime:
                return False

        if output.suffix.lower() == ".nc" and not netcdf_provenance_is_complete(output):
            return False
        if integrity_check is not None and not integrity_check(output):
            return False
        return True
    except OSError:
        return False
