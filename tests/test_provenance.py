"""Tests for reusable MILGRAU FAIR provenance helpers."""

from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import xarray as xr

from milgrau.provenance import (
    YAML_DOCUMENT_DIMENSION,
    configuration_provenance,
    netcdf_provenance_is_complete,
    write_netcdf_provenance,
)
from milgrau.version import __version__


def test_configuration_provenance_is_human_readable(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    station_path = tmp_path / "station.yaml"
    config_path.write_text("processing: {}\n", encoding="utf-8")
    station_path.write_text("station: {}\n", encoding="utf-8")
    config = {
        "_config_file": str(config_path),
        "_station_config_path": str(station_path),
        "_resolved_station": {
            "profile_id": "spu-raman-2018",
            "calibration_id": "spu-channel-corrections-v1",
        },
    }

    attrs = configuration_provenance(config)

    assert attrs["software_name"] == "MILGRAU"
    assert attrs["software_version"] == __version__
    assert attrs["processing_configuration_file"] == "config.yaml"
    assert attrs["station_configuration_file"] == "station.yaml"
    assert attrs["station_profile_id"] == "spu-raman-2018"
    assert attrs["instrument_calibration_id"] == "spu-channel-corrections-v1"
    assert not any("sha" in key.lower() for key in attrs)


def test_configuration_provenance_normalizes_legacy_station_profile_from_source(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    station_path = tmp_path / "station.yaml"
    config_path.write_text("processing: {}\n", encoding="utf-8")
    station_path.write_text("station: {}\n", encoding="utf-8")
    config = {
        "_config_file": str(config_path),
        "_station_config_path": str(station_path),
        "_station_catalog": {
            "profiles": [
                {
                    "id": "spu-merionc-2024",
                    "calibration_id": "spu-channel-corrections-v1",
                }
            ]
        },
    }

    attrs = configuration_provenance(
        config,
        source_attrs={"Station_Profile": "spu-merionc-2024"},
    )

    assert attrs["station_profile_id"] == "spu-merionc-2024"
    assert attrs["instrument_calibration_id"] == "spu-channel-corrections-v1"


def test_netcdf_provenance_embeds_exact_yaml_with_indexed_vlen_strings(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    station_path = tmp_path / "station.yaml"
    config_text = "processing:\n  incremental: true\n"
    station_text = "station:\n  id: spu\n"
    config_path.write_text(config_text, encoding="utf-8")
    station_path.write_text(station_text, encoding="utf-8")
    output = tmp_path / "derived.nc"
    xr.Dataset({"value": (("x",), [1.0])}).to_netcdf(output)

    config = {"_config_file": str(config_path), "_station_config_path": str(station_path)}
    source_attrs = {
        "station_profile_id": "spu-merionc-2024",
        "instrument_calibration_id": "spu-channel-corrections-v1",
        "processing_config_sha256": "legacy-config-hash",
        "station_config_sha256": "legacy-station-hash",
    }

    assert not netcdf_provenance_is_complete(output)
    written = write_netcdf_provenance(output, config, source_attrs=source_attrs)

    assert written["software_version"] == __version__
    assert written["station_profile_id"] == "spu-merionc-2024"
    assert written["instrument_calibration_id"] == "spu-channel-corrections-v1"
    assert netcdf_provenance_is_complete(output)
    with nc.Dataset(str(output)) as dataset:
        assert dataset.getncattr("software_name") == "MILGRAU"
        assert dataset.getncattr("software_version") == __version__
        assert YAML_DOCUMENT_DIMENSION in dataset.dimensions
        assert len(dataset.dimensions[YAML_DOCUMENT_DIMENSION]) == 1
        assert dataset.variables["processing_configuration_yaml"].dimensions == (YAML_DOCUMENT_DIMENSION,)
        assert dataset.variables["station_configuration_yaml"].dimensions == (YAML_DOCUMENT_DIMENSION,)
        assert dataset.variables["processing_configuration_yaml"][0] == config_text
        assert dataset.variables["station_configuration_yaml"][0] == station_text
        assert dataset.variables["processing_configuration_yaml"].getncattr("media_type") == "application/yaml"
        assert "processing_config_sha256" not in dataset.ncattrs()
        assert "station_config_sha256" not in dataset.ncattrs()


def test_netcdf_provenance_is_idempotent_for_current_schema(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    station_path = tmp_path / "station.yaml"
    config_path.write_text("processing: {}\n", encoding="utf-8")
    station_path.write_text("station: {}\n", encoding="utf-8")
    output = tmp_path / "derived.nc"
    xr.Dataset({"value": (("x",), [1.0])}).to_netcdf(output)
    config = {"_config_file": str(config_path), "_station_config_path": str(station_path)}

    write_netcdf_provenance(output, config)
    write_netcdf_provenance(output, config)

    assert netcdf_provenance_is_complete(output)
    with nc.Dataset(str(output)) as dataset:
        assert dataset.variables["processing_configuration_yaml"][0] == config_path.read_text(encoding="utf-8")
        assert dataset.variables["station_configuration_yaml"][0] == station_path.read_text(encoding="utf-8")


def test_p04_load_config_snapshots_yaml_bytes_so_mid_run_disk_edits_cannot_alter_provenance(
    tmp_path: Path,
) -> None:
    import hashlib
    import shutil
    from milgrau.config.loader import load_config

    repo_root = Path(__file__).resolve().parents[1]
    config_copy = tmp_path / "config.yaml"
    station_copy = tmp_path / "station.yaml"
    shutil.copy2(repo_root / "config.yaml", config_copy)
    shutil.copy2(repo_root / "station.yaml", station_copy)
    # Simulate Windows CRLF checkout to guarantee cross-OS snapshot portability.
    config_copy.write_bytes(
        config_copy.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8")
    )
    original_config_text = config_copy.read_text(encoding="utf-8")
    original_station_text = station_copy.read_text(encoding="utf-8")

    loaded = load_config(config_copy, station_copy)

    # Mutate both files on disk after load_config and before provenance write.
    config_copy.write_text("# MUTATED AFTER LOAD\nprocessing: {}\n", encoding="utf-8")
    station_copy.unlink()

    output = tmp_path / "p04_snapshot.nc"
    xr.Dataset({"value": (("x",), [1.0])}).to_netcdf(output)
    write_netcdf_provenance(output, loaded)

    with nc.Dataset(str(output)) as dataset:
        assert dataset.getncattr("processing_configuration_file") == "config.yaml"
        assert dataset.getncattr("station_configuration_file") == "station.yaml"
        cfg_var = dataset.variables["processing_configuration_yaml"]
        stn_var = dataset.variables["station_configuration_yaml"]
        assert cfg_var[0] == original_config_text
        assert stn_var[0] == original_station_text
        assert cfg_var.getncattr("content_sha256") == hashlib.sha256(
            original_config_text.encode("utf-8")
        ).hexdigest()
        assert stn_var.getncattr("content_sha256") == hashlib.sha256(
            original_station_text.encode("utf-8")
        ).hexdigest()


def test_o08_provenance_rejects_secrets_in_yaml_keys_comments_urls_and_env(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import pytest
    from milgrau.provenance import validate_publishable_yaml_text

    repo_root = Path(__file__).resolve().parents[1]
    validate_publishable_yaml_text(
        (repo_root / "config.yaml").read_text(encoding="utf-8"),
        label="config.yaml",
    )
    validate_publishable_yaml_text(
        (repo_root / "station.yaml").read_text(encoding="utf-8"),
        label="station.yaml",
    )

    canary_cases = [
        "processing:\n  # password: CANARY_COMMENT_SECRET\n  incremental: true\n",
        "processing:\n  api_key: CANARY_KEY_VALUE\n",
        "processing:\n  url: https://alice:CANARY_URL_PASS@example.org/api\n",
        "processing:\n  note: |\n    -----BEGIN PRIVATE KEY-----\n    MIIEvQ\n",
    ]
    for idx, bad_yaml in enumerate(canary_cases):
        cfg_file = tmp_path / f"bad_{idx}.yaml"
        cfg_file.write_text(bad_yaml, encoding="utf-8")
        output = tmp_path / f"bad_{idx}.nc"
        xr.Dataset({"value": (("x",), [1.0])}).to_netcdf(output)
        with pytest.raises(ValueError, match="Refusing to embed"):
            write_netcdf_provenance(output, {"_config_file": str(cfg_file)})
        assert not netcdf_provenance_is_complete(output)

    monkeypatch.setenv("MILGRAU_SCC_PASSWORD", "ENV_CANARY_987654")
    env_cfg = tmp_path / "env_leak.yaml"
    env_cfg.write_text("processing:\n  # note ENV_CANARY_987654\n  incremental: true\n", encoding="utf-8")
    output = tmp_path / "env_leak.nc"
    xr.Dataset({"value": (("x",), [1.0])}).to_netcdf(output)
    with pytest.raises(ValueError, match="active environment secret"):
        write_netcdf_provenance(output, {"_config_file": str(env_cfg)})


def test_o08_redact_secrets_and_mapping_scrub_credentials_headers_and_env(monkeypatch) -> None:
    from milgrau.provenance import redact_mapping, redact_secrets

    monkeypatch.setenv("MILGRAU_SCC_PASSWORD", "ENV_PASS_CANARY_1")
    raw = (
        "HTTP 401 at https://bob:URL_PASS_CANARY@scc.example/api "
        "Authorization: Basic dXNlcjpwYXNz\n"
        "Cookie: sessionid=COOKIE_CANARY\n"
        "payload password=INLINE_CANARY token=ENV_PASS_CANARY_1"
    )
    redacted = redact_secrets(raw, secrets=("EXPLICIT_CANARY_99",))
    for canary in (
        "URL_PASS_CANARY",
        "dXNlcjpwYXNz",
        "COOKIE_CANARY",
        "INLINE_CANARY",
        "ENV_PASS_CANARY_1",
    ):
        assert canary not in redacted
    assert "<redacted>" in redacted

    sanitized = redact_mapping(
        {
            "error": "failed with EXPLICIT_CANARY_99",
            "nested": [{"password": "HIDDEN_VALUE", "ok": "safe"}],
        },
        secrets=("EXPLICIT_CANARY_99",),
    )
    assert "EXPLICIT_CANARY_99" not in sanitized["error"]
    assert sanitized["nested"][0]["password"] == "<redacted>"
    assert sanitized["nested"][0]["ok"] == "safe"


def test_p06_runtime_environment_provenance_recorded_in_netcdf(tmp_path: Path) -> None:
    from milgrau.provenance import runtime_environment_provenance

    env = runtime_environment_provenance()
    for key in (
        "runtime_python_version",
        "runtime_numpy_version",
        "runtime_scipy_version",
        "runtime_pandas_version",
        "runtime_xarray_version",
        "runtime_netcdf4_version",
        "runtime_numba_version",
    ):
        assert key in env and env[key] and env[key] != "unavailable"

    cfg = tmp_path / "config.yaml"
    stn = tmp_path / "station.yaml"
    cfg.write_text("processing: {}\n", encoding="utf-8")
    stn.write_text("station: {}\n", encoding="utf-8")
    output = tmp_path / "runtime_prov.nc"
    xr.Dataset({"value": (("x",), [1.0])}).to_netcdf(output)
    write_netcdf_provenance(output, {"_config_file": str(cfg), "_station_config_path": str(stn)})
    with nc.Dataset(str(output)) as ds:
        assert ds.getncattr("runtime_python_version") == env["runtime_python_version"]
        assert ds.getncattr("runtime_numpy_version") == env["runtime_numpy_version"]
        assert ds.getncattr("runtime_netcdf4_version") == env["runtime_netcdf4_version"]
