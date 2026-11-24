"""Tests for portable thermodynamic source identities in derived products."""

from __future__ import annotations

from pathlib import Path

from milgrau.provenance import thermodynamic_source_provenance


def test_era5_identity_uses_configured_dataset_and_doi_not_cache_name() -> None:
    attrs = {
        "thermodynamic_profile_source_type": "era5",
        "thermodynamic_profile_doi": "10.24381/cds.bd0915c6",
        "thermodynamic_profile_source": "Copernicus Climate Change Service ERA5 pressure-level reanalysis",
        "cache_file": "machine-local-cache.nc",
    }
    config = {
        "level1": {
            "atmosphere": {
                "era5": {"dataset": "reanalysis-era5-pressure-levels"}
            }
        }
    }

    result = thermodynamic_source_provenance(attrs, config)

    assert result["thermodynamic_profile_provider"] == (
        "copernicus_climate_change_service"
    )
    assert result["thermodynamic_profile_product"] == (
        "reanalysis-era5-pressure-levels"
    )
    assert result["thermodynamic_profile_version_or_release"] == (
        "doi:10.24381/cds.bd0915c6"
    )
    assert result["thermodynamic_profile_source_id"] == (
        "copernicus_climate_change_service/"
        "reanalysis-era5-pressure-levels/doi:10.24381/cds.bd0915c6"
    )
    assert "cache" not in result["thermodynamic_profile_source_id"]


def test_radiosonde_identity_is_service_family_not_station_or_cache() -> None:
    attrs = {
        "thermodynamic_profile_source_type": "radiosonde",
        "thermodynamic_profile_station_id": "83779",
        "csv_file": "radiosonde_83779_20240101_12Z.csv",
    }

    result = thermodynamic_source_provenance(attrs, {})

    assert result["thermodynamic_profile_source_id"] == (
        "university_of_wyoming/upper_air_sounding/service_unversioned"
    )
    assert "83779" not in result["thermodynamic_profile_source_id"]


def test_ussa76_identity_records_standard_edition() -> None:
    attrs = {"thermodynamic_profile_source_type": "ussa76"}

    result = thermodynamic_source_provenance(attrs, {})

    assert result == {
        "thermodynamic_profile_provider": "us_standard_atmosphere",
        "thermodynamic_profile_product": "standard_atmosphere",
        "thermodynamic_profile_version_or_release": "1976",
        "thermodynamic_profile_source_id": (
            "us_standard_atmosphere/standard_atmosphere/1976"
        ),
    }


def test_time_resolved_identity_uses_era5_dataset_family() -> None:
    attrs = {
        "thermodynamic_profile_source_type": "time_resolved",
        "thermodynamic_profile_doi": "10.24381/cds.bd0915c6",
    }
    config = {
        "level1": {
            "atmosphere": {
                "era5": {"dataset": "reanalysis-era5-pressure-levels"}
            }
        }
    }

    result = thermodynamic_source_provenance(attrs, config)

    assert result["thermodynamic_profile_provider"] == "copernicus_climate_change_service"
    assert result["thermodynamic_profile_product"] == "reanalysis-era5-pressure-levels"
    assert result["thermodynamic_profile_version_or_release"] == "doi:10.24381/cds.bd0915c6"


def test_time_resolved_full_ussa76_fallback_uses_standard_atmosphere_identity() -> None:
    attrs = {
        "thermodynamic_profile_source_type": "time_resolved",
        "thermodynamic_sources_present": "ussa76",
        "thermodynamic_profile_doi": "should-not-survive",
    }
    config = {
        "level1": {
            "atmosphere": {
                "era5": {"dataset": "reanalysis-era5-pressure-levels"}
            }
        }
    }

    result = thermodynamic_source_provenance(attrs, config)

    assert result == {
        "thermodynamic_profile_provider": "us_standard_atmosphere",
        "thermodynamic_profile_product": "standard_atmosphere",
        "thermodynamic_profile_version_or_release": "1976",
        "thermodynamic_profile_source_id": (
            "us_standard_atmosphere/standard_atmosphere/1976"
        ),
    }


def test_time_resolved_radiosonde_only_identifies_actual_wyoming_provider() -> None:
    result = thermodynamic_source_provenance(
        {
            "thermodynamic_profile_source_type": "time_resolved",
            "thermodynamic_sources_present": "radiosonde",
            "thermodynamic_profile_doi": "",
            "level1_atmosphere_mode": "radiosonde_only",
        },
        {},
    )
    assert result["thermodynamic_profile_provider"] == "university_of_wyoming"
    assert result["thermodynamic_profile_product"] == "upper_air_sounding"
    assert "copernicus" not in result["thermodynamic_profile_source_id"]


def test_time_resolved_igra2_radiosonde_identifies_noaa_not_wyoming() -> None:
    result = thermodynamic_source_provenance(
        {
            "thermodynamic_profile_source_type": "time_resolved",
            "thermodynamic_sources_present": "radiosonde",
            "thermodynamic_radiosonde_observation_sources": "igra2",
            "thermodynamic_radiosonde_archives": "BRM00083779-data.txt",
        },
        {},
    )
    assert result["thermodynamic_profile_provider"] == "noaa_ncei"
    assert result["thermodynamic_profile_product"] == "igra2_upper_air_sounding"
    assert result["thermodynamic_profile_source_id"].startswith("noaa_ncei/")
    assert "BRM00083779" not in result["thermodynamic_profile_source_id"]


def test_mixed_igra_and_wyoming_radiosonde_provenance_cannot_claim_one_provider() -> None:
    result = thermodynamic_source_provenance(
        {
            "thermodynamic_profile_source_type": "time_resolved",
            "thermodynamic_sources_present": "radiosonde",
            "thermodynamic_radiosonde_observation_sources": "igra2,wyoming_siphon",
        },
        {},
    )
    assert result["thermodynamic_profile_provider"] == "mixed_radiosonde_providers"
    assert result["thermodynamic_profile_product"] == "upper_air_sounding"


def test_mixed_era5_radio_and_model_cannot_claim_single_cds_provider() -> None:
    result = thermodynamic_source_provenance(
        {
            "thermodynamic_profile_source_type": "time_resolved",
            "thermodynamic_sources_present": "era5,radiosonde,ussa76",
            "thermodynamic_radiosonde_observation_sources": "igra2",
            "thermodynamic_profile_doi": "10.24381/cds.bd0915c6",
        },
        {"level1": {"atmosphere": {"era5": {"dataset": "reanalysis-era5-pressure-levels"}}}},
    )
    assert result["thermodynamic_profile_provider"] == "mixed_atmospheric_sources"
    assert result["thermodynamic_profile_source_id"].endswith("era5_radiosonde_ussa76")
    assert "thermodynamic_profile_doi" not in result


def test_radiosonde_plus_ussa76_fallback_never_claims_copernicus() -> None:
    result = thermodynamic_source_provenance(
        {
            "thermodynamic_profile_source_type": "time_resolved",
            "thermodynamic_sources_present": "radiosonde,ussa76",
            "thermodynamic_radiosonde_observation_sources": "igra2",
        },
        {},
    )
    assert result["thermodynamic_profile_provider"] == "mixed_atmospheric_sources"


def test_p01_integrate_thermodynamics_records_per_hour_source_file_hashes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import logging
    import numpy as np
    import pandas as pd
    import xarray as xr
    from milgrau.config.loader import load_config
    from milgrau.level1 import thermodynamics
    from milgrau.provenance import file_sha256

    era5_cache = tmp_path / "era5_pressure_levels_20240101_00Z.nc"
    era5_cache.write_bytes(b"synthetic-era5-bytes-v1")
    era5_sha = file_sha256(era5_cache)

    radio_csv = tmp_path / "radiosonde_83779_20240101_00Z.csv"
    radio_csv.write_text("height,temperature,pressure\n800,20,920\n20000,-60,55\n", encoding="utf-8")
    radio_sha = file_sha256(radio_csv)

    def fake_era5(dt, *_args, **_kwargs):
        if pd.Timestamp(dt).hour == 0:
            df = pd.DataFrame({
                "height": [700.0, 6000.0, 16000.0, 22000.0, 35000.0],
                "temperature": [22.0, -5.0, -70.0, -55.0, -40.0],
                "pressure": [930.0, 480.0, 110.0, 42.0, 6.0],
            })
            df.attrs.update({
                "cache_file": era5_cache.name,
                "source_file_sha256": era5_sha,
                "analysis_datetime_utc": "2024-01-01T00:00:00+00:00",
                "time_delta_hours": 0.0,
            })
            return df
        return None

    def fake_radio(dt, *_args, **_kwargs):
        if pd.Timestamp(dt).hour == 1:
            df = pd.DataFrame({
                "height": [700.0, 6000.0, 16000.0, 22000.0, 35000.0],
                "temperature": [21.0, -6.0, -71.0, -56.0, -41.0],
                "pressure": [928.0, 478.0, 109.0, 41.0, 6.1],
            })
            df.attrs.update({
                "csv_file": radio_csv.name,
                "source_file_sha256": radio_sha,
                "target_datetime_utc": "2024-01-01T00:00:00+00:00",
                "time_delta_hours": 1.0,
            })
            return df
        return None

    monkeypatch.setattr(thermodynamics, "prefetch_era5_pressure_level_profiles", lambda *_a, **_k: set())
    monkeypatch.setattr(thermodynamics, "fetch_era5_pressure_level_profile", fake_era5)
    monkeypatch.setattr(thermodynamics, "fetch_wyoming_radiosonde", fake_radio)

    config = load_config("config.yaml", "station.yaml")
    times = pd.to_datetime([
        "2024-01-01T00:00:00",
        "2024-01-01T01:00:00",
        "2024-01-01T02:00:00",
    ])
    ds = xr.Dataset(
        coords={
            "time": times,
            "altitude": ("altitude", np.linspace(100.0, 30000.0, 40)),
        }
    )
    out = thermodynamics.integrate_thermodynamics(ds, config, logging.getLogger("test.p01.thermo"))

    assert list(out["Atmospheric_Source_Type"].values) == ["era5", "radiosonde", "ussa76"]
    assert list(out["Atmospheric_Source_File"].values) == [era5_cache.name, radio_csv.name, ""]
    assert list(out["Atmospheric_Source_File_SHA256"].values) == [era5_sha, radio_sha, ""]
    assert list(out["Atmospheric_Source_Target_Time_UTC"].values) == [
        "2024-01-01T00:00:00+00:00",
        "2024-01-01T00:00:00+00:00",
        "",
    ]
    assert len(str(out.attrs["atmospheric_sources_manifest_sha256"])) == 64
    assert all("/" not in str(v) and "\\" not in str(v) for v in out["Atmospheric_Source_File"].values)
    assert "Tropopause_CPT_Valid" in out
    assert "Tropopause_LRT_Valid" in out
    assert list(out["Tropopause_CPT_Valid"].values) == [1, 1, 0]
    assert list(out["Tropopause_LRT_Valid"].values) == [1, 1, 0]
    assert float(out["Tropopause_CPT_km"].attrs["missing_value"]) == -999.0


def test_a04_tropopause_propagates_internal_runtime_error_and_handles_missing_data(
    monkeypatch,
) -> None:
    import pandas as pd
    import pytest
    from milgrau.level1 import thermodynamics
    from milgrau.level1.common import TROPOPAUSE_MISSING_FILL_VALUE

    # Missing / malformed data returns the named compatibility sentinel.
    assert thermodynamics._source_tropopause(None) == (
        TROPOPAUSE_MISSING_FILL_VALUE,
        TROPOPAUSE_MISSING_FILL_VALUE,
    )
    assert thermodynamics._source_tropopause(pd.DataFrame({"height": [100.0]})) == (
        TROPOPAUSE_MISSING_FILL_VALUE,
        TROPOPAUSE_MISSING_FILL_VALUE,
    )

    # An internal RuntimeError must NOT be silently swallowed into -999.0.
    def boom(_df):
        raise RuntimeError("injected internal tropopause bug")

    monkeypatch.setattr(thermodynamics, "calculate_tropopause_heights", boom)
    valid_df = pd.DataFrame(
        {
            "height": [700.0, 15000.0, 25000.0],
            "temperature": [20.0, -70.0, -50.0],
            "pressure": [930.0, 120.0, 25.0],
        }
    )
    with pytest.raises(RuntimeError, match="injected internal tropopause bug"):
        thermodynamics._source_tropopause(valid_df)
