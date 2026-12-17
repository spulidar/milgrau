"""CLI surface and release-version consistency tests."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import tomllib

import yaml
import pytest

from milgrau.cli import lebear, libids, lipancora
from milgrau.io.selection import parse_input_selection
from milgrau.operations import ExecutionResult
from milgrau.version import __version__


def test_primary_clis_share_input_force_and_version_options() -> None:
    for module in (libids, lipancora, lebear):
        parser = module._build_parser()
        option_strings = {option for action in parser._actions for option in action.option_strings}
        assert "--input" in option_strings
        assert "--force" in option_strings
        assert "--version" in option_strings


def test_calendar_version_is_synchronized_with_packaging_and_citation() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    citation = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    assert "version" not in pyproject["project"]
    assert pyproject["project"]["dynamic"] == ["version"]
    assert pyproject["tool"]["setuptools"]["dynamic"]["version"]["attr"] == (
        "milgrau.version.__version__"
    )
    assert str(citation["version"]) == __version__
    parts = __version__.split(".")
    assert len(parts) in (2, 3)
    year, month = parts[:2]
    assert len(year) == 4 and year.isdigit()
    assert month.isdigit() and 1 <= int(month) <= 12
    if len(parts) == 3:
        assert parts[2].isdigit() and int(parts[2]) >= 1


def test_lipancora_explicit_file_does_not_require_milgrau_filename(tmp_path: Path, monkeypatch) -> None:
    """External SCC raw filenames must not be used as scientific identity."""
    input_path = tmp_path / "foreign_station_scc_raw.nc"
    input_path.write_bytes(b"placeholder")
    observed: list[Path] = []

    def fake_process_single_file(args):
        path, _config, _logger = args
        observed.append(Path(path))
        return ExecutionResult.success(
            "level1.complete",
            "test",
            input_path=path,
            output_path=tmp_path / "foreign_station_L1.nc",
            duration_seconds=0.0,
        )

    monkeypatch.setattr(lipancora, "process_single_file", fake_process_single_file)
    args = argparse.Namespace(inputs=[str(input_path)], force=True)

    summary = lipancora._process_selected(args, {}, logging.getLogger("test.lipancora.external"))

    assert observed == [input_path]
    assert len(summary.results) == 1


def _selector_config() -> dict:
    return {"_station_catalog": {"station": {"id": "spu"}}}


def test_shared_input_parser_accepts_session_and_local_date_forms() -> None:
    config = _selector_config()

    session_id = "spu_20251107-0900Z_20251107-1500Z"
    exact = parse_input_selection([[session_id]], config)
    assert exact.session_ids == frozenset({session_id})

    whole_day = parse_input_selection([["20251107"]], config)
    assert whole_day.dates == frozenset({"20251107"})


def test_shared_input_parser_preserves_explicit_path_with_spaces(tmp_path: Path) -> None:
    input_path = tmp_path / "foreign level 1.nc"
    input_path.write_bytes(b"placeholder")

    selection = parse_input_selection([[str(input_path)]], {})
    assert selection.paths == (input_path.resolve(),)


def test_primary_cli_parsers_accept_session_or_local_date() -> None:
    session_id = "spu_20251107-0900Z_20251107-1500Z"
    for module in (libids, lipancora, lebear):
        by_session = module._build_parser().parse_args(["-i", session_id])
        assert by_session.inputs == [[session_id]]
        by_date = module._build_parser().parse_args(["-i", "20251107"])
        assert by_date.inputs == [["20251107"]]


def test_lebear_time_window_option_is_explicitly_utc() -> None:
    parser = lebear._build_parser()
    option_strings = {option for action in parser._actions for option in action.option_strings}
    assert "--time-window-utc" in option_strings
    assert "--time-window" not in option_strings



def test_lebear_exposes_mutually_exclusive_solar_selectors() -> None:
    parser = lebear._build_parser()
    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    assert "--regime" in option_strings
    assert "--segment" in option_strings

    night = parser.parse_args(["--regime", "night"])
    assert night.regime == "night"
    assert night.segment_id is None

    segment = parser.parse_args(["--segment", "seg01"])
    assert segment.segment_id == "seg01"
    assert segment.regime is None

    with pytest.raises(SystemExit):
        parser.parse_args(["--regime", "night", "--segment", "seg01"])


def test_lebear_solar_selector_can_combine_with_utc_window() -> None:
    args = lebear._build_parser().parse_args(
        ["--regime", "night", "--time-window-utc", "04:00", "05:00"]
    )
    assert args.regime == "night"
    assert args.time_window == ["04:00", "05:00"]



def test_lipancora_exposes_figures_only_recovery_mode() -> None:
    parser = lipancora._build_parser()
    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    assert "--figures-only" in option_strings

    args = parser.parse_args(
        ["--figures-only", "-i", "spu_20251107-0900Z_20251107-1500Z"]
    )
    assert args.figures_only is True
    assert args.force is False

    forced = parser.parse_args(["--figures-only", "--force"])
    assert forced.figures_only is True
    assert forced.force is True


def test_lipancora_exposes_opt_in_cloud_mask_cli_with_optional_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    parser = lipancora._build_parser()
    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    assert "--cloud-mask" in option_strings
    assert "--cloud-mask-output-dir" in option_strings

    # Without -i, inputs is empty -> runs for all discovered L1 files
    all_args = parser.parse_args(["--cloud-mask"])
    assert all_args.cloud_mask is True
    assert all_args.inputs == []
    assert all_args.force is False
    assert all_args.cloud_mask_output_dir is None

    # With -i and optional output dir
    sel_args = parser.parse_args(
        ["--cloud-mask", "--force", "-i", "20250912", "--cloud-mask-output-dir", str(tmp_path)]
    )
    assert sel_args.cloud_mask is True
    assert sel_args.force is True
    assert sel_args.inputs == [["20250912"]]
    assert sel_args.cloud_mask_output_dir == tmp_path

    # End-to-end _process_cloud_mask discovers all L1 files when inputs is None
    processed = tmp_path / "processed"
    s1 = processed / "spu" / "2025" / "05" / "spu_20250510-0419Z_20250510-0620Z"
    s2 = processed / "spu" / "2025" / "09" / "spu_20250912-0419Z_20250912-0620Z"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    l1_a = s1 / "spu_20250510-0419Z_20250510-0620Z_L1.nc"
    l1_b = s2 / "spu_20250912-0419Z_20250912-0620Z_L1.nc"
    l1_a.write_bytes(b"a")
    l1_b.write_bytes(b"b")
    # Existing *_L1_cloudmask.nc must never be picked up as an L1 input
    (s1 / "spu_20250510-0419Z_20250510-0620Z_L1_cloudmask.nc").write_bytes(b"cm")

    seen: list[Path] = []

    def fake_run(path, cfg, logger, *, output_dir=None, root_dir=None):
        del logger, root_dir
        assert cfg["level1"]["cloud_mask"]["enabled"] is True
        assert output_dir is None
        seen.append(Path(path))
        return ExecutionResult.success("level1.cloud_mask", "ok", input_path=path)

    monkeypatch.setattr(lipancora, "run_level1_cloud_mask", fake_run)
    cfg = {
        "directories": {"processed_data": str(processed)},
        "processing": {"incremental": True},
        "level1": {"cloud_mask": {"enabled": False}},
        "_station_catalog": {"station": {"id": "spu", "timezone": "America/Sao_Paulo"}},
    }
    summary = lipancora._process_cloud_mask(all_args, cfg, logging.getLogger("test.cli.cm"))
    assert seen == [l1_a, l1_b]
    assert len(summary.results) == 2
    assert cfg["level1"]["cloud_mask"] == {"enabled": False}  # never mutated in place


def test_lipancora_exposes_opt_in_pbl_diagnostic_cli_with_optional_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    parser = lipancora._build_parser()
    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    assert "--pbl-diagnostic" in option_strings
    assert "--pbl-output-dir" in option_strings

    all_args = parser.parse_args(["--pbl-diagnostic"])
    assert all_args.pbl_diagnostic is True
    assert all_args.inputs == []
    assert all_args.pbl_output_dir is None

    processed = tmp_path / "processed"
    s1 = processed / "spu" / "2025" / "05" / "spu_20250510-0419Z_20250510-0620Z"
    s1.mkdir(parents=True)
    l1_a = s1 / "spu_20250510-0419Z_20250510-0620Z_L1.nc"
    l1_a.write_bytes(b"a")
    (s1 / "spu_20250510-0419Z_20250510-0620Z_L1_pbl.nc").write_bytes(b"pbl")

    seen: list[Path] = []

    def fake_pbl(path, cfg, logger, *, output_dir=None, root_dir=None):
        del logger, root_dir
        assert cfg["level1"]["pbl_diagnostic"]["enabled"] is True
        assert output_dir is None
        seen.append(Path(path))
        return ExecutionResult.success("level1.pbl_diagnostic", "ok", input_path=path)

    monkeypatch.setattr(lipancora, "run_level1_pbl_diagnostic", fake_pbl)
    cfg = {
        "directories": {"processed_data": str(processed)},
        "processing": {"incremental": True},
        "level1": {"pbl_diagnostic": {"enabled": False}},
        "_station_catalog": {"station": {"id": "spu", "timezone": "America/Sao_Paulo"}},
    }
    summary = lipancora._process_pbl_diagnostic(all_args, cfg, logging.getLogger("test.cli.pbl"))
    assert seen == [l1_a]
    assert len(summary.results) == 1
    assert cfg["level1"]["pbl_diagnostic"] == {"enabled": False}


def test_lipancora_radiosonde_only_cli_keeps_default_config_unchanged() -> None:
    from milgrau.config.loader import load_config
    from milgrau.level1.config import resolve_level1_config

    args = lipancora._build_parser().parse_args(
        ["--radiosonde-only", "-i", "spu_20251107-0900Z_20251107-1500Z"]
    )
    assert args.radiosonde_only
    canonical = load_config("config.yaml")
    selected = lipancora._radiosonde_only_config(canonical)
    assert selected["_radiosonde_only_mode"] is True
    assert resolve_level1_config(selected).atmosphere.source_priority == ("radiosonde", "ussa76")
    assert resolve_level1_config(selected).atmosphere.era5 is None
    assert resolve_level1_config(canonical).atmosphere.source_priority == ("era5", "radiosonde", "ussa76")
    assert canonical["level1"]["atmosphere"]["era5"]  # Never edit recipe in place.


def test_radiosonde_only_overrides_12h_only_not_normal_qa_policy() -> None:
    from milgrau.config.loader import load_config

    ordinary = load_config("config.yaml")
    original_max = ordinary["level1"]["atmosphere"]["radiosonde"][
        "max_time_delta_hours"
    ]
    radio = lipancora._radiosonde_only_config(ordinary)
    assert original_max == 6.0
    assert radio["level1"]["atmosphere"]["radiosonde"][
        "max_time_delta_hours"
    ] == 12.0
    assert ordinary["level1"]["atmosphere"]["radiosonde"][
        "max_time_delta_hours"
    ] == 6.0
    assert radio["level1"]["atmosphere"]["source_priority"] == ["radiosonde", "ussa76"]
    assert ordinary["level1"]["atmosphere"]["source_priority"] == ["era5", "radiosonde", "ussa76"]


def test_o04_execution_summary_and_finish_cli_surface_partial_products(caplog) -> None:
    import logging
    from milgrau.cli.common import finish_cli
    from milgrau.operations import ExecutionResult, ExecutionSummary

    partial_res = ExecutionResult.success(
        "level2.write",
        "Partial Level 2 written atomically",
        metadata={
            "pipeline": "L2",
            "product_status": "partial",
            "is_partial": True,
            "failed_wavelengths": "355",
        },
    )
    ok_res = ExecutionResult.success(
        "level2.complete",
        "Complete Level 2 generated",
        metadata={"pipeline": "L2", "product_status": "success", "is_partial": False},
    )
    summary = ExecutionSummary.from_results([partial_res, ok_res])
    assert summary.partial_count == 1
    assert summary.partial_results == (partial_res,)
    assert summary.to_dict()["partial_count"] == 1

    logger = logging.getLogger("test.o04.finish")
    with caplog.at_level(logging.INFO, logger=logger.name):
        code = finish_cli("milgrau-lebear", summary, logger)
    assert code == 0
    assert any(
        record.levelno == logging.WARNING and "1 partial product(s)" in record.getMessage()
        for record in caplog.records
    )
