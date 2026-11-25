"""Architecture guardrails that should stay scientifically neutral."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "milgrau"
TEST_ROOT = PACKAGE_ROOT.parent / "tests"
PUBLIC_PACKAGES = (
    "milgrau",
    "milgrau.config",
    "milgrau.io",
    "milgrau.level0",
    "milgrau.level1",
    "milgrau.level2",
    "milgrau.physics",
    "milgrau.viz",
)
LEVEL2_PRODUCTIVE_SCIENCE = (
    PACKAGE_ROOT / "level2" / "retrieval.py",
    PACKAGE_ROOT / "level2" / "signal_selection.py",
    PACKAGE_ROOT / "level2" / "retrieval_input_qa.py",
    PACKAGE_ROOT / "level2" / "two_sided_retrieval.py",
    PACKAGE_ROOT / "level2" / "uncertainty_mc.py",
    PACKAGE_ROOT / "level2" / "level2_dataset.py",
)
STRICT_STAGE_CONFIGS = (
    PACKAGE_ROOT / "level0" / "config.py",
    PACKAGE_ROOT / "level1" / "config.py",
    PACKAGE_ROOT / "level2" / "config.py",
)
REMOVED_COMPATIBILITY_MODULES = {
    "milgrau.level2._retrieval_impl",
    "milgrau.level2.atmosphere",
    "milgrau.level2.backward_retrieval",
    "milgrau.level2.optical_retrieval",
    "milgrau.level2.result_assembly",
    "milgrau.level2.support",
    "milgrau.level2.scientific_policy",
}
REMOVED_COMPATIBILITY_SYMBOLS = {
    ("milgrau.level1.common", "get_channel_constant"),
    ("milgrau.level1.common", "level1_output_path"),
}
SEMANTIC_MAPPING_NAMES = {
    "config",
    "inv_cfg",
    "fit_config",
    "gluing_config",
    "molecular_fit_config",
    "cloud_cfg",
}
STRICT_CONFIG_MAPPING_NAMES = SEMANTIC_MAPPING_NAMES | {
    "atmosphere",
    "calibration",
    "calibrations",
    "catalog",
    "channels",
    "directories",
    "fit_cfg",
    "gluing_cfg",
    "level0",
    "level1",
    "neutral",
    "pbl",
    "photon",
    "processing",
    "profile",
    "ratios",
    "resolved_station",
    "saturation",
    "section",
    "site",
    "station",
    "uncertainties",
    "values",
    "weather",
}


def _tree(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _is_structural_sentinel(node: ast.AST) -> bool:
    """Return whether a ``dict.get`` fallback only represents absence/structure."""
    if isinstance(node, ast.Constant):
        return node.value is None or node.value == ""
    if isinstance(node, (ast.Dict, ast.List, ast.Tuple)):
        return not getattr(node, "elts", None) and not getattr(node, "keys", None)
    return False


def test_public_all_entries_are_real_bound_symbols() -> None:
    """Every advertised package export must resolve after importing that package."""
    for module_name in PUBLIC_PACKAGES:
        module = importlib.import_module(module_name)
        for name in getattr(module, "__all__", ()):  # pragma: no branch - tiny public lists
            assert hasattr(module, name), f"{module_name}.__all__ advertises missing symbol {name!r}"


def test_productive_package_has_no_wildcard_imports() -> None:
    """Wildcard imports obscure ownership and can reintroduce import-order behavior."""
    offenders: list[str] = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                offenders.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno}")
    assert not offenders, "Wildcard imports are not allowed in milgrau: " + ", ".join(offenders)


def test_removed_compatibility_is_not_reimported() -> None:
    """Productive code and tests must use canonical owners after compatibility removal."""
    offenders: list[str] = []
    for root in (PACKAGE_ROOT, TEST_ROOT):
        for path in root.rglob("*.py"):
            for node in ast.walk(_tree(path)):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in REMOVED_COMPATIBILITY_MODULES:
                            offenders.append(
                                f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} imports removed {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if module in REMOVED_COMPATIBILITY_MODULES:
                        offenders.append(
                            f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} imports removed {module}"
                        )
                    for alias in node.names:
                        if (module, alias.name) in REMOVED_COMPATIBILITY_SYMBOLS:
                            offenders.append(
                                f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} imports removed {module}.{alias.name}"
                            )
    assert not offenders, "Removed compatibility must not be reintroduced: " + ", ".join(offenders)


def test_level2_productive_science_has_no_mapping_get_fallbacks() -> None:
    """Scientific settings in productive L2 paths must come from strict resolvers.

    This intentionally targets mappings whose names denote scientific/configuration
    state. Diagnostic dictionaries and non-scientific metadata may still use
    ``dict.get`` where absence is genuinely optional.
    """
    offenders: list[str] = []
    for path in LEVEL2_PRODUCTIVE_SCIENCE:
        for node in ast.walk(_tree(path)):
            if not isinstance(node, ast.Call) or len(node.args) < 2:
                continue
            function = node.func
            if not isinstance(function, ast.Attribute) or function.attr != "get":
                continue
            owner = function.value
            if isinstance(owner, ast.Name) and owner.id in SEMANTIC_MAPPING_NAMES:
                offenders.append(
                    f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} uses {owner.id}.get(..., fallback)"
                )
    assert not offenders, (
        "Productive Level 2 science must not hide missing configuration behind local defaults: "
        + ", ".join(offenders)
    )


def test_strict_stage_config_resolvers_have_no_semantic_literal_defaults() -> None:
    """L0/L1/L2 strict resolvers may use absence sentinels, not recipe defaults."""
    offenders: list[str] = []
    for path in STRICT_STAGE_CONFIGS:
        for node in ast.walk(_tree(path)):
            if not isinstance(node, ast.Call) or len(node.args) < 2:
                continue
            function = node.func
            if not isinstance(function, ast.Attribute) or function.attr != "get":
                continue
            owner = function.value
            if not isinstance(owner, ast.Name) or owner.id not in STRICT_CONFIG_MAPPING_NAMES:
                continue
            fallback = node.args[1]
            if not _is_structural_sentinel(fallback):
                offenders.append(
                    f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} uses "
                    f"{owner.id}.get(..., semantic fallback)"
                )
    assert not offenders, (
        "Strict stage configuration must fail or use an absence sentinel rather than invent a recipe value: "
        + ", ".join(offenders)
    )


def test_inert_gaussian_gluing_knob_only_exists_as_explicit_rejection() -> None:
    """The removed no-op threshold must not survive in recipe or processing fixtures."""
    config_text = (PACKAGE_ROOT.parent / "config.yaml").read_text(encoding="utf-8")
    assert "gaussian_threshold" not in config_text

    offenders: list[str] = []
    allowed = {
        PACKAGE_ROOT / "level2" / "config.py",
        TEST_ROOT / "test_code_quality_guards.py",
        TEST_ROOT / "test_level2_strict_config.py",
    }
    for root in (PACKAGE_ROOT, TEST_ROOT):
        for path in root.rglob("*.py"):
            if path in allowed:
                continue
            if "gaussian_threshold" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(PACKAGE_ROOT.parent)))
    assert not offenders, (
        "The inert gaussian_threshold setting must not remain outside its explicit rejection path: "
        + ", ".join(offenders)
    )


def test_a03_no_inverted_layer_imports_between_explorer_cli_and_io_level2() -> None:
    """Explorer must not import CLI modules, and IO contracts must not import level2."""
    offenders: list[str] = []
    for path in (PACKAGE_ROOT / "explorer").rglob("*.py"):
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("milgrau.cli"):
                offenders.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} -> {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("milgrau.cli"):
                        offenders.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} -> {alias.name}")
    for path in (PACKAGE_ROOT / "io").rglob("*.py"):
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("milgrau.level2"):
                offenders.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} -> {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("milgrau.level2"):
                        offenders.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} -> {alias.name}")
    assert not offenders, "Inverted architectural layer imports detected: " + ", ".join(offenders)


def test_a02_package_has_no_static_cyclic_import_pairs() -> None:
    """Productive milgrau modules must not contain static 2-module import cycles."""
    mods: dict[str, Path] = {}
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
        mod = ".".join(rel.parts)
        if mod.endswith(".__init__"):
            mod = mod[:-9]
        mods[mod] = path

    edges: dict[str, set[str]] = {mod: set() for mod in mods}
    for mod, path in mods.items():
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ImportFrom) and node.module in mods and node.module != mod:
                edges[mod].add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in mods and alias.name != mod:
                        edges[mod].add(alias.name)

    cycles = sorted(
        {
            tuple(sorted((a, b)))
            for a, targets in edges.items()
            for b in targets
            if a in edges.get(b, set())
        }
    )
    assert not cycles, f"Static cyclic import pairs detected: {cycles}"


def test_a01_refactored_level2_units_stay_under_150_lines() -> None:
    """Refactored L2 dataset, contract, and retrieval units stay cohesive (<=150 lines)."""
    targets = (
        (PACKAGE_ROOT / "level2" / "level2_dataset.py", "retrieve_wavelength", None),
        (PACKAGE_ROOT / "level2" / "level2_dataset.py", "build_level2_dataset", None),
        (PACKAGE_ROOT / "io" / "level2_contract.py", "validate_level2_contract", None),
        (PACKAGE_ROOT / "level2" / "two_sided_retrieval.py", "retrieve_two_sided_profile_resolved", 8),
        (PACKAGE_ROOT / "level2" / "uncertainty_mc.py", "run_selection_aware_monte_carlo_resolved", 8),
    )
    for path, func_name, max_params in targets:
        tree = _tree(path)
        matches = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == func_name
        ]
        assert len(matches) == 1, f"Expected single definition of {func_name} in {path}"
        fn = matches[0]
        length = (fn.end_lineno or fn.lineno) - fn.lineno + 1
        assert length <= 150, f"{path.name}:{func_name} is {length} lines (>150)"
        if max_params is not None:
            total_params = (
                len(fn.args.posonlyargs) + len(fn.args.args) + len(fn.args.kwonlyargs)
            )
            assert total_params <= max_params, (
                f"{path.name}:{func_name} has {total_params} params (>{max_params})"
            )
