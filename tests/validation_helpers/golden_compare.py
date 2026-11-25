"""Structural and numerical comparator for MILGRAU Golden Baselines (G03).

Compares reference vs candidate NetCDF products across L0, L1, and L2 enforcing:
- identical dimensions, coordinates, variable sets, and per-variable dims;
- exact equality for integer, boolean, string, datetime, and flag/mask variables;
- exact NaN-pattern equivalence for floating-point variables (NaN != 0);
- stage-appropriate numerical tolerances (L0: 1e-12, L1: 1e-7, L2: 1e-6);
- equality of non-volatile global scientific attributes;
- quantitative per-variable diff metrics for Phase C equivalence checks and
  Phase D versioned scientific impact reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import xarray as xr

STAGE_DEFAULT_TOLERANCES: Mapping[str, tuple[float, float]] = {
    "L0": (1.0e-12, 1.0e-12),
    "L1": (1.0e-7, 1.0e-7),
    "L2": (1.0e-6, 1.0e-6),
}

VOLATILE_GLOBAL_ATTRS: frozenset[str] = frozenset(
    {
        "processing_timestamp_utc",
        "created_at_utc",
        "creation_date",
        "history",
        "source_level0",
        "source_level1",
        "source_code_sha256",
        "git_commit",
        "git_revision",
        "git_dirty",
        "software_version",
        "incremental_stage_code_sha256",
        "incremental_stage_recipe_sha256",
        "incremental_stage_inputs_sha256",
        "runtime_python_version",
        "runtime_platform",
        "runtime_packages_json",
    }
)

VOLATILE_VARIABLES: frozenset[str] = frozenset(
    {
        "processing_configuration_yaml",
        "station_configuration_yaml",
    }
)


@dataclass(frozen=True, slots=True)
class GoldenDifference:
    """One structural, attribute, NaN-pattern, flag, or numerical discrepancy."""

    category: str
    target: str
    detail: str


@dataclass(frozen=True, slots=True)
class GoldenComparisonReport:
    """Auditable comparison result between a golden reference and a candidate NetCDF."""

    stage: str
    reference_path: str
    candidate_path: str
    atol: float
    rtol: float
    differences: tuple[GoldenDifference, ...] = ()
    max_abs_diff_by_var: Mapping[str, float] = field(default_factory=dict)
    max_rel_diff_by_var: Mapping[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return len(self.differences) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "reference_path": self.reference_path,
            "candidate_path": self.candidate_path,
            "atol": self.atol,
            "rtol": self.rtol,
            "difference_count": len(self.differences),
            "differences": [
                {"category": d.category, "target": d.target, "detail": d.detail}
                for d in self.differences
            ],
            "max_abs_diff_by_var": dict(self.max_abs_diff_by_var),
            "max_rel_diff_by_var": dict(self.max_rel_diff_by_var),
        }

    def format_summary(self) -> str:
        status = "PASS" if self.passed else f"FAIL ({len(self.differences)} differences)"
        lines = [f"[{self.stage}] {status} | atol={self.atol:g}, rtol={self.rtol:g}"]
        for diff in self.differences[:25]:
            lines.append(f"  - [{diff.category}] {diff.target}: {diff.detail}")
        if len(self.differences) > 25:
            lines.append(f"  ... and {len(self.differences) - 25} more difference(s)")
        return "\n".join(lines)


def _is_volatile_attr(name: str) -> bool:
    return (
        name in VOLATILE_GLOBAL_ATTRS
        or name.startswith("runtime_")
        or name.startswith("incremental_")
    )


def _attr_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (float, np.floating)) and isinstance(right, (float, np.floating)):
        if np.isnan(left) and np.isnan(right):
            return True
        return bool(np.isclose(float(left), float(right), rtol=1.0e-12, atol=1.0e-12))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return bool(np.array_equal(np.asarray(left), np.asarray(right)))
    return bool(left == right)


def compare_datasets(
    ref: xr.Dataset,
    cand: xr.Dataset,
    *,
    stage: str,
    atol: float | None = None,
    rtol: float | None = None,
    reference_label: str = "<reference>",
    candidate_label: str = "<candidate>",
) -> GoldenComparisonReport:
    """Compare two in-memory MILGRAU datasets according to golden regression rules."""
    stage_key = str(stage).strip().upper()
    if stage_key not in STAGE_DEFAULT_TOLERANCES:
        raise ValueError(
            f"Unsupported stage {stage!r}; expected one of {sorted(STAGE_DEFAULT_TOLERANCES)}."
        )
    default_atol, default_rtol = STAGE_DEFAULT_TOLERANCES[stage_key]
    eff_atol = default_atol if atol is None else float(atol)
    eff_rtol = default_rtol if rtol is None else float(rtol)

    diffs: list[GoldenDifference] = []
    max_abs: dict[str, float] = {}
    max_rel: dict[str, float] = {}

    if dict(ref.sizes) != dict(cand.sizes):
        diffs.append(
            GoldenDifference(
                "dimensions",
                "sizes",
                f"ref={dict(ref.sizes)} != cand={dict(cand.sizes)}",
            )
        )

    ref_coords = set(ref.coords)
    cand_coords = set(cand.coords)
    if ref_coords != cand_coords:
        diffs.append(
            GoldenDifference(
                "coordinates",
                "names",
                f"missing={sorted(ref_coords - cand_coords)}, extra={sorted(cand_coords - ref_coords)}",
            )
        )

    ref_vars = set(ref.data_vars) - VOLATILE_VARIABLES
    cand_vars = set(cand.data_vars) - VOLATILE_VARIABLES
    if ref_vars != cand_vars:
        diffs.append(
            GoldenDifference(
                "variables",
                "names",
                f"missing={sorted(ref_vars - cand_vars)}, extra={sorted(cand_vars - ref_vars)}",
            )
        )

    all_common = sorted((ref_coords & cand_coords) | (ref_vars & cand_vars))
    for name in all_common:
        a_da = ref[name]
        b_da = cand[name]
        if a_da.dims != b_da.dims:
            diffs.append(GoldenDifference("dims", name, f"ref={a_da.dims} != cand={b_da.dims}"))
            continue
        a = np.asarray(a_da.values)
        b = np.asarray(b_da.values)
        if a.shape != b.shape:
            diffs.append(GoldenDifference("shape", name, f"ref={a.shape} != cand={b.shape}"))
            continue

        if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
            a_f = a.astype(np.float64, copy=False)
            b_f = b.astype(np.float64, copy=False)
            a_nan = np.isnan(a_f)
            b_nan = np.isnan(b_f)
            if not np.array_equal(a_nan, b_nan):
                n_mismatch = int(np.count_nonzero(a_nan != b_nan))
                diffs.append(
                    GoldenDifference(
                        "missingness",
                        name,
                        f"NaN mask differs at {n_mismatch} element(s) (NaN must never turn into finite/0).",
                    )
                )
                continue
            finite = np.isfinite(a_f) & np.isfinite(b_f)
            if np.any(finite):
                abs_diff = np.abs(a_f[finite] - b_f[finite])
                denom = np.maximum(np.abs(a_f[finite]), 1.0e-300)
                rel_diff = abs_diff / denom
                max_abs[name] = float(np.max(abs_diff))
                max_rel[name] = float(np.max(rel_diff))
            else:
                max_abs[name] = 0.0
                max_rel[name] = 0.0
            if not np.allclose(a_f, b_f, rtol=eff_rtol, atol=eff_atol, equal_nan=True):
                diffs.append(
                    GoldenDifference(
                        "numeric",
                        name,
                        f"max_abs={max_abs[name]:.3e}, max_rel={max_rel[name]:.3e} "
                        f"(limits atol={eff_atol:g}, rtol={eff_rtol:g})",
                    )
                )
        elif np.issubdtype(a.dtype, np.datetime64) and np.issubdtype(b.dtype, np.datetime64):
            a_ns = a.astype("datetime64[ns]")
            b_ns = b.astype("datetime64[ns]")
            a_nat = np.isnat(a_ns)
            b_nat = np.isnat(b_ns)
            if not np.array_equal(a_nat, b_nat) or not np.array_equal(a_ns[~a_nat], b_ns[~b_nat]):
                diffs.append(GoldenDifference("datetime", name, "datetime values or NaT positions differ."))
        elif a.dtype.kind in {"U", "S", "O"} or b.dtype.kind in {"U", "S", "O"}:
            if not np.array_equal(a.astype(str), b.astype(str)):
                diffs.append(GoldenDifference("text", name, "string/categorical values differ."))
        else:
            if not np.array_equal(a, b):
                n_diff = int(np.count_nonzero(a != b))
                diffs.append(
                    GoldenDifference("exact", name, f"integer/flag values differ at {n_diff} element(s).")
                )

    ref_attrs = {k: v for k, v in ref.attrs.items() if not _is_volatile_attr(k)}
    cand_attrs = {k: v for k, v in cand.attrs.items() if not _is_volatile_attr(k)}
    for key in sorted(set(ref_attrs) | set(cand_attrs)):
        if key not in ref_attrs:
            diffs.append(GoldenDifference("attr", key, f"extra candidate attribute: {cand_attrs[key]!r}"))
        elif key not in cand_attrs:
            diffs.append(GoldenDifference("attr", key, f"missing reference attribute: {ref_attrs[key]!r}"))
        elif not _attr_equal(ref_attrs[key], cand_attrs[key]):
            diffs.append(
                GoldenDifference("attr", key, f"ref={ref_attrs[key]!r} != cand={cand_attrs[key]!r}")
            )

    return GoldenComparisonReport(
        stage=stage_key,
        reference_path=str(reference_label),
        candidate_path=str(candidate_label),
        atol=eff_atol,
        rtol=eff_rtol,
        differences=tuple(diffs),
        max_abs_diff_by_var=max_abs,
        max_rel_diff_by_var=max_rel,
    )


def compare_netcdf_files(
    reference_path: str | Path,
    candidate_path: str | Path,
    *,
    stage: str,
    atol: float | None = None,
    rtol: float | None = None,
) -> GoldenComparisonReport:
    """Open two NetCDF products and compare them with stage golden tolerances."""
    ref_p = Path(reference_path)
    cand_p = Path(candidate_path)
    with xr.open_dataset(ref_p, cache=False) as ref_ds, xr.open_dataset(cand_p, cache=False) as cand_ds:
        return compare_datasets(
            ref_ds,
            cand_ds,
            stage=stage,
            atol=atol,
            rtol=rtol,
            reference_label=str(ref_p),
            candidate_label=str(cand_p),
        )


__all__ = [
    "GoldenComparisonReport",
    "GoldenDifference",
    "STAGE_DEFAULT_TOLERANCES",
    "VOLATILE_GLOBAL_ATTRS",
    "compare_datasets",
    "compare_netcdf_files",
]


def _cli(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Compare a candidate MILGRAU NetCDF against a frozen golden reference."
    )
    parser.add_argument("stage", choices=sorted(STAGE_DEFAULT_TOLERANCES))
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)

    report = compare_netcdf_files(
        args.reference,
        args.candidate,
        stage=args.stage,
        atol=args.atol,
        rtol=args.rtol,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(report.format_summary())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
