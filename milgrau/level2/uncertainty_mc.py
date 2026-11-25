"""Selection-aware Monte Carlo for the elastic Level 2 retrieval.

The existing KFS Monte Carlo conditions on one already-selected reference. A
controlled synthetic experiment showed that this misses material uncertainty:
when noisy observations re-select different admissible reference cells, nominal
95% lower-column coverage drops even while every KFS realization is finite.

The implementation perturbs the *native* signal, rebuilds the progressive
representation, reruns Rayleigh QA and prioritized reference selection,
and only then evaluates KFS. Residual aerosol fraction ``f`` remains an outer
systematic scenario rather than a random draw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from milgrau.level2.adaptive_grid import UncertaintyMode
from milgrau.level2.high_column import (
    DEFAULT_PATH_START_ALTITUDE_M,
    DEFAULT_PROGRESSIVE_GRID_SCHEDULE,
    PreparedHighColumnProfile,
    catalogue_high_column_reference_cells,
    prepare_high_column_profile,
)
from milgrau.level2.high_column_selector import (
    DEFAULT_REFERENCE_SEARCH_RANGES_M,
    select_prioritized_high_column_reference,
)
from milgrau.level2.kfs import IntegrationMode, fernald_inversion
from milgrau.level2.rayleigh_candidates import fit_rayleigh_background


@dataclass(frozen=True, slots=True)
class NativeProfileInputs:
    """Native-grid signal and molecular profiles for one retrieval block."""

    range_corrected_signal: np.ndarray
    range_corrected_signal_error: np.ndarray
    molecular_backscatter: np.ndarray
    simulated_molecular_range_corrected_signal: np.ndarray
    altitude_m: np.ndarray


@dataclass(frozen=True, slots=True)
class RetrievalRunOptions:
    """Resolved scientific and Monte Carlo options for one two-sided retrieval."""

    aerosol_lidar_ratio_sr: float
    aerosol_lidar_ratio_std_sr: float
    residual_fractions: tuple[float, ...]
    n_iterations: int
    beta_ref_relative_std: float
    min_lidar_ratio_sr: float
    allow_negative_aerosol: bool
    seed: int | None
    max_relative_slope: float
    max_relative_variance: float
    min_valid_fraction: float
    uncertainty_mode: UncertaintyMode = "independent"
    progressive_grid_schedule: tuple[tuple[float, float], ...] = tuple(
        DEFAULT_PROGRESSIVE_GRID_SCHEDULE
    )
    reference_search_ranges_m: tuple[tuple[float, float], ...] = tuple(
        DEFAULT_REFERENCE_SEARCH_RANGES_M
    )
    background_fit_min_altitude_m: float | None = None
    background_fit_max_altitude_m: float | None = None
    rayleigh_window_m: float = 1000.0
    path_start_altitude_m: float = DEFAULT_PATH_START_ALTITUDE_M
    integration_mode: IntegrationMode = "two_sided"


@dataclass(frozen=True, slots=True)
class SelectionAwareMonteCarloResult:
    """Nested ``f`` scenarios with signal-noise-aware reference re-selection."""

    residual_aerosol_fraction_of_molecular: np.ndarray
    altitude_m: np.ndarray
    aerosol_backscatter_mean: np.ndarray
    aerosol_backscatter_random_std: np.ndarray
    aerosol_backscatter_random_q025: np.ndarray
    aerosol_backscatter_random_q975: np.ndarray
    aerosol_extinction_mean: np.ndarray
    aerosol_extinction_random_std: np.ndarray
    aerosol_extinction_random_q025: np.ndarray
    aerosol_extinction_random_q975: np.ndarray
    aerosol_backscatter_valid_count: np.ndarray
    aerosol_backscatter_valid_fraction: np.ndarray
    selection_success_count: int
    selection_success_fraction: float
    selected_reference_index_samples: np.ndarray
    selected_reference_altitude_m_samples: np.ndarray
    selected_reference_search_min_altitude_m_samples: np.ndarray
    selected_reference_search_range_index_samples: np.ndarray
    selected_reference_search_max_altitude_m_samples: np.ndarray
    background_offset_samples: np.ndarray
    background_offset_standard_error_samples: np.ndarray
    backward_endpoint_index_samples: np.ndarray
    backward_endpoint_altitude_m_samples: np.ndarray
    backward_termination_reason_samples: np.ndarray
    forward_endpoint_index_samples: np.ndarray
    forward_endpoint_altitude_m_samples: np.ndarray
    forward_termination_reason_samples: np.ndarray
    integration_mode: str
    n_iterations: int
    uncertainty_scope: str


@dataclass(slots=True)
class _MonteCarloBuffers:
    beta_sims: np.ndarray
    alpha_sims: np.ndarray
    selected_indices: np.ndarray
    selected_altitudes: np.ndarray
    selected_search_minima: np.ndarray
    selected_search_range_indices: np.ndarray
    selected_search_maxima: np.ndarray
    background_offsets: np.ndarray
    background_standard_errors: np.ndarray
    backward_endpoint_indices: np.ndarray
    backward_endpoint_altitudes: np.ndarray
    forward_endpoint_indices: np.ndarray
    forward_endpoint_altitudes: np.ndarray
    backward_termination_reasons: np.ndarray
    forward_termination_reasons: np.ndarray


def _finite_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return finite-only mean/std/2.5%/97.5% for simulation x altitude values."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("values must have shape (simulation, altitude).")
    n_altitude = array.shape[1]
    mean = np.full(n_altitude, np.nan, dtype=np.float64)
    std = np.full(n_altitude, np.nan, dtype=np.float64)
    q025 = np.full(n_altitude, np.nan, dtype=np.float64)
    q975 = np.full(n_altitude, np.nan, dtype=np.float64)
    for altitude_index in range(n_altitude):
        finite = array[:, altitude_index]
        finite = finite[np.isfinite(finite)]
        if finite.size:
            mean[altitude_index] = float(np.mean(finite))
            std[altitude_index] = float(np.std(finite))
            q025[altitude_index] = float(np.quantile(finite, 0.025))
            q975[altitude_index] = float(np.quantile(finite, 0.975))
    return mean, std, q025, q975


def _validate_mc_context(
    inputs: NativeProfileInputs,
    options: RetrievalRunOptions,
) -> tuple[
    NativeProfileInputs,
    np.ndarray,
    int,
    tuple[tuple[float, float], ...],
    tuple[float, float, float, float],
]:
    signal = np.asarray(inputs.range_corrected_signal, dtype=np.float64)
    signal_error = np.asarray(inputs.range_corrected_signal_error, dtype=np.float64)
    molecular = np.asarray(inputs.molecular_backscatter, dtype=np.float64)
    molecular_signal = np.asarray(inputs.simulated_molecular_range_corrected_signal, dtype=np.float64)
    native_altitude = np.asarray(inputs.altitude_m, dtype=np.float64)
    fractions = np.asarray(options.residual_fractions, dtype=np.float64)

    if not (
        signal.ndim
        == signal_error.ndim
        == molecular.ndim
        == molecular_signal.ndim
        == native_altitude.ndim
        == 1
    ):
        raise ValueError("all native Monte Carlo inputs must be one-dimensional.")
    if not (
        signal.shape
        == signal_error.shape
        == molecular.shape
        == molecular_signal.shape
        == native_altitude.shape
    ):
        raise ValueError("all native Monte Carlo inputs must have identical shapes.")
    if np.any(np.isfinite(signal_error) & (signal_error < 0.0)):
        raise ValueError("range_corrected_signal_error must be nonnegative where finite.")
    if fractions.ndim != 1 or fractions.size == 0:
        raise ValueError("residual_fractions must be a non-empty one-dimensional sequence.")
    if np.any(~np.isfinite(fractions)) or np.any(fractions < 0.0):
        raise ValueError("residual_fractions must contain finite non-negative values.")
    if np.unique(fractions).size != fractions.size:
        raise ValueError("residual_fractions must not contain duplicate scenarios.")
    if options.integration_mode not in {"backward", "forward", "two_sided"}:
        raise ValueError("integration_mode must be 'backward', 'forward', or 'two_sided'.")

    iterations = int(options.n_iterations)
    if iterations <= 0:
        raise ValueError("n_iterations must be positive.")
    if not np.isfinite(options.aerosol_lidar_ratio_sr) or options.aerosol_lidar_ratio_sr <= 0.0:
        raise ValueError("aerosol_lidar_ratio_sr must be finite and positive.")
    if (
        not np.isfinite(options.aerosol_lidar_ratio_std_sr)
        or options.aerosol_lidar_ratio_std_sr < 0.0
    ):
        raise ValueError("aerosol_lidar_ratio_std_sr must be finite and nonnegative.")
    if not np.isfinite(options.beta_ref_relative_std) or options.beta_ref_relative_std < 0.0:
        raise ValueError("beta_ref_relative_std must be finite and nonnegative.")

    prioritized_ranges = tuple(
        (float(lower), float(upper)) for lower, upper in options.reference_search_ranges_m
    )
    if not prioritized_ranges:
        raise ValueError("reference_search_ranges_m must not be empty.")
    catalogue_min = min(lower for lower, _upper in prioritized_ranges)
    catalogue_max = max(upper for _lower, upper in prioritized_ranges)
    background_min = (
        catalogue_min
        if options.background_fit_min_altitude_m is None
        else float(options.background_fit_min_altitude_m)
    )
    background_max = (
        catalogue_max
        if options.background_fit_max_altitude_m is None
        else float(options.background_fit_max_altitude_m)
    )
    normalized_inputs = NativeProfileInputs(
        range_corrected_signal=signal,
        range_corrected_signal_error=signal_error,
        molecular_backscatter=molecular,
        simulated_molecular_range_corrected_signal=molecular_signal,
        altitude_m=native_altitude,
    )
    return (
        normalized_inputs,
        fractions,
        iterations,
        prioritized_ranges,
        (catalogue_min, catalogue_max, background_min, background_max),
    )


def _allocate_mc_buffers(n_fraction: int, iterations: int, n_altitude: int) -> _MonteCarloBuffers:
    beta_sims = np.full((n_fraction, iterations, n_altitude), np.nan, dtype=np.float64)
    return _MonteCarloBuffers(
        beta_sims=beta_sims,
        alpha_sims=np.full_like(beta_sims, np.nan),
        selected_indices=np.full(iterations, -1, dtype=np.int32),
        selected_altitudes=np.full(iterations, np.nan, dtype=np.float64),
        selected_search_minima=np.full(iterations, np.nan, dtype=np.float64),
        selected_search_range_indices=np.full(iterations, -1, dtype=np.int16),
        selected_search_maxima=np.full(iterations, np.nan, dtype=np.float64),
        background_offsets=np.full(iterations, np.nan, dtype=np.float64),
        background_standard_errors=np.full(iterations, np.nan, dtype=np.float64),
        backward_endpoint_indices=np.full((n_fraction, iterations), -1, dtype=np.int32),
        backward_endpoint_altitudes=np.full((n_fraction, iterations), np.nan, dtype=np.float64),
        forward_endpoint_indices=np.full((n_fraction, iterations), -1, dtype=np.int32),
        forward_endpoint_altitudes=np.full((n_fraction, iterations), np.nan, dtype=np.float64),
        backward_termination_reasons=np.full((n_fraction, iterations), "not_evaluated", dtype="U40"),
        forward_termination_reasons=np.full((n_fraction, iterations), "not_evaluated", dtype="U40"),
    )


def _run_mc_realization(
    iteration: int,
    inputs: NativeProfileInputs,
    options: RetrievalRunOptions,
    baseline_prepared: PreparedHighColumnProfile,
    buffers: _MonteCarloBuffers,
    *,
    perturbed_native: np.ndarray,
    lidar_ratio: float,
    beta_ref_z: float,
    fractions: np.ndarray,
    prioritized_ranges: tuple[tuple[float, float], ...],
    spans: tuple[float, float, float, float],
) -> None:
    catalogue_min, catalogue_max, background_min, background_max = spans
    background_fit = fit_rayleigh_background(
        perturbed_native,
        inputs.simulated_molecular_range_corrected_signal,
        inputs.altitude_m,
        min_altitude_m=background_min,
        max_altitude_m=background_max,
        measured_signal_error=inputs.range_corrected_signal_error,
    )
    if not background_fit.success:
        return
    buffers.background_offsets[iteration] = float(background_fit.background_offset)
    buffers.background_standard_errors[iteration] = float(
        background_fit.background_offset_standard_error
    )
    corrected_native = (
        perturbed_native - float(background_fit.background_offset) * inputs.altitude_m**2
    )

    prepared = prepare_high_column_profile(
        range_corrected_signal=corrected_native,
        range_corrected_signal_error=inputs.range_corrected_signal_error,
        molecular_backscatter=inputs.molecular_backscatter,
        altitude_m=inputs.altitude_m,
        uncertainty_mode=options.uncertainty_mode,
        schedule=options.progressive_grid_schedule,
        grid=baseline_prepared.grid,
    )
    if not np.array_equal(prepared.grid.altitude_m, baseline_prepared.grid.altitude_m):
        raise RuntimeError("progressive-grid geometry changed across MC realizations.")
    catalogue = catalogue_high_column_reference_cells(
        prepared=prepared,
        native_range_corrected_signal=corrected_native,
        native_range_corrected_signal_error=inputs.range_corrected_signal_error,
        native_simulated_molecular_signal=inputs.simulated_molecular_range_corrected_signal,
        native_altitude_m=inputs.altitude_m,
        search_min_altitude_m=catalogue_min,
        search_max_altitude_m=float(catalogue_max),
        rayleigh_window_m=float(options.rayleigh_window_m),
        max_relative_slope=float(options.max_relative_slope),
        max_relative_variance=float(options.max_relative_variance),
        min_valid_fraction=float(options.min_valid_fraction),
        path_start_altitude_m=float(options.path_start_altitude_m),
    )
    try:
        range_selection = select_prioritized_high_column_reference(
            catalogue, search_ranges_m=prioritized_ranges
        )
    except ValueError:
        return

    selected = range_selection.reference
    ref_idx = int(selected.cell_index)
    buffers.selected_indices[iteration] = ref_idx
    buffers.selected_altitudes[iteration] = float(selected.altitude_m)
    buffers.selected_search_minima[iteration] = float(range_selection.search_min_altitude_m)
    buffers.selected_search_maxima[iteration] = float(range_selection.search_max_altitude_m)
    buffers.selected_search_range_indices[iteration] = int(range_selection.search_range_index)

    for fraction_index, fraction in enumerate(fractions):
        beta_ref_mean = float(prepared.molecular_backscatter[ref_idx]) * (1.0 + float(fraction))
        beta_ref = beta_ref_mean + (
            abs(beta_ref_mean) * float(options.beta_ref_relative_std) * beta_ref_z
        )
        try:
            beta, diagnostics = fernald_inversion(
                prepared.range_corrected_signal,
                prepared.grid.altitude_m,
                prepared.molecular_backscatter,
                lidar_ratio,
                beta_ref,
                ref_idx,
                altitude_units="m",
                min_lidar_ratio=float(options.min_lidar_ratio_sr),
                allow_negative_aerosol=bool(options.allow_negative_aerosol),
                mode=options.integration_mode,
                return_diagnostics=True,
            )
        except ValueError:
            continue
        beta_array = np.asarray(beta, dtype=np.float64)
        buffers.beta_sims[fraction_index, iteration, :] = beta_array
        buffers.backward_endpoint_indices[fraction_index, iteration] = int(
            diagnostics["backward_endpoint_index"]
        )
        buffers.backward_endpoint_altitudes[fraction_index, iteration] = float(
            diagnostics["backward_endpoint_altitude_m"]
        )
        buffers.backward_termination_reasons[fraction_index, iteration] = str(
            diagnostics["backward_termination_reason"]
        )
        buffers.forward_endpoint_indices[fraction_index, iteration] = int(
            diagnostics["forward_endpoint_index"]
        )
        buffers.forward_endpoint_altitudes[fraction_index, iteration] = float(
            diagnostics["forward_endpoint_altitude_m"]
        )
        buffers.forward_termination_reasons[fraction_index, iteration] = str(
            diagnostics["forward_termination_reason"]
        )
        finite_beta = np.isfinite(beta_array)
        buffers.alpha_sims[fraction_index, iteration, finite_beta] = (
            beta_array[finite_beta] * lidar_ratio
        )


def _summarize_mc_ensemble(
    buffers: _MonteCarloBuffers,
    fractions: np.ndarray,
    output_altitude: np.ndarray,
    iterations: int,
    integration_mode: str,
) -> SelectionAwareMonteCarloResult:
    beta_means, beta_stds, beta_q025, beta_q975 = [], [], [], []
    alpha_means, alpha_stds, alpha_q025, alpha_q975 = [], [], [], []
    for fraction_index in range(fractions.size):
        b_mean, b_std, b_q025, b_q975 = _finite_stats(buffers.beta_sims[fraction_index])
        a_mean, a_std, a_q025, a_q975 = _finite_stats(buffers.alpha_sims[fraction_index])
        beta_means.append(b_mean)
        beta_stds.append(b_std)
        beta_q025.append(b_q025)
        beta_q975.append(b_q975)
        alpha_means.append(a_mean)
        alpha_stds.append(a_std)
        alpha_q025.append(a_q025)
        alpha_q975.append(a_q975)

    valid_count = np.count_nonzero(np.isfinite(buffers.beta_sims), axis=1).astype(np.int32)
    selection_success_count = int(np.count_nonzero(buffers.selected_indices >= 0))
    return SelectionAwareMonteCarloResult(
        residual_aerosol_fraction_of_molecular=fractions.copy(),
        altitude_m=np.asarray(output_altitude, dtype=np.float64),
        aerosol_backscatter_mean=np.stack(beta_means, axis=0),
        aerosol_backscatter_random_std=np.stack(beta_stds, axis=0),
        aerosol_backscatter_random_q025=np.stack(beta_q025, axis=0),
        aerosol_backscatter_random_q975=np.stack(beta_q975, axis=0),
        aerosol_extinction_mean=np.stack(alpha_means, axis=0),
        aerosol_extinction_random_std=np.stack(alpha_stds, axis=0),
        aerosol_extinction_random_q025=np.stack(alpha_q025, axis=0),
        aerosol_extinction_random_q975=np.stack(alpha_q975, axis=0),
        aerosol_backscatter_valid_count=valid_count,
        aerosol_backscatter_valid_fraction=valid_count.astype(np.float64) / float(iterations),
        selection_success_count=selection_success_count,
        selection_success_fraction=float(selection_success_count / iterations),
        selected_reference_index_samples=buffers.selected_indices,
        selected_reference_altitude_m_samples=buffers.selected_altitudes,
        selected_reference_search_min_altitude_m_samples=buffers.selected_search_minima,
        selected_reference_search_range_index_samples=buffers.selected_search_range_indices,
        selected_reference_search_max_altitude_m_samples=buffers.selected_search_maxima,
        background_offset_samples=buffers.background_offsets,
        background_offset_standard_error_samples=buffers.background_standard_errors,
        backward_endpoint_index_samples=buffers.backward_endpoint_indices,
        backward_endpoint_altitude_m_samples=buffers.backward_endpoint_altitudes,
        backward_termination_reason_samples=buffers.backward_termination_reasons,
        forward_endpoint_index_samples=buffers.forward_endpoint_indices,
        forward_endpoint_altitude_m_samples=buffers.forward_endpoint_altitudes,
        forward_termination_reason_samples=buffers.forward_termination_reasons,
        integration_mode=str(integration_mode),
        n_iterations=iterations,
        uncertainty_scope=(
            "selection_aware_native_signal_noise_with_per_realization_robust_background_"
            "refit_plus_lidar_ratio_and_reference_boundary_dispersion_with_prioritized_"
            "reference_fallback_and_outer_fixed_f_scenarios"
        ),
    )


def run_selection_aware_monte_carlo_resolved(
    inputs: NativeProfileInputs,
    options: RetrievalRunOptions,
) -> SelectionAwareMonteCarloResult:
    """Internal dataclass-based entry point for selection-aware Monte Carlo."""
    norm_inputs, fractions, iterations, prioritized_ranges, spans = _validate_mc_context(
        inputs, options
    )
    baseline_prepared = prepare_high_column_profile(
        range_corrected_signal=norm_inputs.range_corrected_signal,
        range_corrected_signal_error=norm_inputs.range_corrected_signal_error,
        molecular_backscatter=norm_inputs.molecular_backscatter,
        altitude_m=norm_inputs.altitude_m,
        uncertainty_mode=options.uncertainty_mode,
        schedule=options.progressive_grid_schedule,
    )
    output_altitude = baseline_prepared.grid.altitude_m
    buffers = _allocate_mc_buffers(fractions.size, iterations, output_altitude.size)

    rng = np.random.default_rng(options.seed)
    signal_noise = rng.standard_normal((iterations, norm_inputs.range_corrected_signal.size))
    lr_samples = np.maximum(
        rng.normal(
            float(options.aerosol_lidar_ratio_sr),
            float(options.aerosol_lidar_ratio_std_sr),
            size=iterations,
        ),
        float(options.min_lidar_ratio_sr),
    )
    beta_ref_standard_normal = rng.standard_normal(iterations)

    signal = norm_inputs.range_corrected_signal
    signal_error = norm_inputs.range_corrected_signal_error
    finite_error = np.isfinite(signal_error)
    for iteration in range(iterations):
        perturbed_native = signal.copy()
        perturbed_native[finite_error] = (
            signal[finite_error] + signal_error[finite_error] * signal_noise[iteration, finite_error]
        )
        _run_mc_realization(
            iteration,
            norm_inputs,
            options,
            baseline_prepared,
            buffers,
            perturbed_native=perturbed_native,
            lidar_ratio=float(lr_samples[iteration]),
            beta_ref_z=float(beta_ref_standard_normal[iteration]),
            fractions=fractions,
            prioritized_ranges=prioritized_ranges,
            spans=spans,
        )

    return _summarize_mc_ensemble(
        buffers, fractions, output_altitude, iterations, str(options.integration_mode)
    )


def run_selection_aware_monte_carlo(
    *,
    range_corrected_signal: np.ndarray,
    range_corrected_signal_error: np.ndarray,
    molecular_backscatter: np.ndarray,
    simulated_molecular_range_corrected_signal: np.ndarray,
    altitude_m: np.ndarray,
    aerosol_lidar_ratio_sr: float,
    aerosol_lidar_ratio_std_sr: float,
    residual_fractions: np.ndarray | list[float] | tuple[float, ...],
    n_iterations: int,
    beta_ref_relative_std: float,
    min_lidar_ratio_sr: float,
    allow_negative_aerosol: bool,
    seed: int | None,
    max_relative_slope: float,
    max_relative_variance: float,
    min_valid_fraction: float,
    uncertainty_mode: UncertaintyMode = "independent",
    progressive_grid_schedule: Sequence[tuple[float, float]] = (
        DEFAULT_PROGRESSIVE_GRID_SCHEDULE
    ),
    reference_search_ranges_m: Sequence[tuple[float, float]] = (
        DEFAULT_REFERENCE_SEARCH_RANGES_M
    ),
    background_fit_min_altitude_m: float | None = None,
    background_fit_max_altitude_m: float | None = None,
    rayleigh_window_m: float = 1000.0,
    path_start_altitude_m: float = DEFAULT_PATH_START_ALTITUDE_M,
    integration_mode: IntegrationMode = "two_sided",
) -> SelectionAwareMonteCarloResult:
    """Propagate native signal noise through reference selection and KFS.

    Each realization uses one native signal perturbation for both selection and
    inversion, preserving their statistical dependence. The selector attempts
    the declared reference ranges in order (default 10--15 km, then 5--20 km),
    so fallback itself is part of the random ensemble. The same selected
    reference and signal realization is evaluated for every caller-declared
    ``f`` scenario.

    The callable and productive default is two-sided. No valid-fraction
    threshold is imposed.
    """
    inputs = NativeProfileInputs(
        range_corrected_signal=range_corrected_signal,
        range_corrected_signal_error=range_corrected_signal_error,
        molecular_backscatter=molecular_backscatter,
        simulated_molecular_range_corrected_signal=simulated_molecular_range_corrected_signal,
        altitude_m=altitude_m,
    )
    options = RetrievalRunOptions(
        aerosol_lidar_ratio_sr=aerosol_lidar_ratio_sr,
        aerosol_lidar_ratio_std_sr=aerosol_lidar_ratio_std_sr,
        residual_fractions=tuple(float(v) for v in residual_fractions),
        n_iterations=n_iterations,
        beta_ref_relative_std=beta_ref_relative_std,
        min_lidar_ratio_sr=min_lidar_ratio_sr,
        allow_negative_aerosol=allow_negative_aerosol,
        seed=seed,
        max_relative_slope=max_relative_slope,
        max_relative_variance=max_relative_variance,
        min_valid_fraction=min_valid_fraction,
        uncertainty_mode=uncertainty_mode,
        progressive_grid_schedule=tuple(
            (float(start), float(width)) for start, width in progressive_grid_schedule
        ),
        reference_search_ranges_m=tuple(
            (float(lower), float(upper)) for lower, upper in reference_search_ranges_m
        ),
        background_fit_min_altitude_m=background_fit_min_altitude_m,
        background_fit_max_altitude_m=background_fit_max_altitude_m,
        rayleigh_window_m=rayleigh_window_m,
        path_start_altitude_m=path_start_altitude_m,
        integration_mode=integration_mode,
    )
    return run_selection_aware_monte_carlo_resolved(inputs, options)
