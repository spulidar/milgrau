"""Session quality screening for Level 0 processing."""

from __future__ import annotations

import logging

import pandas as pd

from milgrau.io.logging_utils import bind_log_context
from milgrau.level0.common import safe_mode


def _screen_acquisition_rows(
    df: pd.DataFrame,
    *,
    tolerance_fraction: float,
    min_shot_tolerance: int,
    header_time_jitter_s: float,
) -> tuple[pd.DataFrame, pd.DataFrame, float | None, float | None]:
    """Apply one acquisition QA rule to one homogeneous measurement class."""
    if min_shot_tolerance < 0:
        raise ValueError("min_shot_tolerance must be non-negative.")
    if df.empty:
        return df.copy(), df.copy(), None, None

    rows = df.copy()
    shots = pd.to_numeric(rows["nshots"], errors="coerce")
    rates = pd.to_numeric(rows["laser_freq"], errors="coerce")
    durations = pd.to_numeric(rows["duration"], errors="coerce")

    positive_shots = shots[shots > 0]
    positive_rates = rates[rates > 0]
    if positive_shots.empty or positive_rates.empty:
        rejected = rows.copy()
        causes = []
        if positive_shots.empty:
            causes.append("no_positive_shot_count")
        if positive_rates.empty:
            causes.append("no_positive_laser_frequency")
        rejected["qa_rejection_reasons"] = ",".join(causes)
        return rows.iloc[0:0].copy(), rejected, None, None

    expected_shots = float(safe_mode(positive_shots.values))
    expected_rate = float(safe_mode(positive_rates.values))

    shot_limit = tolerance_fraction * expected_shots
    shot_deviation = abs(shots - expected_shots)
    fractional_bad_shots = (
        shot_deviation >= shot_limit if shot_limit > 0.0 else shot_deviation > 0.0
    )
    bad_shots = fractional_bad_shots & (shot_deviation > float(min_shot_tolerance))
    bad_rates = rates.isna() | (rates <= 0) | (abs(rates - expected_rate) > 1e-9)

    # Licel header timestamps have whole-second precision, whereas physical
    # acquisition durations can be fractional (e.g. 10 shots at 20 Hz = 0.5 s).
    # Validate each file against its own unrounded physical duration. A
    # quantized 0 s header duration is accepted only when the positive physical
    # duration itself lies within header_time_jitter_s; negative durations are
    # always rejected.
    physical_duration_s = shots / rates.where(rates > 0)
    nominal_duration_s = expected_shots / expected_rate
    bad_duration = (
        durations.isna()
        | (durations < 0)
        | physical_duration_s.isna()
        | ((durations - physical_duration_s).abs() > header_time_jitter_s)
    )

    bad_condition = shots.isna() | (shots <= 0) | bad_shots | bad_rates | bad_duration
    good = rows.loc[~bad_condition].copy()
    bad = rows.loc[bad_condition].copy()
    if not bad.empty:
        # Detailed rejection evidence stays with the individual raw file and
        # is emitted at DEBUG level; console QA remains concise.
        bad["qa_rejection_reasons"] = [
            ",".join(
                reason
                for reason, rejected in (
                    ("invalid_shots", bool(shots.isna().loc[index] or shots.loc[index] <= 0)),
                    ("shot_count_outlier", bool(bad_shots.loc[index])),
                    ("laser_frequency_mismatch", bool(bad_rates.loc[index])),
                    ("invalid_or_inconsistent_duration", bool(bad_duration.loc[index])),
                )
                if rejected
            )
            for index in bad.index
        ]
    if not good.empty:
        good["qa_nominal_shots"] = expected_shots
        good["qa_nominal_laser_freq_hz"] = expected_rate
        good["qa_nominal_duration_s"] = nominal_duration_s
        good["qa_header_duration_adjustment_s"] = nominal_duration_s - pd.to_numeric(
            good["duration"], errors="coerce"
        )

    return good, bad, expected_shots, nominal_duration_s


def filter_laser_shots(
    df_raw: pd.DataFrame,
    logger: logging.Logger,
    *,
    tolerance_fraction: float,
    min_shot_tolerance: int = 0,
    header_time_jitter_s: float,
) -> pd.DataFrame:
    """Apply explicitly configured acquisition QA to measurements and dark currents.

    Malformed acquisition groups are rejected locally. Unexpected implementation
    failures propagate so programming/runtime defects cannot silently masquerade
    as ordinary measurement rejection.
    """
    good_groups = []

    for session_id, group in df_raw.dropna(subset=["session_id"]).groupby("session_id"):
        qa_logger = bind_log_context(logger, session_id=str(session_id), stage="qa")
        try:
            df_meas = group[group["meas_type"] == "measurements"].copy()
            df_dc = group[group["meas_type"] == "dark_current"].copy()
            if df_meas.empty:
                qa_logger.warning("no measurement files after inventory")
                continue

            good_meas, bad_meas, expected_meas_shots, expected_meas_duration = _screen_acquisition_rows(
                df_meas,
                tolerance_fraction=tolerance_fraction,
                min_shot_tolerance=min_shot_tolerance,
                header_time_jitter_s=header_time_jitter_s,
            )
            good_dc, bad_dc, expected_dc_shots, expected_dc_duration = _screen_acquisition_rows(
                df_dc,
                tolerance_fraction=tolerance_fraction,
                min_shot_tolerance=min_shot_tolerance,
                header_time_jitter_s=header_time_jitter_s,
            )

            total_files = len(group)
            bad_files = len(bad_meas) + len(bad_dc)
            accepted_files = total_files - bad_files
            loss_percent = (bad_files / total_files) * 100.0 if total_files > 0 else 0.0
            zero_dur_meas = (
                int((pd.to_numeric(good_meas["duration"], errors="coerce") == 0).sum())
                if not good_meas.empty
                else 0
            )
            zero_dur_dc = (
                int((pd.to_numeric(good_dc["duration"], errors="coerce") == 0).sum())
                if not good_dc.empty
                else 0
            )
            message = f"{accepted_files}/{total_files} accepted | {bad_files} rejected"
            if loss_percent > 10.0:
                qa_logger.warning(message)
            else:
                qa_logger.info(message)

            qa_logger.debug(
                "measurement_rejects=%d dark_current_rejects=%d loss=%.1f%% | "
                "measurement_nominal_shots=%s measurement_nominal_duration_s=%s "
                "measurement_zero_duration_accepted=%d | "
                "dark_nominal_shots=%s dark_nominal_duration_s=%s "
                "dark_zero_duration_accepted=%d",
                len(bad_meas),
                len(bad_dc),
                loss_percent,
                expected_meas_shots,
                expected_meas_duration,
                zero_dur_meas,
                expected_dc_shots,
                expected_dc_duration,
                zero_dur_dc,
            )
            for rejected in (bad_meas, bad_dc):
                for raw in rejected.itertuples(index=False):
                    qa_logger.debug(
                        "QA rejected Licel: path=%s | kind=%s | reasons=%s | "
                        "nshots=%s | header_duration_s=%s | laser_freq_hz=%s",
                        raw.filepath,
                        raw.meas_type,
                        raw.qa_rejection_reasons,
                        raw.nshots,
                        raw.duration,
                        raw.laser_freq,
                    )

            good_group = pd.concat([good_meas, good_dc], ignore_index=True)
            if not good_group.empty:
                good_groups.append(good_group)
        except (KeyError, TypeError, ValueError) as exc:
            qa_logger.warning("invalid acquisition group rejected: %s", exc)
            qa_logger.debug("quality rejection details", exc_info=True)

    if not good_groups:
        return pd.DataFrame()
    return pd.concat(good_groups, ignore_index=True)
