"""Shared CLI guards and concise exit-code reporting."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

from milgrau.io.logging_utils import bind_log_context
from milgrau.operations import ExecutionResult, ExecutionStatus, ExecutionSummary



def add_input_argument(parser: argparse.ArgumentParser, *, source: str) -> None:
    """Add the shared flexible -i/--input selector to a primary CLI."""
    parser.add_argument(
        "-i",
        "--input",
        dest="inputs",
        action="append",
        nargs="+",
        default=[],
        metavar="SELECTOR",
        help=(
            f"{source}. Accepts session IDs such as "
            "spu_20250511-0012Z_20250511-0737Z, station-local dates (YYYYMMDD), "
            "or an explicit file/directory path. Repeatable."
        ),
    )

def run_guarded(stage: str, logger: logging.Logger, operation: Callable[[], ExecutionSummary]) -> ExecutionSummary:
    """Run one CLI operation and reserve exit code 2 for structural/unexpected failure."""
    try:
        summary = operation()
        if not isinstance(summary, ExecutionSummary):
            raise TypeError(f"{stage} returned {type(summary).__name__}; expected ExecutionSummary.")
        return summary
    except Exception as exc:
        failure_logger = bind_log_context(logger, stage="fatal")
        failure_logger.error("cannot run command: %s", exc)
        failure_logger.debug("CLI failure traceback", exc_info=True)
        return ExecutionSummary.from_results(
            [
                ExecutionResult.failure(
                    stage,
                    "Command could not run",
                    fatal=True,
                    cause=exc,
                    include_traceback=True,
                    metadata={"component": "cli"},
                )
            ]
        )


def finish_cli(name: str, summary: ExecutionSummary, logger: logging.Logger) -> int:
    """Log an operator-friendly summary and return the shell exit code."""
    counts = summary.counts
    summary_logger = bind_log_context(logger, stage="summary")
    summary_logger.info(
        "%d processed | %d skipped | %d with errors",
        counts[ExecutionStatus.OK],
        counts[ExecutionStatus.SKIPPED],
        counts[ExecutionStatus.ERROR],
    )
    if summary.partial_count > 0:
        summary_logger.warning(
            "%d partial product(s) present (missing wavelength/block coverage); inspect product metadata",
            summary.partial_count,
        )
    return int(summary.exit_code)
