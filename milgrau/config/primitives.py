"""Leaf validation primitives shared across station, SCC, stage, and viz configs."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any, Mapping


def require_mapping(
    value: Any,
    label: str,
    *,
    error_cls: type[Exception] = ValueError,
    prefix: str = "Configuration ",
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise error_cls(f"{prefix}{label} must be a mapping.")
    return value


def require_child_mapping(
    parent: Mapping[str, Any],
    key: str,
    path: str,
    *,
    error_cls: type[Exception] = ValueError,
) -> Mapping[str, Any]:
    if key not in parent:
        raise error_cls(f"Missing required configuration: {path}.{key}")
    value = parent[key]
    if not isinstance(value, Mapping):
        raise error_cls(f"Configuration {path}.{key} must be a mapping.")
    return value


def require_value(
    parent: Mapping[str, Any],
    key: str,
    path: str,
    *,
    error_cls: type[Exception] = ValueError,
) -> Any:
    if key not in parent:
        raise error_cls(f"Missing required configuration: {path}.{key}")
    return parent[key]


def require_exact_keys(
    section: Mapping[str, Any],
    required: set[str],
    label: str,
    *,
    error_cls: type[Exception] = ValueError,
) -> None:
    missing = sorted(required - set(section))
    unknown = sorted(set(section) - required)
    if missing or unknown:
        raise error_cls(
            f"Configuration {label} must contain exactly {sorted(required)}; "
            f"missing={missing}, unknown={unknown}."
        )


def require_allowed_keys(
    section: Mapping[str, Any],
    *,
    required: set[str],
    allowed: set[str],
    label: str,
    error_cls: type[Exception] = ValueError,
) -> None:
    missing = sorted(required - set(section))
    unknown = sorted(set(section) - allowed)
    if missing or unknown:
        raise error_cls(
            f"Configuration {label} has invalid structure; "
            f"missing={missing}, unknown={unknown}."
        )


def require_text(
    value: Any,
    label: str,
    *,
    error_cls: type[Exception] = ValueError,
    prefix: str = "Configuration ",
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error_cls(f"{prefix}{label} must be a non-empty string.")
    return value.strip()


def require_finite(
    value: Any,
    label: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
    error_cls: type[Exception] = ValueError,
    prefix: str = "Configuration ",
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise error_cls(f"{prefix}{label} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise error_cls(f"{prefix}{label} must be finite.")
    if positive and number <= 0.0:
        raise error_cls(f"{prefix}{label} must be positive.")
    if nonnegative and number < 0.0:
        raise error_cls(f"{prefix}{label} must be non-negative.")
    return number


def require_fraction(
    value: Any,
    label: str,
    *,
    error_cls: type[Exception] = ValueError,
) -> float:
    result = require_finite(value, label, error_cls=error_cls)
    if result < 0.0 or result > 1.0:
        raise error_cls(f"Configuration {label} must be between 0 and 1.")
    return result


def require_integer(
    value: Any,
    label: str,
    *,
    minimum: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise error_cls(f"Configuration {label} must be an integer.")
    result = int(value)
    if minimum is not None and result < minimum:
        raise error_cls(f"Configuration {label} must be at least {minimum}.")
    return result


def require_boolean(
    value: Any,
    label: str,
    *,
    error_cls: type[Exception] = ValueError,
) -> bool:
    if not isinstance(value, bool):
        raise error_cls(f"Configuration {label} must be a boolean.")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    return require_mapping(value, label, prefix="")


def _text(value: Any, label: str) -> str:
    return require_text(value, label, prefix="")


def _number(value: Any, label: str) -> float:
    return require_finite(value, label, prefix="")


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        raise ValueError(f"{label} must be a positive integer.")
    return int(value)


def _channel_wavelength_nm(channel_name: str) -> int | None:
    prefix = str(channel_name).split(".", 1)[0].strip()
    try:
        return int(prefix)
    except ValueError:
        return None
