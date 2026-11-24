"""Compatibility re-export of the Level 2 NetCDF contract validator.

The canonical contract implementation lives in ``milgrau.io.level2_contract``
so the I/O validation layer does not depend on Level 2 orchestration.
"""

from __future__ import annotations

from milgrau.io.level2_contract import validate_level2_contract

__all__ = ["validate_level2_contract"]
