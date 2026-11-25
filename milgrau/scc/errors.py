"""Leaf SCC exception types shared across client, backup, and workflow modules."""

from __future__ import annotations


class SCCRemoteError(RuntimeError):
    """Remote state is unavailable, rejected or ambiguous: do not blindly retry."""


class SCCAlreadyExists(SCCRemoteError):
    """Remote measurement already exists; deletion/replacement is unsupported."""
