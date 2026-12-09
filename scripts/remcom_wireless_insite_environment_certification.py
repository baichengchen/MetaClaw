"""Explicit Wireless InSite environment-qualification command.

This is the primary entry point.  The legacy
``remcom_environment_certification.py`` module remains importable only for
backward compatibility; both routes execute the same read-only, no-launch
implementation.
"""

from __future__ import annotations

try:
    from .remcom_environment_certification import (
        EVIDENCE_LIMITATIONS,
        WIRELESS_INSITE_ENVIRONMENT_EVIDENCE_SCHEMA,
        main,
        retain_environment_inventory,
        reverify_environment_inventory,
    )
except ImportError:  # Direct execution from the scripts directory.
    from remcom_environment_certification import (  # type: ignore[no-redef]
        EVIDENCE_LIMITATIONS,
        WIRELESS_INSITE_ENVIRONMENT_EVIDENCE_SCHEMA,
        main,
        retain_environment_inventory,
        reverify_environment_inventory,
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EVIDENCE_LIMITATIONS",
    "WIRELESS_INSITE_ENVIRONMENT_EVIDENCE_SCHEMA",
    "main",
    "retain_environment_inventory",
    "reverify_environment_inventory",
]
