"""Read-only schema-1 identity compatibility for retained AEDT edit evidence.

No active request, plan or evidence writer imports this module. New records use
schema 2 and the owned YAML codec. These exact historical bytes are available
only for a caller explicitly verifying an existing schema-1 document.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

LEGACY_SCHEMAS = frozenset({
    "metaclaw.aedt_edit_manifest/1.0",
    "metaclaw.aedt_edit_plan/1.0",
    "metaclaw.aedt_edit_evidence/1.0",
    "metaclaw.polar_srr_flowform_request/1.0",
    "metaclaw.polar_srr_flowform_plan/1.0",
    "metaclaw.polar_srr_flowform_evidence/1.0",
})


def retained_v1_identity_bytes(value: Mapping[str, Any]) -> bytes:
    """Encode an explicitly selected old identity body, without reading/writing files."""
    if (not isinstance(value, Mapping) or not isinstance(value.get("schema"), str)
            or value["schema"] not in LEGACY_SCHEMAS):
        raise ValueError("legacy identity compatibility accepts only retained schema-1 records")
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")
