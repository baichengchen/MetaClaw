from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional


SIMIR_NAME = "metaclaw.simir"
SIMIR_VERSION = "0.1"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def stable_id(value: str, *, prefix: str = "") -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "item"
    if prefix and not text.startswith(f"{prefix}_"):
        text = f"{prefix}_{text}"
    return text


def make_quantity(value: float, unit: str) -> Dict[str, Any]:
    return {"value": float(value), "unit": str(unit)}


def make_property(
    value: Any,
    unit: str = "",
    *,
    source_ref: str = "source_user",
    kind: str = "constant",
    valid_range: Optional[Mapping[str, Any]] = None,
    uncertainty: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "kind": kind,
        "value": value,
        "source_ref": source_ref,
    }
    if unit:
        payload["unit"] = unit
    if valid_range:
        payload["valid_range"] = dict(valid_range)
    if uncertainty:
        payload["uncertainty"] = dict(uncertainty)
    return payload


def make_source_ref(
    source_id: str,
    *,
    kind: str,
    label: str,
    uri: str = "",
    license_note: str = "",
) -> Dict[str, Any]:
    payload = {"id": source_id, "kind": kind, "label": label}
    if uri:
        payload["uri"] = uri
    if license_note:
        payload["license_note"] = license_note
    return payload


def identity_transform(
    *,
    translation: Optional[Iterable[float]] = None,
    rotation: Optional[Iterable[float]] = None,
    scale: Optional[Iterable[float]] = None,
) -> Dict[str, Any]:
    return {
        "translation": _vector3(translation, [0.0, 0.0, 0.0]),
        "rotation": {
            "kind": "euler_xyz",
            "value": _vector3(rotation, [0.0, 0.0, 0.0]),
        },
        "scale": _vector3(scale, [1.0, 1.0, 1.0]),
    }


def make_imported_asset_geometry(
    path: str,
    asset_format: str,
    *,
    import_options: Optional[Mapping[str, Any]] = None,
    import_transform: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the canonical SimIR geometry record for a local imported asset.

    Validation deliberately remains in :func:`validate_simir`; this constructor
    only normalizes separators and format spelling so producers emit one shape.
    """
    asset: Dict[str, Any] = {
        "path": str(path).replace("\\", "/"),
        "format": str(asset_format).strip().lower().lstrip("."),
    }
    if import_options is not None:
        asset["import_options"] = dict(import_options)
    if import_transform is not None:
        asset["import_transform"] = dict(import_transform)
    return {"kind": "imported_asset", "asset": asset}


def world_frame() -> Dict[str, Any]:
    return {
        "id": "world",
        "parent": None,
        "transform": identity_transform(),
    }


def make_frame(frame_id: str, *, parent: str = "world", translation: Optional[Iterable[float]] = None) -> Dict[str, Any]:
    return {
        "id": frame_id,
        "parent": parent,
        "transform": identity_transform(translation=translation),
    }


def material_from_em_properties(
    material_name: str,
    properties: Mapping[str, Any],
    *,
    source_ref: str,
) -> Dict[str, Any]:
    material_id = stable_id(material_name, prefix="mat")
    em: Dict[str, Any] = {}
    if "eps_r" in properties:
        em["relative_permittivity"] = make_property(properties["eps_r"], source_ref=source_ref)
    if "mu_r" in properties:
        em["relative_permeability"] = make_property(properties["mu_r"], source_ref=source_ref)
    if "loss_tangent" in properties:
        em["loss_tangent"] = make_property(properties["loss_tangent"], source_ref=source_ref)
    if "sigma_S_m" in properties:
        em["conductivity"] = make_property(properties["sigma_S_m"], "S/m", source_ref=source_ref)
    if "sigma" in properties:
        em["conductivity"] = make_property(properties["sigma"], "S/m", source_ref=source_ref)
    if "conductivity_s_per_m" in properties:
        em["conductivity"] = make_property(properties["conductivity_s_per_m"], "S/m", source_ref=source_ref)

    if not em:
        em["relative_permittivity"] = make_property(
            1.0,
            source_ref="source_assumption",
            valid_range={"notes": "Default placeholder-free assumption for unknown EM material; adapters must emit a loss warning before solve."},
        )

    return {
        "id": material_id,
        "name": str(material_name),
        "aliases": [str(material_name)],
        "domains": {"em": em},
        "composition": [],
        "provenance": [
            make_source_ref(
                source_ref,
                kind="user" if source_ref == "source_user" else "assumption",
                label="Legacy IR material property" if source_ref == "source_user" else "MetaClaw conversion assumption",
            )
        ],
        "backend_names": {},
    }


def build_simir_document(
    *,
    document_id: str,
    task_type: str,
    summary: str,
    units: Mapping[str, Any],
    frames: List[Mapping[str, Any]],
    materials: List[Mapping[str, Any]],
    nodes: List[Mapping[str, Any]],
    studies: List[Mapping[str, Any]],
    relations: Optional[List[Mapping[str, Any]]] = None,
    excitations: Optional[List[Mapping[str, Any]]] = None,
    sensors: Optional[List[Mapping[str, Any]]] = None,
    boundaries: Optional[List[Mapping[str, Any]]] = None,
    source_refs: Optional[List[Mapping[str, Any]]] = None,
    adapter_policy: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    all_frames: List[Mapping[str, Any]] = list(frames)
    if not any(frame.get("id") == "world" for frame in all_frames):
        all_frames.insert(0, world_frame())

    return {
        "schema": {"name": SIMIR_NAME, "version": SIMIR_VERSION},
        "metadata": {
            "id": document_id,
            "created_at": now_iso(),
            "intent": {
                "task_type": task_type,
                "summary": summary,
                "audience": "unknown",
                "metrics": [],
            },
            "source_refs": list(source_refs or []),
        },
        "units": dict(units),
        "frames": [dict(frame) for frame in all_frames],
        "materials": [dict(material) for material in materials],
        "nodes": [dict(node) for node in nodes],
        "relations": [dict(item) for item in (relations or [])],
        "excitations": [dict(item) for item in (excitations or [])],
        "sensors": [dict(item) for item in (sensors or [])],
        "boundaries": [dict(item) for item in (boundaries or [])],
        "studies": [dict(study) for study in studies],
        "adapter_policy": dict(
            adapter_policy
            or {
                "preferred_targets": [],
                "accuracy_mode": "screening",
                "require_loss_report": True,
                "allow_surrogates": True,
            }
        ),
    }


def _vector3(value: Optional[Iterable[float]], fallback: Iterable[float]) -> List[float]:
    raw = list(value if value is not None else fallback)
    if len(raw) != 3:
        raise ValueError(f"Expected 3-vector, got {raw!r}")
    return [float(item) for item in raw]
