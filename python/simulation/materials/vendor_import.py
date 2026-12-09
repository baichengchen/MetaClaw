from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .store import MaterialLibraryError, MaterialLibraryStore, create_empty_library_payload, normalize_material_key


AEDT_TOOL_NAME = "Ansys Electronics Desktop via PyAEDT"
REMCOM_TOOL_NAME = "Remcom Wireless InSite"
DEFAULT_REMCOM_ROOT = Path(r"C:\Program Files\Remcom")


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slug(value: str, *, prefix: str = "") -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").casefold()).strip("_")
    text = re.sub(r"_+", "_", text)
    return f"{prefix}{text or 'material'}"


def _stable_source_id(kind: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"source_{kind}_{digest}"


def _unique_id(base: str, seen: set[str]) -> str:
    candidate = base
    index = 2
    while candidate in seen:
        candidate = f"{base}_{index}"
        index += 1
    seen.add(candidate)
    return candidate


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise MaterialLibraryError(f"File does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MaterialLibraryError(f"Could not parse JSON file {path}: {exc}") from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.match(r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)", str(value or ""))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _quantity(value: Any, unit: str, *, source_id: str, basis: str = "constant", notes: Optional[str] = None) -> Dict[str, Any]:
    parsed = _parse_number(value)
    quantity_value: Any = parsed if parsed is not None else str(value)
    payload: Dict[str, Any] = {
        "value": quantity_value,
        "unit": unit,
        "basis": basis,
        "source_id": source_id,
    }
    if notes:
        payload["notes"] = notes
    return payload


def _tabular_quantity(rows: Sequence[Sequence[float]], value_index: int, unit: str, *, source_id: str, notes: str) -> Dict[str, Any]:
    values = [[float(row[0]), float(row[value_index])] for row in rows if len(row) > value_index]
    valid_ranges = []
    if values:
        freqs = [row[0] for row in values]
        valid_ranges.append({"min": min(freqs), "max": max(freqs), "unit": "Hz"})
    return {
        "value": values,
        "unit": unit,
        "basis": "tabular",
        "valid_ranges": valid_ranges,
        "source_id": source_id,
        "notes": notes,
    }


def _infer_class(name: str, props: Mapping[str, Any]) -> str:
    text = f"{name} {props.get('material_kind', '')} {props.get('material_type', '')}".casefold()
    conductivity = _parse_number(props.get("conductivity"))
    if "free space" in text or "freespace" in text or "vacuum" in text:
        return "vacuum"
    if "pec" in text or "perfect conductor" in text or "metal" in text:
        return "perfect_boundary"
    if conductivity is not None and conductivity >= 1.0e5:
        return "metal"
    if "water" in text:
        return "fluid"
    if "earth" in text or "sand" in text or "soil" in text:
        return "soil"
    if "forest" in text or "foliage" in text or "wood" in text:
        return "dielectric"
    return "dielectric"


def convert_aedt_export_to_library(
    exported_payload: Mapping[str, Any],
    *,
    source_path: Optional[Path] = None,
    tool_version: Optional[str] = None,
) -> Dict[str, Any]:
    materials_payload = exported_payload.get("materials")
    if not isinstance(materials_payload, Mapping):
        raise MaterialLibraryError("AEDT export must contain a `materials` object.")

    source_value = str(source_path) if source_path else "pyaedt-material-export"
    source_id = _stable_source_id("aedt", source_value)
    output = create_empty_library_payload()
    output["sources"].append(
        {
            "id": source_id,
            "kind": "vendor_library",
            "name": "AEDT material export",
            "vendor": "Ansys",
            "tool": AEDT_TOOL_NAME,
            "tool_version": tool_version,
            "path": str(source_path) if source_path else None,
            "license_note": "Imported from a local licensed AEDT/PyAEDT installation; usage remains subject to the local Ansys license.",
            "imported_by": "metaclaw.materials.vendor_import.convert_aedt_export_to_library",
            "imported_at": _now_utc(),
        }
    )

    seen: set[str] = set()
    for native_name in sorted(materials_payload):
        props = materials_payload[native_name]
        if not isinstance(props, Mapping):
            props = {"raw_value": props}
        material_id = _unique_id(_slug(str(native_name), prefix="aedt_"), seen)
        material = _material_from_aedt_props(material_id, str(native_name), props, source_id)
        output["materials"].append(material)

    MaterialLibraryStore(output)
    return output


def _material_from_aedt_props(material_id: str, native_name: str, props: Mapping[str, Any], source_id: str) -> Dict[str, Any]:
    em: Dict[str, Any] = {}
    thermal: Dict[str, Any] = {}
    mechanical: Dict[str, Any] = {}

    if "permittivity" in props:
        em["epsilon_r"] = _quantity(props["permittivity"], "1", source_id=source_id)
    if "permeability" in props:
        em["mu_r"] = _quantity(props["permeability"], "1", source_id=source_id)
    if "conductivity" in props:
        em["conductivity"] = _quantity(props["conductivity"], "S/m", source_id=source_id)
    if "dielectric_loss_tangent" in props:
        em["loss_tangent"] = _quantity(props["dielectric_loss_tangent"], "1", source_id=source_id)
    if "thermal_conductivity" in props:
        thermal["thermal_conductivity"] = _quantity(props["thermal_conductivity"], "W/(m*K)", source_id=source_id)
    if "specific_heat" in props:
        thermal["specific_heat"] = _quantity(props["specific_heat"], "J/(kg*K)", source_id=source_id)
    if "thermal_expansion_coefficient" in props:
        thermal["thermal_expansion"] = _quantity(props["thermal_expansion_coefficient"], "1/K", source_id=source_id)
    if "mass_density" in props:
        density = _quantity(props["mass_density"], "kg/m^3", source_id=source_id)
        thermal["density"] = density
        mechanical["density"] = density
    if "youngs_modulus" in props:
        mechanical["youngs_modulus"] = _quantity(props["youngs_modulus"], "Pa", source_id=source_id)
    if "poissons_ratio" in props:
        mechanical["poisson_ratio"] = _quantity(props["poissons_ratio"], "1", source_id=source_id)

    material = {
        "id": material_id,
        "name": native_name,
        "aliases": [native_name] if normalize_material_key(native_name) != normalize_material_key(material_id) else [],
        "class": _infer_class(native_name, props),
        "composition": None,
        "visual": None,
        "em": em or None,
        "thermal": thermal or None,
        "mechanical": mechanical or None,
        "provenance": {
            "source_ids": [source_id],
            "confidence": "vendor",
            "license_restrictions": "Use according to the local Ansys license.",
        },
        "backend_mappings": {
            "aedt": {
                "native_name": native_name,
                "native_source": source_id,
                "raw_properties": dict(props),
                "last_verified": _now_utc(),
            }
        },
    }
    return material


def export_aedt_materials_to_library(
    *,
    raw_output_path: Path,
    library_output_path: Path,
    version: Optional[str] = None,
    project: Optional[str] = None,
    design: Optional[str] = None,
    non_graphical: bool = True,
) -> MaterialLibraryStore:
    try:
        from ansys.aedt.core import Hfss
    except Exception as exc:
        raise MaterialLibraryError("PyAEDT is not installed as `ansys.aedt.core`; cannot export AEDT materials.") from exc

    raw_output_path = Path(raw_output_path)
    library_output_path = Path(library_output_path)
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    app = None
    try:
        app = Hfss(
            project=project,
            design=design,
            version=version,
            non_graphical=non_graphical,
            new_desktop=True,
            close_on_exit=True,
            student_version=False,
        )
        success = app.materials.export_materials_to_file(str(raw_output_path))
        if not success or not raw_output_path.is_file():
            raise MaterialLibraryError(f"PyAEDT did not create the expected material export: {raw_output_path}")
    finally:
        if app is not None and hasattr(app, "release_desktop"):
            try:
                app.release_desktop(close_projects=True, close_desktop=True)
            except Exception:
                pass

    payload = convert_aedt_export_to_library(_read_json(raw_output_path), source_path=raw_output_path, tool_version=version)
    store = MaterialLibraryStore(payload, path=library_output_path)
    store.save(library_output_path)
    return store


def discover_remcom_material_dirs(root: Path = DEFAULT_REMCOM_ROOT) -> List[Path]:
    root = Path(root)
    if not root.exists():
        return []
    dirs = sorted(path for path in root.rglob("materials") if path.is_dir())
    return dirs


def convert_remcom_material_dir_to_library(material_dir: Path) -> Dict[str, Any]:
    material_dir = Path(material_dir)
    if not material_dir.is_dir():
        raise MaterialLibraryError(f"Remcom material directory does not exist: {material_dir}")

    source_id = _stable_source_id("remcom", str(material_dir))
    output = create_empty_library_payload()
    output["sources"].append(
        {
            "id": source_id,
            "kind": "vendor_library",
            "name": "Wireless InSite material files",
            "vendor": "Remcom",
            "tool": REMCOM_TOOL_NAME,
            "path": str(material_dir),
            "license_note": "Imported from a local Wireless InSite installation; usage remains subject to the local Remcom license.",
            "imported_by": "metaclaw.materials.vendor_import.convert_remcom_material_dir_to_library",
            "imported_at": _now_utc(),
        }
    )

    seen: set[str] = set()
    for file_path in sorted(material_dir.rglob("*.mtl")):
        parsed = parse_remcom_mtl_file(file_path)
        material_id = _unique_id(_slug(parsed["name"], prefix="remcom_"), seen)
        output["materials"].append(_material_from_remcom_parsed(material_id, parsed, source_id))

    MaterialLibraryStore(output)
    return output


def parse_remcom_mtl_file(path: Path) -> Dict[str, Any]:
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    parsed: Dict[str, Any] = {
        "path": str(path),
        "sha256": _sha256_file(path),
        "name": path.stem,
        "container": "",
        "material_index": None,
        "material_kind": "",
        "diffuse": None,
        "permittivity": None,
        "conductivity": None,
        "roughness": None,
        "thickness": None,
        "electric_parameters": [],
        "uniform_electric_parameters": [],
    }
    current_block = ""
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        begin_match = re.match(r"^begin_<([^>]+)>\s*(.*)$", line)
        if begin_match:
            current_block = begin_match.group(1)
            if current_block in {"Material", "CompositeSurfaceMaterial"}:
                parsed["container"] = current_block
                if begin_match.group(2).strip():
                    parsed["name"] = begin_match.group(2).strip()
            continue
        if line.startswith("end_<"):
            current_block = ""
            continue
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        lower_key = key.casefold()
        if lower_key == "material" and len(parts) > 1:
            parsed["material_index"] = _parse_number(parts[1])
        elif lower_key in {"layereddielectric", "frequencydependentlayereddielectric", "freespace", "pec"}:
            parsed["material_kind"] = key
        elif current_block == "Color" and lower_key == "diffuse" and len(parts) >= 5:
            parsed["diffuse"] = [_parse_number(item) for item in parts[1:5]]
        elif lower_key == "permittivity" and len(parts) > 1:
            parsed["permittivity"] = _parse_number(parts[1])
        elif lower_key == "conductivity" and len(parts) > 1:
            parsed["conductivity"] = _parse_number(parts[1])
        elif lower_key == "roughness" and len(parts) > 1:
            parsed["roughness"] = _parse_number(parts[1])
        elif lower_key in {"thickness", "thickness"} and len(parts) > 1:
            parsed["thickness"] = _parse_number(parts[1])
        elif lower_key == "electricparameter" and len(parts) >= 4:
            row = [_parse_number(item) for item in parts[1:4]]
            if all(item is not None for item in row):
                parsed["electric_parameters"].append(row)
        elif lower_key == "uniformelectricparameter" and len(parts) >= 4:
            row = [_parse_number(item) for item in parts[1:4]]
            if all(item is not None for item in row):
                parsed["uniform_electric_parameters"].append(row)
    return parsed


def _material_from_remcom_parsed(material_id: str, parsed: Mapping[str, Any], source_id: str) -> Dict[str, Any]:
    name = str(parsed.get("name") or material_id)
    material_kind = str(parsed.get("material_kind") or "")
    electric_rows = parsed.get("electric_parameters")
    if not isinstance(electric_rows, list) or not electric_rows:
        electric_rows = parsed.get("uniform_electric_parameters") if isinstance(parsed.get("uniform_electric_parameters"), list) else []

    em: Dict[str, Any] = {}
    notes = "Imported from Wireless InSite material file. ElectricParameter rows are stored as frequency/value tables."
    if electric_rows:
        em["epsilon_r"] = _tabular_quantity(electric_rows, 1, "Hz,1", source_id=source_id, notes=notes)
        em["conductivity"] = _tabular_quantity(
            electric_rows,
            2,
            "Hz,S/m",
            source_id=source_id,
            notes="Wireless InSite frequency-dependent electric-parameter third column imported as conductivity.",
        )
    elif material_kind.casefold() == "freespace":
        em["epsilon_r"] = _quantity(1.0, "1", source_id=source_id)
        em["mu_r"] = _quantity(1.0, "1", source_id=source_id)
        em["conductivity"] = _quantity(0.0, "S/m", source_id=source_id)
    elif material_kind.casefold() == "pec":
        em["conductivity"] = _quantity("PEC", "boundary", source_id=source_id, notes="Wireless InSite PEC material.")
    else:
        if parsed.get("permittivity") is not None:
            em["epsilon_r"] = _quantity(parsed["permittivity"], "1", source_id=source_id)
        if parsed.get("conductivity") is not None:
            em["conductivity"] = _quantity(parsed["conductivity"], "S/m", source_id=source_id)
        if parsed.get("roughness") is not None:
            em["roughness"] = _quantity(parsed["roughness"], "m", source_id=source_id)

    diffuse = parsed.get("diffuse")
    visual = None
    if isinstance(diffuse, list) and len(diffuse) >= 4 and all(item is not None for item in diffuse):
        visual = {"color_srgb": [float(item) for item in diffuse[:4]], "opacity": float(diffuse[3])}

    backend = {
        "native_name": name,
        "native_source": source_id,
        "file_path": parsed.get("path"),
        "file_sha256": parsed.get("sha256"),
        "format": "mtl",
        "material_kind": material_kind,
        "thickness_m": parsed.get("thickness"),
        "last_verified": _now_utc(),
    }
    if electric_rows:
        backend["electric_parameters"] = electric_rows

    return {
        "id": material_id,
        "name": name,
        "aliases": [Path(str(parsed.get("path", ""))).stem],
        "class": _infer_class(name, {"material_kind": material_kind, "conductivity": parsed.get("conductivity")}),
        "composition": None,
        "visual": visual,
        "em": em or None,
        "provenance": {
            "source_ids": [source_id],
            "confidence": "vendor",
            "license_restrictions": "Use according to the local Remcom license.",
        },
        "backend_mappings": {"remcom_wireless_insite": backend},
    }


def import_remcom_materials_to_library(*, material_dir: Path, library_output_path: Path) -> MaterialLibraryStore:
    payload = convert_remcom_material_dir_to_library(material_dir)
    store = MaterialLibraryStore(payload, path=library_output_path)
    store.save(library_output_path)
    return store


def _write_payload(payload: Mapping[str, Any], output: Path) -> Path:
    store = MaterialLibraryStore(payload, path=output)
    return store.save(output)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Import vendor material libraries into canonical MetaClaw material-library YAML.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    aedt_convert = subparsers.add_parser("convert-aedt-export", help="Convert a PyAEDT material JSON export.")
    aedt_convert.add_argument("--input", required=True, type=Path)
    aedt_convert.add_argument("--output", required=True, type=Path)
    aedt_convert.add_argument("--tool-version", default=None)

    aedt_export = subparsers.add_parser("export-aedt", help="Launch AEDT through PyAEDT, export materials, and convert them.")
    aedt_export.add_argument("--raw-output", required=True, type=Path)
    aedt_export.add_argument("--output", required=True, type=Path)
    aedt_export.add_argument("--version", default=None)
    aedt_export.add_argument("--project", default=None)
    aedt_export.add_argument("--design", default=None)
    aedt_export.add_argument("--graphical", action="store_true")

    remcom = subparsers.add_parser("import-remcom-wireless-insite", help="Import Wireless InSite .mtl materials.")
    remcom.add_argument("--materials-dir", type=Path, default=None)
    remcom.add_argument("--output", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.command == "convert-aedt-export":
        payload = convert_aedt_export_to_library(_read_json(args.input), source_path=args.input, tool_version=args.tool_version)
        _write_payload(payload, args.output)
        return 0
    if args.command == "export-aedt":
        export_aedt_materials_to_library(
            raw_output_path=args.raw_output,
            library_output_path=args.output,
            version=args.version,
            project=args.project,
            design=args.design,
            non_graphical=not args.graphical,
        )
        return 0
    if args.command == "import-remcom-wireless-insite":
        material_dir = args.materials_dir
        if material_dir is None:
            discovered = discover_remcom_material_dirs()
            if not discovered:
                raise MaterialLibraryError("No Remcom Wireless InSite material directory was discovered.")
            material_dir = discovered[0]
        import_remcom_materials_to_library(material_dir=material_dir, library_output_path=args.output)
        return 0
    raise MaterialLibraryError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
