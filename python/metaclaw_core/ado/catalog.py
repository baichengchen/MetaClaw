"""Registered physical choices, kept separate from executable geometry admission.

The worker supplies an already registered native contract. This module only
describes and retains it; it neither builds a bank nor qualifies its physics.
"""
from __future__ import annotations

import copy
import threading
import uuid

from .geometry import bounded_list, issue, number, validate_configuration
from .persistence import encode


def planar_choices(library):
    choices, rejected = [], []
    seen = set()
    for config in bounded_list(library, "configuration library", 1000):
        try:
            validate_configuration(config, execution=False)
            if config["id"] in seen:
                raise ValueError("duplicate configuration ID")
        except (ValueError, TypeError, KeyError) as error:
            rejected.append(issue("CONFIGURATION_INVALID", "configuration_library", str(error)))
            continue
        seen.add(config["id"])
        blockers = []
        try:
            validate_configuration(config)
        except ValueError as error:
            blockers.append(issue("CONFIGURATION_NOT_ADO_COMPATIBLE", "material_configuration_id", str(error)))
        choices.append({**copy.deepcopy(config), "catalog_status": "REGISTERED_PLANAR",
                        "physical_configuration": copy.deepcopy(config),
                        "geometry_setup_compatible": not blockers, "ado_search_ready": False,
                        "execution_blockers": blockers, "limitations": config.get("notes", []) if isinstance(config.get("notes"), list) else [config["notes"]] if config.get("notes") else [],
                        "source": "Runtime configuration library", "source_endpoint": None})
    return choices, rejected


def surface_choice(contract, source):
    """Read native metadata without treating an RF sweep as material validity."""
    if not isinstance(contract, dict) or contract.get("schema") not in {"metaclaw.pngf-surface3d-contract/1", "metaclaw.pngf-surface3d-contract/2"} or contract.get("preset_id") != "metamaterial-antenna":
        raise ValueError("Unsupported registered Surface3D contract schema")
    if len(encode(contract).encode("utf-8")) > 1024 * 1024:
        raise ValueError("Registered physical contract exceeds 1 MiB")
    native, port = contract["native_definition"], contract["port"]
    if not isinstance(native, dict) or not isinstance(port, dict):
        raise ValueError("Registered assembly and port must be objects")
    if native.get("schema") not in {"metaclaw.metamaterial-surface-study/2", "metaclaw.metamaterial-surface-study/3", "metaclaw.metamaterial-surface-study/4"}:
        raise ValueError("Unsupported registered native assembly definition")
    if not isinstance(native.get("material_properties_assumed"), bool):
        raise ValueError("Registered material provenance is missing")
    for field in ("pla_structure", "copper_model"):
        if not isinstance(native.get(field), str) or not 1 <= len(native[field]) <= 200:
            raise ValueError("Registered physical model metadata is missing")
    for key in ("reference_plane", "id"):
        if not isinstance(port.get(key), str) or not 1 <= len(port[key]) <= 200:
            raise ValueError("Registered feed/reference plane is missing")
    number(port["reference_impedance_ohm"], "reference impedance", 1e-12, 1e6)
    frequencies = bounded_list(native["frequencies_hz"], "native frequencies", 10000)
    if len(frequencies) < 2 or any(type(f) is not int or f <= 0 for f in frequencies) or frequencies != sorted(set(frequencies)):
        raise ValueError("Registered sweep is not an ordered frequency list")
    boxes = bounded_list(contract["material_boxes"], "native material regions", 64)
    if not boxes:
        raise ValueError("Registered assembly has no material regions")
    regions = []
    for index, box in enumerate(boxes):
        if not isinstance(box, list) or len(box) != 8:
            raise ValueError("Registered material region requires six bounds and two properties")
        for value in box[:6]:
            number(value, "material region coordinate", -10, 10)
        if any(box[2 * axis] >= box[2 * axis + 1] for axis in range(3)):
            raise ValueError("Registered material region bounds are reversed")
        number(box[6], "relative permittivity", 1e-12, 1e6)
        number(box[7], "loss tangent", 0, 1e6)
        regions.append({"label": "PCB / FR4" if index == 0 else f"PLA support region {index}",
                        "bounds_m": box[:6], "relative_permittivity": box[6], "loss_tangent": box[7]})
    dimensions = [max(b[2*a+1] for b in boxes) - min(b[2*a] for b in boxes) for a in range(3)]
    radiator = native["radiator_envelope_mm"]
    pcb = native["pcb_size_mm"]
    for vector in (radiator, pcb):
        if not isinstance(vector, list) or len(vector) != 3:
            raise ValueError("Registered assembly dimensions are missing")
        for value in vector:
            number(value, "native dimension mm", 1e-12, 10000)
    limitations = bounded_list(contract["limitations"], "native limitations", 64)
    if not all(isinstance(text, str) and 1 <= len(text) <= 2000 for text in limitations):
        raise ValueError("Invalid native physical limitations")
    blockers = [issue("GEOMETRY_REPRESENTATION_UNSUPPORTED", "geometry.compiler",
                      "This registered multi-face Surface3D assembly cannot use ADO's planar rectangle generator/compiler."),
                issue("BLOCKED_CAPABILITY", "solver.metrics", "The registered matrix does not qualify ADO's full realized-gain and radiation-efficiency protocol.")]
    if any(value > maximum + 1e-12 for value, maximum in zip(dimensions, (.05, .05, .005))):
        blockers.append(issue("ASSEMBLY_ENVELOPE_EXCEEDED", "material_configuration_id",
                              "The registered assembly including PCB is " + " × ".join(f"{v*1000:g}" for v in dimensions) + " mm; ADO requires at most 50 × 50 × 5 mm."))
    if frequencies[0] > 2400000000 or frequencies[-1] < 7125000000:
        blockers.append(issue("BANK_FREQUENCY_COVERAGE_INCOMPLETE", "solver.bank",
                              f"The registered {frequencies[0]/1e9:g}–{frequencies[-1]/1e9:g} GHz sweep does not cover ADO through 7.125 GHz."))
    return {"label": "PNGF · FR4 PCB + " + " × ".join(f"{v:g}" for v in radiator) + " mm PLA " + str(native["pla_structure"]).replace("_", " ") + " · " + str(native.get("feed_profile", port["id"])).replace("_", " "),
            "approved": False, "catalog_status": "REGISTERED_EXPERIMENTAL", "representation": "surface3d_tiles",
            "geometry_setup_compatible": False, "ado_search_ready": False, "assembly_bounds_m": dimensions,
            "feed_configuration_id": None, "reference_plane": port["reference_plane"],
            "reference_impedance_ohm": port["reference_impedance_ohm"], "conductor_model": native["copper_model"],
            "material_regions": regions, "material_properties_assumed": native["material_properties_assumed"],
            "registered_sweep_hz": [frequencies[0], frequencies[-1]], "registered_frequency_count": len(frequencies),
            "property_provenance": "Material values and physical regions copied from the connected worker's registered native contract; registration is not measured-material qualification.",
            "source": "Connected PNGF worker · registered Surface3D bank", "source_endpoint": source,
            "limitations": copy.deepcopy(limitations), "execution_blockers": blockers,
            "physical_contract": copy.deepcopy(contract)}


class RegisteredCatalog:
    """Stable identities use exact retained data comparisons, not digests."""
    def __init__(self, store):
        self.store, self.lock = store, threading.RLock()

    def surface_choices(self, contracts, source):
        if not isinstance(source, str) or not 1 <= len(source) <= 200:
            raise ValueError("Registered worker provenance is missing")
        proposals = [surface_choice(c, source) for c in bounded_list(contracts, "registered worker contracts", 16)]
        with self.lock:
            try:
                registry = self.store.get("catalog_surface3d")
            except KeyError:
                registry = {"id": "catalog_surface3d", "entries": []}
            entries, changed, result = registry["entries"], False, []
            for proposal in proposals:
                entry = next((entry for entry in entries if entry["source_endpoint"] == source and entry["physical_contract"] == proposal["physical_contract"]), None)
                if entry is None:
                    if len(entries) >= 64:
                        raise ValueError("Registered catalog history is full; archive it before admitting more physical configurations")
                    entry = {"id": "registered_" + uuid.uuid4().hex, "source_endpoint": source,
                             "physical_contract": proposal["physical_contract"]}
                    entries.append(entry)
                    changed = True
                proposal.update(id=entry["id"], feed_configuration_id=entry["id"] + "_feed")
                if not any(row["id"] == proposal["id"] for row in result):
                    result.append(proposal)
            if changed:
                self.store.save("configuration_catalog", registry, registry.get("revision"), "REGISTER_PHYSICAL_CHOICES")
            return result
