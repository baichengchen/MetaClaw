from __future__ import annotations

from metaclaw_core import yaml_io
from metaclaw_solvers.sionna_ris import records as sionna_records
import math
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence
from xml.sax.saxutils import escape

from .base import (
    AdapterArtifact,
    AdapterCapability,
    AdapterLoss,
    AdapterLossSeverity,
    AdapterTranslationResult,
    SimulationAdapter,
)


SIONNA_CAPABILITY = AdapterCapability(
    adapter_id="sionna_rt",
    display_name="Sionna RT",
    solver_family="sionna_rt",
    physics_domains=["em"],
    geometry_kinds=["box", "plane", "custom"],
    material_domains=["em"],
    study_types=["ray_tracing"],
    output_formats=["yaml", "native"],
    execution_modes=["translate_only"],
    notes=(
        "Generates reviewable Mitsuba XML scenes for SimIR ray-tracing scenes. "
        "Native execution is fail-closed until MetaClaw has a reviewed, hash-bound "
        "Sionna/Mitsuba runtime and scientific evidence lifecycle."
    ),
)

SUPPORTED_OUTPUT_KINDS = {"path_gain", "channel_impulse_response", "radio_map"}
LENGTH_FACTORS_TO_M = {"m": 1.0, "cm": 0.01, "mm": 0.001, "um": 1.0e-6, "nm": 1.0e-9}
FREQUENCY_FACTORS_TO_HZ = {"Hz": 1.0, "kHz": 1.0e3, "MHz": 1.0e6, "GHz": 1.0e9, "THz": 1.0e12}


class SionnaRtAdapter(SimulationAdapter):
    capability = SIONNA_CAPABILITY

    def translate(self, simir: Mapping[str, Any], output_dir: Path) -> AdapterTranslationResult:
        assessment = self.assess(simir)
        losses = list(assessment.losses)
        losses.extend(_sionna_specific_losses(simir))
        if any(loss.severity == AdapterLossSeverity.ERROR for loss in losses):
            return AdapterTranslationResult(adapter_id=self.capability.adapter_id, success=False, losses=losses)

        output_dir = Path(output_dir)
        if any((output_dir / name).exists() for name in ("simir_input.json", "sionna_manifest.json", "sionna_result.json")):
            raise ValueError("Original Sionna translation is read-only; choose a new output directory")
        output_dir.mkdir(parents=True, exist_ok=True)
        simir_path = output_dir / "simir_input.yaml"
        scene_path = output_dir / "scene.xml"
        script_path = output_dir / "run_sionna.py"
        manifest_path = output_dir / "sionna_manifest.yaml"

        sionna_records.save(simir_path, dict(simir))
        scene_path.write_text(render_sionna_scene_xml(simir), encoding="utf-8")
        script_path.write_text(render_sionna_runner_script(), encoding="utf-8")

        artifacts = [
            AdapterArtifact("simir_input", str(simir_path), "Validated SimIR input for the Sionna translation run.", "application/yaml"),
            AdapterArtifact("mitsuba_scene", str(scene_path), "Mitsuba XML scene consumable by sionna.rt.load_scene().", "application/xml"),
            AdapterArtifact(
                "sionna_execution_guard",
                str(script_path),
                "Non-executing guard that reports the missing reviewed native lifecycle.",
                "text/x-python",
            ),
        ]
        manifest = {
            "schema": "metaclaw.sionna-adapter-translation/2",
            "adapter": self.capability.to_dict(),
            "simir_id": _simir_id(simir),
            "scene_xml": str(scene_path),
            "runner": str(script_path),
            "losses": [loss.to_dict() for loss in losses],
            "artifacts": [artifact.to_dict() for artifact in artifacts],
            "execution_mode": "translation_only",
            "allow_launch": False,
            "launch_attempted": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "native_execution": {
                "authorized": False,
                "blocker": "reviewed_native_lifecycle_missing",
                "required_evidence": [
                    "reviewed_runtime_identity",
                    "hash_bound_input_and_scene",
                    "isolated_process_supervision",
                    "path_and_channel_semantics_verification",
                ],
            },
        }
        sionna_records.save(manifest_path, manifest)
        artifacts.append(AdapterArtifact("manifest", str(manifest_path), "Sionna adapter translation manifest and loss report.", "application/yaml"))
        return AdapterTranslationResult(
            adapter_id=self.capability.adapter_id,
            success=True,
            artifacts=artifacts,
            losses=losses,
            backend_payload={"manifest": manifest},
        )


def render_sionna_scene_xml(simir: Mapping[str, Any]) -> str:
    frames = _frame_map(simir)
    materials = _material_map(simir)
    material_refs = _referenced_geometry_materials(simir)
    lines = ['<scene version="2.1.0">', "", "<!-- Materials -->"]

    for material_id in sorted(material_refs):
        material = materials.get(material_id)
        if material is None:
            continue
        lines.extend(_material_xml(material))

    lines.extend(["", "<!-- Shapes -->"])
    for node in _iter_nodes(simir):
        geometry = node.get("geometry", {})
        kind = geometry.get("kind") if isinstance(geometry, Mapping) else None
        if kind == "box":
            if node.get("kind") == "room":
                lines.extend(_room_wall_shapes_xml(node, frames, materials, simir))
            else:
                lines.extend(_box_shape_xml(node, frames, materials, simir))
        elif kind == "plane":
            lines.extend(_plane_shape_xml(node, frames, materials, simir))

    lines.append("</scene>")
    return "\n".join(lines) + "\n"


def render_sionna_runner_script() -> str:
    # Project the same canonical codec and Sionna envelope writer into the inert
    # portable guard; no native imports or alternate parser implementation.
    codec_source = Path(yaml_io.__file__).read_text(encoding="utf-8")
    record_source = Path(sionna_records.__file__).read_text(encoding="utf-8")
    record_source = record_source.replace("from metaclaw_core import yaml_io", "")
    prefix = ("from types import SimpleNamespace\n"
        "_codec = {'__name__': '_metaclaw_sionna_yaml'}\n"
        f"exec(compile({codec_source!r}, '<canonical-yaml>', 'exec'), _codec)\n"
        "_records = {'__name__': '_metaclaw_sionna_records', 'yaml_io': SimpleNamespace(**_codec)}\n"
        f"exec(compile({record_source!r}, '<canonical-sionna-records>', 'exec'), _records)\n"
        "records = SimpleNamespace(**_records)\n")
    return prefix + textwrap.dedent(
        r'''
        import argparse
        from pathlib import Path


        def main():
            parser = argparse.ArgumentParser(
                description="Report MetaClaw's fail-closed Sionna native-execution gate."
            )
            parser.add_argument("--input", default="simir_input.yaml")
            parser.add_argument("--scene", default="scene.xml")
            parser.add_argument("--output", default="sionna_result.yaml")
            args = parser.parse_args()

            output_path = Path(args.output)
            result = {
                "schema": "metaclaw.sionna-adapter-disabled-result/2",
                "success": False,
                "adapter": "sionna_rt",
                "execution_mode": "translation_only",
                "allow_launch": False,
                "launch_attempted": False,
                "solver_execution_verified": False,
                "result_semantics_verified": False,
                "input": str(Path(args.input)),
                "scene": str(Path(args.scene)),
                "failure": {
                    "category": "native_solver_lifecycle_unimplemented",
                    "message": (
                        "Sionna native execution is disabled until MetaClaw provides a "
                        "reviewed, hash-bound runtime, isolated supervision, and scientific "
                        "result verifier. The translated XML is review-only."
                    ),
                    "retryable": False,
                    "evidence": [
                        "reviewed_runtime_identity_missing",
                        "hash_bound_input_and_scene_missing",
                        "isolated_execution_supervision_missing",
                        "scientific_result_verifier_missing",
                    ],
                },
            }
            if output_path.with_suffix(".json").exists():
                raise ValueError("Original Sionna result cannot be resealed in place")
            records.save(output_path, result)
            print(records.document(result))
            return 78


        if __name__ == "__main__":
            raise SystemExit(main())
        '''
    ).lstrip()


def _sionna_specific_losses(simir: Mapping[str, Any]) -> List[AdapterLoss]:
    losses: List[AdapterLoss] = []
    units = simir.get("units", {})
    if isinstance(units, Mapping) and units.get("length", "m") not in LENGTH_FACTORS_TO_M:
        losses.append(
            AdapterLoss(
                AdapterLossSeverity.ERROR,
                "sionna_unsupported_length_unit",
                f"Sionna adapter cannot convert length unit {units.get('length')!r} to meters.",
                simir_path="units.length",
                unsupported_value=units.get("length"),
            )
        )

    tx_count = 0
    rx_count = 0
    node_ids = {node.get("id") for node in _iter_nodes(simir)}
    for index, sensor in enumerate(simir.get("sensors", []) or []):
        if not isinstance(sensor, Mapping):
            continue
        kind = sensor.get("kind")
        if kind == "transmitter":
            tx_count += 1
        if kind == "receiver":
            rx_count += 1
        if sensor.get("node_id") not in node_ids:
            losses.append(
                AdapterLoss(
                    AdapterLossSeverity.ERROR,
                    "sionna_sensor_missing_node",
                    f"Sionna sensor {sensor.get('id', index)!r} references a missing node.",
                    simir_path=f"sensors[{index}].node_id",
                    unsupported_value=sensor.get("node_id"),
                )
            )
    if tx_count == 0:
        losses.append(AdapterLoss(AdapterLossSeverity.ERROR, "sionna_missing_transmitter", "Sionna RT requires at least one transmitter sensor.", simir_path="sensors"))
    if rx_count == 0:
        losses.append(AdapterLoss(AdapterLossSeverity.ERROR, "sionna_missing_receiver", "Sionna RT requires at least one receiver sensor.", simir_path="sensors"))

    for study_index, study in enumerate(simir.get("studies", []) or []):
        if not isinstance(study, Mapping) or study.get("kind") != "ray_tracing":
            continue
        for output_index, output in enumerate(study.get("outputs", []) or []):
            if not isinstance(output, Mapping):
                continue
            if output.get("kind") not in SUPPORTED_OUTPUT_KINDS:
                losses.append(
                    AdapterLoss(
                        AdapterLossSeverity.WARNING,
                        "sionna_output_manual_review",
                        f"Sionna adapter does not explicitly post-process output kind {output.get('kind')!r}.",
                        simir_path=f"studies[{study_index}].outputs[{output_index}].kind",
                        unsupported_value=output.get("kind"),
                    )
                )

    for node_index, node in enumerate(_iter_nodes(simir)):
        geometry = node.get("geometry", {})
        kind = geometry.get("kind") if isinstance(geometry, Mapping) else None
        if node.get("kind") == "ris":
            losses.append(
                AdapterLoss(
                    AdapterLossSeverity.WARNING,
                    "sionna_ris_passive_geometry",
                    "RIS nodes are exported as passive thin geometry; active phase-map control is preserved in SimIR but not lowered.",
                    simir_path=f"nodes[{node_index}]",
                    unsupported_value=node.get("control", {}),
                    recommended_action="Add a Sionna-compatible RIS/programmable surface model before relying on phase-control results.",
                )
            )
        if kind == "custom" and not _is_device_marker(node):
            losses.append(
                AdapterLoss(
                    AdapterLossSeverity.WARNING,
                    "sionna_custom_geometry_omitted",
                    f"Custom geometry node {node.get('id')!r} is not materialized in the Mitsuba scene.",
                    simir_path=f"nodes[{node_index}].geometry",
                    recommended_action="Convert this node to mesh/cad support or a supported primitive.",
                )
            )
    return losses


def _simir_id(simir: Mapping[str, Any]) -> str:
    metadata = simir.get("metadata")
    if isinstance(metadata, Mapping):
        return str(metadata.get("id") or "simir")
    return "simir"


def _safe_id(value: Any, prefix: str = "item") -> str:
    text = re.sub(r"[^A-Za-z0-9_]+", "_", str(value or "")).strip("_")
    if not text:
        text = prefix
    if text[0].isdigit():
        text = f"{prefix}_{text}"
    return text


def _xml(value: Any) -> str:
    return escape(str(value), {'"': "&quot;"})


def _iter_nodes(simir: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    return [node for node in simir.get("nodes", []) or [] if isinstance(node, Mapping)]


def _frame_map(simir: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {str(frame.get("id")): frame for frame in simir.get("frames", []) or [] if isinstance(frame, Mapping)}


def _material_map(simir: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {str(material.get("id")): material for material in simir.get("materials", []) or [] if isinstance(material, Mapping)}


def _referenced_geometry_materials(simir: Mapping[str, Any]) -> set[str]:
    refs: set[str] = set()
    for node in _iter_nodes(simir):
        geometry = node.get("geometry", {})
        kind = geometry.get("kind") if isinstance(geometry, Mapping) else None
        if kind not in {"box", "plane"}:
            continue
        if node.get("kind") == "room":
            material_id = _slot_material_id(node, preferred=("walls", "wall", "surface", "body"))
        else:
            material_id = _slot_material_id(node, preferred=("surface", "body", "walls", "wall"))
        if material_id:
            refs.add(material_id)
    return refs


def _material_xml(material: Mapping[str, Any]) -> List[str]:
    material_id = _safe_id(material.get("id"), "mat")
    em = material.get("domains", {}).get("em", {}) if isinstance(material.get("domains"), Mapping) else {}
    epsilon = _constant_property(em.get("relative_permittivity"), 1.0)
    conductivity = _constant_property(em.get("conductivity"), 0.0)
    thickness = _constant_property(em.get("thickness"), 0.1)
    return [
        f'  <bsdf type="radio-material" id="{_xml(_material_xml_id(material_id))}">',
        f'    <float name="relative_permittivity" value="{epsilon:.12g}"/>',
        f'    <float name="conductivity" value="{conductivity:.12g}"/>',
        f'    <float name="thickness" value="{thickness:.12g}"/>',
        "  </bsdf>",
    ]


def _material_xml_id(material_id: str) -> str:
    return f"mat_{_safe_id(material_id, 'material')}"


def _constant_property(payload: Any, default: float) -> float:
    if not isinstance(payload, Mapping):
        return float(default)
    if payload.get("kind") != "constant":
        return float(default)
    value = payload.get("value")
    return float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else float(default)


def _frame_transform(frames: Mapping[str, Mapping[str, Any]], frame_id: Any, length_factor: float) -> tuple[List[float], List[float]]:
    frame = frames.get(str(frame_id), {})
    transform = frame.get("transform", {}) if isinstance(frame, Mapping) else {}
    translation = transform.get("translation", [0, 0, 0]) if isinstance(transform, Mapping) else [0, 0, 0]
    rotation = transform.get("rotation", {}) if isinstance(transform, Mapping) else {}
    rot_value = rotation.get("value", [0, 0, 0]) if isinstance(rotation, Mapping) else [0, 0, 0]
    if not isinstance(translation, list) or len(translation) != 3:
        translation = [0, 0, 0]
    if not isinstance(rot_value, list) or len(rot_value) != 3:
        rot_value = [0, 0, 0]
    return [float(item) * length_factor for item in translation], [float(item) for item in rot_value]


def _length_factor(simir: Mapping[str, Any]) -> float:
    unit = simir.get("units", {}).get("length", "m") if isinstance(simir.get("units"), Mapping) else "m"
    return LENGTH_FACTORS_TO_M.get(unit, 1.0)


def _slot_material_id(node: Mapping[str, Any], preferred: Sequence[str]) -> Optional[str]:
    slots = [slot for slot in node.get("material_slots", []) or [] if isinstance(slot, Mapping)]
    for slot_name in preferred:
        for slot in slots:
            if str(slot.get("slot", "")).casefold() == slot_name:
                return str(slot.get("material_id"))
    if slots:
        return str(slots[0].get("material_id"))
    return None


def _shape_xml(shape_id: str, material_id: str, center: Sequence[float], size: Sequence[float], rotation: Sequence[float]) -> List[str]:
    half = [max(float(item) / 2.0, 1.0e-6) for item in size]
    lines = [
        f'  <shape type="cube" id="{_xml(_safe_id(shape_id, "mesh"))}">',
        '    <transform name="to_world">',
        f'      <scale x="{half[0]:.12g}" y="{half[1]:.12g}" z="{half[2]:.12g}"/>',
    ]
    if any(abs(float(angle)) > 1.0e-12 for angle in rotation):
        lines.extend(
            [
                f'      <rotate x="1" angle="{float(rotation[0]):.12g}"/>',
                f'      <rotate y="1" angle="{float(rotation[1]):.12g}"/>',
                f'      <rotate z="1" angle="{float(rotation[2]):.12g}"/>',
            ]
        )
    lines.extend(
        [
            f'      <translate x="{float(center[0]):.12g}" y="{float(center[1]):.12g}" z="{float(center[2]):.12g}"/>',
            "    </transform>",
            f'    <ref id="{_xml(_material_xml_id(material_id))}" name="bsdf"/>',
            "  </shape>",
        ]
    )
    return lines


def _box_shape_xml(
    node: Mapping[str, Any],
    frames: Mapping[str, Mapping[str, Any]],
    materials: Mapping[str, Mapping[str, Any]],
    simir: Mapping[str, Any],
) -> List[str]:
    geometry = node.get("geometry", {})
    parameters = geometry.get("parameters", {}) if isinstance(geometry, Mapping) else {}
    raw_size = parameters.get("size") or geometry.get("bounds") or [1, 1, 1]
    length_factor = _length_factor(simir)
    size = [float(item) * length_factor for item in raw_size[:3]]
    center, rotation = _frame_transform(frames, node.get("frame"), length_factor)
    material_id = _slot_material_id(node, preferred=("body", "surface", "walls", "wall"))
    if not material_id or material_id not in materials:
        return []
    return _shape_xml(f"mesh_{node.get('id')}", material_id, center, size, rotation)


def _room_wall_shapes_xml(
    node: Mapping[str, Any],
    frames: Mapping[str, Mapping[str, Any]],
    materials: Mapping[str, Mapping[str, Any]],
    simir: Mapping[str, Any],
) -> List[str]:
    geometry = node.get("geometry", {})
    parameters = geometry.get("parameters", {}) if isinstance(geometry, Mapping) else {}
    raw_size = parameters.get("size") or geometry.get("bounds") or [1, 1, 1]
    length_factor = _length_factor(simir)
    sx, sy, sz = [float(item) * length_factor for item in raw_size[:3]]
    center, rotation = _frame_transform(frames, node.get("frame"), length_factor)
    material_id = _slot_material_id(node, preferred=("walls", "wall", "surface", "body"))
    if not material_id or material_id not in materials:
        return []
    wall = max(min(sx, sy, sz) * 0.01, 0.03)
    cx, cy, cz = center
    specs = [
        ("floor", [cx, cy, cz - sz / 2.0], [sx, sy, wall]),
        ("ceiling", [cx, cy, cz + sz / 2.0], [sx, sy, wall]),
        ("west_wall", [cx - sx / 2.0, cy, cz], [wall, sy, sz]),
        ("east_wall", [cx + sx / 2.0, cy, cz], [wall, sy, sz]),
        ("south_wall", [cx, cy - sy / 2.0, cz], [sx, wall, sz]),
        ("north_wall", [cx, cy + sy / 2.0, cz], [sx, wall, sz]),
    ]
    lines: List[str] = []
    for suffix, wall_center, wall_size in specs:
        lines.extend(_shape_xml(f"mesh_{node.get('id')}_{suffix}", material_id, wall_center, wall_size, rotation))
    return lines


def _plane_shape_xml(
    node: Mapping[str, Any],
    frames: Mapping[str, Mapping[str, Any]],
    materials: Mapping[str, Mapping[str, Any]],
    simir: Mapping[str, Any],
) -> List[str]:
    geometry = node.get("geometry", {})
    parameters = geometry.get("parameters", {}) if isinstance(geometry, Mapping) else {}
    length_factor = _length_factor(simir)
    center, rotation = _frame_transform(frames, node.get("frame"), length_factor)
    material_id = _slot_material_id(node, preferred=("surface", "body", "walls", "wall"))
    if not material_id or material_id not in materials:
        return []
    size = parameters.get("size")
    if not isinstance(size, list) or len(size) < 2:
        rows = float(parameters.get("rows", 8))
        cols = float(parameters.get("cols", 8))
        spacing_wl = float(parameters.get("element_spacing_wl", 0.5))
        wavelength_m = _wavelength_m(simir)
        size = [cols * spacing_wl * wavelength_m, rows * spacing_wl * wavelength_m]
    else:
        size = [float(size[0]) * length_factor, float(size[1]) * length_factor]
    thickness = max(min(size[0], size[1]) * 0.02, 0.005)
    return _shape_xml(f"mesh_{node.get('id')}_plane", material_id, center, [size[0], size[1], thickness], rotation)


def _wavelength_m(simir: Mapping[str, Any]) -> float:
    frequency_hz = 60.0e9
    for study in simir.get("studies", []) or []:
        if not isinstance(study, Mapping):
            continue
        frequency = study.get("frequency")
        if isinstance(frequency, Mapping):
            value = frequency.get("value")
            unit = frequency.get("unit")
            if isinstance(value, (int, float)) and unit in FREQUENCY_FACTORS_TO_HZ:
                frequency_hz = float(value) * FREQUENCY_FACTORS_TO_HZ[unit]
                break
    return 299_792_458.0 / frequency_hz


def _is_device_marker(node: Mapping[str, Any]) -> bool:
    tags = {str(tag).casefold() for tag in node.get("semantic_tags", []) or []}
    return node.get("kind") == "antenna" or bool(tags & {"transmitter", "receiver", "tx", "rx"})
