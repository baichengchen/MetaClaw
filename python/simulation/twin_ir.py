"""twin_ir.py — Minimal deployment/twin bridge for MetaClaw.

Bridges unit-cell IR (mm-scale) to scene-level deployment (metre-scale).
Does NOT attempt full OpenUSD integration — this is a repo-native format
that can later export to scene/twin formats.

Key concepts:
  SurfaceInstance   — a mounted surface (RIS, metasurface, sensor) at a scene location
  SceneReference    — a scene or room that instances are placed within
  ControlProfile    — how a surface is tuned or adapted
  DeploymentConstraints — physical/operational bounds

Usage::
    from twin_ir import SurfaceInstance, SceneReference, make_wall_ris, make_wearable_surface

    # Passive RIS on office wall
    ris = make_wall_ris(
        source_ref="skills/rflens.yaml",
        room_scene="office_10x8",
        wall="south",
        center_pos=[5.0, 0.05, 2.0],
        rows=16, cols=16,
    )

    # Wearable glucose sensor
    sensor = make_wearable_surface(
        source_ref="skills/wearable_glucose.yaml",
        body_site="wrist",
    )
"""

from __future__ import annotations

from metaclaw_core import yaml_io
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


# ---------------------------------------------------------------------------
# Valid mode sets
# ---------------------------------------------------------------------------
VALID_CONTROL_MODES = {"passive", "static_tuned", "scheduled", "adaptive", "networked"}
VALID_MOUNT_SURFACES = {"wall", "ceiling", "floor", "body", "desktop", "vehicle"}
VALID_SCENE_KINDS = {"room", "building", "body", "vehicle", "outdoor"}


# ---------------------------------------------------------------------------
# DeploymentConstraints
# ---------------------------------------------------------------------------
@dataclass
class DeploymentConstraints:
    """Physical/operational bounds for a deployed surface."""
    max_power_w: Optional[float] = None
    max_mass_g: Optional[float] = None
    max_latency_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_power_w": self.max_power_w,
            "max_mass_g": self.max_mass_g,
            "max_latency_ms": self.max_latency_ms,
        }


# ---------------------------------------------------------------------------
# ControlProfile
# ---------------------------------------------------------------------------
@dataclass
class ControlProfile:
    """How a deployed surface is tuned or adapted."""
    mode: str = "passive"
    controller_ref: Optional[str] = None
    update_policy: Optional[str] = None
    retune_interval_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "controller_ref": self.controller_ref,
            "update_policy": self.update_policy,
            "retune_interval_ms": self.retune_interval_ms,
        }


# ---------------------------------------------------------------------------
# SurfaceInstance
# ---------------------------------------------------------------------------
@dataclass
class SurfaceInstance:
    """A mounted surface (RIS, metasurface, sensor) at a specific scene location."""
    instance_id: str
    source_ref: str
    scene_ref: str
    mount_surface: str
    mount_pos: List[float]
    mount_orientation_deg: List[float]
    rows: Optional[int] = None
    cols: Optional[int] = None
    element_spacing_wl: float = 0.5
    control_profile: ControlProfile = field(default_factory=lambda: ControlProfile(mode="passive"))
    deployment_constraints: Optional[DeploymentConstraints] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (no dataclasses)."""
        d: Dict[str, Any] = {
            "instance_id": self.instance_id,
            "source_ref": self.source_ref,
            "scene_ref": self.scene_ref,
            "mount_surface": self.mount_surface,
            "mount_pos": self.mount_pos,
            "mount_orientation_deg": self.mount_orientation_deg,
            "rows": self.rows,
            "cols": self.cols,
            "element_spacing_wl": self.element_spacing_wl,
            "control_profile": self.control_profile.to_dict(),
            "deployment_constraints": (
                self.deployment_constraints.to_dict()
                if self.deployment_constraints is not None
                else None
            ),
            "notes": self.notes,
        }
        return d

    def to_scene_ris_op(self) -> Dict[str, Any]:
        """Emit a scene_ir RIS op dict compatible with scene_agent.py.

        Returns::
            {"op": "ris", "pos": [...], "rows": ..., "cols": ...}
        """
        op: Dict[str, Any] = {
            "op": "ris",
            "pos": self.mount_pos,
        }
        if self.rows is not None:
            op["rows"] = self.rows
        if self.cols is not None:
            op["cols"] = self.cols
        return op

    def to_canonical_twin_block(self) -> Dict[str, Any]:
        """Emit the digital_twin block for the canonical schema."""
        block: Dict[str, Any] = {
            "scene_ref": self.scene_ref,
            "scene_kind": "room",  # default; refined by SceneReference if available
            "surface_instance": {
                "instance_id": self.instance_id,
                "source_ref": self.source_ref,
                "mount_reference": self.mount_surface,
                "mount_surface": self.mount_surface,
                "mount_pos": self.mount_pos,
                "mount_orientation_deg": self.mount_orientation_deg,
                "rows": self.rows,
                "cols": self.cols,
            },
            "control_profile": {
                "mode": self.control_profile.mode,
            },
        }
        if self.control_profile.controller_ref is not None:
            block["control_profile"]["controller_ref"] = self.control_profile.controller_ref
        if self.deployment_constraints is not None:
            block["deployment_constraints"] = self.deployment_constraints.to_dict()
        return block


# ---------------------------------------------------------------------------
# SceneReference
# ---------------------------------------------------------------------------
@dataclass
class SceneReference:
    """A scene or room that surface instances are placed within."""
    scene_id: str
    scene_kind: str
    width_m: Optional[float] = None
    length_m: Optional[float] = None
    height_m: Optional[float] = None
    wall_material: str = "drywall"
    frequency_ghz: Optional[float] = None
    surface_instances: List[SurfaceInstance] = field(default_factory=list)

    def add_surface(self, s: SurfaceInstance) -> None:
        """Add a SurfaceInstance to this scene."""
        self.surface_instances.append(s)

    def to_scene_ir(self) -> List[Dict[str, Any]]:
        """Emit a complete scene_ir ops list compatible with scene_agent.py.

        The first op describes the room, followed by one RIS op per surface
        instance that is a RIS panel (has rows/cols).
        """
        ops: List[Dict[str, Any]] = []

        # Room op
        room_op: Dict[str, Any] = {
            "op": "room",
            "id": self.scene_id,
            "kind": self.scene_kind,
        }
        if self.width_m is not None:
            room_op["width_m"] = self.width_m
        if self.length_m is not None:
            room_op["length_m"] = self.length_m
        if self.height_m is not None:
            room_op["height_m"] = self.height_m
        if self.wall_material:
            room_op["wall_material"] = self.wall_material
        if self.frequency_ghz is not None:
            room_op["frequency_ghz"] = self.frequency_ghz
        ops.append(room_op)

        # Surface ops
        for s in self.surface_instances:
            ops.append(s.to_scene_ris_op())

        return ops

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "scene_kind": self.scene_kind,
            "width_m": self.width_m,
            "length_m": self.length_m,
            "height_m": self.height_m,
            "wall_material": self.wall_material,
            "frequency_ghz": self.frequency_ghz,
            "surface_instances": [s.to_dict() for s in self.surface_instances],
        }


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def make_wall_ris(
    source_ref: str,
    room_scene: str,
    wall: str,
    center_pos: List[float],
    rows: int = 16,
    cols: int = 16,
    control_mode: str = "passive",
) -> SurfaceInstance:
    """Create a passive or static-tuned RIS panel mounted on a named wall.

    Args:
        source_ref:   Path or name of the originating skill/canonical JSON.
        room_scene:   Scene ID of the room this panel is mounted in.
        wall:         Named wall (e.g. "south", "north", "east", "west").
        center_pos:   [x, y, z] centre position in metres.
        rows:         Number of element rows.
        cols:         Number of element columns.
        control_mode: One of VALID_CONTROL_MODES.

    Returns:
        SurfaceInstance configured for a wall-mounted RIS panel.
    """
    # Orient flat against the wall — default orientation points the normal outward
    # Convention: south wall normal points in +Y, so rotate 0° around Y is fine;
    # we express orientation as [rx, ry, rz] Euler angles in degrees.
    wall_orientations: Dict[str, List[float]] = {
        "south": [0.0, 0.0, 0.0],
        "north": [0.0, 180.0, 0.0],
        "west": [0.0, 90.0, 0.0],
        "east": [0.0, -90.0, 0.0],
    }
    orientation = wall_orientations.get(wall.lower(), [0.0, 0.0, 0.0])

    instance_id = f"ris_{wall}_{uuid.uuid4().hex[:6]}"

    return SurfaceInstance(
        instance_id=instance_id,
        source_ref=source_ref,
        scene_ref=room_scene,
        mount_surface="wall",
        mount_pos=center_pos,
        mount_orientation_deg=orientation,
        rows=rows,
        cols=cols,
        element_spacing_wl=0.5,
        control_profile=ControlProfile(mode=control_mode),
        notes=f"Wall-mounted RIS on {wall} wall",
    )


def make_wearable_surface(
    source_ref: str,
    body_site: str = "wrist",
    frequency_ghz: float = 60.0,
) -> SurfaceInstance:
    """Create a wearable/body-mounted sensing surface.

    Args:
        source_ref:     Path or name of the originating skill/canonical JSON.
        body_site:      Body location (e.g. "wrist", "chest", "arm").
        frequency_ghz:  Operating frequency in GHz (used in notes).

    Returns:
        SurfaceInstance configured for body-worn operation.
    """
    instance_id = f"wearable_{body_site}_{uuid.uuid4().hex[:6]}"

    return SurfaceInstance(
        instance_id=instance_id,
        source_ref=source_ref,
        scene_ref=f"body_{body_site}",
        mount_surface="body",
        mount_pos=[0.0, 0.0, 0.0],
        mount_orientation_deg=[0.0, 0.0, 0.0],
        rows=None,
        cols=None,
        element_spacing_wl=0.5,
        control_profile=ControlProfile(mode="passive"),
        deployment_constraints=DeploymentConstraints(
            max_power_w=0.1,
            max_mass_g=5.0,
            max_latency_ms=10.0,
        ),
        notes=f"Wearable surface on {body_site} at {frequency_ghz} GHz",
    )


def make_ceiling_ris(
    source_ref: str,
    room_scene: str,
    center_pos: List[float],
    rows: int = 16,
    cols: int = 16,
) -> SurfaceInstance:
    """Create a ceiling-mounted RIS panel.

    Args:
        source_ref:  Path or name of the originating skill/canonical JSON.
        room_scene:  Scene ID of the room this panel is mounted in.
        center_pos:  [x, y, z] centre position in metres.
        rows:        Number of element rows.
        cols:        Number of element columns.

    Returns:
        SurfaceInstance configured for ceiling mounting (normal pointing down).
    """
    # Ceiling panel faces downward: rotate 90° around X axis
    orientation = [90.0, 0.0, 0.0]
    instance_id = f"ris_ceiling_{uuid.uuid4().hex[:6]}"

    return SurfaceInstance(
        instance_id=instance_id,
        source_ref=source_ref,
        scene_ref=room_scene,
        mount_surface="ceiling",
        mount_pos=center_pos,
        mount_orientation_deg=orientation,
        rows=rows,
        cols=cols,
        element_spacing_wl=0.5,
        control_profile=ControlProfile(mode="passive"),
        notes="Ceiling-mounted RIS panel",
    )


def _merge_dict(base: Optional[Dict[str, Any]], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Shallow-merge dicts while preserving nested dict keys when possible."""
    merged = dict(base or {})
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update({k: v for k, v in value.items() if v is not None})
            merged[key] = nested
        elif value is not None:
            merged[key] = value
    return merged


def attach_surface_instance_to_canonical(
    canonical: Dict[str, Any],
    surface: SurfaceInstance,
    *,
    scene_kind: str = "room",
) -> Dict[str, Any]:
    """Attach deployment/twin metadata from a SurfaceInstance onto canonical IR.

    This is the minimal bridge from a paper- or skill-derived unit-cell record to
    a deployment-aware record that can later feed scene-level simulation or a
    digital twin export.
    """
    result = dict(canonical)

    digital_twin = surface.to_canonical_twin_block()
    digital_twin["scene_kind"] = scene_kind
    result["digital_twin"] = _merge_dict(result.get("digital_twin"), digital_twin)

    deployment = dict(result.get("deployment") or {})
    if "mounting_surface" not in deployment:
        deployment["mounting_surface"] = surface.mount_surface
    if "environment_type" not in deployment:
        deployment["environment_type"] = "on_body" if surface.mount_surface == "body" else "indoor"
    result["deployment"] = deployment

    control_loop = dict(result.get("control_loop") or {})
    if "closed_loop" not in control_loop:
        control_loop["closed_loop"] = surface.control_profile.mode in {"adaptive", "networked"}
    if surface.control_profile.update_policy and "update_policy" not in control_loop:
        control_loop["update_policy"] = surface.control_profile.update_policy
    if surface.control_profile.retune_interval_ms is not None and "retune_interval_ms" not in control_loop:
        control_loop["retune_interval_ms"] = surface.control_profile.retune_interval_ms
    result["control_loop"] = control_loop

    return result


def surface_instance_from_canonical(
    canonical: Dict[str, Any],
    *,
    source_ref: Optional[str] = None,
    scene_ref: Optional[str] = None,
    mount_surface: Optional[str] = None,
    mount_pos: Optional[List[float]] = None,
    mount_orientation_deg: Optional[List[float]] = None,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
) -> SurfaceInstance:
    """Build a SurfaceInstance from canonical metadata plus deployment placement."""
    digital_twin = canonical.get("digital_twin") or {}
    twin_surface = digital_twin.get("surface_instance") or {}
    twin_control = digital_twin.get("control_profile") or {}
    twin_constraints = digital_twin.get("deployment_constraints") or {}
    control_loop = canonical.get("control_loop") or {}
    deployment = canonical.get("deployment") or {}
    application = canonical.get("application_context") or {}
    stored_mount_pos = twin_surface.get("mount_pos")
    stored_mount_orientation = twin_surface.get("mount_orientation_deg")

    instance_id = twin_surface.get("instance_id") or f"surface_{uuid.uuid4().hex[:6]}"
    effective_source_ref = source_ref or twin_surface.get("source_ref") or "canonical_record"
    effective_scene_ref = scene_ref or digital_twin.get("scene_ref") or "scene_unknown"
    effective_mount_surface = (
        mount_surface
        or twin_surface.get("mount_surface")
        or twin_surface.get("mount_reference")
        or deployment.get("mounting_surface")
        or "wall"
    )
    effective_mount_pos = mount_pos or stored_mount_pos or [0.0, 0.0, 0.0]
    effective_mount_orientation = mount_orientation_deg or stored_mount_orientation or [0.0, 0.0, 0.0]
    effective_rows = rows if rows is not None else twin_surface.get("rows")
    effective_cols = cols if cols is not None else twin_surface.get("cols")
    interval_ms = control_loop.get("retune_interval_ms")
    if interval_ms is None:
        interval_ms = control_loop.get("retuning_interval_ms")
    control_profile = ControlProfile(
        mode=twin_control.get("mode") or ("adaptive" if control_loop.get("closed_loop") else "passive"),
        controller_ref=twin_control.get("controller_ref"),
        update_policy=twin_control.get("update_policy") or control_loop.get("update_policy"),
        retune_interval_ms=interval_ms,
    )

    deployment_constraints = None
    if twin_constraints:
        deployment_constraints = DeploymentConstraints(
            max_power_w=twin_constraints.get("max_power_w"),
            max_mass_g=twin_constraints.get("max_mass_g"),
            max_latency_ms=twin_constraints.get("max_latency_ms"),
        )

    return SurfaceInstance(
        instance_id=instance_id,
        source_ref=effective_source_ref,
        scene_ref=effective_scene_ref,
        mount_surface=effective_mount_surface,
        mount_pos=effective_mount_pos,
        mount_orientation_deg=effective_mount_orientation,
        rows=effective_rows,
        cols=effective_cols,
        element_spacing_wl=0.5,
        control_profile=control_profile,
        deployment_constraints=deployment_constraints,
        notes=str(application.get("objective") or "").strip(),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_surface_instance(s: SurfaceInstance) -> List[str]:
    """Return a list of validation errors for a surface instance. Empty = valid.

    Checks:
    - instance_id is non-empty
    - mount_pos has exactly 3 elements
    - rows and cols > 0 if provided
    - control_profile.mode is one of VALID_CONTROL_MODES
    """
    errors: List[str] = []

    if not s.instance_id or not s.instance_id.strip():
        errors.append("instance_id must be a non-empty string")

    if not isinstance(s.mount_pos, list) or len(s.mount_pos) != 3:
        errors.append(f"mount_pos must be a list of 3 floats, got {s.mount_pos!r}")

    if s.rows is not None and s.rows <= 0:
        errors.append(f"rows must be > 0 if provided, got {s.rows!r}")

    if s.cols is not None and s.cols <= 0:
        errors.append(f"cols must be > 0 if provided, got {s.cols!r}")

    if s.control_profile.mode not in VALID_CONTROL_MODES:
        errors.append(
            f"control_profile.mode={s.control_profile.mode!r} not in {VALID_CONTROL_MODES}"
        )

    return errors


def validate_scene_reference(scene: SceneReference) -> List[str]:
    """Return a list of validation errors for a scene reference. Empty = valid."""
    errors: List[str] = []

    if not scene.scene_id or not scene.scene_id.strip():
        errors.append("scene_id must be a non-empty string")

    if scene.scene_kind not in VALID_SCENE_KINDS:
        errors.append(
            f"scene_kind={scene.scene_kind!r} not in {VALID_SCENE_KINDS}"
        )

    for dim_name, dim_val in [("width_m", scene.width_m),
                               ("length_m", scene.length_m),
                               ("height_m", scene.height_m)]:
        if dim_val is not None and dim_val <= 0:
            errors.append(f"{dim_name} must be > 0 if provided, got {dim_val!r}")

    for s in scene.surface_instances:
        sub_errors = validate_surface_instance(s)
        for e in sub_errors:
            errors.append(f"surface_instance {s.instance_id!r}: {e}")

    return errors


# ---------------------------------------------------------------------------
# Worked examples
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # --- Example 1: passive RIS on south wall in a 10×8 m office ---
    scene = SceneReference(
        scene_id="office_10x8_60ghz",
        scene_kind="room",
        width_m=10,
        length_m=8,
        height_m=3,
        frequency_ghz=60.0,
    )
    ris = make_wall_ris(
        "skills/rflens.yaml",
        "office_10x8_60ghz",
        wall="south",
        center_pos=[5.0, 0.05, 2.0],
        rows=16,
        cols=16,
    )
    scene.add_surface(ris)
    print("Scene IR ops:", yaml_io.dumps(scene.to_scene_ir()))
    print("Twin block:", yaml_io.dumps(ris.to_canonical_twin_block()))

    scene_errors = validate_scene_reference(scene)
    print("Scene valid:", scene_errors == [], scene_errors)

    # --- Example 2: wearable glucose sensor ---
    sensor = make_wearable_surface("skills/wearable_glucose.yaml", body_site="wrist")
    errors = validate_surface_instance(sensor)
    print("Wearable sensor valid:", errors == [])
    print("Twin block:", yaml_io.dumps(sensor.to_canonical_twin_block()))
