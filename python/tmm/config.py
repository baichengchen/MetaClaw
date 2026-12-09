"""
Configuration objects for the absorbed TMM optimization backend.

The original THzSensing tool stored configuration in JSON and passed that JSON
into a Flask application. MetaClaw reuses the same data model, but keeps it in
this small, dependency-free module so both the runner and the optimizer can
share one canonical schema.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from metaclaw_core.yaml_io import read_yaml, write_yaml
import math
from typing import Any, Dict, List, Optional


def _require_mapping(data: Any, label: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a mapping")
    return dict(data)


def _reject_unknown(data: Dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {', '.join(unknown)}")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


@dataclass
class MaterialProperty:
    """Dielectric endpoints for the reviewed neutral-factor mixing model.

    ``e1`` is the void/background relative permittivity and ``e2`` is the
    solid/material relative permittivity. Historical calibration-factor fields
    remain readable for schema compatibility, but only the neutral value 1.0
    is accepted because no reviewed scientific formula exists for applying
    non-neutral factors.
    """

    name: str
    e1: float
    e2: float
    loss_tangent: float = 0.0
    infill_factor_x: float = 1.0
    infill_factor_y: float = 1.0


@dataclass
class LayerConfig:
    """Per-layer configuration; infill values are material fill fractions."""

    layer_id: int
    name: str
    material: MaterialProperty
    infill_min: float = 0.1
    infill_max: float = 0.8
    thickness_min: float = 1e-3
    thickness_max: float = 5e-3
    trailing_spacer: bool = True
    is_fixed: bool = False
    fixed_infill: float = 0.0
    fixed_thickness: float = 2e-3

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["material"] = asdict(self.material)
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LayerConfig":
        payload = _require_mapping(data, "layer")
        _reject_unknown(
            payload,
            set(asdict(cls(layer_id=0, name="", material=MaterialProperty("", 1.0, 1.0)))),
            "layer",
        )
        material_data = _require_mapping(payload.get("material", {}), "layer.material")
        _reject_unknown(material_data, set(asdict(MaterialProperty("", 1.0, 1.0))), "layer.material")
        material = MaterialProperty(**material_data)
        payload.pop("material", None)
        return cls(material=material, **payload)


@dataclass
class TMMLayers:
    """Full device stack including optional spacer configuration."""

    layers: List[LayerConfig] = field(default_factory=list)
    leading_spacer: bool = True
    spacer_thickness: float = 0.5e-3
    spacer_e_x: float = 2.57
    spacer_e_y: float = 2.57
    spacer_loss_tangent: float = 0.0

    def add_layer(self, layer: LayerConfig) -> None:
        self.layers.append(layer)

    def remove_layer(self, layer_id: int) -> None:
        self.layers = [layer for layer in self.layers if layer.layer_id != layer_id]

    def get_num_layers(self) -> int:
        return len(self.layers)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layers": [layer.to_dict() for layer in self.layers],
            "leading_spacer": self.leading_spacer,
            "spacer_thickness": self.spacer_thickness,
            "spacer_e_x": self.spacer_e_x,
            "spacer_e_y": self.spacer_e_y,
            "spacer_loss_tangent": self.spacer_loss_tangent,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TMMLayers":
        payload = _require_mapping(data, "layers")
        _reject_unknown(
            payload,
            {
                "layers",
                "leading_spacer",
                "spacer_thickness",
                "spacer_e_x",
                "spacer_e_y",
                "spacer_loss_tangent",
            },
            "layers",
        )
        raw_layers = payload.get("layers", [])
        if not isinstance(raw_layers, list):
            raise ValueError("layers.layers must be a sequence")
        return cls(
            layers=[LayerConfig.from_dict(layer) for layer in raw_layers],
            leading_spacer=payload.get("leading_spacer", True),
            spacer_thickness=payload.get("spacer_thickness", 0.5e-3),
            spacer_e_x=payload.get("spacer_e_x", 2.57),
            spacer_e_y=payload.get("spacer_e_y", 2.57),
            spacer_loss_tangent=payload.get("spacer_loss_tangent", 0.0),
        )


@dataclass
class GlobalConfig:
    """Global TMM frequency sweep, target, and solver configuration."""

    freq_start: float = 58e9
    freq_stop: float = 63e9
    freq_step: float = 0.1e9
    target_freq_idx: int = 20
    theta_in: float = 0.0
    theta_out: float = 0.0
    phase: float = 0.0
    phase_weight: float = 15.0
    input_dielectric: float = 1.0
    output_dielectric: Optional[float] = None
    output_layer_id: Optional[int] = None
    total_max_thickness: float = 10e-3
    optimize_S11: bool = True
    optimize_S12: bool = True
    optimize_S21: bool = True
    optimize_S22: bool = True
    optimize_bandwidth: bool = False
    solver: str = "trust-constr"
    max_iterations: int = 1000
    tolerance: float = 1e-6
    optimality_tolerance: float = 1e-6
    constraint_tolerance: float = 1e-6
    step_tolerance: float = 1e-10

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GlobalConfig":
        payload = _require_mapping(data, "global_params")
        allowed = set(asdict(cls())) | {"e_in", "e_out"}
        _reject_unknown(payload, allowed, "global_params")
        if "e_in" in payload and "input_dielectric" not in payload:
            payload["input_dielectric"] = payload["e_in"]
        if "e_out" in payload and "output_dielectric" not in payload:
            payload["output_dielectric"] = payload["e_out"]
        if "optimality_tolerance" not in payload and "tolerance" in payload:
            payload["optimality_tolerance"] = payload["tolerance"]
        if "constraint_tolerance" not in payload and "tolerance" in payload:
            payload["constraint_tolerance"] = payload["tolerance"]
        canonical_allowed = set(asdict(cls()))
        return cls(**{key: value for key, value in payload.items() if key in canonical_allowed})


@dataclass
class OptimizationConfig:
    """Top-level TMM optimization configuration."""

    layers: TMMLayers
    global_params: GlobalConfig
    name: str = "TMM_Optimization"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "layers": self.layers.to_dict(),
            "global_params": self.global_params.to_dict(),
        }

    def validate(self, *, max_frequency_points: int = 100_001) -> None:
        """Validate numerical and physical bounds before allocating arrays."""

        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 160:
            raise ValueError("name must be a nonempty string of at most 160 characters")
        if not self.layers.layers or len(self.layers.layers) > 256:
            raise ValueError("layers.layers must contain 1 to 256 layers")
        if not isinstance(self.layers.leading_spacer, bool):
            raise ValueError("layers.leading_spacer must be a boolean")

        spacer_thickness = _finite(self.layers.spacer_thickness, "layers.spacer_thickness")
        spacer_ex = _finite(self.layers.spacer_e_x, "layers.spacer_e_x")
        spacer_ey = _finite(self.layers.spacer_e_y, "layers.spacer_e_y")
        spacer_loss = _finite(self.layers.spacer_loss_tangent, "layers.spacer_loss_tangent")
        if spacer_thickness < 0 or spacer_ex <= 0 or spacer_ey <= 0 or spacer_loss < 0:
            raise ValueError("spacer thickness/loss must be nonnegative and permittivity must be positive")

        ids: set[int] = set()
        names: set[str] = set()
        for index, layer in enumerate(self.layers.layers):
            prefix = f"layers.layers[{index}]"
            if isinstance(layer.layer_id, bool) or not isinstance(layer.layer_id, int):
                raise ValueError(f"{prefix}.layer_id must be an integer")
            if layer.layer_id in ids:
                raise ValueError(f"duplicate layer_id: {layer.layer_id}")
            ids.add(layer.layer_id)
            if not isinstance(layer.name, str) or not layer.name.strip() or len(layer.name) > 160:
                raise ValueError(f"{prefix}.name must be a nonempty bounded string")
            if layer.name in names:
                raise ValueError(f"duplicate layer name: {layer.name}")
            names.add(layer.name)
            if not isinstance(layer.is_fixed, bool) or not isinstance(layer.trailing_spacer, bool):
                raise ValueError(f"{prefix}.is_fixed/trailing_spacer must be booleans")

            infill_min = _finite(layer.infill_min, f"{prefix}.infill_min")
            infill_max = _finite(layer.infill_max, f"{prefix}.infill_max")
            thickness_min = _finite(layer.thickness_min, f"{prefix}.thickness_min")
            thickness_max = _finite(layer.thickness_max, f"{prefix}.thickness_max")
            fixed_infill = _finite(layer.fixed_infill, f"{prefix}.fixed_infill")
            fixed_thickness = _finite(layer.fixed_thickness, f"{prefix}.fixed_thickness")
            if not (0 <= infill_min <= infill_max <= 1):
                raise ValueError(f"{prefix} infill bounds must satisfy 0 <= min <= max <= 1")
            if not (0 < thickness_min <= thickness_max):
                raise ValueError(f"{prefix} thickness bounds must be finite and positive")
            if layer.is_fixed and not (0 <= fixed_infill <= 1 and fixed_thickness > 0):
                raise ValueError(f"{prefix} fixed infill/thickness is invalid")

            material = layer.material
            if not isinstance(material.name, str) or not material.name.strip():
                raise ValueError(f"{prefix}.material.name must be nonempty")
            e1 = _finite(material.e1, f"{prefix}.material.e1")
            e2 = _finite(material.e2, f"{prefix}.material.e2")
            loss = _finite(material.loss_tangent, f"{prefix}.material.loss_tangent")
            factor_x = _finite(material.infill_factor_x, f"{prefix}.material.infill_factor_x")
            factor_y = _finite(material.infill_factor_y, f"{prefix}.material.infill_factor_y")
            if e1 <= 0 or e2 <= 0 or loss < 0:
                raise ValueError(f"{prefix} material permittivity must be positive and loss nonnegative")
            if factor_x != 1.0 or factor_y != 1.0:
                raise ValueError(
                    f"{prefix} uses unsupported non-neutral infill factors; "
                    "MetaClaw does not infer an unreviewed dielectric mixing formula"
                )

        params = self.global_params
        freq_start = _finite(params.freq_start, "global_params.freq_start")
        freq_stop = _finite(params.freq_stop, "global_params.freq_stop")
        freq_step = _finite(params.freq_step, "global_params.freq_step")
        if freq_start <= 0 or freq_stop < freq_start or freq_step <= 0:
            raise ValueError("frequency sweep must have 0 < start <= stop and positive step")
        sweep_intervals = (freq_stop - freq_start) / freq_step
        if not math.isfinite(sweep_intervals):
            raise ValueError("frequency sweep interval count must be finite")
        point_count = int(math.floor(sweep_intervals + 0.5)) + 1
        if point_count < 1 or point_count > max_frequency_points:
            raise ValueError(f"frequency sweep must contain 1 to {max_frequency_points} points")
        if isinstance(params.target_freq_idx, bool) or not isinstance(params.target_freq_idx, int):
            raise ValueError("global_params.target_freq_idx must be an integer")
        if not 0 <= params.target_freq_idx < point_count:
            raise ValueError("global_params.target_freq_idx is outside the frequency sweep")
        if not (-89.0 <= _finite(params.theta_in, "global_params.theta_in") <= 89.0):
            raise ValueError("global_params.theta_in must be between -89 and 89 degrees")
        if not (-89.0 <= _finite(params.theta_out, "global_params.theta_out") <= 89.0):
            raise ValueError("global_params.theta_out must be between -89 and 89 degrees")
        _finite(params.phase, "global_params.phase")
        if _finite(params.phase_weight, "global_params.phase_weight") < 0:
            raise ValueError("global_params.phase_weight must be nonnegative")
        if _finite(params.input_dielectric, "global_params.input_dielectric") <= 0:
            raise ValueError("global_params.input_dielectric must be positive")
        if params.output_dielectric is not None and _finite(params.output_dielectric, "global_params.output_dielectric") <= 0:
            raise ValueError("global_params.output_dielectric must be positive")
        if params.output_layer_id is not None and params.output_layer_id not in ids:
            raise ValueError("global_params.output_layer_id does not identify a configured layer")
        if _finite(params.total_max_thickness, "global_params.total_max_thickness") <= 0:
            raise ValueError("global_params.total_max_thickness must be positive")
        objective_fields = (params.optimize_S11, params.optimize_S12, params.optimize_S21, params.optimize_S22)
        if any(not isinstance(value, bool) for value in objective_fields) or not any(objective_fields):
            raise ValueError("at least one optimize_Sij boolean must be true")
        if not isinstance(params.optimize_bandwidth, bool):
            raise ValueError("global_params.optimize_bandwidth must be a boolean")
        if str(params.solver).strip().lower() not in {"slsqp", "trust-constr"}:
            raise ValueError("global_params.solver must be 'slsqp' or 'trust-constr'")
        if isinstance(params.max_iterations, bool) or not isinstance(params.max_iterations, int) or not 1 <= params.max_iterations <= 1_000_000:
            raise ValueError("global_params.max_iterations must be an integer from 1 to 1,000,000")
        for field_name in ("tolerance", "optimality_tolerance", "constraint_tolerance", "step_tolerance"):
            if _finite(getattr(params, field_name), f"global_params.{field_name}") <= 0:
                raise ValueError(f"global_params.{field_name} must be positive")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptimizationConfig":
        payload = _require_mapping(data, "optimization config")
        _reject_unknown(payload, {"name", "layers", "global_params"}, "optimization config")
        if "layers" not in payload or "global_params" not in payload:
            raise ValueError("optimization config requires layers and global_params")
        config = cls(
            layers=TMMLayers.from_dict(payload["layers"]),
            global_params=GlobalConfig.from_dict(payload["global_params"]),
            name=payload.get("name", "TMM_Optimization"),
        )
        config.validate()
        return config

    def save_yaml(self, filepath: str, *, overwrite: bool = False) -> None:
        self.validate()
        write_yaml(filepath, self.to_dict(), overwrite=overwrite, max_bytes=4 * 1024 * 1024)

    @classmethod
    def load_yaml(cls, filepath: str) -> "OptimizationConfig":
        return cls.from_dict(read_yaml(filepath, max_bytes=4 * 1024 * 1024))

    @classmethod
    def load_json(cls, filepath: str) -> "OptimizationConfig":
        """Read-only compatibility name for retained original configuration inputs."""
        return cls.load_yaml(filepath)

    def save_json(self, filepath: str) -> None:
        """Compatibility call requires an explicit YAML export destination."""
        self.save_yaml(filepath)


MATERIALS = {
    "Air": MaterialProperty(name="Air", e1=1.0, e2=1.0, loss_tangent=0.0),
    "PLA": MaterialProperty(name="PLA", e1=1.0, e2=2.57, loss_tangent=0.01),
    "ABS": MaterialProperty(name="ABS", e1=1.0, e2=2.6, loss_tangent=0.008),
    "PETG": MaterialProperty(name="PETG", e1=1.0, e2=3.0, loss_tangent=0.015),
    "PP": MaterialProperty(name="PP", e1=1.0, e2=2.2, loss_tangent=0.005),
    "TPU": MaterialProperty(name="TPU", e1=1.0, e2=2.8, loss_tangent=0.02),
    "Dry Skin": MaterialProperty(name="Dry Skin", e1=1.0, e2=8.0, loss_tangent=0.5),
    "Fat": MaterialProperty(name="Fat", e1=1.0, e2=3.0, loss_tangent=0.15),
    "Bone": MaterialProperty(name="Bone", e1=1.0, e2=4.5, loss_tangent=0.1),
    "Dry Wood": MaterialProperty(name="Dry Wood", e1=1.0, e2=1.5, loss_tangent=0.02),
    "Dry Concrete": MaterialProperty(name="Dry Concrete", e1=1.0, e2=4.0, loss_tangent=0.03),
    "Water": MaterialProperty(name="Water", e1=1.0, e2=10.0, loss_tangent=1.0),
}
