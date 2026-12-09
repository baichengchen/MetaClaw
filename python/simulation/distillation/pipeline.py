"""Adapters between versioned COMSOL samples and mesh-surrogate batches.

The dataset layer intentionally stores solver-native, unit-bearing values.  This
module is the single conversion boundary that assembles graph edges, scales
input quantities, groups field components, applies finite-value masks, and
collates variable meshes for PyTorch.  No missing solver value is imputed as a
physical observation: non-finite values are replaced only in the tensor payload
and remain excluded by an explicit boolean mask.
"""

from __future__ import annotations

import hashlib
import itertools
from metaclaw_core import yaml_io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .dataset import DatasetSample, DistillationDataset, DATASET_BINDING, LEGACY_BINDING
from . import pipeline_legacy

PIPELINE_BINDING = "metaclaw.distillation-pipeline-yaml/2"


_NUMBER_WITH_UNIT = re.compile(
    r"^\s*([+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?)"
    r"\s*(?:\[([^\]]+)\])?\s*$"
)
_UNIT_TO_SI = {
    "": 1.0,
    "1": 1.0,
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "nm": 1e-9,
    "v": 1.0,
    "k": 1.0,
    "pa": 1.0,
    "hz": 1.0,
    "khz": 1e3,
    "mhz": 1e6,
    "ghz": 1e9,
}
_ELEMENT_DIMENSION = {
    "vtx": 0,
    "edg": 1,
    "tri": 2,
    "quad": 2,
    "tet": 3,
    "pyr": 3,
    "prism": 3,
    "hex": 3,
}


@dataclass(frozen=True)
class ParameterFeature:
    """One global problem parameter repeated as a node feature."""

    name: str
    scale_si: float = 1.0
    default_si: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("parameter feature name cannot be empty")
        if not math.isfinite(self.scale_si) or self.scale_si <= 0:
            raise ValueError("parameter feature scale_si must be finite and positive")


@dataclass(frozen=True)
class FieldTarget:
    """Group one or more COMSOL fields into a surrogate output head."""

    name: str
    sources: tuple[str, ...]
    include_imaginary: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.sources:
            raise ValueError("field target requires a name and at least one source")

    @property
    def output_dim(self) -> int:
        return len(self.sources) * (2 if self.include_imaginary else 1)


@dataclass(frozen=True)
class ScalarQOI:
    """Graph-level scalar derived from one masked field target."""

    name: str
    field_target: str
    reduction: str = "maximum"

    def __post_init__(self) -> None:
        if self.reduction not in {"maximum", "minimum", "mean", "l2_maximum"}:
            raise ValueError(f"unsupported scalar reduction {self.reduction!r}")


@dataclass(frozen=True)
class MeshBatchConfig:
    parameter_features: tuple[ParameterFeature, ...] = ()
    field_targets: tuple[FieldTarget, ...] = ()
    scalar_qois: tuple[ScalarQOI, ...] = ()
    physics_id_map: Mapping[str, int] = field(default_factory=dict)
    coupling_id_map: Mapping[str, int] = field(default_factory=dict)
    position_scale_m: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.position_scale_m) or self.position_scale_m <= 0:
            raise ValueError("position_scale_m must be finite and positive")
        field_names = [item.name for item in self.field_targets]
        if len(field_names) != len(set(field_names)):
            raise ValueError("field target names must be unique")
        known = set(field_names)
        missing = sorted({item.field_target for item in self.scalar_qois} - known)
        if missing:
            raise ValueError("scalar QoIs reference unknown field targets: " + ", ".join(missing))
        for mapping_name, mapping in (
            ("physics_id_map", self.physics_id_map),
            ("coupling_id_map", self.coupling_id_map),
        ):
            if any(int(value) < 0 for value in mapping.values()):
                raise ValueError(f"{mapping_name} values must be nonnegative")

    @property
    def node_input_dim(self) -> int:
        return len(self.parameter_features)

    @property
    def field_dims(self) -> Dict[str, int]:
        return {item.name: item.output_dim for item in self.field_targets}


JOULE_THERMAL_STRUCTURAL_CONFIG = MeshBatchConfig(
    parameter_features=(
        ParameterFeature("DV", scale_si=5.0),
        ParameterFeature("d", scale_si=3e-6),
        ParameterFeature("dw", scale_si=15e-6),
        ParameterFeature("gap", scale_si=3e-6),
        ParameterFeature("wb", scale_si=10e-6),
        ParameterFeature("wv", scale_si=25e-6),
        ParameterFeature("L", scale_si=240e-6),
    ),
    field_targets=(
        FieldTarget("electric_potential", ("electric_potential",)),
        FieldTarget(
            "current_density",
            ("current_density_x", "current_density_y", "current_density_z"),
        ),
        FieldTarget("heat_source", ("resistive_power_loss_density",)),
        FieldTarget("temperature", ("temperature",)),
        FieldTarget(
            "displacement",
            ("displacement_x", "displacement_y", "displacement_z"),
        ),
        FieldTarget("stress", ("von_mises_stress",)),
    ),
    scalar_qois=(
        ScalarQOI("maximum_temperature", "temperature", "maximum"),
        ScalarQOI("maximum_displacement", "displacement", "l2_maximum"),
        ScalarQOI("maximum_von_mises_stress", "stress", "maximum"),
    ),
    physics_id_map={
        "electric_currents": 1,
        "heat_transfer_in_solids": 2,
        "solid_mechanics": 3,
    },
    coupling_id_map={
        "joule_heating": 1,
        "thermal_expansion": 2,
    },
    position_scale_m=240e-6,
)


def parse_quantity_si(value: Any) -> float:
    """Parse a simple numeric COMSOL quantity into SI units.

    Derived expressions such as ``L-wb`` are deliberately rejected.  A model
    feature must point at an independently valued parameter, not silently use a
    symbolic expression whose dependencies are unavailable to this adapter.
    """

    if isinstance(value, bool) or value is None:
        raise ValueError("quantity must be numeric, not boolean/null")
    if isinstance(value, (int, float, np.number)):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("quantity must be finite")
        return result
    if isinstance(value, Mapping):
        if "value" not in value:
            raise ValueError("quantity mapping requires a value")
        number = parse_quantity_si(value["value"])
        unit = str(value.get("unit") or "").strip().lower()
        if unit not in _UNIT_TO_SI:
            raise ValueError(f"unsupported quantity unit {unit!r}")
        return number * _UNIT_TO_SI[unit]
    match = _NUMBER_WITH_UNIT.fullmatch(str(value))
    if match is None:
        raise ValueError(f"quantity is not a simple numeric expression: {value!r}")
    unit = (match.group(2) or "").strip().lower()
    if unit not in _UNIT_TO_SI:
        raise ValueError(f"unsupported quantity unit {unit!r}")
    result = float(match.group(1)) * _UNIT_TO_SI[unit]
    if not math.isfinite(result):
        raise ValueError("quantity must be finite")
    return result


def sample_to_mesh_batch(
    sample: DatasetSample,
    config: MeshBatchConfig,
) -> Dict[str, Any]:
    """Convert one verified dataset sample into a one-graph tensor batch."""

    mesh = _required_mapping(sample.inputs, "mesh")
    coordinates = np.asarray(mesh.get("coordinates_m"), dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or coordinates.shape[0] == 0:
        raise ValueError("sample mesh coordinates_m must have shape [N, 3]")
    if int(mesh.get("vertex_count", -1)) != coordinates.shape[0]:
        raise ValueError("sample mesh vertex_count does not match coordinates")
    if not np.isfinite(coordinates).all():
        raise ValueError("mesh coordinates must be finite")
    positions = torch.as_tensor(
        coordinates / config.position_scale_m, dtype=torch.float32
    )
    edge_index = build_bidirectional_edge_index(
        _required_mapping(mesh, "elements"), coordinates.shape[0]
    )

    parameter_values = _parameter_values(sample)
    normalized_parameters: list[float] = []
    for spec in config.parameter_features:
        if spec.name in parameter_values:
            physical = parse_quantity_si(parameter_values[spec.name])
        elif spec.default_si is not None:
            physical = float(spec.default_si)
        else:
            raise ValueError(f"sample lacks required parameter {spec.name!r}")
        normalized_parameters.append(physical / spec.scale_si)
    if normalized_parameters:
        node_features = torch.tensor(normalized_parameters, dtype=torch.float32).repeat(
            coordinates.shape[0], 1
        )
    else:
        node_features = torch.empty((coordinates.shape[0], 0), dtype=torch.float32)

    problem = _problem_payload(sample.problem)
    physics_ids = _graph_category_ids(
        problem.get("physics_nodes", ()), config.physics_id_map, "physics nodes"
    ).repeat(coordinates.shape[0], 1)
    coupling_ids_graph = _graph_category_ids(
        problem.get("coupling_edges", ()), config.coupling_id_map, "coupling edges"
    )
    coupling_ids = coupling_ids_graph.repeat(edge_index.shape[1], 1)

    output_root = _required_mapping(sample.outputs, "fields")
    field_targets: Dict[str, Tensor] = {}
    masks: Dict[str, Tensor] = {}
    for target_spec in config.field_targets:
        values, valid = _field_target(output_root, target_spec, coordinates.shape[0])
        field_targets[target_spec.name] = values
        masks[target_spec.name] = valid

    scalar_values = [
        _reduce_scalar(field_targets[item.field_target], masks[item.field_target], item)
        for item in config.scalar_qois
    ]
    scalar_targets = torch.tensor([scalar_values], dtype=torch.float32)
    binding = PIPELINE_BINDING if sample.binding_format == DATASET_BINDING else sample.binding_format
    topology_signature = _topology_signature(mesh, binding_format=binding)
    parameter_features = torch.tensor(
        [normalized_parameters], dtype=torch.float32
    )
    return {
        "node_positions": positions,
        "node_features": node_features,
        "edge_index": edge_index,
        "batch_index": torch.zeros(coordinates.shape[0], dtype=torch.long),
        "physics_ids": physics_ids,
        "coupling_ids": coupling_ids,
        "targets": {"fields": field_targets, "scalar_qoi": scalar_targets},
        "field_targets": field_targets,
        "scalar_targets": scalar_targets,
        "masks": masks,
        "parameter_features": parameter_features,
        "ood_input_features": parameter_features,
        "num_graphs": 1,
        "template_id": sample.template_id,
        "topology_signature": topology_signature,
        "identity_encoding": binding,
        "template_ids": [sample.template_id],
        "topology_signatures": [topology_signature],
        "sample_ids": [sample.resolved_sample_id],
        "geometry_families": [sample.geometry_family],
        "coordinate_scale_m": config.position_scale_m,
        "parameter_feature_names": [item.name for item in config.parameter_features],
        "scalar_qoi_names": [item.name for item in config.scalar_qois],
    }


def build_bidirectional_edge_index(
    element_groups: Mapping[str, Any], vertex_count: int
) -> Tensor:
    """Create deterministic directed graph edges from highest-dimensional cells."""

    if vertex_count <= 0:
        raise ValueError("vertex_count must be positive")
    recognized = [
        (str(name), value)
        for name, value in element_groups.items()
        if str(name) in _ELEMENT_DIMENSION and isinstance(value, Mapping)
    ]
    if not recognized:
        raise ValueError("mesh has no recognized COMSOL element groups")
    highest_dimension = max(_ELEMENT_DIMENSION[name] for name, _ in recognized)
    edges: set[tuple[int, int]] = set()
    for name, group in recognized:
        if _ELEMENT_DIMENSION[name] != highest_dimension:
            continue
        connectivity = group.get("connectivity")
        if not isinstance(connectivity, (list, tuple, np.ndarray)):
            raise ValueError(f"element group {name!r} lacks connectivity")
        for element in connectivity:
            nodes = [int(item) for item in element]
            if len(nodes) < 2 or len(nodes) != len(set(nodes)):
                raise ValueError(f"element group {name!r} contains degenerate connectivity")
            if any(node < 0 or node >= vertex_count for node in nodes):
                raise ValueError(f"element group {name!r} references an unknown vertex")
            for left, right in itertools.combinations(nodes, 2):
                edges.add((left, right))
                edges.add((right, left))
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    ordered = sorted(edges)
    return torch.tensor(ordered, dtype=torch.long).t().contiguous()


def collate_mesh_batches(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Collate one-graph batches while offsetting variable-mesh edge indices."""

    if not items:
        raise ValueError("cannot collate an empty batch")
    bindings = {item.get("identity_encoding", LEGACY_BINDING) for item in items}
    if len(bindings) != 1 or not bindings <= {PIPELINE_BINDING, LEGACY_BINDING}:
        raise ValueError("Cannot collate mixed or unsupported pipeline identity generations")
    binding = next(iter(bindings))
    field_names = set(_required_mapping(items[0], "field_targets"))
    if any(set(_required_mapping(item, "field_targets")) != field_names for item in items):
        raise ValueError("all samples in a training batch must share field targets")
    node_offsets: list[int] = []
    total = 0
    for item in items:
        node_offsets.append(total)
        total += int(_required_tensor(item, "node_positions").shape[0])

    edge_parts = [
        _required_tensor(item, "edge_index") + offset
        for item, offset in zip(items, node_offsets)
    ]
    physics_parts = _pad_categorical_rows(
        [_required_tensor(item, "physics_ids") for item in items]
    )
    coupling_parts = _pad_categorical_rows(
        [_required_tensor(item, "coupling_ids") for item in items]
    )
    fields = {
        name: torch.cat([_required_mapping(item, "field_targets")[name] for item in items])
        for name in sorted(field_names)
    }
    masks = {
        name: torch.cat([_required_mapping(item, "masks")[name] for item in items])
        for name in sorted(field_names)
    }
    batch_index = torch.cat(
        [
            torch.full(
                (_required_tensor(item, "node_positions").shape[0],),
                graph,
                dtype=torch.long,
            )
            for graph, item in enumerate(items)
        ]
    )
    scalar_targets = torch.cat(
        [_required_tensor(item, "scalar_targets") for item in items], dim=0
    )
    result: Dict[str, Any] = {
        "node_positions": torch.cat(
            [_required_tensor(item, "node_positions") for item in items], dim=0
        ),
        "node_features": torch.cat(
            [_required_tensor(item, "node_features") for item in items], dim=0
        ),
        "edge_index": torch.cat(edge_parts, dim=1),
        "batch_index": batch_index,
        "physics_ids": torch.cat(physics_parts, dim=0),
        "coupling_ids": torch.cat(coupling_parts, dim=0),
        "field_targets": fields,
        "scalar_targets": scalar_targets,
        "targets": {"fields": fields, "scalar_qoi": scalar_targets},
        "masks": masks,
        "parameter_features": torch.cat(
            [_required_tensor(item, "parameter_features") for item in items], dim=0
        ),
        "ood_input_features": torch.cat(
            [_required_tensor(item, "ood_input_features") for item in items], dim=0
        ),
        "num_graphs": len(items),
    }
    for key in (
        "template_ids",
        "topology_signatures",
        "sample_ids",
        "geometry_families",
    ):
        result[key] = [value for item in items for value in item.get(key, [])]
    result["identity_encoding"] = binding
    result["template_id"] = _categorical_batch_value(result["template_ids"], binding_format=binding)
    result["topology_signature"] = _categorical_batch_value(
        result["topology_signatures"], binding_format=binding
    )
    result["coordinate_scale_m"] = items[0].get("coordinate_scale_m", 1.0)
    result["parameter_feature_names"] = list(items[0].get("parameter_feature_names", []))
    result["scalar_qoi_names"] = list(items[0].get("scalar_qoi_names", []))
    return result


class DistillationTorchDataset(Dataset[Dict[str, Any]]):
    """Lazy torch Dataset backed by immutable HDF5 distillation shards."""

    def __init__(
        self,
        dataset: DistillationDataset,
        config: MeshBatchConfig,
        *,
        split: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.ids = dataset.sample_ids(split)
        if not self.ids:
            raise ValueError("the requested dataset split is empty")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return sample_to_mesh_batch(self.dataset.load_sample(self.ids[index]), self.config)


def normalization_statistics(
    batches: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute finite, mask-aware streaming affine statistics."""

    input_accumulator: _MomentAccumulator | None = None
    field_accumulators: Dict[str, _MomentAccumulator] = {}
    scalar_accumulator: _MomentAccumulator | None = None
    seen = 0
    for batch in batches:
        seen += 1
        inputs = _required_tensor(batch, "node_features")
        if input_accumulator is None:
            input_accumulator = _MomentAccumulator(inputs.shape[-1])
        input_accumulator.update(inputs)
        fields = _required_mapping(batch, "field_targets")
        masks = _required_mapping(batch, "masks")
        for name, values in fields.items():
            tensor = torch.as_tensor(values)
            accumulator = field_accumulators.setdefault(
                str(name), _MomentAccumulator(tensor.shape[-1])
            )
            accumulator.update(tensor, torch.as_tensor(masks[name]))
        scalars = _required_tensor(batch, "scalar_targets")
        if scalar_accumulator is None:
            scalar_accumulator = _MomentAccumulator(scalars.shape[-1])
        scalar_accumulator.update(scalars)
    if seen == 0 or input_accumulator is None or scalar_accumulator is None:
        raise ValueError("cannot estimate normalization from no batches")
    return {
        "input_mean": input_accumulator.mean(),
        "input_std": input_accumulator.std(),
        "target_stats": {
            **{
                name: {"mean": item.mean(), "std": item.std()}
                for name, item in sorted(field_accumulators.items())
            },
            "scalar_qoi": {
                "mean": scalar_accumulator.mean(),
                "std": scalar_accumulator.std(),
            },
        },
    }


class _MomentAccumulator:
    def __init__(self, width: int) -> None:
        self.count = torch.zeros(width, dtype=torch.float64)
        self.total = torch.zeros(width, dtype=torch.float64)
        self.square_total = torch.zeros(width, dtype=torch.float64)

    def update(self, values: Tensor, mask: Tensor | None = None) -> None:
        matrix = torch.as_tensor(values, dtype=torch.float64).reshape(-1, values.shape[-1])
        valid = torch.isfinite(matrix)
        if mask is not None:
            valid &= torch.as_tensor(mask, dtype=torch.bool).reshape_as(matrix)
        safe = torch.where(valid, matrix, torch.zeros_like(matrix))
        self.count += valid.sum(dim=0)
        self.total += safe.sum(dim=0)
        self.square_total += safe.square().sum(dim=0)

    def mean(self) -> list[float]:
        if torch.any(self.count == 0):
            raise ValueError("normalization component has no finite observations")
        return (self.total / self.count).tolist()

    def std(self) -> list[float]:
        mean = self.total / self.count.clamp_min(1)
        variance = self.square_total / self.count.clamp_min(1) - mean.square()
        return variance.clamp_min(1e-12).sqrt().tolist()


def _parameter_values(sample: DatasetSample) -> Dict[str, Any]:
    values = dict(_problem_payload(sample.problem).get("parameters", {}))

    def apply_parameter_mappings(container: Mapping[str, Any]) -> None:
        for key in ("geometry_parameters", "parameters", "parameter_overrides"):
            candidate = container.get(key)
            if isinstance(candidate, Mapping):
                values.update({str(name): item for name, item in candidate.items()})

    if isinstance(sample.identity_inputs, Mapping):
        apply_parameter_mappings(sample.identity_inputs)
    apply_parameter_mappings(sample.inputs)
    records = sample.inputs.get("parameters", [])
    if isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        for record in records:
            if isinstance(record, Mapping) and record.get("name"):
                # The exporter records the parameter state actually loaded by
                # COMSOL, so it has precedence over request/default metadata.
                values[str(record["name"])] = record.get("expression")
    return values


def _graph_category_ids(
    records: Any, mapping: Mapping[str, int], label: str
) -> Tensor:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError(f"problem {label} must be a sequence")
    ids: list[int] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError(f"problem {label} entries must be mappings")
        kind = str(record.get("kind") or "")
        ids.append(int(mapping.get(kind, 0)))
    if not ids:
        ids = [0]
    return torch.tensor([ids], dtype=torch.long)


def _field_target(
    fields: Mapping[str, Any], spec: FieldTarget, vertex_count: int
) -> tuple[Tensor, Tensor]:
    real_parts: list[Tensor] = []
    real_masks: list[Tensor] = []
    imaginary_parts: list[Tensor] = []
    imaginary_masks: list[Tensor] = []
    for source in spec.sources:
        record = _required_mapping(fields, source)
        real, real_mask = _masked_component(record, "real", "real_finite_mask", vertex_count)
        real_parts.append(real)
        real_masks.append(real_mask)
        if spec.include_imaginary:
            imag, imag_mask = _masked_component(
                record, "imag", "imag_finite_mask", vertex_count
            )
            imaginary_parts.append(imag)
            imaginary_masks.append(imag_mask)
    values = torch.stack(real_parts + imaginary_parts, dim=-1).to(torch.float32)
    valid = torch.stack(real_masks + imaginary_masks, dim=-1)
    values = torch.where(valid, values, torch.zeros_like(values))
    return values, valid


def _masked_component(
    record: Mapping[str, Any], value_key: str, mask_key: str, vertex_count: int
) -> tuple[Tensor, Tensor]:
    values = torch.as_tensor(record.get(value_key), dtype=torch.float64)
    mask = torch.as_tensor(record.get(mask_key), dtype=torch.bool)
    if values.ndim != 1 or values.shape[0] != vertex_count or mask.shape != values.shape:
        raise ValueError(f"field {value_key!r} values/mask are not mesh-vertex aligned")
    mask = mask & torch.isfinite(values)
    return values, mask


def _reduce_scalar(values: Tensor, mask: Tensor, spec: ScalarQOI) -> float:
    if spec.reduction == "l2_maximum":
        row_valid = mask.all(dim=-1)
        reduced_values = torch.linalg.vector_norm(values, dim=-1)
    else:
        row_valid = mask.all(dim=-1)
        reduced_values = values[:, 0] if values.shape[1] == 1 else values.mean(dim=-1)
    selected = reduced_values[row_valid]
    if selected.numel() == 0:
        raise ValueError(f"scalar QoI {spec.name!r} has no finite field observations")
    if spec.reduction in {"maximum", "l2_maximum"}:
        return float(selected.max())
    if spec.reduction == "minimum":
        return float(selected.min())
    return float(selected.mean())


def _topology_signature(mesh: Mapping[str, Any], *, binding_format: str = PIPELINE_BINDING) -> str:
    elements = _required_mapping(mesh, "elements")
    topology: Dict[str, list[list[int]]] = {}
    for name in sorted(elements):
        group = _required_mapping(elements, name)
        connectivity = group.get("connectivity")
        if not isinstance(connectivity, (list, tuple, np.ndarray)):
            raise ValueError(f"element group {name!r} lacks connectivity")
        topology[str(name)] = [
            [int(vertex) for vertex in element] for element in connectivity
        ]
    if binding_format == LEGACY_BINDING:
        return pipeline_legacy.topology_signature(topology)
    canonical = _identity_document(topology, "topology", binding_format)
    return "yaml-v2:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _problem_payload(problem: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a direct problem or the canonical record's multiphysics block."""

    nested = problem.get("multiphysics")
    if nested is None:
        return problem
    if not isinstance(nested, Mapping):
        raise ValueError("problem.multiphysics must be a mapping")
    return nested


def _pad_categorical_rows(values: Sequence[Tensor]) -> list[Tensor]:
    width = max(int(item.shape[1]) for item in values)
    return [
        torch.nn.functional.pad(item, (0, width - item.shape[1]), value=0)
        if item.shape[1] < width
        else item
        for item in values
    ]


def _identity_document(payload, kind, binding_format):
    if binding_format != PIPELINE_BINDING:
        raise ValueError("Unsupported pipeline identity encoding")
    return yaml_io.dumps({"encoding": binding_format, "kind": kind, "payload": payload}, sort_keys=True)


def _categorical_batch_value(values: Sequence[Any], *, binding_format: str = PIPELINE_BINDING) -> str:
    if binding_format not in {PIPELINE_BINDING, LEGACY_BINDING}:
        raise ValueError("Unsupported pipeline identity encoding")
    normalized = [str(value) for value in values]
    unique = sorted(set(normalized))
    if len(unique) == 1:
        return unique[0]
    if binding_format == LEGACY_BINDING:
        return pipeline_legacy.categorical_signature(normalized)
    canonical = _identity_document(normalized, "categorical-batch", binding_format)
    return "mixed:yaml-v2:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _required_mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    item = value.get(key)
    if not isinstance(item, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return item


def _required_tensor(value: Mapping[str, Any], key: str) -> Tensor:
    item = value.get(key)
    if not isinstance(item, Tensor):
        raise ValueError(f"{key} must be a torch tensor")
    return item


__all__ = [
    "DistillationTorchDataset",
    "FieldTarget",
    "JOULE_THERMAL_STRUCTURAL_CONFIG",
    "MeshBatchConfig",
    "ParameterFeature",
    "ScalarQOI",
    "build_bidirectional_edge_index",
    "collate_mesh_batches",
    "normalization_statistics",
    "parse_quantity_si",
    "sample_to_mesh_batch",
]
