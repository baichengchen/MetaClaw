"""Engine-neutral, unaltered sampled scattering blocks and admission evidence."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import numpy as np

from . import nport
from .blocks import validate_seam
from .s_parameters import display_components

SCHEMA = "metaclaw.board-sblock/1"
WAVE_CONVENTION = "power-rms:+jwt"
EVIDENCE = ("field_converged", "field_unconverged", "vendor_data", "user_entry",
            "analytic_estimate", "ideal", "unmodelled")
FIELD_MODELS = {"harp_planar", "harp_stack", "body_fixture"}
HARP_ENGINE = ("Volumetric FDTD with zero-thickness PEC sheets; not a surface-current solver. "
               "2.5D describes the planar region, not the method.")
MAXIMUM_CONDITION = 1e8


def seam_records(port):
    """All physical pads represented by a port, including merged terminals."""
    seams = port.get("seams")
    if seams is None:
        seams = [port]
    if not isinstance(seams, list) or not seams:
        raise ValueError("Port seams must be a nonempty list")
    return seams


def validate_ports(ports):
    """Validate every pad and exact shared-pad binding; report both references."""
    records = {}
    for port in ports:
        if not isinstance(port, dict):
            raise ValueError("Port must carry a seam mapping")
        if not isinstance(port.get("node"), str) or not port["node"]:
            raise ValueError("Port node is missing")
        expected = port.get("reference_conductor")
        seams = seam_records(port)
        if port["node"] not in {seam.get("node") for seam in seams}:
            raise ValueError(f"Port {port['node']} is absent from its physical seams")
        for seam in seams:
            actual = seam.get("reference_conductor")
            if expected != actual or not isinstance(actual, str) or not actual:
                raise ValueError(f"Seam {seam.get('node')} reference mismatch: {expected!r} versus {actual!r}")
            try:
                validate_seam(seam, seam)
                if seam.get("net") != port.get("net"):
                    raise ValueError("Port net differs from its physical seam")
                if seam["node"] == port["node"]:
                    validate_seam(port, seam)
                if seam["node"] in records:
                    other = records[seam["node"]]
                    if other.get("reference_conductor") != actual:
                        raise ValueError(f"Seam {seam['node']} reference mismatch: "
                                         f"{other.get('reference_conductor')!r} versus {actual!r}")
                    validate_seam(other, seam)
            except ValueError as exc:
                raise ValueError(f"Seam {seam.get('node')}: {exc}") from exc
            records[seam["node"]] = seam
    return records


@dataclass
class SBlock:
    id: str
    model_kind: str
    freqs: object
    s: object
    ports: list[dict]
    reference_ohms: object
    evidence_class: str
    engine_statement: str
    limitations: list[str] = field(default_factory=list)
    source: dict = field(default_factory=dict)
    land_owner: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    wave_convention: str = WAVE_CONVENTION

    def __post_init__(self):
        self.freqs = np.asarray(self.freqs, dtype=float).copy()
        self.s = np.asarray(self.s, dtype=complex).copy()
        self.ports = deepcopy(self.ports)
        self.reference_ohms = nport.references(self.reference_ohms, len(self.ports))
        self.source, self.metadata = deepcopy(self.source), deepcopy(self.metadata)
        self.limitations, self.land_owner = list(self.limitations), list(self.land_owner)
        if self.model_kind in FIELD_MODELS:
            self.engine_statement = HARP_ENGINE
            if "feed and port discontinuity included" not in self.limitations:
                self.limitations.append("feed and port discontinuity included")
        if not self.land_owner:
            self.land_owner = sorted({p.get("land_owner") for p in self.ports if p.get("land_owner")})

    @property
    def passivity_limit(self):
        return 1.001 if self.model_kind in FIELD_MODELS else 1.0 + 1e-9

    def checks(self, board_freqs=None):
        shape = (self.freqs.ndim == 1 and self.s.shape == (len(self.freqs), len(self.ports), len(self.ports))
                 and len(self.freqs) > 0 and len(self.ports) > 0)
        finite = bool(np.isfinite(self.freqs).all() and np.isfinite(self.s).all())
        frequency_order = bool(self.freqs.ndim == 1 and len(self.freqs) and np.all(self.freqs > 0)
                               and np.all(np.diff(self.freqs) > 0))
        coverage = board_freqs is None or np.array_equal(self.freqs, np.asarray(board_freqs, dtype=float))
        singular = float(np.linalg.svd(self.s, compute_uv=False).max()) if shape and finite else None
        reciprocity = float(np.abs(self.s - self.s.transpose(0, 2, 1)).max()) if shape and finite else None
        seam_error = None
        try:
            validate_ports(self.ports)
        except (ValueError, TypeError, KeyError) as exc:
            seam_error = str(exc)
        delays = []
        if shape and finite and frequency_order and len(self.freqs) > 1:
            for i in range(len(self.ports)):
                for j in range(i):
                    trace = self.s[:, i, j]
                    valid = (abs(trace[:-1]) > 1e-12) & (abs(trace[1:]) > 1e-12)
                    values = -np.diff(np.unwrap(np.angle(trace))) / (2 * np.pi * np.diff(self.freqs))
                    delays.extend(values[valid].tolist())
        return {"shape": {"passed": bool(shape)}, "finite": {"passed": finite},
                "frequency_coverage": {"passed": bool(coverage and frequency_order),
                    "exact_grid": bool(coverage), "strictly_increasing_positive": frequency_order,
                    "action": None if coverage else "re-solve on the board grid"},
                "passivity": {"passed": singular is not None and singular <= self.passivity_limit,
                              "maximum_singular_value": singular, "limit": self.passivity_limit},
                "reciprocity": {"passed": reciprocity is not None and reciprocity <= 1e-9,
                                "maximum_error": reciprocity, "limit": 1e-9},
                "seams": {"passed": seam_error is None, "error": seam_error},
                "causality": {"kind": "group-delay sign screen only", "sampled_intervals": len(delays),
                              "minimum_group_delay_s": min(delays) if delays else None,
                              "negative_intervals": sum(value < -1e-15 for value in delays)},
                "field_verdict": {"evidence_class": self.evidence_class,
                                  "mesh_verdict": deepcopy(self.source.get("mesh_verdict")),
                                  "failed_checks": deepcopy(self.source.get("failed_checks", []))}}

    def validate(self, board_freqs=None):
        if not isinstance(self.id, str) or not self.id or not isinstance(self.model_kind, str) or not self.model_kind:
            raise ValueError("SBlock needs an identity and model kind")
        if self.evidence_class not in EVIDENCE or not self.engine_statement:
            raise ValueError("SBlock needs a defined evidence class and engine statement")
        if self.wave_convention != WAVE_CONVENTION:
            raise ValueError("Unsupported SBlock wave convention")
        nodes = [port.get("node") for port in self.ports]
        if len(set(nodes)) != len(nodes):
            raise ValueError("SBlock port nodes must be unique")
        report = self.checks(board_freqs)
        for key in ("shape", "finite", "frequency_coverage", "passivity", "seams"):
            if not report[key]["passed"]:
                raise ValueError(f"Block {self.id} {key} refused: {report[key]}")
        return report

    def to_json(self, *, unwrap_phase=False, include_group_delay=False):
        return {"schema": SCHEMA, "id": self.id, "model_kind": self.model_kind,
                "freqs": self.freqs.tolist(), "s": np.stack([self.s.real, self.s.imag], axis=-1).tolist(),
                "ports": deepcopy(self.ports), "reference_ohms": self.reference_ohms.tolist(),
                "wave_convention": self.wave_convention, "evidence_class": self.evidence_class,
                "engine_statement": self.engine_statement, "limitations": list(self.limitations),
                "source": deepcopy(self.source), "land_owner": list(self.land_owner),
                "metadata": deepcopy(self.metadata), "checks": self.checks(),
                "display": display_components(self.freqs, self.s, self.ports,
                    unwrap_phase=unwrap_phase, include_group_delay=include_group_delay)}

    @classmethod
    def from_json(cls, value):
        if value.get("schema") != SCHEMA:
            raise ValueError("Unsupported SBlock schema")
        encoded = np.asarray(value["s"], dtype=float)
        if encoded.ndim != 4 or encoded.shape[-1] != 2:
            raise ValueError("SBlock JSON complex values require real/imag pairs")
        return cls(value["id"], value["model_kind"], value["freqs"], encoded[..., 0] + 1j * encoded[..., 1],
                   value["ports"], value["reference_ohms"], value["evidence_class"], value["engine_statement"],
                   value.get("limitations", []), value.get("source", {}), value.get("land_owner", []),
                   value.get("metadata", {}), value.get("wave_convention", WAVE_CONVENTION))
