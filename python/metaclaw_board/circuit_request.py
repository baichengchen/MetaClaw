"""Explicit handoff to the existing Rust sampled-scattering circuit worker.

Planning is process-free. ``run_request`` is an opt-in verification helper, not
used by BoardService. Original SBlocks are never changed for the stricter
admittance engine: any uniform passivity scaling is a separately labelled copy.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import nport
from .network import assemble, reconcile
from .sblock import FIELD_MODELS, seam_records, validate_ports

SCHEMA = "metaclaw.circuit-request/1"
MAX_PORTS = 8
MAX_BLOCKS = 8
MAX_FREQUENCIES = 256
COMPARISON_TOLERANCE = 1e-9


def _intrinsic_agreement(block, impedance):
    """The core element must represent the actual supplied S, not just its label."""
    z = np.broadcast_to(np.asarray(impedance, complex), (len(block.freqs),))
    expected = np.zeros_like(block.s)
    refs = block.reference_ohms
    if len(refs) == 1:
        expected[:, 0, 0] = (z - refs[0]) / (z + refs[0])
    elif len(refs) == 2:
        denominator = z + refs[0] + refs[1]
        expected[:, 0, 0] = (z + refs[1] - refs[0]) / denominator
        expected[:, 1, 1] = (z + refs[0] - refs[1]) / denominator
        expected[:, 0, 1] = expected[:, 1, 0] = 2 * np.sqrt(refs[0] * refs[1]) / denominator
    else:
        raise ValueError(f"{block.id}: intrinsic component requires one or two ports")
    if np.max(np.abs(expected - block.s)) > COMPARISON_TOLERANCE:
        raise ValueError(f"{block.id}: intrinsic component metadata does not match supplied SBlock")


def _source(block, limitations):
    if block.model_kind in FIELD_MODELS:
        required = ("job_id", "native_run_id", "candidate_id", "scene_id", "solver",
                    "geometry_artifact", "network_artifact")
        if any(not isinstance(block.source.get(key), str) or not block.source[key].strip()
               for key in required):
            raise ValueError(f"Field block {block.id} lacks explicit circuit-engine source binding")
        revision = block.source.get("scene_revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError(f"Field block {block.id} lacks a nonnegative scene_revision")
        return {"kind": "em_simulation", **{key: block.source[key] for key in required},
                "scene_revision": revision, "limitations": limitations}
    if len(block.ports) > 2:
        raise ValueError(f"{block.id}: sampled_scattering accepts external Touchstone up to two ports; "
                         "N-port wave-domain engine is pending WB11")
    # This is a generated, in-memory Touchstone representation of the samples,
    # not a claim of a native field solve or an attached vendor measurement.
    return {"kind": "touchstone_file", "source_name": block.source.get("source_name", block.id),
            "source_format": "2.0", "port_count": len(block.ports),
            "frequency_samples": len(block.freqs),
            "wave_convention_declaration": "user-declared:power-rms:+jwt",
            "limitations": [*limitations, "In-memory Touchstone 2.0 sample representation; "
                            + ("analytic estimate, not native EM or measured vendor data"
                               if block.evidence_class == "analytic_estimate" else block.evidence_class)]}


def build_request(blocks, exposed, report_ohms=50.0, *, terminations=None, board_freqs=None,
                  interpolate_vendor=False, enforce_passivity=True,
                  unwrap_phase=False, include_group_delay=False):
    """Return ``request``, handoff-copy records and exact source/node bindings.

    Intrinsic RLC blocks carry ``source.component = {kind: R|L|C, value_si: ...}``.
    A one-port component is shunt to its declared reference; a two-port component
    is series. Ideal shorts are connected by node equivalence, not S-to-Y.
    """
    blocks, freqs, interpolation = reconcile(list(blocks), board_freqs,
                                             interpolate_vendor=interpolate_vendor)
    # An omitted shunt is an explicit open, not a new external measurement.
    # Other loads need a versioned core-element mapping in a later adapter.
    terminations = {} if terminations is None else dict(terminations)
    if any(not np.all(np.asarray(gamma, dtype=complex) == 1) for gamma in terminations.values()):
        raise ValueError("Circuit handoff currently admits only explicit open terminations; other loads need core models")
    oracle = assemble(blocks, exposed, report_ohms, terminations=terminations)
    output_nodes = [port["node"] for port in oracle.ports]
    if len(freqs) > MAX_FREQUENCIES or len(output_nodes) > MAX_PORTS:
        raise ValueError("sampled_scattering limit: at most 256 frequencies and 8 external ports")
    all_ports = [port for block in blocks for port in block.ports]
    validate_ports(all_ports)
    aliases = {}

    def find(node):
        aliases.setdefault(node, node)
        if aliases[node] != node:
            aliases[node] = find(aliases[node])
        return aliases[node]

    def join(a, b):
        aliases[find(b)] = find(a)

    for port in all_ports:
        for seam in seam_records(port):
            join(port["node"], seam["node"])
    short_ids = []
    for block in blocks:
        component = block.source.get("component", {})
        is_zero = component.get("kind") == "R" and component.get("value_si") == 0
        if block.model_kind in ("short", "ideal_short") or is_zero:
            if len(block.ports) != 2:
                raise ValueError(f"{block.id}: shunt ideal short needs the wave-domain engine")
            _intrinsic_agreement(block, 0.0)
            join(block.ports[0]["node"], block.ports[1]["node"])
            short_ids.append(block.id)
    ordered = list(dict.fromkeys(find(port["node"]) for port in all_ports))
    node_index = {node: index for index, node in enumerate(ordered)}
    if not 1 <= len(ordered) <= 64:
        raise ValueError("sampled_scattering supports 1..64 circuit nodes")
    if len({find(node) for node in output_nodes}) != len(output_nodes):
        raise ValueError("Distinct external measurements collapse onto an ideal short; use wave-domain result")
    refs = nport.references(report_ohms, len(output_nodes))
    elements, sampled, copies, limitations = [], [], [], []
    handoff_blocks = []
    for block in blocks:
        handoff_blocks.append(block)
        if block.id in short_ids:
            limitations.append(f"{block.id}: ideal short represented by exact node equivalence")
            continue
        ends = [{"positive": node_index[find(port["node"])], "negative": None} for port in block.ports]
        component = block.source.get("component")
        if component is not None and block.model_kind in ("ideal_rlc", "rlc_parasitic"):
            kind = component.get("kind")
            value = component.get("value_si")
            if (kind not in ("R", "L", "C") or isinstance(value, bool)
                    or not isinstance(value, (float, int)) or not np.isfinite(value) or value <= 0):
                raise ValueError(f"{block.id}: finite positive intrinsic R/L/C value required")
            if len(ends) not in (1, 2):
                raise ValueError(f"{block.id}: intrinsic component requires one or two ports")
            element = {"kind": {"R": "resistor", "L": "inductor", "C": "capacitor"}[kind],
                       "positive": ends[0]["positive"],
                       "negative": ends[1]["positive"] if len(ends) == 2 else None,
                       {"R": "ohms", "L": "henries", "C": "farads"}[kind]: float(value)}
            if kind == "L":
                loss = component.get("series_ohms", 0.0)
                if not np.isfinite(loss) or loss < 0:
                    raise ValueError(f"{block.id}: invalid inductor series_ohms")
                element["series_ohms"] = float(loss)
            impedance = (value if kind == "R" else 1 / (2j * np.pi * freqs * value)
                         if kind == "C" else element["series_ohms"] + 2j * np.pi * freqs * value)
            _intrinsic_agreement(block, impedance)
            if block.model_kind == "rlc_parasitic":
                raise ValueError(f"{block.id}: parasitic topology requires explicit circuit support")
            elements.append(element)
            continue
        if block.model_kind == "open":
            limitations.append(f"{block.id}: explicit ideal open omitted from circuit connections")
            continue
        matrix = block.s.copy()
        maximum = float(np.linalg.svd(matrix, compute_uv=False).max())
        local_limits = list(block.limitations)
        if enforce_passivity and maximum > 1.0:
            factor = (1.0 - 1e-12) / maximum
            matrix *= factor
            record = {"block": block.id, "method": "uniform S scaling", "factor": factor,
                      "original_maximum_singular_value": maximum,
                      "copy_maximum_singular_value": float(np.linalg.svd(matrix, compute_uv=False).max()),
                      "label": f"uses passivity-enforced copy x{factor:.12g} of block {block.id}"}
            copies.append(record)
            local_limits.append(record["label"])
            copied = deepcopy(block)
            copied.s = matrix
            copied.limitations.append(record["label"])
            handoff_blocks[-1] = copied
        source = _source(block, local_limits)
        sampled.append({"id": block.id, "source": source,
                        "port_names": [port["node"] for port in block.ports], "terminals": ends,
                        "reference_ohms": block.reference_ohms.tolist(),
                        "wave_convention": block.wave_convention,
                        "samples": [{"frequency_hz": float(freq),
                                     "s": [{"re": float(z.real), "im": float(z.imag)}
                                           for z in values.reshape(-1)]}
                                    for freq, values in zip(freqs, matrix)]})
    if not 1 <= len(sampled) <= MAX_BLOCKS:
        raise ValueError("sampled_scattering requires 1..8 sampled blocks; use wave-domain result")
    if any(len(block["port_names"]) > MAX_PORTS for block in sampled):
        raise ValueError("sampled_scattering accepts at most 8 ports per sampled block")
    dimension = len(ordered) + sum(element["kind"] == "inductor" for element in elements)
    request = {"schema": SCHEMA, "network": {"node_count": len(ordered), "elements": elements},
               "state_scales": [1.0] * dimension, "equation_scales": [0.001] * dimension,
               "em": None,
               "analysis": {"kind": "sampled_scattering",
                            "ports": [{"id": node, "positive": node_index[find(node)], "negative": None,
                                       "reference_ohms": float(ref)} for node, ref in zip(output_nodes, refs)],
                            "frequencies_hz": freqs.tolist(), "sampled_networks": sampled}}
    if len(json.dumps(request, allow_nan=False).encode("utf-8")) > 4 * 1024 * 1024:
        raise ValueError("Circuit worker request exceeds 4 MiB")
    handoff_oracle = assemble(handoff_blocks, exposed, report_ohms, terminations=terminations)
    return {"request": request, "handoff_copies": copies, "interpolation": interpolation,
            "node_bindings": {node: node_index[find(node)] for node in aliases},
            "limitations": limitations, "oracle": oracle.to_json(
                unwrap_phase=unwrap_phase, include_group_delay=include_group_delay),
            "handoff_oracle": handoff_oracle.to_json(
                unwrap_phase=unwrap_phase, include_group_delay=include_group_delay),
            "comparison_tolerance": COMPARISON_TOLERANCE,
            "engine": "metaclaw-circuit sampled_scattering; frequency-only S-to-Y composition"}


def find_circuit_worker():
    """Locate existing workers only; never build or install a binary."""
    root = Path(__file__).resolve().parents[2]
    candidates = [root / "tmp/rust-target/release/metaclaw-circuit.exe"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        base = Path(local) / "MetaClaw"
        candidates.extend([base / "metaclaw-suite/bin/metaclaw-circuit.exe",
                           base / "Suite/bin/metaclaw-circuit.exe"])
    return next((path for path in candidates if path.is_file()), None)


def run_request(request, *, binary=None, scratch=None, timeout=60):
    """Run one bounded source-local verification and clean its temporary files."""
    executable = Path(binary) if binary is not None else find_circuit_worker()
    if executable is None or not executable.is_file():
        raise FileNotFoundError("No existing metaclaw-circuit worker in tmp/rust-target/release or installed runtime")
    capabilities = subprocess.run([str(executable), "--capabilities"], capture_output=True,
                                  text=True, timeout=min(timeout, 15), check=False)
    if capabilities.returncode or "sampled_scattering" not in json.loads(capabilities.stdout).get("analysis_kinds", []):
        raise ValueError("Existing circuit worker does not admit sampled_scattering")
    with TemporaryDirectory(prefix="board-circuit-", dir=scratch) as temporary:
        folder = Path(temporary)
        path = folder / "request.json"
        path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        output = folder / "output"
        execution = subprocess.run([str(executable), str(path), str(output)], capture_output=True,
                                   text=True, timeout=timeout, check=False)
        leaf = output / ("failure.json" if execution.returncode else "result.json")
        if not leaf.is_file():
            raise RuntimeError("Circuit worker returned no result: " + execution.stderr.strip()[:1000])
        return {"accepted": execution.returncode == 0, "returncode": execution.returncode,
                "binary": str(executable), "result": json.loads(leaf.read_text(encoding="utf-8"))}


def result_matrix(result):
    """Read output-port-major scattering samples from an accepted worker result."""
    rows = result["result"]["scattering"]["responses"]
    return np.asarray([[[complex(z["re"], z["im"]) for z in row] for row in sample["s"]]
                       for sample in rows]), np.asarray([sample["frequency_hz"] for sample in rows])
