"""Independent Python reference composition entirely in incident/reflected waves.

Every junction enforces equal voltage and Kirchhoff current. No block is
converted to admittance, so ideal zero-ohm series connections remain legal.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import numpy as np

from . import nport
from .sblock import SBlock, EVIDENCE, MAXIMUM_CONDITION, seam_records, validate_ports


def reconcile(blocks, board_freqs=None, *, interpolate_vendor=False):
    """Copy on exact grids; resample vendor data only by explicit caller action."""
    if not blocks:
        raise ValueError("At least one SBlock is required")
    target = np.asarray(blocks[0].freqs if board_freqs is None else board_freqs, dtype=float)
    nport.samples(target, np.zeros((len(target), 1, 1)))
    prepared, records = [], []
    for block in blocks:
        block.validate()
        if np.array_equal(block.freqs, target):
            prepared.append(block)
            if block.metadata.get("interpolation"):
                records.append(deepcopy(block.metadata["interpolation"]))
            continue
        if not interpolate_vendor or block.evidence_class != "vendor_data":
            raise ValueError(f"Block {block.id}: re-solve on the board grid; no implicit interpolation")
        if target[0] < block.freqs[0] or target[-1] > block.freqs[-1]:
            raise ValueError(f"Block {block.id}: vendor extrapolation is refused")
        flat = block.s.reshape(len(block.freqs), -1)
        values = np.stack([np.interp(target, block.freqs, v.real) +
                           1j * np.interp(target, block.freqs, v.imag) for v in flat.T], axis=1)
        record = {"block": block.id, "action": "explicit user resample", "method": "linear complex Cartesian",
                  "original_frequencies": block.freqs.tolist(), "target_frequencies": target.tolist(),
                  "label": "interpolated vendor data"}
        prepared.append(SBlock(block.id, block.model_kind, target, values.reshape(len(target), *block.s.shape[1:]),
                               block.ports, block.reference_ohms, block.evidence_class, block.engine_statement,
                               [*block.limitations, "interpolated vendor data"], block.source, block.land_owner,
                               {**block.metadata, "interpolation": record}))
        records.append(record)
    return prepared, target, records


def assemble(blocks, exposed=None, report_ohms=50.0, terminations=None, board_freqs=None,
             *, interpolate_vendor=False):
    """Connect identical seam nodes and expose or terminate the remaining ports.

    ``terminations`` maps a seam node to a scalar or per-frequency reflection
    coefficient at that node's reconciled reference. Explicitly requested
    ports are ordered first; other dangling ports are always exposed. Shared
    junctions can also be exposed, which adds an ideal measurement branch.
    """
    blocks, freqs, interpolation = reconcile(list(blocks), board_freqs,
                                             interpolate_vendor=interpolate_vendor)
    if len({block.id for block in blocks}) != len(blocks):
        raise ValueError("SBlock identities must be unique")
    ports = [port for block in blocks for port in block.ports]
    seam_map = validate_ports(ports)
    aliases = {}

    def find(node):
        aliases.setdefault(node, node)
        if aliases[node] != node:
            aliases[node] = find(aliases[node])
        return aliases[node]

    def join(a, b):
        aliases[find(b)] = find(a)

    for port in ports:
        for seam in seam_records(port):
            join(port["node"], seam["node"])
    groups = defaultdict(list)
    for index, port in enumerate(ports):
        groups[find(port["node"])].append(index)
    # Alias merges must not silently join different return conductors either.
    for node, indexes in groups.items():
        named = {ports[i]["reference_conductor"] for i in indexes}
        if len(named) != 1:
            raise ValueError(f"Seam {node} reference mismatch: " + " versus ".join(sorted(named)))
    terminations = {} if terminations is None else dict(terminations)
    for node in [*(exposed or []), *terminations]:
        if node not in aliases:
            raise ValueError(f"Unknown network seam: {node}")
    loads = {}
    for node, gamma in terminations.items():
        root = find(node)
        if root in loads:
            raise ValueError("Duplicate termination at merged seam " + node)
        values = np.asarray(gamma, dtype=complex)
        if values.ndim == 0:
            values = np.full(len(freqs), values)
        if values.shape != (len(freqs),) or not np.isfinite(values).all() or np.any(abs(values) > 1 + 1e-9):
            raise ValueError("A termination requires finite passive reflection samples")
        loads[root] = values
    output_nodes = list(exposed or [])
    output_roots = [find(node) for node in output_nodes]
    if len(output_roots) != len(set(output_roots)):
        raise ValueError("Duplicate exposed port at a merged seam")
    if set(output_roots) & set(loads):
        raise ValueError("A seam cannot be both exposed and terminated")
    for node, indexes in groups.items():
        if len(indexes) == 1 and node not in loads and node not in output_roots:
            output_nodes.append(node)
            output_roots.append(node)
    if not output_nodes:
        raise ValueError("The assembled network has no external measurement ports")
    output_z = nport.references(report_ohms, len(output_nodes))
    total, count = len(ports), len(freqs)
    # Include several solve workspaces, preventing accidental unbounded allocation.
    if count * total * total * 16 * 6 > 256 * 1024 * 1024:
        raise ValueError("Network wave workspaces exceed the 256 MiB bound")
    old_z = np.concatenate([block.reference_ohms for block in blocks])
    new_z = old_z.copy()
    for node, indexes in groups.items():
        reference = output_z[output_roots.index(node)] if node in output_roots else old_z[indexes[0]]
        new_z[indexes] = reference
    scattering = np.zeros((count, total, total), complex)
    offset, reference_changes = 0, []
    for block in blocks:
        end = offset + len(block.ports)
        scattering[:, offset:end, offset:end] = nport.renormalize(block.s, block.reference_ohms, new_z[offset:end])
        if not np.array_equal(block.reference_ohms, new_z[offset:end]):
            ratio = np.sqrt(new_z[offset:end] / block.reference_ohms)
            a = np.diag((ratio + 1 / ratio) / 2)
            b = np.diag((ratio - 1 / ratio) / 2)
            reference_changes.append({"block": block.id, "original_ohms": block.reference_ohms.tolist(),
                                      "assembly_ohms": new_z[offset:end].tolist(), "method": "power-wave basis change",
                                      "condition_numbers": np.linalg.cond(a - block.s @ b).tolist(),
                                      "condition_limit": MAXIMUM_CONDITION})
        offset = end
    p = np.zeros((count, total, total), complex)
    q = np.zeros((count, total, len(output_nodes)), complex)
    t = np.zeros((count, len(output_nodes), len(output_nodes)), complex)
    for node, indexes in groups.items():
        k = len(indexes)
        if node in output_roots:
            j = output_roots.index(node)
            junction = np.full((k + 1, k + 1), 2 / (k + 1)) - np.eye(k + 1)
            p[:, np.ix_(indexes, indexes)[0], np.ix_(indexes, indexes)[1]] = junction[:k, :k]
            q[:, indexes, j] = junction[:k, k]
            t[:, j, j] = junction[k, k]
        elif node in loads:
            junction = np.full((k + 1, k + 1), 2 / (k + 1)) - np.eye(k + 1)
            gamma = loads[node]
            denominator = 1 - junction[k, k] * gamma
            if np.any(abs(denominator) < 1 / MAXIMUM_CONDITION):
                raise ValueError("Termination junction exceeds condition limit")
            connected = (junction[:k, :k][None] + (gamma / denominator)[:, None, None] *
                         np.outer(junction[:k, k], junction[k, :k])[None])
            p[:, np.ix_(indexes, indexes)[0], np.ix_(indexes, indexes)[1]] = connected
        else:
            junction = np.full((k, k), 2 / k) - np.eye(k)
            p[:, np.ix_(indexes, indexes)[0], np.ix_(indexes, indexes)[1]] = junction
    denominator = np.eye(total) - scattering @ p
    conditions = np.linalg.cond(denominator)
    if not np.isfinite(conditions).all() or np.any(conditions > MAXIMUM_CONDITION):
        raise ValueError(f"Wave assembly exceeds condition limit {MAXIMUM_CONDITION:g}; maximum {conditions.max():g}")
    reflected = np.linalg.solve(denominator, scattering @ q)
    result = t + q.transpose(0, 2, 1) @ reflected
    if not np.isfinite(result).all():
        raise ValueError("Wave assembly returned nonfinite values")
    result_ports = []
    for j, (node, root) in enumerate(zip(output_nodes, output_roots)):
        source = deepcopy(seam_map.get(node, ports[groups[root][0]]))
        source["node"] = node
        source["reference_ohms"] = float(output_z[j])
        source.pop("seams", None)
        source.pop("nodes", None)
        result_ports.append(source)
    limitations = list(dict.fromkeys(limitation for block in blocks for limitation in block.limitations))
    limitations += ["Independent Python reference result; not the Rust circuit-engine result",
                    "Coupling between blocks and return-current transfer are not modelled",
                    "Not physically qualified"]
    evidence = max((b.evidence_class for b in blocks), key=EVIDENCE.index)
    metadata = {"assembly": {"condition_numbers": conditions.tolist(), "maximum_condition": float(conditions.max()),
                "condition_limit": MAXIMUM_CONDITION, "interpolation": interpolation,
                "reference_reconciliation": reference_changes, "included_blocks": [b.id for b in blocks],
                "block_checks": {b.id: b.checks(freqs) for b in blocks},
                "terminations": list(terminations),
                "termination_details": {node: {"reference_ohms": float(new_z[groups[find(node)][0]]),
                    "reflection": [[float(v.real), float(v.imag)] for v in loads[find(node)]]}
                    for node in terminations}, "exposed": output_nodes}}
    return SBlock("assembled-network", "network_assembly", freqs, result, result_ports, output_z, evidence,
                  "Independent Python reference wave-domain assembler", limitations,
                  {"blocks": [b.id for b in blocks]}, sorted({o for b in blocks for o in b.land_owner}), metadata)
