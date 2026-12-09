"""HARP-044 observed-line-mode wave-domain hybrid assembly.

These algebraic operations do not establish native convergence or physical
qualification. External ports use real-reference RMS power waves and exp(+j omega t).
Cut ports use V+ / sqrt(Zc), V- / sqrt(Zc), where Zc may be complex.
"""
from __future__ import annotations

import math
import numpy as np


WAVE_CONVENTION = "power-rms:+jwt"
LINE_MODE_WAVE_CONVENTION = "mixed-voltage-rms:+jwt"


def _frequencies(value):
    try:
        freqs = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Frequencies must be finite positive increasing numbers.") from exc
    if (freqs.ndim != 1 or not len(freqs) or not np.isfinite(freqs).all()
            or np.any(freqs <= 0) or np.any(np.diff(freqs) <= 0)):
        raise ValueError("Frequencies must be finite positive increasing numbers.")
    return freqs


def _matrix(value, *, two=False):
    try:
        result = np.asarray(value, dtype=complex)
    except (TypeError, ValueError) as exc:
        raise ValueError("Scattering matrices must contain finite complex numbers.") from exc
    if (result.ndim < 2 or result.shape[-2] != result.shape[-1]
            or not result.shape[-1] or not np.isfinite(result).all()
            or (two and result.shape[-2:] != (2, 2))):
        raise ValueError("Finite square two-port matrices are required." if two
                         else "Finite square matrices are required.")
    return result


def dataset_s(dataset):
    """Read an unaltered worker dataset (or its result wrapper), with units checked."""
    if not isinstance(dataset, dict):
        raise ValueError("A worker dataset object is required.")
    dataset = dataset.get("dataset", dataset)
    if (not isinstance(dataset, dict)
            or dataset.get("wave_convention") not in (WAVE_CONVENTION, LINE_MODE_WAVE_CONVENTION)):
        raise ValueError("The dataset must declare real power or explicit mixed voltage waves.")
    try:
        freqs = _frequencies(dataset["frequencies_hz"])
        raw = dataset["s"]
        matrix = np.asarray([[[complex(v["re"], v["im"]) for v in row]
                              for row in sample] for sample in raw], dtype=complex)
        matrix = _matrix(matrix)
        reference = np.asarray(dataset["reference_ohms"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("The worker dataset has malformed samples or reference impedances.") from exc
    if matrix.ndim != 3 or matrix.shape[0] != len(freqs):
        raise ValueError("The dataset needs one square scattering matrix per frequency.")
    if (reference.shape != (matrix.shape[1],) or not np.isfinite(reference).all()
            or np.any(reference <= 0)):
        raise ValueError("Every nominal dataset reference must be finite and positive.")
    bases = dataset.get("port_basis")
    mixed = dataset["wave_convention"] == LINE_MODE_WAVE_CONVENTION
    if bases is not None or mixed:
        if not isinstance(bases, list) or len(bases) != matrix.shape[1]:
            raise ValueError("An explicit port basis is required for every mixed dataset port.")
        mode_count = 0
        for index, row in enumerate(bases):
            if not isinstance(row, dict):
                raise ValueError("Every explicit port basis must be an object.")
            if row.get("kind") == "line_mode":
                _mode_basis(dataset, index, len(freqs))
                mode_count += 1
            elif row.get("kind") == "lumped":
                if row.get("reference_ohms") != reference[index]:
                    raise ValueError("Every lumped basis must match its real reference impedance.")
            else:
                raise ValueError("A port basis must be lumped or line_mode.")
        if mixed != bool(mode_count):
            raise ValueError("The mixed voltage-wave marker requires at least one line-mode basis and is mandatory for it.")
    return freqs, matrix


def _reference(z0):
    if not np.isscalar(z0) or not math.isfinite(float(z0)) or z0 <= 0:
        raise ValueError("The reference resistance must be finite and positive.")
    return float(z0)


def s_to_abcd(S, z0=50):
    """Convert equal-real-reference two-ports, with current into port two negated."""
    z0, S = _reference(z0), _matrix(S, two=True)
    a, b, c, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    if np.any(c == 0):
        raise ValueError("A zero forward transmission has no finite ABCD representation.")
    M = np.empty(S.shape, dtype=complex)
    M[..., 0, 0] = ((1 + a) * (1 - d) + b * c) / (2 * c)
    M[..., 0, 1] = z0 * ((1 + a) * (1 + d) - b * c) / (2 * c)
    M[..., 1, 0] = ((1 - a) * (1 - d) - b * c) / (2 * z0 * c)
    M[..., 1, 1] = ((1 - a) * (1 + d) + b * c) / (2 * c)
    return _matrix(M, two=True)


def abcd_to_s(M, z0=50):
    """Convert a finite two-port ABCD matrix into equal-reference power waves."""
    z0, M = _reference(z0), _matrix(M, two=True)
    a, b, c, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1]
    denominator = a + b / z0 + c * z0 + d
    if np.any(denominator == 0):
        raise ValueError("The ABCD matrix has a singular scattering conversion.")
    S = np.empty(M.shape, dtype=complex)
    S[..., 0, 0] = (a + b / z0 - c * z0 - d) / denominator
    S[..., 1, 0] = 2 / denominator
    S[..., 0, 1] = 2 * (a * d - b * c) / denominator
    S[..., 1, 1] = (-a + b / z0 - c * z0 + d) / denominator
    return _matrix(S, two=True)


def line_abcd(gamma, zc, length_m):
    """Uniform transmission line, gamma in inverse metres and length in metres."""
    if not np.isscalar(length_m) or not math.isfinite(float(length_m)) or length_m < 0:
        raise ValueError("Line length must be a finite nonnegative number of metres.")
    gamma, zc = np.broadcast_arrays(np.asarray(gamma, complex), np.asarray(zc, complex))
    if not np.isfinite(gamma).all() or not np.isfinite(zc).all() or np.any(zc == 0):
        raise ValueError("Line propagation and impedance must be finite and impedance nonzero.")
    cs, sn = np.cosh(gamma * length_m), np.sinh(gamma * length_m)
    M = np.empty((*gamma.shape, 2, 2), complex)
    M[..., 0, 0] = M[..., 1, 1] = cs
    M[..., 0, 1], M[..., 1, 0] = zc * sn, sn / zc
    return _matrix(M, two=True)


class ConnectedS(np.ndarray):
    """Scattering ndarray retaining wave-system conditioning without global state."""

    def __array_finalize__(self, source):
        self.condition_numbers = getattr(source, "condition_numbers", None)
        self.maximum_condition = getattr(source, "maximum_condition", None)


def connect(blocks, joins, external):
    """Join disjoint port pairs, exposing exactly the requested ordered ports.

    Returns a complex ndarray with ``condition_numbers`` and
    ``maximum_condition`` attributes. No passivity test is applied.
    """
    if not blocks:
        raise ValueError("At least one scattering block is required.")
    table, matrices, total, count = {}, [], 0, None
    for name, matrix in blocks:
        matrix = _matrix(matrix)
        if not isinstance(name, str) or not name or name in table or matrix.ndim != 3:
            raise ValueError("Scattering blocks need distinct names and frequency-indexed matrices.")
        if count is None:
            count = matrix.shape[0]
        if not count or matrix.shape[0] != count:
            raise ValueError("All scattering blocks must use the same frequency count.")
        table[name] = (total, matrix.shape[1])
        matrices.append(matrix)
        total += matrix.shape[1]

    def index(port):
        if not isinstance(port, (tuple, list)) or len(port) != 2 or port[0] not in table:
            raise ValueError("A connection names an unknown block port.")
        offset, n = table[port[0]]
        if isinstance(port[1], bool) or not isinstance(port[1], (int, np.integer)) or not 0 <= port[1] < n:
            raise ValueError("A connection port index is out of range.")
        return offset + port[1]

    ee = [index(port) for port in external]
    if not ee or len(ee) != len(set(ee)):
        raise ValueError("External ports must be nonempty and distinct.")
    pairs, used = [], set(ee)
    for pair in joins:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Each join must connect two ports.")
        a, b = (index(port) for port in pair)
        if a == b or a in used or b in used:
            raise ValueError("Each port may be exposed or connected exactly once.")
        pairs.append((a, b))
        used.update((a, b))
    if used != set(range(total)):
        raise ValueError("Every block port must be connected or explicitly exposed.")
    all_s = np.zeros((count, total, total), dtype=complex)
    offset = 0
    for matrix in matrices:
        n = matrix.shape[1]
        all_s[:, offset:offset + n, offset:offset + n] = matrix
        offset += n
    ii = sorted(set(range(total)) - set(ee))
    result = all_s[:, ee][:, :, ee].copy()
    conditions = np.ones(count)
    if ii:
        lookup = {value: position for position, value in enumerate(ii)}
        P = np.zeros((len(ii), len(ii)))
        for a, b in pairs:
            P[lookup[a], lookup[b]] = P[lookup[b], lookup[a]] = 1
        system = P - all_s[:, ii][:, :, ii]
        conditions = np.linalg.cond(system)
        if not np.isfinite(conditions).all() or np.any(conditions > 1e8):
            raise ValueError("The internal wave connection is ill-conditioned (limit 1e8).")
        try:
            result += all_s[:, ee][:, :, ii] @ np.linalg.solve(system, all_s[:, ii][:, :, ee])
        except np.linalg.LinAlgError as exc:
            raise ValueError("The internal wave connection is singular.") from exc
    result = _matrix(result).view(ConnectedS)
    result.condition_numbers, result.maximum_condition = conditions, float(conditions.max())
    return result


def _sample_pair(value):
    if isinstance(value, dict):
        return dataset_s(value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        f, s = _frequencies(value[0]), _matrix(value[1])
        if s.ndim == 3 and len(f) == len(s):
            return f, s
    raise ValueError("A comparison needs a dataset or a frequency and scattering pair.")


def compare(S_a, S_b):
    """Maximum complex sample difference on identical explicit frequency grids."""
    fa, a = _sample_pair(S_a)
    fb, b = _sample_pair(S_b)
    if not np.array_equal(fa, fb) or a.shape != b.shape:
        raise ValueError("Comparison requires identical frequencies and port shapes without interpolation.")
    return float(np.abs(a - b).max())


def _complex_samples(value, count, label):
    try:
        values = np.asarray([complex(v["re"], v["im"]) for v in value], complex)
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError(f"The {label} samples are malformed.") from exc
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"The {label} samples must match the finite frequency grid.")
    return values


def _mode_basis(dataset, index, count):
    dataset = dataset.get("dataset", dataset)
    basis = dataset.get("port_basis")
    if not isinstance(basis, list) or not 0 <= index < len(basis):
        raise ValueError("Every cut requires an explicit line-mode port basis.")
    row = basis[index]
    if not isinstance(row, dict) or row.get("kind") != "line_mode":
        raise ValueError("Every cut requires an explicit line-mode port basis.")
    gamma = _complex_samples(row.get("gamma_per_m"), count, "propagation constant")
    zc = _complex_samples(row.get("zc_ohm"), count, "characteristic impedance")
    # The native extractor owns residual/conditioning and attenuation-length
    # admission. Small measured negative attenuation must reach the join
    # unchanged; applying a second sign gate here discards admitted observations.
    if np.any(gamma.imag < 0) or np.any(zc.real <= 0):
        raise ValueError("Line modes require nonnegative phase with positive-real impedance.")
    try:
        position = np.asarray(row.get("plane_position_mm"), float)
    except (TypeError, ValueError) as exc:
        raise ValueError("A line-mode reference plane requires three finite coordinates.") from exc
    if position.shape != (3,) or not np.isfinite(position).all() or not isinstance(row.get("mesh_levels"), list):
        raise ValueError("A line-mode reference plane requires three finite coordinates and mesh-level records.")
    for key in ("gamma_residual", "impedance_residual"):
        residual = np.asarray(row.get(key), float)
        if residual.shape != (count,) or not np.isfinite(residual).all() or np.any(residual < 0):
            raise ValueError("Line-mode residuals must match the finite frequency grid.")
    return gamma, zc


def rebase_s(scattering, old_impedances, new_impedances):
    """Exact voltage-wave basis change, also admitting complex line impedances.

    This is algebraic renormalization, not Kurokawa conjugate power waves.
    Both bases use V=sqrt(Z)(a+b), I=(a-b)/sqrt(Z).
    """
    scattering = _matrix(scattering)
    if scattering.ndim != 3:
        raise ValueError("A basis change requires frequency-indexed scattering matrices.")
    shape = scattering.shape[:2]
    try:
        old = np.broadcast_to(np.asarray(old_impedances, complex), shape)
        new = np.broadcast_to(np.asarray(new_impedances, complex), shape)
    except ValueError as exc:
        raise ValueError("Basis impedances must match frequency and port dimensions.") from exc
    if (not np.isfinite(old).all() or not np.isfinite(new).all()
            or np.any(old.real <= 0) or np.any(new.real <= 0)):
        raise ValueError("Basis impedances must have finite positive real parts.")
    ratio = np.sqrt(old) / np.sqrt(new)
    q, r = (ratio + 1 / ratio) / 2, (ratio - 1 / ratio) / 2
    ident = np.eye(shape[1])[None, :, :]
    denominator = q[:, :, None] * ident + r[:, :, None] * scattering
    numerator = r[:, :, None] * ident + q[:, :, None] * scattering
    condition = np.linalg.cond(denominator)
    if not np.isfinite(condition).all() or np.any(condition > 1e8):
        raise ValueError("The wave-basis conversion is ill-conditioned.")
    return _matrix(np.linalg.solve(denominator.transpose(0, 2, 1),
                                   numerator.transpose(0, 2, 1)).transpose(0, 2, 1))


def mode_run(gamma, z_left, z_right, length_m):
    """Propagate half the run in each end basis, converting exactly at midpoint."""
    gamma, z_left, z_right = np.broadcast_arrays(np.asarray(gamma, complex),
                                                 np.asarray(z_left, complex),
                                                 np.asarray(z_right, complex))
    if (gamma.ndim != 1 or not np.isfinite(gamma).all()
            or not np.isfinite(z_left).all() or not np.isfinite(z_right).all()
            or np.any(z_left.real <= 0) or np.any(z_right.real <= 0)
            or not math.isfinite(length_m) or length_m < 0):
        raise ValueError("A mode run needs finite propagation, positive-real impedances and nonnegative length.")
    p = np.exp(-gamma * length_m)
    r = (z_right - z_left) / (z_left + z_right)
    t = 2 * np.sqrt(z_left) * np.sqrt(z_right) / (z_left + z_right)
    scattering = np.zeros((len(gamma), 2, 2), complex)
    scattering[:, 0, 0], scattering[:, 1, 1] = p * r, -p * r
    scattering[:, 0, 1] = scattering[:, 1, 0] = p * t
    return _matrix(scattering)


def assemble(plan, box_results):
    """Connect mixed-basis boxes through measured modes; no launch fit is used."""
    if not isinstance(plan, dict) or plan.get("schema") != "metaclaw.board-hybrid-plan/2":
        raise ValueError("An attempt-2 hybrid plan is required.")
    if not isinstance(box_results, dict):
        raise ValueError("Box results must be keyed by their plan identities.")
    blocks, external_map, external_z, cuts, joins = [], {}, {}, {}, []
    freqs = None
    for box in plan.get("boxes", []):
        if box["id"] not in box_results:
            raise ValueError(f"The result for box {box['id']} is missing.")
        data = box_results[box["id"]]
        current, scattering = dataset_s(data)
        data = data.get("dataset", data)
        if freqs is None:
            freqs = current
        if not np.array_equal(freqs, current):
            raise ValueError("Box results must share identical frequencies without interpolation.")
        mappings = box.get("ports", [])
        if scattering.shape[1] != len(mappings):
            raise ValueError("Box scattering port count differs from its plan mappings.")
        blocks.append((box["id"], scattering))
        seen = set()
        for port in mappings:
            try:
                port_index = int(port["port"][1:]) - 1
                if port["port"] != f"P{port_index + 1}" or not 0 <= port_index < len(mappings) or port_index in seen:
                    raise ValueError()
                seen.add(port_index)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Box port mappings must use distinct numbered P ports.") from exc
            endpoint = (box["id"], port_index)
            if "external" in port:
                if port["external"] in external_map:
                    raise ValueError("An external port is mapped more than once.")
                basis = data.get("port_basis")
                if basis is not None and (not isinstance(basis, list) or len(basis) != len(mappings)
                                          or not isinstance(basis[port_index], dict)
                                          or basis[port_index].get("kind") != "lumped"
                                          or basis[port_index].get("reference_ohms") != data["reference_ohms"][port_index]):
                    raise ValueError("External hybrid ports must retain their real lumped basis.")
                external_map[port["external"]] = endpoint
                external_z[port["external"]] = data["reference_ohms"][port_index]
            elif "cut" in port:
                if port["cut"] in cuts:
                    raise ValueError("A cut port is mapped more than once.")
                gamma, zc = _mode_basis(data, port_index, len(freqs))
                cuts[port["cut"]] = (endpoint, gamma, zc)
            else:
                raise ValueError("Each box port must map to an external port or a cut.")
    if freqs is None:
        raise ValueError("A hybrid plan must contain at least one box.")
    run_diagnostics = []
    for run in plan.get("runs", []):
        if (len(run["cuts"]) != 2 or run["cuts"][0] == run["cuts"][1]
                or any(cut not in cuts for cut in run["cuts"])):
            raise ValueError("Every run needs two distinct available mode cuts.")
        left, right = (cuts.pop(cut) for cut in run["cuts"])
        length = float(run["length_mm"]) * 1e-3
        gamma = (left[1] + right[1]) / 2
        mismatch = np.abs(left[1] - right[1]) * length
        blocks.append((run["id"], mode_run(gamma, left[2], right[2], length)))
        joins.extend(((left[0], (run["id"], 0)), (right[0], (run["id"], 1))))
        run_diagnostics.append({"id": run["id"], "gamma_delta_length_per_frequency": mismatch.tolist(),
                                "max_gamma_delta_length": float(mismatch.max()),
                                "basis_change_position": "run_midpoint"})
    if cuts or set(external_map) != set(plan.get("external_ports", [])):
        raise ValueError("Hybrid cuts or external mappings do not match the plan.")
    scattering = connect(blocks, joins, [external_map[name] for name in plan["external_ports"]])
    singular_values = np.linalg.svd(scattering, compute_uv=False)[:, 0]
    reciprocity = np.abs(scattering - scattering.transpose(0, 2, 1)).max(axis=(1, 2))
    g5 = max((r["max_gamma_delta_length"] for r in run_diagnostics), default=0.)
    diagnostics = {"runs": run_diagnostics, "G5": {"maximum": g5, "limit": .02, "passed": g5 <= .02},
                   "condition_numbers": scattering.condition_numbers.tolist(),
                   "maximum_condition": scattering.maximum_condition,
                   "passivity": {"max_singular_value": float(singular_values.max()),
                                 "per_frequency": singular_values.tolist()},
                   "reciprocity": {"max_complex_delta": float(reciprocity.max()),
                                   "per_frequency": reciprocity.tolist()}}
    references = [external_z[name] for name in plan["external_ports"]]
    return {"schema": "metaclaw.board-hybrid-result/2", "frequencies_hz": freqs.tolist(),
            "reference_ohms": references, "wave_convention": WAVE_CONVENTION,
            "port_basis": [{"kind": "lumped", "reference_ohms": z} for z in references],
            "s": [[[{"re": float(v.real), "im": float(v.imag)} for v in row]
                   for row in sample] for sample in scattering], "diagnostics": diagnostics}
