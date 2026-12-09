"""Coherent analytical straight-segment wall penetration (indoor baseline).

Declared model ``analytical_wall_penetration_v1``: the transmitter-to-receiver
segment is one straight ray. Free space contributes the unit-excitation channel
``lambda/(4*pi*r) * exp(-j*k*r)`` with the native vertical-polarization
projection ``1-(dz/r)**2`` (``exp(+j*omega*t)`` phasors, the same normalization
as the WiTwin Channel LOS legs admitted by ``metaclaw_solvers.witwin_ris``).
Every wall solid crossed by the segment is a homogeneous lossy dielectric slab
of its authored thickness. Its insertion transmission at the actual incidence
angle follows the Airy multiple-reflection sum for the transverse field with a
Jones (TE/TM) decomposition against each slab, so the vertical native
polarization is exactly TE for horizontal segments through vertical walls and
correctly mixed otherwise. Slabs multiply the free-space channel in ray order.

Outside the model: a segment that crosses a non-wall solid (furniture, floor,
ceiling), enters or leaves a wall solid through an end face, or starts/ends
inside a solid returns no channel (``None`` power, zero coefficient) with the
reason recorded. Nothing here is native ray tracing, a measured material or a
validated device; the frequency-dependent ITU material constants are declared
inputs with an explicit validity interval.
"""
from __future__ import annotations

import cmath
import math

SCHEMA = "metaclaw.wall-penetration/1"
MODEL = "analytical_wall_penetration_v1"
SPEED_OF_LIGHT_M_S = 299792458.0
VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
EPSILON_M = 1e-6

# Sionna 0.19.2 / ITU-R P.2040 constants: (eps_r, a, b, minimum GHz); sigma=a*f_GHz**b.
ITU_MATERIALS = {
    "itu_concrete": (5.24, .0462, .7822, 1.),
    "itu_plasterboard": (2.73, .0085, .9395, 1.),
    "itu_wood": (1.99, .0047, 1.0718, .001),
}
ITU_MAXIMUM_GHZ = 100.


def material_values(source, name):
    """Explicit scene material or ITU constants at the scene frequency; no extrapolation."""
    explicit = source.get("materials", {}).get(name)
    if explicit is not None:
        eps = explicit["relativePermittivity"]
        sigma = explicit["conductivitySPerM"]
        if explicit.get("frequencyHz", source["frequencyHz"]) != source["frequencyHz"]:
            raise ValueError("Explicit material frequency mismatch: " + name)
    else:
        if name not in ITU_MATERIALS:
            raise ValueError("Unsupported RF material: " + name)
        eps, a, b, minimum = ITU_MATERIALS[name]
        frequency = source["frequencyHz"] / 1e9
        if not minimum <= frequency <= ITU_MAXIMUM_GHZ:
            raise ValueError("RF material frequency outside declared ITU interval: " + name)
        sigma = a * frequency ** b
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (eps, sigma)) or eps <= 0 or sigma < 0:
        raise ValueError("Invalid RF material: " + name)
    return {"relativePermittivity": eps, "conductivitySPerM": sigma}


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + " must be finite")
    return float(value)


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(name + " must contain three coordinates")
    return [_number(v, name) for v in value]


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    return [v / n for v in a]


def free_space_channel(frequency_hz, tx, rx):
    """Unit-excitation free-space channel with the native vertical projection.

    Returns (complex channel, distance, vertical direction cosine).
    """
    frequency = _number(frequency_hz, "frequencyHz")
    if frequency <= 0:
        raise ValueError("frequencyHz must be positive")
    a, b = _vector(tx, "transmitter"), _vector(rx, "receiver")
    r = math.dist(a, b)
    if r <= 2 * EPSILON_M:
        raise ValueError("Free-space channel requires distinct endpoints")
    wavelength = SPEED_OF_LIGHT_M_S / frequency
    k = 2 * math.pi / wavelength
    vertical = (b[2] - a[2]) / r
    projection = 1 - vertical * vertical
    return wavelength / (4 * math.pi * r) * cmath.exp(-1j * k * r) * projection, r, vertical


def slab_transmission(frequency_hz, thickness_m, relative_permittivity, conductivity_s_per_m, incidence_rad, polarization="TE"):
    """Insertion transmission coefficient of one homogeneous slab in free space.

    Transverse-field Airy result ``1/(cos(phi)+j/2*(Z1/Z2+Z2/Z1)*sin(phi))`` with
    ``phi=kz2*d`` and transverse wave impedances, multiplied by ``exp(+j*kz1*d)``
    so that the coefficient is relative to free space over the same thickness.
    ``polarization`` is ``TE`` (E-field perpendicular to the plane of incidence)
    or ``TM``.
    """
    frequency = _number(frequency_hz, "frequencyHz")
    thickness = _number(thickness_m, "thicknessM")
    eps_r = _number(relative_permittivity, "relativePermittivity")
    sigma = _number(conductivity_s_per_m, "conductivitySPerM")
    theta = _number(incidence_rad, "incidence angle")
    if frequency <= 0 or thickness <= 0 or eps_r <= 0 or sigma < 0 or not 0 <= theta < math.pi / 2:
        raise ValueError("Slab transmission requires positive frequency/thickness/permittivity, nonnegative conductivity and an incidence angle below grazing")
    if polarization not in ("TE", "TM"):
        raise ValueError("polarization must be TE or TM")
    omega = 2 * math.pi * frequency
    k0 = omega / SPEED_OF_LIGHT_M_S
    eps_c = complex(eps_r, -sigma / (omega * VACUUM_PERMITTIVITY_F_M))
    sin_theta = math.sin(theta)
    kz1 = k0 * math.cos(theta)
    kz2 = cmath.sqrt(k0 * k0 * (eps_c - sin_theta * sin_theta))
    if kz2.imag > 0:
        kz2 = -kz2
    # Z1/Z2 ratios of the transverse wave impedances (eta0*k0/kz for TE, eta0*kz/(k0*eps) for TM).
    ratio = kz2 / kz1 if polarization == "TE" else kz1 * eps_c / kz2
    phi = kz2 * thickness
    denominator = cmath.cos(phi) + 0.5j * (ratio + 1 / ratio) * cmath.sin(phi)
    if abs(denominator) == 0:
        raise ValueError("Degenerate slab transmission")
    value = cmath.exp(1j * kz1 * thickness) / denominator
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError("Nonfinite slab transmission")
    return value


def _segment_box_crossing(start, end, bounds):
    """Return (t_enter, t_exit, enter_axis, exit_axis) or None when the segment misses the box."""
    distance = math.dist(start, end)
    low, high = EPSILON_M / distance, 1 - EPSILON_M / distance
    enter_axis = exit_axis = None
    for axis in range(3):
        a, b = start[axis], end[axis]
        minimum, maximum = bounds[axis]
        delta = b - a
        if abs(delta) < 1e-14:
            if a < minimum or a > maximum:
                return None
            continue
        t0, t1 = (minimum - a) / delta, (maximum - a) / delta
        enter, leave = (t0, t1) if t0 < t1 else (t1, t0)
        if enter > low:
            low, enter_axis = enter, axis
        if leave < high:
            high, exit_axis = leave, axis
        if high < low:
            return None
    if high < low:
        return None
    return low, high, enter_axis, exit_axis


def _wall_axis(source, wall_id):
    wall = next((w for w in source.get("walls", []) if w["id"] == wall_id), None)
    if wall is None:
        raise ValueError("Wall solid without a source wall: " + str(wall_id))
    start, end = wall["startM"], wall["endM"]
    return 1 if start[1] == end[1] else 0  # slab normal axis is the wall's cross axis


def segment_slabs(source, boxes, start, end):
    """Classify every solid crossed by the segment; walls become ordered slab records."""
    crossings = []
    for box in boxes:
        hit = _segment_box_crossing(start, end, box["boundsM"])
        if hit is None:
            continue
        t_enter, t_exit, enter_axis, exit_axis = hit
        crossings.append((t_enter, t_exit, enter_axis, exit_axis, box))
    crossings.sort(key=lambda item: item[0])
    slabs, blockers, reason = [], [], None
    for t_enter, t_exit, enter_axis, exit_axis, box in crossings:
        if box.get("role") != "wall" or "wallId" not in box:
            blockers.append(box["id"])
            reason = reason or "blocked_by_solid"
            continue
        axis = _wall_axis(source, box["wallId"])
        if enter_axis != axis or exit_axis != axis:
            blockers.append(box["id"])
            reason = reason or "outside_slab_model"
            continue
        thickness = box["boundsM"][axis][1] - box["boundsM"][axis][0]
        slabs.append({"boxId": box["id"], "wallId": box["wallId"], "material": box["material"],
                      "normalAxis": axis, "thicknessM": thickness,
                      "entryM": [start[i] + t_enter * (end[i] - start[i]) for i in range(3)],
                      "exitM": [start[i] + t_exit * (end[i] - start[i]) for i in range(3)]})
    return slabs, blockers, reason


def _jones(direction, normal_axis, t_te, t_tm):
    """3x3 transverse Jones operator T_TE*s s^T + T_TM*p p^T for one slab."""
    normal = [0., 0., 0.]
    normal[normal_axis] = 1.
    s = _cross(direction, normal)
    if _norm(s) < 1e-9:
        # Normal incidence: TE and TM coincide; any transverse basis works.
        s = _cross(direction, [0., 0., 1.] if abs(direction[2]) < .9 else [1., 0., 0.])
    s = _unit(s)
    p = _unit(_cross(s, direction))
    return [[t_te * s[i] * s[j] + t_tm * p[i] * p[j] for j in range(3)] for i in range(3)]


def _apply(matrix, vector):
    return [sum(matrix[i][j] * vector[j] for j in range(3)) for i in range(3)]


def design(source, receivers, *, transmitter=None, boxes=None):
    """Analytical penetration channel from the transmitter to every receiver.

    ``source`` is a validated house definition (walls, volumes, roomSizeM,
    frequencyHz, transmitter, materials). ``boxes`` may supply the exact solids
    from ``house_scene.geometry_boxes`` (the caller keeps that geometry shared
    with the native mesh); otherwise they are rebuilt here from the same source.
    """
    if not isinstance(source, dict):
        raise ValueError("A house definition is required")
    frequency = _number(source.get("frequencyHz"), "frequencyHz")
    if frequency <= 0:
        raise ValueError("frequencyHz must be positive")
    if boxes is None:
        from metaclaw_solvers.sionna_ris.house_scene import geometry_boxes
        boxes = geometry_boxes(source)
    tx = _vector((transmitter if transmitter is not None else source.get("transmitter", {}).get("positionM")), "transmitter")
    if not isinstance(receivers, (list, tuple)) or not receivers:
        raise ValueError("At least one receiver is required")
    materials = {}
    channel, free_space, excess, status, paths = [], [], [], [], []
    for index, receiver in enumerate(receivers):
        rx = _vector(receiver, "receiver")
        value, distance, vertical = free_space_channel(frequency, tx, rx)
        direction = _unit(_sub(rx, tx))
        polarization = [-vertical * direction[0], -vertical * direction[1], 1 - vertical * direction[2]]  # z minus its along-ray part
        slabs, blockers, reason = segment_slabs(source, boxes, tx, rx)
        record = {"receiverIndex": index, "pointsM": [list(tx), rx], "lengthM": distance,
                  "wallSegments": [], "blockerIds": blockers}
        if reason is None and abs(value) == 0:
            reason = "polarization_null"
        if reason is not None:
            record.update(status=reason, excessLossDb=None)
            channel.append([0., 0.])
            free_space.append([value.real, value.imag])
            excess.append(None)
            status.append(reason)
            paths.append(record)
            continue
        field = polarization
        for slab in slabs:
            values = materials.get(slab["material"]) or material_values(source, slab["material"])
            materials[slab["material"]] = values
            cos_i = abs(direction[slab["normalAxis"]])
            incidence = math.acos(max(-1., min(1., cos_i)))
            t_te = slab_transmission(frequency, slab["thicknessM"], values["relativePermittivity"], values["conductivitySPerM"], incidence, "TE")
            t_tm = slab_transmission(frequency, slab["thicknessM"], values["relativePermittivity"], values["conductivitySPerM"], incidence, "TM")
            field = _apply(_jones(direction, slab["normalAxis"], t_te, t_tm), field)
            slab.update(incidenceAngleDeg=math.degrees(incidence),
                        transmissionTeComplex=[t_te.real, t_te.imag], transmissionTmComplex=[t_tm.real, t_tm.imag],
                        insertionLossTeDb=-20 * math.log10(abs(t_te)), insertionLossTmDb=-20 * math.log10(abs(t_tm)))
            record["wallSegments"].append(slab)
        # Without a slab the transverse projection is exactly the free-space one.
        factor = complex(1.0) if not slabs else sum(polarization[i] * field[i] for i in range(3)) / (1 - vertical * vertical)
        total = value * factor
        if not (math.isfinite(total.real) and math.isfinite(total.imag)):
            raise ValueError("Nonfinite penetration channel")
        loss = -20 * math.log10(abs(factor)) if abs(factor) > 0 else None
        record.update(status="penetration" if slabs else "clear", excessLossDb=loss)
        channel.append([total.real, total.imag])
        free_space.append([value.real, value.imag])
        excess.append(loss)
        status.append(record["status"])
        paths.append(record)
    return {
        "schema": SCHEMA, "model": MODEL, "frequencyHz": frequency, "transmitterM": tx,
        "phasorConvention": "exp(+j*omega*t)",
        "normalization": "unit excitation; lambda/(4*pi*r)*exp(-j*k*r)*(1-(dz/r)^2) free space times ordered slab insertion coefficients",
        "polarization": "native vertical (z) field; TE/TM Jones decomposition per slab, exactly TE for horizontal segments through vertical walls",
        "slabModel": "homogeneous lossy dielectric slab of authored thickness; Airy multiple-reflection transverse-field transmission at the actual incidence angle",
        "materials": materials, "receiverCount": len(receivers),
        "channel": channel, "freeSpaceChannel": free_space, "excessLossDb": excess, "status": status, "paths": paths,
        "statusMeaning": {"clear": "no solid crossed; free-space closed form", "penetration": "wall slabs crossed; coherent product of insertion coefficients",
                          "blocked_by_solid": "a non-wall solid is crossed; outside the declared model, no channel",
                          "outside_slab_model": "a wall solid is entered or left through an end face; outside the declared model, no channel",
                          "polarization_null": "vertical segment; the native vertical projection is zero"},
    }
