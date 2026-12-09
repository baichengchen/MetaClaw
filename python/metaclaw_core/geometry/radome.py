"""Exact solid of the LENS-008 stepped spherical radome, written as STEP and 3MF.

The retained radome design (`metahz.lens-radome-harp-design/1`) gives one PLA thickness
level per polar ring, and every cell is a radial column: the material along a ray from
the source runs from the inner sphere (radius R) to R + t of the ring the ray belongs to.
With the four phase-correction coefficients at zero the shell is a body of revolution
about the source axis, cut along the footprint:

* inner (antenna-side) face: a sphere of radius R about the source;
* outer face: one spherical band of radius R + t per run of equal rings, joined by radial
  (conical) steps at the ring boundaries;
* rim: the footprint is the set of rays whose inner-sphere point lies in |x|, |y| <= h, the
  rule the runtime uses for every cell. Its boundary is four circular cones through the
  source, |x| R = h |p| and |y| R = h |p|, so rim columns keep their full thickness.

The solid is built exactly with OpenCASCADE (revolve of the stepped meridian profile, then
the four footprint cones cut away), written as STEP and re-read. Checks, all taken from the
design levels rather than from the profile: the STEP solid is valid; its volume matches a
per-ring integral; rays from the source enter at R and leave at R + t through every ring's
middle, both sides of every ring boundary and random footprint points, and rays just
outside the footprint miss. The same solid is tessellated for 3MF; the mesh must be closed,
consistently oriented and outward, its vertices on the design surfaces and inside the
footprint, and the written file is parsed back and checked again.

Units are millimetres in the design frame: source at the origin, +z toward the on-axis
target. The 3MF is translated along z so its lowest point is at z = 0 (recorded).

Runs in the geometry interpreter (`OCP` and numpy). No content digests are computed.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import mesh_export

SCHEMA = "metaclaw.radome-cad-export/1"
DESIGN_SCHEMA = "metahz.lens-radome-harp-design/1"
PROFILES = {"coupling_compensated": "compensated", "focal_formula": "focal"}
DEFAULT_DEFLECTION_MM = 0.02
DEFAULT_ANGULAR_RAD = 0.5
VOLUME_TOLERANCE = 1e-7
PROBE_TOLERANCE_MM = 1e-6
VERTEX_TOLERANCE_MM = 1e-5
CORNER_MARGIN_RAD = 0.02
PROBE_SEED = 20261113
RANDOM_PROBES = 4000
OUTSIDE_PROBES = 400
BOUNDARY_OFFSET_RAD = 1e-5
RIM_RULE = ("radial: the footprint is every ray from the source whose inner-sphere point lies in |x|, |y| <= h; "
            "its boundary is the cones |x| R = h |p| and |y| R = h |p| through the source")

LIMITATIONS = [
    "Geometry of the design as modelled: radial PLA columns with ideal sharp steps. No print "
    "tolerance, fillets, draft, mounting features or support structure.",
    "The rim follows the runtime's footprint rule: every ray from the radar whose inner-sphere "
    "point lies inside the square keeps its full column, so the rim faces are cones through the "
    "radar, not vertical planes. The cell tessellation keeps whole sectors whose centres lie "
    "inside the square, so its cell-exact rim differs from this rim by up to half a cell "
    "(about 0.31 mm on the inner face, 0.32 mm on the outer face).",
    "Rings run out just short of the footprint corners; the corner tips take the last ring's "
    "thickness, as the runtime evaluation does.",
    "Only designs with all four phase-correction coefficients at zero are exported; they "
    "are azimuthally symmetric. A draft with non-zero coefficients varies per cell and is "
    "not exported.",
    "The 3MF mesh approximates the curved faces by chords within the stated linear "
    "deflection. Vertices lie on the exact surfaces; inner and outer faces are tessellated "
    "independently, so local thickness between vertices can differ by up to twice the "
    "deflection. The STEP solid is exact. Slicers that re-mesh the STEP themselves may report "
    "a few repaired triangles at the two poles on the axis; print from the 3MF.",
    "The part is about 635 x 635 x 275 mm, larger than desktop printer beds; it must be "
    "split for printing. Print orientation and supports are not specified.",
    "PLA permittivity 2.57 and loss tangent 0.015 are assumptions. The electrical "
    "performance of a printed part is not established by this file.",
]


class RadomeCadError(RuntimeError):
    """The design cannot be exported or an exported file failed its check."""


@dataclass(frozen=True)
class RadomeSpec:
    design_id: str
    revision_utc: str
    profile: str
    radius_mm: float
    arc_mm: float
    half_mm: float
    levels: tuple
    thickness_mm: tuple
    material: dict
    frequency_hz: float

    @property
    def ring_count(self) -> int:
        return len(self.levels)

    def boundary(self, k: int) -> float:
        """Polar angle of ring boundary k (ring r spans boundaries r and r + 1)."""
        return k * self.arc_mm / self.radius_mm

    @property
    def corner_theta(self) -> float:
        """Polar angle at which the inner sphere reaches the footprint corner."""
        return math.asin(min(1.0, self.half_mm * math.sqrt(2.0) / self.radius_mm))

    @property
    def theta_end(self) -> float:
        """Last profile angle: past the footprint corner, so the footprint cones trim it."""
        end = max(self.corner_theta, self.boundary(self.ring_count)) + CORNER_MARGIN_RAD
        if end >= math.pi / 2:
            raise RadomeCadError("footprint reaches the source's horizon; not a cap")
        return end

    def ring_of(self, rho_mm: float) -> int:
        """Ring of an inner-sphere point at horizontal radius rho (the runtime's ring_of rule)."""
        index = math.floor(math.asin(min(rho_mm / self.radius_mm, 1.0)) * self.radius_mm / self.arc_mm)
        return min(max(index, 0), self.ring_count - 1)


def spec_from_design(path, profile: str = "coupling_compensated") -> RadomeSpec:
    """Read one profile of a radome design asset into millimetre geometry."""
    if profile not in PROFILES:
        raise RadomeCadError(f"profile must be one of {sorted(PROFILES)}")
    design = json.loads(Path(path).read_text(encoding="utf-8"))
    if design.get("schema") != DESIGN_SCHEMA:
        raise RadomeCadError(f"not a {DESIGN_SCHEMA} asset")
    source, target = design["source_m"], design["target_m"]
    axis = [t - s for s, t in zip(source, target)]
    if abs(axis[0]) > 1e-12 or abs(axis[1]) > 1e-12 or axis[2] <= 0:
        raise RadomeCadError("the design target is not on the +z axis through the source")
    tess = design["tessellation"]
    cells = design["footprint_cells"]
    if tess.get("rule") != "polar-rings-square-footprint/1" or cells[0] != cells[1]:
        raise RadomeCadError("unsupported tessellation")
    real = design["realization"]
    level_count = design["unit_cell_library"]["level_count"]
    levels = design["rings"][PROFILES[profile]]["levels"]
    if len(levels) != tess["ring_count"]:
        raise RadomeCadError("ring level count differs from the tessellation")
    if any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < level_count for v in levels):
        raise RadomeCadError("ring levels must be integers inside the cell library")
    arc_mm = design["cell_arc_m"] * 1e3
    thickness = tuple((real["min_thickness_m"] + v * real["thickness_step_m"]) * 1e3 for v in levels)
    if max(thickness) > real["max_thickness_m"] * 1e3 + 1e-9:
        raise RadomeCadError("a ring level is thicker than the realization range")
    return RadomeSpec(
        design_id=design["id"], revision_utc=design["revision_utc"], profile=profile,
        radius_mm=design["cap_radius_m"] * 1e3, arc_mm=arc_mm, half_mm=cells[0] / 2 * arc_mm,
        levels=tuple(levels), thickness_mm=thickness, material=dict(design["material"]),
        frequency_hz=design["frequency_Hz"])


def bands(spec: RadomeSpec) -> list:
    """Runs of equal rings as (theta0, theta1, thickness_mm); the last run ends at theta_end."""
    out, start = [], 0
    for thickness, run in itertools.groupby(spec.thickness_mm):
        count = len(list(run))
        out.append([spec.boundary(start), spec.boundary(start + count), thickness])
        start += count
    out[-1][1] = spec.theta_end
    return [tuple(b) for b in out]


def _azimuth_nodes(panels: int, order: int):
    import numpy as np
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, math.pi / 4, panels + 1)
    mid, half = (edges[1:] + edges[:-1]) / 2, (edges[1:] - edges[:-1]) / 2
    return (mid[:, None] + half[:, None] * x[None, :]).ravel(), (half[:, None] * w[None, :]).ravel()


def exact_volume_mm3(spec: RadomeSpec, panels: int = 4000, order: int = 8) -> float:
    """Volume of the design's radial columns over the footprint, ring by ring from the levels.

    Independent of the profile and of bands(). A ray at polar angle theta carries
    ((R + t)^3 - R^3) / 3 per steradian; by symmetry V = 8 x the phi in [0, pi/4] wedge, where
    the footprint ends at sin(theta) = h / (R cos(phi)); the last ring runs to that edge.
    """
    import numpy as np
    phi, weight = _azimuth_nodes(panels, order)
    radius = spec.radius_mm
    thickness = np.asarray(spec.thickness_mm)
    column = ((radius + thickness) ** 3 - radius ** 3) / 3.0
    start = np.arange(spec.ring_count) * spec.arc_mm / radius
    stop = np.append(start[1:], math.pi / 2)
    edge = np.arcsin(np.minimum(1.0, spec.half_mm / (np.cos(phi) * radius)))
    total = 0.0
    for chunk in range(0, len(phi), 2048):
        top = np.minimum(stop[None, :], edge[chunk:chunk + 2048, None])
        solid_angle = np.where(top > start[None, :], np.cos(start)[None, :] - np.cos(top), 0.0)
        total += float(np.dot(weight[chunk:chunk + 2048], solid_angle @ column))
    return 8.0 * total


def inner_area(spec: RadomeSpec, panels: int = 4000, order: int = 8) -> float:
    """Area of the inner sphere inside the footprint (8 x the phi in [0, pi/4] wedge)."""
    import numpy as np
    phi, weight = _azimuth_nodes(panels, order)
    theta = np.arcsin(np.minimum(1.0, spec.half_mm / (np.cos(phi) * spec.radius_mm)))
    return float(8.0 * spec.radius_mm ** 2 * np.dot(weight, 1.0 - np.cos(theta)))


def _downcast(kind: str, shape):
    """TopoDS downcast; OCP 7.x names it `Edge_s`, OCP 8 `Edge`."""
    from OCP.TopoDS import TopoDS
    return (getattr(TopoDS, kind, None) or getattr(TopoDS, kind + "_s"))(shape)


def write_named_step(solid, path: Path, name: str, rgb=(0.93, 0.90, 0.82)) -> None:
    """AP214 STEP in millimetres with the part named `name` and a PLA-like colour."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool
    document = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    colours = XCAFDoc_DocumentTool.ColorTool_s(document.Main())
    label = shapes.AddShape(solid, False)
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))
    colours.SetColor(label, Quantity_Color(*rgb, Quantity_TOC_RGB), XCAFDoc_ColorSurf)
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    if not writer.Transfer(document, STEPControl_AsIs) or writer.Write(str(path)) != IFSelect_RetDone:
        raise RadomeCadError(f"STEP write failed: {path}")


def build_solid(spec: RadomeSpec):
    """The exact shell over the radial footprint, assembled face by face and sewn.

    Every face lies on a sphere about the source (inner face, band tops) or on a cone with
    its apex at the source (step walls about z, rim faces about x and y), and every edge is a
    circle arc or a straight radial segment with closed-form end points. Booleans between
    cones that share the source as apex are degenerate in OpenCASCADE (cuts returned the
    argument unchanged or an empty, invalid shape), so no boolean operation is used.
    """
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid,
                                    BRepBuilderAPI_MakeWire, BRepBuilderAPI_Sewing, BRepBuilderAPI_Transform)
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.GeomProjLib import GeomProjLib
    from OCP.TopLoc import TopLoc_Location
    from OCP.ElCLib import ElCLib
    from OCP.Geom import Geom_ConicalSurface, Geom_SphericalSurface
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pnt, gp_Pnt2d, gp_Trsf
    from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Solid
    from OCP.TopAbs import TopAbs_IN, TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer

    radius, q = spec.radius_mm, spec.half_mm / spec.radius_mm
    theta_axis, theta_corner = math.asin(q), spec.corner_theta
    tau, quarter = 2 * math.pi, math.pi / 2
    origin, z_dir, x_dir, down = gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0), gp_Dir(0, 0, -1)
    runs = bands(spec)
    if any(abs(t0 - theta_axis) < 1e-9 or abs(t0 - theta_corner) < 1e-9 for t0, _, _ in runs):
        raise RadomeCadError("a ring boundary falls on the footprint edge; not supported")

    def point(rho, theta, phi):
        s = math.sin(theta)
        return gp_Pnt(rho * s * math.cos(phi), rho * s * math.sin(phi), rho * math.cos(theta))

    def rim_phi(theta):
        """Azimuth, measured from a side's centre, where polar angle theta meets that side's rim."""
        return math.acos(min(1.0, q / math.sin(theta)))

    def rim_theta(phi):
        return math.asin(min(1.0, q / math.cos(phi)))

    def side_dir(side):
        a = side * quarter
        return gp_Dir(math.cos(a), math.sin(a), 0.0)

    def z_circle(rho, theta):
        return gp_Circ(gp_Ax2(gp_Pnt(0, 0, rho * math.cos(theta)), z_dir, x_dir), rho * math.sin(theta))

    def rim_circle(rho, side):
        a = side * quarter
        centre = gp_Pnt(q * rho * math.cos(a), q * rho * math.sin(a), 0.0)
        return gp_Circ(gp_Ax2(centre, side_dir(side), down), rho * math.sqrt(1 - q * q))

    def arc(circle, p1, p2, via):
        u1, u2, um = (ElCLib.Parameter_s(circle, p) for p in (p1, p2, via))
        span, mid = (u2 - u1) % tau, (um - u1) % tau
        maker = (BRepBuilderAPI_MakeEdge(circle, u1, u1 + span) if mid < span
                 else BRepBuilderAPI_MakeEdge(circle, u2, u2 + tau - span))
        if not maker.IsDone():
            raise RadomeCadError("arc edge failed")
        return maker.Edge()

    def line(p1, p2):
        maker = BRepBuilderAPI_MakeEdge(p1, p2)
        if not maker.IsDone():
            raise RadomeCadError("radial edge failed")
        return maker.Edge()

    def wire(edges):
        maker = BRepBuilderAPI_MakeWire()
        for edge in edges:
            maker.Add(edge)
            if not maker.IsDone():
                raise RadomeCadError("face boundary edges do not connect")
        if not maker.Wire().Closed():
            raise RadomeCadError("face boundary is not closed")
        return maker.Wire()

    def attach_pcurves(loops, surface):
        # The parameter-space curve of an arc that is not a coordinate line of the surface is
        # approximated; project it here at 1e-8 mm instead of the face fixer's loose default.
        builder = BRep_Builder()
        for loop in loops:
            for edge in loop:
                curve = BRepAdaptor_Curve(edge)
                first, last = curve.FirstParameter(), curve.LastParameter()
                image = GeomProjLib.Curve2d_s(BRep_Tool.Curve_s(edge, first, last), first, last, surface, 1e-8)
                if image is None:
                    raise RadomeCadError("an edge could not be projected onto its face")
                builder.UpdateEdge(edge, image, surface, TopLoc_Location(), 1e-7)

    def face(surface, loops, inside):
        """Face on `surface` bounded by loops (outer first) that contains the point `inside`."""
        attach_pcurves(loops, surface)
        u, v = GeomAPI_ProjectPointOnSurf(inside, surface).LowerDistanceParameters()
        for flip in (False, True):
            wires = [wire(loop) for loop in loops]
            if flip:
                wires = [_downcast("Wire", w.Reversed()) for w in wires]
            maker = BRepBuilderAPI_MakeFace(surface, wires[0], True)
            for hole in wires[1:]:
                maker.Add(hole)
            fix = ShapeFix_Face(maker.Face())
            # Arcs that are not coordinate lines of the surface get approximated parameter-space
            # curves; a tight precision keeps them, and the edge tolerances, near the exact arcs.
            fix.SetPrecision(1e-9)
            fix.SetMaxTolerance(1e-6)
            fix.Perform()
            result = fix.Face()
            if BRepClass_FaceClassifier(result, gp_Pnt2d(u, v), 1e-9).State() == TopAbs_IN:
                return result
        raise RadomeCadError(f"face orientation could not be resolved (surface {type(surface).__name__}, {len(loops)} loops)")

    def turned(shape, side):
        rotation = gp_Trsf()
        rotation.SetRotation(gp_Ax1(origin, z_dir), side * quarter)
        return BRepBuilderAPI_Transform(shape, rotation, True).Shape()

    def sphere(rho, axis=x_dir, x_axis=down):
        # Poles on +-x and the seam through -z keep every patch of the cap away from both.
        return Geom_SphericalSurface(gp_Ax3(origin, axis, x_axis), rho)

    faces = []
    corner = [point(radius, theta_corner, quarter / 2 + s * quarter) for s in range(4)]
    # Inner face: the footprint on the sphere R, four rim arcs from corner to corner.
    faces.append(face(sphere(radius), [[arc(rim_circle(radius, s), corner[s - 1], corner[s],
                                            point(radius, theta_axis, s * quarter)) for s in range(4)]],
                      point(radius, 0.3, 0.1)))
    # Band tops.
    for theta0, theta1, thickness in runs:
        rho = radius + thickness
        reaches = theta1 >= theta_corner
        if theta1 <= theta_axis:  # whole annulus (or the apex cap): exact parameter bounds
            surface = sphere(rho, z_dir, x_dir)
            faces.append(BRepBuilderAPI_MakeFace(surface, 0.0, tau, quarter - theta1, quarter - theta0, 1e-9).Face())
        elif theta0 < theta_axis:  # crosses the rim on the axes: four pieces split on the diagonals
            # A single face with a hole could not be oriented reliably on the sphere; the split
            # edges are exact meridian arcs, and sewing cuts the full circle below to match.
            top = min(theta1, theta_corner)
            lo, hi = -quarter / 2, quarter / 2

            def meridian(phi, theta_a, theta_b):
                axis = gp_Dir(-math.sin(phi), math.cos(phi), 0.0)
                circle = gp_Circ(gp_Ax2(origin, axis, z_dir), rho)
                return arc(circle, point(rho, theta_a, phi), point(rho, theta_b, phi),
                           point(rho, (theta_a + theta_b) / 2, phi))

            edges = [arc(z_circle(rho, theta0), point(rho, theta0, lo), point(rho, theta0, hi),
                         point(rho, theta0, 0.0)), meridian(hi, theta0, top)]
            if reaches:
                edges.append(arc(rim_circle(rho, 0), point(rho, theta_corner, hi), point(rho, theta_corner, lo),
                                 point(rho, theta_axis, 0.0)))
            else:
                width = rim_phi(theta1)
                edges += [arc(z_circle(rho, theta1), point(rho, theta1, hi), point(rho, theta1, width),
                              point(rho, theta1, (hi + width) / 2)),
                          arc(rim_circle(rho, 0), point(rho, theta1, width), point(rho, theta1, -width),
                              point(rho, theta_axis, 0.0)),
                          arc(z_circle(rho, theta1), point(rho, theta1, -width), point(rho, theta1, lo),
                              point(rho, theta1, (lo - width) / 2))]
            edges.append(meridian(lo, top, theta0))
            piece = face(sphere(rho), [edges], point(rho, (theta0 + theta_axis) / 2, 0.0))
            faces += [piece] + [turned(piece, s) for s in (1, 2, 3)]
        else:  # outside the axis rim: four corner pieces
            low = rim_phi(theta0)
            a1, a2 = point(rho, theta0, low), point(rho, theta0, quarter - low)
            top = min(theta1, theta_corner)
            mid = (theta0 + top) / 2
            if reaches:
                tip = point(rho, theta_corner, quarter / 2)
                edges = [arc(rim_circle(rho, 0), a1, tip, point(rho, mid, rim_phi(mid))),
                         arc(rim_circle(rho, 1), tip, a2, point(rho, mid, quarter - rim_phi(mid)))]
            else:
                high = rim_phi(theta1)
                b1, b2 = point(rho, theta1, high), point(rho, theta1, quarter - high)
                edges = [arc(rim_circle(rho, 0), a1, b1, point(rho, mid, rim_phi(mid))),
                         arc(z_circle(rho, theta1), b1, b2, point(rho, theta1, quarter / 2)),
                         arc(rim_circle(rho, 1), b2, a2, point(rho, mid, quarter - rim_phi(mid)))]
            edges.append(arc(z_circle(rho, theta0), a2, a1, point(rho, theta0, quarter / 2)))
            piece = face(sphere(rho), [edges], point(rho, mid, quarter / 2))
            faces += [piece] + [turned(piece, s) for s in (1, 2, 3)]
    # Step walls between runs: cones about z with the apex at the source.
    for i in range(1, len(runs)):
        theta = runs[i][0]
        rho0, rho1 = sorted((radius + runs[i - 1][2], radius + runs[i][2]))
        surface = Geom_ConicalSurface(gp_Ax3(gp_Pnt(0, 0, radius * math.cos(theta)), z_dir, x_dir), theta,
                                      radius * math.sin(theta))
        if theta < theta_axis:
            faces.append(BRepBuilderAPI_MakeFace(surface, 0.0, tau, rho0 - radius, rho1 - radius, 1e-9).Face())
            continue
        side = rim_phi(theta)
        w1, w2 = point(rho0, theta, side), point(rho0, theta, quarter - side)
        w3, w4 = point(rho1, theta, quarter - side), point(rho1, theta, side)
        piece = face(surface, [[arc(z_circle(rho0, theta), w1, w2, point(rho0, theta, quarter / 2)), line(w2, w3),
                                arc(z_circle(rho1, theta), w3, w4, point(rho1, theta, quarter / 2)), line(w4, w1)]],
                     point((rho0 + rho1) / 2, theta, quarter / 2))
        faces += [piece] + [turned(piece, s) for s in (1, 2, 3)]
    # Rim faces: the cone x R = h r on the +x side, then turned to the other three sides.
    central = next(i for i, (t0, t1, _) in enumerate(runs) if t0 < theta_axis < t1)
    last = len(runs) - 1

    def crossing(i):  # azimuth where run i's lower boundary meets the +x rim
        return rim_phi(runs[i][0])

    def rim_point(rho, phi, theta=None):
        return point(rho, rim_theta(phi) if theta is None else theta, phi)

    def rim_arc(rho, phi_a, theta_a, phi_b, theta_b):
        middle = (phi_a + phi_b) / 2
        return arc(rim_circle(rho, 0), rim_point(rho, phi_a, theta_a), rim_point(rho, phi_b, theta_b),
                   rim_point(rho, middle))

    top_rho = radius + runs[last][2]
    edges = [arc(rim_circle(radius, 0), rim_point(radius, -quarter / 2, theta_corner),
                 rim_point(radius, quarter / 2, theta_corner), rim_point(radius, 0.0)),
             line(rim_point(radius, quarter / 2, theta_corner), rim_point(top_rho, quarter / 2, theta_corner))]
    for i in range(last, central, -1):  # from the +pi/4 corner down to the central run
        upper = (quarter / 2, theta_corner) if i == last else (crossing(i + 1), runs[i + 1][0])
        lower = (crossing(i), runs[i][0])
        rho = radius + runs[i][2]
        edges.append(rim_arc(rho, upper[0], upper[1], lower[0], lower[1]))
        edges.append(line(rim_point(rho, lower[0], lower[1]), rim_point(radius + runs[i - 1][2], lower[0], lower[1])))
    rho = radius + runs[central][2]
    span = (quarter / 2, theta_corner) if central == last else (crossing(central + 1), runs[central + 1][0])
    edges.append(arc(rim_circle(rho, 0), rim_point(rho, span[0], span[1]), rim_point(rho, -span[0], span[1]),
                     rim_point(rho, 0.0, theta_axis)))
    for i in range(central + 1, last + 1):  # mirrored, from the central run up to the -pi/4 corner
        lower = (-crossing(i), runs[i][0])
        upper = (-quarter / 2, theta_corner) if i == last else (-crossing(i + 1), runs[i + 1][0])
        rho = radius + runs[i][2]
        edges.append(line(rim_point(radius + runs[i - 1][2], lower[0], lower[1]), rim_point(rho, lower[0], lower[1])))
        edges.append(rim_arc(rho, lower[0], lower[1], upper[0], upper[1]))
    edges.append(line(rim_point(top_rho, -quarter / 2, theta_corner), rim_point(radius, -quarter / 2, theta_corner)))
    rim_surface = Geom_ConicalSurface(gp_Ax3(gp_Pnt(q * radius, 0, 0), x_dir, down), math.acos(q),
                                      radius * math.sqrt(1 - q * q))
    rim = face(rim_surface, [edges], rim_point(radius + runs[central][2] / 2, 0.0, theta_axis))
    faces += [rim] + [turned(rim, s) for s in (1, 2, 3)]

    sewing = BRepBuilderAPI_Sewing(1e-5)
    for item in faces:
        sewing.Add(item)
    sewing.Perform()
    if sewing.NbFreeEdges() or sewing.NbMultipleEdges():
        raise RadomeCadError(f"sewing left {sewing.NbFreeEdges()} free and {sewing.NbMultipleEdges()} multiple edges")
    explorer, shells = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL), []
    while explorer.More():
        shells.append(explorer.Current())
        explorer.Next()
    if len(shells) != 1:
        raise RadomeCadError(f"sewing gave {len(shells)} shells")
    solid = BRepBuilderAPI_MakeSolid(_downcast("Shell", shells[0])).Solid()
    fix = ShapeFix_Solid(solid)
    fix.Perform()
    solid = _downcast("Solid", fix.Solid())
    if not BRepCheck_Analyzer(solid).IsValid():
        raise RadomeCadError("assembled solid is invalid")
    return solid


def retrim(shape) -> int:
    """Rebuild every face's parameter-space edge curves from the exact 3D edges at 1e-8 mm.

    STEP readers rebuild these trimming curves themselves; OpenCASCADE's reader does so loosely
    enough to shift the integrated volume by about 1e-6. Seam and degenerate edges keep theirs.
    Returns the number of edge uses re-projected.
    """
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomProjLib import GeomProjLib
    from OCP.gp import gp_Vec2d
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    builder, count = BRep_Builder(), 0
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        face = _downcast("Face", faces.Current())
        surface = BRep_Tool.Surface_s(face)
        edges = TopExp_Explorer(face, TopAbs_EDGE)
        while edges.More():
            edge = _downcast("Edge", edges.Current())
            if not BRep_Tool.Degenerated_s(edge) and not BRep_Tool.IsClosed_s(edge, face):
                curve = BRepAdaptor_Curve(edge)
                first, last = curve.FirstParameter(), curve.LastParameter()
                image = GeomProjLib.Curve2d_s(BRep_Tool.Curve_s(edge, first, last), first, last, surface, 1e-8)
                if image is not None:
                    # Keep the curve in the same period as the reader's, so the wire stays closed in
                    # the parameter plane.
                    previous = BRep_Tool.CurveOnSurface_s(edge, face, first, last)
                    if previous is not None:
                        a, b = previous.Value(first), image.Value(first)
                        shift = [0.0, 0.0]
                        for axis, (periodic, period) in enumerate(((surface.IsUPeriodic(), surface.UPeriod() if surface.IsUPeriodic() else 0.0),
                                                                   (surface.IsVPeriodic(), surface.VPeriod() if surface.IsVPeriodic() else 0.0))):
                            if periodic:
                                delta = (a.X() - b.X()) if axis == 0 else (a.Y() - b.Y())
                                shift[axis] = round(delta / period) * period
                        if shift != [0.0, 0.0]:
                            image.Translate(gp_Vec2d(*shift))
                    builder.UpdateEdge(edge, image, face, 1e-7)
                    count += 1
            edges.Next()
        faces.Next()
    return count


def _footprint_azimuth(spec: RadomeSpec, theta: float, margin_mm: float = 0.05):
    """An azimuth whose inner-sphere point is inside, preferring rays far from the rim and from
    the faces' split edges on the diagonals; the last candidates serve the corner rings."""
    for phi in (math.pi / 4 - 0.05, math.pi / 4 - 0.15, 0.5, 0.3, 0.1, math.pi / 4 - 0.01, math.pi / 4 - 1e-4):
        if spec.radius_mm * math.sin(theta) * max(abs(math.cos(phi)), abs(math.sin(phi))) <= spec.half_mm - margin_mm:
            return phi
    return None


def probe_rays(shape, spec: RadomeSpec) -> dict:
    """Rays from the source must enter at R and leave at R + t of their ring (thickness from the
    design levels, ring from the runtime's ring_of rule), or miss when outside the footprint.

    Probes: every ring's middle, both sides of every ring boundary, random inner-sphere points
    inside the footprint and random points just outside it.
    """
    import numpy as np
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(shape, 1e-7)
    radius, reach = spec.radius_mm, 2.0 * (spec.radius_mm + max(spec.thickness_mm))
    counts = {"ring_middles": 0, "ring_boundaries": 0, "random_inside": 0, "random_outside": 0}
    worst, failures = 0.0, []

    def hits(direction):
        intersector.Perform(gp_Lin(gp_Pnt(0, 0, 0), gp_Dir(*direction)), 0.0, reach)
        found = sorted(intersector.WParameter(i) for i in range(1, intersector.NbPnt() + 1))
        return [p for i, p in enumerate(found) if i == 0 or p - found[i - 1] > 1e-6]

    def expect(kind, direction, ring):
        nonlocal worst
        counts[kind] += 1
        seen = hits(direction)
        if ring is None:
            if seen:
                failures.append({"kind": kind, "direction": list(direction), "hits_mm": seen})
            return
        outer = radius + spec.thickness_mm[ring]
        if len(seen) != 2:
            failures.append({"kind": kind, "ring": ring, "hits_mm": seen})
            return
        error = max(abs(seen[0] - radius), abs(seen[1] - outer))
        worst = max(worst, error)
        if error > PROBE_TOLERANCE_MM:
            failures.append({"kind": kind, "ring": ring, "hits_mm": seen, "expected_mm": [radius, outer]})

    def polar(theta, phi):
        return (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))

    for ring in range(spec.ring_count):
        theta = (ring + 0.5) * spec.arc_mm / radius
        phi = _footprint_azimuth(spec, theta)
        if phi is None:
            failures.append({"kind": "ring_middles", "ring": ring, "reason": "no azimuth inside the footprint"})
            continue
        expect("ring_middles", polar(theta, phi), ring)
    for k in range(1, spec.ring_count):
        for side, ring in ((-1, k - 1), (1, k)):
            theta = spec.boundary(k) + side * BOUNDARY_OFFSET_RAD
            phi = _footprint_azimuth(spec, theta)
            if phi is not None:
                expect("ring_boundaries", polar(theta, phi), ring)
    rng = np.random.default_rng(PROBE_SEED)
    inside = rng.uniform(-spec.half_mm + 0.05, spec.half_mm - 0.05, size=(RANDOM_PROBES, 2))
    for x, y in inside:
        rho = math.hypot(x, y)
        u = math.asin(min(rho / radius, 1.0)) * radius / spec.arc_mm
        if abs(u - round(u)) * spec.arc_mm < 1e-4 or abs(y) < 1e-6:
            continue  # on a step wall or the revolve seam: no single expected column
        expect("random_inside", (x, y, math.sqrt(radius ** 2 - rho ** 2)), spec.ring_of(rho))
    for _ in range(OUTSIDE_PROBES):
        along = rng.uniform(-spec.half_mm, spec.half_mm)
        beyond = rng.choice([-1.0, 1.0]) * rng.uniform(spec.half_mm + 0.05, spec.half_mm + 3.0)
        x, y = (beyond, along) if rng.random() < 0.5 else (along, beyond)
        rho = math.hypot(x, y)
        if rho < radius:
            expect("random_outside", (x, y, math.sqrt(radius ** 2 - rho ** 2)), None)
    return {**counts, "max_abs_error_mm": worst, "tolerance_mm": PROBE_TOLERANCE_MM, "seed": PROBE_SEED,
            "failures": failures[:20], "failure_count": len(failures)}


def tessellate(shape, deflection_mm: float, angular_rad: float = DEFAULT_ANGULAR_RAD):
    """Triangles of every face (outward winding) with coincident boundary nodes merged."""
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    mesher = BRepMesh_IncrementalMesh(shape, deflection_mm, False, angular_rad, True)
    if not mesher.IsDone():
        raise RadomeCadError("tessellation failed")
    points, triangles, offset = [], [], 0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = _downcast("Face", explorer.Current())
        location = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face, location)
        if poly is None:
            raise RadomeCadError("a face has no triangulation")
        transform = location.Transformation()
        for i in range(1, poly.NbNodes() + 1):
            p = poly.Node(i).Transformed(transform)
            points.append((p.X(), p.Y(), p.Z()))
        flip = face.Orientation() == TopAbs_REVERSED
        for i in range(1, poly.NbTriangles() + 1):
            a, b, c = poly.Triangle(i).Get()
            triangles.append((offset + a - 1, offset + c - 1, offset + b - 1) if flip
                             else (offset + a - 1, offset + b - 1, offset + c - 1))
        offset += poly.NbNodes()
        explorer.Next()
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    # Nodes shared by two faces come from one edge discretization; merge them on a 1 nm grid.
    keys = np.round(points * 1e6).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    points = points[first]
    triangles = inverse.reshape(-1)[triangles]
    collapsed = (triangles[:, 0] == triangles[:, 1]) | (triangles[:, 1] == triangles[:, 2]) | \
                (triangles[:, 0] == triangles[:, 2])
    return points, triangles[~collapsed], int(collapsed.sum())


def check_mesh(points, triangles, spec: RadomeSpec, tolerance_mm: float = VERTEX_TOLERANCE_MM) -> dict:
    """Closed, consistently oriented and outward; every vertex inside the footprint and on a
    design surface, each surface accepted only in its own region:

    inner sphere r = R; outer band r = R + t_j for theta inside ring j; step wall theta = theta_k
    for r between the two rings' outer radii; rim cone |x| R = h r (or y) for r inside the column.
    """
    import numpy as np
    n = len(points)
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    forward = directed[:, 0] * n + directed[:, 1]
    backward = directed[:, 1] * n + directed[:, 0]
    forward_sorted = np.sort(forward)
    duplicated = int(np.count_nonzero(forward_sorted[1:] == forward_sorted[:-1]))
    unmatched = int(np.count_nonzero(~np.isin(backward, forward)))
    a, b, c = (points[triangles[:, i]] for i in range(3))
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    edges_unique = len(np.unique(np.minimum(forward, backward)))
    radius, arc, half, tol = spec.radius_mm, spec.arc_mm, spec.half_mm, tolerance_mm
    count = spec.ring_count
    r = np.linalg.norm(points, axis=1)
    theta = np.arccos(np.clip(points[:, 2] / r, -1.0, 1.0))
    t = np.asarray(spec.thickness_mm)
    start = np.arange(count + 1) * arc / radius
    u = theta * radius / arc
    j0 = np.clip(np.floor(u).astype(int), 0, count - 1)
    inf = np.full(n, np.inf)
    terms = [np.abs(r - radius)]
    for shift in (-1, 0, 1):
        j = np.clip(j0 + shift, 0, count - 1)
        upper = np.where(j == count - 1, np.inf, start[np.minimum(j + 1, count)])
        inside = (theta >= start[j] - tol / radius) & (theta <= upper + tol / radius)
        terms.append(np.where(inside, np.abs(r - radius - t[j]), inf))
    k = np.clip(np.rint(u).astype(int), 1, count - 1)
    low, high = radius + np.minimum(t[k - 1], t[k]), radius + np.maximum(t[k - 1], t[k])
    terms.append(np.where((r >= low - tol) & (r <= high + tol), np.abs(theta - start[k]) * r, inf))
    neighbours = np.maximum.reduce([t[np.clip(j0 + s, 0, count - 1)] for s in (-1, 0, 1)])
    rim_x, rim_y = np.abs(points[:, 0]) * radius / r, np.abs(points[:, 1]) * radius / r
    in_column = (r >= radius - tol) & (r <= radius + neighbours + tol)
    terms.append(np.where(in_column & (rim_y <= half + tol), np.abs(rim_x - half) * r / radius, inf))
    terms.append(np.where(in_column & (rim_x <= half + tol), np.abs(rim_y - half) * r / radius, inf))
    residual = np.minimum.reduce(terms)
    outside = int(np.count_nonzero((rim_x > half + tol) | (rim_y > half + tol)
                                   | (r < radius - tol) | (r > radius + t.max() + tol)))
    return {"vertices": n, "triangles": int(len(triangles)), "edges": edges_unique,
            "euler_characteristic": n - edges_unique + len(triangles),
            "duplicated_directed_edges": duplicated, "unmatched_directed_edges": unmatched,
            "closed_and_oriented": duplicated == 0 and unmatched == 0,
            "min_triangle_area_mm2": float(areas.min()), "zero_area_triangles": int(np.count_nonzero(areas < 1e-12)),
            "volume_mm3": volume, "outward": volume > 0, "surface_area_mm2": float(areas.sum()),
            "max_vertex_surface_residual_mm": float(residual.max()), "vertices_outside_footprint": outside,
            "vertex_tolerance_mm": tol,
            "design_frame_bounds_mm": {"min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()}}


def read_3mf_mesh(path):
    """Vertices and triangles of the single mesh object in a 3MF written by write_3mf."""
    import numpy as np
    with zipfile.ZipFile(path) as package:
        model = package.read("3D/3dmodel.model").decode("utf-8")
    points = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"/>', model), dtype=np.float64)
    triangles = np.array(re.findall(r'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"/>', model), dtype=np.int64)
    return points, triangles


def export(spec: RadomeSpec, out_dir, name: str | None = None,
           deflection_mm: float = DEFAULT_DEFLECTION_MM) -> dict:
    """Write `<name>.step`, `<name>.3mf` and `<name>.cad.json`; raise if any check fails."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

    from .step import _occ_summary, read_step_shape
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or f"{spec.design_id}-{PROFILES[spec.profile]}"
    reference = exact_volume_mm3(spec)
    reference_check = exact_volume_mm3(spec, panels=1000)
    solid = build_solid(spec)
    built = _occ_summary(solid)
    step_path = out_dir / f"{name}.step"
    threemf_path = out_dir / f"{name}.3mf"
    write_named_step(solid, step_path, name)
    reread = read_step_shape(step_path)
    seen = _occ_summary(reread)
    # Volume of the file's exact 3D geometry: a copy with trimming curves rebuilt tightly.
    trimmed = BRepBuilderAPI_Copy(reread).Shape()
    retrimmed = retrim(trimmed)
    as_read_volume, seen["volume_mm3"] = seen["volume_mm3"], _occ_summary(trimmed)["volume_mm3"]
    probe = probe_rays(reread, spec)
    step_deviation = (seen["volume_mm3"] - reference) / reference
    problems = []
    if not seen["valid"] or seen["solids"] != 1:
        problems.append("STEP re-read is not one valid solid")
    if seen["faces"] != built["faces"]:
        problems.append(f"STEP face count {built['faces']} -> {seen['faces']}")
    if abs(step_deviation) > VOLUME_TOLERANCE:
        problems.append(f"STEP volume deviates from the design integral by {step_deviation:+.3e}")
    if probe["failure_count"] or probe["ring_middles"] != spec.ring_count:
        problems.append(f"ray probe failed ({probe['failure_count']} rays)")
    points, triangles, collapsed = tessellate(reread, deflection_mm)
    mesh = check_mesh(points, triangles, spec)
    mesh["collapsed_triangles_removed"] = collapsed
    # Every chord stays within the linear deflection of its face, so the volume can differ
    # from the exact solid by at most deflection x surface area.
    mesh["volume_bound_mm3"] = deflection_mm * mesh["surface_area_mm2"]
    mesh["volume_relative_deviation"] = (mesh["volume_mm3"] - reference) / reference
    # Volume difference spread over the inner face: the mean thickness change it implies.
    mesh["mean_thickness_bias_mm"] = (mesh["volume_mm3"] - reference) / inner_area(spec)

    def mesh_problems(record, label):
        out = []
        if not record["closed_and_oriented"] or not record["outward"] or record["zero_area_triangles"]:
            out.append(f"{label} is not a closed, outward, non-degenerate surface")
        if record["max_vertex_surface_residual_mm"] > record["vertex_tolerance_mm"] or record["vertices_outside_footprint"]:
            out.append(f"{label} vertices leave the design surfaces or the footprint")
        if abs(record["volume_mm3"] - reference) > mesh["volume_bound_mm3"]:
            out.append(f"{label} volume is beyond deflection x area from the design")
        return out

    problems += mesh_problems(mesh, "3MF mesh")
    if not problems:
        z_shift = -float(points[:, 2].min())
        shifted = points.copy()
        shifted[:, 2] += z_shift
        description = (f"{spec.design_id} ({spec.profile}), revision {spec.revision_utc}. PLA radome, "
                       f"{spec.ring_count} rings, mm. Translated along z by {z_shift:.4f} mm from the "
                       f"design frame (radar at the origin) so the lowest point is at z = 0.")
        written = mesh_export.write_3mf(threemf_path, shifted, triangles, name=name, description=description,
                                        date_time=_zip_time(spec.revision_utc))
        # The file as written: 5-decimal coordinates, parsed back and checked in the design frame.
        file_points, file_triangles = read_3mf_mesh(threemf_path)
        file_points[:, 2] -= z_shift
        file_check = check_mesh(file_points, file_triangles, spec, tolerance_mm=VERTEX_TOLERANCE_MM + 1e-5)
        if len(file_triangles) != len(triangles) or len(file_points) != len(points):
            problems.append("written 3MF counts differ from the mesh")
        problems += mesh_problems(file_check, "written 3MF")
    if problems:
        step_path.unlink(missing_ok=True)
        threemf_path.unlink(missing_ok=True)
        raise RadomeCadError("; ".join(problems))
    runs = bands(spec)
    manifest = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "design": {"schema": DESIGN_SCHEMA, "id": spec.design_id, "revision_utc": spec.revision_utc,
                   "profile": spec.profile, "frequency_Hz": spec.frequency_hz, "material": spec.material,
                   "phase_correction_coefficients_rad": [0.0, 0.0, 0.0, 0.0]},
        "frame": {"units": "mm", "origin": "radar source (sphere centre)", "z_axis": "toward the on-axis target",
                  "inner_radius_mm": spec.radius_mm, "footprint_half_width_mm": spec.half_mm,
                  "cell_arc_mm": spec.arc_mm, "rim": RIM_RULE,
                  "corner_fill_rad": [spec.boundary(spec.ring_count), spec.corner_theta]},
        "rings": {"count": spec.ring_count, "merged_bands": len(runs),
                  "thickness_mm": {"min": min(spec.thickness_mm), "max": max(spec.thickness_mm)}},
        "design_volume_mm3": reference,
        "design_volume_quadrature_change": (reference - reference_check) / reference,
        "step": {"file": step_path.name, "bytes": step_path.stat().st_size, "schema": "AP214", "units": "mm",
                 "frame": "design frame", "solids": seen["solids"], "faces": seen["faces"], "valid": seen["valid"],
                 "volume_mm3": seen["volume_mm3"], "volume_relative_deviation": step_deviation,
                 "volume_note": ("validity, faces, ray probes and the mesh use the solid as OpenCASCADE reads it; the "
                                 "volume is integrated on a copy whose trimming curves were rebuilt from the exact 3D "
                                 "edges at 1e-8 mm, because the reader's own looser ones give volume_mm3_as_read"),
                 "volume_mm3_as_read": as_read_volume, "edge_uses_retrimmed": retrimmed,
                 "volume_tolerance": VOLUME_TOLERANCE, "ray_probe": probe},
        "three_mf": {"file": threemf_path.name, "bytes": threemf_path.stat().st_size, "unit": "millimeter",
                     "frame": "design frame translated along z by z_shift_mm so the lowest point is at z = 0",
                     "z_shift_mm": z_shift, "linear_deflection_mm": deflection_mm,
                     "angular_deflection_rad": DEFAULT_ANGULAR_RAD, **mesh,
                     "bounds_mm": {"min": shifted.min(axis=0).tolist(), "max": shifted.max(axis=0).tolist()},
                     "written": written,
                     "written_file_check": {key: file_check[key] for key in (
                         "vertices", "triangles", "closed_and_oriented", "outward", "zero_area_triangles",
                         "min_triangle_area_mm2", "max_vertex_surface_residual_mm", "vertices_outside_footprint",
                         "vertex_tolerance_mm", "volume_mm3")}},
        "limitations": LIMITATIONS,
    }
    (out_dir / f"{name}.cad.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _zip_time(revision_utc: str) -> tuple:
    stamp = datetime.fromisoformat(revision_utc.replace("Z", "+00:00"))
    return (stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second - stamp.second % 2)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", required=True, help="metahz.lens-radome-harp-design/1 JSON")
    parser.add_argument("--profile", default="coupling_compensated", choices=sorted(PROFILES))
    parser.add_argument("--out", required=True)
    parser.add_argument("--name")
    parser.add_argument("--deflection-mm", type=float, default=DEFAULT_DEFLECTION_MM)
    args = parser.parse_args(argv)
    manifest = export(spec_from_design(args.design, args.profile), args.out, args.name, args.deflection_mm)
    print(json.dumps({"step": manifest["step"]["file"], "step_bytes": manifest["step"]["bytes"],
                      "faces": manifest["step"]["faces"], "three_mf": manifest["three_mf"]["file"],
                      "three_mf_bytes": manifest["three_mf"]["bytes"],
                      "triangles": manifest["three_mf"]["triangles"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
