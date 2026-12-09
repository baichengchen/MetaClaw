"""Reproducible numerical qualification runs for the flexible surface backend.

Run via the configured CPython 3.11 interpreter. Receipts and arrays are written
only under the caller's output directory; failed numerical gates are retained.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
from scipy.spatial import ConvexHull
from scipy.special import spherical_jn, spherical_yn

from .surface import (C0, compile_surface, solve_surface, solve_pec_mesh,
                      solve_dielectric_scattering, SurfaceSolution)


PROBES_M = np.asarray([[.013, .007, .012], [-.023, .009, .018], [.031, -.008, -.016],
                       [.001, .003, .009], [-.011, -.013, .029], [.019, -.018, -.022]])


def publish_json(path,record,*,clock=time.monotonic,sleep=time.sleep):
    """Retain the previous complete record through brief Windows readers."""
    path=Path(path);temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
        deadline=clock()+1.
        while True:
            try:
                temporary.replace(path)
                return
            except PermissionError as exc:
                remaining=deadline-clock()
                if os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33) or remaining<=0:raise
                sleep(min(.01,remaining))
    finally:
        if temporary.exists():temporary.unlink()


def sphere_mesh(radius_m: float = .01, refinement: int = 1) -> tuple[np.ndarray, np.ndarray]:
    golden = (1+np.sqrt(5))/2
    vertices = []
    for sign0 in (-1, 1):
        for sign1 in (-1, 1):
            vertices.extend(((0, sign0, sign1*golden), (sign0, sign1*golden, 0), (sign1*golden, 0, sign0)))
    vertices = np.asarray(vertices, float)
    vertices *= radius_m/np.linalg.norm(vertices, axis=1)[:, None]
    triangles = ConvexHull(vertices).simplices.copy()
    for t in range(len(triangles)):
        a, b, c = vertices[triangles[t]]
        if np.dot(np.cross(b-a, c-a), a+b+c) < 0:
            triangles[t] = triangles[t, ::-1]
    for _ in range(refinement):
        grown = vertices.tolist()
        midpoints: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = tuple(sorted((int(a), int(b))))
            if key not in midpoints:
                value = (vertices[a]+vertices[b])/2
                value *= radius_m/np.linalg.norm(value)
                midpoints[key] = len(grown)
                grown.append(value.tolist())
            return midpoints[key]

        faces = []
        for a, b, c in triangles:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            faces.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        vertices, triangles = np.asarray(grown), np.asarray(faces, dtype=np.int64)
    return vertices, triangles


def mie_cross_section(radius_m: float = .01, epsilon_r: float = 2.2, frequency_hz: float = 2.4e9) -> float:
    """Independent spherical-function series, not the boundary-element operator."""
    k = 2*np.pi*frequency_hz/C0
    x, m = k*radius_m, np.sqrt(epsilon_r+0j)
    ell = np.arange(1, 30)

    def psi(z):
        return z*spherical_jn(ell, z)

    def dpsi(z):
        return spherical_jn(ell, z)+z*spherical_jn(ell, z, derivative=True)

    def xi(z):
        return z*(spherical_jn(ell, z)-1j*spherical_yn(ell, z))

    def dxi(z):
        return (spherical_jn(ell, z)-1j*spherical_yn(ell, z)
                +z*(spherical_jn(ell, z, derivative=True)-1j*spherical_yn(ell, z, derivative=True)))

    a = (m*psi(m*x)*dpsi(x)-psi(x)*dpsi(m*x))/(m*psi(m*x)*dxi(x)-xi(x)*dpsi(m*x))
    b = (psi(m*x)*dpsi(x)-m*psi(x)*dpsi(m*x))/(psi(m*x)*dxi(x)-m*xi(x)*dpsi(m*x))
    return float(2*np.pi/k**2*np.sum((2*ell+1)*(abs(a)**2+abs(b)**2)))


def _complex(value: complex) -> list[float]:
    return [float(np.real(value)), float(np.imag(value))]


def summary(solution: SurfaceSolution) -> dict:
    return {"input_impedance_ohm": _complex(solution.input_impedance_ohm), "s11": _complex(solution.s11),
            "port_voltage_v": _complex(solution.port_voltage_v), "port_current_a": _complex(solution.port_current_a),
            "accepted_power_w": solution.accepted_power_w, "radiation_power_w": solution.radiation_power_w,
            "diagnostics": solution.diagnostics}


def save_solution(solution: SurfaceSolution, directory: Path, name: str) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    record = summary(solution)
    record["recorded_at"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    record["arrays_file"] = name+".npz"
    extra={}
    if solution.far_field_data is not None:
        pattern=solution.far_field_data
        extra={"far_directions":pattern['directions'],"far_solid_angle_weights_sr":pattern['solid_angle_weights_sr'],
               "far_electric_v":pattern['electric_far_v']}
        record['far_field_data']={key:pattern[key] for key in
            ('eta_ohm','angular_order','source_quadrature_order','radiated_power_w')}
    np.savez_compressed(directory/(name+".npz"), coefficients_c_a=solution.coefficients_c_a,
                        coefficients_d_a=solution.coefficients_d_a, coefficients_m_v=solution.coefficients_m_v,
                        vertices_m=solution.basis.vertices_m, triangles=solution.basis.triangles,
                        conductor_basis_indices=solution.conductor_basis_indices,
                        source_face_mask=solution.source_face_mask, points_m=solution.points_m,
                        E_v_per_m=solution.E_v_per_m, H_a_per_m=solution.H_a_per_m, valid_mask=solution.valid_mask,**extra)
    (directory/(name+".json")).write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    return record


def compare(candidate: SurfaceSolution, reference: SurfaceSolution) -> dict:
    valid = candidate.valid_mask & reference.valid_mask
    if not valid.any():
        raise ValueError("no shared valid comparison observations")
    ez = abs(candidate.input_impedance_ohm-reference.input_impedance_ohm)
    es = abs(candidate.s11-reference.s11)
    ee = np.linalg.norm(candidate.E_v_per_m[valid]-reference.E_v_per_m[valid])/np.linalg.norm(reference.E_v_per_m[valid])
    eh = np.linalg.norm(candidate.H_a_per_m[valid]-reference.H_a_per_m[valid])/np.linalg.norm(reference.H_a_per_m[valid])
    return {"complex_s11_absolute_error": float(es), "impedance_absolute_error_ohm": float(ez),
            "electric_field_relative_error": float(ee), "magnetic_field_relative_error": float(eh),
            "shared_probe_count": int(valid.sum()),
            "surface_book_mesh_policy_pass": bool(es <= .01 and ez <= .5+.01*abs(reference.input_impedance_ohm) and ee <= .02 and eh <= .02)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--curvature", type=float, default=0)
    parser.add_argument("--step", type=float, default=.02)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--mode", choices=("laminate", "sphere", "invisibility"), default="laminate")
    parser.add_argument("--refinement", type=int, default=1)
    parser.add_argument("--memory-budget-mib", type=int, default=1536)
    parser.add_argument("--method", choices=("dense", "compressed", "matrix_free"), default="dense")
    parser.add_argument("--mesh-policy", choices=("uniform", "graded", "graded_edge"), default="uniform")
    parser.add_argument("--local-refinement", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--rigid-pair-reuse", action="store_true")
    parser.add_argument("--formulation", choices=("trace", "direct_sheet"), default="direct_sheet")
    parser.add_argument("--quadrature-policy", choices=("fixed_reference", "adaptive_near"), default="fixed_reference")
    parser.add_argument("--adaptive-relative-tolerance", type=float, default=1e-4)
    parser.add_argument("--assembly-workers", type=int, default=1)
    parser.add_argument("--rigid-pair-cache-mib", type=int, default=64)
    parser.add_argument("--source-block-size", type=int, default=192)
    parser.add_argument("--angular-order", type=int, default=16)
    parser.add_argument("--relative-residual", type=float, default=1e-6)
    parser.add_argument("--gmres-restart", type=int, default=40)
    parser.add_argument("--max-iterations", type=int, default=600)
    parser.add_argument("--compression-tolerance", type=float, default=1e-8)
    parser.add_argument("--compression-block-size", type=int, default=96)
    parser.add_argument("--true-residual-method",choices=("reassembled","spooled_uncompressed"),default="reassembled")
    parser.add_argument("--operator-spool-budget-mib",type=int,default=4096)
    parser.add_argument("--preconditioner-policy",default="geometric_budget_thin_layer_v2")
    parser.add_argument("--operator-artifact",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    def progress(event):
        record={"event": "surface_progress", "curvature_m_inv": args.curvature,
                "recorded_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **event}
        latest=args.output/f"progress-q{args.curvature:+g}.json"
        publish_json(latest,record)
        print(json.dumps(record),flush=True)

    def numerical_diagnostics(event):
        record={"recorded_at":datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "curvature_m_inv":args.curvature,**event}
        path=args.output/f"preconditioner-diagnostics-q{args.curvature:+g}.json"
        publish_json(path,record)
        print(json.dumps({"event":"surface_numerical_diagnostics",**record},allow_nan=False),flush=True)

    if args.mode == "laminate":
        artifact=None
        if args.operator_artifact is not None:
            from .surface_operator_artifact import VerifiedOperatorArtifact
            artifact=VerifiedOperatorArtifact(args.operator_artifact)
        try:
            solution = solve_surface(args.curvature, PROBES_M, max_step_m=args.step, quadrature_order=args.order,
                                     memory_budget_bytes=args.memory_budget_mib*1024**2, solve_method=args.method,
                                     mesh_policy=args.mesh_policy, local_refinement=args.local_refinement,
                                     rigid_pair_reuse=args.rigid_pair_reuse, formulation=args.formulation,
                                     quadrature_policy=args.quadrature_policy, adaptive_relative_tolerance=args.adaptive_relative_tolerance,
                                     assembly_workers=args.assembly_workers, rigid_pair_cache_bytes=args.rigid_pair_cache_mib*1024**2,
                                     source_block_size=args.source_block_size, angular_order=args.angular_order,
                                     relative_residual=args.relative_residual, gmres_restart=args.gmres_restart,
                                     max_iterations=args.max_iterations,compression_tolerance=args.compression_tolerance,
                                     compression_block_size=args.compression_block_size,
                                     true_residual_method=args.true_residual_method,
                                     operator_spool_budget_bytes=args.operator_spool_budget_mib*1024**2,
                                     preconditioner_policy=args.preconditioner_policy,operator_row_source=artifact,
                                     progress=progress,diagnostic_callback=numerical_diagnostics)
        finally:
            if artifact is not None: artifact.close()
        name = f"laminate-q{args.curvature:+g}-h{args.step:g}-order{args.order}"
        record = save_solution(solution, args.output, name)
    elif args.mode == "sphere":
        result = solve_dielectric_scattering(*sphere_mesh(refinement=args.refinement), quadrature_order=args.order)
        reference = mie_cross_section()
        record = {key: value for key, value in result.items() if key not in ("basis", "coefficients_d_a", "coefficients_m_v",
            "points_m", "E_total_v_per_m", "H_total_a_per_m", "interior_mask", "field_valid_mask", "field_region")}
        error = abs(result["scattering_cross_section_m2"]-reference)/reference
        record.update({"analytical_mie_cross_section_m2": reference, "cross_section_relative_error": error,
                       "sphere_refinement": args.refinement, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")})
        (args.output/f"sphere-refine{args.refinement}-order{args.order}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    else:
        disc = compile_surface(args.curvature, args.step, mesh_policy=args.mesh_policy, local_refinement=args.local_refinement)
        contact = solve_surface(args.curvature, PROBES_M, max_step_m=args.step, epsilon_r=1.0, quadrature_order=args.order,
                               memory_budget_bytes=args.memory_budget_mib*1024**2, solve_method=args.method,
                               mesh_policy=args.mesh_policy, local_refinement=args.local_refinement,
                               rigid_pair_reuse=args.rigid_pair_reuse, formulation=args.formulation,
                               quadrature_policy=args.quadrature_policy, adaptive_relative_tolerance=args.adaptive_relative_tolerance,
                               assembly_workers=args.assembly_workers, rigid_pair_cache_bytes=args.rigid_pair_cache_mib*1024**2)
        indices = np.flatnonzero(disc.physical_face_mask)
        source = np.zeros((len(indices), 3))
        source[disc.source_face_mask[indices], 0] = 1/.002
        pec = solve_pec_mesh(disc.mesh.vertices_m, disc.mesh.triangles[indices], source, PROBES_M,
                             closed=False, quadrature_order=args.order)
        save_solution(contact, args.output, "invisible-contact")
        save_solution(pec, args.output, "invisible-pec")
        record = compare(contact, pec)
        record["recorded_at"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        (args.output/"invisibility-comparison.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
