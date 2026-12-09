"""Closed, no-launch physical contract for an independent PLA scattering reference.

This compiler confers no native solve authority. The canonical HFSS controller
must continue to reject this family until its port-free native lifecycle exists.
"""
from __future__ import annotations
import copy
import math

FAMILY = "finite_dielectric_plane_wave"
PITCH_MM = 299792458.0 / 60e9 * 1000 / 4
PROBES_MM = ((0,0,-1),(0,0,3.5),(0,0,5),(.75,0,3.5),(-.75,0,3.5),(0,.75,3.5),(0,-.75,3.5))
REFINEMENTS = {"coarse": (.2,5.), "fine": (.15,5.), "finer": (.1,5.), "exterior": (.1,7.5), "coarse_exterior": (.2,7.5), "fine_vacuum": (.15,5.), "fine_vacuum_intermediate": (.15,5.)}
REGION_LENGTHS_MM = {"fine_vacuum": .5, "fine_vacuum_intermediate": 1.0}
NATIVE_BLOCKERS = (
    "No admitted finite_dielectric_plane_wave canonical solve purpose",
    "Port-free MaxDeltaE native solve/readback is not qualified for this family",
    "Incident-wave phase origin, amplitude and total/scattered E/H export require native qualification",
    "Finite-scatterer closed-surface flux and absorption export require native qualification",
    "Protected-session isolated execution is currently restricted to antenna_scene",
)

def build_reference(request):
    """Compile only this frozen physical case; no arbitrary geometry admission."""
    if not isinstance(request, dict) or set(request) != {"case", "refinement"}:
        raise ValueError("Exact case and refinement fields required")
    if request["case"] != "pla_2x2_60ghz_v1" or request["refinement"] not in REFINEMENTS:
        raise ValueError("Unknown frozen reference case or refinement")
    max_edge, clearance = REFINEMENTS[request["refinement"]]
    cells = []
    for j in range(2):
        for i in range(2):
            cells.append({"id": f"cell_{i}_{j}", "origin_mm": [(i-1)*PITCH_MM,(j-1)*PITCH_MM,0.],
                          "size_mm": [PITCH_MM,PITCH_MM,(1.,1.5,2.,2.5)[2*j+i]]})
    return {"schema":"metaclaw.finite-dielectric-plane-wave-reference/1", "family":FAMILY,
        "request":copy.deepcopy(request), "frequency_hz":60e9,
        "cells":cells, "material":{"epsilon_r":2.57,"tan_delta":.015,"mu_r":1.,"assumed_not_measured":True},
        "background":"vacuum", "union_touching_same_material":True,
        "source":{"kind":"plane_wave","direction":[0.,0.,1.],"E_origin_V_m":[1.,0.,0.],
                  "H_origin_A_m":[0.,1/376.730313668,0.],"phase_origin_mm":[0.,0.,0.],"time_convention":"exp(+i omega t)"},
        "domain_bounds_mm":[[-PITCH_MM-clearance,-PITCH_MM-clearance,-clearance],
                            [PITCH_MM+clearance,PITCH_MM+clearance,2.5+clearance]],
        "boundary":{"kind":"open","periodic":False,"clearance_mm":clearance,"native_boundary_type":None},
        "mesh":{**({"region_max_edge_mm":REGION_LENGTHS_MM[request["refinement"]]} if request["refinement"] in REGION_LENGTHS_MM else {}),"max_cell_edge_mm":max_edge,"max_delta_energy":.005,"min_passes":3,"min_converged_passes":2,"max_passes":12},
        "output":{"probes_mm":[list(p) for p in PROBES_MM],"components":["Ex","Ey","Ez","Hx","Hy","Hz"],
                  "complex":True,"field":"total","phase_alignment_fit_allowed":False},
        "convergence_gate":{"relative_complex_probe_change_max":.01,"incident_norm_floor":.05,
                            "closed_surface_power_residual_max":.01},
        "execution":{"native_admitted":False,"launch_permitted":False,"solve_performed":False,"blockers":list(NATIVE_BLOCKERS)}}

def validate_reference(record):
    """Rebuild from closed input; reject edits, NaNs and extra fields recursively."""
    if not isinstance(record,dict):
        raise ValueError("Reference must be a mapping")
    expected=build_reference(record.get("request"))
    def equal(a,b):
        if type(a) is not type(b): return False
        if isinstance(a,dict): return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,list): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        if isinstance(a,float): return math.isfinite(a) and a==b
        return a==b
    if not equal(record,expected):
        raise ValueError("Reference differs from the exact frozen physical construction")
    return True
