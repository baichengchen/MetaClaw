"""Strict web adapter for dimension-bound parallel-coupled microstrip design.

This adapter returns the existing geometry/response export schemas. It never
launches a solver, accepts client-supplied geometry, or substitutes a coupling
matrix response for the generated copper network.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from metaclaw_core.yaml_io import dumps
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .export import geometry_svg, write_dxf
from .planar_coupled import analyze_sections, coupled_line_modal, synthesize_planar_bandpass


TECHNOLOGY = "microstrip_parallel_coupled"
GEOMETRY_SCHEMA = "metaclaw.planar-coupled-geometry/1.0"


def _plain_data(value):
    """Project only this numerical adapter's declared scalar/container types."""
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_data(item) for item in value]
    return value
DEFAULT_PLA_WEB_SPEC = {
    "technology": TECHNOLOGY, "topology": "parallel_coupled",
    "f1_hz": 2.4e9, "f2_hz": 2.5e9, "order": 3, "ripple_db": .1,
    "z0": 50., "tx_zeros": [],
    "substrate": {"name": "PLA (nominal)", "er": 2.7, "h_mm": 1.,
                  "tand": .009, "metal_thickness_um": 60.},
}


def _real(name: str, value: Any, *, zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(number) or (number < 0 if zero else number <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return number


def validate_planar_web_spec(raw_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate only implemented fields; preserve exact band edges and units."""
    if not isinstance(raw_spec, Mapping):
        raise ValueError("spec must be an object")
    allowed = {"technology", "topology", "f1_hz", "f2_hz", "f0_hz", "bw_hz",
               "order", "ripple_db", "return_loss_db", "z0", "substrate", "tx_zeros"}
    unknown = sorted(set(raw_spec) - allowed)
    if unknown:
        raise ValueError("Unsupported coupled-line field(s): " + ", ".join(map(str, unknown)))
    if raw_spec.get("technology") != TECHNOLOGY:
        raise ValueError(f"technology must be '{TECHNOLOGY}'")
    if raw_spec.get("topology", "parallel_coupled") != "parallel_coupled":
        raise ValueError("coupled-line design requires topology 'parallel_coupled'")
    order = raw_spec.get("order", 3)
    if isinstance(order, bool) or not isinstance(order, int) or order != 3:
        raise ValueError("coupled-line web design supports exactly order 3")
    zeros = raw_spec.get("tx_zeros", [])
    if not isinstance(zeros, list) or zeros:
        raise ValueError("coupled-line design supports an empty tx_zeros list only")
    explicit = "f1_hz" in raw_spec or "f2_hz" in raw_spec
    centered = "f0_hz" in raw_spec or "bw_hz" in raw_spec
    if explicit:
        if "f1_hz" not in raw_spec or "f2_hz" not in raw_spec:
            raise ValueError("provide both f1_hz and f2_hz")
        f1, f2 = (_real(k, raw_spec[k]) for k in ("f1_hz", "f2_hz"))
    elif centered:
        if "f0_hz" not in raw_spec or "bw_hz" not in raw_spec:
            raise ValueError("provide both f0_hz and bw_hz")
        f0, bw = (_real(k, raw_spec[k]) for k in ("f0_hz", "bw_hz"))
        half_span = math.hypot(f0, bw/2)
        f1, f2 = half_span-bw/2, half_span+bw/2
    else:
        f1, f2 = 2.4e9, 2.5e9
    if f2 <= f1:
        raise ValueError("f2_hz must exceed f1_hz")
    f0, bw = _real("geometric center",math.sqrt(f1)*math.sqrt(f2)), f2-f1
    if explicit and centered:
        if "f0_hz" not in raw_spec or "bw_hz" not in raw_spec:
            raise ValueError("provide both f0_hz and bw_hz when supplying a redundant center definition")
        if not math.isclose(_real("f0_hz",raw_spec["f0_hz"]),f0,rel_tol=1e-10) or not math.isclose(_real("bw_hz",raw_spec["bw_hz"]),bw,rel_tol=1e-10):
            raise ValueError("band edges disagree with geometric center f0_hz or bw_hz")
    if bw/f0 > .2:
        raise ValueError("coupled-line design requires fractional bandwidth <= 0.2")
    ripple = _real("ripple_db",raw_spec.get("ripple_db",.1))
    if "return_loss_db" in raw_spec:
        requested_rl = _real("return_loss_db",raw_spec["return_loss_db"])
        derived_ripple = -10/math.log(10)*math.log1p(-10**(-requested_rl/10))
        if "ripple_db" in raw_spec and not math.isclose(ripple,derived_ripple,rel_tol=1e-8,abs_tol=1e-10):
            raise ValueError("ripple_db and return_loss_db specify different ideal Chebyshev seeds")
        ripple = derived_ripple
    if not 1e-6 <= ripple <= 60:
        raise ValueError("ideal seed requires 1e-6 <= ripple_db <= 60")
    rl = -10/math.log(10)*math.log(-math.expm1(-ripple*math.log(10)/10))
    sub = raw_spec.get("substrate", DEFAULT_PLA_WEB_SPEC["substrate"])
    if not isinstance(sub, Mapping):
        raise ValueError("substrate must be an object")
    unknown_sub = sorted(set(sub)-set(DEFAULT_PLA_WEB_SPEC["substrate"]))
    if unknown_sub:
        raise ValueError("Unsupported substrate field(s): " + ", ".join(map(str,unknown_sub)))
    missing = {"er", "h_mm", "tand", "metal_thickness_um"}-set(sub)
    if missing:
        raise ValueError("substrate requires explicit " + ", ".join(sorted(missing)))
    substrate = {k:_real("substrate."+k,sub[k],zero=k=="tand")
                 for k in ("er", "h_mm", "tand", "metal_thickness_um")}
    name = sub.get("name","Custom nominal substrate")
    if not isinstance(name,str) or not name.strip() or len(name)>120:
        raise ValueError("substrate.name must be a nonempty string of at most 120 characters")
    substrate["name"] = name.strip()
    if not 1 < substrate["er"] <= 10 or substrate["tand"] > .2:
        raise ValueError("coupled-line substrate requires 1 < er <= 10 and 0 <= tand <= 0.2")
    z0 = _real("z0",raw_spec.get("z0",50.))
    if not 10 <= z0 <= 200:
        raise ValueError("coupled-line web reference impedance requires 10 <= z0 <= 200 ohms")
    return dict(technology=TECHNOLOGY,topology="parallel_coupled",order=3,
                f1_hz=f1,f2_hz=f2,f0_hz=f0,bw_hz=bw,ripple_db=ripple,
                return_loss_db=rl,z0=z0,substrate=substrate,tx_zeros=[])


def _geometry(sections: Sequence[dict[str,float]], cfg: dict[str,Any]) -> dict[str,Any]:
    """Convert actual coupled dimensions to staggered copper rectangles."""
    x = 3.
    y = 3.+sections[0]["width_mm"]/2
    shapes = []
    ports = [dict(id="P1",edge="west",x_mm=x,y_mm=y,width_mm=sections[0]["width_mm"])]
    nets: dict[str,list[str]] = {"feed_in":[],"res1":[],"res2":[],"res3":[],"feed_out":[]}
    for index, section in enumerate(sections):
        w,g,length = (section[k] for k in ("width_mm","gap_mm","length_mm"))
        for side, center, net in (("lower",y,"feed_in" if index==0 else f"res{index}"),
                                   ("upper",y+w+g,"feed_out" if index==3 else f"res{index+1}")):
            shape_id=f"section{index+1}_{side}"
            nets[net].append(shape_id)
            shapes.append(dict(id=shape_id,type="polygon",layer="top",net=net,
                               points_mm=[[x,center-w/2],[x+length,center-w/2],
                                          [x+length,center+w/2],[x,center+w/2]]))
        x += length
        y += w+g
    ports.append(dict(id="P2",edge="east",x_mm=x,y_mm=y,width_mm=sections[-1]["width_mm"]))
    width,height=x+3.,max(p[1] for shape in shapes for p in shape["points_mm"])+3.
    return dict(schema=GEOMETRY_SCHEMA,units="mm",substrate=dict(cfg["substrate"]),
                board=dict(w_mm=width,l_mm=height),bbox_mm=[0.,0.,width,height],shapes=shapes,
                polygons=shapes,ports=ports,sections=sections,
                resonators=[dict(id=f"res{i}",shape_ids=nets[f"res{i}"]) for i in range(1,4)],
                feedlines=[dict(id=key,shape_ids=nets[key]) for key in ("feed_in","feed_out")],
                ground=dict(layer="bottom",continuous=True,extent="full board",
                            points_mm=[[0.,0.],[width,0.],[width,height],[0.,height]]),
                meta=dict(f0_hz=cfg["f0_hz"],bw_hz=cfg["bw_hz"],f1_hz=cfg["f1_hz"],f2_hz=cfg["f2_hz"],
                          z0=cfg["z0"],technology=TECHNOLOGY,
                          notes="Three-resonator parallel-coupled microstrip; nominal reduced-order circuit model",
                          port_reference="Exposed copper ends; no added connector or feed extension"))


def _response_payload(result: dict[str,Any], cfg: dict[str,Any], label: str) -> dict[str,Any]:
    s=result["s"]
    payload=dict(f_hz=result["f_hz"].tolist(),z0=cfg["z0"],z0_ohm=cfg["z0"],
                 f1_hz=cfg["f1_hz"],f2_hz=cfg["f2_hz"],model_scope=label,
                 dimensions_bound=True)
    for name,i,j in (("s11",0,0),("s21",1,0),("s12",0,1),("s22",1,1)):
        values=s[:,i,j]
        payload[name+"_db"]=(20*np.log10(np.maximum(np.abs(values),1e-30))).tolist()
        payload[name+"_re"]=values.real.tolist()
        payload[name+"_im"]=values.imag.tolist()
    return payload


def design_planar_web(raw_spec: Mapping[str,Any], *, parse_log: Sequence[str] = ()) -> dict[str,Any]:
    """Fresh bounded synthesis and geometry-bound curves for /api/filter/design.

    ``success`` denotes completion. ``planar.acceptance.accepted`` alone says
    whether the separately declared sampled nominal demonstration mask passed.
    No response is cached and no native solver is involved.
    """
    cfg=validate_planar_web_spec(raw_spec)
    sub=cfg["substrate"]
    args=dict(f1_hz=cfg["f1_hz"],f2_hz=cfg["f2_hz"],order=cfg["order"],
              ripple_db=cfg["ripple_db"],z0_ohm=cfg["z0"],er=sub["er"],
              h_m=sub["h_mm"]*1e-3,t_m=sub["metal_thickness_um"]*1e-6,tan_delta=sub["tand"])
    design=synthesize_planar_bandpass(**args,max_nfev=160,max_seconds=30.,require_thickness_domain=True)
    f0,bw=cfg["f0_hz"],cfg["bw_hz"]
    grid=np.unique(np.r_[np.linspace(max(f0-3.5*bw,.1*f0),f0+3.5*bw,301),
                         np.linspace(cfg["f1_hz"],cfg["f2_hz"],1601),f0])
    analysis_args={k:args[k] for k in ("z0_ohm","er","h_m","t_m","tan_delta")}
    realized=analyze_sections(design["sections"],grid,**analysis_args)
    analysis_args["tan_delta"]=0.
    ideal=analyze_sections(design["sections"],grid,**analysis_args,include_conductor_loss=False)
    geometry=_geometry(design["sections"],cfg)
    status="nominal_model_mask_passed" if design["acceptance"]["accepted"] else "nominal_model_mask_not_met"
    log=list(parse_log)+[
        "Synthesized a classical three-resonator Chebyshev seed and tuned four physical coupled sections.",
        "Both response curves analyze the emitted dimensions with separate even/odd propagation; ideal disables losses only.",
        "Nominal demonstration mask: return loss >=10 dB, insertion loss <=6 dB, variation <=1 dB over the exact requested band.",
        "Result: "+status+". Local search failure is not proof of infeasibility.",
        "Material values are nominal. This quasi-static component model omits dispersion, nonlocal coupling, connectors and fabrication tolerances; hardware is unvalidated.",
    ]
    return dict(ok=True,success=True,status=status,spec=cfg,geometry=geometry,svg=geometry_svg(geometry),
                response=_response_payload(realized,cfg,"lossy physical-dimension circuit model"),
                ideal_response=_response_payload(ideal,cfg,"same physical dimensions with dielectric/conductor losses disabled"),
                planar=design,coupling_matrix=[],coupling_matrix_transversal=[],coupling_matrix_folded=[],
                couplings=None,design_log=log)


def export_planar_geometry(geometry: Mapping[str,Any], fmt: str) -> dict[str,Any]:
    """Export only self-consistent section geometry, preserving internal ports.

    This is structural export validation, not a fabrication or response claim.
    The distinct schema prevents an internal reference plane being mistaken
    for the legacy HFSS schema's board-edge ports.
    """
    if fmt not in ("yaml","dxf"):
        raise ValueError("planar geometry format must be yaml or dxf")
    if not isinstance(geometry,Mapping) or geometry.get("schema") != GEOMETRY_SCHEMA:
        raise ValueError("a planar-coupled geometry object is required")
    try:
        meta=geometry["meta"]
        cfg=validate_planar_web_spec(dict(technology=TECHNOLOGY,
            f1_hz=meta["f1_hz"],f2_hz=meta["f2_hz"],z0=meta["z0"],substrate=geometry["substrate"]))
        sections=geometry["sections"]
        if not isinstance(sections,list) or len(sections)!=4:
            raise ValueError("exactly four coupled sections are required")
        clean=[]
        sub=cfg["substrate"]
        for section in sections:
            if not isinstance(section,Mapping) or set(section)!={"width_mm","gap_mm","length_mm"}:
                raise ValueError("sections require only width_mm, gap_mm and length_mm")
            values={k:_real(k,section[k]) for k in section}
            if values["length_mm"]>299792458e3/cfg["f1_hz"]:
                raise ValueError("section length exceeds this bounded quarter-wave geometry contract")
            if values["gap_mm"]<=20*sub["metal_thickness_um"]*1e-3:
                raise ValueError("export requires gap >20 conductor thicknesses")
            coupled_line_modal(values["width_mm"]*1e-3,values["gap_mm"]*1e-3,[cfg["f0_hz"]],
                               h_m=sub["h_mm"]*1e-3,er=sub["er"],t_m=sub["metal_thickness_um"]*1e-6)
            clean.append(values)
        if clean[0]!=clean[3] or clean[1]!=clean[2]:
            raise ValueError("this geometry contract requires symmetric four-section dimensions")
        expected=_geometry(clean,cfg)
        if dumps(_plain_data(geometry),sort_keys=True)!=dumps(_plain_data(expected),sort_keys=True):
            raise ValueError("geometry polygons, ports, ground or metadata disagree with the supplied section dimensions")
    except (KeyError,TypeError,OverflowError) as exc:
        raise ValueError("invalid planar coupled geometry") from exc
    if fmt=="yaml":
        content=dumps(_plain_data(expected))
    else:
        dxf_geometry={**expected,"shapes":expected["shapes"]+[
            dict(id="bottom_ground",layer="bottom_ground",points_mm=expected["ground"]["points_mm"])]}
        with tempfile.TemporaryDirectory(prefix="metaclaw_planar_export_") as temporary:
            path=Path(temporary)/"filter_planar.dxf"
            write_dxf(str(path),dxf_geometry)
            content=path.read_text(encoding="ascii")
    return dict(ok=True,success=True,filename="filter_planar_geometry."+fmt,content=content)
