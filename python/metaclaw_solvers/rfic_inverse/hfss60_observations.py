"""Closed native HFSS volume observations; never builds physical solver bodies.

The caller owns admission, source readback, solve, deadline and Desktop lifecycle.
Convex non-model boxes are post-processing selections only. Native VolumeLossDensity
is already time averaged in W/m^3; no extra peak-to-RMS factor is applied.
"""
from pathlib import Path
import math
import re
import numpy as np

SCHEMA = "metaclaw.rfic60-native-volume-observations/1"
VOLUME_RELATIVE_TOLERANCE = 1e-6
PHASE_RELATIVE_TOLERANCE = 1e-10
LINE_REFERENCE = ("https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/"
    "Subsystems/HFSS/Content/HFSS/DefineanIntegrationLine.htm")


def _calculator_scalar(hfss, *, name, component, solution, frequency, path, backend):
    """Native line tangent/voltage integrals, with retained real scalar output."""
    path=Path(path)
    require(not path.exists(), "Native line observations are create-only")
    fields=hfss.odesign.GetModule("FieldsReporter")
    fields.CalcStack("clear")
    if component in ("Real","Imag"):
        fields.EnterQty("E");fields.CalcOp(component)
        fields.CalcOp("Tangent");fields.CalcOp("Dot")
    else:
        require(component in ("ScalarX","ScalarY","ScalarZ"), "Unreviewed native line observable")
        fields.CalcOp("Tangent");fields.CalcOp(component)
    fields.EnterLine(name);fields.CalcOp("LineValue");fields.CalcOp("Integrate")
    fields.CalculatorWrite(str(path),["Solution:=",solution],["Freq:=",f"{frequency:.17g}Hz","Phase:=","0deg"])
    _,raw=backend.read_regular_nonreparse_file(path,"Native signed line observation")
    require(0<len(raw)<=16384,"Native line scalar output exceeds finite bound")
    lines=raw.decode("ascii").strip().splitlines()
    require(lines and re.fullmatch(r"\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*",lines[-1]),
        "Native line result is not a single finite real value")
    value=float(lines[-1]);require(math.isfinite(value),"Native line result is not finite")
    fields.CalcStack("clear")
    return value,str(path)


def prepare_port_lines(hfss, scene, *, root, solution, frequency, backend, checkpoint):
    """Postsolve non-model diagnostic lines from the already frozen terminal paths.

    An independent native integral of the unit tangent proves the path direction;
    unordered native endpoint readback alone would not establish its sign.
    """
    editor=hfss.odesign.SetActiveEditor("3D Modeler")
    require(editor.GetModelUnits()=="um","Native voltage paths require micrometre model units")
    before={group:list(editor.GetObjectsInGroup(group)) for group in ("Solids","Sheets","Lines")}
    rows=[];files=[]
    for index,port in enumerate(scene["ports"]):
        checkpoint();points=np.asarray(port["integration_line_um"],float)
        require(points.shape==(2,3) and np.isfinite(points).all() and np.linalg.norm(points[1]-points[0])>0,
            "Finite signed canonical terminal line required")
        name=f"MCRFIC60_VLINE_{index}"
        require(all(name not in names for names in before.values()),"Native voltage path already exists")
        created=hfss.modeler.create_polyline(points.tolist(),segment_type="Line",cover_surface=False,
            close_surface=False,name=name,non_model=True)
        require(created is not False and created.name==name and _model(editor,name) is False,
            "Native voltage path identity/model flag differs")
        vertices=list(editor.GetVertexIDsFromObject(name))
        actual=np.asarray([editor.GetVertexPosition(v) for v in vertices],float)
        edges=list(editor.GetEdgeIDsFromObject(name))
        require(actual.shape==(2,3) and np.isfinite(actual).all() and len(edges)==1
            and (np.allclose(actual,points,rtol=0,atol=1e-8) or np.allclose(actual[::-1],points,rtol=0,atol=1e-8))
            and math.isclose(float(editor.GetEdgeLength(edges[0])),float(np.linalg.norm(points[1]-points[0])),rel_tol=1e-10,abs_tol=1e-8),
            "Native voltage path geometry differs")
        tangent=[]
        for axis in "XYZ":
            checkpoint()
            value,path=_calculator_scalar(hfss,name=name,component="Scalar"+axis,solution=solution,
                frequency=frequency,path=Path(root)/(name+"_tangent_"+axis+".fld"),backend=backend)
            tangent.append(value);files.append(path)
        delta=(points[1]-points[0])*1e-6
        require(np.allclose(tangent,delta,rtol=1e-8,atol=1e-15),
            "Native signed tangent integral differs from negative-to-positive canonical path")
        rows.append({"port_id":port["id"],"native_name":name,"integration_line_um":points.tolist(),
            "native_model_flag":False,"native_tangent_integral_m":tangent,
            "canonical_voltage_from_native_line_integral":-1})
    after={group:list(editor.GetObjectsInGroup(group)) for group in before}
    require(all(after[g]==before[g] for g in ("Solids","Sheets"))
        and set(after["Lines"])==set(before["Lines"])|{row["native_name"] for row in rows},
        "Non-model voltage observations altered physical geometry roster")
    path=Path(root)/"port-line-readback.yaml"
    backend.write_json_create_once(path,{"candidate_id":scene["candidate_id"],"ports":rows,
        "official_reference":LINE_REFERENCE,"physical_solid_sheet_rosters_unchanged":True,
        "canonical_definition":"V_positive_minus_negative = -integral_negative_to_positive_E_dot_dl",
        "native_modal_definition":"V_modal = +integral_integration_line_E_dot_dl"})
    return rows,files+[str(path)]


def export_port_voltages(hfss, rows, *, root, label, solution, frequency, backend, checkpoint):
    values=[];files=[]
    for row in rows:
        parts=[]
        for part in ("Real","Imag"):
            checkpoint()
            value,path=_calculator_scalar(hfss,name=row["native_name"],component=part,
                solution=solution,frequency=frequency,
                path=Path(root)/(label+"_"+row["native_name"]+"_"+part+".fld"),backend=backend)
            parts.append(value);files.append(path)
        values.append(complex(*parts))
    native=np.asarray(values)
    record={"case":label,"port_ids":[row["port_id"] for row in rows],
        "integral_E_dot_dl_native_peak":{"real":native.real.tolist(),"imag":native.imag.tolist()},
        "canonical_voltage_rms":{"real":(-native/math.sqrt(2)).real.tolist(),
                                 "imag":(-native/math.sqrt(2)).imag.tolist()},
        "conversion":"negative-to-positive path; canonical voltage is minus integral; peak divided by sqrt(2) once",
        "independent_terminal_current_verified":False,"scientific_validation_verified":False}
    path=Path(root)/(label+"-port-voltage.yaml");backend.write_json_create_once(path,record)
    return record,files+[str(path)]


def validate_voltage_paths(value, scene, roster):
    require(isinstance(value, dict) and set(value)=={"schema","candidate_id","paths"}
        and value["schema"]=="metaclaw.rfic60-native-interior-voltage-paths/1"
        and value["candidate_id"]==scene["candidate_id"], "Closed interior voltage-path candidate/schema required")
    require(isinstance(roster,dict), "Interior voltage paths require exact native point observations")
    indices={name:i for i,name in enumerate(roster["point_ids"])}
    bodies={body["object_id"]:body for body in scene["numerical_geometry"]["conductors"]}
    paths=value["paths"]
    require(isinstance(paths,list) and 0<len(paths)<=48, "Finite interior voltage paths required")
    seen=set();nodes,weights=np.polynomial.legendre.leggauss(6)
    for path in paths:
        require(isinstance(path,dict) and set(path)=={"object_id","axis","point_ids","vector_weights_m"},
            "Closed interior voltage-path geometry required")
        key=(path["object_id"],path["axis"])
        require(all(isinstance(item,str) for item in key) and key not in seen and key[0] in bodies and key[1] in "xyz" and len(key[1])==1,
            "Unique actual conductor/axis required for interior voltage path")
        seen.add(key);body=bodies[key[0]];xy=np.asarray(body["outer_um"],float)
        require(not body["holes_um"] and xy.shape==(4,2)
            and len(set(xy[:,0]))==len(set(xy[:,1]))==2,"Interior voltage path requires the reviewed rectangular electrode")
        low=np.r_[xy.min(axis=0),body["z_min_um"]]*1e-6
        high=np.r_[xy.max(axis=0),body["z_min_um"]+body["thickness_um"]]*1e-6
        axis="xyz".index(key[1]);a=(low+high)/2;b=a.copy()
        a[axis]=(3*low[axis]+high[axis])/4;b[axis]=(low[axis]+3*high[axis])/4
        delta=b-a;expected=a[None]+(nodes[:,None]+1)*delta[None]/2
        ids=path["point_ids"]
        require(isinstance(ids,list) and len(ids)==6 and len(set(ids))==6 and all(i in indices for i in ids),
            "Exact six native interior path samples required")
        actual=np.asarray([roster["points_m"][indices[i]] for i in ids])
        require(not np.iscomplexobj(path["vector_weights_m"]),"Real physical path weights required")
        actual_weights=np.asarray(path["vector_weights_m"],float)
        require(actual_weights.shape==(6,3) and np.isfinite(actual_weights).all()
            and np.allclose(actual,expected,rtol=0,atol=1e-15)
            and np.allclose(actual_weights,weights[:,None]*delta[None]/2,rtol=0,atol=1e-15),
            "Interior voltage path differs from original central-half six-point Gauss geometry")
    return value


def interior_voltage_drops(native_peak_e, point_ids, grid_count, paths):
    """Documented v242 peak-to-RMS conversion once, preserving complex signs/phases."""
    fields=np.asarray(native_peak_e,complex)
    require(fields.ndim>=2 and fields.shape[-1]==3 and np.isfinite(fields).all(), "Finite complex native E required")
    require(type(grid_count) is int and grid_count>=0 and fields.shape[-2]==grid_count+len(point_ids),
        "Native field and observation roster counts differ")
    index={name:grid_count+i for i,name in enumerate(point_ids)}
    require(len(index)==len(point_ids), "Native point identities must be unique")
    values=[]
    for path in paths:
        require(isinstance(path.get("point_ids"),list) and len(path["point_ids"])==6
            and len(set(path["point_ids"]))==6 and all(i in index for i in path["point_ids"]),
            "Six unique retained native path samples required")
        require(not np.iscomplexobj(path["vector_weights_m"]), "Real physical path weights required")
        weights=np.asarray(path["vector_weights_m"],float)
        require(weights.shape==(6,3) and np.isfinite(weights).all(), "Finite physical path weights required")
        selection=[index[i] for i in path["point_ids"]]
        # ∆V = -∫E·dl. The native fields are peak phasors; scalar loss outputs
        # have a different convention and never enter this conversion.
        values.append(-np.sum(fields[...,selection,:]*weights,axis=(-2,-1))/math.sqrt(2))
    require(values, "Interior voltage path roster is empty")
    return np.stack(values,axis=-1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(value, scene):
    require(isinstance(value, dict) and set(value) == {"schema", "candidate_id", "quantity", "regions"}
        and value["schema"] == SCHEMA and value["candidate_id"] == scene["candidate_id"],
        "Native volume observation candidate/schema differs")
    require(value["quantity"] == "VolumeLossDensity", "Only the reviewed native time-average loss quantity is admitted")
    regions = value["regions"]
    require(isinstance(regions, list) and 0 < len(regions) <= 16, "Finite nonempty native ROI roster required")
    domain = np.asarray(scene["domain"]["bounds_um"], float)
    names = set()
    for row in regions:
        require(isinstance(row, dict) and set(row) == {"id", "bounds_um"}, "Closed native ROI geometry required")
        name = row["id"]
        require(isinstance(name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", name)
            and name not in names, "Unique safe native ROI names required")
        names.add(name)
        require(not np.iscomplexobj(row["bounds_um"]), "Real physical ROI bounds required")
        bounds = np.asarray(row["bounds_um"], float)
        require(bounds.shape == (6,) and np.isfinite(bounds).all() and np.all(bounds[:3] < bounds[3:]),
            "Finite positive ROI volume required")
        require(np.all(bounds[:3] > domain[:3]) and np.all(bounds[3:] < domain[3:]),
            "Native ROI must lie strictly inside the fully meshed physical domain")
        cut = scene["partition"].get("bn", {}).get("exclusion_volume")
        if cut is not None:
            excluded = np.asarray(cut["bounds_um"], float)
            require(not np.all(np.minimum(bounds[3:], excluded[3:]) > np.maximum(bounds[:3], excluded[:3])),
                "Native ROI may not include compact-owned unqualified interior")
    return value


def _model(editor, name):
    value = editor.GetPropertyValue("Geometry3DAttributeTab", name, "Model")
    require(value in (True, False, "true", "false", "True", "False"), "Native Model property unavailable")
    return value is True or value in ("true", "True")


def prepare_regions(hfss, value, *, root, backend, checkpoint):
    """Create exact non-model boxes using native flags from their first creation."""
    editor = hfss.odesign.SetActiveEditor("3D Modeler")
    require(editor.GetModelUnits() == "um", "Native ROI geometry requires the reviewed micrometre model")
    before = list(editor.GetObjectsInGroup("Solids"))
    physical_before = {name for name in before if _model(editor, name)}
    names, rows = [], []
    for roi in value["regions"]:
        checkpoint()
        name = "MCRFIC60_ROI_" + roi["id"]
        require(name not in before and name not in names, "Native ROI destination already exists")
        bounds = np.asarray(roi["bounds_um"], float)
        params = ["NAME:BoxParameters"]
        for axis, coordinate, size in zip("XYZ", bounds[:3], bounds[3:]-bounds[:3]):
            params.extend([axis+"Position:=", f"{coordinate:.17g}um", axis+"Size:=", f"{size:.17g}um"])
        # PyAEDT 1.0.1 create_box(non_model=True) does not set that flag at initial
        # native construction. Direct reviewed attributes avoid any transient
        # physical body that could invalidate the retained solution.
        attrs = ["NAME:Attributes", "Name:=", name, "Flags:=", "NonModel#",
            "PartCoordinateSystem:=", "Global", "MaterialValue:=", '"vacuum"', "SolveInside:=", False]
        require(editor.CreateBox(params, attrs) == name, "Native ROI CreateBox identity differs")
        require(_model(editor, name) is False, "Native ROI unexpectedly participates in the physical model")
        actual = np.asarray(editor.GetObjectBoundingBox(name), float)
        require(actual.shape == (6,) and np.isfinite(actual).all()
            and np.allclose(actual, bounds, rtol=0, atol=1e-8), "Native ROI bounds differ from the frozen physical surface")
        names.append(name)
        rows.append({"id": roi["id"], "native_name": name, "native_bounds_um": actual.tolist(),
            "native_model_flag": False, "expected_volume_m3": float(np.prod((bounds[3:]-bounds[:3])*1e-6))})
    after = list(editor.GetObjectsInGroup("Solids"))
    require(set(after) == set(before) | set(names) and len(after) == len(before)+len(names),
        "Native ROI operation altered the solid roster")
    require({name for name in after if _model(editor, name)} == physical_before,
        "Native ROI operation altered the physical model roster")
    record = {"schema":"metaclaw.rfic60-native-roi-readback/1", "candidate_id":value["candidate_id"],
        "regions":rows, "physical_solid_roster_unchanged":True, "native_volume_integral_pending":True,
        "scientific_validation_verified":False}
    path = Path(root)/"volume-roi-readback.yaml"
    backend.write_json_create_once(path, record)
    return rows, str(path)


def _scalar(hfss, *, name, quantity, phase, solution, frequency, path, backend):
    """Retain raw native scalar output; fail on missing, nonfinite or ambiguous values."""
    path = Path(path)
    require(not path.exists(), "Native scalar observations are create-only")
    fields = hfss.odesign.GetModule("FieldsReporter")
    fields.CalcStack("clear")
    if quantity == "unity":
        fields.EnterScalar(1.)
    else:
        require(quantity == "VolumeLossDensity", "Unreviewed native scalar quantity")
        fields.EnterQty("VolumeLossDensity")
    fields.EnterVol(name)
    fields.CalcOp("Integrate")
    fields.CalculatorWrite(str(path), ["Solution:=", solution], ["Freq:=", f"{frequency:.17g}Hz", "Phase:=", phase])
    _, raw = backend.read_regular_nonreparse_file(path, "Native scalar volume observation")
    require(0 < len(raw) <= 16384, "Native scalar volume output exceeds finite bound")
    lines = raw.decode("ascii").strip().splitlines()
    require(lines and re.fullmatch(r"\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*", lines[-1]),
        "Native scalar result is missing or is not a single real numeric value")
    value = float(lines[-1])
    require(math.isfinite(value), "Native scalar result is not finite")
    fields.CalcStack("clear")
    return value, str(path)


def export_case(hfss, regions, *, root, label, solution, frequency, backend, checkpoint):
    """Native geometry-volume calibration and time-average W for the active source."""
    files, values = [], []
    for row in regions:
        checkpoint()
        stem = Path(root)/(label+"_"+row["id"])
        volume, path = _scalar(hfss, name=row["native_name"], quantity="unity", phase="0deg",
            solution=solution, frequency=frequency, path=str(stem)+"_volume.fld", backend=backend)
        files.append(path)
        expected = row["expected_volume_m3"]
        require(volume > 0 and abs(volume-expected)/expected <= VOLUME_RELATIVE_TOLERANCE,
            "Native unity integral does not cover the exact physical ROI volume in SI units")
        losses = []
        for phase in ("0deg", "90deg"):
            checkpoint()
            loss, path = _scalar(hfss, name=row["native_name"], quantity="VolumeLossDensity", phase=phase,
                solution=solution, frequency=frequency, path=str(stem)+"_loss_"+phase+".fld", backend=backend)
            require(loss >= 0, "Native passive volume loss is negative")
            losses.append(loss); files.append(path)
        require(abs(losses[0]-losses[1]) <= PHASE_RELATIVE_TOLERANCE*max(losses),
            "Native time-average loss unexpectedly depends on the field display phase")
        values.append({"id":row["id"], "native_volume_m3":volume, "expected_volume_m3":expected,
            "native_volume_relative_error":abs(volume-expected)/expected,
            "time_average_loss_W":losses[0], "phase90_time_average_loss_W":losses[1]})
    require(any(row["time_average_loss_W"] > 0 for row in values),
        "All native loss regions returned zero; material/field coverage is not admitted")
    record = {"schema":"metaclaw.rfic60-native-volume-case/1", "case":label, "frequency_hz":frequency,
        "quantity":"VolumeLossDensity", "native_density_convention":"time_average_W_per_m3",
        "additional_peak_to_rms_scale_applied":False, "regions":values,
        "scientific_validation_verified":False}
    path = Path(root)/(label+"-volume-observations.yaml")
    backend.write_json_create_once(path, record); files.append(str(path))
    return record, files
