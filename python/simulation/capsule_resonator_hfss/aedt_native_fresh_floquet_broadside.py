# Native AEDT fresh dual-Floquet builder for broadside SRR optimization.
#
# This recreates the MetaHawk v4 Floquet fixture numerically when PyAEDT cannot
# attach to the imported HFSS Modal Network template design.

if "CAPSULE_EXECUTION_ID" not in globals() or "capsule_write_record" not in globals():
    raise RuntimeError("Use the source-only native_stage.py entrypoint before native execution")
import os
import time
import traceback

OUTPUT_DIR = os.environ['METACLAW_METAGRASP_HFSS']
LOG = os.environ['METACLAW_NATIVE_LOG']

DESIGN = "amc_chessboard_paper"
SUPER_MM = 3.96
HALF_MM = SUPER_MM / 2.0
Z_BOT = -6.09226186075949
Z_TOP = 6.31226186075949
AIR_H = Z_TOP - Z_BOT
F_POINTS = 111


def log(message):
    directory = os.path.dirname(LOG)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(LOG, "a") as handle:
        handle.write("[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), message))


try:
    import ScriptEnv
except Exception:
    log("ScriptEnv import failed")
    log(traceback.format_exc())
    raise


def mm(value):
    if isinstance(value, str):
        return value
    return "%.9gmm" % float(value)


def mat(name):
    return '"%s"' % name


def create_box(editor, name, material, x, y, z, dx, dy, dz, color="(230 120 40)", transparency=0.05, solve_inside=False):
    editor.CreateBox(
        [
            "NAME:BoxParameters",
            "XPosition:=", mm(x),
            "YPosition:=", mm(y),
            "ZPosition:=", mm(z),
            "XSize:=", mm(dx),
            "YSize:=", mm(dy),
            "ZSize:=", mm(dz),
        ],
        [
            "NAME:Attributes",
            "Name:=", name,
            "Flags:=", "",
            "Color:=", color,
            "Transparency:=", transparency,
            "PartCoordinateSystem:=", "Global",
            "UDMId:=", "",
            "MaterialValue:=", mat(material),
            "SolveInside:=", bool(solve_inside),
        ],
    )


def add_material(project, name, epsr, tand):
    manager = project.GetDefinitionManager()
    args = [
        "NAME:" + name,
        "CoordinateSystemType:=", "Cartesian",
        "BulkOrSurfaceType:=", 1,
        ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
        "permittivity:=", str(epsr),
        "dielectric_loss_tangent:=", str(tand),
        "conductivity:=", "0",
    ]
    try:
        manager.AddMaterial(args)
    except Exception:
        try:
            manager.EditMaterial(name, args)
        except Exception:
            pass


def add_variables(design):
    design.ChangeProperty(
        [
            "NAME:AllTabs",
            [
                "NAME:LocalVariableTab",
                ["NAME:PropServers", "LocalVariables"],
                [
                    "NAME:NewProps",
                    ["NAME:period", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", "1.98mm"],
                    ["NAME:super", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", "2*period"],
                    ["NAME:ScanTheta", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", "0deg"],
                    ["NAME:ScanPhi", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", "0deg"],
                ],
            ],
        ]
    )


def face_at(editor, object_name, axis, target):
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    best = None
    best_err = 1e9
    for face in editor.GetFaceIDs(object_name):
        center = editor.GetFaceCenter(face)
        err = abs(float(center[idx]) - float(target))
        if err < best_err:
            best = int(face)
            best_err = err
    if best is None or best_err > 1e-4:
        raise RuntimeError("Could not find %s face at %s=%s on %s" % (object_name, axis, target, object_name))
    return best


def assign_lattice_and_ports(design, editor):
    boundary = design.GetModule("BoundarySetup")
    fid_xp = face_at(editor, "AirBox", "x", HALF_MM)
    fid_xn = face_at(editor, "AirBox", "x", -HALF_MM)
    fid_yp = face_at(editor, "AirBox", "y", HALF_MM)
    fid_yn = face_at(editor, "AirBox", "y", -HALF_MM)
    fid_top = face_at(editor, "AirBox", "z", Z_TOP)
    fid_bot = face_at(editor, "AirBox", "z", Z_BOT)
    boundary.AssignLatticePair(
        [
            "NAME:LatticeX",
            "Faces:=", [fid_xp, fid_xn],
            "ReverseV:=", False,
            "PhaseDelay:=", "UseScanAngle",
            "Phi:=", "ScanPhi",
            "Theta:=", "ScanTheta",
        ]
    )
    boundary.AssignLatticePair(
        [
            "NAME:LatticeY",
            "Faces:=", [fid_yp, fid_yn],
            "ReverseV:=", False,
            "PhaseDelay:=", "UseScanAngle",
            "Phi:=", "ScanPhi",
            "Theta:=", "ScanTheta",
        ]
    )
    for name, fid, z in (("FloqPort_top", fid_top, Z_TOP), ("FloqPort_bot", fid_bot, Z_BOT)):
        boundary.AssignFloquetPort(
            [
                "NAME:" + name,
                "Faces:=", [fid],
                "NumModes:=", 2,
                "DoDeembed:=", False,
                "DeembedDist:=", "0mm",
                "RenormalizeAllTerminals:=", True,
                [
                    "NAME:Modes",
                    ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", False, "CharImp:=", "Zpi"],
                    ["NAME:Mode2", "ModeNum:=", 2, "UseIntLine:=", False, "CharImp:=", "Zpi"],
                ],
                "ShowReporterFilter:=", True,
                "ReporterFilter:=", [True, True],
                [
                    "NAME:LatticeAVector",
                    "Coordinate System:=", "Global",
                    "Start:=", [-HALF_MM, -HALF_MM, z],
                    "End:=", [HALF_MM, -HALF_MM, z],
                ],
                [
                    "NAME:LatticeBVector",
                    "Coordinate System:=", "Global",
                    "Start:=", [-HALF_MM, -HALF_MM, z],
                    "End:=", [-HALF_MM, HALF_MM, z],
                ],
            ]
        )


def add_bar(editor, names, prefix, cx, cy, z, sx, sy, sz):
    name = "%s_%d" % (prefix, len(names))
    create_box(editor, name, "pec", cx - sx / 2.0, cy - sy / 2.0, z, sx, sy, sz, solve_inside=False)
    names.append(name)


def unite(editor, names):
    if len(names) <= 1:
        return
    editor.Unite(["NAME:Selections", "Selections:=", ",".join(names)], ["NAME:UniteParameters", "KeepOriginals:=", False])


def add_planar_srr_layer(editor, names, prefix, outer_x, outer_y, w, gap, z, t, gap_side, cx=0.0, cy=0.0):
    add_bar(editor, names, prefix, cx, cy + outer_y / 2.0 - w / 2.0, z, outer_x, w, t)
    add_bar(editor, names, prefix, cx, cy - outer_y / 2.0 + w / 2.0, z, outer_x, w, t)
    side_h = max(0.05, (outer_y - gap) / 2.0)
    continuous_x = -outer_x / 2.0 + w / 2.0 if gap_side == "right" else outer_x / 2.0 - w / 2.0
    split_x = outer_x / 2.0 - w / 2.0 if gap_side == "right" else -outer_x / 2.0 + w / 2.0
    add_bar(editor, names, prefix, cx + continuous_x, cy, z, w, outer_y, t)
    add_bar(editor, names, prefix, cx + split_x, cy + gap / 2.0 + side_h / 2.0, z, w, side_h, t)
    add_bar(editor, names, prefix, cx + split_x, cy - gap / 2.0 - side_h / 2.0, z, w, side_h, t)


def add_resonator(editor, spec):
    support_t = float(spec.get("support_t_mm", 0.20))
    create_box(editor, "pla_support", "Bambu_PLA", -HALF_MM, -HALF_MM, 0.0, SUPER_MM, SUPER_MM, support_t, "(120 180 255)", 0.55, True)
    outer_x = float(spec.get("outer_x_mm", 2.26))
    outer_y = float(spec.get("outer_y_mm", 1.70))
    top_scale = float(spec.get("top_scale", 1.0))
    w = float(spec.get("width_mm", 0.50))
    gap = float(spec.get("gap_mm", 0.50))
    gap2 = float(spec.get("gap2_mm", gap) if spec.get("gap2_mm", None) is not None else gap)
    top_x_offset = float(spec.get("top_x_offset_mm", 0.0))
    top_y_offset = float(spec.get("top_y_offset_mm", 0.0))
    t = float(spec.get("conductor_t_mm", 0.20))
    sep = float(spec.get("separation_mm", 0.20))
    z1 = support_t
    z2 = z1 + t + sep
    bot = []
    top = []
    add_planar_srr_layer(editor, bot, "res_bc_srr_bot", outer_x, outer_y, w, gap, z1, t, "right")
    add_planar_srr_layer(
        editor,
        top,
        "res_bc_srr_top",
        outer_x * top_scale,
        outer_y * top_scale,
        w,
        gap2,
        z2,
        t,
        "left",
        top_x_offset,
        top_y_offset,
    )
    unite(editor, bot)
    unite(editor, top)


def configure_setup(design):
    analysis = design.GetModule("AnalysisSetup")
    analysis.InsertSetup(
        "HfssDriven",
        [
            "NAME:Setup1",
            "SolveType:=", "Single",
            "Frequency:=", "60GHz",
            "MaxDeltaS:=", 0.02,
            "UseMatrixConv:=", False,
            "MaximumPasses:=", 10,
            "MinimumPasses:=", 1,
            "MinimumConvergedPasses:=", 1,
            "PercentRefinement:=", 30,
            "IsEnabled:=", True,
        ],
    )
    analysis.InsertFrequencySweep(
        "Setup1",
        [
            "NAME:Sweep_YM51HD",
            "IsEnabled:=", True,
            "RangeType:=", "LinearCount",
            "RangeStart:=", "58GHz",
            "RangeEnd:=", "63.5GHz",
            "RangeCount:=", F_POINTS,
            "Type:=", "Interpolating",
            "SaveFields:=", False,
            "SaveRadFields:=", False,
            "InterpTolerance:=", 0.5,
            "InterpMaxSolns:=", 250,
            "InterpMinSolns:=", 0,
            "InterpMinSubranges:=", 1,
            "ExtrapToDC:=", False,
            "InterpUseS:=", True,
            "InterpUsePortImped:=", False,
            "InterpUsePropConst:=", True,
            "UseDerivativeConvergence:=", False,
            "InterpDerivTolerance:=", 0.2,
            "UseFullBasis:=", True,
            "EnforcePassivity:=", True,
            "PassivityErrorTolerance:=", 0.0001,
            "EnforceCausality:=", False,
        ],
    )


def expressions():
    out = []
    for rx_port in ("FloqPort_top", "FloqPort_bot"):
        for rx_mode in (1, 2):
            for tx_port in ("FloqPort_top", "FloqPort_bot"):
                for tx_mode in (1, 2):
                    out.append("dB(S(%s:%d,%s:%d))" % (rx_port, rx_mode, tx_port, tx_mode))
    return out


def export_sparams(design, csv_path):
    report = design.GetModule("ReportSetup")
    report_name = "Fresh_Floquet_Sparams"
    try:
        report.DeleteReports([report_name])
    except Exception:
        pass
    report.CreateReport(
        report_name,
        "Modal Solution Data",
        "Rectangular Plot",
        "Setup1 : Sweep_YM51HD",
        [],
        ["Freq:=", ["All"]],
        ["X Component:=", "Freq", "Y Component:=", expressions()],
        [],
    )
    capsule_require_new([csv_path])
    report.ExportToFile(report_name, csv_path, False)


def build_one(desktop, spec):
    output = spec["project"]
    csv_path = spec["csv"]
    capsule_require_new([output, output + ".lock", csv_path])
    log("new project %s" % spec["name"])
    project = desktop.NewProject()
    log("project created %s" % spec["name"])
    project.InsertDesign("HFSS", DESIGN, "DrivenModal", "")
    log("design inserted %s" % spec["name"])
    design = project.SetActiveDesign(DESIGN)
    log("design active %s" % spec["name"])
    editor = design.SetActiveEditor("3D Modeler")
    editor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    log("editor ready %s" % spec["name"])
    add_material(project, "Bambu_PLA", 2.57, 0.015)
    add_variables(design)
    log("material and variables ready %s" % spec["name"])
    create_box(editor, "AirBox", "vacuum", -HALF_MM, -HALF_MM, Z_BOT, SUPER_MM, SUPER_MM, AIR_H, "(180 220 255)", 0.9, True)
    log("airbox created %s" % spec["name"])
    add_resonator(editor, spec)
    log("resonator created %s" % spec["name"])
    assign_lattice_and_ports(design, editor)
    log("lattice and ports assigned %s" % spec["name"])
    configure_setup(design)
    log("setup configured %s" % spec["name"])
    project.SaveAs(output, True)
    log("saved %s" % output)
    if bool(spec.get("solve", True)):
        log("analyze %s" % spec["name"])
        design.Analyze("Setup1")
        log("analysis finished %s" % spec["name"])
        export_sparams(design, csv_path)
        log("csv exported %s" % csv_path)
    project.Save()
    log("done %s" % spec["name"])
    try:
        desktop.CloseProject(project.GetName())
    except Exception:
        pass


def main():
    specs = CAPSULE_SPECS
    if isinstance(specs, dict):
        specs = [specs]
    if not specs:
        raise RuntimeError("Staged YAML specs are empty")
    if not os.path.isdir(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
    desktop = globals().get("oDesktop", None)
    if desktop is None:
        desktop = getattr(ScriptEnv, "oDesktop", None)
    if desktop is None:
        raise RuntimeError("AEDT ScriptEnv did not expose oDesktop")
    for spec in specs:
        build_one(desktop, spec)


try:
    main()
except Exception:
    log("fatal error")
    log(traceback.format_exc())
    raise
