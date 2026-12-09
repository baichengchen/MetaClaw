# Native AEDT script for the spec-gap cross-solver confirmation.
# Run by: ansysedt.exe -ng -runscriptandexit spec_gap_native.py
#
# Builds the two spec-matched capsule-tag laminate stacks from demo_spec_gap.py
# as TEM parallel-plate columns (PerfectE x-walls, PerfectH y-walls, wave ports
# top/bottom), solves fill_epsr in {2.9, 3.0, 3.1}, and exports Touchstone
# .s2p files per design/fill. Avoids PyAEDT (its external design-insertion
# layer is unavailable in this environment), mirroring aedt_native_build.py.

if "CAPSULE_EXECUTION_ID" not in globals() or "capsule_write_record" not in globals():
    raise RuntimeError("Use the source-only native_stage.py entrypoint before native execution")
import os
import time
import traceback

LOG = os.environ.get("METACLAW_SPECGAP_LOG", os.path.join(os.getcwd(), "spec_gap_native.log"))
OUT_DIR = os.environ["METACLAW_SPECGAP_OUTDIR"]


def log(message):
    directory = os.path.dirname(LOG)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(LOG, "a") as f:
        f.write("[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), message))


log("spec_gap native script imported")

try:
    import ScriptEnv
    log("ScriptEnv import ok")
except Exception:
    log("ScriptEnv import failed")
    log(traceback.format_exc())
    raise

XSECTION = 1.0     # mm, column cross-section
AIR_PAD = 1.5      # mm
FILLS = ["2.9", "3.0", "3.1"]
FILL_TAND = "0.02"

AL = ("SG_AL", 9.8, 0.0001)
LP = ("SG_LP", 8.0, 0.25)
SKIN = ("SG_Skin", 2.57, 0.015)
SHELL = ("SG_Shell", 3.0, 0.05)
FILL = ("SG_Fill", None, None)
AIR = ("vacuum", 1.0, 0.0)

# (material_key, thickness_mm) from radar side to back, air pads included.
STACKS = {
    "specgap_A": [
        (AIR, AIR_PAD), (AL, 0.3), (AL, 0.7),
        (SKIN, 0.2), (SHELL, 0.1), (FILL, 2.0), (SHELL, 0.1),
        (AIR, 1.2), (LP, 0.4), (AIR, AIR_PAD),
    ],
    "specgap_B": [
        (AIR, AIR_PAD), (LP, 1.0), (AIR, 0.6), (LP, 0.3),
        (SKIN, 0.2), (SHELL, 0.1), (FILL, 2.0), (SHELL, 0.1),
        (LP, 1.0), (AIR, AIR_PAD),
    ],
}


def mm(value):
    return "%.6fmm" % float(value)


def add_material(def_manager, name, epsr, tand):
    payload = [
        "NAME:" + name,
        "CoordinateSystemType:=", "Cartesian",
        ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
        "permittivity:=", str(epsr),
        "dielectric_loss_tangent:=", str(tand),
    ]
    try:
        def_manager.AddMaterial(payload)
    except Exception:
        try:
            def_manager.EditMaterial(name, payload)
        except Exception:
            log("material add/edit failed for %s" % name)
            log(traceback.format_exc())


def edit_fill(def_manager, epsr):
    payload = [
        "NAME:SG_Fill",
        "CoordinateSystemType:=", "Cartesian",
        ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
        "permittivity:=", str(epsr),
        "dielectric_loss_tangent:=", FILL_TAND,
    ]
    def_manager.EditMaterial("SG_Fill", payload)


def create_layer_box(editor, name, mat_name, z_mm, t_mm):
    editor.CreateBox(
        [
            "NAME:BoxParameters",
            "XPosition:=", mm(0.0),
            "YPosition:=", mm(0.0),
            "ZPosition:=", mm(z_mm),
            "XSize:=", mm(XSECTION),
            "YSize:=", mm(XSECTION),
            "ZSize:=", mm(t_mm),
        ],
        [
            "NAME:Attributes",
            "Name:=", name,
            "Flags:=", "",
            "Color:=", "(140 180 200)",
            "Transparency:=", 0.4,
            "PartCoordinateSystem:=", "Global",
            "UDMId:=", "",
            "MaterialValue:=", '"%s"' % mat_name,
            "SolveInside:=", True,
        ],
    )


def create_port_sheet(editor, name, z_mm):
    editor.CreateRectangle(
        [
            "NAME:RectangleParameters",
            "IsCovered:=", True,
            "XStart:=", mm(0.0),
            "YStart:=", mm(0.0),
            "ZStart:=", mm(z_mm),
            "Width:=", mm(XSECTION),
            "Height:=", mm(XSECTION),
            "WhichAxis:=", "Z",
        ],
        [
            "NAME:Attributes",
            "Name:=", name,
            "Flags:=", "",
            "Color:=", "(120 255 120)",
            "Transparency:=", 0.3,
            "PartCoordinateSystem:=", "Global",
            "UDMId:=", "",
            "MaterialValue:=", '"vacuum"',
            "SolveInside:=", True,
        ],
    )


def build_design(project, name, stack):
    log("InsertDesign start %s" % name)
    project.InsertDesign("HFSS", name, "DrivenModal", "")
    design = project.SetActiveDesign(name)
    editor = design.SetActiveEditor("3D Modeler")
    editor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])

    z = 0.0
    solids = []
    for i, (mat, t_mm) in enumerate(stack):
        box_name = "%s_L%02d" % (name, i)
        create_layer_box(editor, box_name, mat[0], z, t_mm)
        solids.append(box_name)
        z += t_mm
    z_total = z
    log("layers created %s (z_total %.3f mm)" % (name, z_total))

    pe_faces = []
    ph_faces = []
    tol = 1e-4
    for solid in solids:
        for face in editor.GetFaceIDs(solid):
            center = editor.GetFaceCenter(face)
            xc = float(center[0])
            yc = float(center[1])
            if abs(xc - 0.0) < tol or abs(xc - XSECTION) < tol:
                pe_faces.append(int(face))
            elif abs(yc - 0.0) < tol or abs(yc - XSECTION) < tol:
                ph_faces.append(int(face))
    boundary = design.GetModule("BoundarySetup")
    boundary.AssignPerfectE(["NAME:PE_walls", "Faces:=", pe_faces, "InfGroundPlane:=", False])
    boundary.AssignPerfectH(["NAME:PH_walls", "Faces:=", ph_faces])
    log("PE/PH walls assigned %s (%d / %d faces)" % (name, len(pe_faces), len(ph_faces)))

    create_port_sheet(editor, "Port1_Sheet", 0.0)
    create_port_sheet(editor, "Port2_Sheet", z_total)
    for port_name, sheet in (("P1", "Port1_Sheet"), ("P2", "Port2_Sheet")):
        boundary.AssignWavePort(
            [
                "NAME:" + port_name,
                "Objects:=", [sheet],
                "NumModes:=", 1,
                "UseLineModeAlignment:=", False,
                "DoDeembed:=", False,
                "RenormalizeAllTerminals:=", False,
                [
                    "NAME:Modes",
                    [
                        "NAME:Mode1",
                        "ModeNum:=", 1,
                        "UseIntLine:=", False,
                        "AlignmentGroup:=", 0,
                        "CharImp:=", "Zpi",
                    ],
                ],
                "ShowReporterFilter:=", False,
                "ReporterFilter:=", [True],
                "UseAnalyticAlignment:=", False,
            ]
        )
    log("wave ports assigned %s" % name)

    analysis = design.GetModule("AnalysisSetup")
    analysis.InsertSetup(
        "HfssDriven",
        [
            "NAME:Setup60GHz",
            "SolveType:=", "Single",
            "Frequency:=", "60GHz",
            "MaxDeltaS:=", 0.005,
            "UseMatrixConv:=", False,
            "MaximumPasses:=", 14,
            "MinimumPasses:=", 2,
            "MinimumConvergedPasses:=", 2,
            "PercentRefinement:=", 30,
            "IsEnabled:=", True,
        ],
    )
    analysis.InsertFrequencySweep(
        "Setup60GHz",
        [
            "NAME:Sweep55_70GHz",
            "IsEnabled:=", True,
            "RangeType:=", "LinearStep",
            "RangeStart:=", "55GHz",
            "RangeEnd:=", "70GHz",
            "RangeStep:=", "0.1GHz",
            "Type:=", "Interpolating",
            "SaveFields:=", False,
            "SaveRadFields:=", False,
        ],
    )
    log("setup and sweep created %s" % name)
    return design


def export_touchstone(design, out_file):
    # 13-arg 2024R2 signature first, then older variants.
    attempts = [
        lambda: design.ExportNetworkData(
            "", ["Setup60GHz:Sweep55_70GHz"], 3, out_file, ["All"], False, 50,
            "S", -1, 1, 15, True, False,
        ),
        lambda: design.ExportNetworkData(
            "", ["Setup60GHz:Sweep55_70GHz"], 3, out_file, ["All"], False, 50,
            "S", -1, 1, 15,
        ),
        lambda: design.ExportNetworkData(
            "", ["Setup60GHz:Sweep55_70GHz"], 3, out_file, ["All"], False, 50,
            "S", -1, 1, 15, True, False, False,
        ),
    ]
    for i, attempt in enumerate(attempts):
        try:
            attempt()
            log("ExportNetworkData variant %d ok -> %s" % (i, out_file))
            return True
        except Exception:
            log("ExportNetworkData variant %d failed" % i)
            log(traceback.format_exc())
    return False


def main():
    log("main start")
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)

    capsule_require_new([os.path.join(OUT_DIR, "native_done.yaml"), os.path.join(OUT_DIR, "spec_gap_confirm_native.aedt")])
    ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
    log("ScriptEnv initialized")
    desktop = globals().get("oDesktop", None)
    if desktop is None:
        desktop = getattr(ScriptEnv, "oDesktop", None)
    if desktop is None:
        raise RuntimeError("AEDT ScriptEnv did not expose oDesktop")

    project = desktop.NewProject()
    log("new project created")
    def_manager = project.GetDefinitionManager()
    add_material(def_manager, "SG_AL", AL[1], AL[2])
    add_material(def_manager, "SG_LP", LP[1], LP[2])
    add_material(def_manager, "SG_Skin", SKIN[1], SKIN[2])
    add_material(def_manager, "SG_Shell", SHELL[1], SHELL[2])
    add_material(def_manager, "SG_Fill", "3.0", FILL_TAND)

    designs = {}
    for name in ("specgap_A", "specgap_B"):
        designs[name] = build_design(project, name, STACKS[name])

    project_path = os.path.join(OUT_DIR, "spec_gap_confirm_native.aedt")
    project.SaveAs(project_path, True)
    log("project saved to %s" % project_path)

    exported = []
    for fill in FILLS:
        edit_fill(def_manager, fill)
        log("fill material set to %s" % fill)
        for name in ("specgap_A", "specgap_B"):
            design = project.SetActiveDesign(name)
            log("analyze start %s fill=%s" % (name, fill))
            t0 = time.time()
            design.Analyze("Setup60GHz")
            log("analyze done %s fill=%s in %.0f s" % (name, fill, time.time() - t0))
            out_file = os.path.join(OUT_DIR, "%s_fill%s.s2p" % (name, fill.replace(".", "p")))
            capsule_require_new([out_file])
            if export_touchstone(design, out_file):
                exported.append(out_file)
            project.Save()

    done = {
        "status": "ok" if len(exported) == 6 else "partial",
        "exported": exported,
        "project": project_path,
        "finished_unix": int(time.time()),
    }
    capsule_write_record(os.path.join(OUT_DIR, "native_done.yaml"), done)
    log("done marker written: %s" % done["status"])

    try:
        desktop.QuitApplication()
    except Exception:
        log("desktop quit failed")


try:
    main()
except Exception:
    log("spec_gap native script failed")
    log(traceback.format_exc())
    try:
        capsule_write_record(os.path.join(OUT_DIR, "native_done.yaml"), {"status": "error", "finished_unix": int(time.time())})
    except Exception:
        pass
    raise
