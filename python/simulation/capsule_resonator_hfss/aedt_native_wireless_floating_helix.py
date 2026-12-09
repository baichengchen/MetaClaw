# Native AEDT generator for a wireless passive floating-helix capsule sensor.
#
# Intended stack:
#   radar dipole / lumped radar port
#   1 mm air gap
#   passive PEC helix held in Bambu PLA
#   capsule load touching the sensing face
#
# The helix is not port-fed.  Sensing is read from the radar-port S11 change
# while the capsule material is changed.

import csv
if "CAPSULE_EXECUTION_ID" not in globals() or "capsule_write_record" not in globals():
    raise RuntimeError("Use the source-only native_stage.py entrypoint before native execution")
import math
import os
import shutil
import time
import traceback

LOG = os.environ['METACLAW_WFLOAT_LOG']
OUTPUT = os.environ['METACLAW_WFLOAT_OUTPUT']
MANIFEST = os.environ['METACLAW_WFLOAT_MANIFEST']
CSV_ROOT = os.environ['METACLAW_WFLOAT_CSV_ROOT']
ANALYZE = os.environ.get("METACLAW_WFLOAT_ANALYZE", "0") != "0"
DESIGN_FILTER = [x.strip() for x in os.environ.get("METACLAW_WFLOAT_DESIGNS", "air,powder,solid,liquid").split(",") if x.strip()]

TARGET_GHZ = 60.0

HELIX_RADIUS = 0.35
HELIX_TURNS = 1.59
HELIX_HEIGHT = 1.45
TRACE_W = 0.50
TRACE_Z = 0.35

SUPPORT_XY = 4.20
SUPPORT_VOID_XY = 2.40
SUPPORT_Z0 = 1.00
SUPPORT_Z = 2.00
PLA_SKIN_T = 0.10

DIPOLE_TOTAL_L = 2.20
DIPOLE_GAP = 0.10
DIPOLE_W = 0.10

CAPSULE_XY = 4.00
CAPSULE_T = 1.00
AIR_MARGIN = 2.50

SWEEP_START_GHZ = 55.0
SWEEP_STOP_GHZ = 70.0
SWEEP_STEP_GHZ = 0.10


def log(message):
    directory = os.path.dirname(LOG)
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(LOG, "a") as f:
        f.write("[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), message))


try:
    import ScriptEnv
except Exception:
    log("ScriptEnv import failed")
    log(traceback.format_exc())
    raise


def mm(value):
    return "%.6fmm" % float(value)


def material(name):
    return '"%s"' % name


def helix_z_start():
    return SUPPORT_Z0 + PLA_SKIN_T + TRACE_Z / 2.0


def helix_z_end():
    return helix_z_start() + HELIX_HEIGHT


def support_top():
    return SUPPORT_Z0 + SUPPORT_Z


def centerline_length():
    return math.sqrt((8.0 * HELIX_RADIUS * HELIX_TURNS) ** 2 + HELIX_HEIGHT**2)


def add_material(def_manager, name, epsr, tand):
    args = [
        "NAME:" + name,
        "CoordinateSystemType:=",
        "Cartesian",
        ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
        "permittivity:=",
        str(epsr),
        "dielectric_loss_tangent:=",
        str(tand),
    ]
    try:
        def_manager.AddMaterial(args)
    except Exception:
        try:
            def_manager.EditMaterial(name, args)
        except Exception:
            log("material add/edit skipped for %s" % name)


def cleanup_output():
    base = os.path.splitext(OUTPUT)[0]
    capsule_require_new([OUTPUT, OUTPUT + ".lock", base + ".aedtresults", base + ".pyaedt"])
    out_dir = os.path.dirname(OUTPUT)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)


def create_box(editor, name, mat_name, x, y, z, dx, dy, dz, color, transparency, solve_inside=True):
    editor.CreateBox(
        [
            "NAME:BoxParameters",
            "XPosition:=",
            mm(x),
            "YPosition:=",
            mm(y),
            "ZPosition:=",
            mm(z),
            "XSize:=",
            mm(dx),
            "YSize:=",
            mm(dy),
            "ZSize:=",
            mm(dz),
        ],
        [
            "NAME:Attributes",
            "Name:=",
            name,
            "Flags:=",
            "",
            "Color:=",
            color,
            "Transparency:=",
            transparency,
            "PartCoordinateSystem:=",
            "Global",
            "UDMId:=",
            "",
            "MaterialValue:=",
            material(mat_name),
            "SolveInside:=",
            bool(solve_inside),
        ],
    )


def create_rectangle(editor, name, mat_name, axis, x, y, z, width, height, color, transparency):
    editor.CreateRectangle(
        [
            "NAME:RectangleParameters",
            "IsCovered:=",
            True,
            "XStart:=",
            mm(x),
            "YStart:=",
            mm(y),
            "ZStart:=",
            mm(z),
            "Width:=",
            mm(width),
            "Height:=",
            mm(height),
            "WhichAxis:=",
            axis,
        ],
        [
            "NAME:Attributes",
            "Name:=",
            name,
            "Flags:=",
            "",
            "Color:=",
            color,
            "Transparency:=",
            transparency,
            "PartCoordinateSystem:=",
            "Global",
            "UDMId:=",
            "",
            "MaterialValue:=",
            material(mat_name),
            "SolveInside:=",
            True,
        ],
    )


def square_helix_xy(radius, quarter_turns):
    phase = quarter_turns % 4.0
    if phase <= 1.0:
        return radius, -radius + 2.0 * radius * phase
    if phase <= 2.0:
        return radius - 2.0 * radius * (phase - 1.0), radius
    if phase <= 3.0:
        return -radius, radius - 2.0 * radius * (phase - 2.0)
    return -radius + 2.0 * radius * (phase - 3.0), -radius


def rename_object(editor, old_name, new_name):
    try:
        editor.ChangeProperty(
            [
                "NAME:AllTabs",
                [
                    "NAME:Geometry3DAttributeTab",
                    ["NAME:PropServers", old_name],
                    ["NAME:ChangedProps", ["NAME:Name", "Value:=", new_name]],
                ],
            ]
        )
        return new_name
    except Exception:
        log("rename failed from %s to %s" % (old_name, new_name))
        log(traceback.format_exc())
        return old_name


def unite_objects(editor, object_names, final_name):
    if len(object_names) < 2:
        return object_names[0] if object_names else ""
    first_name = object_names[0]
    try:
        editor.Unite(
            ["NAME:Selections", "Selections:=", ",".join(object_names)],
            ["NAME:UniteParameters", "KeepOriginals:=", False],
        )
        return rename_object(editor, first_name, final_name)
    except Exception:
        log("unite failed for %s" % ",".join(object_names))
        log(traceback.format_exc())
        return first_name


def add_air_region(editor):
    side = max(SUPPORT_XY, CAPSULE_XY, DIPOLE_TOTAL_L) + 2.0 * AIR_MARGIN
    z0 = -AIR_MARGIN
    z1 = support_top() + CAPSULE_T + AIR_MARGIN
    create_box(
        editor,
        "air_region",
        "air",
        -side / 2.0,
        -side / 2.0,
        z0,
        side,
        side,
        z1 - z0,
        "(180 220 255)",
        0.92,
        True,
    )


def add_radar_dipole_and_port_sheet(editor):
    arm_l = (DIPOLE_TOTAL_L - DIPOLE_GAP) / 2.0
    create_box(
        editor,
        "radar_dipole_left",
        "pec",
        -DIPOLE_GAP / 2.0 - arm_l,
        -DIPOLE_W / 2.0,
        -DIPOLE_W / 2.0,
        arm_l,
        DIPOLE_W,
        DIPOLE_W,
        "(230 90 40)",
        0.02,
        False,
    )
    create_box(
        editor,
        "radar_dipole_right",
        "pec",
        DIPOLE_GAP / 2.0,
        -DIPOLE_W / 2.0,
        -DIPOLE_W / 2.0,
        arm_l,
        DIPOLE_W,
        DIPOLE_W,
        "(230 90 40)",
        0.02,
        False,
    )
    create_rectangle(
        editor,
        "RadarPortSheet",
        "vacuum",
        "Z",
        -DIPOLE_GAP / 2.0,
        -DIPOLE_W / 2.0,
        0.0,
        DIPOLE_GAP,
        DIPOLE_W,
        "(30 220 255)",
        0.25,
    )


def add_passive_helix(editor):
    total_q = 4.0 * HELIX_TURNS
    q_points = []
    i = 0
    while float(i) <= math.floor(total_q):
        q_points.append(float(i))
        i += 1
    if (not q_points) or q_points[-1] < total_q:
        q_points.append(total_q)

    z_start = helix_z_start()
    names = []
    for idx in range(1, len(q_points)):
        q0 = q_points[idx - 1]
        q1 = q_points[idx]
        x0, y0 = square_helix_xy(HELIX_RADIUS, q0)
        x1, y1 = square_helix_xy(HELIX_RADIUS, q1)
        z0 = z_start + HELIX_HEIGHT * (q0 / total_q)
        z1 = z_start + HELIX_HEIGHT * (q1 / total_q)
        if abs(x1 - x0) >= abs(y1 - y0):
            name = "passive_helix_h%02d" % idx
            create_box(
                editor,
                name,
                "pec",
                min(x0, x1) - TRACE_W / 2.0,
                y0 - TRACE_W / 2.0,
                z0 - TRACE_Z / 2.0,
                abs(x1 - x0) + TRACE_W,
                TRACE_W,
                TRACE_Z,
                "(245 110 40)",
                0.03,
                False,
            )
        else:
            name = "passive_helix_h%02d" % idx
            create_box(
                editor,
                name,
                "pec",
                x0 - TRACE_W / 2.0,
                min(y0, y1) - TRACE_W / 2.0,
                z0 - TRACE_Z / 2.0,
                TRACE_W,
                abs(y1 - y0) + TRACE_W,
                TRACE_Z,
                "(245 110 40)",
                0.03,
                False,
            )
        names.append(name)

        via_name = "passive_helix_v%02d" % idx
        create_box(
            editor,
            via_name,
            "pec",
            x1 - TRACE_W / 2.0,
            y1 - TRACE_W / 2.0,
            min(z0, z1) - TRACE_Z / 2.0,
            TRACE_W,
            TRACE_W,
            abs(z1 - z0) + TRACE_Z,
            "(245 110 40)",
            0.03,
            False,
        )
        names.append(via_name)
    unite_objects(editor, names, "passive_floating_helix")


def add_pla_support(editor):
    half = SUPPORT_XY / 2.0
    void = SUPPORT_VOID_XY / 2.0
    z0 = SUPPORT_Z0
    z = SUPPORT_Z
    create_box(editor, "pla_wall_left", "Bambu_PLA", -half, -half, z0, half - void, SUPPORT_XY, z, "(235 210 120)", 0.55, True)
    create_box(editor, "pla_wall_right", "Bambu_PLA", void, -half, z0, half - void, SUPPORT_XY, z, "(235 210 120)", 0.55, True)
    create_box(editor, "pla_wall_front", "Bambu_PLA", -void, -half, z0, 2.0 * void, half - void, z, "(235 210 120)", 0.55, True)
    create_box(editor, "pla_wall_back", "Bambu_PLA", -void, void, z0, 2.0 * void, half - void, z, "(235 210 120)", 0.55, True)
    create_box(editor, "pla_bottom_skin", "Bambu_PLA", -void, -void, z0, 2.0 * void, 2.0 * void, PLA_SKIN_T, "(235 210 120)", 0.45, True)
    create_box(
        editor,
        "pla_capsule_side_skin",
        "Bambu_PLA",
        -void,
        -void,
        support_top() - PLA_SKIN_T,
        2.0 * void,
        2.0 * void,
        PLA_SKIN_T,
        "(235 210 120)",
        0.45,
        True,
    )


def add_capsule_load(editor, spec):
    create_box(
        editor,
        "capsule_touching_load",
        spec["material"],
        -CAPSULE_XY / 2.0,
        -CAPSULE_XY / 2.0,
        support_top(),
        CAPSULE_XY,
        CAPSULE_XY,
        CAPSULE_T,
        "(120 180 245)",
        0.50,
        True,
    )


def assign_boundaries_and_setup(design):
    boundary = design.GetModule("BoundarySetup")
    boundary.AssignLumpedPort(
        [
            "NAME:RadarPort",
            "Objects:=",
            ["RadarPortSheet"],
            "DoDeembed:=",
            False,
            "RenormalizeAllTerminals:=",
            True,
            [
                "NAME:Modes",
                [
                    "NAME:Mode1",
                    "ModeNum:=",
                    1,
                    "UseIntLine:=",
                    True,
                    [
                        "NAME:IntLine",
                        "Start:=",
                        [mm(-DIPOLE_GAP / 2.0), mm(0.0), mm(0.0)],
                        "End:=",
                        [mm(DIPOLE_GAP / 2.0), mm(0.0), mm(0.0)],
                    ],
                    "AlignmentGroup:=",
                    0,
                    "CharImp:=",
                    "Zpi",
                    "RenormImp:=",
                    "50ohm",
                ],
            ],
            "ShowReporterFilter:=",
            False,
            "ReporterFilter:=",
            [True],
            "Impedance:=",
            "50ohm",
        ]
    )
    boundary.AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])

    analysis = design.GetModule("AnalysisSetup")
    analysis.InsertSetup(
        "HfssDriven",
        [
            "NAME:Setup60GHz",
            "SolveType:=",
            "Single",
            "Frequency:=",
            "60GHz",
            "MaxDeltaS:=",
            0.015,
            "UseMatrixConv:=",
            False,
            "MaximumPasses:=",
            10,
            "MinimumPasses:=",
            2,
            "MinimumConvergedPasses:=",
            2,
            "PercentRefinement:=",
            30,
            "IsEnabled:=",
            True,
        ],
    )
    analysis.InsertFrequencySweep(
        "Setup60GHz",
        [
            "NAME:Sweep55_70GHz",
            "IsEnabled:=",
            True,
            "RangeType:=",
            "LinearStep",
            "RangeStart:=",
            "%sGHz" % SWEEP_START_GHZ,
            "RangeEnd:=",
            "%sGHz" % SWEEP_STOP_GHZ,
            "RangeStep:=",
            "%sGHz" % SWEEP_STEP_GHZ,
            "Type:=",
            "Interpolating",
            "SaveFields:=",
            False,
            "SaveRadFields:=",
            False,
        ],
    )

    try:
        report = design.GetModule("ReportSetup")
        report.CreateReport(
            "Radar_S11_dB",
            "Modal Solution Data",
            "Rectangular Plot",
            "Setup60GHz : Sweep55_70GHz",
            [],
            ["Freq:=", ["All"]],
            ["X Component:=", "Freq", "Y Component:=", ["dB(S(RadarPort,RadarPort))"]],
            [],
        )
    except Exception:
        log("report creation failed")
        log(traceback.format_exc())


def add_variables(design, spec):
    design.ChangeProperty(
        [
            "NAME:AllTabs",
            [
                "NAME:LocalVariableTab",
                ["NAME:PropServers", "LocalVariables"],
                [
                    "NAME:NewProps",
                    ["NAME:target_freq", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", "60GHz"],
                    ["NAME:radar_air_gap", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", mm(SUPPORT_Z0)],
                    ["NAME:helix_centerline_length", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", mm(centerline_length())],
                    ["NAME:helix_radius", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", mm(HELIX_RADIUS)],
                    ["NAME:helix_turns", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", str(HELIX_TURNS)],
                    ["NAME:capsule_epsr", "PropType:=", "VariableProp", "UserDef:=", True, "Value:=", str(spec["epsr"])],
                ],
            ],
        ]
    )


def build_design(project, spec):
    log("insert design %s" % spec["name"])
    project.InsertDesign("HFSS", spec["name"], "DrivenModal", "")
    design = project.SetActiveDesign(spec["name"])
    editor = design.SetActiveEditor("3D Modeler")
    editor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    add_variables(design, spec)
    add_air_region(editor)
    add_radar_dipole_and_port_sheet(editor)
    add_passive_helix(editor)
    add_pla_support(editor)
    add_capsule_load(editor, spec)
    assign_boundaries_and_setup(design)
    log("built design %s" % spec["name"])


def export_csv_and_score(design, spec):
    report = design.GetModule("ReportSetup")
    csv_path = "%s_%s_s11.csv" % (CSV_ROOT, spec["tag"])
    capsule_require_new([csv_path])
    report.ExportToFile("Radar_S11_dB", csv_path, False)
    result = {"design": spec["name"], "csv": csv_path}
    rows = []
    try:
        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if len(row) >= 2:
                    try:
                        rows.append((float(row[0]), float(row[1])))
                    except Exception:
                        pass
    except Exception:
        log("csv score failed for %s" % csv_path)
        log(traceback.format_exc())
        return result
    if rows:
        nearest = min(rows, key=lambda row: abs(row[0] - TARGET_GHZ))
        notch = min(rows, key=lambda row: row[1])
        result.update(
            {
                "s11_db_at_60": nearest[1],
                "global_notch_freq_ghz": notch[0],
                "global_notch_s11_db": notch[1],
            }
        )
    return result


def specs():
    base = [
        {
            "tag": "air",
            "name": "wfloat_helix_capsule_air",
            "material": "Capsule_Load_Air",
            "epsr": 1.0,
            "tand": 0.0,
            "label": "air control",
        },
        {
            "tag": "powder",
            "name": "wfloat_helix_capsule_powder",
            "material": "Capsule_Load_Powder",
            "epsr": 3.2,
            "tand": 0.04,
            "label": "powder/solid medicine proxy",
        },
        {
            "tag": "solid",
            "name": "wfloat_helix_capsule_solid",
            "material": "Capsule_Load_Solid",
            "epsr": 4.5,
            "tand": 0.02,
            "label": "higher-eps solid proxy",
        },
        {
            "tag": "liquid",
            "name": "wfloat_helix_capsule_liquid",
            "material": "Capsule_Load_Liquid",
            "epsr": 15.0,
            "tand": 0.20,
            "label": "lossy liquid proxy",
        },
    ]
    selected = []
    for item in base:
        if item["tag"] in DESIGN_FILTER or item["name"] in DESIGN_FILTER:
            selected.append(item)
    return selected


def main():
    log("main start")
    cleanup_output()
    ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
    desktop = globals().get("oDesktop", None)
    if desktop is None:
        desktop = getattr(ScriptEnv, "oDesktop", None)
    if desktop is None:
        raise RuntimeError("AEDT ScriptEnv did not expose oDesktop")
    project = desktop.NewProject()
    def_manager = project.GetDefinitionManager()
    add_material(def_manager, "Bambu_PLA", 2.57, 0.015)
    selected_specs = specs()
    for spec in selected_specs:
        add_material(def_manager, spec["material"], spec["epsr"], spec["tand"])
    for spec in selected_specs:
        build_design(project, spec)

    log("saving project to %s" % OUTPUT)
    project.SaveAs(OUTPUT, True)
    log("project saved")

    results = []
    if ANALYZE:
        for spec in selected_specs:
            design = project.SetActiveDesign(spec["name"])
            log("analyze %s" % spec["name"])
            design.Analyze("Setup60GHz")
            results.append(export_csv_and_score(design, spec))
            project.Save()

    manifest = {
        "project": OUTPUT,
        "backend": "native_ansysedt_script",
        "generated_at_unix": int(time.time()),
        "topology": "wireless radar-port dipole, 1 mm air gap, passive floating helix in PLA, capsule touching top sensing face",
        "important_correction": "The helix is passive and has no port; there is no ground plane or conductive cup between helix and capsule.",
        "frequency_ghz": TARGET_GHZ,
        "sweep_ghz": {"start": SWEEP_START_GHZ, "stop": SWEEP_STOP_GHZ, "step": SWEEP_STEP_GHZ},
        "materials": {
            "Bambu_PLA": {"epsr": 2.57, "tan_delta": 0.015},
            "Conductive_PLA": "PEC approximation",
            "Capsule_Load_Air": {"epsr": 1.0, "tan_delta": 0.0},
            "Capsule_Load_Powder": {"epsr": 3.2, "tan_delta": 0.04},
            "Capsule_Load_Solid": {"epsr": 4.5, "tan_delta": 0.02},
            "Capsule_Load_Liquid": {"epsr": 15.0, "tan_delta": 0.20},
        },
        "geometry_mm": {
            "radar_dipole": {"total_length": DIPOLE_TOTAL_L, "gap": DIPOLE_GAP, "bar_width": DIPOLE_W, "z_center": 0.0},
            "air_gap": {"radar_plane_to_pla_base": SUPPORT_Z0},
            "pla_support": {"xy": SUPPORT_XY, "central_void_xy": SUPPORT_VOID_XY, "z_min": SUPPORT_Z0, "z_max": support_top()},
            "passive_helix": {
                "radius": HELIX_RADIUS,
                "turns": HELIX_TURNS,
                "height": HELIX_HEIGHT,
                "trace_width": TRACE_W,
                "trace_z": TRACE_Z,
                "z_min": SUPPORT_Z0 + PLA_SKIN_T,
                "z_max": helix_z_end() + TRACE_Z / 2.0,
                "centerline_length": centerline_length(),
            },
            "capsule_load": {"xy": CAPSULE_XY, "thickness": CAPSULE_T, "z_min": support_top(), "z_max": support_top() + CAPSULE_T},
        },
        "layer_stack_mm": [
            {"name": "radar_dipole_and_RadarPort", "z_min": -DIPOLE_W / 2.0, "z_max": DIPOLE_W / 2.0, "material": "PEC/vacuum sheet"},
            {"name": "air_gap", "z_min": DIPOLE_W / 2.0, "z_max": SUPPORT_Z0, "material": "air"},
            {"name": "pla_bottom_skin", "z_min": SUPPORT_Z0, "z_max": SUPPORT_Z0 + PLA_SKIN_T, "material": "Bambu_PLA"},
            {"name": "passive_floating_helix", "z_min": SUPPORT_Z0 + PLA_SKIN_T, "z_max": helix_z_end() + TRACE_Z / 2.0, "material": "Conductive_PLA_PEC"},
            {"name": "pla_capsule_side_skin", "z_min": support_top() - PLA_SKIN_T, "z_max": support_top(), "material": "Bambu_PLA"},
            {"name": "capsule_touching_load", "z_min": support_top(), "z_max": support_top() + CAPSULE_T, "material": "variant dielectric"},
        ],
        "designs": selected_specs,
        "simulation_setup": {
            "solution_type": "HFSS Driven Modal",
            "excitation": "One 50 ohm lumped RadarPort across a printed radar dipole gap; passive helix is not directly fed.",
            "boundary": "Radiation assigned to enclosing air_region.",
            "report": "Radar_S11_dB: dB(S(RadarPort,RadarPort))",
        },
        "analyzed": ANALYZE,
        "results": results,
    }
    capsule_write_record(MANIFEST, manifest)
    log("manifest saved %s" % MANIFEST)
    project.Save()
    try:
        desktop.QuitApplication()
    except Exception:
        pass
    log("done")


try:
    main()
except Exception:
    log("fatal")
    log(traceback.format_exc())
    raise
