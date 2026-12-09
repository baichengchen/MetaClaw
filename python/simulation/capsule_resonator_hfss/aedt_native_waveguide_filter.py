# Native AEDT generator/solver for compact 60 GHz iris-coupled waveguide filters.

import csv
if "CAPSULE_EXECUTION_ID" not in globals() or "capsule_write_record" not in globals():
    raise RuntimeError("Use the source-only native_stage.py entrypoint before native execution")
import math
import os
import time
import traceback

LOG = os.environ['METACLAW_WGFILTER_LOG']
OUTPUT = os.environ['METACLAW_WGFILTER_OUTPUT']
CSV_PATH = os.environ['METACLAW_WGFILTER_CSV']
ANALYZE = os.environ.get("METACLAW_WGFILTER_ANALYZE", "1") != "0"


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


def mat(name):
    return '"%s"' % name


def create_box(editor, name, material, x, y, z, dx, dy, dz, color="(180 220 255)", transparency=0.85, solve_inside=True):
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


def face_at_x(editor, object_name, target_x):
    best = None
    best_err = 1e9
    for face in editor.GetFaceIDs(object_name):
        center = editor.GetFaceCenter(face)
        err = abs(float(center[0]) - target_x)
        if err < best_err:
            best = int(face)
            best_err = err
    if best is None or best_err > 1e-5:
        raise RuntimeError("Could not find face at x=%s on %s" % (target_x, object_name))
    return best


def assign_wave_port(boundary, name, face_id):
    boundary.AssignWavePort(
        [
            "NAME:" + name,
            "Faces:=", [face_id],
            "NumModes:=", 1,
            "UseLineModeAlignment:=", False,
            "DoDeembed:=", False,
            "RenormalizeAllTerminals:=", True,
            [
                "NAME:Modes",
                [
                    "NAME:Mode1",
                    "ModeNum:=", 1,
                    "UseIntLine:=", False,
                    "AlignmentGroup:=", 0,
                    "CharImp:=", "Zpi",
                    "RenormImp:=", "50ohm",
                ],
            ],
            "ShowReporterFilter:=", False,
            "ReporterFilter:=", [True],
            "UseAnalyticAlignment:=", False,
        ]
    )


def add_setup_and_report(design):
    analysis = design.GetModule("AnalysisSetup")
    analysis.InsertSetup(
        "HfssDriven",
        [
            "NAME:Setup60GHz",
            "SolveType:=", "Single",
            "Frequency:=", "60GHz",
            "MaxDeltaS:=", 0.01,
            "UseMatrixConv:=", False,
            "MaximumPasses:=", 15,
            "MinimumPasses:=", 3,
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
    report = design.GetModule("ReportSetup")
    report.CreateReport(
        "Native_Sparams",
        "Modal Solution Data",
        "Rectangular Plot",
        "Setup60GHz : Sweep55_70GHz",
        [],
        ["Freq:=", ["All"]],
        ["X Component:=", "Freq", "Y Component:=", ["dB(S(Port2,Port1))", "dB(S(Port1,Port1))"]],
        [],
    )


def build_filter_design(project, spec):
    name = spec["name"]
    log("insert design %s" % name)
    project.InsertDesign("HFSS", name, "DrivenModal", "")
    design = project.SetActiveDesign(name)
    editor = design.SetActiveEditor("3D Modeler")
    editor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    a = spec["a"]
    b = spec["b"]
    wt = spec["wall_t"]
    iris_t = spec["iris_t"]
    feed_l = spec["feed_l"]
    cavity_lengths = spec["cavity_lengths"]
    iris_aps = spec["iris_aps"]
    total_l = 2 * feed_l + sum(cavity_lengths) + iris_t * len(iris_aps)
    x = -total_l / 2.0

    create_box(editor, "cond_top_wall", "pec", x, -a / 2 - wt, b, total_l, a + 2 * wt, wt, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_bottom_wall", "pec", x, -a / 2 - wt, -wt, total_l, a + 2 * wt, wt, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_left_wall", "pec", x, -a / 2 - wt, 0, total_l, wt, b, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_right_wall", "pec", x, a / 2, 0, total_l, wt, b, "(255 135 20)", 0.05, False)

    x0 = x
    create_box(editor, "air_feed_left", "air", x0, -a / 2, 0, feed_l, a, b)
    x0 += feed_l
    for idx, ap in enumerate(iris_aps):
        side = (a - ap) / 2.0
        if side > 1e-6:
            create_box(editor, "cond_iris_%d_lower" % idx, "pec", x0, -a / 2, 0, iris_t, side, b, "(255 135 20)", 0.05, False)
            create_box(editor, "cond_iris_%d_upper" % idx, "pec", x0, ap / 2, 0, iris_t, side, b, "(255 135 20)", 0.05, False)
        create_box(editor, "air_iris_%d" % idx, "air", x0, -ap / 2, 0, iris_t, ap, b)
        x0 += iris_t
        if idx < len(cavity_lengths):
            create_box(editor, "air_cavity_%d" % idx, "air", x0, -a / 2, 0, cavity_lengths[idx], a, b)
            x0 += cavity_lengths[idx]
    create_box(editor, "air_feed_right", "air", x0, -a / 2, 0, feed_l, a, b)

    boundary = design.GetModule("BoundarySetup")
    assign_wave_port(boundary, "Port1", face_at_x(editor, "air_feed_left", -total_l / 2.0))
    assign_wave_port(boundary, "Port2", face_at_x(editor, "air_feed_right", total_l / 2.0))
    add_setup_and_report(design)
    return {"name": name, "total_l": total_l, "outer_w": a + 2 * wt, "outer_h": b + 2 * wt}


def score_csv(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            try:
                rows.append((float(row[0]), float(row[1]), float(row[2])))
            except Exception:
                pass
    if not rows:
        return {}
    target = 60.0
    nearest = min(rows, key=lambda r: abs(r[0] - target))
    window = [r for r in rows if abs(r[0] - target) <= 0.75]
    peak = max(window, key=lambda r: r[1])
    notch = min(window, key=lambda r: r[1])
    return {
        "s21_at_60_db": nearest[1],
        "s11_at_60_db": nearest[2],
        "window_peak_freq_ghz": peak[0],
        "window_peak_s21_db": peak[1],
        "window_min_freq_ghz": notch[0],
        "window_min_s21_db": notch[1],
    }


def main():
    log("main start")
    out_dir = os.path.dirname(OUTPUT)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    capsule_require_new([OUTPUT, OUTPUT + ".lock", OUTPUT[:-5] + ".aedtresults"])
    ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
    desktop = globals().get("oDesktop", None)
    if desktop is None:
        desktop = getattr(ScriptEnv, "oDesktop", None)
    if desktop is None:
        raise RuntimeError("AEDT ScriptEnv did not expose oDesktop")
    project = desktop.NewProject()
    specs = [
        {
            "name": "iris3_60a_narrow",
            "a": 3.76,
            "b": 1.88,
            "wall_t": 0.40,
            "iris_t": 0.40,
            "feed_l": 1.50,
            "cavity_lengths": [3.35, 3.35, 3.35],
            "iris_aps": [1.40, 1.80, 1.80, 1.40],
        },
        {
            "name": "iris3_60b_wide",
            "a": 3.76,
            "b": 1.88,
            "wall_t": 0.40,
            "iris_t": 0.40,
            "feed_l": 1.50,
            "cavity_lengths": [3.25, 3.25, 3.25],
            "iris_aps": [1.80, 2.20, 2.20, 1.80],
        },
        {
            "name": "iris3_60c_thin",
            "a": 3.76,
            "b": 1.20,
            "wall_t": 0.40,
            "iris_t": 0.40,
            "feed_l": 1.50,
            "cavity_lengths": [3.25, 3.25, 3.25],
            "iris_aps": [1.80, 2.20, 2.20, 1.80],
        },
    ]
    built = []
    for spec in specs:
        built.append(build_filter_design(project, spec))
    project.SaveAs(OUTPUT, True)
    log("saved %s" % OUTPUT)
    results = []
    if ANALYZE:
        for spec in specs:
            design = project.SetActiveDesign(spec["name"])
            log("analyze %s" % spec["name"])
            design.Analyze("Setup60GHz")
            csv_path = CSV_PATH.replace(".csv", "_%s.csv" % spec["name"])
            report = design.GetModule("ReportSetup")
            capsule_require_new([csv_path])
            report.ExportToFile("Native_Sparams", csv_path, False)
            metric = score_csv(csv_path)
            metric["design"] = spec["name"]
            metric["csv"] = csv_path
            results.append(metric)
            log("metrics %s" % capsule_document(metric))
        summary = CSV_PATH.replace(".csv", "_summary.yaml")
        capsule_write_record(summary, {"project": OUTPUT, "built": built, "results": results})
        log("summary %s" % summary)
    project.Save()
    log("done")


try:
    main()
except Exception:
    log("fatal")
    log(traceback.format_exc())
    raise
