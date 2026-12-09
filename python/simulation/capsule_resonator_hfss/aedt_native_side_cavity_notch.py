# Native AEDT builder/solver for narrow 60 GHz side-coupled notch filters.
#
# This is intentionally different from the MetaSticker sheet models.  The
# acceptance target is a true band-stop response: S21/S12 <= -10 dB at 60 GHz,
# with transmission recovering to approximately 0 dB in the adjacent bands.

import csv
if "CAPSULE_EXECUTION_ID" not in globals() or "capsule_write_record" not in globals():
    raise RuntimeError("Use the source-only native_stage.py entrypoint before native execution")
import math
import os
import shutil
import time
import traceback

LOG = os.environ['METACLAW_SIDE_NOTCH_LOG']
OUTPUT = os.environ['METACLAW_SIDE_NOTCH_OUTPUT']
CSV_ROOT = os.environ['METACLAW_SIDE_NOTCH_CSV_ROOT']
ANALYZE = os.environ.get("METACLAW_SIDE_NOTCH_ANALYZE", "1") != "0"
DESIGN_FILTER = [x.strip() for x in os.environ.get("METACLAW_SIDE_NOTCH_DESIGNS", "").split(",") if x.strip()]
SWEEP_START_GHZ = os.environ.get("METACLAW_SIDE_NOTCH_SWEEP_START_GHZ", "58")
SWEEP_END_GHZ = os.environ.get("METACLAW_SIDE_NOTCH_SWEEP_END_GHZ", "63.5")
SWEEP_STEP_GHZ = os.environ.get("METACLAW_SIDE_NOTCH_SWEEP_STEP_GHZ", "0.05")
SWEEP_NAME = os.environ.get("METACLAW_SIDE_NOTCH_SWEEP_NAME", "Sweep58_63p5GHz")
SWEEP_TYPE = os.environ.get("METACLAW_SIDE_NOTCH_SWEEP_TYPE", "Discrete")
RENORMALIZE_PORTS = os.environ.get("METACLAW_SIDE_NOTCH_RENORMALIZE", "0") == "1"

GUIDE_A = 3.76
GUIDE_B = 1.88
GUIDE_L = 10.0
WALL_T = 0.40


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
    return name


def unite_named(editor, names):
    names = [name for name in names if name]
    if len(names) <= 1:
        return names[0] if names else ""
    try:
        editor.Unite(
            ["NAME:Selections", "Selections:=", ",".join(names)],
            ["NAME:UniteParameters", "KeepOriginals:=", False],
        )
    except Exception:
        log("unite skipped for %s" % ",".join(names))
    return names[0]


def names_with_prefix(editor, prefix):
    try:
        return [str(name) for name in editor.GetObjectsInGroup("Solids") if str(name).startswith(prefix)]
    except Exception:
        return []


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
            "RenormalizeAllTerminals:=", RENORMALIZE_PORTS,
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
            "MaximumPasses:=", 12,
            "MinimumPasses:=", 2,
            "MinimumConvergedPasses:=", 1,
            "PercentRefinement:=", 25,
            "IsEnabled:=", True,
        ],
    )
    analysis.InsertFrequencySweep(
        "Setup60GHz",
        [
            "NAME:" + SWEEP_NAME,
            "IsEnabled:=", True,
            "RangeType:=", "LinearStep",
            "RangeStart:=", SWEEP_START_GHZ + "GHz",
            "RangeEnd:=", SWEEP_END_GHZ + "GHz",
            "RangeStep:=", SWEEP_STEP_GHZ + "GHz",
            "Type:=", SWEEP_TYPE,
            "SaveFields:=", False,
            "SaveRadFields:=", False,
        ],
    )
    report = design.GetModule("ReportSetup")
    report.CreateReport(
        "SideNotch_Sparams",
        "Modal Solution Data",
        "Rectangular Plot",
        "Setup60GHz : " + SWEEP_NAME,
        [],
        ["Freq:=", ["All"]],
        [
            "X Component:=", "Freq",
            "Y Component:=", ["dB(S(Port2,Port1))", "dB(S(Port1,Port2))", "dB(S(Port1,Port1))", "dB(S(Port2,Port2))"],
        ],
        [],
    )


def add_main_guide(editor, spec):
    a = GUIDE_A
    b = GUIDE_B
    L = GUIDE_L
    wt = WALL_T
    x0 = -L / 2.0
    create_box(editor, "air_main_guide", "air", x0, -a / 2, 0, L, a, b, "(180 220 255)", 0.88, True)
    create_box(editor, "cond_main_top", "pec", x0, -a / 2 - wt, b, L, a + 2 * wt, wt, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_main_bottom", "pec", x0, -a / 2 - wt, -wt, L, a + 2 * wt, wt, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_main_left_wall", "pec", x0, -a / 2 - wt, 0, L, wt, b, "(255 135 20)", 0.05, False)
    ap = min(float(spec.get("coupling_x", 0.0)), float(spec.get("cavity_x", 0.0)))
    if ap <= 0.0:
        create_box(editor, "cond_main_right_wall", "pec", x0, a / 2, 0, L, wt, b, "(255 135 20)", 0.05, False)
        return
    left_len = L / 2.0 - ap / 2.0
    right_len = L / 2.0 - ap / 2.0
    if left_len > 1e-6:
        create_box(editor, "cond_main_right_wall_left", "pec", x0, a / 2, 0, left_len, wt, b, "(255 135 20)", 0.05, False)
    if right_len > 1e-6:
        create_box(editor, "cond_main_right_wall_right", "pec", ap / 2, a / 2, 0, right_len, wt, b, "(255 135 20)", 0.05, False)
    create_box(editor, "air_coupling_window", "air", -ap / 2, a / 2, 0, ap, wt, b, "(180 220 255)", 0.88, True)


def add_side_cavity(editor, spec):
    cx = float(spec.get("cavity_x", 0.0))
    depth = float(spec.get("cavity_depth", 0.0))
    coupling = float(spec.get("coupling_x", 0.0))
    if cx <= 0.0 or depth <= 0.0 or coupling <= 0.0:
        return
    a = GUIDE_A
    b = GUIDE_B
    wt = WALL_T
    side_y0 = a / 2 + wt
    side_y1 = side_y0 + depth
    x0 = -cx / 2
    create_box(editor, "air_side_cavity", "air", x0, side_y0, 0, cx, depth, b, "(180 220 255)", 0.88, True)
    create_box(editor, "cond_side_top", "pec", x0 - wt, a / 2, b, cx + 2 * wt, depth + 2 * wt, wt, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_side_bottom", "pec", x0 - wt, a / 2, -wt, cx + 2 * wt, depth + 2 * wt, wt, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_side_far_wall", "pec", x0 - wt, side_y1, 0, cx + 2 * wt, wt, b, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_side_left_end", "pec", x0 - wt, side_y0, 0, wt, depth, b, "(255 135 20)", 0.05, False)
    create_box(editor, "cond_side_right_end", "pec", x0 + cx, side_y0, 0, wt, depth, b, "(255 135 20)", 0.05, False)


def build_design(project, spec):
    name = spec["name"]
    log("insert design %s" % name)
    project.InsertDesign("HFSS", name, "DrivenModal", "")
    design = project.SetActiveDesign(name)
    editor = design.SetActiveEditor("3D Modeler")
    editor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    add_main_guide(editor, spec)
    add_side_cavity(editor, spec)
    unite_named(editor, names_with_prefix(editor, "air_"))
    unite_named(editor, names_with_prefix(editor, "cond_"))
    boundary = design.GetModule("BoundarySetup")
    assign_wave_port(boundary, "Port1", face_at_x(editor, "air_main_guide", -GUIDE_L / 2.0))
    assign_wave_port(boundary, "Port2", face_at_x(editor, "air_main_guide", GUIDE_L / 2.0))
    add_setup_and_report(design)
    return spec.copy()


def read_float(text):
    return float(str(text).strip())


def score_csv(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                rows.append((read_float(row[0]), read_float(row[1]), read_float(row[2]), read_float(row[3]), read_float(row[4])))
            except Exception:
                pass
    if not rows:
        return {}
    target = 60.0
    at60 = min(rows, key=lambda r: abs(r[0] - target))
    band = [r for r in rows if 58.0 <= r[0] <= 63.5]
    notch = min(band, key=lambda r: r[1])
    left = [r[1] for r in rows if 58.0 <= r[0] <= 59.5]
    right = [r[1] for r in rows if 60.5 <= r[0] <= 63.5]
    left_worst = min(left) if left else None
    right_worst = min(right) if right else None
    left_avg = sum(left) / len(left) if left else None
    right_avg = sum(right) / len(right) if right else None
    passes = at60[1] <= -10.0 and left_worst is not None and right_worst is not None and left_worst >= -1.0 and right_worst >= -1.0
    return {
        "s21_db_at_60": at60[1],
        "s12_db_at_60": at60[2],
        "s11_db_at_60": at60[3],
        "notch_freq_ghz": notch[0],
        "notch_s21_db": notch[1],
        "left_passband_worst_db": left_worst,
        "left_passband_avg_db": left_avg,
        "right_passband_worst_db": right_worst,
        "right_passband_avg_db": right_avg,
        "passes_new_spec": passes,
    }


def read_report_csv(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                rows.append((read_float(row[0]), read_float(row[1]), read_float(row[2]), read_float(row[3]), read_float(row[4])))
            except Exception:
                pass
    return rows


def write_normalized_csv(raw_path, baseline_rows):
    if not baseline_rows:
        return {}
    baseline = {round(row[0], 9): row for row in baseline_rows}
    rows = []
    with open(raw_path, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                freq = read_float(row[0])
                base = baseline.get(round(freq, 9))
                if base is None:
                    continue
                s21_norm = read_float(row[1]) - base[1]
                s12_norm = read_float(row[2]) - base[2]
                s11_raw = read_float(row[3])
                rows.append((freq, s21_norm, s12_norm, s11_raw))
            except Exception:
                pass
    if not rows:
        return {}
    norm_path = raw_path[:-4] + "_normalized.csv"
    capsule_require_new([norm_path])
    with open(norm_path, "w") as f:
        writer = csv.writer(f)
        writer.writerow(["Freq [GHz]", "dB(S21_norm_to_baseline) []", "dB(S12_norm_to_baseline) []", "dB(S11_raw) []"])
        writer.writerows(rows)
    at60 = min(rows, key=lambda r: abs(r[0] - 60.0))
    band = [r for r in rows if 58.0 <= r[0] <= 63.5]
    notch = min(band, key=lambda r: r[1])
    left = [r[1] for r in rows if 58.0 <= r[0] <= 59.5]
    right = [r[1] for r in rows if 60.5 <= r[0] <= 63.5]
    left_worst = min(left) if left else None
    right_worst = min(right) if right else None
    left_avg = sum(left) / len(left) if left else None
    right_avg = sum(right) / len(right) if right else None
    passes = at60[1] <= -10.0 and left_worst is not None and right_worst is not None and left_worst >= -1.0 and right_worst >= -1.0
    return {
        "normalized_csv": norm_path,
        "norm_s21_db_at_60": at60[1],
        "norm_s12_db_at_60": at60[2],
        "norm_notch_freq_ghz": notch[0],
        "norm_notch_s21_db": notch[1],
        "norm_left_passband_worst_db": left_worst,
        "norm_left_passband_avg_db": left_avg,
        "norm_right_passband_worst_db": right_worst,
        "norm_right_passband_avg_db": right_avg,
        "passes_normalized_new_spec": passes,
    }


def specs():
    return [
        {"name": "through_guide_baseline", "cavity_x": 0.0, "cavity_depth": 0.0, "coupling_x": 0.0},
        {"name": "side_cav_x376_d300_c040", "cavity_x": 3.76, "cavity_depth": 3.00, "coupling_x": 0.40},
        {"name": "side_cav_x376_d320_c040", "cavity_x": 3.76, "cavity_depth": 3.20, "coupling_x": 0.40},
        {"name": "side_cav_x376_d335_c040", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 0.40},
        {"name": "side_cav_x376_d350_c040", "cavity_x": 3.76, "cavity_depth": 3.50, "coupling_x": 0.40},
        {"name": "side_cav_x376_d335_c060", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 0.60},
        {"name": "side_cav_x376_d335_c080", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 0.80},
        {"name": "side_cav_x350_d350_c040", "cavity_x": 3.50, "cavity_depth": 3.50, "coupling_x": 0.40},
        {"name": "side_cav_x330_d360_c040", "cavity_x": 3.30, "cavity_depth": 3.60, "coupling_x": 0.40},
        {"name": "tstub_x376_d315_c120", "cavity_x": 3.76, "cavity_depth": 3.15, "coupling_x": 1.20},
        {"name": "tstub_x376_d318_c120", "cavity_x": 3.76, "cavity_depth": 3.18, "coupling_x": 1.20},
        {"name": "tstub_x376_d320_c120", "cavity_x": 3.76, "cavity_depth": 3.20, "coupling_x": 1.20},
        {"name": "tstub_x376_d3205_c120", "cavity_x": 3.76, "cavity_depth": 3.205, "coupling_x": 1.20},
        {"name": "tstub_x376_d322_c120", "cavity_x": 3.76, "cavity_depth": 3.22, "coupling_x": 1.20},
        {"name": "tstub_x376_d325_c120", "cavity_x": 3.76, "cavity_depth": 3.25, "coupling_x": 1.20},
        {"name": "tstub_x376_d335_c120", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 1.20},
        {"name": "tstub_x376_d345_c120", "cavity_x": 3.76, "cavity_depth": 3.45, "coupling_x": 1.20},
        {"name": "tstub_x376_d318_c140", "cavity_x": 3.76, "cavity_depth": 3.18, "coupling_x": 1.40},
        {"name": "tstub_x376_d320_c140", "cavity_x": 3.76, "cavity_depth": 3.20, "coupling_x": 1.40},
        {"name": "tstub_x376_d322_c140", "cavity_x": 3.76, "cavity_depth": 3.22, "coupling_x": 1.40},
        {"name": "tstub_x376_d318_c160", "cavity_x": 3.76, "cavity_depth": 3.18, "coupling_x": 1.60},
        {"name": "tstub_x376_d320_c160", "cavity_x": 3.76, "cavity_depth": 3.20, "coupling_x": 1.60},
        {"name": "tstub_x376_d322_c160", "cavity_x": 3.76, "cavity_depth": 3.22, "coupling_x": 1.60},
        {"name": "tstub_x376_d335_c180", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 1.80},
        {"name": "tstub_x376_d335_c240", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 2.40},
        {"name": "tstub_x376_d335_c300", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 3.00},
        {"name": "tstub_x376_d335_c376", "cavity_x": 3.76, "cavity_depth": 3.35, "coupling_x": 3.76},
        {"name": "tstub_x376_d325_c376", "cavity_x": 3.76, "cavity_depth": 3.25, "coupling_x": 3.76},
        {"name": "tstub_x376_d345_c376", "cavity_x": 3.76, "cavity_depth": 3.45, "coupling_x": 3.76},
    ]


def cleanup_output():
    base = os.path.splitext(OUTPUT)[0]
    capsule_require_new([OUTPUT, OUTPUT + ".lock", base + ".aedtresults", base + ".pyaedt"])
    out_dir = os.path.dirname(OUTPUT)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)


def write_summary(built, results):
    path = "%s_summary.yaml" % CSV_ROOT
    capsule_write_progress(path, {
                "project": OUTPUT,
                "topology": "WR15-like through guide with side-coupled resonant cavity",
                "new_spec": "S21/S12 <= -10 dB at 60 GHz and >= -1 dB in 58-59.5 and 60.5-63.5 GHz passbands",
                "built": built,
                "results": results,
            })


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
    selected = specs()
    if DESIGN_FILTER:
        selected = [s for s in selected if s["name"] in DESIGN_FILTER]
    built = [build_design(project, spec) for spec in selected]
    project.SaveAs(OUTPUT, True)
    log("saved %s" % OUTPUT)
    results = []
    baseline_rows = []
    if ANALYZE:
        for spec in selected:
            csv_path = "%s_%s.csv" % (CSV_ROOT, spec["name"])
            metric = {"design": spec["name"], "csv": csv_path}
            try:
                design = project.SetActiveDesign(spec["name"])
                log("analyze %s" % spec["name"])
                design.Analyze("Setup60GHz")
                report = design.GetModule("ReportSetup")
                capsule_require_new([csv_path])
                report.ExportToFile("SideNotch_Sparams", csv_path, False)
                metric.update(score_csv(csv_path))
                if spec["name"] == "through_guide_baseline":
                    baseline_rows = read_report_csv(csv_path)
                elif baseline_rows:
                    metric.update(write_normalized_csv(csv_path, baseline_rows))
                metric["status"] = "ok"
                project.Save()
                log("metrics %s" % capsule_document(metric))
            except Exception:
                metric["status"] = "failed"
                metric["error"] = traceback.format_exc()
                log("analysis failed %s" % spec["name"])
                log(metric["error"])
            results.append(metric)
            write_summary(built, results)
    project.Save()
    log("done")


try:
    main()
except Exception:
    log("fatal")
    log(traceback.format_exc())
    raise
