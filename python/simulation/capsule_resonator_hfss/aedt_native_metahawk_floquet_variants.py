# Native AEDT builder for MetaHawk-template Floquet resonator variants.
#
# Stage using native_stage.py before any separately authorized native invocation.
#
# Required environment:
#   Use native_stage.py --specs to parse a current YAML list before staging.

import csv
if "CAPSULE_EXECUTION_ID" not in globals() or "capsule_write_record" not in globals():
    raise RuntimeError("Use the source-only native_stage.py entrypoint before native execution")
import math
import os
import time
import traceback

SOURCE_TEMPLATE = os.environ['METACLAW_METAHAWK_TEMPLATE']
OUTPUT_DIR = os.environ['METACLAW_METAGRASP_HFSS']
LOG = os.environ['METACLAW_NATIVE_LOG']

TEMPLATE_DESIGN = "amc_chessboard_paper"
SUPER_MM = 3.96
HALF_MM = SUPER_MM / 2.0
F_START_GHZ = 58.0
F_STOP_GHZ = 63.5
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
    return ("%.9gmm" % float(value))


def mat(name):
    return '"%s"' % name


def add_material(project, name, epsr, tand):
    manager = project.GetDefinitionManager()
    args = [
        "NAME:" + name,
        "CoordinateSystemType:=",
        "Cartesian",
        "BulkOrSurfaceType:=",
        1,
        [
            "NAME:PhysicsTypes",
            "set:=",
            ["Electromagnetic"],
        ],
        "permittivity:=",
        str(epsr),
        "dielectric_loss_tangent:=",
        str(tand),
        "conductivity:=",
        "0",
    ]
    try:
        manager.AddMaterial(args)
    except Exception:
        try:
            manager.EditMaterial(name, args)
        except Exception:
            log("material add/edit skipped for %s" % name)


def create_box(editor, name, material, x, y, z, dx, dy, dz, color="(230 120 40)", transparency=0.05, solve_inside=False):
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
            mat(material),
            "SolveInside:=",
            bool(solve_inside),
        ],
    )


def delete_template_geometry(editor):
    names = ["ground_cpla", "paper_spacer", "patch_A_0", "patch_A_1", "patch_B_0", "patch_B_1"]
    try:
        editor.Delete(["NAME:Selections", "Selections:=", ",".join(names)])
    except Exception:
        log("template geometry delete skipped or partial")


def unite(editor, names):
    if len(names) <= 1:
        return
    try:
        editor.Unite(
            ["NAME:Selections", "Selections:=", ",".join(names)],
            ["NAME:UniteParameters", "KeepOriginals:=", False],
        )
    except Exception:
        log("unite skipped for %s" % ",".join(names))


def add_bar(editor, names, prefix, cx, cy, z, sx, sy, sz):
    name = "%s_%d" % (prefix, len(names))
    create_box(editor, name, "pec", cx - sx / 2.0, cy - sy / 2.0, z, sx, sy, sz, solve_inside=False)
    names.append(name)


def add_planar_srr_layer(editor, names, prefix, outer_x, outer_y, w, gap, z, t, gap_side):
    add_bar(editor, names, prefix, 0.0, outer_y / 2.0 - w / 2.0, z, outer_x, w, t)
    add_bar(editor, names, prefix, 0.0, -outer_y / 2.0 + w / 2.0, z, outer_x, w, t)
    side_h = max(0.05, (outer_y - gap) / 2.0)
    continuous_x = -outer_x / 2.0 + w / 2.0 if gap_side == "right" else outer_x / 2.0 - w / 2.0
    split_x = outer_x / 2.0 - w / 2.0 if gap_side == "right" else -outer_x / 2.0 + w / 2.0
    add_bar(editor, names, prefix, continuous_x, 0.0, z, w, outer_y, t)
    add_bar(editor, names, prefix, split_x, gap / 2.0 + side_h / 2.0, z, w, side_h, t)
    add_bar(editor, names, prefix, split_x, -gap / 2.0 - side_h / 2.0, z, w, side_h, t)


def add_broadside_srr_pair(editor, spec):
    outer_x = float(spec.get("outer_x_mm", 1.80))
    outer_y = float(spec.get("outer_y_mm", 1.35))
    top_scale = float(spec.get("top_scale", 1.0))
    w = float(spec.get("width_mm", 0.50))
    gap = float(spec.get("gap_mm", 0.50))
    gap2 = float(spec.get("gap2_mm", gap) if spec.get("gap2_mm", None) is not None else gap)
    support_t = float(spec.get("support_t_mm", 0.20))
    t = float(spec.get("conductor_t_mm", 0.20))
    sep = float(spec.get("separation_mm", 0.35))
    z1 = support_t
    z2 = z1 + t + sep
    bot = []
    top = []
    add_planar_srr_layer(editor, bot, "res_bc_srr_bot", outer_x, outer_y, w, gap, z1, t, "right")
    add_planar_srr_layer(editor, top, "res_bc_srr_top", outer_x * top_scale, outer_y * top_scale, w, gap2, z2, t, "left")
    unite(editor, bot)
    unite(editor, top)


def add_single_srr(editor, spec):
    outer_x = float(spec.get("outer_x_mm", 2.26))
    outer_y = float(spec.get("outer_y_mm", 1.70))
    w = float(spec.get("width_mm", 0.50))
    gap = float(spec.get("gap_mm", 0.50))
    support_t = float(spec.get("support_t_mm", 0.20))
    t = float(spec.get("conductor_t_mm", 0.20))
    names = []
    add_planar_srr_layer(editor, names, "res_single_srr", outer_x, outer_y, w, gap, support_t, t, "right")
    unite(editor, names)


def add_support(editor, spec):
    support_t = float(spec.get("support_t_mm", 0.20))
    create_box(
        editor,
        "pla_support",
        "Bambu_PLA",
        -HALF_MM,
        -HALF_MM,
        0.0,
        SUPER_MM,
        SUPER_MM,
        support_t,
        color="(120 180 255)",
        transparency=0.55,
        solve_inside=True,
    )


def configure_setup(design):
    analysis = design.GetModule("AnalysisSetup")
    analysis.EditSetup(
        "Setup1",
        [
            "NAME:Setup1",
            "SolveType:=",
            "Single",
            "Frequency:=",
            "60GHz",
            "MaxDeltaS:=",
            0.02,
            "UseMatrixConv:=",
            False,
            "MaximumPasses:=",
            10,
            "MinimumPasses:=",
            1,
            "MinimumConvergedPasses:=",
            1,
            "PercentRefinement:=",
            30,
            "IsEnabled:=",
            True,
        ],
    )
    analysis.EditFrequencySweep(
        "Setup1",
        "Sweep_YM51HD",
        [
            "NAME:Sweep_YM51HD",
            "IsEnabled:=",
            True,
            "RangeType:=",
            "LinearCount",
            "RangeStart:=",
            "58GHz",
            "RangeEnd:=",
            "63.5GHz",
            "RangeCount:=",
            F_POINTS,
            "Type:=",
            "Interpolating",
            "SaveFields:=",
            False,
            "SaveRadFields:=",
            False,
            "InterpTolerance:=",
            0.5,
            "InterpMaxSolns:=",
            250,
            "InterpMinSolns:=",
            0,
            "InterpMinSubranges:=",
            1,
            "ExtrapToDC:=",
            False,
            "InterpUseS:=",
            True,
            "InterpUsePortImped:=",
            False,
            "InterpUsePropConst:=",
            True,
            "UseDerivativeConvergence:=",
            False,
            "InterpDerivTolerance:=",
            0.2,
            "UseFullBasis:=",
            True,
            "EnforcePassivity:=",
            True,
            "PassivityErrorTolerance:=",
            0.0001,
            "EnforceCausality:=",
            False,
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
    report_name = "Native_MetaHawk_Floquet_Sparams"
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
    log("opening template for %s" % spec["name"])
    desktop.OpenProject(SOURCE_TEMPLATE)
    time.sleep(3)
    project = desktop.GetActiveProject()
    project.SaveAs(output, True)
    project = desktop.GetActiveProject()
    saved_name = project.GetName()
    log("active project after saveas %s" % saved_name)
    try:
        project = desktop.SetActiveProject(project.GetName())
        log("desktop active project reset %s" % project.GetName())
    except Exception:
        log("desktop SetActiveProject skipped")
    time.sleep(1)
    try:
        log("design list %s" % str(list(project.GetTopDesignList())))
    except Exception:
        log("could not read design list")
    try:
        design = project.SetActiveDesign(TEMPLATE_DESIGN)
        log("active design set %s" % TEMPLATE_DESIGN)
    except Exception:
        try:
            design = project.GetDesign(TEMPLATE_DESIGN)
            log("design fetched with GetDesign %s" % TEMPLATE_DESIGN)
        except Exception:
            design = project.GetActiveDesign()
            if design is None:
                raise RuntimeError("Could not obtain active design %s after SaveAs" % TEMPLATE_DESIGN)
            log("active design fallback %s" % design.GetName())
    editor = design.SetActiveEditor("3D Modeler")
    try:
        editor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    except Exception:
        log("SetModelUnits skipped; MetaHawk template is already in mm")
    add_material(project, "Bambu_PLA", 2.57, 0.015)
    delete_template_geometry(editor)
    add_support(editor, spec)
    family = spec.get("family")
    if family == "broadside_srr_pair":
        add_broadside_srr_pair(editor, spec)
    elif family == "srr":
        add_single_srr(editor, spec)
    else:
        raise RuntimeError("native variant builder does not support family %s" % family)
    configure_setup(design)
    project.Save()
    if bool(spec.get("solve", True)):
        log("analyzing %s" % spec["name"])
        design.Analyze("Setup1")
        export_sparams(design, csv_path)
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
        raise RuntimeError("Staged YAML specs must contain at least one spec")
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
