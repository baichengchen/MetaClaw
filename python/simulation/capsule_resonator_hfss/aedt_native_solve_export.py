# Native AEDT solve/export helper. Run by ansysedt.exe -RunScriptAndExit.

import os
import time
import traceback

LOG = os.environ.get("METACLAW_AEDT_SOLVE_LOG", os.path.join(os.getcwd(), "aedt_native_solve_export.log"))
PROJECT = os.environ.get("METACLAW_AEDT_PROJECT", "")
DESIGN = os.environ.get("METACLAW_AEDT_DESIGN", "")
SETUP = os.environ.get("METACLAW_AEDT_SETUP", "Setup60GHz")
SWEEP = os.environ.get("METACLAW_AEDT_SWEEP", "Sweep55_70GHz")
CSV = os.environ.get("METACLAW_AEDT_CSV", os.path.join(os.getcwd(), "aedt_native_sparams.csv"))
EXPRESSIONS = [item.strip() for item in os.environ.get("METACLAW_AEDT_EXPRESSIONS", "dB(S(Port2,Port1)),dB(S(Port1,Port1))").split(",") if item.strip()]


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


def main():
    if not PROJECT:
        raise RuntimeError("METACLAW_AEDT_PROJECT is required")
    if not DESIGN:
        raise RuntimeError("METACLAW_AEDT_DESIGN is required")
    out_dir = os.path.dirname(CSV)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    log("opening project %s" % PROJECT)
    ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
    desktop = globals().get("oDesktop", None)
    if desktop is None:
        desktop = getattr(ScriptEnv, "oDesktop", None)
    if desktop is None:
        raise RuntimeError("AEDT ScriptEnv did not expose oDesktop")
    desktop.OpenProject(PROJECT)
    project = desktop.GetActiveProject()
    log("active project %s" % project.GetName())
    design = project.SetActiveDesign(DESIGN)
    log("active design %s" % DESIGN)
    log("analyzing %s" % SETUP)
    try:
        design.Analyze(SETUP)
    except Exception:
        log("design.Analyze failed; trying AnalyzeAll")
        log(traceback.format_exc())
        design.AnalyzeAll()
    report = design.GetModule("ReportSetup")
    report_name = "Native_Export_Sparams"
    try:
        report.DeleteReports([report_name])
    except Exception:
        pass
    setup_sweep = "%s : %s" % (SETUP, SWEEP)
    log("creating report %s with %s" % (report_name, ",".join(EXPRESSIONS)))
    report.CreateReport(
        report_name,
        "Modal Solution Data",
        "Rectangular Plot",
        setup_sweep,
        [],
        ["Freq:=", ["All"]],
        ["X Component:=", "Freq", "Y Component:=", EXPRESSIONS],
        [],
    )
    log("exporting %s" % CSV)
    report.ExportToFile(report_name, CSV, False)
    project.Save()
    log("done")


try:
    main()
except Exception:
    log("fatal error")
    log(traceback.format_exc())
    raise
