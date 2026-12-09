"""Freeze the canonical safe YAML parser into the authenticated HFSS bootstrap.

This is source generation only. The bootstrap never resolves an untrusted
parser path and never executes document content. No solver or installer runs.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
START = "# BEGIN GENERATED CANONICAL YAML CODEC\n"
END = "# END GENERATED CANONICAL YAML CODEC\n"


def projection(root=ROOT):
    source = (root / "python/metaclaw_core/yaml_io.py").read_text(encoding="utf-8")
    return START + "_YAML_CODEC_SOURCE = " + repr(source) + "\n" + END


def expected(root=ROOT, name="managed_runtime.py"):
    path = root / "python/metaclaw_hfss/runtime" / name
    current = path.read_text(encoding="utf-8")
    start = current.index(START)
    end = current.index(END, start) + len(END)
    return path, current, current[:start] + projection(root) + current[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name in ("native_protocol.py", "managed_runtime.py", "../../metaclaw_solvers/aedt_templates/native_worker.py"):
        path, current, proposed = expected(name=name)
        if args.check:
            if current != proposed:
                raise SystemExit(f"HFSS frozen YAML parser projection is stale: {name}.")
        else:
            path.write_text(proposed, encoding="utf-8", newline="\n")
    protocol = (ROOT / "python/metaclaw_hfss/runtime/native_protocol.py").read_text(encoding="utf-8")
    for name in ("bootstrap.py", "license_executor.py", "supervisor.py", "com_import_probe.py", "design_host.py", "../../simulation/hfss_license_gate.py", "../../simulation/filterlib/hydra_r3d_hfss_bootstrap.py", "../../simulation/filterlib/hydra_r3d_native_script_supervisor.py"):
        path = ROOT / "python/metaclaw_hfss/runtime" / name
        current = path.read_text(encoding="utf-8")
        start_marker, end_marker = "# BEGIN GENERATED HFSS NATIVE PROTOCOL\n", "# END GENERATED HFSS NATIVE PROTOCOL\n"
        start = current.index(start_marker)
        end = current.index(end_marker, start) + len(end_marker)
        proposed = current[:start] + start_marker + "_NATIVE_PROTOCOL_SOURCE = " + repr(protocol) + "\n" + end_marker + current[end:]
        if args.check:
            if current != proposed:
                raise SystemExit(f"HFSS frozen native protocol projection is stale: {name}.")
        else:
            path.write_text(proposed, encoding="utf-8", newline="\n")
    path = ROOT / "skills/hfss-desktop-pyaedt/scripts/lib/HfssV242LicenseGate.psm1"
    current = path.read_text(encoding="utf-8")
    start_marker = "# BEGIN GENERATED METACLAW YAML DATA WRITER\n"
    end_marker = "# END GENERATED METACLAW YAML DATA WRITER\n"
    start = current.index(start_marker)
    end = current.index(end_marker, start) + len(end_marker)
    writer = runpy.run_path(str(ROOT / "python/metaclaw_core/powershell_yaml.py"))["DATA_DOCUMENT_WRITER"]
    proposed = current[:start] + start_marker + writer + end_marker + current[end:]
    if args.check:
        if current != proposed:
            raise SystemExit("HFSS PowerShell YAML writer projection is stale.")
    else:
        path.write_text(proposed, encoding="utf-8", newline="\n")
    path = ROOT / "python/simulation/filterlib/hydra_r3d_native_internal_canary.py"
    current = path.read_text(encoding="utf-8")
    start_marker, end_marker = "# BEGIN GENERATED CANONICAL IRONPYTHON YAML WRITER\n", "# END GENERATED CANONICAL IRONPYTHON YAML WRITER\n"
    start, end = current.index(start_marker), current.index(end_marker) + len(end_marker)
    module = runpy.run_path(str(ROOT / "python/metaclaw_core/ironpython_yaml.py"))
    proposed = current[:start] + start_marker + module["writer_source"]() + end_marker + current[end:]
    if args.check:
        if current != proposed:
            raise SystemExit("IronPython canonical writer projection is stale.")
    else:
        path.write_text(proposed, encoding="utf-8", newline="\n")
    print("HFSS frozen YAML parser projections are current." if args.check else "Generated authenticated HFSS YAML parser projections.")



if __name__ == "__main__":
    main()
