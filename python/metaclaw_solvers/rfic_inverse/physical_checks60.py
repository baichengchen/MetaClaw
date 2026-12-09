"""Import actual, candidate-bound scoped PDK evidence without launching tools."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path, PurePosixPath
import shutil
import xml.etree.ElementTree as ET

from metaclaw_core import yaml_io
from .contract60 import validate_scene

NOT_RUN = "Official DRC and independent extracted LVS have not run for this new candidate"
FILES = ("candidate.yaml","layout.gds","intended-lvs.cir","execution-intent.yaml","ledger-snapshot.yaml",
         "drc/result.yaml","drc/result.lyrdb","drc/input.gds","drc/native.log","drc/stdout.log","drc/stderr.log",
         "lvs/result.yaml","lvs/result.lvsdb","lvs/input.gds","lvs/native.log","lvs/stdout.log","lvs/stderr.log",
         "lvs/extracted.cir","lvs/schematic.cir")


def _physical_identity(scene):
    # New explanatory remediation notes do not change a checked physical
    # design. Every operational partition field remains part of the binding.
    partition=deepcopy(scene["partition"])
    for name in ("reference_port_status","local_return_remediation"):
        partition.pop(name,None)
    return {**{key:scene[key] for key in ("schema","study_id","candidate_id","parent_candidate_id",
              "family_id","revision","units","parameters","bias","netlist","numerical_geometry")},
            "layout":{key:scene["layout"][key] for key in ("layers","flattened_shapes","physical_pins","labels","instances","bounds_um")},
            "partition":partition}


def _path(text):
    return PurePosixPath(str(text).replace("\\","/"))


def _gds_identity(scene, path):
    """Compare exact exported polygons on the declared 1 nm GDS grid."""
    import gdstk
    library=gdstk.read_gds(path)
    tops=library.top_level()
    if len(tops)!=1 or tops[0].name!="rfic60" or library.unit!=1e-6 or library.precision!=1e-9:
        raise ValueError("Native source GDS has a different cell or units")
    expected={}; actual={}
    for shape in scene["layout"]["flattened_shapes"]:
        _,ln,dt=shape["layer_id"].split(":");key=(int(ln),int(dt))
        p=gdstk.Polygon(shape["outer_um"])
        polygons=gdstk.boolean(p,[gdstk.Polygon(r) for r in shape["holes_um"]],"not",precision=.001) if shape["holes_um"] else [p]
        expected.setdefault(key,[]).extend(polygons)
    for p in tops[0].get_polygons():actual.setdefault((p.layer,p.datatype),[]).append(p)
    if set(actual)!=set(expected):raise ValueError("Native GDS layer set differs from the canonical candidate")
    for key in expected:
        if gdstk.boolean(expected[key],actual[key],"xor",precision=.001):
            raise ValueError("Native GDS polygons differ from the canonical candidate")
    labels={(p.text,tuple(round(v,6) for v in p.origin),p.layer,p.texttype) for p in tops[0].get_labels()}
    for port in scene["ports"]:
        if port["id"] in ("RF_IN","RF_OUT","VBIAS","VCC"):
            plane=port["reference_plane"]
            label=port.get("gds_label")
            origin=label["origin_um"] if label else plane["contact_position_um"][:2]
            layer_id=label["layer_id"] if label else plane["layer_id"]
            expected_label=(port["id"],tuple(round(v,6) for v in origin),int(layer_id.split(":")[1]),25)
            if expected_label not in labels:raise ValueError("Native GDS external terminal label differs")
    if ("VSS",(140.,10.),134,25) not in labels:raise ValueError("Native GDS return label differs")


def load_physical_checks(scene, root):
    """Import only a complete exact-candidate, strict native DRC/LVS pair."""
    validate_scene(scene)
    root=Path(root)
    for name in FILES:
        if not (root/name).is_file():raise ValueError("Required raw physical-check evidence is missing: "+name)
    source=yaml_io.read_yaml(root/"candidate.yaml")
    validate_scene(source)
    if _physical_identity(source)!=_physical_identity(scene):
        raise ValueError("Physical checks belong to a different candidate, geometry, bias or partition")
    _gds_identity(scene,root/"layout.gds")
    ledger=yaml_io.read_yaml(root/"ledger-snapshot.yaml")
    executions={row["id"]:row for row in ledger["executions"]}
    intent=yaml_io.read_yaml(root/"execution-intent.yaml")
    if intent["allocation"]!=ledger["allocation"]:
        raise ValueError("Physical-check allocation differs from its frozen intent")
    source_bytes=(root/"layout.gds").read_bytes()
    results={}
    for mode in ("drc","lvs"):
        result=yaml_io.read_yaml(root/mode/"result.yaml")
        receipt=result.get("receipt",{})
        if (result.get("schema")!="metahz.rfic-official-PDK-check/1" or result.get("mode")!=mode
                or result.get("engine")!="KLayout 0.30.5" or result.get("source_top")!="rfic60"
                or result.get("native_executed") is not True or result.get("passed") is not True
                or receipt.get("exit_code")!=0 or type(receipt.get("exit_code")) is not int
                or receipt.get("status")!="process_completed" or receipt.get("case")!="official_PDK_"+mode
                or receipt.get("engine")!="KLayout 0.30.5" or executions.get(receipt.get("id"))!=receipt):
            raise ValueError("Physical-check native receipt is incomplete, failed or inconsistent: "+mode)
        if source_bytes!=(root/mode/"input.gds").read_bytes():
            raise ValueError("Native check input differs from the retained source GDS")
        recorded_root=_path(result["source_layout"]).parent
        if _path(result["source_layout"]).name!="layout.gds":raise ValueError("Unexpected source GDS binding")
        command=result.get("command",[])
        options={command[i+1].split("=",1)[0]:command[i+1].split("=",1)[1]
                 for i,arg in enumerate(command[:-1]) if arg=="-rd" and "=" in command[i+1]}
        if _path(options.get("input",""))!=recorded_root/mode/"input.gds" or options.get("topcell")!="rfic60":
            raise ValueError("Native command is bound to a different layout")
        log=(root/mode/"native.log").read_text(encoding="utf-8",errors="replace")
        if mode=="drc":
            expected={"threads":"2","tables":"main","density":"false","no_feol":"false","no_beol":"false",
                      "no_offgrid":"false","no_angle":"false","disable_extra_rules":"false"}
            report=ET.parse(root/mode/"result.lyrdb")
            if (any(options.get(k)!=v for k,v in expected.items()) or report.getroot().tag!="report-database"
                    or report.findtext("top-cell")!="rfic60" or report.findall(".//items/item")
                    or result.get("violation_count")!=0 or result.get("violating_categories")!={}
                    or "KLayout DRC run for tables 'main' completed" not in log):
                raise ValueError("Scoped native DRC proof is absent, weakened or inconsistent")
        else:
            expected={"no_simplify":"true","top_lvl_pins":"true","ignore_top_ports_mismatch":"false",
                      "disable_tap_extraction":"false","net_only":"false"}
            if (any(options.get(k)!=v for k,v in expected.items()) or result.get("comparison_requested") is not True
                    or result.get("netlist_match") is not True or result.get("top_port_mismatch_ignored") is not False
                    or result.get("tap_extraction_enabled") is not True or "Congratulations! Netlists match." not in log
                    or "Starting SG13G2 LVS Comparison in strict port mode." not in log
                    or "[layout_netlist] purge_devices: SKIPPED" not in log
                    or not (root/mode/"result.lvsdb").read_text(encoding="utf-8").startswith("#%lvsdb-klayout")
                    or (root/"intended-lvs.cir").read_bytes()!=(root/mode/"schematic.cir").read_bytes()):
                raise ValueError("Strict independent native LVS proof is absent, weakened or inconsistent")
            extracted=(root/mode/"extracted.cir").read_text(encoding="utf-8")
            rows=[line for line in extracted.splitlines() if line.startswith(("Q$","R$","C$"))]
            if len(rows)!=6 or "npn13G2" not in extracted or ".SUBCKT rfic60" not in extracted:
                raise ValueError("Independent extracted six-device netlist is absent")
        results[mode]=dict(status="passed",native_executed=True,execution_id=receipt["id"],
                           completed_at=receipt["finished_at"],source_top="rfic60",evidence=mode+"/result.yaml")
    return dict(schema="metahz.rfic60-physical-check-import/1",candidate_id=scene["candidate_id"],
                source_root=str(root.absolute()),status="scoped_drc_lvs_passed",checks=results,
                scope="Official design-window FEOL/BEOL/grid/angle/main+extra DRC and strict independent LVS; full-die density/finishing excluded",
                physical_rf_qualified=False,canonical_design_mutated=False,required_files=list(FILES))


def copy_physical_checks(source,destination):
    destination=Path(destination)
    destination.mkdir(exist_ok=False)
    for name in FILES:
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(Path(source)/name,target)


def execute_matching_checks(scene, root, *, ledger, pdk_root, executable, timeout_seconds):
    """Run one explicit finite strict PDK pair for a canonical matching member.

    The caller owns process-tree/time/storage admission and the immutable
    campaign ledger. A changed candidate never borrows its parent's native
    checks. No RF solver or model is invoked by this stage.
    """
    from datetime import datetime,timezone
    from .family60 import connectivity_intent
    from .design60 import export_gds60
    from .pdk_checks import run
    if (type(timeout_seconds) is not int or not 1<=timeout_seconds<=300
            or timeout_seconds>ledger.allocation['per_job_seconds']):
        raise ValueError('Explicit bounded native check timeout required')
    snapshot=ledger.snapshot()
    if snapshot['remaining_seconds']<2*timeout_seconds:
        raise ValueError('Both native checks must fit the existing finite allocation')
    schematic=connectivity_intent(scene)
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    yaml_io.write_yaml(root/'candidate.yaml',scene,overwrite=False)
    export_gds60(scene,root/'layout.gds')
    (root/'intended-lvs.cir').write_text(schematic,encoding='ascii')
    intent=dict(schema='metahz.rfic60-execution-intent/1',
        created_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        allocation=deepcopy(ledger.allocation),candidate_id=scene['candidate_id'],
        revision=scene['revision'],geometry='candidate.yaml',gds='layout.gds',
        intended_schematic='intended-lvs.cir',timeout_seconds_per_check=timeout_seconds,
        unchanged_compact_polygon_identity=True,parent_proof_inherited=False,
        native_RF_execution=False,new_model_requests=0,
        scope='Official scoped FEOL/BEOL/grid/angle/main+extra DRC and strict six-device/net LVS; density finishing excluded')
    yaml_io.write_yaml(root/'execution-intent.yaml',intent,overwrite=False)
    results={}
    try:
        for mode in ('drc','lvs'):
            results[mode]=run(mode,root/'layout.gds','rfic60',root/mode,ledger=ledger,
                pdk_root=pdk_root,executable=executable,
                schematic=root/'intended-lvs.cir' if mode=='lvs' else None,timeout=timeout_seconds)
    except Exception as exc:
        yaml_io.write_yaml(root/'native-failure.yaml',dict(type=type(exc).__name__,reason=str(exc)),overwrite=False)
        raise
    finally:
        yaml_io.write_yaml(root/'ledger-snapshot.yaml',ledger.snapshot(),overwrite=False)
    if all(r.get('passed') is True for r in results.values()):
        proof=load_physical_checks(scene,root)
    else:
        proof=dict(schema='metahz.rfic60-physical-check-import/1',candidate_id=scene['candidate_id'],
            status='scoped_drc_lvs_failed',checks={k:dict(passed=v['passed']) for k,v in results.items()},
            physical_rf_qualified=False,canonical_design_mutated=False)
    yaml_io.write_yaml(root/'independent-readback.yaml',proof,overwrite=False)
    return proof
