"""Coordinate geometry-dependent HFSS construction without owning a Desktop."""
from __future__ import annotations
from contextlib import contextmanager
import copy
import hashlib
from pathlib import Path
import time

from . import intent, geometry, ports, data_protocol
from .units import set_native_length_unit


class BuildFailure(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def plan_design(simir):
    from . import materials, setups
    return {"intent": intent.plan(simir), "materials": materials.plan(simir),
            "excitations": ports.plan(simir), "setups": setups.plan(simir),
            "boundary_plan_state": "Computed after native geometry measurements"}


def build_one(hfss, simir, input_dir, output_path, progress=None, *, backend=None,
              normalization=None, planar_step_nodes=None, planar_step_contraction_nodes=None, stl_facet_recovery=None,
              terminal_sheet_recovery=None, original_cad_recovery=None, source_model_units=None, lf_identity=None):
    """Build and save in an empty caller-owned design; caller must close/reopen.

    A normalization callback must preserve the original input and return a new
    document plus explicit receipts. No text description is executed as code.
    """
    from . import boundaries, materials, setups, mesh_operations
    if backend is None:
        from .backend import load_backend
        backend = load_backend()
    h = backend
    began = time.perf_counter()
    report = {"schema": "metaclaw.construction-build-only/2.0", "encoding": data_protocol.ENCODING,
              "source_simir_binding_encoding": data_protocol.ENCODING, "accepted": False,
              "solver_launched": False, "solve_requested": False, "native_reopened": False,
              "phase": "initialization", "phase_seconds": {},
              "source_simir_id": simir.get("metadata", {}).get("id"),
              "source_simir_canonical_sha256": data_protocol.canonical_sha256(simir),
              "input_dir": str(Path(input_dir).resolve()), "output_path": str(Path(output_path).resolve()),
              "helper_sha256": getattr(h, "__source_sha256__", None),
              "omitted": ["Meshing, solving and result exports are not executed during construction"]}

    @contextmanager
    def phase(name):
        report["phase"] = name
        if progress:
            progress(name)
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed=time.perf_counter()-started
            # Phase/error metadata uses the up-front ordinary skeleton reserve.
            report["phase_seconds"][name] = elapsed

    from . import routing_native_records
    evidence_collection=routing_native_records.collecting(simir,report)
    evidence_collection.__enter__()
    try:
        with phase("validate_inputs"):
            working, changes = normalization(simir) if normalization else (copy.deepcopy(simir), [])
            if source_model_units is not None and (normalization is not None or original_cad_recovery is not None
                    or planar_step_nodes is not None or stl_facet_recovery is not None or terminal_sheet_recovery is not None):
                raise ValueError('Source model-unit conversion cannot mix with another geometry repair')
            from .source_model_units import lower as lower_source_model_units
            working, source_units_receipt = lower_source_model_units(working,source_model_units)
            if source_units_receipt is not None:
                report['source_model_unit_conversion'] = source_units_receipt
            from .original_cad import lower_model_units
            working, model_units_receipt = lower_model_units(working,original_cad_recovery)
            if model_units_receipt is not None:
                report['original_cad_model_units'] = model_units_receipt
            report["lowered_simir"], report["lowering_adjustments"] = working, changes
            routing_native_records.update_checked(report,{'design_plan':plan_design(working)},build=True)
            output = Path(output_path).resolve()
            if output.suffix.lower() != ".aedt" or not output.parent.is_dir():
                raise ValueError("Output must be an AEDT path in an existing directory")
            if output.exists():
                raise FileExistsError("Refusing to overwrite a construction output")
            if list(hfss.modeler.object_names):
                raise ValueError("Caller-owned HFSS design must be empty")
            from . import coax_lf_expression
            if coax_lf_expression.selected(working):
                report['coax_lf_fresh_blank']=coax_lf_expression.observe_blank(hfss,working,output,lf_identity)
            elif lf_identity is not None:
                raise ValueError('LF identity cannot alter another construction profile')
            units = working.get("units", {}).get("length")
            if units not in h.HFSS_LENGTH_UNITS:
                raise ValueError("Description must declare supported model length units")
            errors = {}
            for name in ("setup_frequency_errors", "parameter_contract_errors", "frequency_sweep_errors", "setup_sweep_reference_errors", "port_excitation_errors", "transform_errors", "boolean_relation_errors", "mesh_refinement_errors", "material_definition_errors", "material_reference_errors", "source_boundary_lowering_errors"):
                found = getattr(h, name)(working)
                if found:
                    errors[name] = found
            found = h.geometry_lowering_errors(working, input_dir=Path(input_dir))
            if found:
                errors["geometry_lowering_errors"] = found
            if errors:
                report["input_errors"] = h.json_safe(errors)
                raise ValueError("Description contains unsupported or incomplete construction definitions")
            context = {"frames": {frame["id"]: frame for frame in working.get("frames", [])},
                       "length_unit": units, "objects": {}, "input_dir": Path(input_dir),
                       "phase": phase, "intent": report["design_plan"]["intent"], "output_path": output}
            from .planar_bridge import prepare_nodes
            context["planar_step_nodes"] = prepare_nodes(working, input_dir, planar_step_nodes, backend=h,
                contraction_nodes=planar_step_contraction_nodes)
            report["planar_step_selection"] = context["planar_step_nodes"]
            from .stl_recovery import prepare_nodes as prepare_stl
            context["stl_facet_nodes"] = prepare_stl(working, input_dir, stl_facet_recovery, backend=h)
            report["stl_facet_selection"] = context["stl_facet_nodes"]
            from .original_cad import prepare_nodes as prepare_original_cad
            context['original_cad_nodes'] = prepare_original_cad(working,input_dir,original_cad_recovery,backend=h)
            report['original_cad_selection'] = context['original_cad_nodes']
            from .terminal_sheet import prepare as prepare_terminal_sheet
            context['terminal_sheet_recovery'] = prepare_terminal_sheet(working,terminal_sheet_recovery,backend=h)
        with phase("units_and_parameters"):
            solution = h.hfss_project_solution_type(working)
            if not solution:
                raise ValueError("Studies must declare a consistent supported HFSS solution type")
            hfss.solution_type = solution
            from .current_sources import configure_solution_mode
            mode_record = configure_solution_mode(hfss, working)
            if mode_record is not None:
                report["current_composite_mode"] = mode_record
            report["model_unit_binding"] = set_native_length_unit(hfss.modeler, units)
            report.update(solution_type=solution, model_units=units,
                          design_parameters=h.create_design_parameters(hfss, working))
            context['design_parameter_readbacks'] = report['design_parameters']
        from . import pcb_line_canonical
        if pcb_line_canonical.selected(working):
            from . import pcb_line_lowering
            plain = pcb_line_canonical.projection(working)
            pcb_kwargs={'source_contract':pcb_line_canonical.source_for(working)}if pcb_line_canonical.v2(working)else {}
            constructed = pcb_line_lowering.apply(hfss, plain, h, context,**pcb_kwargs)
            report['pcb_line_construction'] = constructed
            for key in ('materials','geometry','boundaries','ports','setups'):
                report.update(constructed[key])
            report['node_object_map'] = {key:h.assignment_names(value) for key,value in context['objects'].items()}
            with phase('save_project'):
                report['pcb_line_saved'] = pcb_line_lowering.save_and_verify(
                    hfss,plain,output,phase='saved_before_reopen',
                    material_bindings=constructed['native_source_geometry']['material_bindings'],**pcb_kwargs)
                report.update(output_bytes=output.stat().st_size,
                    output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),save_returned_true=True)
            report.update(accepted=True,phase='saved_awaiting_reopen',
                pcb_line_solve_ready=False,pcb_line_solve_status='typed2D completion/Gamma route required;3D path pending')
            report['elapsed_seconds'] = time.perf_counter() - began
            return h.json_safe(report)
        routing_native_records.update_checked(report,materials.apply(hfss, working, h, context),build=True)
        report.update(geometry.apply(hfss, working, h, context))
        from . import coax_coupling
        if coax_coupling.selected(working):
            report['coax_material_geometry'] = coax_coupling.material_and_geometry(
                hfss, working, context['objects'], quantities=h.native_quantities)
            surviving = set(hfss.modeler.oeditor.GetObjectsInGroup('Solids'))
            report['literal_material_assignments'] = [row for row in report['literal_material_assignments']
                if row.get('assignment') in surviving]
        routing_native_records.update_checked(report,boundaries.apply(hfss, working, h, context),build=True)
        routing_native_records.update_checked(report,ports.apply(hfss, working, h, context),build=True)
        routing_native_records.update_checked(report,setups.apply(hfss, working, h, context),build=True)
        from . import coax_lf_expression
        if coax_lf_expression.selected(working):
            report['coax_lf_expression'] = coax_lf_expression.apply(hfss, working, report)
        from . import coax_curvature
        if coax_curvature.selected(working):
            report['coax_global_curvature']=coax_curvature.apply(hfss,working)
        from . import antenna_skin_mesh
        if antenna_skin_mesh.plan(working):
            with phase('antenna_copper_skin_mesh'):
                report['antenna_skin_mesh'] = antenna_skin_mesh.apply(hfss, working,
                    {key: h.assignment_names(value) for key, value in context['objects'].items()},
                    report.get('literal_material_assignments', []), union_readback=report.get('antenna_conductor_union'))
        routing_native_records.guard_skeleton(report,build=True)
        with phase("save_project"):
            if hfss.save_project(str(output)) is not True or not output.is_file() or not output.stat().st_size:
                raise RuntimeError("Native save failed to produce a nonempty AEDT project")
            report.update(output_bytes=output.stat().st_size,
                          output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), save_returned_true=True)
        with phase("verify_saved_setup_properties"):
            if coax_lf_expression.selected(working):
                report['coax_lf_expression_saved'] = coax_lf_expression.verify_saved(
                    working, output, hfss, phase='saved_before_reopen', evidence_dir=output.parent,
                    constructor=report['coax_lf_expression']['constructor'],expected_identity=lf_identity)
            if coax_curvature.selected(working):
                report['coax_global_curvature_saved']=coax_curvature.verify_saved(working,output,phase='saved_before_reopen')
            report["saved_setup_verification"] = (coax_lf_expression.verify_saved_setup_records(
                working,output,report["setups"]) if coax_lf_expression.selected(working)
                else setups.verify_saved_setups(output, report["setups"]))
            if report["saved_setup_verification"]["sha256"] != report["output_sha256"]:
                raise RuntimeError("Saved project changed during setup verification")
        with phase("verify_saved_mesh_properties"):
            report["saved_mesh_verification"] = mesh_operations.verify_saved_mesh(
                output, report["mesh_refinements"], report.get("native_mesh_readback", {"operations": []}),
                skin_operations=report.get('antenna_skin_mesh', {}).get('operations', ()),
                **({'row_sink':routing_native_records.retain_list(report.setdefault('saved_mesh_verification',{}),'operations')}
                   if routing_native_records.active() else {}))
            if report["saved_mesh_verification"]["sha256"] != report["output_sha256"]:
                raise RuntimeError("Saved project changed during mesh verification")
        report["node_object_map"] = routing_native_records.retain_mapping(report,'node_object_map',
            {key: h.assignment_names(value) for key, value in context["objects"].items()})
        report.update(accepted=True, phase="saved_awaiting_reopen")
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "phase": report["phase"]}
        diagnostic = getattr(exc, "native_geometry_diagnostic", None)
        if isinstance(diagnostic, dict):
            report["native_geometry_diagnostic"] = h.json_safe(diagnostic)
        source_diagnostic = getattr(exc, "native_source_diagnostic", None)
        if isinstance(source_diagnostic, dict):
            report["native_source_diagnostic"] = h.json_safe(source_diagnostic)
        material_diagnostic = getattr(exc, 'native_material_diagnostic', None)
        if isinstance(material_diagnostic, dict):
            report['native_material_diagnostic'] = h.json_safe(material_diagnostic)
        report["elapsed_seconds"] = time.perf_counter() - began
        routing_native_records.guard_tree(report)
        raise BuildFailure(str(exc), h.json_safe(report)) from exc
    finally:
        evidence_collection.__exit__(None,None,None)
    report["elapsed_seconds"] = time.perf_counter() - began
    if routing_native_records.selected(simir):routing_native_records.extent(report,producer=True)
    return h.json_safe(report)
