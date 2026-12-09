"""One fresh LF solve and native observations; no EM numerical equations."""
from pathlib import Path
import json
from . import coax_lf_expression as lf, coax_lf_fields as fields, coax_lf_resources as resources


def write(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def solve(hfss, setup, simir, project_path, output, *, run_id, contract, invoke):
    """Wrap only this app instance. NativeFalse and mandatory-observation errors survive."""
    lf.source(simir)
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    proof=fields.before_analyze(simir,project_path,run_id=run_id)
    state=dict(schema='metaclaw.coax-lf-native-solve-observations/1',fresh_analysis=proof,
        native_profile_schema_pending=True,physical_qualified=False)
    write(root/'before-analyze.json',state)
    def observed():
        proof['original_native_analyze_returned_true']=True
        try:
            # Entire raw OO is preserved now, interpreted only by the resource
            # hook after the backend has saved the native project normally.
            contract['native_profile_observation']=resources.capture_raw(hfss,project_path,
                run_id=run_id,output=root/'native-profile-raw.json')
            state['resident_loss_before_backend_save']=lf.observe_common_scalar(hfss,
                setup.name+' : LastAdaptive',root/'resident-common-loss')
            convergence=root/'native-adaptive.conv'
            hfss.odesign.ExportConvergence(setup.name,str(hfss.odesign.GetNominalVariation()),str(convergence))
            lf.require(convergence.is_file() and 0<convergence.stat().st_size<=8*1024*1024,
                'Actual native convergence export unavailable')
            state['native_convergence_export']=str(convergence)
            state['per_frequency_S_convergence']=lf.observe_frequency_convergence(hfss,simir,root/'native-frequency-history')
            state['native_expression_cache']=lf.observe_adaptive_cache(hfss,simir,root/'native-cache-history')
            state['nominal_symbolic_sources_before_backend_save']=lf.restore_sources(hfss)
            write(root/'post-analyze-before-save.json',state)
            return True
        except BaseException as error:
            state['mandatory_observation_failure']=dict(type=type(error).__name__,message=str(error))
            # This failed-observation preservation is never an accepted solve.
            # Do not replace the original error with a secondary cleanup error.
            try:
                state['failed_observation_nominal_restoration']=lf.restore_sources(hfss)
                state['failed_observation_checkpoint_saved']=hfss.save_project()is True
            except BaseException as secondary:
                state['failed_observation_preservation_error']=str(secondary)
                error.add_note('LF failed-observation preservation: '+str(secondary))
            write(root/'post-analyze-refused.json',state)
            raise
    receipt=None
    try:
        with lf.after_analyze_observer(hfss,observer=observed) as receipt:
            result=invoke()
        lf.require(receipt['original_native_call_count']==1,'Exactly one original Analyze must be observed')
        state['actual_analyze_call_receipt']=receipt
        write(root/'solve-observations.json',state)
        return result,state
    finally:
        if receipt is not None:
            state['actual_analyze_call_receipt']=dict(receipt)
        write(root/'terminal-solve-observations.json',state)


def reopen_observe(hfss, simir, project_path, output, *, state, desktop, factory,
                   port, ownership, quantities, built, backend,expected_identity):
    """Read the exact completed project through a fresh owned application wrapper."""
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    project=Path(project_path).resolve(strict=True);name=str(hfss.oproject.GetName())
    lf.require(isinstance(expected_identity,dict)
        and expected_identity.get('run_id')==state['fresh_analysis'].get('run_id'),
        'Fresh analysis and recorded constructor must bind the same run')
    lf.require(name==project.stem and state['actual_analyze_call_receipt']==dict(
        original_native_call_count=1,original_native_returned_true=True,mandatory_observations_accepted=True),
        'One genuinely successful observed native Analyze required before reopen')
    lf.require(hfss.save_project()is True,'LF pre-reopen completed project save refused')
    desktop.odesktop.CloseProject(name)
    lf.require(name not in list(desktop.odesktop.GetProjectList()),'LF completed project did not close')
    reopened=desktop.odesktop.OpenProject(str(project))
    lf.require(reopened is not None and str(reopened.GetName())==name,'LF completed project fresh reopen failed')
    fresh=factory(version='2024.2',project=name,design='HFSSDesign1',new_desktop=False,
        non_graphical=True,close_on_exit=False,machine='127.0.0.1',port=port,
        aedt_process_id=desktop.aedt_process_id)
    lf.require(fresh.desktop_class.aedt_process_id==ownership['process']['process_id']
        and fresh.desktop_class.port==port,'LF completed project reopened outside owned Desktop')
    from metaclaw_solvers.hfss import transport
    transport.bind_project_lock(ownership,project)
    physics=observe_reopened_physics(fresh,simir,project,built,backend)
    saved=lf.verify_saved(simir,project,fresh,phase='fresh_reopen_after_analyze',evidence_dir=root,
        constructor=built['coax_lf_expression']['constructor'],expected_identity=expected_identity)
    scalar=lf.observe_common_scalar(fresh,simir['studies'][0]['id']+' : LastAdaptive',root/'fresh-common-loss')
    database=fields.observe(simir,project,fresh,state['fresh_analysis'],quantities=quantities)
    result=dict(saved_source_context=saved,fresh_reopen_loss=scalar,fresh_database=database,
        uncached_reopened_physics=physics,
        cached_loss_w=state['native_expression_cache']['final_cached_loss_w'],
        resident_loss_w=state['resident_loss_before_backend_save']['average_loss_w'],
        fresh_reopen_loss_w=scalar['average_loss_w'],
        accuracy_precedence_assumed=False,physical_qualified=False)
    write(root/'reopened-observations.json',result)
    return fresh,result


def observe_reopened_physics(hfss,simir,project,built,backend):
    from . import coax_coupling as coax,coax_curvature,coax_resume
    from .mesh_operations import verify_reopened_mesh
    from .canonical_design import reopen_mesh_record
    actual_path=Path(str(hfss.oproject.GetPath())).resolve()
    lf.require(actual_path==project.parent and str(hfss.oproject.GetName())==project.stem
        and Path(hfss.results_directory).resolve()==project.parent/(project.stem+'.aedtresults'),
        'Fresh LF project/results must stay in the new owned directory')
    return dict(geometry_and_loss_materials=coax.material_and_geometry(hfss,simir,built['node_object_map'],
        quantities=backend.native_quantities,apply_surface=False),
        scalar_materials=coax_resume.observe_scalar_materials(hfss,simir,backend),
        physical_apertures=coax.aperture_geometry(hfss,simir,built['node_object_map'],
            quantities=backend.native_quantities,port_records=built['port_excitations']),
        saved_sweeps=coax.verify_reopened_sweeps(hfss,simir,project,built['setups']),
        mesh_controls=verify_reopened_mesh(hfss.oproject,reopen_mesh_record(built)),
        global_curvature=coax_curvature.verify_saved(simir,project,phase='fresh_reopen_after_analyze'),
        actual_project_directory=str(actual_path))
