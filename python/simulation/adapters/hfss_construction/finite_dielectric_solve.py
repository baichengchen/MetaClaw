"""Closed, bounded finite PLA reference native lifecycle; no Desktop ownership.

Invoked only by the dedicated sealed worker mode after construction/reopen.
It never changes global HPC settings, opens arbitrary projects or supplies
scientific admission. Scalar native fields retain the unmodified 1 V/m source.
"""
from pathlib import Path
from .finite_dielectric_contract import build_reference
from .finite_dielectric_reference import construction_simir,audit_saved_source,export_complex_probes,SOURCE_NAME

MODE='finite_pla_2x2_reference_v1'

def validate_source(simir, request):
    reference=build_reference(request)
    expected=construction_simir(reference,created_at=simir.get('metadata',{}).get('created_at'))
    if expected!=simir:
        raise ValueError('Dedicated finite reference requires the exact rebuilt physical SimIR')
    return reference

def validate_mode(config, enabled):
    if type(enabled) is not bool:raise ValueError('Literal reference mode flag required')
    marker=config['manifest'].get('finite_reference')
    if not enabled:
        if marker is not None:raise ValueError('Reference manifest requires its dedicated worker entrypoint')
        return None
    if (not isinstance(marker,dict) or set(marker) not in ({'mode','request'},{'mode','request','resources','checkpoint'},{'mode','request','resources','checkpoint','export_only'}) or marker['mode']!=MODE
        or config['manifest'].get('preparation_only') or config['runtime_version']!='2024.2'
        or len(config['jobs'])!=1 or config['native_validation_policy'] is not None
        or 'normalization-map.yaml' in config['paths']):
        raise ValueError('Exact single-case v242 reference mode required; preparation-only cannot solve')
    build_reference(marker['request'])
    from .finite_dielectric_resources import limits
    limits(config)
    if type(marker.get('checkpoint',False)) is not bool or (marker.get('checkpoint') and marker.get('resources') not in ('extended64','vacuum128_intermediate_export','vacuum128_intermediate_missing','vacuum128_intermediate_q80')):
        raise ValueError('Checkpoint requires explicit extended64 profile')
    if type(marker.get('export_only',False)) is not bool or (marker.get('export_only') and not marker.get('checkpoint')):
        raise ValueError('Read-only reference extraction requires its bound checkpoint')
    return marker['request']

def source_arguments():
    return [['FieldType:=','TotalFields','IncludePortPostProcessing:=',False,'SpecifySystemPower:=',False],
            ['Name:=',SOURCE_NAME,'Magnitude:=','1V_per_meter','Phase:=','0deg']]

def run_case(hfss,reference,*,project,owned_pid,stage,write,resume_profile=None,export_only=False,construction_records=None,owned_creation_time=None,retained_probe_fields=None,targeted_missing=False,q80_only=False):
    """Only the just-verified reopened owned project, with retained native proof."""
    if type(targeted_missing) is not bool or (targeted_missing and (not export_only or resume_profile is None or reference['request']['refinement']!='fine_vacuum_intermediate')):
        raise ValueError('Targeted missing export requires exact converged intermediate zero-Analyze checkpoint')
    if type(q80_only) is not bool or (q80_only and not targeted_missing):
        raise ValueError('Q80 requires the exact targeted intermediate export')
    if hfss.desktop_class.aedt_process_id!=owned_pid:
        raise RuntimeError('Reference wrapper escaped the owned Desktop')
    project=Path(project).resolve(strict=True)
    native_project=Path(hfss.oproject.GetPath())/(hfss.oproject.GetName()+'.aedt')
    if native_project.resolve()!=project:raise RuntimeError('Reference project path differs')
    root=project.parent/'reference-native';root.mkdir(exist_ok=False)
    report={'schema':'metaclaw.finite-reference-native/1','completed':False,'scientifically_qualified':False,
            'owned_pid':owned_pid,'project':str(project),'solve_called':False,
            'global_hpc_settings_changed':False,'requested_core_limit':None,
            'resource_allocation':'native profile required; no requested core allocation claimed'}
    def persist():write(root/'progress.yaml',report)
    bulk_bytes=0
    def retain_fields(fields,path):
        import json,hashlib
        nonlocal bulk_bytes
        if (q80_only and len(fields['points_m'])!=38400) or len(fields['points_m'])>(38400 if q80_only else 24576):raise ValueError('Native observer point budget exceeded')
        raw=json.dumps(fields,allow_nan=False,separators=(',',':')).encode('utf8')
        if len(raw)>16*1024**2 or bulk_bytes+len(raw)>192*1024**2:
            raise ValueError('Native observer per-file or aggregate artifact budget exceeded')
        with path.open('xb') as stream:stream.write(raw)
        bulk_bytes+=len(raw)
        return {'record_path':str(path),'record_sha256':hashlib.sha256(raw).hexdigest(),
                'record_bytes':len(raw),'points_count':len(fields['points_m']),
                'completed':fields['completed'],'source_unchanged':fields['source_unchanged'],
                'solve_performed_by_exporter':False}

    def audit():
        fresh={'name':hfss.odesign.GetName(),'type':hfss.odesign.GetDesignType(),
               'units':hfss.modeler.oeditor.GetModelUnits(),
               'excitations':list(hfss.oboundary.GetExcitations())}
        return audit_saved_source(reference,project.read_bytes(),design_name=fresh['name'],fresh_design=fresh)
    try:
        stage('reference_verify_explicit_vacuum')
        if resume_profile is None and hfss.assign_material('Region','reference_vacuum') is not True:
            raise RuntimeError('Explicit frozen vacuum exterior assignment failed')
        material=hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab','Region','Material')
        if str(material).strip('"').lower()!='reference_vacuum':
            raise RuntimeError('Region material native readback differs')
        from .material_constitutive import scalar_properties
        raw=list(hfss.oproject.GetDefinitionManager().GetManager('Material').GetData('reference_vacuum'))
        expected={'permittivity':1.0,'permeability':1.0,'conductivity':0.0,'dielectric_loss_tangent':0.0}
        values=scalar_properties(raw,'reference_vacuum',expected)
        if any(float(values.get(key,'nan'))!=value for key,value in expected.items()):
            raise RuntimeError('Native exterior is not the explicit lossless unit vacuum')
        report['exterior_material']={'assignment':str(material),'verified_properties':expected,
            'native_readback':'Geometry3DAttributeTab Material and Material.GetData'}
        from .finite_dielectric_reference import verify_native_steps
        from .quantities import numeric_equal
        pla=scalar_properties(list(hfss.oproject.GetDefinitionManager().GetManager('Material').GetData('pla')),'pla',
            {'permittivity','permeability','conductivity','dielectric_loss_tangent'})
        wanted={'permittivity':2.57,'permeability':1.,'conductivity':0.,'dielectric_loss_tangent':.015}
        if any(not numeric_equal(value,float(pla.get(key,'nan'))) for key,value in wanted.items()):
            raise RuntimeError('Native PLA material differs from frozen constitutive model')
        report['pla_material']={'native_readback':True,'verified_properties':wanted}
        report['stepped_geometry']=verify_native_steps(hfss,reference)
        stage('reference_condition_source')
        if resume_profile is None:
            hfss.osolution.EditSources(source_arguments())
        if hfss.save_project(str(project)) is not True:raise RuntimeError('Conditioned reference source did not save')
        if reference['request']['refinement'] in ('fine_vacuum','fine_vacuum_intermediate'):
            from .finite_dielectric_region_mesh import verify_conditioned_save
            report['conditioned_mesh_setup']=verify_conditioned_save(hfss,reference,construction_records,project)
        report['source_before']=audit();persist()
        from .finite_dielectric_profile import converged_profile,fresh_converged_profile
        if export_only:
            if resume_profile is None:raise RuntimeError('Retained solution profile required')
            report['retained_solution_converged']=True
            report['native_convergence']=converged_profile(resume_profile)
        else:
            if reference['request']['refinement'] in ('fine_vacuum','fine_vacuum_intermediate'):
                from .finite_dielectric_resources import require_reference_desktop
                report['pre_analyze_desktop_job_proof']=require_reference_desktop(reference,
                    pid=owned_pid,creation_time=owned_creation_time)
                persist()
            stage('finite_reference_analyze_bounded')
            report['solve_called']=True;persist()
            from .antenna_isolation import solve as isolated_native_solve
            from types import SimpleNamespace
            from datetime import datetime
            began=datetime.now()
            report['solve_proof']=isolated_native_solve(hfss,SimpleNamespace(name='reference_setup'),root,
                backend=None,fresh_project=resume_profile is None,require_fresh_profile=False,prior_profile_text=resume_profile)
            ended=datetime.now()
            raw=Path(report['solve_proof']['profile_path']).read_text(encoding='latin1')
            report['native_convergence']=fresh_converged_profile(raw,began,ended,prior_raw=resume_profile)
            stage('reference_commit_converged_solution')
            if hfss.save_project(str(project)) is not True:raise RuntimeError('Converged reference checkpoint did not save')
            report['source_after_checkpoint_save']=audit()
            report['converged_checkpoint_saved']=True
        persist()
        stage('reference_retain_native_solver_evidence')
        report['evidence']={}
        for kind,method in [('convergence',hfss.export_convergence),('profile',hfss.export_profile),('mesh',hfss.export_mesh_stats)]:
            path=root/(kind+'.txt')
            result=method('reference_setup',output_file=str(path))
            if not result or not path.is_file() or path.stat().st_size==0:
                raise RuntimeError('Native '+kind+' export unavailable')
            report['evidence'][kind]=str(path)
        if hfss.save_project(str(project)) is not True:raise RuntimeError('Solved reference did not save')
        if export_only and reference['request']['refinement']=='fine_vacuum_intermediate':
            from .finite_dielectric_region_mesh import verify_conditioned_save
            report['final_export_mesh_setup']=verify_conditioned_save(hfss,reference,construction_records,project)
            persist()
        report['source_after_solve']=audit()
        # Saved project identity changes with the solution, so compare physical source fields.
        for key in ('electric_vector_decimal','propagation_vector_decimal','origin_model_decimal','native_source_entry','native_field_type'):
            if report['source_before'][key]!=report['source_after_solve'][key]:
                raise RuntimeError('Solve changed native incident source '+key)
        stage('reference_export_complex_probes')
        report['fields']=export_complex_probes(reference,hfss.odesign.GetModule('FieldsReporter'),
            solution='reference_setup : LastAdaptive',destination=root/'probes',read_source=audit)
        if export_only and reference['request']['refinement']=='fine_vacuum_intermediate':
            from .finite_dielectric_reference import verify_retained_probes
            report['retained_probe_equality']=verify_retained_probes(report['fields'],retained_probe_fields)
            persist()
        if export_only and not targeted_missing:
            report['inner_box_fields']={}
            for panels in (16,24,32,48,64):
                stage('reference_export_inner_box_'+str(panels))
                fields=export_complex_probes(reference,hfss.odesign.GetModule('FieldsReporter'),
                    solution='reference_setup : LastAdaptive',destination=root/('inner-box-'+str(panels)),read_source=audit,surface_panels=panels)
                report['inner_box_fields'][str(panels)]=retain_fields(fields,root/('inner-box-'+str(panels)+'.json'))
                del fields
                persist()
        if export_only and not targeted_missing:
            report['volume_fields']={}
            for n in (8,12,16):
                stage('reference_export_PLA_volume_'+str(n))
                fields=export_complex_probes(reference,hfss.odesign.GetModule('FieldsReporter'),
                    solution='reference_setup : LastAdaptive',destination=root/('pla-volume-'+str(n)),read_source=audit,volume_subdivisions=n)
                report['volume_fields'][str(n)]=retain_fields(fields,root/('pla-volume-'+str(n)+'.json'))
                del fields
                persist()
        if export_only:
            from .finite_dielectric_reference import inner_box_points
            region=list(hfss.modeler['Region'].bounding_box)
            expected=reference['domain_bounds_mm'][0]+reference['domain_bounds_mm'][1]
            if len(region)!=6 or any(abs(float(x)-y)>1e-8 for x,y in zip(region,expected)):
                raise RuntimeError('Native vacuum Region bounds differ from frozen reference')
            report['nested_surface_fields']={}
            report['vacuum_surface_proofs']={}
            for name in (('A','B','C') if targeted_missing else ('B','C')):
                points=inner_box_points(64,name)
                lo=[min(p[a] for p in points)*1000 for a in range(3)]
                hi=[max(p[a] for p in points)*1000 for a in range(3)]
                if not all(region[a]<lo[a]<hi[a]<region[a+3] for a in range(3)):
                    raise RuntimeError('Nested surface touches exterior boundary')
                for cell in reference['cells']:
                    if not all(lo[a]<cell['origin_mm'][a] and cell['origin_mm'][a]+cell['size_mm'][a]<hi[a] for a in range(3)):
                        raise RuntimeError('Nested surface is not entirely outside the frozen PLA')
                report['vacuum_surface_proofs'][name]={'native_region_bounds_mm':region,'surface_bounds_mm':[lo,hi],
                    'all_four_verified_PLA_cells_strictly_inside':True,'region_explicit_vacuum_verified':True}
                if targeted_missing:
                    continue
                stage('reference_export_nested_surface_'+name)
                fields=export_complex_probes(reference,hfss.odesign.GetModule('FieldsReporter'),
                    solution='reference_setup : LastAdaptive',destination=root/('nested-'+name),read_source=audit,surface_panels=64,surface_name=name)
                fields['vacuum_surface_proof']={'native_region_bounds_mm':region,'surface_bounds_mm':[lo,hi],
                    'all_four_verified_PLA_cells_strictly_inside':True,'region_explicit_vacuum_verified':True}
                report['nested_surface_fields'][name]=retain_fields(fields,root/('nested-'+name+'.json'))
                del fields
                persist()
            report['bulk_artifact_budget']={'max_points_per_file':38400 if q80_only else 24576,'max_file_bytes':16*1024**2,
                'max_aggregate_bytes':192*1024**2,'actual_aggregate_bytes':bulk_bytes,'serialization':'sequential, one numeric field record at a time'}
        if export_only:
            from .finite_dielectric_decomposition import export_decomposition
            def retain_decomposition(value):
                report['field_decomposition']=value;persist()
            report['field_decomposition']=export_decomposition(hfss,reference,root=root,audit=audit,
                retain=retain_fields,stage=stage,persist=retain_decomposition,panels=(80,) if q80_only else (32,64),scalar_progress=targeted_missing,q80_only=q80_only)
            report['bulk_artifact_budget']['actual_aggregate_bytes']=bulk_bytes
        stage('reference_export_native_power')
        from .antenna_power import scalar_integral,outer_face_integrals
        bounds=[*reference['domain_bounds_mm'][0],*reference['domain_bounds_mm'][1]]
        flux=None if targeted_missing else outer_face_integrals(hfss,region='Region',bounds=bounds,
            solution='reference_setup : LastAdaptive',frequency_hz=60e9,root=root)
        absorbed=scalar_integral(hfss,quantity='VolumeLossDensity',object_name='cell_0_0',surface=False,
            solution='reference_setup : LastAdaptive',frequency_hz=60e9,destination=root/'absorbed-power.fld')
        report['power']={'total_outward_flux':flux,'dielectric_absorption':absorbed,
            'signed_balance_residual_w':None if flux is None else flux['signed_cartesian_sum_w']+absorbed['value_w'],
            'normalization':'1 V/m peak incident plane wave; native SI watts',
            'qualified':False}
        report.update(completed=True,convergence_qualified=False,power_balance_qualified=False,
                      claim_scope='One native full-wave solve and raw probes; convergence and independent comparison still required')
        if targeted_missing:
            report['claim_scope']='Saved converged coupon fields only; zero Analyze; independent power qualification pending'
            report['targeted_export_roster']={'panels':[80] if q80_only else [32,64],'surfaces':['A','B','C'],'field_types':['TotalFields','IncidentFields','ScatteredFields'],'repeated_inner_or_volume_ladders':False,'native_loss':True}
        persist();return report
    except BaseException as exc:
        report['error']={'type':type(exc).__name__,'message':str(exc)};persist();raise
