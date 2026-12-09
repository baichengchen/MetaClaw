"""Owned copied-design mesh generation without a new RF solution.

Declared numerical mesh variants preserve the original physical design and
saved RF ownership. Generated tetrahedra remain diagnostics, never convergence.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
import struct
import traceback

from . import antenna_isolation,antenna_resident,antenna_skin_mesh,antenna_trace_rank
from .saved_planar import child


def require(ok,message):
    if not ok:raise ValueError('HFSS mesh diagnostic: '+message)


def controls(value):
    require(isinstance(value,dict) and set(value)=={'cases'},'Explicit mesh case roster required')
    cases=value['cases'];require(isinstance(cases,list) and cases,'Nonempty mesh case roster required')
    ids=set()
    for index,case in enumerate(cases):
        original=isinstance(case,dict) and case.get('skin_operations')=='preserve_original'
        require(isinstance(case,dict) and set(case)==({'id','skin_operations'} if original else
            {'id','total_depth_m','layers','surface_length_m','grouping'}),
            'Unknown mesh diagnostic control')
        name=case['id'];require(isinstance(name,str) and name and name.replace('_','').replace('-','').isalnum()
            and name not in ids,'Unique safe mesh case IDs required');ids.add(name)
        require(original==(index==0),'First case must preserve original skin operations; later cases must declare changes')
        if original:continue
        require(type(case['layers']) is int and 2<=case['layers']<=5,'Native skin layer range is2..5')
        require(case['grouping'] in ('per_conductor','per_face'),'Unknown skin grouping')
        require(all(type(case[k]) in (float,int) and math.isfinite(case[k]) and case[k]>0
            for k in ('total_depth_m','surface_length_m')),'Finite positive mesh lengths required')
    return value


def material_snapshot(hfss):
    names=set()
    for name in hfss.modeler.object_names:
        if hfss.modeler[name].object_type=='Solid':
            raw=hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab',name,'Material')
            require(isinstance(raw,str) and raw,'Missing native material assignment');names.add(raw.strip('"'))
    return {name:list(hfss.omaterial_manager.GetData(name)) for name in sorted(names)}


def face_snapshot(hfss):
    """Actual face IDs, centers and areas bind copied face assignments."""
    result={}
    for name in sorted(hfss.modeler.object_names):
        obj=hfss.modeler[name]
        result[name]=sorted([{'id':int(face.id),'center':[float(v) for v in face.center],
            'area':float(face.area)} for face in obj.faces],key=lambda row:row['id'])
        require(all(len(row['center'])==3 and row['area']>0 and
            all(math.isfinite(v) for v in row['center']+[row['area']]) for row in result[name]),
            'Invalid native face geometry')
    return result


def compare_physical(actual,expected):
    """Only adjacent binary64 face areas may differ; coordinates stay exact."""
    require(actual.get('model')==expected.get('model'),
        'Copied mesh case changed physical geometry, port, exterior or material definitions')
    if actual['faces']==expected['faces']:
        return {'verified':True,'face_area_roundoff':[],'geometry_coordinates_exactly_equal':True}
    require(set(actual['faces'])==set(expected['faces']),'Copied native face object roster changed')
    observations=[]
    for name,rows in expected['faces'].items():
        found=actual['faces'][name]
        require(isinstance(rows,list) and isinstance(found,list) and len(rows)==len(found),'Copied native face roster changed')
        for before,after in zip(rows,found):
            require({k:v for k,v in before.items() if k!='area'}=={k:v for k,v in after.items() if k!='area'},
                'Copied native face identity or exact center changed')
            a,b=before['area'],after['area']
            require(type(a) in (float,int) and type(b) in (float,int) and a>0 and b>0
                and math.isfinite(a) and math.isfinite(b),'Invalid native face area')
            distance=abs(struct.unpack('>Q',struct.pack('>d',a))[0]-struct.unpack('>Q',struct.pack('>d',b))[0])
            observations.append({'object':name,'face_id':before['id'],'original_area':a,'observed_area':b,
                'binary64_representable_value_distance':distance})
            require(distance<=1,'Native face area differs by more than one adjacent binary64 value')
    return {'verified':True,'face_area_roundoff':observations,'geometry_coordinates_exactly_equal':True,
        'comparison_scope':'Only one adjacent representable binary64 area value is accepted; exact geometry, centers and assignments remain required. No physical or electromagnetic tolerance changed.'}


def saved_mesh(path,design,allowed):
    model=antenna_trace_rank.diagnostic_model_tree(Path(path).read_bytes(),design,allowed_designs=allowed)
    nodes=child(child(model,'MeshSetup'),'MeshOperations')['children'];result={}
    for node in nodes:
        require(node['name'] not in result,'Duplicate native mesh operation')
        row=dict(node['assignments'])
        for call in node['calls']:
            if call['name'] in ('Faces','Objects','Edges'):
                require(call['name'] not in row,'Duplicate native mesh assignment')
                row[call['name']]=[v.strip() for v in call['raw'].split(',')]
        result[node['name']]=row
    return result


def state_without_fields(hfss,setup_name,*,mesh):
    state=antenna_resident.solution_state(hfss,setup_name)
    require(state['mesh'] is mesh and not any(state['fields'].values())
        and not any(state['matrix_data'].values()),'Native mesh/field/matrix state differs from mesh-only operation')
    return state


def run(hfss,simir,built,project_path,output_dir,*,backend,hfss_factory):
    request=simir['metadata']['canonical_design']['request'];spec=controls(request['hfss_numerics']['mesh_only_diagnostic'])
    require(request['scene']['frequencies_hz']==[60e9]
        and simir['metadata']['antenna_finite_conductivity']['representation']=='volume',
        'Exact60GHz finite-volume copied case required')
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns();files=[]
    record={'schema':'metaclaw.hfss-mesh-only-diagnostic/1','status':'running','controls':spec,
        'cases':[],'files':files,'analyze_calls':0,'fresh_rf_solve_performed':False,
        'production_timing_eligible':False,'scientifically_qualified':False,'diagnostic_only':True,
        'original_analysis_preserved':None}
    source='HFSSDesign1';targets=['MC_MeshDiagnostic'+str(i) for i in range(len(spec['cases']))]
    allowed={source,*targets};pid=hfss.desktop_class.aedt_process_id;port=hfss.desktop_class.port
    project_name=str(hfss.oproject.GetName());setup_name='study_design'
    def attach(name):
        app=hfss_factory(version='2024.2',project=project_name,design=name,solution_type='DrivenModal',
            new_desktop=False,non_graphical=True,close_on_exit=False,machine='127.0.0.1',port=port,aedt_process_id=pid)
        require(app.desktop_class.aedt_process_id==pid and app.desktop_class.port==port
            and app.design_name==name,'Mesh diagnostic wrapper escaped owned session/design')
        return app
    def physical(app,name):
        return {'model':antenna_trace_rank.physical_snapshot(app,project_path,name,allowed_designs=allowed),
            'faces':face_snapshot(app)}
    original_physical=original_materials=original_mesh=source_bytes=original_state=None
    primary_error=None
    def verify_original(label):
        original=attach(source)
        profile_path=root/(label+'.prof')
        after=antenna_trace_rank.source_profile(original,profile_path);files.append(str(profile_path))
        rf=antenna_trace_rank.read_s(original,'study_design : DesignSweep',root,label,backend)
        files.extend(rf['native_files'])
        values={'physical':physical(original,source),'materials':material_snapshot(original),
            'mesh_operations':saved_mesh(project_path,source,allowed),
            'solution_state':antenna_resident.solution_state(original,setup_name)}
        observation={'s':rf,'readback':values,'profile_bytes_equal':after==source_bytes}
        record.setdefault('original_preservation_observations',{})[label]=observation
        observation['physical_comparison']=compare_physical(values['physical'],original_physical)
        require(source_bytes==after and record['source_s_before']['s11_ri']==rf['s11_ri']
            and {k:v for k,v in values.items() if k!='physical'}=={'materials':original_materials,
                'mesh_operations':original_mesh,'solution_state':original_state},'Original native solved design changed')
        return observation
    try:
        lineage=built.get('retained_copy_lineage',{})
        require(lineage.get('create_only_copy_observed') is True and lineage.get('fresh_solve_performed') is False
            and lineage.get('original_native_run_id')==built.get('original_native_run_id')
            and Path(lineage['owned_copy_path']).resolve()==Path(project_path).resolve()
            and Path(lineage['original_project_path']).resolve()!=Path(project_path).resolve(),
            'Distinct owned recovery-copy lineage required')
        record['retained_copy_lineage']=deepcopy(lineage)
        require(hfss.design_name==source and not set(targets).intersection(hfss.design_list),'Unexpected source/target design')
        original_physical=physical(hfss,source);original_materials=material_snapshot(hfss)
        original_mesh=saved_mesh(project_path,source,allowed)
        record.update(original_physical_readback=original_physical,original_material_definitions=original_materials,
            original_mesh_operations=original_mesh)
        source_bytes=antenna_trace_rank.source_profile(hfss,root/'original-before.prof');files.append(str(root/'original-before.prof'))
        record['source_s_before']=antenna_trace_rank.read_s(hfss,'study_design : DesignSweep',root,'original-before',backend)
        files.extend(record['source_s_before']['native_files'])
        original_state=antenna_resident.solution_state(hfss,setup_name)
        record['original_solution_state']=original_state
        second_path=root/'original-before-second.prof'
        second=antenna_trace_rank.source_profile(hfss,second_path);files.append(str(second_path))
        require(second==source_bytes,'Native profile export is not byte-stable on an untouched design')
        record['untouched_profile_export_bytes_stable']=True
        initial_errors=backend.solver_error_message_snapshot(hfss)
        for index,case in enumerate(spec['cases']):
            app=attach(source);target=targets[index];case_root=root/case['id'];case_root.mkdir(exist_ok=False)
            row={'id':case['id'],'design':target,'status':'running','analyze_calls':0};record['cases'].append(row)
            require(app.duplicate_design(target,save_after_duplicate=True) is True and app.design_name==target,
                'Owned mesh design duplication failed')
            app=attach(target)
            row['copied_physical_readback']=physical(app,target);row['copied_material_definitions']=material_snapshot(app)
            row['copied_physical_comparison']=compare_physical(row['copied_physical_readback'],original_physical)
            require(row['copied_material_definitions']==original_materials,
                'Copied mesh case changed physical geometry, port, exterior or material definitions')
            row['state_before_reset']=antenna_resident.solution_state(app,setup_name)
            returned=app.odesign.DeleteFullVariation(['All'],False)
            require(returned is None or returned is True,'Unexpected DeleteFullVariation return')
            row['state_after_reset']=state_without_fields(app,setup_name,mesh=False)
            row['original_after_copied_reset']=verify_original(case['id']+'-source-after-reset')
            app=attach(target)
            module=app.odesign.GetModule('MeshSetup')
            existing=list(module.GetOperationNames('Skin Depth Based'))
            expected=[v['name'] for v in built['antenna_skin_mesh']['operations']]
            require(set(existing)==set(expected),'Copied original skin operation roster differs')
            modified=deepcopy(simir);numerics=modified['metadata']['canonical_design']['request']['hfss_numerics']
            if case.get('skin_operations')=='preserve_original':
                row['skin_operations']=deepcopy(built['antenna_skin_mesh'])
                row['skin_operations_changed']=False
            else:
                module.DeleteOp(existing)
                require(list(module.GetOperationNames('Skin Depth Based'))==[],'Copied skin operations were not removed')
                numerics.update(copper_skin_depth_m=case['total_depth_m'],copper_skin_layers=case['layers'],
                    copper_skin_surface_length_m=case['surface_length_m'],copper_skin_operation_grouping=case['grouping'])
                row['skin_operations']=antenna_skin_mesh.apply(app,modified,built['node_object_map'],built['literal_material_assignments'])
                row['skin_operations_changed']=True
            require(app.save_project() is True,'Mesh case definition save failed')
            parsed=saved_mesh(project_path,target,allowed)
            row['saved_skin_operations']=antenna_skin_mesh.verify_saved(parsed,row['skin_operations']['operations'])
            prior_other={k:v for k,v in original_mesh.items() if k not in expected}
            current_other={k:v for k,v in parsed.items() if k not in {r['name'] for r in row['skin_operations']['operations']}}
            require(current_other==prior_other,'Other mesh operations changed')
            row['fresh_skin_assignments']=antenna_skin_mesh.verify_reopened(app,row['skin_operations'])
            start=time.monotonic_ns();returned=app.odesign.GenerateMesh([setup_name])
            row['generate_mesh']={'native_api':'odesign.GenerateMesh([study_design])','native_return':returned,
                'elapsed_seconds':(time.monotonic_ns()-start)/1e9}
            require(type(returned) is int and returned==0,'Native GenerateMesh failed')
            row['state_after_generate']=state_without_fields(app,setup_name,mesh=True)
            row['mesh_state']='generated_initial_without_fields'
            row['comparison_scope']='Initial mesh compared with untouched-operation initial control; adapted mesh must be checked after a future RF solve'
            require(app.save_project() is True,'Generated mesh state save failed')
            row['mesh_statistics']=antenna_isolation.mesh_statistics(app,setup_name,case_root/'native-mesh.ms')
            files.append(row['mesh_statistics']['path'])
            row['copper_volume_mesh']=antenna_skin_mesh.export_copper_volume_mesh(app,modified,built,case_root/'copper',backend,
                mesh_state='generated_initial_without_fields')
            files.extend(row['copper_volume_mesh']['native_files'])
            require(row['copper_volume_mesh'].get('mesh_export_observed') is True
                and not row['copper_volume_mesh']['errors'],'Actual copper tetrahedra were not exported')
            row['project_definition']=antenna_resident.capture_project_definition(app,project_path,case_root/'mesh-definition.aedt')
            files.append(row['project_definition']['artifact']['path'])
            row['after_physical_readback']=physical(app,target);row['after_material_definitions']=material_snapshot(app)
            row['after_physical_comparison']=compare_physical(row['after_physical_readback'],original_physical)
            require(row['after_material_definitions']==original_materials,
                'Mesh generation changed the physical model')
            row['fresh_native_errors']=backend.solver_message_delta(initial_errors,backend.solver_error_message_snapshot(app))
            require(not row['fresh_native_errors'],'Fresh native errors in mesh diagnostic')
            row['status']='completed'
        record['status']='completed'
    except BaseException as exc:
        primary_error=exc
        record.update(status='failed',error={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(limit=24)})
    finally:
        if source_bytes is not None and original_state is not None:
            try:
                verify_original('original-after')
                record['original_analysis_preserved']=True
                record['original_preservation_status']='verified'
            except BaseException as exc:
                mismatch=str(exc)=='HFSS mesh diagnostic: Original native solved design changed'
                record['original_analysis_preserved']=False if mismatch else None
                record['original_preservation_status']='observed_difference' if mismatch else 'unverified'
                record['preservation_error']={'type':type(exc).__name__,'message':str(exc)}
                if primary_error is None:
                    primary_error=exc;record.update(status='failed',error=record['preservation_error'])
        record['partially_built_designs']=[row['design'] for row in record['cases'] if row['status']!='completed']
        record['elapsed_seconds']=(time.monotonic_ns()-began)/1e9
        path=root/'mesh-only-diagnostic.yaml'
        try:
            backend.write_json_create_once(path,record);files.append(str(path))
        except BaseException as exc:
            if primary_error is None:primary_error=exc
            else:primary_error.add_note('Mesh failure receipt could not be written: '+str(exc))
    if primary_error is not None:raise primary_error
    return record
