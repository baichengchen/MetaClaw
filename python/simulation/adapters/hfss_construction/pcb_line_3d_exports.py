"""Complete PCB3D raw acquisition; Rust owns every RF/quadrature operation.

No solve, mesh or geometry API is exposed to the postprocessing capability.
Unknown native file/header formats remain refusals, not guessed zero values.
"""
from pathlib import Path
import json
import os
import subprocess
import time
from . import pcb_line_3d as pcb, pcb_line_v2 as source, coax_field_loss as native

DEFAULT_ARTIFACT_BUDGET_BYTES=64*1024**2
COHERENT_ROLES=['common','differential','real_plus','real_minus','imaginary_plus','imaginary_minus']


def matrix_request(row,temperature_k):
    """Forward all original powers/bases. Python performs no RF arithmetic."""
    measured=row['measurements']
    source.require(set(measured)=={'P1_only','P2_only',*COHERENT_ROLES},'complete original eight source patterns required')
    def six(getter):return {role+'_w':getter(measured[role])for role in COHERENT_ROLES}
    for m in measured.values():
        source.require([v.get('count')for v in m['integrals']['levels']]==[64,128,256,512],
            'all four original integral levels required')
    levels=[]
    for index,count in enumerate([64,128,256,512]):
        common=measured['common']['integrals']['levels'][index]['voltage_rms_v']
        differential=measured['differential']['integrals']['levels'][index]['voltage_rms_v']
        levels.append(dict(count=count,measured_voltage_basis=[common[0],differential[0],common[1],differential[1]],
            copper=six(lambda m:m['integrals']['levels'][index]['copper_quadrature_w']),
            substrate=six(lambda m:m['integrals']['levels'][index]['substrate_quadrature_w']),
            radiation=six(lambda m:m['integrals']['levels'][index]['radiated_power_w'])))
    return dict(action='matrix_refinement',input=dict(frequency_hz=row['frequency_hz'],scattering=row['scattering'],
        actual_drives=[measured[role]['drive']for role in COHERENT_ROLES],
        native_copper=six(lambda m:m['loss']['copper_loss_w']),native_substrate=six(lambda m:m['loss']['substrate_loss_w']),
        levels=levels,temperature_k=temperature_k))


def matrix_reference_rows(value,temperature_k):
    """Preserve the original measured-total view alongside BOTH full families."""
    if value.get('schema')!='metaclaw.pcb3d-full-matrix-refinement/2':
        return [dict(count=n,reference=None,refusal=value.get('refusal','matrix helper refused'))for n in [64,128,256,512]]
    families=value.get('basis_families',[])
    source.require([f.get('family')for f in families]==['measured_V_cd','expected_S_V_cd'],
        'both original basis families required; no winner selection')
    for family in families:
        source.require([v.get('count')for v in family.get('levels',[])]==[64,128,256,512]
            and [(v.get('coarse_count'),v.get('fine_count'))for v in family.get('adjacent_full_matrix_refinements',[])]
                ==[(64,128),(128,256),(256,512)],'all original matrix levels/pairs required')
        source.require(all([p.get('partition')for p in v.get('partitions',[])]==['copper','substrate','radiation','total']
            for v in family['levels']+family['adjacent_full_matrix_refinements']), 'all four original partitions required')
    result=[]
    for level in families[0]['levels']:
        total=level['partitions'][3]
        ref=total.get('reference')
        result.append(dict(count=level['count'],reference=dict(total_loss_admittance_s=ref['terminal_loss_admittance_s'],
            temperature_k=temperature_k,psd_convention='classical-two-sided-per-Hz',partition_references=level['partitions'])if ref else None,
            refusal=total.get('refusal')))
    return result


def forecast(simir):
    """Integer inventory, not a solver estimate. Includes all frozen points.

    Every tensor count is a TOTAL point count, never a per-axis count.
    The byte ceiling uses four binary64 ASCII columns up to24 bytes each,
    separators/CRLF and8192 bytes of native header per field file. Raw result
    vectors, original project/results and native profiling are additional.
    """
    pcb.require_source(simir)
    counts=[64,128,256,512]
    points_by_level=[39*n for n in counts]
    patterns=10*8;channels=12
    rows=sum(points_by_level)*patterns*channels
    return dict(schema='metaclaw.pcb3d-output-forecast/2',frequencies=10,patterns_per_frequency=8,
        levels=counts,surface_tensor_shapes=[[8,8],[16,8],[16,16],[32,16]],
        substrate_tensor_shapes=[[4,4,4],[8,4,4],[8,8,4],[8,8,8]],
        points_by_level=points_by_level,total_points=sum(points_by_level),
        field_files=patterns*channels,field_rows=rows,
        native_material_scalar_files=patterns*3,point_files=1,source_event_files=patterns,
        raw_pattern_reports=patterns,field_upper_bytes=rows*101+patterns*channels*8192,
        rust_operation_count=185,rust_request_result_log_files=185*4,export_file_forecast=2119,
        auxiliary_upper_bytes=64*1024**2,
        whole_observation_upper_bytes=rows*101+patterns*channels*8192+64*1024**2,
        native_project_results_profile_bytes_included=False,
        default_artifact_budget_bytes=DEFAULT_ARTIFACT_BUDGET_BYTES,
        default_budget_accepted=False,physical_qualified=False)


def require_budget(simir,artifact_budget_bytes=DEFAULT_ARTIFACT_BUDGET_BYTES):
    value=forecast(simir)
    source.require(type(artifact_budget_bytes)is int and artifact_budget_bytes>0
        and artifact_budget_bytes<=DEFAULT_ARTIFACT_BUDGET_BYTES,'no unapproved PCB3D artifact-budget increase')
    source.require(value['whole_observation_upper_bytes']<=artifact_budget_bytes,
        'PCB3D complete raw acquisition exceeds declared64MiB whole-artifact budget; explicit resource review required')
    return value


class PostprocessOnly:
    def __init__(self,value,kind='app',attempted=None):
        self._value=value;self._kind=kind;self.attempted=[]if attempted is None else attempted
    def __getattr__(self,name):
        allowed={'app':{'edit_sources','osolution','odesign'},'solution':{
            'GetAllSources','GetAllSourceModes','GetAllSourceMagnitudes','GetAllSourcePhases',
            'GetExcitationScaling','GetIncludePortPostProcessing'},'design':{'GetModule'},
            'FieldsReporter':{'CalcStack','EnterQty','CalcOp','EnterSurf','EnterVol','ExportToFile','CalculatorWrite'}}
        if name not in allowed.get(self._kind,set()):
            self.attempted.append(dict(kind=self._kind,operation=name));raise ValueError('PCB postprocess forbids '+name)
        if self._kind=='app' and name in('odesign','osolution'):
            return PostprocessOnly(getattr(self._value,name),'design'if name=='odesign'else'solution',self.attempted)
        if self._kind=='design' and name=='GetModule':
            def module(kind):
                source.require(kind=='FieldsReporter','PCB exporter module forbidden')
                return PostprocessOnly(self._value.GetModule(kind),kind,self.attempted)
            return module
        return getattr(self._value,name)


def restore(hfss):
    """Restore the full nominal physical roster, then independently read it."""
    from .quantities import quantities_equal,integer_equal
    source.require(hfss.edit_sources({'P1:1':('1W','0deg'),'P2:1':('0W','0deg')},
        include_port_post_processing=True,max_available_power=None,use_incident_voltage=False)is True,
        'PCB nominal source restoration refused')
    m=hfss.osolution
    raw={k:list(getattr(m,method)())for k,method in dict(names='GetAllSources',modes='GetAllSourceModes',
        powers='GetAllSourceMagnitudes',phases='GetAllSourcePhases').items()}
    source.require(raw['names']==['P1','P2'] and all(len(v)==2 for v in raw.values())
        and all(integer_equal(1,v)for v in raw['modes']), 'restored actual PCB source roster differs')
    source.require(all(quantities_equal(str(w)+'W',v,dimension='power',allow_unit_conversion=True,rel_tol=0.,abs_tol=0.)
        for w,v in zip([1.,0.],raw['powers'])) and all(quantities_equal('0deg',v,dimension='angle',allow_unit_conversion=True,
        rel_tol=0.,abs_tol=0.)for v in raw['phases']), 'restored actual PCB powers/phases differ')
    post=m.GetIncludePortPostProcessing()
    source.require(type(post)in(bool,int)and post in(True,1),'restored port postprocessing differs')
    return dict(verified=True,actual=raw,include_port_post_processing=post)


def acquire_pattern(proxy,records,objects,drive,solution,frequency,points,folder,q):
    folder.mkdir(exist_ok=False)
    binding=native.apply_and_observe_source(proxy,records,drive,quantities=q,
        raw_events_path=folder/'actual-source-getters.jsonl')
    calc=proxy.odesign.GetModule('FieldsReporter')
    intrinsics=['Freq:=',format(frequency,'.17g')+'Hz','Phase:=','0deg']
    channels=native.export_vector_channels(calc,folder,points,solution,intrinsics)
    losses=[]
    for node,quantity,enter in [('signal','SurfaceLossDensity','EnterSurf'),
            ('ground','SurfaceLossDensity','EnterSurf'),('substrate','VolumeLossDensity','EnterVol')]:
        names=objects[node]
        source.require(type(names)is list and names==[node],'exact retained PCB physical object name required')
        path=folder/(node+'-native-loss.txt')
        calc.CalcStack('clear');calc.EnterQty(quantity);getattr(calc,enter)(node);calc.CalcOp('Integrate')
        calc.CalculatorWrite(str(path),['Solution:=',solution],intrinsics);calc.CalcStack('clear')
        source.require(path.is_file()and 0<path.stat().st_size<=1024*1024,'complete native material loss integral required')
        lines=[v.strip()for v in path.read_text(encoding='utf-8-sig').splitlines()if v.strip()]
        source.require(lines,'native material loss scalar missing')
        losses.append(dict(node=node,native_quantity=quantity,path=str(path),raw_scalar=lines[-1],
            unit_context='native calculator average SI W; no additional half'))
    result=dict(frequency_hz=frequency,source=binding,channels=channels,material_losses=losses,
        physical_qualified=False)
    (folder/'raw-pattern.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


def export_reference(hfss,simir,built,project_path,output,*,bound_runtime,backend,run_id,database,native_network_path):
    plain=pcb.require_source(simir);d=plain['metadata']['pcb_line'];q=backend.native_quantities
    source.require(database.get('schema')=='metaclaw.pcb3d-saved-field-database/2'
        and database.get('fresh_source_binding',{}).get('run_id')==run_id
        and database['fresh_source_binding'].get('project_path')==str(Path(project_path).resolve())
        and database.get('frequencies_hz')==list(source.DIRECT_HZ),'fresh complete PCB3D field proof required')
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    from . import pcb_line_3d_storage as storage
    storage.admit(simir,forecast(simir))
    case_root=Path(project_path).resolve().parent.parent
    def space(bytes=0,files=0):
        return storage.check_actual(case_root,export_root=root,increment_bytes=bytes,increment_files=files)
    space()
    helper,_=backend.retained_bound_member(bound_runtime,'hfss/pcb3d/rust/pcb3d-observation.exe')
    ledger=[]
    def rust(name,operation,*,retain_refusal=False):
        space(16*1024**2,4)
        request=root/(name+'-request.json');result=root/(name+'-result.json')
        request.write_text(json.dumps(dict(schema='metaclaw.pcb3d-observation-request/2',operation=operation),indent=2,allow_nan=False))
        with (root/(name+'-stdout.log')).open('xb')as stdout,(root/(name+'-stderr.log')).open('xb')as stderr:
            child=subprocess.run([str(helper),str(request),str(result)],stdout=stdout,stderr=stderr,check=False,
                timeout=30,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt'else 0)
        ledger.append(dict(name=name,action=operation['action'],exit_code=child.returncode))
        (root/'operation-ledger.json').write_text(json.dumps(ledger,indent=2))
        if retain_refusal and (child.returncode!=0 or not result.is_file()):
            return dict(accepted=False,refusal=(root/(name+'-stderr.log')).read_text(encoding='utf-8',errors='replace')[:16384],
                all_original_inputs_retained=str(request),physical_qualified=False)
        source.require(child.returncode==0 and result.is_file(),'bound PCB3D Rust operation refused: '+name)
        value=json.loads(result.read_text())
        space()
        source.require(value.get('schema')=='metaclaw.pcb3d-observation-result/2'
            and value.get('physical_qualified')is False and value.get('native_authority_verified')is False,'exact source-only Rust result required')
        return value['result']
    geometry=dict(aperture_scale=d['aperture_scale'],exterior_scale=d['exterior_scale'])
    roster=rust('observation-roster',dict(action='roster',geometry=geometry))
    source.require(set(roster)=={'points_m','samples','groups'} and 0<len(roster['points_m'])<65536
        and all(len(p)==3 and all(q.finite_numeric(v)for v in p)for p in roster['points_m']), 'bounded complete Rust point roster required')
    points=root/'observation-points.pts'
    points.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v,'.17g')for v in p)for p in roster['points_m'])+'\n',encoding='ascii')
    binding=dict(geometry_id=str(Path(project_path).resolve()),extraction_id=run_id,circuit_id=d['dut']['identity'],
        port_names=['P1','P2'],reference_ohms=[50.,50.],wave_convention='power-rms:+jwt',
        reference_planes=['actual-rectangle:x=-0.001524m','actual-rectangle:x=0.001524m'])
    network=rust('raw-network',dict(action='raw_network',touchstone_path=str(native_network_path),binding=binding,
        provenance=dict(source_kind='native_output',native_run_id=run_id,geometry_artifact=str(Path(project_path).resolve()),
            network_artifact=str(native_network_path),material_ids=[m['id']for m in plain['materials']],
            limitations=['Raw rejected scattering remains unqualified; field calibration and full material/radiation closure are independent.'])))
    initial=rust('initial-drives',dict(action='initial_sources'))['drives']
    source.require([v['role']for v in initial]==['P1_only','P2_only','common','differential'],'complete four initial source roles required')
    records=built['port_excitations'];proxy=PostprocessOnly(hfss);rows=[];failure=None
    roles=['P1_only','P2_only','common','differential','real_plus','real_minus','imaginary_plus','imaginary_minus']
    planned=[f'f{i}-{role}'for i in range(10)for role in roles];completed=[]
    def progress():
        (root/'acquisition-progress.json').write_text(json.dumps(dict(planned=planned,completed=completed,
            unrun=[v for v in planned if v not in completed],all_levels_acquired_together=True),indent=2))
    progress()
    try:
        for index,frequency in enumerate(source.DIRECT_HZ):
            matched=[v for v in network['samples']if v['frequency_hz']==frequency]
            stored=[v for v in database['fields']if v['frequency_hz']==frequency]
            source.require(len(matched)==len(stored)==1,'exact raw scattering and saved source-vector row required')
            measured={};prefix='f'+str(index)
            def measure(drive):
                space(12*(39*sum(d['quadrature_counts'])*101+8192)+3*1024**2+16384,17)
                started=time.perf_counter()
                name=prefix+'-'+drive['role'];raw=acquire_pattern(proxy,records,built['node_object_map'],drive,
                    'pcb_line : ObservationFields',frequency,points,root/name,q)
                completed.append(name);progress()
                if len(completed)==1:
                    check=rust('first-pattern-format',dict(action='validate_channels',geometry=geometry,channels=raw['channels']))
                    (root/'first-pattern-sanity.json').write_text(json.dumps(dict(format=check,
                        elapsed_s=time.perf_counter()-started,actual_channel_bytes=sum(Path(v['path']).stat().st_size for v in raw['channels']),
                        storage=space(),scientific_qualification=False),indent=2))
                loss=rust(name+'-loss',dict(action='loss_total',raw=[v['raw_scalar']for v in raw['material_losses']]))
                measured[drive['role']]=dict(raw=raw,loss=loss,drive=drive)
                space()
            for drive in initial:measure(drive)
            design=rust(prefix+'-balanced-plan',dict(action='plan',common_w=measured['common']['loss']['total_loss_w'],
                differential_w=measured['differential']['loss']['total_loss_w']))
            for drive in design['design']['drives'][2:]:measure(drive)
            source.require(len(measured)==8,'complete eight coherent patterns required')
            rows.append(dict(frequency_hz=frequency,measurements=measured,scattering=matched[0]['scattering'],
                raw_admittance=matched[0]['raw_admittance'],fresh_storage=stored[0],physical_qualified=False))
        # All raw patterns are acquired before any VI/quadrature/power gate is
        # applied. The arithmetic stage cannot erase an earlier failing row.
        (root/'all-raw-observations.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        for index,row in enumerate(rows):
            for role,m in row['measurements'].items():
                m['integrals']=rust('f'+str(index)+'-'+role+'-integrate',dict(action='integrate',geometry=geometry,
                    frequency_hz=row['frequency_hz'],source=m['drive'],scattering=row['scattering'],
                    channels=m['raw']['channels'],native_material_w=m['loss']['material_w'],
                    field_convention='HFSS-FieldsCalculator-peak:+jwt'))
                source.require(m['integrals']['local_observation_gates_accepted']is True,
                    'PCB3D progressive arithmetic refused at recorded count; higher arithmetic levels unrun')
            row['matrix_refinement']=rust('f'+str(index)+'-matrix-refinement',matrix_request(row,d['passive_baths']['temperature_k']),retain_refusal=True)
            row['field_loss_references']=matrix_reference_rows(row['matrix_refinement'],d['passive_baths']['temperature_k'])
            (root/('f'+str(index)+'-complete.json')).write_text(json.dumps(row,indent=2,allow_nan=False))
    except BaseException as error:
        failure=error
        raise
    finally:
        try:
            restored=restore(hfss)
            (root/'actual-nominal-restoration.json').write_text(json.dumps(restored,indent=2,allow_nan=False))
            source.require(hfss.save_project()is True,'restored PCB3D nominal project Save refused')
            (root/'restored-nominal-project.json').write_text(json.dumps(dict(saved=True,project_path=str(project_path))))
        except BaseException as error:
            (root/'restoration-failure.json').write_text(json.dumps(dict(type=type(error).__name__,message=str(error))))
            if failure is not None:failure.add_note('PCB source restoration failed: '+str(error))
            else:raise
        finally:
            (root/'forbidden-operation-attempts.json').write_text(json.dumps(proxy.attempted,indent=2))
    matrix_accepted=all(r.get('matrix_refinement',{}).get('accepted')is True for r in rows)
    accepted=matrix_accepted and all(m['integrals']['local_observation_gates_accepted']is True for r in rows for m in r['measurements'].values())
    result=dict(schema='metaclaw.pcb3d-complete-raw-reference/2',rows=rows,counts=d['quadrature_counts'],
        source=d,canonical_binding=simir['metadata']['canonical_design'],binding=binding,passive_baths=d['passive_baths'],
        all_ten_frequencies_complete=len(rows)==10,all_eight_patterns_complete=True,source_restored=restored,
        local_observation_gates_accepted=accepted,physical_qualified=False,
        both_basis_all_partition_final_two_matrix_gates_accepted=matrix_accepted,
        pending_gates=['strict network admission','both adjacent aperture/exterior controls','mesh/mode controls',
            'all3% independent model loss gates','2% independent line','fit/training/holdout'],
        native_files=[str(p)for p in root.rglob('*')if p.is_file()])
    (root/'reference.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    source.require(accepted,'PCB3D original VI/power/two-final-loss-quadrature gates failed after complete raw acquisition')
    result['strict_network_admission']=rust('strict-network-admission',dict(action='network_admission',touchstone_path=str(native_network_path),binding=binding,
        provenance=network['provenance']))
    result['pending_gates'].remove('strict network admission')
    result['native_files']=[str(p)for p in root.rglob('*')if p.is_file()]
    (root/'reference.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    space()
    return result
