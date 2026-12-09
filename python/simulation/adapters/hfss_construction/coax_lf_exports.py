"""Fresh LF eight-pattern/four-level exports; all RF arithmetic uses bound Rust."""
from pathlib import Path
import json
import os
import subprocess
from . import coax_coupling as coax, coax_field_loss as native, coax_lf_expression as lf
from .coax_field_loss_run import PostprocessOnly

COUNTS=[64,128,256,512]


def export_reference(hfss,simir,built,project_path,output,*,bound_runtime,backend,run_id,
                     database,native_network_path):
    lf.source(simir)
    if database.get('schema') == 'metaclaw.coax-lf-continued-field-database/1':
        from .coax_lf_continuation_run import validate_export_database
        validate_export_database(database, project_path, run_id)
    else:
        lf.require(database.get('schema')=='metaclaw.coax-lf-fresh-field-database/1'
            and database.get('fresh_source_binding',{}).get('run_id')==run_id
            and database['fresh_source_binding']['project_path']==str(Path(project_path).resolve()),
            'Fresh exact source/Analyze/ASOL proof required')
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    helper,_=backend.retained_bound_member(bound_runtime,'hfss/coax-lf/rust/coax-field-loss-reference.exe')
    c=simir['metadata']['coax_coupling'];q=backend.native_quantities
    geometry=dict(inner_radius_m=c['inner_radius_mm']*.001,outer_bore_radius_m=c['outer_bore_radius_mm']*.001,
        outer_radius_m=c['outer_radius_mm']*.001,length_m=c['length_mm']*.001,
        conductivity_s_m=c['conductivity_s_m'],dielectric_relative_permittivity=c['relative_permittivity'],
        reference_ohms=c['reference_ohms'])
    ledger=[]
    def rust(name,operation):
        request=root/(name+'-request.json');result=root/(name+'-result.json')
        request.write_text(json.dumps(dict(schema='metaclaw.coax-field-loss-reference-request/1',
            operation=operation),indent=2,allow_nan=False))
        with (root/(name+'-stdout.log')).open('xb')as stdout,(root/(name+'-stderr.log')).open('xb')as stderr:
            child=subprocess.run([str(helper),str(request),str(result)],stdout=stdout,stderr=stderr,
                timeout=30,check=False,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt'else 0)
        ledger.append(dict(name=name,action=operation['action'],exit_code=child.returncode))
        (root/'operation-ledger.json').write_text(json.dumps(ledger,indent=2))
        lf.require(child.returncode==0 and result.is_file(),'Bound Rust operation refused: '+name)
        value=json.loads(result.read_text())
        lf.require(value.get('schema')=='metaclaw.coax-field-loss-reference-operation/1'
            and value.get('physical_qualified')is False and value.get('native_authority_verified')is False,
            'Exact bounded single-Rust-solver result required')
        return value['result']
    roster=rust('port-planes',dict(action='roster_counts',geometry=geometry,counts=COUNTS))
    lf.require(set(roster)=={'points_m','groups'} and len(roster['points_m'])==3840
        and len(roster['groups'])==16 and all(len(v)==3 and all(q.finite_numeric(x)for x in v)
            for v in roster['points_m']),'Complete source-bound four-level physical port roster required')
    points=root/'port-plane-points.pts'
    points.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v,'.17g')for v in p)
        for p in roster['points_m'])+'\n',encoding='ascii')
    initial=rust('initial-sources',dict(action='initial_sources'))['drives']
    lf.require([v['role']for v in initial]==['P1_only','P2_only','common','differential'],
        'Exact four initial physical source roles required')
    binding=dict(geometry_id=str(Path(project_path).resolve()),extraction_id=run_id,
        circuit_id='unchanged-IHP-coax-LF-candidate',port_names=['P1','P2'],reference_ohms=[50.,50.],
        reference_planes=['actual-annular-face:z=0m','actual-annular-face:z=0.001m'],wave_convention='power-rms:+jwt')
    network=rust('raw-network',dict(action='raw_network',touchstone_path=str(native_network_path),
        binding=binding,provenance=dict(source_kind='native_output',native_run_id=run_id,
            geometry_artifact=str(Path(project_path).resolve()),network_artifact=str(native_network_path),
            material_ids=[v['id']for v in simir['materials']],limitations=[
                'Raw S is a calibration indicator only; no physical/native passivity or noise admission.'])))
    proxy=PostprocessOnly(hfss);rows=[]
    try:
        for index,frequency in enumerate(c['observation_frequencies_hz']):
            matched=[v for v in network['samples']if q.quantities_equal(str(frequency)+'Hz',
                str(v['frequency_hz'])+'Hz',dimension='frequency',allow_unit_conversion=True)]
            stored=[v for v in database['fields']if q.quantities_equal(str(frequency)+'Hz',
                str(v['frequency_hz'])+'Hz',dimension='frequency',allow_unit_conversion=True)]
            lf.require(len(matched)==len(stored)==1,'Exact new native field and raw scattering row required')
            scattering=matched[0]['scattering'];measured={};prefix='f'+str(index)
            def measure(drive):
                name=prefix+'-'+drive['role'];folder=root/name;folder.mkdir(exist_ok=False)
                source=native.apply_and_observe_source(proxy,built['port_excitations'],drive,quantities=q,
                    raw_events_path=folder/'raw-source-events.jsonl')
                solution=coax.field_solution(simir,simir['studies'][0]['id'])
                intrinsics=['Freq:=',format(frequency,'.17g')+'Hz','Phase:=','0deg']
                calc=proxy.odesign.GetModule('FieldsReporter')
                channels=native.export_vector_channels(calc,folder,points,solution,intrinsics)
                losses=[]
                for node in ['inner_conductor','outer_conductor']:
                    path=folder/(node+'-loss.txt')
                    calc.CalcStack('clear');calc.EnterQty('SurfaceLossDensity')
                    calc.EnterSurf(coax.native_name(built['node_object_map'][node]));calc.CalcOp('Integrate')
                    calc.CalculatorWrite(str(path),['Solution:=',solution],intrinsics);calc.CalcStack('clear')
                    lf.require(path.is_file()and 0<path.stat().st_size<=1024*1024,'Native conductor loss absent/oversized')
                    text=[v.strip()for v in path.read_text(encoding='utf-8-sig').splitlines()if v.strip()]
                    lf.require(text,'Native conductor loss scalar absent')
                    losses.append(dict(node=node,path=str(path),raw_scalar=text[-1]))
                raw=dict(source=source,frequency_hz=frequency,solution=solution,channels=channels,
                    conductor_losses=losses,fresh_field_storage=stored[0],counts=COUNTS,
                    precision_interpretation_verified=False,physical_qualified=False)
                (folder/'raw-pattern.json').write_text(json.dumps(raw,indent=2,allow_nan=False))
                loss=rust(name+'-loss',dict(action='loss_total',surface_loss_raw=[v['raw_scalar']for v in losses],
                    unit_context='native-SurfaceLossDensity-surface-integral-average-SI-W'))
                integrals=rust(name+'-integrals',dict(action='integrate_native_counts',geometry=geometry,
                    counts=COUNTS,source=drive,frequency_hz=frequency,field_convention='HFSS-FieldsCalculator-peak:+jwt',
                    scattering=scattering,channels=channels))
                measured[drive['role']]=dict(raw=raw,loss=loss,integrals=integrals)
            for drive in initial:measure(drive)
            # This remains an explicitly unverified format-derived resolution
            # scale, never a native accuracy bound or gate relaxation.
            floor=rust(prefix+'-resolution',dict(action='resolution_floor',one_port_loss_w=[
                measured[v]['loss']['total_loss_w']for v in ['P1_only','P2_only']],
                saved_field_precision='IEEE-binary32-complex-components'))['minimum_resolved_direct_loss_w']
            design=rust(prefix+'-balanced-plan',dict(action='plan',common_w=measured['common']['loss']['total_loss_w'],
                differential_w=measured['differential']['loss']['total_loss_w'],minimum_resolved_direct_loss_w=floor))
            for drive in design['drives'][2:]:measure(drive)
            lf.require(len(measured)==8,'Complete eight-pattern native roster required')
            reduced=[]
            for level,count in enumerate(COUNTS):
                common=measured['common']['integrals']['levels'][level]['voltage_rms_v']
                differential=measured['differential']['integrals']['levels'][level]['voltage_rms_v']
                thermal=rust(prefix+'-thermal-'+str(count),dict(action='reduce',measurements={
                    key+'_w':measured[role]['loss']['total_loss_w']for key,role in [
                        ('common','common'),('differential','differential'),('real_plus','real_plus'),
                        ('real_minus','real_minus'),('imaginary_plus','imaginary_plus'),('imaginary_minus','imaginary_minus')]},
                    voltage_basis_rms_v_per_sqrt_w=[common[0],differential[0],common[1],differential[1]],
                    controls=dict(reference_ohms=[50.,50.],temperature_k=300.,minimum_resolved_direct_loss_w=floor,
                        maximum_voltage_basis_condition=1e8,maximum_relative_solve_residual=1e-10)))
                reduced.append(dict(count=count,thermal_reference=thermal))
            row=dict(frequency_hz=frequency,measurements=measured,reduced_by_count=reduced,
                source_scattering=scattering,physical_qualified=False)
            (root/(prefix+'-complete.json')).write_text(json.dumps(row,indent=2,allow_nan=False));rows.append(row)
    finally:
        restored=lf.restore_sources(hfss)
        (root/'restored-symbolic-PP-sources.json').write_text(json.dumps(restored,indent=2))
        (root/'forbidden-operations.json').write_text(json.dumps(proxy.attempted,indent=2))
    return dict(schema='metaclaw.coax-lf-fresh-field-loss-reference/1',rows=rows,counts=COUNTS,
        all_eight_frequencies_complete=len(rows)==8,all_eight_patterns_per_frequency=True,
        original_native_run_id=run_id,native_analysis_performed=True,source_restored_before_save=restored,
        old_Q_replaced=False,numerical_matrix_model_agreement_pending=True,
        physical_qualified=False,native_files=[str(v)for v in root.rglob('*')if v.is_file()])
