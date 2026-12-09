"""Bounded readback of complete exports after an independently reconciled close.

Never launches HFSS, alters old receipts, or turns a failed automatic producer
seal into success. The narrow accepted fault is the known post-release journal
protocol import; every native acquisition and owned-release gate must precede it.
"""
from datetime import datetime,timezone
from pathlib import Path
import math
import re
import numpy as np
from metaclaw_core import yaml_io

SCHEMA='metaclaw.rfic60-retained-output-finalization/1'


def require(ok,message):
    if not ok:raise ValueError(message)


def validate_release(report,original,host,reconciliation):
    require(original.get('execution_id')==report.get('run_id') and isinstance(report.get('run_id'),str)
        and bool(report['run_id']), 'Original execution and native report run identities differ')
    require(original.get('success') is False and original.get('stage')=='native_worker_failed',
        'Original failed worker result must remain explicit')
    require(report.get('success') is False and report.get('stage')=='native_exports'
        and report.get('operational_completion_observed') is True and report.get('convergence_verified') is True
        and report.get('native_reopen',{}).get('verified') is True and 'error' not in report
        and report.get('cleanup_error')=={'type':'ImportError','message':'attempted relative import with no known parent package'},
        'Only complete native acquisition followed by the exact terminal protocol import fault is admitted')
    release=report.get('release_desktop',{})
    require(release.get('success') is True and release.get('owned_processes_exit_verified') is True
        and release.get('unexpected_new_processes')==[], 'Exact owned native release is required')
    require(host.get('processReleaseVerified') is True and host.get('timedOut') is False and host.get('failure') is None,
        'Owned source host release must be verified')
    require(reconciliation.get('status')=='already_restored' and reconciliation.get('accepted_host_state') is True
        and reconciliation.get('user_config_mutated') is False and reconciliation.get('native_launch_performed') is False
        and reconciliation.get('aedt_family_inventory_empty') is True
        and reconciliation.get('transaction_id')==report.get('run_id'), 'Independent released-host reconciliation differs')
    require(report.get('retained_solution_export_only') is True
        and len(report.get('setups',[]))==1
        and report['setups'][0].get('resource_solve',{}).get('native_analysis_performed_this_invocation') is False,
        'Finalization cannot admit an unbound new analysis')


def source_waves(record,names,*,post_processing=None):
    require(record.get('canonical_source_order')==names and record.get('native_source_order')==names,
        'Native source roster/order differs')
    require(type(record.get('include_port_post_processing')) is bool
        and (post_processing is None or record['include_port_post_processing']==post_processing),
        'Native source postprocessing state differs')
    values=[]
    for key,unit in (('native_magnitudes','W'),('native_phases','deg')):
        entries=record.get(key,[])
        require(isinstance(entries,list) and len(entries)==len(names),'Complete native magnitude/phase roster required')
        require(all(isinstance(v,str) and re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'+unit,v) for v in entries),
            'Native source quantity units are not explicit')
        values.append(np.array([float(v[:-len(unit)]) for v in entries]))
    power,phase=values
    actual=np.asarray(record.get('actual_incident_waves_real'),float)+1j*np.asarray(record.get('actual_incident_waves_imag'),float)
    require(actual.shape==(len(names),) and np.isfinite(actual).all() and np.isfinite(power).all()
        and np.isfinite(phase).all() and np.all(power>=0)
        and np.allclose(actual,np.sqrt(power)*np.exp(1j*np.deg2rad(phase)),rtol=1e-12,atol=1e-12),
        'Native source waves differ from retained magnitude/phase readback')
    return actual


def validate_case_source(case,fields,fi,pi,names,limit):
    require(case['source_before']==case['source_after'],'Source before-after readbacks differ')
    waves=source_waves(case['source_before'],names,post_processing=True)
    expected=fields['incident_response'][fi,:,pi] if pi<len(names) else fields['coherent_incident_waves'][fi]
    require(np.allclose(waves,expected,rtol=0,atol=limit),'Native source differs from retained incident-wave array')


def finalize(run_root,original_result,reconciliation_path,output):
    """Validate retained native arrays and release evidence into a separate receipt."""
    from .hfss60_native import CHANNELS, operational_allocation, _read_fields
    from simulation.adapters.hfss_construction.backend import load_backend
    root=Path(run_root).resolve(strict=True);output=Path(output)
    require(not output.exists(),'Retained finalization is create-only')
    original=yaml_io.read_yaml(original_result);report=yaml_io.read_yaml(root/'evidence/hfss-run-report.yaml')
    host=yaml_io.read_yaml(root.with_name(root.name+'-host')/'host-release.yaml')
    host_result=yaml_io.read_yaml(root.with_name(root.name+'-host')/'result.yaml')
    reconciliation=yaml_io.read_yaml(reconciliation_path)
    validate_release(report,original,host,reconciliation)
    require(host.get('requestSha256')==host_result.get('requestSha256')
        and host_result.get('result',{}).get('execution_id')==report['run_id'],
        'Owned host request/result identity differs from this native run')
    require(Path(original['run_dir']).resolve()==root,'Original result names another run')
    simir=yaml_io.read_yaml(root/'bound-runtime/hfss/simir_input.yaml')
    source=simir['metadata']['canonical_design']['request'];controls=source['execution']
    deadline=datetime.fromisoformat(operational_allocation(controls)['deadline_utc'].replace('Z','+00:00'))
    require(datetime.now(timezone.utc)<deadline,'The separate retained-output allocation expired')
    exports=report['rfic60_exports'];native=root/'exports/rfic60'
    require(exports['candidate_id']==source['scene']['candidate_id'] and exports['geometry_revision']==source['scene']['revision'],
        'Native export candidate/revision differs')
    files=[Path(p).resolve(strict=True) for p in exports['files']]
    require(len(set(files))==len(files) and all(p.is_file() and p.is_relative_to(native) and not p.is_symlink() for p in files),
        'Export roster contains missing, duplicated or escaped files')
    require(sum(p.stat().st_size for p in files)<=controls['budget']['maximum_export_bytes'],'Retained export exceeds allocation')
    with np.load(native/'complex-fields.npz',allow_pickle=False) as data: fields={k:data[k] for k in data.files}
    with np.load(native/'multiport.npz',allow_pickle=False) as data: network={k:data[k] for k in data.files}
    freq=exports['frequencies_hz'];n=len(source['scene']['ports']);count=math.prod(controls['grid']['counts'])
    require(np.array_equal(network['frequencies_hz'],freq) and np.array_equal(fields['frequencies_hz'],freq)
        and network['s'].shape==(len(freq),n,n) and np.isfinite(network['s']).all(),'Complete finite native network/frequencies required')
    require(fields['e_basis'].shape==fields['h_basis'].shape==(len(freq),n,count,3)
        and fields['e_simultaneous'].shape==fields['h_simultaneous'].shape==(len(freq),count,3),
        'Complete native basis and coherent field shapes required')
    grid=controls['grid'];stop=np.asarray(grid['origin'])+np.asarray(grid['spacing'])*(np.asarray(grid['counts'])-1)
    spec={'field_contract':'complex_vector_eh_ri_v1','channel_order':CHANNELS,'grid_samples':grid['counts'],
        'grid_start':grid['origin'],'grid_stop':stop.tolist(),'grid_step':grid['spacing']}
    backend=load_backend();cases=[]
    names=[e['id'] for e in simir['excitations']]
    for fi,f in enumerate(freq):
        for pi in range(n+1):
            label=f'f{fi:04d}_'+(f'p{pi:04d}' if pi<n else 'coherent')
            case=yaml_io.read_yaml(native/(label+'.yaml'))
            require(case['case']==label and case['frequency_hz']==f and case['source_before']==case['source_after'],
                'Native source/frequency before-after readback differs')
            validate_case_source(case,fields,fi,pi,names,controls['comparison']['source_residual_limit'])
            paths=[native/(label+'_'+channel+'.fld') for channel in CHANNELS]
            semantics=backend.validate_complex_vector_field_export_bundle(paths,spec,'um',case['field_semantics']['files'])
            xyz,e,h=_read_fields(paths,semantics,native,controls)
            require(np.array_equal(xyz,fields['coordinates_m']),'Native retained coordinate roster differs')
            for name,actual in (('e',e),('h',h)):
                expected=fields[name+'_basis'][fi,pi] if pi<n else fields[name+'_simultaneous'][fi]
                require(np.array_equal(actual,expected),'Retained field array differs from raw native components')
            cases.append(label)
    require(exports['cases_completed']==len(cases) and (native/'restored-sources.yaml').is_file(),
        'Complete source restoration/case evidence required')
    restored=yaml_io.read_yaml(native/'restored-sources.yaml')
    restored_waves=source_waves(restored,names)
    baseline_path=native/'baseline-sources.yaml'
    if baseline_path.exists():
        baseline=yaml_io.read_yaml(baseline_path)
        require(np.allclose(restored_waves,source_waves(baseline,names),rtol=1e-12,atol=1e-12)
            and restored['include_port_post_processing']==baseline['include_port_post_processing'],
            'Restored native source state differs from retained baseline')
    require(Path(report['solved_project']['path']).resolve().is_relative_to(root/'project')
        and Path(report['solved_project']['path']).stat().st_size==report['solved_project']['size'],
        'Saved native project is missing or differs in length')
    result={'schema':SCHEMA,'finalized_at_utc':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'run_dir':str(root),'original_failed_result':str(Path(original_result).resolve()),
        'original_native_report':str(root/'evidence/hfss-run-report.yaml'),
        'original_automatic_seal_success':False,'original_receipts_modified':False,'native_rerun_performed':False,
        'retained_output_finalization':{'complete_native_exports_verified':True,'raw_component_semantics_verified':True,
            'source_before_after_verified':True,'saved_project_present':True,'owned_solver_release_verified':True,
            'owned_host_release_verified':True,'independent_host_reconciliation_verified':True},
        'reconciliation_receipt':str(Path(reconciliation_path).resolve()),'convergence_verified':True,
        'native_report':report,'case_count':len(cases),'candidate_id':exports['candidate_id'],
        'scientific_validation_verified':False,'independent_pngf_comparison_verified':False,
        'baseline_source_record_retained':baseline_path.exists(),
        'lifecycle_scope':'Independent released-host reconciliation; original automatic producer seal remains failed'}
    yaml_io.write_yaml(output,result,overwrite=False)
    return result


def main(argv=None):
    import argparse
    import json
    parser=argparse.ArgumentParser(description='Read complete released HFSS exports without changing the failed original seal')
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--original-result',type=Path,required=True)
    parser.add_argument('--reconciliation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    result=finalize(args.run_root,args.original_result,args.reconciliation,args.output)
    print(json.dumps({'schema':result['schema'],'case_count':result['case_count'],
        'original_automatic_seal_success':False,'native_rerun_performed':False,'output':str(args.output)}))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
