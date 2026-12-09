"""Both unchanged channel00 circuits in a scoped schematic loading experiment.

Preparation/parsing only. The parent campaign dispatches each state separately.
The explicit common-SUBSTRATE assumption uses the PA's existing RSUB only;
it is not an observation of a semiconductor domain or a physical return route.
"""
from copy import deepcopy
import math
from pathlib import Path
import re
import shutil
import uuid

import numpy as np
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same
from . import channel_circuit as pa

SCHEMA='metahz.rfic-channel-loaded-schematic-diagnostic/1'
VERSION='unchanged-channel00-two-state-20261003-v1'
BODY_VERSION='common-body-channel00-two-state-20261004-v1'
BODY_VARIANT='common_substrate_finite_return_v1'
ASSUMPTIONS={
    'interstage':'pc_ch_00.RF_OUT directly connected to pa_ch_00.RF_IN in schematic; physical interstage impedance omitted',
    'interstage_authority':'metaclaw_core/rfdesign/physical.py: net_ch_00_pc_out, phase-cell output to amplifier input',
    'substrate':'Both unchanged SUBSTRATE ports share one schematic node and the existing PA RRSUB=10ohm; no additional R/G or physical body tie',
    'substrate_authority':'Explicit controller-selected diagnostic common-SUBSTRATE hypothesis, 2026-10-03; shared physical partition remains unknown',
    'drivers':'Recorded SEL/SEL_N voltages imposed by ideal external DC sources; no physical driver model',
    'external_loading':'50ohm matched external schematic source/load; no actual array/radiator/distribution impedance',
}
EXTRA_SOURCES=('pc_ch_00.sp',)


def assumptions(body_variant=None):
    if body_variant not in (None,BODY_VARIANT):raise ValueError('Unknown loaded diagnostic body variant')
    result=deepcopy(ASSUMPTIONS)
    if body_variant is not None:
        result['substrate']='MOS b and resistor bn share explicit SUBSTRATE intent with the PA and its existing RRSUB=10ohm; GND hard return stays separate; no added impedance or physical body tie'
        result['substrate_authority']='Explicit process_common_substrate recipe; local unisolated pwell intent; finite external substrate/compact ownership and parent metal remain unqualified'
    return result


def _source(root,body_variant=None):
    assumptions(body_variant)
    capsule,supplies,requirement=pa._capsule(root)
    compiled=yaml_io.read_yaml(Path(root)/'whitebox.yaml')
    phase=[c for c in compiled['components'] if c['component_id']=='pc_ch_00']
    if len(phase)!=1:raise ValueError('One current phase cell required')
    text=(Path(root)/'pc_ch_00.sp').read_text(encoding='utf-8')
    if text!=phase[0]['circuit_text']:raise ValueError('Phase source differs from current DeviceIR')
    rows=[line.split() for line in text.splitlines() if line and not line.startswith('*')]
    if rows[0]!=['.subckt','pc_ch_00','RF_IN','RF_OUT','SEL','SEL_N','GND','SUBSTRATE']:
        raise ValueError('Reviewed phase terminal order changed')
    mos=[r for r in rows if r[0].startswith('X') and len(r)>5 and r[5]=='sg13_lv_nmos']
    resistors=[r for r in rows if r[0].startswith('X') and len(r)>4 and r[4]=='rhigh']
    if (len(mos)!=8 or len(resistors)!=8 or sum(r[0].startswith('T') for r in rows)!=2
            or any(r[4]!=('SUBSTRATE' if body_variant else 'GND') or 'rfmode=1' not in r or 'pre_layout=1' not in r for r in mos)):
        raise ValueError('Unchanged eight-MOS, eight-process-gate-R and two-line recipe required')
    if body_variant is not None:
        if not phase[0]['source']['recipe_version'].endswith('.process_common_substrate'):
            raise ValueError('Explicit generated common-substrate recipe required')
        pa_rows=[line.split() for line in (Path(root)/'pa_ch_00.sp').read_text().splitlines()]
        rsub=[row for row in pa_rows if row and row[0]=='RRSUB']
        if len(rsub)!=1 or len(rsub[0])!=4 or rsub[0][1:3]!=['SUBSTRATE','GND'] or float(rsub[0][3])!=10.:
            raise ValueError('Existing finite PA10ohm substrate boundary must be preserved')
    states=[]
    for bit in (0,1):
        state=yaml_io.read_yaml(Path(root)/f'state-{bit}.yaml');biases=state['phase_biases']
        if set(biases)!={'SEL','SEL_N'}:raise ValueError('Exact complementary control interface required')
        values={}
        for name,value in biases.items():
            if value['unit']!='V' or value['quantity_kind']!='voltage':raise ValueError('Phase bias must be voltage')
            values[name]=pa._number(value['value'],'phase bias')
        expected={'SEL':1.2*bit,'SEL_N':1.2*(1-bit)}
        if values!=expected:raise ValueError('Frozen0/1.2V complementary states changed')
        states.append(values)
    return capsule,supplies,requirement,states


def _models(root,executable):
    root=Path(root).resolve(strict=True);models=pa._model_closure(root)
    todo=['cornerMOSlv.lib'];seen=set()
    while todo:
        name=todo.pop()
        if name in seen:continue
        seen.add(name);path=pa._contained(root/'ngspice',name)
        if path.parent!=root/'ngspice':raise ValueError('MOS includes must remain in the admitted flat model root')
        models[name]=path
        for line in path.read_text(encoding='latin1').splitlines():
            row=line.strip().split()
            if row and (row[0].lower() in ('.include','.inc') or (row[0].lower()=='.lib' and len(row)>=3)):
                todo.append(row[1].strip('"\''))
    source=models['sg13g2_moslv_mod.lib'].read_text(encoding='latin1')
    if not re.search(r'(?im)^\s*\.subckt\s+sg13_lv_nmos\s+d\s+g\s+s\s+b\s*$',source):
        raise ValueError('Actual MOS compact terminal order missing')
    if not re.search(r'(?im)^\s*\.lib\s+mos_tt\s*$',models['cornerMOSlv.lib'].read_text(encoding='latin1')):
        raise ValueError('Frozen nominal MOS corner missing')
    modules=Path(executable).parent.parent/'lib/ngspice'
    for name in ('psp103.osdi','psp103_nqs.osdi'):models[name]=pa._contained(modules,name)
    return models


def compile_deck(bit,body_variant=None):
    assumptions(body_variant)
    if type(bit) is not int or bit not in (0,1):raise ValueError('Exact phase bit required')
    deck=pa.compile_deck({'VCC':1.4,'VBIAS':1.1})
    deck=deck.replace('Current channel00 PA schematic diagnostic; not an extracted channel',
        f'{"Common-body" if body_variant else "Unchanged"} channel00 phase plus PA; state{bit}; UNEXTRACTED schematic diagnostic')
    deck=deck.replace('.include source/pa_ch_00.sp',
        '.lib models/cornerMOSlv.lib mos_tt\n.include source/pa_ch_00.sp\n.include source/pc_ch_00.sp')
    deck=deck.replace('XPA RF_IN RF_OUT VCC VBIAS 0 SUBSTRATE pa_ch_00',
        'XPC RF_IN INTERSTAGE SEL SEL_N 0 SUBSTRATE pc_ch_00\nXPA INTERSTAGE RF_OUT VCC VBIAS 0 SUBSTRATE pa_ch_00')
    deck=deck.replace('.control',f'VSEL SEL 0 DC {1.2*bit:.17g}\nVSELN SEL_N 0 DC {1.2*(1-bit):.17g}\n.control',1)
    deck=deck.replace('pre_osdi models/r3_cmc.osdi',
        'pre_osdi models/r3_cmc.osdi\npre_osdi models/psp103.osdi\npre_osdi models/psp103_nqs.osdi')
    return deck


def prepare(capsule_root,destination,*,model_root=pa.MODEL_ROOT,executable=None,body_variant=None):
    source=Path(capsule_root).resolve(strict=True)
    capsule,supplies,requirement,biases=_source(source,body_variant)
    exe=Path(executable).resolve(strict=True) if executable is not None else pa.native_executable()
    if exe is None or not exe.is_file():raise FileNotFoundError('Existing configured ngspice required')
    models=_models(model_root,exe)
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    pair_id='loaded_'+uuid.uuid4().hex
    plans=[]
    for bit in (0,1):
        job=root/f'state-{bit}';job.mkdir();snapshots=[]
        for directory,entries in [('source',{n:source/n for n in (*pa.CAPSULE_FILES,*EXTRA_SOURCES)}),('models',models)]:
            (job/directory).mkdir()
            for name,original in entries.items():
                relative=directory+'/'+name;shutil.copyfile(original,job/relative)
                snapshots.append({'path':relative,'original':str(original.resolve())})
        (job/'circuit.cir').write_text(compile_deck(bit,body_variant),encoding='utf-8',newline='\n')
        request={'schema':SCHEMA,'generator_version':BODY_VERSION if body_variant else VERSION,'base_fixture_version':pa.VERSION,
            'pair_id':pair_id,'state':bit,'scope':'schematic_diagnostic','extraction_status':'UNEXTRACTED',
            'source_binding':deepcopy(capsule['source_binding']),'geometry_artifact_id':capsule['geometry_artifact_id'],
            'phase_biases_V':biases[bit],'frequency_hz':60e9,'temperature_c':25.,
            'reference_ohm':[50.,50.],'ordered_ports':['pc_ch_00.RF_IN','pa_ch_00.RF_OUT'],
            'reference_planes':'External schematic component terminals; no physical de-embedding',
            'wave_convention':'Unit RMS linear AC phasors; positive current into DUT; a=(V+RI)/(2sqrt(R)), b=(V-RI)/(2sqrt(R))',
            'assumptions':assumptions(body_variant),'inherited_blockers':capsule['missing_members'],
            'frozen_requirements':yaml_io.read_yaml(source/'state-0.yaml')['frozen_requirements'],
            'model_domain':'unqualified; no physical/loaded/nonlinear validity or driver claim',
            'snapshots':snapshots,'cwd':str(job),'command':[str(exe),'-n','-b','-o','native.log','circuit.cir'],
            'expected_outputs':list(pa.OUTPUTS),'proposed_limits':{'launches':1,'seconds':None if body_variant else 120,'memory_bytes':1024**3,'gpu_bytes':0},
            'physical_qualified':False,'rf_requirement_evaluated':False,'optimization_objective_eligible':False}
        if body_variant is not None:request['body_variant']=body_variant
        yaml_io.write_yaml(job/'request.yaml',request);plans.append(request)
    manifest={'schema':SCHEMA,'pair_id':pair_id,'state_jobs':[p['cwd'] for p in plans],
        'commands':[p['command'] for p in plans],'total_proposed_launches':2,
        'source_binding':capsule['source_binding'],'geometry_artifact_id':capsule['geometry_artifact_id'],
        'assumptions':assumptions(body_variant),'physical_qualified':False}
    if body_variant is not None:manifest['body_variant']=body_variant
    yaml_io.write_yaml(root/'pair.yaml',manifest)
    validate_pair(root)
    return manifest


def validate_prepared(job_dir):
    job=Path(job_dir).resolve(strict=True);r=yaml_io.read_yaml(job/'request.yaml')
    body_variant=r.get('body_variant')
    capsule,_,_,biases=_source(job/'source',body_variant);bit=r.get('state')
    if (r.get('schema')!=SCHEMA or r.get('generator_version')!=(BODY_VERSION if body_variant else VERSION) or r.get('base_fixture_version')!=pa.VERSION
            or type(bit) is not int or bit not in (0,1) or r.get('scope')!='schematic_diagnostic'
            or r.get('extraction_status')!='UNEXTRACTED' or r.get('cwd')!=str(job)
            or r.get('frequency_hz')!=60e9 or r.get('temperature_c')!=25.
            or not same(r.get('source_binding'),capsule['source_binding'])
            or r.get('geometry_artifact_id')!=capsule['geometry_artifact_id']
            or r.get('phase_biases_V')!=biases[bit] or r.get('reference_ohm')!=[50.,50.]
            or not same(r.get('assumptions'),assumptions(body_variant))
            or r.get('ordered_ports')!=['pc_ch_00.RF_IN','pa_ch_00.RF_OUT']
            or any(r.get(k) is not False for k in ('physical_qualified','rf_requirement_evaluated','optimization_objective_eligible'))):
        raise ValueError('Frozen loaded diagnostic state/source/boundary changed')
    if (job/'circuit.cir').read_text(encoding='utf-8')!=compile_deck(bit,body_variant):raise ValueError('Prepared loaded deck changed')
    if not same(r.get('frozen_requirements'),yaml_io.read_yaml(job/'source/state-0.yaml')['frozen_requirements']):
        raise ValueError('Frozen system requirements changed')
    expected_sources={'source/'+n for n in (*pa.CAPSULE_FILES,*EXTRA_SOURCES)}
    snapshots=r['snapshots'];paths=[x['path'] for x in snapshots]
    if len(paths)!=len(set(paths)) or {p for p in paths if p.startswith('source/')}!=expected_sources:
        raise ValueError('Exact source snapshots required')
    for row in snapshots:
        if pa._contained(job,row['path']).read_bytes()!=Path(row['original']).read_bytes():raise ValueError('Snapshot differs from original')
    if r['command'][1:]!=['-n','-b','-o','native.log','circuit.cir'] or r['expected_outputs']!=list(pa.OUTPUTS):
        raise ValueError('Native command/output boundary changed')
    model_root=Path(next(x['original'] for x in snapshots if x['path']=='models/cornerMOSlv.lib')).parent.parent
    expected=_models(model_root,r['command'][0])
    if {p for p in paths if p.startswith('models/')}!={'models/'+n for n in expected}:
        raise ValueError('Actual process model closure incomplete')
    return r


def validate_pair(root):
    root=Path(root).resolve(strict=True);manifest=yaml_io.read_yaml(root/'pair.yaml')
    requests=[validate_prepared(root/f'state-{b}') for b in (0,1)]
    if (manifest.get('schema')!=SCHEMA or manifest.get('state_jobs')!=[r['cwd'] for r in requests]
            or [r['state'] for r in requests]!=[0,1]
            or manifest.get('total_proposed_launches')!=2 or manifest.get('physical_qualified') is not False
            or manifest.get('commands')!=[r['command'] for r in requests]
            or any(r['pair_id']!=manifest['pair_id'] for r in requests)
            or not same(manifest.get('source_binding'),requests[0]['source_binding'])
            or manifest.get('geometry_artifact_id')!=requests[0]['geometry_artifact_id']
            or not same(manifest.get('assumptions'),assumptions(manifest.get('body_variant')))
            or any(r.get('body_variant')!=manifest.get('body_variant') for r in requests)
            or not same(requests[0]['source_binding'],requests[1]['source_binding'])
            or requests[0]['geometry_artifact_id']!=requests[1]['geometry_artifact_id']):
        raise ValueError('Both states must share one current source/geometry and pair identity')
    for directory in ('source','models'):
        left={p.name:p.read_bytes() for p in (root/'state-0'/directory).iterdir()}
        right={p.name:p.read_bytes() for p in (root/'state-1'/directory).iterdir()}
        if left!=right:raise ValueError('Phase states may not alter source geometry or model snapshots')
    return requests


def _execution(job,r):
    receipt=yaml_io.read_yaml(job/'execution.yaml');tree=receipt.get('process_tree',{})
    if (receipt.get('schema')!='metahz.rfic-engineering-worker/1' or receipt.get('status')!='PROCESS_COMPLETED'
            or receipt.get('family')!='channel_rf' or receipt.get('authority_ref') not in ('received_campaign_authority','received_codesign_authority')
            or not receipt.get('ledger_receipt') or receipt.get('cwd')!=str(job) or receipt.get('command')!=r['command']
            or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
            or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','root_exit_code','terminated_by_limit'))
            or type(tree.get('total_processes')) is not int or tree['total_processes']<1
            or receipt.get('memory',{}).get('scope')!='windows_job_committed_memory_including_descendants'):
        raise ValueError('Actual completed, zero-exit, empty-owned-tree campaign receipt required')
    return receipt


def parse(job_dir):
    job=Path(job_dir).resolve(strict=True);r=validate_prepared(job);execution=_execution(job,r)
    for name in pa.OUTPUTS:pa._contained(job,name)
    log=(job/'native.log').read_text(encoding='utf-8',errors='replace')
    if re.search(r'(?im)^\s*(?:fatal|error)\b|timestep too small|singular matrix|no convergence|simulation interrupted',log):
        raise ValueError('Native analysis reports numerical failure')
    op=pa.parse_raw(job/'op.raw')
    nodes=['rf_in','interstage','rf_out','vcc','vbias','substrate','sel','sel_n','xpa.base','xpa.collector','xpa.emitter']
    dc={f'v({n})':pa._scalar(op,f'v({n})',real=True) for n in nodes}
    dc.update({f'i({n})':pa._scalar(op,f'i({n})',real=True) for n in ('vcc','vbias','vsel','vseln')})
    for name,value in [('vcc',1.4),('vbias',1.1),('sel',r['phase_biases_V']['SEL']),('sel_n',r['phase_biases_V']['SEL_N'])]:
        if not math.isclose(dc[f'v({name})'],value,abs_tol=1e-10,rel_tol=0):raise ValueError('Solved frozen bias differs')
    phase_dc=[]
    external={'RF_IN':'rf_in','RF_OUT':'interstage','SEL':'sel','SEL_N':'sel_n','SUBSTRATE':'substrate'}
    for line in (job/'source/pc_ch_00.sp').read_text(encoding='utf-8').splitlines():
        row=line.split()
        if len(row)<6 or not row[0].startswith('X') or row[5]!='sg13_lv_nmos':continue
        values={}
        for role,node in zip(('d','g','s','b'),row[1:5]):
            vector=f'v({external.get(node,"xpc."+node.lower())})'
            values[role]=0. if node=='GND' else pa._scalar(op,vector,real=True)
        phase_dc.append({'device_id':'pc_ch_00.'+row[0][1:],
            'model_terminal_order':['d','g','s','b'],'terminal_voltage_V':values,
            'VGS_V':values['g']-values['s'],'VDS_V':values['d']-values['s'],
            'VBS_V':values['b']-values['s'],'VBD_V':values['b']-values['d'],
            'body_reference':'compact b pin on finite-return schematic SUBSTRATE' if r.get('body_variant') else 'unchanged compact b pin connected to schematic GND',
            'stress_qualified':False})
    v=np.empty((1,2,2),complex);i=np.empty_like(v);internal=[]
    for excitation in (0,1):
        raw=pa.parse_raw(job/f'ac_{excitation}.raw')
        if pa._scalar(raw,'frequency',real=True)!=60e9:raise ValueError('Frozen AC frequency differs')
        for port,node in enumerate(('rf_in','rf_out')):
            v[0,port,excitation]=pa._scalar(raw,f'v({node})')
            i[0,port,excitation]=-pa._scalar(raw,f'i(vp{port})')
            source=pa._scalar(raw,'v(source_in)' if port==0 else 'v(source_out)')
            expected=complex(int(port==excitation))
            if abs(source-expected)>1e-10 or abs(source-v[0,port,excitation]-50*i[0,port,excitation])>1e-8:
                raise ValueError('Independent source/current normalization inconsistent')
        internal.append(pa._scalar(raw,'v(interstage)'))
    network=pa.measured_network(v,i,50.)
    if not np.isfinite(network['S']).all():raise ValueError('Recovered two-port is nonfinite')
    encode=lambda a:np.stack((np.real(a),np.imag(a)),axis=-1).tolist()
    magnitude=float(abs(network['S'][0,1,0]))
    if not math.isfinite(magnitude):raise ValueError('Nonfinite recovered forward transmission')
    return {'schema':SCHEMA,'pair_id':r['pair_id'],'state':r['state'],'scope':'schematic_diagnostic',
        'extraction_status':'UNEXTRACTED','source_binding':r['source_binding'],'geometry_artifact_id':r['geometry_artifact_id'],
        'frequency_hz':60e9,'temperature_c':25.,'reference_ohm':[50.,50.],'body_variant':r.get('body_variant'),
        'ordered_ports':r['ordered_ports'],'assumptions':r['assumptions'],'execution':execution,
        'dc_observations':dc,'phase_device_dc':phase_dc,
        'dc_supplied_power_W':-(1.4*dc['i(vcc)']+1.1*dc['i(vbias)']+
            r['phase_biases_V']['SEL']*dc['i(vsel)']+r['phase_biases_V']['SEL_N']*dc['i(vseln)']),
        'S_ri':encode(network['S']),'voltage_ri':encode(v),'current_into_dut_ri':encode(i),
        'interstage_voltage_by_excitation_ri':encode(np.asarray(internal)),
        'matched_transducer_gain_db':20*math.log10(magnitude) if magnitude>0 else None,
        'incident_condition':network['condition'].tolist(),
        'power_identity_absolute_error_W':network['power_identity_absolute_error_W'],
        'physical_qualified':False,'rf_requirement_evaluated':False,'optimization_objective_eligible':False,
        'limitations':['No qualified physical interstage or shared substrate partition',
            'No physical drivers, intended-power, thermal/stress, stability or band qualification',
            'Existing ideal T lines and lumped matching remain unextracted',
            'Schematic matched external load is not the antenna/array load']}


def parse_pair(root):
    requests=validate_pair(root);results=[parse(Path(root)/f'state-{b}') for b in (0,1)]
    h=[complex(*result['S_ri'][0][1][0]) for result in results]
    nonzero=all(abs(value)>0 for value in h)
    # Unit-magnitude normalization avoids overflow/underflow in H1*conj(H0).
    unit=lambda value:complex(value.real/abs(value),value.imag/abs(value))
    ratio=unit(h[1])*np.conj(unit(h[0])) if nonzero else None
    return {'schema':SCHEMA,'pair_id':requests[0]['pair_id'],'states':results,
        'phase_difference_rad':float(np.angle(ratio)) if nonzero else None,
        'phase_error_from_pi_rad':float(np.angle(-ratio)) if nonzero else None,
        'phase_status':'FINITE_NONZERO_ARITHMETIC_ONLY' if nonzero else 'UNDEFINED_ZERO_TRANSMISSION',
        'phase_qualified':False,'phase_uncertainty':'Not evaluated; no numerical transmission floor qualified',
        'requirement_verdict':'NOT_EVALUATED','physical_qualified':False,'optimization_objective_eligible':False}
