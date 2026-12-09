"""Source-derived two-CE development diagnostic; preparation/readback, never dispatch.

The retained one-stage capsule authenticates source consistency only. It does
not provide geometry, extraction or RF qualification for this new circuit.
"""
from copy import deepcopy
from pathlib import Path
import math
import re

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw
from metaclaw_solvers.rfic_amplifier.validation import stability
from metaclaw_solvers.rfic_inverse.coupling import measured_network
from . import channel_circuit as cc
from . import amplifier_feedback_topology as feedback

SCHEMA = 'metahz.rfic-two-ce-diagnostic/1'
VERSION = 'source-derived-two-ce-20261004-v2'
CASES = ('baseline', 'feedback_1k', 'capacitor_omitted_1k')
PORTS = ['RF_IN', 'RF_OUT']
FIXTURES = ('RRLQ', 'LLQ', 'LL8', 'CC12', 'RRE', 'LLE', 'RRSUB')


def topology(text, case):
    """Flatten exact reviewed leaves; no ideal gain block or hidden stage macro."""
    if case not in CASES:
        raise ValueError('Unknown frozen two-CE comparison')
    rows = [line.split() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith('*')]
    if (rows[0] != ['.subckt','pa_ch_00','RF_IN','RF_OUT','VCC','VBIAS','GND','SUBSTRATE']
            or rows[-1] != ['.ends','pa_ch_00']):
        raise ValueError('Reviewed PA subcircuit boundary required')
    body = rows[1:-1]
    expected = {'Xnpn13G3': (4,'npn13G2'), 'XCQ': (2,'cap_cmim'),
                'XR1': (3,'rhigh'), 'XC13': (2,'cap_cmim')}
    if case != 'baseline':
        expected['XR_FB'] = (3,'rhigh')
    if case == 'feedback_1k':
        expected['XC_FB'] = (2,'cap_cmim')
    roster = set(expected) | set(FIXTURES)
    if len(body) != len(roster) or {r[0] for r in body} != roster:
        raise ValueError('Exact reviewed leaf roster required')
    by_id = {r[0]:r for r in body}
    connections={'Xnpn13G3':['COLLECTOR','BASE','EMITTER','SUBSTRATE'],
        'XCQ':['RF_IN','MATCH'],'XR1':['MATCH','BASE','SUBSTRATE'],
        'XC13':['MATCH','BASE'],'XC_FB':['COLLECTOR','FB_MID'],
        'XR_FB':['FB_MID','BASE','SUBSTRATE'],
        'RRLQ':['MATCH','LIN'],'LLQ':['LIN','VBIAS'],'LL8':['VCC','COLLECTOR'],
        'CC12':['COLLECTOR','RF_OUT'],'RRE':['EMITTER','RETURN'],
        'LLE':['RETURN','GND'],'RRSUB':['SUBSTRATE','GND']}
    for name,row in by_id.items():
        if row[1:len(connections[name])+1]!=connections[name]:
            raise ValueError('Source terminal correspondence changed')
    for name,(count,model) in expected.items():
        row = by_id[name]
        if len(row) <= count+2 or row[count+1] != model:
            raise ValueError('Reviewed primitive model and parameters required')
        if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*=[+\-0-9.eE]+',p) for p in row[count+2:]):
            raise ValueError('Only frozen numeric process parameters supported')
        parameters={p.split('=')[0]:float(p.split('=')[1]) for p in row[count+2:]}
        keys={'npn13G2':{'Nx'},'cap_cmim':{'w','l'},'rhigh':{'w','l','b','ps'}}[model]
        if (set(parameters)!=keys or len(parameters)!=len(row[count+2:])
            or any(not math.isfinite(v) or v<0 or (v==0 and k!='b') for k,v in parameters.items())
            or (model=='npn13G2' and parameters['Nx']!=10)):
            raise ValueError('Frozen finite actual process parameter inventory required')
    for name in FIXTURES:
        row=by_id[name]
        if len(row)!=4 or not math.isfinite(float(row[3])) or float(row[3])<=0:
            raise ValueError('Positive finite reviewed fixture value required')
    leaves=[]
    for stage in (1,2):
        def node(value):
            return {'RF_IN':'RF_IN' if stage==1 else 'S2_MATCH',
                    'RF_OUT':'RF_OUT', 'GND':'0'}.get(value, f'S{stage}_{value}')
        for row in body:
            if (stage==1 and row[0]=='CC12') or (stage==2 and row[0]=='XCQ'):
                continue
            count=expected[row[0]][0] if row[0] in expected else 2
            terminals=[node(n) for n in row[1:count+1]]
            identity=row[0][0]+f'S{stage}_'+row[0][1:]
            leaves.append({'id':identity,'stage':stage,'source_leaf_id':row[0],
                'terminals':terminals,'source_tail':row[count+1:],
                'ownership':'actual_compact_model' if row[0] in expected else 'unextracted_circuit_fixture',
                'card':' '.join([identity,*terminals,*row[count+1:]])})
    cap=by_id['XC13']
    leaves.append({'id':'XC_INT','stage':None,'source_leaf_id':'XC13',
        'terminals':['S1_COLLECTOR','S2_MATCH'],'source_tail':cap[3:],
        'ownership':'actual_compact_model',
        'card':' '.join(['XC_INT','S1_COLLECTOR','S2_MATCH',*cap[3:]])})
    return {'version':VERSION,'case':case,'leaves':leaves,
        'interstage':'One actual C_INT (C13 recipe) from stage1 collector to stage2 MATCH bias/matching node',
        'omitted_source_occurrences':[
            {'stage':1,'source_leaf_id':'CC12','reason':'Replaced ideal output block by actual C_INT'},
            {'stage':2,'source_leaf_id':'XCQ','reason':'C_INT provides the interstage DC block; avoid a floating capacitor-only island'}],
        'topology_change_reason':'v1 native OP failed at capacitor-only INTERSTAGE; v2 removes redundant series block, no invented bleeder/gmin',
        'physical_placement':'unplaced_new_topology','parent_transform':None,
        'source_geometry_reused_as_two_stage':False,'adopted':False,'physical_qualified':False}


def deck(graph):
    lines=['Two explicit CE stages; schematic development only','.temp 25',
           '.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200']
    lines += [f'.lib source_diagnostic/models/{name} {section}' for name,section in cc.MODEL_SECTIONS.items()]
    lines += [leaf['card'] for leaf in graph['leaves']]
    for stage in (1,2):
        lines += [f'VCC_{stage} S{stage}_VCC 0 DC 1.4', f'VBIAS_{stage} S{stage}_VBIAS 0 DC 1.1']
    lines += ['VP0 SOURCE_IN 0 DC 0 AC 1','RP0 SOURCE_IN RF_IN 50',
              'VP1 SOURCE_OUT 0 DC 0 AC 0','RP1 SOURCE_OUT RF_OUT 50',
              '.control','pre_osdi source_diagnostic/models/r3_cmc.osdi',
              'set filetype=ascii','set numdgt=17','op','write op.raw all',
              'ac lin 1 60000000000 60000000000','write ac_0.raw all',
              'alter @vp0[acmag] = 0','alter @vp1[acmag] = 1',
              'ac lin 1 60000000000 60000000000','write ac_1.raw all',
              'quit','.endc','.end','']
    return '\n'.join(lines)


def _expected(root, source, case):
    variant=(source.get('development_recipe') or {}).get('variant')
    if variant != {'baseline':None,'feedback_1k':feedback.FEEDBACK_1K,
                   'capacitor_omitted_1k':feedback.OPEN_1K}.get(case,'INVALID'):
        raise ValueError('Two-stage case and actual source recipe disagree')
    graph=topology((root/'source_diagnostic/source/pa_ch_00.sp').read_text(encoding='utf-8'),case)
    return {'schema':SCHEMA,'version':VERSION,'case':case,'topology':graph,
        'source_binding':deepcopy(source['source_binding']),
        'source_geometry_artifact_id':source['geometry_artifact_id'],
        'frozen_requirement':deepcopy(source['frozen_requirement']),
        'frequency_hz':60e9,'temperature_c':25.,'reference_ohm':[50.,50.],
        'port_order':PORTS,'matrix_axes':['frequency','outgoing_port','incident_port'],
        'wave_definition':'rms_real_reference_power','phasor':'exp_positive_jwt',
        'gain_definition':'matched50ohm transducer gain=20log10(abs(S21)); not a canonical band verdict',
        'command':[source['command'][0],'-n','-b','-o','native.log','circuit.cir'],
        'cwd':str(root),'outputs':list(cc.OUTPUTS),
        'physical_qualified':False,'rf_requirement_evaluated':False,'adopted':False}


def prepare(capsule_root,destination,*,case,model_root=cc.MODEL_ROOT,executable=None):
    if case not in CASES:raise ValueError('Unknown two-stage case')
    root=Path(destination).resolve()
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True)
    source=cc.prepare(capsule_root,root/'source_diagnostic',model_root=model_root,executable=executable)
    request=_expected(root,source,case)
    (root/'circuit.cir').write_text(deck(request['topology']),encoding='utf-8',newline='\n')
    yaml_io.write_yaml(root/'request.yaml',request)
    validate_prepared(root)
    return request


def validate_prepared(run_dir):
    root=Path(run_dir).resolve(strict=True)
    source=cc.validate_prepared(root/'source_diagnostic')
    request=yaml_io.read_yaml(root/'request.yaml')
    expected=_expected(root,source,request.get('case'))
    if not same(request,expected) or (root/'circuit.cir').read_text(encoding='utf-8')!=deck(expected['topology']):
        raise ValueError('Two-stage source/deck/request identity changed')
    return request


def _receipt(root, request):
    receipt=yaml_io.read_yaml(root/'execution.yaml')
    tree=receipt.get('process_tree',{})
    charge=receipt.get('ledger_receipt',{})
    resources=charge.get('resources',{})
    policy=receipt.get('execution_policy',{})
    deadline=policy.get('deadline',{})
    policy_ok=(deadline=={'mode':'unbounded'} and policy.get('timeout_seconds','missing') is None)
    if deadline.get('mode')=='finite':
        seconds=deadline.get('seconds')
        policy_ok=(set(deadline)=={'mode','seconds'} and type(seconds) in (int,float)
            and math.isfinite(seconds) and seconds>0 and type(policy.get('timeout_seconds')) in (int,float)
            and policy['timeout_seconds']==seconds)
    if (receipt.get('schema')!='metahz.rfic-engineering-worker/1'
        or receipt.get('status')!='PROCESS_COMPLETED' or receipt.get('family')!='channel_rf'
        or receipt.get('authority_ref')!='received_campaign_authority'
        or receipt.get('cwd')!=str(root) or not same(receipt.get('command'),request['command'])
        or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','root_exit_code','terminated_by_limit'))
        or type(tree.get('total_processes')) is not int or tree['total_processes']<1
        or receipt.get('memory',{}).get('scope')!='windows_job_committed_memory_including_descendants'
        or charge.get('status')!='process_completed' or not charge.get('id')
        or charge.get('worker_completion_status')!='stopped'
        or charge.get('family')!=receipt.get('family') or charge.get('case')!=receipt.get('case')
        or not same(charge.get('execution_policy'),policy) or not policy_ok or not policy.get('policy_id')
        or resources.get('authority_ref')!=receipt['authority_ref']
        or not isinstance(resources.get('scope_authority_ref'),str) or not resources['scope_authority_ref']
        or resources.get('job_dir')!=str(root) or not same(resources.get('command'),request['command'])
        or resources.get('operation')!='component_dc_ac' or resources.get('subject')!='rfic_component'):
        raise ValueError('Exact completed diagnostic reservation and observed stopped owned tree required')
    return receipt


def _analysis_raw(path, *, operating_point=False):
    """Check the native plot identity before using the existing finite parser.

    A finite AC plot is not an operating point, and a repeated vector must not
    silently replace an earlier declaration in parse_raw's returned mapping.
    """
    lines=Path(path).read_text(encoding='ascii').splitlines()
    if lines.count('Variables:')!=1 or lines.count('Values:')!=1:
        raise ValueError('Native numerical failure: unique raw sections required')
    vi,xi=lines.index('Variables:'),lines.index('Values:');header={}
    for line in lines[:vi]:
        if ':' not in line:raise ValueError('Native numerical failure: malformed raw header')
        key,value=line.split(':',1);key=key.strip();value=value.strip()
        if key in header:raise ValueError('Native numerical failure: repeated raw header')
        header[key]=value
    plot='Operating Point' if operating_point else 'AC Analysis'
    flags='real' if operating_point else 'complex'
    if (header.get('Plotname')!=plot or header.get('Flags')!=flags
            or header.get('No. Points')!='1'):
        raise ValueError('Native numerical failure: exact single-point analysis type required')
    count=header.get('No. Variables','')
    if not re.fullmatch(r'[1-9][0-9]*',count) or xi!=vi+int(count)+1:
        raise ValueError('Native numerical failure: complete variable roster required')
    names=[]
    for i,line in enumerate(lines[vi+1:xi]):
        fields=line.split()
        if len(fields)!=3 or fields[0]!=str(i):
            raise ValueError('Native numerical failure: sequential variable declaration required')
        name=fields[1].lower();unit=fields[2]
        expected=('frequency' if name=='frequency' else 'voltage' if name.startswith('v(')
                  else 'current' if name.startswith('i(') else None)
        if expected is None or unit!=expected:
            raise ValueError('Native numerical failure: unsupported raw vector or unit')
        names.append(name)
    if len(set(names))!=len(names):
        raise ValueError('Native numerical failure: duplicate vector identity')
    rows=[line.split() for line in lines[xi+1:] if line.strip()]
    if len(rows)!=int(count) or len(rows[0])!=2 or rows[0][0]!='0':
        raise ValueError('Native numerical failure: exactly one indexed native row required')
    rows[0]=rows[0][1:]
    for row in rows:
        if len(row)!=1 or len(row[0].split(','))!=(1 if operating_point else 2):
            raise ValueError('Native numerical failure: real/complex raw value encoding mismatch')
    return parse_raw(path)


def parse(run_dir):
    root=Path(run_dir).resolve(strict=True)
    request=validate_prepared(root)
    receipt=_receipt(root,request)
    return _parse_outputs(root,request,receipt)


def _parse_outputs(root,request,receipt,*,frequency_hz=60e9,ac_outputs=('ac_0.raw','ac_1.raw')):
    """Shared strict sample parser; callers first validate their frozen request."""
    # A native process can exit zero and emit AC files after its OP failed.
    # Diagnose that failure before reporting a secondary missing op.raw file.
    log=cc._contained(root,'native.log').read_text(encoding='utf-8',errors='replace')
    if re.search(r'(?im)^\s*(?:fatal|error)\b|timestep too small|no convergence|simulation interrupted|simulation\(s\) aborted|nan\(ind\)|temperature limiting function received nan',log):
        raise ValueError('Native numerical failure')
    # ngspice's OP recovery chain can finish successfully after intermediate
    # singular/gmin/source warnings (manual 47+, section 11.3.5). These are
    # retained diagnostics, never a replacement for an actual finite OP plot.
    warnings=[line for line in log.splitlines() if re.search(r'(?i)\bwarning\s*:|singular matrix|(?:gmin|source) stepping failed',line)]
    if not (root/'op.raw').is_file():
        raise ValueError('Native numerical failure: operating-point output absent')
    for name in ('op.raw',*ac_outputs,'native.log'):cc._contained(root,name)
    op=_analysis_raw(root/'op.raw',operating_point=True);dc={};stages=[]
    for stage in (1,2):
        vals={name:cc._scalar(op,f'v(s{stage}_{name})',real=True)
              for name in ('vcc','vbias','collector','base','emitter','substrate')}
        for name in ('vcc','vbias'):
            vals['i_'+name]=cc._scalar(op,f'i({name}_{stage})',real=True)
        if abs(vals['vcc']-1.4)>1e-10 or abs(vals['vbias']-1.1)>1e-10:
            raise ValueError('Stage external supply differs from frozen case')
        stages.append({'stage':stage,'nodes':vals,'vbe_V':vals['base']-vals['emitter'],
            'vce_V':vals['collector']-vals['emitter'],
            'supplied_power_W':-(1.4*vals['i_vcc']+1.1*vals['i_vbias']),
            'intrinsic_current_stress_qualified':False})
    for node in ('rf_in','rf_out','s2_match'):dc[node]=cc._scalar(op,'v('+node+')',real=True)
    voltage=np.empty((1,2,2),complex);current=np.empty_like(voltage)
    for source in range(2):
        raw=_analysis_raw(root/ac_outputs[source])
        if cc._scalar(raw,'frequency',real=True)!=frequency_hz:raise ValueError('Frozen frequency changed')
        for port,node in enumerate(('rf_in','rf_out')):
            v=cc._scalar(raw,f'v({node})');i=-cc._scalar(raw,f'i(vp{port})')
            drive=cc._scalar(raw,'v(source_in)' if port==0 else 'v(source_out)')
            expected=complex(int(port==source))
            if abs(drive-expected)>1e-10 or abs(expected-v-50*i)>1e-8:
                raise ValueError('Independent excitation/current sign/reference resistance mismatch')
            voltage[0,port,source]=v;current[0,port,source]=i
    network=measured_network(voltage,current,50.)
    s=network['S'];encode=lambda a:np.stack((a.real,a.imag),axis=-1).tolist()
    if not np.all(np.isfinite(s)) or any(not math.isfinite(x['supplied_power_W']) for x in stages):
        raise ValueError('Nonfinite derived network or stage power')
    gain=abs(s[0,1,0]);delta=s[0,0,0]*s[0,1,1]-s[0,0,1]*s[0,1,0]
    mu=[]
    for a,b in ((0,1),(1,0)):
        den=abs(s[0,b,b]-delta*np.conj(s[0,a,a]))+abs(s[0,a,b]*s[0,b,a])
        mu.append(float((1-abs(s[0,a,a])**2)/den) if den>0 else None)
    stable=stability(s)
    if (not math.isfinite(abs(delta)) or any(v is not None and not math.isfinite(v) for v in mu)
            or any(v is not None and not math.isfinite(v) for v in stable['k_factor'])):
        raise ValueError('Nonfinite derived stability arithmetic')
    return {**deepcopy(request),'execution_receipt':receipt,'stage_dc':stages,'boundary_dc_V':dc,
        'numerical_completion':'finite_op_and_two_independent_ac_cases',
        'native_numerical_diagnostics':{'warnings':warnings,
            'policy':'Intermediate recovery warnings retained; terminal failure rejected; actual typed finite OP and both AC plots required',
            'source':'ngspice manual47+ section11.3.5; https://ngspice.sourceforge.io/docs/ngspice-manual.pdf'},
        'S_ri':encode(s),
        'voltage_ri':encode(voltage),'current_into_dut_ri':encode(current),
        'incident_condition':network['condition'].tolist(),
        'power_identity_absolute_error_W':network['power_identity_absolute_error_W'],
        'matched_transducer_gain_db':20*math.log10(gain) if gain>0 else None,
        'frequency_local_linear_stability':{**stable,'mu':mu[0],'mu_prime':mu[1]},
        'model_validity':'unqualified; exact local source model closure is not a validity domain',
        'limitations':['Unplaced new two-stage topology; source geometry remains one stage',
            'Canonical reservation unchanged; fit/routing/body access not established',
            '60GHz only; canonical59/59.5/60/60.5/61GHz cases and continuous band unmet',
            'Canonical gain source/load definition unresolved; no frozen requirement verdict',
            'Phase, antenna load, thermal and nonlinear behavior absent',
            'LQ/RLQ/choke/output/emitter/substrate fixtures unextracted; compact C/R loss counted once',
            'Recorded local execution provenance does not authenticate arbitrary imported files']}
