"""Bounded recorded active-circuit diagnostics, never RF requirement evidence.

No solver imports, raw paths, commands or receipt authority are consumed here.
Reopening checks file consistency; only the authoring adapter reads native data.
"""
from copy import deepcopy
import math
import re
from .records import RfDesignError, closed, identifier, same
from .process_geometry import source_input

SCHEMA='metahz.rfdesign-circuit-diagnostic/1'
REPORT_SCHEMA='metahz.rfic-two-ce-band-diagnostic/1'
CASES=('baseline','feedback_1k','capacitor_omitted_1k')
FREQUENCIES=[59e9,59.5e9,60e9,60.5e9,61e9]
VERIFICATION=dict(mode='portable_file_consistency_only',raw_artifacts_included=False,
                  execution_authenticated=False,solver_executed=False)
# Reviewed v2 circuit contract; declarations are not a model validity assertion.
CONNECTIONS={'Xnpn13G3':['COLLECTOR','BASE','EMITTER','SUBSTRATE'],'XCQ':['RF_IN','MATCH'],
    'XR1':['MATCH','BASE','SUBSTRATE'],'XC13':['MATCH','BASE'],'XC_FB':['COLLECTOR','FB_MID'],
    'XR_FB':['FB_MID','BASE','SUBSTRATE'],'RRLQ':['MATCH','LIN'],'LLQ':['LIN','VBIAS'],
    'LL8':['VCC','COLLECTOR'],'CC12':['COLLECTOR','RF_OUT'],'RRE':['EMITTER','RETURN'],
    'LLE':['RETURN','GND'],'RRSUB':['SUBSTRATE','GND']}
MODELS={'Xnpn13G3':'npn13G2','XCQ':'cap_cmim','XR1':'rhigh','XC13':'cap_cmim','XR_FB':'rhigh','XC_FB':'cap_cmim'}
PARAMETERS={'npn13G2':{'Nx'},'cap_cmim':{'w','l'},'rhigh':{'w','l','b','ps'}}
OMISSIONS=[{'stage':1,'source_leaf_id':'CC12','reason':'Replaced ideal output block by actual C_INT'},
    {'stage':2,'source_leaf_id':'XCQ','reason':'C_INT provides the interstage DC block; avoid a floating capacitor-only island'}]
INTERSTAGE='One actual C_INT (C13 recipe) from stage1 collector to stage2 MATCH bias/matching node'
TOPOLOGY_REASON='v1 native OP failed at capacitor-only INTERSTAGE; v2 removes redundant series block, no invented bleeder/gmin'
REPORT_KEYS=('schema','version','case','topology','source_binding','source_geometry_artifact_id',
    'frozen_requirement','temperature_c','reference_ohm','port_order','matrix_axes','wave_definition',
    'phasor','gain_definition','command','cwd','outputs','physical_qualified','rf_requirement_evaluated',
    'adopted','frequencies_hz','operating_point_scope','coverage','continuous_band_verified',
    'execution_receipt','stage_dc','boundary_dc_V','numerical_completion','native_numerical_diagnostics',
    'samples','sampled_minimum_matched_transducer_gain_db','model_validity','limitations')

def require(ok,message):
    if not ok:raise RfDesignError('CIRCUIT_DIAGNOSTIC_INVALID',message,'circuit_diagnostics')

def finite(v):return type(v) in (int,float) and math.isfinite(v)
def text(v):return isinstance(v,str) and 0<len(v)<=16384
def close(a,b):return finite(a) and finite(b) and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10)
def bounded(value,depth=0,counter=None):
    counter=[0] if counter is None else counter;counter[0]+=1
    require(depth<=32 and counter[0]<=50000,'Diagnostic depth/node limit')
    if isinstance(value,dict):
        require(all(text(k) for k in value),'Invalid record key')
        require(all(v is False for k,v in value.items() if k in ('physical_qualified','rf_qualified','scientific_qualified',
            'fabrication_ready','adopted','rf_requirement_evaluated','continuous_band_verified',
            'intrinsic_current_stress_qualified','source_geometry_reused_as_two_stage')),'Nested qualification promotion')
        for v in value.values():bounded(v,depth+1,counter)
    elif isinstance(value,list):
        for v in value:bounded(v,depth+1,counter)
    else:require(value is None or type(value) is bool or finite(value) or text(value),'Nonfinite or malformed diagnostic value')

def matrix(value):
    require(isinstance(value,list) and len(value)==2,'Two-port matrix required')
    for row in value:
        require(isinstance(row,list) and len(row)==2,'Two-port matrix required')
        for z in row:require(isinstance(z,list) and len(z)==2 and all(finite(x) for x in z),'Finite complex pair required')
    return [[complex(*z) for z in row] for row in value]

def validate_topology(top):
    case=top['case'];names=set(CONNECTIONS)-{'XR_FB','XC_FB'}
    if case!='baseline':names.add('XR_FB')
    if case=='feedback_1k':names.add('XC_FB')
    expected={}
    for stage in (1,2):
        def node(n):return {'RF_IN':'RF_IN' if stage==1 else 'S2_MATCH','RF_OUT':'RF_OUT','GND':'0'}.get(n,f'S{stage}_{n}')
        for name in names:
            if (stage,name) in ((1,'CC12'),(2,'XCQ')):continue
            expected[name[0]+f'S{stage}_'+name[1:]]=(stage,name,[node(n) for n in CONNECTIONS[name]])
    expected['XC_INT']=(None,'XC13',['S1_COLLECTOR','S2_MATCH'])
    require(len(top['leaves'])==len(expected) and {l['id'] for l in top['leaves']}==set(expected)
        and same(top['omitted_source_occurrences'],OMISSIONS) and top['interstage']==INTERSTAGE
        and top['topology_change_reason']==TOPOLOGY_REASON,'Exact reviewed v2 leaf/omission/interstage roster required')
    tails={}
    for leaf in top['leaves']:
        stage,name,terminals=expected[leaf['id']];model=MODELS.get(name);tail=leaf['source_tail']
        require(same([leaf['stage'],leaf['source_leaf_id'],leaf['terminals']],[stage,name,terminals])
            and leaf['ownership']==('actual_compact_model' if model else 'unextracted_circuit_fixture'),'Exact source topology relation differs')
        if model:
            require(tail[0]==model and all(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*=[+\-0-9.eE]+',p) for p in tail[1:]),'Model/tail syntax')
            params={p.split('=')[0]:float(p.split('=')[1]) for p in tail[1:]}
            require(set(params)==PARAMETERS[model] and len(params)==len(tail)-1
                and all(math.isfinite(v) and (v>0 or k=='b' and v==0) for k,v in params.items())
                and (model!='npn13G2' or params['Nx']==10),'Exact finite process parameters required')
        else:require(len(tail)==1 and math.isfinite(float(tail[0])) and float(tail[0])>0,'Positive finite fixture value')
        require(name not in tails or same(tails[name],tail),'Shared stage/source leaf values differ')
        tails[name]=tail
    return tails

def validate_receipt(report):
    r=report['execution_receipt'];command=report['command']
    require(isinstance(command,list) and len(command)==6 and all(text(x) for x in command)
        and command[1:]==['-n','-b','-o','native.log','circuit.cir'] and text(report['cwd']),'Exact diagnostic command reference')
    require(isinstance(r,dict) and r.get('schema')=='metahz.rfic-engineering-worker/1' and r.get('family')=='channel_rf'
        and text(r.get('case')) and (r['case']==report['case'] or r['case'].endswith('_'+report['case']))
        and re.split(r'[/\\]',report['cwd'].rstrip('/\\'))[-1]==report['case'] and r.get('status')=='PROCESS_COMPLETED' and type(r.get('exit_code')) is int and r['exit_code']==0
        and r.get('physical_qualified') is False and same(r.get('command'),command) and r.get('cwd')==report['cwd']
        and type(r.get('pid')) is int and r['pid']>0,'Retained completion receipt differs')
    tree=r.get('process_tree');closed(tree,'process_tree',('scope','active_processes','total_processes','terminated_by_limit','root_exit_code'))
    require(tree['scope']=='windows_job_including_descendants'
        and all(type(tree[k]) is int and tree[k]==0 for k in ('active_processes','root_exit_code','terminated_by_limit'))
        and type(tree['total_processes']) is int and tree['total_processes']>=1,'Typed stopped process tree required')
    ledger=r.get('ledger_receipt');stop=r.get('stop_observation')
    require(isinstance(ledger,dict) and ledger.get('schema')=='metahz.ado-native-execution/1'
        and ledger.get('status')=='process_completed' and ledger.get('worker_completion_status')=='stopped'
        and ledger.get('family')==r['family'] and ledger.get('case')==r['case'] and text(ledger.get('campaign_id'))
        and ledger.get('engine')==command[0],'Retained ledger execution identity differs')
    identifier(ledger.get('id'),'execution_id')
    resources=ledger.get('resources')
    require(isinstance(resources,dict) and resources.get('job_dir')==report['cwd'] and same(resources.get('command'),command)
        and resources.get('operation')=='component_dc_ac' and resources.get('subject')=='rfic_component','Ledger command/job source differs')
    require(isinstance(stop,dict) and stop.get('schema')=='metahz.rfic-owned-process-stop/1'
        and stop.get('execution_id')==ledger['id'] and stop.get('campaign_id')==ledger['campaign_id']
        and stop.get('family')==r['family'] and stop.get('case')==r['case'] and stop.get('job_dir')==report['cwd']
        and same(stop.get('command'),command) and type(stop.get('root_pid')) is int and stop['root_pid']==r['pid']
        and type(stop.get('root_exit_code')) is int and stop['root_exit_code']==0 and same(stop.get('process_tree'),tree)
        and stop.get('physical_qualified') is False,'Owned-stop and ledger identity differ')

def validate_waves(row,s):
    v=matrix(row['voltage_ri']);i=matrix(row['current_into_dut_ri']);scale=2*math.sqrt(50.)
    a=[[(v[p][q]+50*i[p][q])/scale for q in range(2)] for p in range(2)]
    b=[[(v[p][q]-50*i[p][q])/scale for q in range(2)] for p in range(2)]
    for p in range(2):
        for q in range(2):
            require(abs(v[p][q]+50*i[p][q]-int(p==q))<=1e-8,'Unit Thevenin independent basis/current sign differs')
            want=sum(s[p][k]*a[k][q] for k in range(2))
            require(abs(b[p][q]-want)<=1e-10*max(1.,abs(b[p][q]),abs(want)),'V/I waves contradict S matrix')
    # Singular values of the 2x2 Hermitian A* A; hypot avoids cancellation
    # around this near-identity incident basis. Not an RF solve.
    h0=sum(abs(a[p][0])**2 for p in range(2));h1=sum(abs(a[p][1])**2 for p in range(2))
    h01=sum(a[p][0].conjugate()*a[p][1] for p in range(2));gap=math.hypot(h0-h1,2*abs(h01))
    low=(h0+h1-gap)/2;high=(h0+h1+gap)/2
    require(low>0 and math.isfinite(high),'Degenerate incident basis')
    condition=math.sqrt(high/low)
    require(condition<=1e12 and close(row['incident_condition'],condition),'Incident condition differs from V/I basis')
    error=max(abs(sum(abs(a[p][q])**2-abs(b[p][q])**2-(v[p][q]*i[p][q].conjugate()).real for p in range(2))) for q in range(2))
    # Floating roundoff differs between scalar complex and vectorized kernels;
    # a scale-bound ulp envelope is a numerical check, never model accuracy.
    magnitude=max(1.,*(abs(v[p][q]*i[p][q].conjugate()) for p in range(2) for q in range(2)))
    tolerance=64*math.ulp(1.)*magnitude
    require(abs(row['power_identity_absolute_error_W']-error)<=tolerance,'Recorded power residual contradicts V/I waves')

def validate_report(report,*,binding,requirement):
    closed(report,'circuit_report',REPORT_KEYS);bounded(report)
    require(report['schema']==REPORT_SCHEMA and report['version']=='source-derived-two-ce-five-samples-20261004-v1'
        and report['case'] in CASES,'Unsupported recorded circuit diagnostic')
    require(same(report['source_binding'],{k:v for k,v in binding.items() if k!='component_id'})
        and same(report['frozen_requirement'],requirement),'Historical source/requirement differs')
    identifier(report['source_geometry_artifact_id'],'source_geometry_artifact_id')
    require(all(report[k] is False for k in ('physical_qualified','rf_requirement_evaluated','adopted','continuous_band_verified')),
            'Diagnostic cannot become qualified, adopted or a band verdict')
    require(report['temperature_c']==25 and same(report['reference_ohm'],[50.,50.])
        and same(report['port_order'],['RF_IN','RF_OUT']) and same(report['matrix_axes'],['frequency','outgoing_port','incident_port'])
        and report['wave_definition']=='rms_real_reference_power' and report['phasor']=='exp_positive_jwt'
        and report['gain_definition']=='matched50ohm transducer gain=20log10(abs(S21)); not a canonical band verdict'
        and same(report['frequencies_hz'],FREQUENCIES),'Frozen diagnostic convention differs')
    require(report['coverage']=='five_discrete_samples_not_continuous_band'
        and report['operating_point_scope']=='one_shared_frozen_DC_bias_for_all_AC_samples'
        and report['numerical_completion']=='finite_shared_op_and_ten_independent_single_frequency_ac_plots'
        and report['model_validity']=='unqualified; exact local source model closure is not a validity domain','Diagnostic scope differs')
    top=report['topology']
    closed(top,'topology',('version','case','leaves','interstage','omitted_source_occurrences','topology_change_reason',
        'physical_placement','parent_transform','source_geometry_reused_as_two_stage','adopted','physical_qualified'))
    require(top['version']=='source-derived-two-ce-20261004-v2' and top['case']==report['case']
        and top['physical_placement']=='unplaced_new_topology' and top['parent_transform'] is None
        and all(top[k] is False for k in ('source_geometry_reused_as_two_stage','adopted','physical_qualified')),'Unplaced topology required')
    leaves=top['leaves'];require(isinstance(leaves,list) and 1<=len(leaves)<=128,'Bounded explicit circuit required')
    ids=set()
    for leaf in leaves:
        closed(leaf,'leaf',('id','stage','source_leaf_id','terminals','source_tail','ownership','card'))
        require(text(leaf['id']) and leaf['id'] not in ids and (leaf['stage'] is None or type(leaf['stage']) is int and leaf['stage'] in (1,2)),'Circuit leaf identity')
        ids.add(leaf['id'])
        require(text(leaf['source_leaf_id']) and isinstance(leaf['terminals'],list) and 2<=len(leaf['terminals'])<=4
            and isinstance(leaf['source_tail'],list) and 1<=len(leaf['source_tail'])<=32
            and all(text(x) for x in leaf['terminals']+leaf['source_tail'])
            and leaf['ownership'] in ('actual_compact_model','unextracted_circuit_fixture')
            and leaf['card']==' '.join([leaf['id'],*leaf['terminals'],*leaf['source_tail']]),'Circuit card/source ownership differs')
    validate_topology(top)
    validate_receipt(report)
    validate_measurements(report)


def validate_measurements(report,*,loading=False):
    """Shared finite numerical record checks; never solver authentication."""
    dc=report['stage_dc'];require(isinstance(dc,list) and len(dc)==2,'Two shared DC stage records required')
    for stage,row in enumerate(dc,1):
        closed(row,'stage_dc',('stage','nodes','vbe_V','vce_V','supplied_power_W','intrinsic_current_stress_qualified'))
        closed(row['nodes'],'dc_nodes',('vcc','vbias','collector','base','emitter','substrate','i_vcc','i_vbias'))
        n=row['nodes'];require(type(row['stage']) is int and row['stage']==stage and row['intrinsic_current_stress_qualified'] is False
            and all(finite(v) for v in n.values()) and close(n['vcc'],1.4) and close(n['vbias'],1.1)
            and close(row['vbe_V'],n['base']-n['emitter']) and close(row['vce_V'],n['collector']-n['emitter'])
            and close(row['supplied_power_W'],-(1.4*n['i_vcc']+1.1*n['i_vbias'])),'DC record contradiction')
    samples=report['samples'];require(isinstance(samples,list) and len(samples)==5,'Five discrete samples required')
    for f,row in zip(FREQUENCIES,samples):
        closed(row,'sample',('frequency_hz','S_ri','voltage_ri','current_into_dut_ri','incident_condition',
            'power_identity_absolute_error_W','matched_transducer_gain_db','frequency_local_linear_stability'),('output_loading',) if loading else ())
        require(row['frequency_hz']==f and finite(row['incident_condition']) and row['incident_condition']>0
            and finite(row['power_identity_absolute_error_W']) and row['power_identity_absolute_error_W']>=0,'Sample conditions')
        s=matrix(row['S_ri']);validate_waves(row,s)
        gain=abs(s[1][0]);require(gain>0 and close(row['matched_transducer_gain_db'],20*math.log10(gain)),'Sample gain contradicts S21')
        st=row['frequency_local_linear_stability'];closed(st,'stability',('k_factor','delta_magnitude','unconditionally_stable','mu','mu_prime','stability_scope'))
        require(all(finite(st[k]) for k in ('k_factor','delta_magnitude','mu','mu_prime'))
            and st['delta_magnitude']>=0 and type(st['unconditionally_stable']) is bool
            and st['unconditionally_stable']==(st['k_factor']>1 and st['delta_magnitude']<1)
            and text(st['stability_scope']),'Stability observation contradiction')
        delta=s[0][0]*s[1][1]-s[0][1]*s[1][0];cross=abs(s[0][1]*s[1][0])
        require(cross>0,'Degenerate stability sample unsupported by this report contract')
        require(close(st['delta_magnitude'],abs(delta)) and close(st['k_factor'],
            (1-abs(s[0][0])**2-abs(s[1][1])**2+abs(delta)**2)/(2*cross)),'Stability metrics contradict S matrix')
        for a,b,key in ((0,1,'mu'),(1,0,'mu_prime')):
            denominator=abs(s[b][b]-delta*s[a][a].conjugate())+cross
            require(denominator>0 and close(st[key],(1-abs(s[a][a])**2)/denominator),'Mu contradicts S matrix')
        if loading:validate_cmim_loading(row)
    require(close(report['sampled_minimum_matched_transducer_gain_db'],min(s['matched_transducer_gain_db'] for s in samples)),
            'Sampled minimum differs')
    require(isinstance(report['limitations'],list) and 1<=len(report['limitations'])<=32 and all(text(x) for x in report['limitations']), 'Limits required')

def validate_entries(value,*,project):
    require(isinstance(value,dict) and len(value)<=1,'At most one circuit comparison attachment')
    from .delivery import source_at_revision
    for key,entry in value.items():
        closed(entry,'circuit_diagnostic',('schema','id','source_binding','source_input','reports','verification','physical_qualified','rf_qualified','adopted'),('physical_development','cmim_candidates'))
        identifier(key,'circuit_diagnostic.id')
        require(entry['schema']==SCHEMA and entry['id']==key and same(entry['verification'],VERIFICATION)
            and all(entry[k] is False for k in ('physical_qualified','rf_qualified','adopted')),'Attachment scope or identity')
        b=entry['source_binding'];closed(b,'source_binding',('project_id','design_id','design_revision_id','architecture','component_id'))
        source=source_at_revision(project,b['design_revision_id'])
        require(same(b,dict(project_id=source['project_id'],design_id=source['design_id'],design_revision_id=source['revision']['design_revision_id'],
                           architecture=source['architecture'],component_id='pa_ch_00')) and same(entry['source_input'],source_input(source)), 'Exact historical source required')
        require(any(i['id']=='pa_ch_00' for i in source['design']['instances']),'Canonical amplifier missing')
        requirement=next(r for r in source['system_spec']['requirements'] if r['id']=='req_amplifier_gain')
        reports=entry['reports'];require(isinstance(reports,list) and [r.get('case') for r in reports if isinstance(r,dict)]==list(CASES) and len(reports)==3,'Exact baseline, feedback and omission comparison required')
        for report in reports:validate_report(report,binding=b,requirement=requirement)
        require(all(len({r[key] for r in reports})==3 for key in ('cwd','source_geometry_artifact_id'))
            and len({r['execution_receipt']['ledger_receipt']['id'] for r in reports})==3,'Independent retained executions and artifacts required')
        if 'physical_development' in entry:validate_development(entry['physical_development'],reports[0])
        if 'cmim_candidates' in entry:validate_cmim_candidates(entry['cmim_candidates'],entry)
        shared={}
        for report in reports:
            for name,tail in validate_topology(report['topology']).items():
                require(name not in shared or same(shared[name],tail),'Comparison shared source leaf values differ')
                shared[name]=tail
    return deepcopy(value)

def current(entry,project):
    requirement=next((r for r in project['system_spec']['requirements'] if r['id']=='req_amplifier_gain'),None)
    return (all(entry['source_binding'][k]==project[k] for k in ('project_id','design_id','architecture'))
        and same(entry['source_input'],source_input(project)) and all(same(r['frozen_requirement'],requirement) for r in entry['reports']))


CMIM_SOURCE_SCHEMA='metahz.rfic-two-ce-cmim-matching-diagnostic/1'
CMIM_SOURCE_VERSION='two-ce-process-cmim-input-output-20261005-v1'
CMIM_COMPACT_VERSION='two-ce-process-cmim-compact-output-20261005-v2'
CMIM_COUPLING_POLICY='output-cmim-compact-cap-typ-25c-20261005-v1'
CMIM_CONSTRAINT_SCOPE='Both native independent drives at the five frozen samples only; no continuous-band or gain acceptance'
CMIM_SCOPE='Two standalone actual CMIMs; baseline parent CQ placement not reused for changed dimensions'
CMIM_OWNERSHIP={'compact':'cap_cmim owns intrinsic capacitance and compact series resistance once',
    'external':'plate parasitics, access wiring and external coupling require extraction'}
CMIM_KEYS=('id','source_schema','source_version','source_case','source_request_cwd','case','cwd','command',
    'source_binding','source_geometry_artifact_id','frozen_requirement','temperature_c','reference_ohm','port_order','matrix_axes',
    'wave_definition','phasor','gain_definition','frequencies_hz','execution_receipt','stage_dc','boundary_dc_V','samples',
    'sampled_minimum_matched_transducer_gain_db','native_numerical_diagnostics','model_validity','limitations',
    'matched_gain_requirement_db','physical_qualified','rf_qualified','adopted','continuous_band_verified',
    'source_leaves','cmims','geometry_scope','verification')
LOADING_KEYS=('collector_voltage_ri','external_port_voltage_ri','series_current_outward_ri','intrinsic_cap_voltage_ri',
    'series_impedance_ohm_ri','intrinsic_capacitance_from_native_f','compact_series_loss_W','collector_branch_power_W',
    'external_branch_power_W','voltage_identity_absolute_error_V')


def validate_cmim_loading(sample):
    rows=sample.get('output_loading');require(isinstance(rows,list) and len(rows)==2,'Two native loading drives required')
    caps=[]
    for index,row in enumerate(rows):
        closed(row,'cmim_loading',LOADING_KEYS)
        z={}
        for key in LOADING_KEYS[:5]:
            value=row[key];require(isinstance(value,list) and len(value)==2 and all(finite(v) for v in value),'Finite loading phasor')
            z[key]=complex(*value)
        v=z['collector_voltage_ri'];o=z['external_port_voltage_ri'];i=z['series_current_outward_ri'];vc=z['intrinsic_cap_voltage_ri'];series=z['series_impedance_ohm_ri']
        require(abs(i)>1e-15 and series.imag<0,'Observable capacitive output branch')
        require(abs(o-complex(*sample['voltage_ri'][1][index]))<=1e-10 and abs(i+complex(*sample['current_into_dut_ri'][1][index]))<=1e-10,'Loading must use the same independent-drive external plane')
        require(abs(v-o-vc-.055*i)<=1e-8*max(1e-12,abs(v),abs(o+vc),.055*abs(i)),'Loading resistor/phasor identity')
        require(abs(series-(v-o)/i)<=1e-8*max(1.,abs(series)),'Loading series impedance identity')
        require((vc/i).imag<0,'Intrinsic capacitor reactance sign')
        cap=row['intrinsic_capacitance_from_native_f'];expected=-1/(2*math.pi*sample['frequency_hz']*(vc/i).imag)
        require(finite(cap) and cap>0 and math.isclose(cap,expected,rel_tol=1e-8,abs_tol=0.),'Native capacitance/phasor identity')
        require(abs((vc/i).real)<=1e-7*max(1.,abs(vc/i)),'Intrinsic capacitor real part differs')
        for key,wanted in (('compact_series_loss_W',.5*.055*abs(i)**2),('collector_branch_power_W',.5*(v*i.conjugate()).real),('external_branch_power_W',.5*(o*i.conjugate()).real)):
            require(close(row[key],wanted),'Peak-phasor branch power identity')
        require(finite(row['voltage_identity_absolute_error_V']) and row['voltage_identity_absolute_error_V']>=0 and close(row['voltage_identity_absolute_error_V'],abs(v-o-vc-.055*i)),'Loading residual differs')
        caps.append(cap)
    require(math.isclose(*caps,rel_tol=1e-8,abs_tol=0.),'Independent loading drives disagree')


def validate_cmim_geometry(cell):
    closed(cell,'cmim',('id','requested_f','pcell_estimate_f','model_parameters','ownership','geometry'))
    require(all(finite(cell[k]) and cell[k]>0 for k in ('requested_f','pcell_estimate_f')) and same(cell['ownership'],CMIM_OWNERSHIP),'Explicit finite CMIM variable and ownership required')
    params=cell['model_parameters'];closed(params,'cmim_dimensions',('w','l'))
    require(all(finite(v) and v>0 for v in params.values()),'Positive model dimensions')
    g=cell['geometry'];closed(g,'cmim_geometry',('top_cell','dbu_um','layers','labels','terminals'))
    require(g['top_cell']==cell['id'] and g['dbu_um']==.005 and isinstance(g['layers'],list) and 1<=len(g['layers'])<=32,'Standalone CMIM grid/top/masks')
    integer=lambda v:type(v) is int and abs(v)<=2147483647
    def ring(value):
        require(isinstance(value,list) and 3<=len(value)<=4096 and all(isinstance(p,list) and len(p)==2 and all(integer(v) for v in p) for p in value),'Exact integer polygon ring')
    masks={}
    for layer in g['layers']:
        closed(layer,'cmim_layer',('layer','datatype','polygons'));key=(layer['layer'],layer['datatype'])
        require(all(type(v) is int and 0<=v<=65535 for v in key) and key not in masks and isinstance(layer['polygons'],list) and 1<=len(layer['polygons'])<=10000,'Unique complete mask layer')
        for polygon in layer['polygons']:
            closed(polygon,'polygon',('outer_dbu','holes_dbu'));ring(polygon['outer_dbu'])
            require(isinstance(polygon['holes_dbu'],list),'Polygon holes required')
            for hole in polygon['holes_dbu']:ring(hole)
        masks[key]=layer['polygons']
    require({(36,0),(67,0),(126,0),(129,0)}<=set(masks),'Actual MIM, plates and cuts required')
    marker=masks[(36,0)];require(len(marker)==1 and not marker[0]['holes_dbu'],'One solid source MIM sizing mask')
    points=marker[0]['outer_dbu'];xs={p[0] for p in points};ys={p[1] for p in points}
    require(len(points)==4 and len(xs)==len(ys)==2 and min(xs)==min(ys)==0 and len({tuple(p) for p in points})==4,'Source CMIM rectangular recognition mask')
    for key,span in (('w',max(xs)),('l',max(ys))):require(math.isclose(params[key],span*g['dbu_um']*1e-6,rel_tol=1e-12,abs_tol=0.),'Mask/model dimensions differ')
    require(isinstance(g['labels'],list) and len(g['labels'])<=64,'Bounded exact source labels')
    for label in g['labels']:
        closed(label,'label',('layer','datatype','text','position_dbu','count'))
        require(text(label['text']) and all(type(label[k]) is int and 0<=label[k]<=65535 for k in ('layer','datatype'))
            and isinstance(label['position_dbu'],list) and len(label['position_dbu'])==2 and all(integer(v) for v in label['position_dbu'])
            and type(label['count']) is int and label['count']>0,'Exact source text occurrence')
    ports=g['terminals'];require(isinstance(ports,list) and len(ports)==2 and all(isinstance(p,dict) for p in ports) and {p.get('name') for p in ports}=={'PLUS','MINUS'},'Two physical source pins required')
    nets=['RF_IN','S1_MATCH'] if cell['id']=='XS1_CQ' else ['S2_COLLECTOR','RF_OUT']
    for pin in ports:
        closed(pin,'cmim_pin',('name','gds_layer','polygon_um','net'))
        require(pin['gds_layer']==(126 if pin['name']=='PLUS' else 67) and pin['net']==nets[0 if pin['name']=='PLUS' else 1]
            and isinstance(pin['polygon_um'],list) and len(pin['polygon_um'])==4 and all(isinstance(p,list) and len(p)==2 and all(finite(v) for v in p) for p in pin['polygon_um']),'Actual plate pin/model correspondence')


def validate_cmim_candidates(candidates,entry):
    require(isinstance(candidates,list) and 1<=len(candidates)<=8,'Bounded optional CMIM candidate list')
    baseline=entry['reports'][0];ids=set();executions={r['execution_receipt']['ledger_receipt']['id'] for r in entry['reports']};directories={r['cwd'] for r in entry['reports']}
    for c in candidates:
        compact=isinstance(c,dict) and c.get('source_version')==CMIM_COMPACT_VERSION
        closed(c,'cmim_candidate',CMIM_KEYS+(('output_coupling_policy','native_output_loading_constraint') if compact else ()),('physical_development',));bounded({k:v for k,v in c.items() if k!='physical_development'});identifier(c['id'],'cmim_candidate.id')
        require(text(c['cwd']) and text(c['source_request_cwd']),'Explicit prepared and executed paths required')
        require(c['id'] not in ids and c['cwd'] not in directories,'Distinct candidate source/execute identity');ids.add(c['id']);directories.add(c['cwd'])
        require(c['source_schema']==CMIM_SOURCE_SCHEMA and c['source_version'] in (CMIM_SOURCE_VERSION,CMIM_COMPACT_VERSION) and c['source_case']=='cmim_input_output'
            and c['geometry_scope']==CMIM_SCOPE and same(c['verification'],VERIFICATION),'Supported actual two-CMIM source version/scope')
        require(c['source_request_cwd'].replace('\\','/').rstrip('/')==c['cwd'].replace('\\','/').rstrip('/')+'/output_seed','Source seed is not the executed candidate')
        for key in ('source_binding','source_geometry_artifact_id','frozen_requirement','temperature_c','reference_ohm','port_order','matrix_axes','wave_definition','phasor','gain_definition','frequencies_hz','model_validity'):
            require(same(c[key],baseline[key]),'Matching source/convention/requirement differs: '+key)
        require(c['matched_gain_requirement_db']==20 and all(c[k] is False for k in ('physical_qualified','rf_qualified','adopted','continuous_band_verified')),'No candidate requirement/qualification promotion')
        closed(c['boundary_dc_V'],'cmim_boundary_dc',('rf_in','rf_out','s2_match'))
        require(all(finite(v) for v in c['boundary_dc_V'].values()),'Finite boundary operating point required')
        numerical=c['native_numerical_diagnostics'];closed(numerical,'cmim_numerical',('warnings','policy'),('source',))
        require(isinstance(numerical['warnings'],list) and all(text(v) for v in numerical['warnings']) and text(numerical['policy'])
            and ('source' not in numerical or text(numerical['source'])),'Typed native numerical diagnostics required')
        validate_receipt(c);execution=c['execution_receipt']['ledger_receipt']['id'];require(execution not in executions,'Duplicate native execution');executions.add(execution)
        require(isinstance(c['cmims'],list) and all(isinstance(x,dict) for x in c['cmims']) and [x.get('id') for x in c['cmims']]==['XS1_CQ','XS2_C12'],'Two ordered process variables')
        for cell in c['cmims']:validate_cmim_geometry(cell)
        require(isinstance(c['source_leaves'],list) and all(isinstance(l,dict) for l in c['source_leaves']),'Explicit circuit leaves required')
        leaves=deepcopy(baseline['topology']['leaves'])
        for cell in c['cmims']:
            old_id='XS1_CQ' if cell['id']=='XS1_CQ' else 'CS2_C12';leaf=next(l for l in leaves if l['id']==old_id)
            leaf['id']=cell['id'];leaf['ownership']='actual_compact_model'
            if cell['id']=='XS2_C12':leaf['source_leaf_id']='new_physical_output_cmim'
            found=next((l for l in c['source_leaves'] if l.get('id')==cell['id']),None)
            require(found is not None,'Matching leaf missing');tail=found.get('source_tail')
            require(isinstance(tail,list) and len(tail)==3 and tail[0]=='cap_cmim','Exact process model card')
            parsed={}
            for token in tail[1:]:
                require(isinstance(token,str) and re.fullmatch(r'[wl]=[+\-0-9.eE]+',token),'Dimension token')
                key,val=token.split('=');require(key not in parsed,'Duplicate model parameter');parsed[key]=float(val)
            require(same(parsed,cell['model_parameters']),'Mask and card parameters differ')
            leaf['source_tail']=tail;leaf['card']=' '.join([leaf['id'],*leaf['terminals'],*tail])
        require(same(c['source_leaves'],leaves),'Only declared two CMIM cards may change')
        validate_measurements(c,loading=True)
        if compact:validate_cmim_constraint(c)
        if 'physical_development' in c:
            require('physical_development' in entry,'Retained baseline development required')
            validate_development(c['physical_development'],baseline,candidate=c,ancestor=entry['physical_development'])


def validate_cmim_constraint(candidate):
    """Recorded sampled loading only; no sizing prediction or RF admission."""
    require(candidate['output_coupling_policy']==CMIM_COUPLING_POLICY,'Exact compact output policy identity required')
    value=candidate['native_output_loading_constraint']
    closed(value,'cmim_constraint',('status','maximum_observed_reactance_ohm','maximum_allowed_reactance_ohm','scope'))
    observed=max(abs(row['series_impedance_ohm_ri'][1]) for sample in candidate['samples'] for row in sample['output_loading'])
    require(finite(value['maximum_observed_reactance_ohm']) and value['maximum_observed_reactance_ohm']==observed
        and finite(value['maximum_allowed_reactance_ohm']) and value['maximum_allowed_reactance_ohm']==5.
        and value['status']==('PASS' if observed<=5. else 'NOT_MET') and value['scope']==CMIM_CONSTRAINT_SCOPE,
        'Compact loading constraint contradicts the ten actual drive samples or frozen 5ohm scope')


DEVELOPMENT_SCHEMA='metahz.rfdesign-two-ce-physical-development/1'
DEVELOPMENT_ROSTER={'XS1_npn13G3':'npn13G3','XS2_npn13G3':'npn13G3','XS1_CQ':'CQ1',
    'XS1_C13':'C13','XS2_C13':'C13','XC_INT':'C13','XS1_R1':'R1','XS2_R1':'R1','LS1_LQ':'LQ1','LS2_LQ':'LQ1'}
PIN_ORDER={'npn13G3':['C','B','E'],'CQ1':['PLUS','MINUS'],'C13':['PLUS','MINUS'],'R1':['PLUS0','MINUS0'],'LQ1':['LA','LB']}
DEVELOPMENT_VERIFICATION=dict(mode='author_time_source_and_geometry_checked',raw_members='reference_only',offline_native_authentication=False)


MATCHING_DEVELOPMENT_VERSION='selected-eleven-primitive-routed-source-20261005-v1'
MATCHING_DEVELOPMENT_FIELDS=('ancestor_development_artifact_id','selected_candidate_id','selected_execution_id','source_leaves','interconnect','access_terminals')
FIRST_INTERSTAGE_VERSION='selected-first-interstage-source-20261005-v1'
FIRST_INTERSTAGE_TERMINALS=['pa_ch_00.XS1_npn13G3.C','pa_ch_00.XC_INT.PLUS']
SECOND_INTERSTAGE_VERSION='selected-second-interstage-source-20261005-v1'
SECOND_INTERSTAGE_TERMINALS=['pa_ch_00.XC_INT.MINUS','pa_ch_00.XS2_R1.PLUS0']
STAGE2_C13_VERSION='selected-stage2-c13-source-20261005-v1'
STAGE2_C13_TERMINALS=['pa_ch_00.XS2_C13.PLUS','pa_ch_00.XS2_R1.PLUS0','pa_ch_00.XS2_C13.MINUS','pa_ch_00.XS2_R1.MINUS0']
MATCHING_ROUTES={'two_ce_base_bias_access':'base','two_ce_emitter_metal2_access':'emitter','pa_output_cmim_access':'output'}
MATCHING_ACCESS={'pa_ch_00.emitter_access_s1.landing':('Metal2',10,'S1_EMITTER'),
    'pa_ch_00.emitter_access_s2.landing':('Metal2',10,'S2_EMITTER'),
    'pa_ch_00.output_access.RF_OUT':('Metal5',67,'RF_OUT')}


def validate_development(value,baseline,*,candidate=None,ancestor=None):
    """Read-only source-mask consistency. No file/kernel/model execution."""
    matching=candidate is not None
    roster=dict(DEVELOPMENT_ROSTER);pin_order=deepcopy(PIN_ORDER)
    if matching:roster['XS2_C12']='C12';pin_order['C12']=['PLUS','MINUS']
    closed(value,'physical_development',('schema','version','artifact_id','source_binding','source_geometry_artifact_id',
        'baseline_execution_id','baseline_topology','status','coordinate_frame','dbu_um','bounds_dbu','reservation_bounds_um',
        'parent_transform','masters','occurrences','source_layers','unimplemented_fixture_leaves','unresolved_body_terminals',
        'placement_policy','verification','limitations','physical_qualified','rf_qualified','adopted')+(MATCHING_DEVELOPMENT_FIELDS if matching else ()),('first_interstage','second_interstage','stage2_c13','current_routes') if matching else ('native_readback',))
    identifier(value['artifact_id'],'development.artifact_id')
    require(value['schema']==DEVELOPMENT_SCHEMA and value['version']==(MATCHING_DEVELOPMENT_VERSION if matching else 'retained-ten-primitive-placement-20261004-v1')
        and value['artifact_id']!=baseline['source_geometry_artifact_id'] and same(value['source_binding'],baseline['source_binding'])
        and value['source_geometry_artifact_id']==baseline['source_geometry_artifact_id']
        and value['baseline_execution_id']==baseline['execution_receipt']['ledger_receipt']['id']
        and same(value['baseline_topology'],baseline['topology']),'Development ancestor/baseline identity differs')
    require(value['status']==('screened_selected_matching' if matching else 'placed_unrouted') and value['coordinate_frame']=='TWO_CE_BLOCK_LOCAL_DBU'
        and type(value['dbu_um']) in (int,float) and value['dbu_um']==.005 and value['parent_transform'] is None
        and same(value['verification'],DEVELOPMENT_VERIFICATION)
        and all(value[k] is False for k in ('physical_qualified','rf_qualified','adopted')),'Block-local unqualified development required')
    require(same(value['placement_policy'],dict(algorithm='deterministic_bottom_left_no_rotation_v1',gap_um=20.,
        gap_origin='retained _amplifier placement design choice; not a process rule',inter_device_process_rules_verified=False)), 'Source packing policy differs')
    if matching:
        require(isinstance(ancestor,dict) and ancestor['version']=='retained-ten-primitive-placement-20261004-v1'
            and value['ancestor_development_artifact_id']==ancestor['artifact_id'] and value['artifact_id']!=ancestor['artifact_id']
            and value['selected_candidate_id']==candidate['id'] and value['artifact_id']!=candidate['id']
            and value['selected_execution_id']==candidate['execution_receipt']['ledger_receipt']['id']
            and same(value['source_leaves'],candidate['source_leaves'])
            and same(value['reservation_bounds_um'],ancestor['reservation_bounds_um']),'Exact matching source/selected execution/ancestor required')
    def integer(v):return type(v) is int and abs(v)<=2147483647
    def point(v):return isinstance(v,list) and len(v)==2 and all(integer(n) for n in v)
    count=[0]
    def ring(v):
        require(isinstance(v,list) and 3<=len(v)<=100000 and all(point(p) for p in v),'Exact integer DBU contour required')
        count[0]+=len(v);require(count[0]<=200000,'Development vertex limit')
        require(sum(v[i][0]*v[(i+1)%len(v)][1]-v[(i+1)%len(v)][0]*v[i][1] for i in range(len(v)))!=0,'Nonzero contour required')
    layers=value['source_layers'];require(isinstance(layers,list) and 1<=len(layers)<=256,'Bounded source layers required')
    layer_keys=set();layer_rows=set()
    for layer in layers:
        closed(layer,'source_layer',('layer','datatype','name','role'))
        key=(layer['layer'],layer['datatype'])
        require(all(integer(n) and n>=0 for n in key) and text(layer['name']) and (key,layer['name']) not in layer_rows
            and layer['role'] in ('conductor','via','device_region','dielectric','source_mask_unmapped'),'Source layer relation')
        layer_keys.add(key);layer_rows.add((key,layer['name']))
    masters=value['masters'];require(isinstance(masters,dict) and set(masters)==set(pin_order),'Exact primitive masters required')
    master_points={};used_layers=set()
    for name,m in masters.items():
        closed(m,'development_master',('id','source_parameters','polygons','texts','pins'))
        require(m['id']==name and isinstance(m['source_parameters'],dict) and 1<=len(m['source_parameters'])<=128
            and all(text(k) and (type(v) is bool or finite(v) or isinstance(v,str) and len(v)<=2048) for k,v in m['source_parameters'].items()),'Recorded source parameters')
        require(isinstance(m['polygons'],list) and 1<=len(m['polygons'])<=10000 and isinstance(m['texts'],list) and len(m['texts'])<=10000,'Bounded complete source masks')
        points=[];ids=set()
        for poly in m['polygons']:
            closed(poly,'development_polygon',('id','layer','datatype','hull_dbu','holes_dbu'))
            key=(poly['layer'],poly['datatype']);require(text(poly['id']) and poly['id'] not in ids and all(integer(n) and n>=0 for n in key) and key in layer_keys,'Source polygon ID/layer')
            ids.add(poly['id']);used_layers.add(key);ring(poly['hull_dbu']);points.extend(poly['hull_dbu'])
            require(isinstance(poly['holes_dbu'],list) and len(poly['holes_dbu'])<=10000,'Hole roster')
            for hole in poly['holes_dbu']:ring(hole);points.extend(hole)
        for label in m['texts']:
            closed(label,'source_text',('layer','datatype','text','point_dbu'))
            key=(label['layer'],label['datatype']);require(all(integer(n) and n>=0 for n in key) and key in layer_keys and isinstance(label['text'],str) and len(label['text'])<=2048 and point(label['point_dbu']),'Exact source text')
            used_layers.add(key);points.append(label['point_dbu'])
        require(isinstance(m['pins'],list) and len(m['pins'])==len(pin_order[name]) and {p.get('terminal') for p in m['pins'] if isinstance(p,dict)}==set(pin_order[name]),'Complete finite source pins')
        for pin in m['pins']:
            closed(pin,'development_pin',('terminal','layer','gds_layer','datatype','polygon_dbu'))
            key=(pin['gds_layer'],pin['datatype']);require(all(integer(n) and n>=0 for n in key) and key in layer_keys and text(pin['layer']),'Pin source layer')
            used_layers.add(key);ring(pin['polygon_dbu']);points.extend(pin['polygon_dbu'])
        master_points[name]=points
    occurrences=value['occurrences'];require(isinstance(occurrences,list) and len(occurrences)==len(roster) and {o.get('id') for o in occurrences if isinstance(o,dict)}==set(roster),'Exact distinct source occurrences required')
    source_leaves=candidate['source_leaves'] if matching else baseline['topology']['leaves']
    leaves={l['id']:l for l in source_leaves};all_points=[]
    for o in occurrences:
        closed(o,'development_occurrence',('id','master_id','translation_dbu','source_leaf','ownership','connections'))
        master=roster[o['id']];leaf=leaves[o['id']]
        require(o['master_id']==master and point(o['translation_dbu']) and same(o['source_leaf'],leaf)
            and o['ownership']==('unextracted_inductor_candidate' if master=='LQ1' else 'compact_model')
            and same(o['connections'],dict(zip(pin_order[master],leaf['terminals']))),'Occurrence transform/intent/ownership differs')
        params=masters[master]['source_parameters']
        def quantity(v):
            if finite(v):return float(v)
            require(isinstance(v,str) and re.fullmatch(r'([+\-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+\-]?[0-9]+)?)([unpm]?)',v),'Recorded source dimension syntax')
            match=re.fullmatch(r'([+\-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+\-]?[0-9]+)?)([unpm]?)',v)
            result=float(match.group(1))*{'':1.,'u':1e-6,'n':1e-9,'p':1e-12,'m':1e-3}[match.group(2)]
            require(finite(result),'Finite source dimension required');return result
        if master=='npn13G3':require(params.get('model')=='npn13G2' and type(params.get('Nx')) is int and params['Nx']==10 and type(params.get('Ny')) is int and params['Ny']==1,'Source HBT dimensions')
        elif master=='LQ1':
            require(params.get('model')=='inductor2' and all(quantity(params.get(k))>0 for k in ('w','s','d','nr_r')),'Source inductor dimensions only, no circuit equivalence')
        else:
            require(params.get('model')==('res_rhigh' if master=='R1' else 'cap_cmim'),'Source primitive model')
            tails={p.split('=')[0]:float(p.split('=')[1]) for p in leaf['source_tail'][1:]}
            require(all(finite(quantity(params.get(k))) and math.isclose(quantity(params.get(k)),tails[k],rel_tol=1e-12,abs_tol=0.) for k in tails),'Source dimensions differ from baseline compact inputs')
        all_points.extend([[p[i]+o['translation_dbu'][i] for i in (0,1)] for p in master_points[master]])
    if matching:
        old={o['id']:o for o in ancestor['occurrences']}
        for occurrence in occurrences:
            identity=occurrence['id']
            if identity=='XS2_C12':continue
            if identity=='XS1_CQ':require(same(occurrence['translation_dbu'],old[identity]['translation_dbu']),'CQ source placement changed')
            else:require(same(occurrence,old[identity]) and _development_master_signature(masters[occurrence['master_id']])==_development_master_signature(ancestor['masters'][occurrence['master_id']]),'Unchanged nine primitive geometry/intent changed')
        for cell in candidate['cmims']:
            _matching_cmim_master(masters['CQ1' if cell['id']=='XS1_CQ' else 'C12'],cell)
        routes=value['interconnect'];require(isinstance(routes,list) and len(routes)==3 and {r.get('id') for r in routes if isinstance(r,dict)}==set(MATCHING_ROUTES),'Three exact source-owned routing cells required')
        for route in routes:
            closed(route,'matching_interconnect',('id','source_kind','polygons','texts'))
            require(route['source_kind']==MATCHING_ROUTES[route['id']] and isinstance(route['polygons'],list) and 1<=len(route['polygons'])<=10000 and route['texts']==[],'Source route ownership/masks/texts')
            ids=set()
            for poly in route['polygons']:
                closed(poly,'route_polygon',('id','layer','datatype','hull_dbu','holes_dbu'));key=(poly['layer'],poly['datatype'])
                require(text(poly['id']) and poly['id'] not in ids and all(integer(n) and n>=0 for n in key) and key in layer_keys,'Route polygon identity/layer')
                ids.add(poly['id']);used_layers.add(key);ring(poly['hull_dbu']);all_points+=poly['hull_dbu']
                require(isinstance(poly['holes_dbu'],list) and len(poly['holes_dbu'])<=10000,'Route holes')
                for hole in poly['holes_dbu']:ring(hole);all_points+=hole
        access=value['access_terminals'];require(isinstance(access,list) and len(access)==3 and {p.get('id') for p in access if isinstance(p,dict)}==set(MATCHING_ACCESS),'Both emitter and output finite faces required')
        for pin in access:
            closed(pin,'matching_access',('id','layer','gds_layer','datatype','polygon_dbu','net','is_wave_port'))
            require((pin['layer'],pin['gds_layer'],pin['net'])==MATCHING_ACCESS[pin['id']] and type(pin['datatype']) is int and pin['datatype']==2 and pin['is_wave_port'] is False,'Finite source access layer/net; not wave port')
            key=(pin['gds_layer'],pin['datatype']);require(key in layer_keys,'Access source layer');used_layers.add(key);ring(pin['polygon_dbu']);all_points+=pin['polygon_dbu']
    require(layer_keys==used_layers,'Source layer registry differs from masks/pins/texts')
    bounds=[min(p[0] for p in all_points),min(p[1] for p in all_points),max(p[0] for p in all_points),max(p[1] for p in all_points)]
    require(same(value['bounds_dbu'],bounds),'Exact transformed source bounds differ')
    reservation=value['reservation_bounds_um'];require(isinstance(reservation,list) and len(reservation)==4 and all(finite(x) for x in reservation) and reservation[2]>reservation[0] and reservation[3]>reservation[1],'Source reservation extent')
    require(bounds[0]>=0 and bounds[1]>=0 and bounds[2]*.005<=reservation[2]-reservation[0]+1e-9 and bounds[3]*.005<=reservation[3]-reservation[1]+1e-9,'Block-local fit differs')
    require(same(value['unimplemented_fixture_leaves'],[l for l in source_leaves if l['id'] not in roster]),'Unimplemented source fixtures changed')
    expected_body=[dict(device_id=i,terminal='bn',net=leaves[i]['terminals'][-1]) for i,m in roster.items() if m in ('npn13G3','R1')]
    require(same(value['unresolved_body_terminals'],expected_body),'Unresolved body interfaces changed')
    require(isinstance(value['limitations'],list) and 1<=len(value['limitations'])<=32 and all(text(v) for v in value['limitations']),'Development limitations required')
    if 'first_interstage' in value:_validate_first_interstage(value['first_interstage'],value,ring)
    if 'second_interstage' in value:_validate_second_interstage(value['second_interstage'],value,ring)
    if 'stage2_c13' in value:_validate_stage2_c13(value['stage2_c13'],value,ring)
    if 'current_routes' in value:_validate_current_routes(value['current_routes'],value,ring)
    if 'native_readback' in value:validate_native_readback(value['native_readback'],value)
    return value


def _validate_first_interstage(value,parent,ring):
    """Closed source-only delta; parent data and its historical evidence stay intact."""
    closed(value,'first_interstage',('version','artifact_id','parent_artifact_id','source_binding','parent_native_binding',
        'terminal_ids','route','source_layers','bounds_dbu','coordinate_frame','parent_transform','verification',
        'physical_qualified','rf_qualified','adopted','native_connectivity_established','second_interstage_leg_connected'))
    identifier(value['artifact_id'],'first_interstage.artifact_id')
    require(value['version']==FIRST_INTERSTAGE_VERSION and value['artifact_id'] not in
        (parent['artifact_id'],parent['ancestor_development_artifact_id'],parent['selected_candidate_id'],parent['source_geometry_artifact_id'])
        and value['parent_artifact_id']==parent['artifact_id'] and same(value['source_binding'],parent['source_binding']),
        'First interstage exact source/parent identity required')
    binding=value['parent_native_binding']
    closed(binding,'first_interstage.parent_native_binding',('request_id','attempt_id','nonce','profile_id','source_revision_id',
        'geometry_artifact_id','component_id','top_cell','dbu_um'))
    require(all(text(binding[k]) and len(binding[k])<=256 for k in binding if k!='dbu_um')
        and binding['geometry_artifact_id']==parent['artifact_id'] and binding['component_id']=='pa_ch_00'
        and binding['source_revision_id']==parent['source_binding']['design_revision_id'] and binding['top_cell']=='TWO_CE_UNROUTED'
        and type(binding['dbu_um']) in (int,float) and binding['dbu_um']==.001,
        'First interstage parent native source binding differs')
    require(value['terminal_ids']==FIRST_INTERSTAGE_TERMINALS and value['coordinate_frame']==parent['coordinate_frame']
        and value['parent_transform'] is None and same(value['verification'],DEVELOPMENT_VERIFICATION)
        and all(value[k] is False for k in ('physical_qualified','rf_qualified','adopted','native_connectivity_established','second_interstage_leg_connected')),
        'First interstage source-only first-leg scope required')
    # The existing output route already uses this same complete M1-to-TM1 stack.
    # No new layer declaration or implicit material is admitted by the delta.
    require(same(value['source_layers'],parent['source_layers']),'First interstage source layers changed')
    route=value['route'];closed(route,'first_interstage.route',('id','source_kind','polygons','texts'))
    require(route['id']=='pa_first_interstage_access' and route['source_kind']=='first_interstage'
        and isinstance(route['polygons'],list) and 1<=len(route['polygons'])<=10000 and route['texts']==[],
        'First interstage exact owned route required')
    layers={(v['layer'],v['datatype']) for v in parent['source_layers']};ids=set()
    points=[[parent['bounds_dbu'][0],parent['bounds_dbu'][1]],[parent['bounds_dbu'][2],parent['bounds_dbu'][3]]]
    for p in route['polygons']:
        closed(p,'first_interstage.polygon',('id','layer','datatype','hull_dbu','holes_dbu'))
        require(text(p['id']) and p['id'] not in ids and type(p['layer']) is int and type(p['datatype']) is int
            and (p['layer'],p['datatype']) in layers and p['datatype']==0
            and p['layer'] in (8,10,30,50,67,126,19,29,49,66,125),'First interstage exact BEOL mask/identity required')
        ids.add(p['id']);ring(p['hull_dbu']);points+=p['hull_dbu']
        require(isinstance(p['holes_dbu'],list) and len(p['holes_dbu'])<=10000,'Bounded first interstage holes required')
        for hole in p['holes_dbu']:ring(hole);points+=hole
    bounds=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
    res=parent['reservation_bounds_um']
    require(same(value['bounds_dbu'],bounds) and bounds[0]>=0 and bounds[1]>=0
        and bounds[2]*parent['dbu_um']<=res[2]-res[0]+1e-9 and bounds[3]*parent['dbu_um']<=res[3]-res[1]+1e-9,
        'First interstage complete source bounds/fit differ')


def _validate_second_interstage(value,parent,ring):
    """Second source delta requires the unchanged first delta; no native claim."""
    require('first_interstage' in parent,'Second interstage requires retained first-leg source')
    prior=parent['first_interstage']
    closed(value,'second_interstage',('version','artifact_id','parent_artifact_id','source_binding','parent_native_binding',
        'terminal_ids','route','source_layers','bounds_dbu','coordinate_frame','parent_transform','verification',
        'physical_qualified','rf_qualified','adopted','native_connectivity_established','second_interstage_leg_connected'))
    identifier(value['artifact_id'],'second_interstage.artifact_id')
    require(value['version']==SECOND_INTERSTAGE_VERSION and value['artifact_id'] not in
        (prior['artifact_id'],parent['artifact_id'],parent['ancestor_development_artifact_id'],parent['selected_candidate_id'],parent['source_geometry_artifact_id'])
        and value['parent_artifact_id']==prior['artifact_id'] and same(value['source_binding'],parent['source_binding']),
        'Second interstage exact source/first-parent identity required')
    binding=value['parent_native_binding']
    closed(binding,'second_interstage.parent_native_binding',('request_id','attempt_id','nonce','profile_id','source_revision_id',
        'geometry_artifact_id','component_id','top_cell','dbu_um'))
    require(all(text(binding[k]) and len(binding[k])<=256 for k in binding if k!='dbu_um')
        and binding['geometry_artifact_id']==prior['artifact_id'] and binding['component_id']=='pa_ch_00'
        and binding['source_revision_id']==parent['source_binding']['design_revision_id'] and binding['top_cell']=='TWO_CE_UNROUTED'
        and type(binding['dbu_um']) in (int,float) and binding['dbu_um']==.001
        and all(binding[k]!=prior['parent_native_binding'][k] for k in ('request_id','attempt_id','nonce'))
        and binding['profile_id']==prior['parent_native_binding']['profile_id'],
        'Second interstage exact independent first-leg native binding required')
    require(value['terminal_ids']==SECOND_INTERSTAGE_TERMINALS and value['coordinate_frame']==parent['coordinate_frame']
        and value['parent_transform'] is None and same(value['verification'],DEVELOPMENT_VERIFICATION)
        and all(value[k] is False for k in ('physical_qualified','rf_qualified','adopted','native_connectivity_established','second_interstage_leg_connected')),
        'Second interstage source-only scope required')
    require(same(value['source_layers'],parent['source_layers']),'Second interstage source layers changed')
    route=value['route'];closed(route,'second_interstage.route',('id','source_kind','polygons','texts'))
    require(route['id']=='pa_second_interstage_access' and route['source_kind']=='second_interstage'
        and isinstance(route['polygons'],list) and 1<=len(route['polygons'])<=10000 and route['texts']==[],
        'Second interstage exact owned route required')
    layers={(v['layer'],v['datatype']) for v in parent['source_layers']};ids=set()
    prior_ids={p['id'] for p in prior['route']['polygons']}
    points=[[prior['bounds_dbu'][0],prior['bounds_dbu'][1]],[prior['bounds_dbu'][2],prior['bounds_dbu'][3]]]
    for p in route['polygons']:
        closed(p,'second_interstage.polygon',('id','layer','datatype','hull_dbu','holes_dbu'))
        require(text(p['id']) and p['id'] not in ids|prior_ids and type(p['layer']) is int and type(p['datatype']) is int
            and (p['layer'],p['datatype']) in layers and p['datatype']==0
            and p['layer'] in (8,10,30,50,67,126,19,29,49,66,125),'Second interstage exact BEOL mask/identity required')
        ids.add(p['id']);ring(p['hull_dbu']);points+=p['hull_dbu']
        require(isinstance(p['holes_dbu'],list) and len(p['holes_dbu'])<=10000,'Bounded second interstage holes required')
        for hole in p['holes_dbu']:ring(hole);points+=hole
    bounds=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
    res=parent['reservation_bounds_um']
    require(same(value['bounds_dbu'],bounds) and bounds[0]>=0 and bounds[1]>=0
        and bounds[2]*parent['dbu_um']<=res[2]-res[0]+1e-9 and bounds[3]*parent['dbu_um']<=res[3]-res[1]+1e-9,
        'Second interstage complete source bounds/fit differ')


def _validate_stage2_c13(value,parent,ring):
    """C13 source delta requires both unchanged interstage deltas; no native claim."""
    require('first_interstage' in parent and 'second_interstage' in parent,'Stage-two C13 requires retained second-leg source')
    prior=parent['second_interstage']
    closed(value,'stage2_c13',('version','artifact_id','parent_artifact_id','source_binding','parent_native_binding',
        'terminal_ids','route','source_layers','bounds_dbu','coordinate_frame','parent_transform','verification',
        'physical_qualified','rf_qualified','adopted','native_connectivity_established','c13_branches_connected'))
    identifier(value['artifact_id'],'stage2_c13.artifact_id')
    require(value['version']==STAGE2_C13_VERSION and value['artifact_id'] not in
        (prior['artifact_id'],parent['first_interstage']['artifact_id'],parent['artifact_id'],parent['ancestor_development_artifact_id'],parent['selected_candidate_id'],parent['source_geometry_artifact_id'])
        and value['parent_artifact_id']==prior['artifact_id'] and same(value['source_binding'],parent['source_binding']),
        'Stage-two C13 exact source/second-parent identity required')
    binding=value['parent_native_binding']
    closed(binding,'stage2_c13.parent_native_binding',('request_id','attempt_id','nonce','profile_id','source_revision_id',
        'geometry_artifact_id','component_id','top_cell','dbu_um'))
    require(all(text(binding[k]) and len(binding[k])<=256 for k in binding if k!='dbu_um')
        and binding['geometry_artifact_id']==prior['artifact_id'] and binding['component_id']=='pa_ch_00'
        and binding['source_revision_id']==parent['source_binding']['design_revision_id'] and binding['top_cell']=='TWO_CE_UNROUTED'
        and type(binding['dbu_um']) in (int,float) and binding['dbu_um']==.001
        and all(binding[k]!=prior['parent_native_binding'][k] for k in ('request_id','attempt_id','nonce'))
        and binding['profile_id']==prior['parent_native_binding']['profile_id'],
        'Stage-two C13 exact independent second-leg native binding required')
    require(value['terminal_ids']==STAGE2_C13_TERMINALS and value['coordinate_frame']==parent['coordinate_frame']
        and value['parent_transform'] is None and same(value['verification'],DEVELOPMENT_VERIFICATION)
        and all(value[k] is False for k in ('physical_qualified','rf_qualified','adopted','native_connectivity_established','c13_branches_connected')),
        'Stage-two C13 source-only scope required')
    require(same(value['source_layers'],parent['source_layers']),'Stage-two C13 source layers changed')
    route=value['route'];closed(route,'stage2_c13.route',('id','source_kind','polygons','texts'))
    require(route['id']=='pa_stage2_c13_branches' and route['source_kind']=='stage2_c13'
        and isinstance(route['polygons'],list) and 1<=len(route['polygons'])<=10000 and route['texts']==[],
        'Stage-two C13 exact owned route required')
    layers={(v['layer'],v['datatype']) for v in parent['source_layers']};ids=set()
    prior_ids={p['id'] for source in (parent['first_interstage'],prior) for p in source['route']['polygons']}
    points=[[prior['bounds_dbu'][0],prior['bounds_dbu'][1]],[prior['bounds_dbu'][2],prior['bounds_dbu'][3]]]
    for p in route['polygons']:
        closed(p,'stage2_c13.polygon',('id','layer','datatype','hull_dbu','holes_dbu'))
        require(text(p['id']) and p['id'] not in ids|prior_ids and type(p['layer']) is int and type(p['datatype']) is int
            and (p['layer'],p['datatype']) in layers and p['datatype']==0
            and p['layer'] in (8,10,30,50,67,126,19,29,49,66,125),'Stage-two C13 exact BEOL mask/identity required')
        ids.add(p['id']);ring(p['hull_dbu']);points+=p['hull_dbu']
        require(isinstance(p['holes_dbu'],list) and len(p['holes_dbu'])<=10000,'Bounded second interstage holes required')
        for hole in p['holes_dbu']:ring(hole);points+=hole
    bounds=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
    res=parent['reservation_bounds_um']
    require(same(value['bounds_dbu'],bounds) and bounds[0]>=0 and bounds[1]>=0
        and bounds[2]*parent['dbu_um']<=res[2]-res[0]+1e-9 and bounds[3]*parent['dbu_um']<=res[3]-res[1]+1e-9,
        'Stage-two C13 complete source bounds/fit differ')


def _development_ring(points):
    """Linear-time cyclic/winding normalization; no geometric simplification."""
    def rotation(values):
        n=len(values);twice=values+values;i=0;j=1;k=0
        while i<n and j<n and k<n:
            a,b=twice[i+k],twice[j+k]
            if a==b:k+=1;continue
            if a>b:i=i+k+1;i+=i==j
            else:j=j+k+1;j+=i==j
            k=0
        start=min(i,j);return tuple(twice[start:start+n])
    p=[tuple(v) for v in points];return min(rotation(p),rotation(list(reversed(p))))


def _development_master_signature(master):
    return (master['id'],master['source_parameters'],
        sorted((p['layer'],p['datatype'],_development_ring(p['hull_dbu']),tuple(sorted(_development_ring(h) for h in p['holes_dbu']))) for p in master['polygons']),
        sorted((t['layer'],t['datatype'],t['text'],tuple(t['point_dbu'])) for t in master['texts']),
        sorted((p['terminal'],p['layer'],p['gds_layer'],p['datatype'],_development_ring(p['polygon_dbu'])) for p in master['pins']))


def _matching_cmim_master(master,cell):
    """Exact portable source contours, allowing winding/start/order differences only."""
    ring=_development_ring
    def polygons(rows):return sorted((layer,datatype,ring(hull),tuple(sorted(ring(h) for h in holes))) for layer,datatype,hull,holes in rows)
    observed=polygons((p['layer'],p['datatype'],p['hull_dbu'],p['holes_dbu']) for p in master['polygons'])
    expected=polygons((l['layer'],l['datatype'],p['outer_dbu'],p['holes_dbu']) for l in cell['geometry']['layers'] for p in l['polygons'])
    require(observed==expected,'Current CMIM masks differ from selected source')
    labels=sorted((t['layer'],t['datatype'],t['text'],tuple(t['point_dbu'])) for t in master['texts'])
    require(sum(t['count'] for t in cell['geometry']['labels'])<=10000,'Bounded current CMIM labels')
    wanted=sorted((t['layer'],t['datatype'],t['text'],tuple(t['position_dbu'])) for t in cell['geometry']['labels'] for _ in range(t['count']))
    require(labels==wanted,'Current CMIM labels differ')
    for pin in master['pins']:
        source=next(t for t in cell['geometry']['terminals'] if t['name']==pin['terminal'])
        points=[[v/.005 for v in p] for p in source['polygon_um']]
        require(pin['layer']==('TopMetal1' if pin['terminal']=='PLUS' else 'Metal5') and type(pin['datatype']) is int and pin['datatype']==2
            and all(abs(v-round(v))<=1e-6 for p in points for v in p) and pin['gds_layer']==source['gds_layer']
            and ring(pin['polygon_dbu'])==ring([[round(v) for v in p] for p in points]),'Current finite CMIM pin differs')


# This is a portable consistency check of existing reader records, not native
# execution authentication. No path below is opened by the neutral consumer.
NATIVE_READBACK_SCHEMA='metahz.rfic-two-ce-primitive-readback/1'
NATIVE_ASSOCIATION_POLICY='saved-role-locality-and-source-finite-pin-or-semantic-port/2'
NATIVE_READBACK_KEYS=('schema','expectation','request_binding','execution_receipt','assessment','saved_inventory',
    'control_assertion','strict_raw_saved_replay','pin_observations','native_contact_regions','device_local_support',
    'device_local_support_scope','unavailable_conductor_symbols','inductor_semantic_port_availability',
    'source_root','native_root','physical_qualified','rf_qualified','body_access_qualified','hard_interconnect_verified','adopted','limitations')
NATIVE_IDENTITY=('request_id','attempt_id','nonce','profile_id','source_revision_id','geometry_artifact_id','component_id','top_cell','dbu_um')
NATIVE_ROLES={'npn13G3':{'C':'C','B':'B','E':'E'},'CQ1':{'PLUS':'mim_top','MINUS':'mim_btm'},
    'C13':{'PLUS':'mim_top','MINUS':'mim_btm'},'R1':{'PLUS0':'rhigh_1','MINUS0':'rhigh_2'},'LQ1':{'LA':'inductor_1','LB':'inductor_2'}}
NATIVE_ALL_ROLES={'npn13G2':['C','B','E','S'],'cap_cmim':['mim_top','mim_btm'],
    'rhigh':['rhigh_1','rhigh_2','rhigh_sub'],'inductor':['inductor_1','inductor_2','inductor_sub']}
NATIVE_FALSE_KEYS=frozenset(('physical_qualified','rf_qualified','body_access_qualified','hard_interconnect_verified',
    'adopted','full_lvs','process_drc','compact_circuit_equivalence','physical_net_verified','hard_conductor_access_verified',
    'native_locator_identity_established','native_domain_identity_established','is_wave_port','body_access_verified',
    'fabrication_ready','execution_authenticated','native_authentication','scientific_qualified','physical_open_inferred'))


def _native_bounded(value,depth=0,count=None):
    count=[0] if count is None else count;count[0]+=1
    require(depth<=48 and count[0]<=250000,'Native report structural bound')
    if isinstance(value,dict):
        require(all(text(k) for k in value),'Native report keys')
        for k,v in value.items():
            if k in NATIVE_FALSE_KEYS:require(v is False,'Native report cannot promote '+k)
            _native_bounded(v,depth+1,count)
    elif isinstance(value,list):
        for v in value:_native_bounded(v,depth+1,count)
    else:require(value is None or type(value) is bool or finite(value) or isinstance(value,str) and len(value)<=16384,'Finite bounded native value')


def _native_quantity(value):
    if finite(value):return float(value)
    require(isinstance(value,str),'Source native dimension required')
    m=re.fullmatch(r'([+\-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+\-]?[0-9]+)?)([unpm]?)',value)
    require(m is not None,'Source dimension syntax')
    result=float(m[1])*{'':1.,'u':1e-6,'n':1e-9,'p':1e-12,'m':1e-3}[m[2]]
    require(finite(result),'Finite native dimension');return result


def _native_source_parameters(master):
    p=master['source_parameters'];name=master['id'];um=lambda k:_native_quantity(p.get(k))*1e6
    if name=='npn13G3':family='npn13G2';rows={'we':(um('we'),'um'),'le':(um('le'),'um'),'Nx':(_native_quantity(p.get('Nx')),'1'),'m':(1.,'1')}
    elif name in ('CQ1','C13'):family='cap_cmim';rows={'w':(um('w'),'um'),'l':(um('l'),'um'),'m':(1.,'1')}
    elif name=='R1':
        require(_native_quantity(p.get('b'))==0,'Only straight native resistor recipe reviewed')
        family='rhigh';rows={'w':(um('w'),'um'),'l':(um('l'),'um'),'b':(0.,'1'),'ps':(0.,'um'),'m':(1.,'1')}
    else:family='inductor';rows={'w':(um('w'),'um'),'s':(um('s'),'um'),'d':(um('d'),'um'),'nr_r':(_native_quantity(p.get('nr_r')),'1')}
    return family,{k:dict(value=v,unit=u) for k,(v,u) in rows.items()}


def _native_ring(value):
    require(isinstance(value,list) and len(value)>=3 and all(isinstance(p,list) and len(p)==2 and all(type(n) is int for n in p) for p in value),'Integer DBU native pin ring')
    points=[tuple(p) for p in value]
    return min(tuple(points[i:]+points[:i]) for points in (points,list(reversed(points))) for i in range(len(points)))


def _native_parameters_match(device,wanted):
    values=device['parameters'];lookup={p['name']:p for p in values}
    extras={'A':'um^2','P':'um'} if device['family']=='cap_cmim' else {}
    return (len(lookup)==len(values) and set(lookup)<=set(wanted)|set(extras)
        and all(lookup[k]['unit']==u for k,u in extras.items() if k in lookup)
        and all(k in lookup and lookup[k]['unit']==v['unit'] and math.isclose(lookup[k]['value'],v['value'],rel_tol=1e-12,abs_tol=0.) for k,v in wanted.items()))


def _native_dimensions_match(actual,expected):
    """Only recipe dimensions admit the reader's declared arithmetic tolerance.

    IDs, units, parameter membership, contours and all other records retain
    their exact checks. In particular bools and invented extra parameters do
    not become numeric dimensions through coercion.
    """
    if not isinstance(actual,dict) or set(actual)!=set(expected):return False
    return all(isinstance(actual[k],dict) and set(actual[k])=={'value','unit'}
        and actual[k]['unit']==v['unit'] and finite(actual[k]['value'])
        and math.isclose(actual[k]['value'],v['value'],rel_tol=1e-12,abs_tol=0.) for k,v in expected.items())


def native_assessment(oracle,saved,pins,local):
    """Recompute the reader's declared finite-pin association from supplied data.

    Locality booleans/geometry remain observations, not authenticated evidence.
    Their source verification belongs exclusively to the local export author.
    """
    issues=[];matches=[];assigned=[]
    if len(saved['devices'])!=oracle['expected_device_count']:issues.append('DEVICE_COUNT_DIFFERS')
    for wanted in oracle['devices']:
        candidates=[]
        for device in saved['devices']:
            if device['family']!=wanted['family'] or not _native_parameters_match(device,wanted['parameters']):continue
            roles={t['role']:t['net_id'] for t in device['terminals']}
            if len(roles)!=len(device['terminals']) or set(roles)!=set(wanted['all_roles']) or local.get((wanted['id'],device['id'])) is not True:continue
            pairs=[(p['native_role'],pins.get(p['terminal']['id'])) for p in wanted['pins']]
            if any(row is None or row['anchor_status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(row['full_pin_net_ids'])!=1 or row['anchor_net_ids']!=row['full_pin_net_ids'] for _,row in pairs):continue
            observed=[row['full_pin_net_ids'][0] for _,row in pairs];native=[roles[r] for r,_ in pairs]
            okay=(len(set(observed))==2 and None not in native and set(observed)==set(native)) if wanted['interchangeable_ends'] else all(row['full_pin_net_ids']==[roles[role]] for role,row in pairs)
            if okay:candidates.append(device['id'])
        matches.append(dict(source_occurrence_id=wanted['id'],native_device_ids=candidates))
        if len(candidates)!=1:issues.append('SOURCE_DEVICE_ASSOCIATION:'+wanted['id'])
        else:assigned.extend(candidates)
    if len(assigned)!=len(set(assigned)):issues.append('NATIVE_DEVICE_REUSED')
    return dict(status='PASS' if not issues else 'NOT_ESTABLISHED',issues=issues,occurrence_matches=matches,
        scope='Ten source recipe dimensions and full finite conductor-pin or inductor-semantic-port associations only',
        source_association_policy=NATIVE_ASSOCIATION_POLICY,unqualified_native_parameters=['cap_cmim.A','cap_cmim.P'],
        body_access_qualified=False,hard_interconnect_verified=False,full_lvs=False,process_drc=False,
        compact_circuit_equivalence=False,physical_qualified=False,rf_qualified=False)


SERIALIZER_SCOPE='Supplied raw/saved serializer correspondence only; no intended LVS, semantic layer alias, body access or RF qualification'
SERIALIZER_EXACT='EXACT_FILLED_NAMED_LAYER_DBU_REGIONS'
SERIALIZER_ISSUES=('DEVICE_CIRCUIT_PARAMETER_ROLE_OR_DBU_MISMATCH','AMBIGUOUS_GENERATED_NET_NAME',
    'NET_NAME_OR_PARTITION_CORRESPONDENCE_NOT_ESTABLISHED','TERMINAL_QUERY_COVERAGE_MISMATCH','FILLED_TERMINAL_SUPPORT_NOT_ESTABLISHED')


def validate_serializer_replay(value,report):
    """Portable consistency of a retained comparison, not offline native replay."""
    from .extraction_modes import QUERY_STATUSES
    closed(value,'serializer_replay',('schema','policy','profile_id','engine_version','top_cell','dbu_um',
        'inventory_relation','terminal_support_relation','net_name_mappings','terminal_support','strict_comparison','issues',
        'native_locator_identity_established','native_domain_identity_established','physical_qualified','rf_qualified','scope'))
    _native_bounded(value)
    binding=report['request_binding'];saved=report['saved_inventory']
    require(value['schema']=='metahz.rfic-native-serializer-replay/1' and value['policy']=='klayout-0.30.5-l2n-integer-regions/1'
        and value['engine_version']=='KLayout 0.30.5' and value['scope']==SERIALIZER_SCOPE,'Serializer policy/scope')
    require(all(same(value[k],binding[k]) for k in ('profile_id','top_cell','dbu_um'))
        and same(value['strict_comparison'],report['strict_raw_saved_replay']),'Serializer source/strict result differs')
    require(all(value[k] is False for k in ('native_locator_identity_established','native_domain_identity_established','physical_qualified','rf_qualified')),'Serializer cannot qualify evidence')
    issues=value['issues'];require(isinstance(issues,list) and len(issues)==len(set(issues)) and all(i in SERIALIZER_ISSUES for i in issues),'Serializer issues')
    require(value['inventory_relation'] in ('EXACT_SERIALIZER_AWARE_INVENTORY_MATCH','NOT_ESTABLISHED')
        and value['terminal_support_relation'] in (SERIALIZER_EXACT,'NOT_ESTABLISHED'),'Serializer outcomes')
    require((value['inventory_relation']=='EXACT_SERIALIZER_AWARE_INVENTORY_MATCH')==(not any(i in issues for i in SERIALIZER_ISSUES[:3])),'Serializer inventory outcome/issues')
    devices={d['id']:d for d in saved['devices']};nets={n['id']:n for n in saved['nets']}
    circuits={c['id']:c['name'] for c in saved['circuits']}
    mappings=value['net_name_mappings'];require(isinstance(mappings,list) and len(mappings)<=len(nets),'Bounded serializer mappings')
    used_raw=set();used_saved=set()
    for m in mappings:
        closed(m,'serializer_mapping',('circuit_name','raw_net_id','saved_net_id','raw_name','saved_name','terminal_members'))
        require(text(m['raw_net_id']) and re.fullmatch(r'c[0-9]+\.n[1-9][0-9]*',m['raw_net_id']) is not None
            and m['raw_name']=='' and m['saved_name']=='$'+m['raw_net_id'].split('.n')[1],'Exact unnamed cluster serializer label')
        require(m['raw_net_id'] not in used_raw and m['saved_net_id'] in nets and m['saved_net_id'] not in used_saved,'Unique serializer mapping')
        used_raw.add(m['raw_net_id']);used_saved.add(m['saved_net_id']);net=nets[m['saved_net_id']]
        require(net['name']==m['saved_name'] and circuits[net['circuit_id']]==m['circuit_name'],'Mapped saved net identity')
        members=sorted((d['name'],t['role']) for d in devices.values() for t in d['terminals'] if t['net_id']==net['id'])
        require(same(m['terminal_members'],[dict(device_name=n,terminal_role=r) for n,r in members]),'Exact complete mapped terminal membership')
    expected={(d['raw_locator']['circuit_name'],d['name'],t['role']):d for d in devices.values() for t in d['terminals']}
    queries={(q['device_id'],q['terminal_role']):q for q in saved['terminal_observations']}
    support=value['terminal_support'];require(isinstance(support,list) and len(support)==len(expected),'Complete serializer terminal roster')
    seen=set();raw_devices={};source_devices={}
    for s in support:
        closed(s,'serializer_support',('circuit_name','device_name','terminal_role','raw_device_id','saved_device_id','raw_query_status','saved_query_status','relation','layers'))
        key=(s['circuit_name'],s['device_name'],s['terminal_role'])
        require(key in expected and key not in seen,'Unique serializer terminal');seen.add(key);device=expected[key];q=queries.get((device['id'],key[2]))
        require(s['saved_device_id']==(device['id'] if q else None) and s['saved_query_status']==(q['query_status'] if q else None),'Saved terminal query binding')
        require((s['raw_device_id'] is None or text(s['raw_device_id'])) and (s['raw_query_status'] is None or s['raw_query_status'] in QUERY_STATUSES),'Raw query status/identity')
        require((s['raw_device_id'] is None)==(s['raw_query_status'] is None),'Raw query availability/identity')
        if s['raw_device_id'] is not None:
            require(raw_devices.get(s['raw_device_id'],key[:2])==key[:2] and source_devices.get(key[:2],s['raw_device_id'])==s['raw_device_id'],'One-to-one raw device correspondence')
            raw_devices[s['raw_device_id']]=key[:2];source_devices[key[:2]]=s['raw_device_id']
        layers=s['layers'];require(isinstance(layers,list) and len(layers)<=128,'Bounded serializer layers');names=set();saved_counts={}
        if q:
            for region in q['regions']:saved_counts[region['native_layer_name']]=saved_counts.get(region['native_layer_name'],0)+len(region['polygons'])
        available=s['raw_query_status']==s['saved_query_status']=='OBSERVED'
        require(available or not layers,'Unavailable query cannot claim layer equality')
        for layer in layers:
            closed(layer,'serializer_layer',('native_layer_name','raw_polygon_count','saved_polygon_count','symmetric_difference_empty'))
            name=layer['native_layer_name'];require(text(name) and name not in names,'Unique explicit layer name');names.add(name)
            require(all(type(layer[k]) is int and 0<=layer[k]<=100000 for k in ('raw_polygon_count','saved_polygon_count'))
                and layer['saved_polygon_count']==saved_counts.get(name,0) and type(layer['symmetric_difference_empty']) is bool,'Layer counts/equality')
            require(not layer['symmetric_difference_empty'] or layer['raw_polygon_count']>0 and layer['saved_polygon_count']>0,'Empty regions cannot establish equality')
        require(not available or set(saved_counts)<=names,'All saved support layers required')
        exact=available and bool(layers) and all(l['symmetric_difference_empty'] for l in layers) and SERIALIZER_ISSUES[0] not in issues
        require(s['relation']==(SERIALIZER_EXACT if exact else 'NOT_ESTABLISHED'),'Terminal outcome differs from recorded comparison')
    exact=bool(support) and all(s['relation']==SERIALIZER_EXACT for s in support) and 'TERMINAL_QUERY_COVERAGE_MISMATCH' not in issues
    require(value['terminal_support_relation']==(SERIALIZER_EXACT if exact else 'NOT_ESTABLISHED')
        and ('FILLED_TERMINAL_SUPPORT_NOT_ESTABLISHED' in issues)==(not exact),'Aggregate support outcome/issues')


def validate_native_readback(pair,development):
    closed(pair,'native_readback',('positive','omitted_c_int'))
    require(('serializer_aware_replay' in pair['positive'])==('serializer_aware_replay' in pair['omitted_c_int']),'Paired serializer comparison mode required')
    for case,report in pair.items():
        closed(report,'native_readback.report',NATIVE_READBACK_KEYS,('serializer_aware_replay',));_native_bounded(report)
        if 'serializer_aware_replay' in report:validate_serializer_replay(report['serializer_aware_replay'],report)
        require(report['schema']==NATIVE_READBACK_SCHEMA and text(report['source_root']) and text(report['native_root']),'Native reader schema/source')
        require(isinstance(report['limitations'],list) and 1<=len(report['limitations'])<=64 and all(text(v) for v in report['limitations'])
            and isinstance(report['unavailable_conductor_symbols'],list) and all(text(v) for v in report['unavailable_conductor_symbols']), 'Native limitations/unavailable symbols')
        require(report['device_local_support_scope']=='Actual saved device-role query geometry and source-box locality only; extractor-private names are not semantic layer aliases','Local support scope differs')
        require(all(report[k] is False for k in ('physical_qualified','rf_qualified','body_access_qualified','hard_interconnect_verified','adopted')),'Native reader scope')
        request=report['request_binding'];closed(request,'native.request_binding',NATIVE_IDENTITY)
        require(all(text(request[k]) for k in NATIVE_IDENTITY if k!='dbu_um') and finite(request['dbu_um']) and request['dbu_um']>0,'Native request identity')
        artifact=development['artifact_id']+('.omit_c_int' if case=='omitted_c_int' else '')
        require(request['geometry_artifact_id']==artifact and request['component_id']=='pa_ch_00' and request['top_cell']=='TWO_CE_UNROUTED'
            and request['source_revision_id']==development['source_binding']['design_revision_id'],'Native request/source identity differs')
        receipt=report['execution_receipt']
        require(isinstance(receipt,dict) and all(same(receipt.get(k),v) for k,v in request.items()) and same(receipt.get('source_binding'),development['source_binding'])
            and receipt.get('producer')=='klayout_official_ihp' and receipt.get('status')=='COLLECTED' and type(receipt.get('exit_code')) is int and receipt['exit_code']==0,'Native receipt identity/completion')
        tree=receipt.get('process_tree',{})
        require(tree.get('scope')=='windows_job_including_descendants' and type(tree.get('active_processes')) is int and tree['active_processes']==0
            and type(tree.get('root_exit_code')) is int and tree['root_exit_code']==0,'Native owned tree did not stop')
        oracle=report['expectation'];closed(oracle,'native.expectation',('artifact_id','source_binding','source_dbu_um','expected_device_count','devices','physical_qualified','body_access_qualified','rf_qualified'))
        require(oracle['artifact_id']==development['artifact_id'] and same(oracle['source_binding'],development['source_binding']) and oracle['source_dbu_um']==development['dbu_um']
            and type(oracle['expected_device_count']) is int and oracle['expected_device_count']==10,'Native expectation/source binding')
        require(isinstance(oracle['devices'],list) and [d.get('id') for d in oracle['devices']]==[o['id'] for o in development['occurrences']],'Exact source occurrence order')
        pin_ids={};source_polygons={}
        for wanted,occurrence in zip(oracle['devices'],development['occurrences']):
            closed(wanted,'native.expected_device',('id','family','parameters','all_roles','source_bbox_dbu','pins','interchangeable_ends'))
            master=development['masters'][occurrence['master_id']];family,params=_native_source_parameters(master)
            require(wanted['family']==family and _native_dimensions_match(wanted['parameters'],params) and wanted['all_roles']==NATIVE_ALL_ROLES[family]
                and wanted['interchangeable_ends'] is (family in ('rhigh','inductor')),'Native expected dimensions/roles differ from source')
            shift=occurrence['translation_dbu'];points=[p for poly in master['polygons'] for p in poly['hull_dbu']]+[t['point_dbu'] for t in master['texts']]
            bounds=[min(p[i] for p in points)+shift[i] for i in (0,1)]+[max(p[i] for p in points)+shift[i] for i in (0,1)]
            require(wanted['source_bbox_dbu']==bounds,'Native source occurrence bounds differ')
            require(isinstance(wanted['pins'],list) and len(wanted['pins'])==len(master['pins']),'Complete source pin roster required')
            seen=set()
            for p in wanted['pins']:
                closed(p,'native.expected_pin',('terminal','native_role'));t=p['terminal'];name=t.get('terminal') if isinstance(t,dict) else None
                require(name in NATIVE_ROLES[master['id']] and name not in seen,'Native source pin identity');seen.add(name)
                sourcepin=next(q for q in master['pins'] if q['terminal']==name)
                tid='pa_ch_00.'+wanted['id']+'.'+name;polygon=[[v+shift[i] for i,v in enumerate(point)] for point in sourcepin['polygon_dbu']]
                require(t.get('id')==tid and t.get('device_id')=='pa_ch_00.'+wanted['id'] and t.get('component_id')=='pa_ch_00'
                    and p['native_role']==NATIVE_ROLES[master['id']][name] and all(t.get(k)==sourcepin[k] for k in ('layer','gds_layer','datatype')),'Native source finite pin binding')
                actual=t.get('polygon_um');require(isinstance(actual,list) and len(actual)==len(polygon),'Source pin polygon roster')
                # Only arithmetic representation error is allowed; no nearest
                # shape/point matching, alignment, rescaling or mask repair.
                converted=[]
                for point in actual:
                    require(isinstance(point,list) and len(point)==2 and all(finite(v) for v in point),'Finite source pin coordinates')
                    row=[v/development['dbu_um'] for v in point]
                    require(all(abs(v-round(v))<=1e-7 for v in row),'Source pin off its exact DBU grid');converted.append([round(v) for v in row])
                require(_native_ring(converted)==_native_ring(polygon),'Native pin differs from source occurrence polygon')
                binding=t.get('circuit_binding',{})
                require(binding.get('device')==wanted['id'] and binding.get('net')==occurrence['connections'][name] and binding.get('physical_net_verified') is False,'Native pin intended connection differs')
                pin_ids[tid]=t;source_polygons[tid]=polygon
        saved=report['saved_inventory']
        closed(saved,'saved_inventory',('database_id','top_cell','dbu_um','circuits','devices','nets','layers','terminal_observations',
            'native_domain_identity','body_path_query_plan','body_terminal_net_observations','body_net_regions','physical_qualified'))
        require(isinstance(saved,dict) and saved.get('database_id')==request['attempt_id']+'.saved_readback' and saved.get('top_cell')==request['top_cell']
            and saved.get('dbu_um')==request['dbu_um'] and saved.get('native_domain_identity')=='UNAVAILABLE' and saved.get('physical_qualified') is False,'Saved database identity/scope')
        require(isinstance(saved.get('devices'),list) and len(saved['devices'])<=64 and isinstance(saved.get('nets'),list) and len(saved['nets'])<=1024,'Bounded native inventory')
        net_ids=[n.get('id') for n in saved['nets']];device_ids=[d.get('id') for d in saved['devices']]
        require(all(text(n) for n in net_ids+device_ids) and len(set(net_ids))==len(net_ids) and len(set(device_ids))==len(device_ids),'Unique saved net/device IDs')
        for d in saved['devices']:
            closed(d,'saved.device',('id','family','name','terminals','parameters','raw_locator'))
            require(d['family'] in NATIVE_ALL_ROLES and isinstance(d['terminals'],list) and isinstance(d['parameters'],list),'Known native primitive')
            for t in d['terminals']:
                closed(t,'saved.terminal',('role','net_id'));require(text(t['role']) and (t['net_id'] is None or t['net_id'] in net_ids),'Native terminal/net reference')
            for p in d['parameters']:
                closed(p,'saved.parameter',('name','value','unit'));require(text(p['name']) and text(p['unit']) and finite(p['value']),'Finite native parameter')
        pins=report['pin_observations'];require(isinstance(pins,dict) and set(pins)==set(pin_ids),'Exact finite source pin observations')
        for tid,row in pins.items():
            closed(row,'finite_pin_observation',('anchor_status','anchor_net_ids','full_pin_net_ids','source_polygon_dbu','source_terminal',
                'physical_qualified','association_scope','native_symbols','hard_conductor_access_verified'))
            require(isinstance(row,dict) and same(row.get('source_terminal'),pin_ids[tid]) and row.get('physical_qualified') is False and row.get('hard_conductor_access_verified') is False,'Finite pin source/scope')
            master=DEVELOPMENT_ROSTER[pin_ids[tid]['device_id'].removeprefix('pa_ch_00.')]
            require(row['association_scope']==('SOURCE_FINITE_INDUCTOR_SEMANTIC_PORT' if master=='LQ1' else 'SOURCE_FINITE_NAMED_CONDUCTOR_PIN')
                and isinstance(row['native_symbols'],list) and all(text(v) for v in row['native_symbols']),'Finite pin association scope/symbols')
            require(text(row.get('anchor_status')) and all(isinstance(row.get(k),list) and len(set(row[k]))==len(row[k]) and all(n in net_ids for n in row[k]) for k in ('anchor_net_ids','full_pin_net_ids')),'Finite pin native-net references')
            poly=row.get('source_polygon_dbu',{});require(set(poly)=={'outer_dbu','holes_dbu'} and poly['holes_dbu']==[],'Source pin contour holes')
            ratio=development['dbu_um']/request['dbu_um'];scaled=[[v*ratio for v in p] for p in source_polygons[tid]]
            require(all(abs(v-round(v))<=1e-7 for p in scaled for v in p) and _native_ring(poly['outer_dbu'])==_native_ring([[round(v) for v in p] for p in scaled]),'Finite pin DBU/frame differs')
        rows=report['device_local_support'];require(isinstance(rows,list),'Local support roster')
        local={}
        for row in rows:
            closed(row,'local_support',('source_occurrence_id','native_device_id','contained'));key=(row['source_occurrence_id'],row['native_device_id'])
            require(key not in local and type(row['contained']) is bool,'Unique typed local support');local[key]=row['contained']
        require(set(local)=={(o['id'],d) for o in development['occurrences'] for d in device_ids},'Complete source/native locality matrix')
        expected=native_assessment(oracle,saved,pins,local)
        require(same(report['assessment'],expected),'Recorded association differs from finite pins/roles/dimensions/locality')
        if case=='positive':require(report['control_assertion'] is None,'Positive is not an omission control')
        else:
            reduced=deepcopy(oracle);reduced['devices']=[d for d in oracle['devices'] if d['id']!='XC_INT'];reduced['expected_device_count']=9
            remaining=native_assessment(reduced,saved,pins,local)
            missing=next(m for m in expected['occurrence_matches'] if m['source_occurrence_id']=='XC_INT')
            passed=remaining['status']=='PASS' and not missing['native_device_ids'] and set(expected['issues'])=={'DEVICE_COUNT_DIFFERS','SOURCE_DEVICE_ASSOCIATION:XC_INT'}
            control=dict(status='EXPECTED_OMISSION_DETECTED' if passed else 'NOT_ESTABLISHED',remaining_nine_assertion=remaining,removed_occurrence_id='XC_INT',
                scope='Whole-device omission detection only; not metal-open/body/RF qualification',physical_qualified=False)
            require(same(report['control_assertion'],control),'Recorded omission assertion differs from independent nine-device comparison')
        replay=report['strict_raw_saved_replay']
        closed(replay,'strict_raw_saved_replay',('inventory_relation','terminal_support_relation','issues','native_locator_identity_established','native_domain_identity_established','physical_qualified','alias_policy','scope'))
        require(replay['inventory_relation'] in ('EXACT_OBSERVED_INVENTORY_MATCH','NOT_ESTABLISHED') and replay['terminal_support_relation'] in ('EXACT_NAMED_LAYER_DBU_POLYGONS','NOT_ESTABLISHED')
            and isinstance(replay['issues'],list) and all(text(v) for v in replay['issues']) and text(replay['alias_policy']) and text(replay['scope']),'Separate raw/saved replay status')
    a,b=pair['positive'],pair['omitted_c_int']
    require(same(a['expectation'],b['expectation']) and a['source_root']==b['source_root'] and a['native_root']!=b['native_root']
        and all(a['request_binding'][k]!=b['request_binding'][k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id'))
        and all(a['request_binding'][k]==b['request_binding'][k] for k in ('profile_id','source_revision_id','component_id','top_cell','dbu_um')),'Independent paired native requests sharing exact source/profile required')
    return pair


CURRENT_ROUTES_VERSION='selected-eleven-current-routes-stage1-c13-20261006-v1'
CURRENT_ROUTE_STAGES=(
    ('input_matching','pa_input_matching_access',['pa_ch_00.XS1_CQ.MINUS','pa_ch_00.XS1_R1.PLUS0']),
    ('input_access','pa_input_topmetal1_access',['pa_ch_00.XS1_CQ.PLUS','pa_ch_00.input_access.RF_IN']),
    ('stage1_c13','pa_stage1_c13_branches',['pa_ch_00.XS1_C13.PLUS','pa_ch_00.XS1_R1.PLUS0','pa_ch_00.XS1_C13.MINUS','pa_ch_00.XS1_R1.MINUS0']))


def _validate_current_routes(value,parent,ring):
    require('stage2_c13' in parent,'Current routed source requires retained stage-two C13')
    prior=parent['stage2_c13']
    closed(value,'current_routes',('version','artifact_id','parent_artifact_id','source_binding','stages','access_terminals',
        'source_layers','bounds_dbu','coordinate_frame','parent_transform','verification','physical_qualified','rf_qualified',
        'adopted','native_connectivity_established','complete_pa_connected'))
    require(value['version']==CURRENT_ROUTES_VERSION and value['parent_artifact_id']==prior['artifact_id']
        and same(value['source_binding'],parent['source_binding']) and value['coordinate_frame']==parent['coordinate_frame']
        and value['parent_transform'] is None and same(value['verification'],DEVELOPMENT_VERIFICATION)
        and same(value['source_layers'],parent['source_layers'])
        and all(value[k] is False for k in ('physical_qualified','rf_qualified','adopted','native_connectivity_established','complete_pa_connected')),
        'Exact current routed source identity and unqualified scope required')
    require(isinstance(value['stages'],list) and len(value['stages'])==3,'Exactly three current routed source cells required')
    historical=[parent['first_interstage'],parent['second_interstage'],prior]
    artifacts={parent[k] for k in ('artifact_id','ancestor_development_artifact_id','selected_candidate_id','source_geometry_artifact_id')}
    artifacts.update(p['artifact_id'] for p in historical)
    identities={k:{p['parent_native_binding'][k] for p in historical} for k in ('request_id','attempt_id','nonce')}
    ids={p['id'] for r in parent['interconnect']+[v['route'] for v in historical] for p in r['polygons']}
    layers={(r['layer'],r['datatype']) for r in parent['source_layers']}
    points=[[prior['bounds_dbu'][0],prior['bounds_dbu'][1]],[prior['bounds_dbu'][2],prior['bounds_dbu'][3]]]
    ancestor=prior['artifact_id']
    for stage,(kind,cell,terminals) in zip(value['stages'],CURRENT_ROUTE_STAGES):
        closed(stage,'current_routes.stage',('kind','artifact_id','parent_artifact_id','parent_native_binding','terminal_ids','route'))
        identifier(stage['artifact_id'],'current stage artifact')
        require(stage['kind']==kind and stage['artifact_id'] not in artifacts and stage['parent_artifact_id']==ancestor
            and stage['terminal_ids']==terminals,'Exact ordered current source lineage/endpoints required')
        artifacts.add(stage['artifact_id']);b=stage['parent_native_binding']
        closed(b,'current_routes.native_binding',('request_id','attempt_id','nonce','profile_id','source_revision_id','geometry_artifact_id','component_id','top_cell','dbu_um'))
        require(all(text(b[k]) and len(b[k])<=256 for k in b if k!='dbu_um')
            and b['geometry_artifact_id']==ancestor and b['component_id']=='pa_ch_00' and b['top_cell']=='TWO_CE_UNROUTED'
            and b['source_revision_id']==parent['source_binding']['design_revision_id'] and type(b['dbu_um']) in (int,float) and b['dbu_um']==.001
            and b['profile_id']==prior['parent_native_binding']['profile_id']
            and all(b[k] not in identities[k] for k in identities),'Exact independent ancestor native identities required')
        for k in identities:identities[k].add(b[k])
        ancestor=stage['artifact_id'];route=stage['route']
        closed(route,'current_routes.route',('id','source_kind','polygons','texts'))
        require(route['id']==cell and route['source_kind']==kind and route['texts']==[]
            and isinstance(route['polygons'],list) and 1<=len(route['polygons'])<=10000,'Exact complete owned current route required')
        for p in route['polygons']:
            closed(p,'current_routes.polygon',('id','layer','datatype','hull_dbu','holes_dbu'))
            require(text(p['id']) and p['id'] not in ids and type(p['layer']) is int and type(p['datatype']) is int
                and (p['layer'],p['datatype']) in layers and p['datatype']==0
                and p['layer'] in (8,10,30,50,67,126,19,29,49,66,125),'Exact current BEOL polygon identity required')
            ids.add(p['id']);ring(p['hull_dbu']);points+=p['hull_dbu']
            require(isinstance(p['holes_dbu'],list) and len(p['holes_dbu'])<=10000,'Bounded current route holes required')
            for hole in p['holes_dbu']:ring(hole);points+=hole
    require(value['artifact_id']==ancestor,'Current source artifact must be the final stage-one C13')
    require(isinstance(value['access_terminals'],list) and len(value['access_terminals'])==1,'One actual RF_IN finite face required')
    pin=value['access_terminals'][0]
    closed(pin,'current_routes.RF_IN',('id','layer','gds_layer','datatype','polygon_dbu','net','is_wave_port'))
    require(pin['id']=='pa_ch_00.input_access.RF_IN' and pin['layer']=='TopMetal1' and type(pin['gds_layer']) is int
        and pin['gds_layer']==126 and type(pin['datatype']) is int and pin['datatype']==0
        and pin['net']=='RF_IN' and pin['is_wave_port'] is False,'Finite RF_IN source face is not a wave port')
    ring(pin['polygon_dbu']);points+=pin['polygon_dbu']
    def rectangle(points):
        require(len(points)==4,'Exact straight input-access rectangle required')
        xs={p[0] for p in points};ys={p[1] for p in points}
        require(len(xs)==2 and len(ys)==2 and {tuple(p) for p in points}=={(x,y) for x in xs for y in ys},'Finite rectangular input-access support required')
        return [min(xs),min(ys),max(xs),max(ys)]
    wires=value['stages'][1]['route']['polygons']
    require(len(wires)==1 and wires[0]['layer']==126 and wires[0]['holes_dbu']==[],'One exact straight TopMetal1 access conductor required')
    a=rectangle(pin['polygon_dbu']);b=rectangle(wires[0]['hull_dbu'])
    require(a[0]>=b[0] and a[1]>=b[1] and a[2]<=b[2] and a[3]<=b[3],'Whole RF_IN finite face must remain on its actual access conductor')
    bounds=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
    res=parent['reservation_bounds_um']
    require(same(value['bounds_dbu'],bounds) and bounds[0]>=0 and bounds[1]>=0
        and bounds[2]*parent['dbu_um']<=res[2]-res[0]+1e-9 and bounds[3]*parent['dbu_um']<=res[3]-res[1]+1e-9,
        'Complete current source bounds and unchanged reservation required')
