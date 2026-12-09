"""Original T1 contract/deck/metric oracle, no native or model launches."""
import copy, itertools, json, math, random, subprocess, sys, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core import rfic_circuit_t1_contract as c
from metaclaw_solvers.rfic_amplifier import circuit_t1 as ct
from metaclaw_solvers.rfic_amplifier import study60
driver=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
requests=[];expected=[];labels=[]
def case(label,request,operation):
    labels.append(label);requests.append(request)
    try: expected.append(dict(ok=operation()))
    except (ValueError,KeyError,TypeError) as e:expected.append(dict(error=str(e)))
identity=dict(contract_revision=c.CONTRACT_REVISION,model_revision=c.MODEL_REVISION,ngspice_version='ngspice-47',ngspice_executable='C:/tools/ngspice.exe',study60_schema=study60.SCHEMA,proposal_bounds={k:list(v) for k,v in study60.PROPOSAL_BOUNDS.items()})
snapshot=dict(directory='snapshot',comparison='direct_byte_equality',maximum_bytes=c.SNAPSHOT_MAX_BYTES,sources=['src/t1.rs'],models=['ngspice/cornerHBT.lib'])
campaigns=[]
for arm,timeout in itertools.product(c.ARMS,[1,90,120,180,600]):
    kw=dict(arm=arm,campaign_id=f'{c.ARM_PREFIX[arm]}_fixture',pair_id='pair_fixture',created_at='2026-10-13T00:00:00.000Z',source_identity=identity,snapshot=snapshot,model='gemma4:e4b',endpoint='http://127.0.0.1:11434',native_timeout_seconds=timeout)
    case(f'campaign-{arm}-{timeout}',dict(op='campaign',input=kw),lambda:c.new_campaign(**kw))
    if timeout==120:campaigns.append(c.new_campaign(**kw))
for value in campaigns:
    case('budget-'+value['arm'],dict(op='budget',input=value),lambda:c.budget_arithmetic(value))
    for path,replacement in [(['native','attempt_limit'],39),(['controls',0,'scale'],10.0),(['model_boundary','fixed_fixtures','R1_ohm'],5000),(['created_at'],'2026-02-30T00:00:00.000Z'),(['id'],c.ARM_PREFIX[value['arm']]+'_r01_alias'),(['snapshot','sources'],['../foreign.rs']),(['snapshot','models'],['m','m']),(['source_identity','ngspice_executable'],'relative.exe'),(['allocation','total_seconds'],9999)]:
        bad=copy.deepcopy(value);v=bad
        for p in path[:-1]:v=v[p]
        v[path[-1]]=replacement
        case('reject-campaign-'+'.'.join(map(str,path)),dict(op='validate_campaign',input=bad),lambda:(c.validate_campaign(bad),True)[1])
points=[dict(zip(c.CONTROL_NAMES,p)) for p in itertools.product([0,40,70],[0,46,80],[0,20,30],[0,10,20])]
for i,point in enumerate(points):
    case(f'fixture-{i}',dict(op='fixture',indices=point),lambda:ct.trial_fixture(point))
    case(f'deck-{i}',dict(op='deck',indices=point),lambda:ct.trial_deck(point))
rng=random.Random(9027);networks=[]
for index in range(24):
    networks.append([[[complex(rng.uniform(-.8,.8),rng.uniform(-.8,.8)),complex(rng.uniform(-.08,.08),rng.uniform(-.08,.08))],[complex(rng.uniform(-7,7),rng.uniform(-7,7)),complex(rng.uniform(-.8,.8),rng.uniform(-.8,.8))]] for _ in c.FREQUENCIES_HZ])
networks += [[[[0j,0j],[0j,0j]] for _ in c.FREQUENCIES_HZ],[[[.1+0j,0j],[4+0j,.1+0j]] for _ in c.FREQUENCIES_HZ]]
trials=[]
for i,s in enumerate(networks):
    pdc=.02+i*.001;transport=ct.complex_transport(s)
    m=ct.metrics_from_network(s,pdc,c.TARGETS)
    case(f'metrics-{i}',dict(op='metrics',S=transport,pdc=pdc),lambda:m)
    case(f'recheck-{i}',dict(op='recheck',input=m),lambda:c.recheck_metrics(m))
    candidate='t1ado_b00';indices=c.BASELINE_INDICES
    status=c.classify_outcome([],m);eligible=status=='completed'
    t=dict(schema=c.TRIAL_SCHEMA,id=c.trial_id(candidate,1,1),campaign_id='t1ado_fixture',arm='ado',candidate_id=candidate,sequence=1,attempt=1,status=status,indices=indices,point=c.point_from_indices(indices),point_key=c.point_key(indices),run_directory='trials/'+c.trial_id(candidate,1,1),attribution=dict(plan='fixed_protocol',point='fixed_protocol',model_execution_id=None),fidelity_tier=c.FIDELITY_TIER,reserved_at='2026-10-13T00:00:00.000Z',search_incumbent_trial_id=None,purpose='fixed_point',finished_at='2026-10-13T00:00:01.000Z',charged=True,native={},dc=dict(model_limit_violations=[],Pdc_total_W=pdc),metrics=m,S=transport,frequencies_Hz=list(c.FREQUENCIES_HZ),eligible=eligible,feasible=bool(eligible and m['feasible']),rank=list(c.rank(m)) if eligible else None,error=None,recovered_from_retained=False)
    trials.append(t)
    case(f'trial-{i}',dict(op='trial',input=t),lambda:(c.validate_trial(t),True)[1])
for path,replacement in [(['arm'],'control'),(['charged'],False),(['rank'],None),(['metrics','feasible'],True),(['metrics','worst_s11_dB'],-100.0),(['S',0,0,0,'re'],0),(['frequencies_Hz'],list(c.BAND_HZ)),(['dc','Pdc_total_W'],1.),(['dc','model_limit_violations'],['invalid']),(['attribution','model_execution_id'],'foreign'),(['sequence'],True),(['point','vcc_v'],1.49),(['run_directory'],'trials/foreign')]:
    t=copy.deepcopy(trials[0]);v=t
    for p in path[:-1]:v=v[p]
    v[path[-1]]=replacement
    case('reject-trial-'+'.'.join(map(str,path)),dict(op='trial',input=t),lambda:(c.validate_trial(t),True)[1])
for status in c.TRIAL_STATUSES:
    if status in c.MEASURED_STATUSES:continue
    t=copy.deepcopy(trials[0]);t['status']=status
    if status=='reserved':
        for k in c.TRIAL_TERMINAL_KEYS:t.pop(k)
    else:
        for k in ['dc','metrics','S','frequencies_Hz','rank']:t[k]=None
        t.update(eligible=False,feasible=False,error=dict(type='Fixture',message='inert software result'),charged=status!='not_launched',native={} if status!='not_launched' else None)
    case('terminal-'+status,dict(op='trial',input=t),lambda:(c.validate_trial(t),True)[1])
for text in ['gmin stepping failed','source stepping failed','iteration limit reached','doAnalyses:','unknown model; source stepping failed','simulation interrupted','normal output']:
    expected_log='fatal' if any(x in text for x in ct.FATAL_TOKENS) else 'native_nonconvergence' if any(x in text for x in ct.CONVERGENCE_TOKENS) else 'fatal'
    case('log-'+text,dict(op='log',text=text),lambda:expected_log)
# Public batch and comparison records: independent gate/count mutations.
t=trials[0]
b=dict(schema=c.BATCH_SCHEMA,id=t['candidate_id']+'_batch',candidate_id=t['candidate_id'],campaign_id=t['campaign_id'],arm='ado',status='completed_feasible' if t['feasible'] else 'completed_infeasible',eligible=True,metrics=dict(feasible=t['feasible'],best_trial_id=t['id'],rank=t['rank'],summary=t['metrics']),trial_ids=[t['id']],charged_attempts=1,result_trials=1,cache_hits=0,skip_bounds=0,interrupted_attempts=0,not_launched_attempts=0,nonconvergent_attempts=0,attempt_cap=1,unspent_attempts=0,incumbent_before=None,incumbent_after=t['id'],compass=None,attribution=t['attribution'],fidelity_tier=c.FIDELITY_TIER)
case('fixed-batch',dict(op='batch',input=b),lambda:(c.validate_batch(b),True)[1])
for key,value in [('charged_attempts',2),('result_trials',0),('nonconvergent_attempts',2),('unspent_attempts',1),('incumbent_before','foreign'),('trial_ids',[t['id'],t['id']])]:
    bad=copy.deepcopy(b);bad[key]=value
    case('reject-batch-'+key,dict(op='batch',input=bad),lambda:(c.validate_batch(bad),True)[1])
comparison=dict(schema=c.COMPARISON_SCHEMA,status='completed',pair_id='pair_fixture',created_at='2026-10-13T00:00:00.000Z',arms={},protocol={},curve=[],primary_endpoint=dict(gates={k:True for k in c.COMPARISON_GATES},evaluable=True,failed_gates=[],verdict='tie'),diagnostics={},tolerances=c.TOLERANCES,replays={},final_verification={},claims=dict(physical_qualification='not_started',agent_benefit='not_claimed_single_pair',t1_conditional_result='tie'),scope='inert contract fixture')
case('comparison',dict(op='comparison',input=comparison),lambda:(c.validate_comparison(comparison),True)[1])
for gate in c.COMPARISON_GATES:
    bad=copy.deepcopy(comparison);bad['primary_endpoint']['gates'][gate]=False
    case('reject-comparison-'+gate,dict(op='comparison',input=bad),lambda:(c.validate_comparison(bad),True)[1])
def write(name,value): (out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
write('REQUEST.json',requests);write('ORIGINAL.json',expected)
result=dict(schema='metaclaw.rust-t1-original-core/1',passed=False,cases=len(requests),refusals=sum('error'in x for x in expected),native_calls=0,model_calls=0,absolute_relative_metric_tolerance=1e-12,exact_decks=True,failures=[])
try:
    process=subprocess.run([str(driver)],input=json.dumps(requests,allow_nan=False).encode(),capture_output=True,timeout=60,check=True)
    actual=json.loads(process.stdout);write('RUST.json',actual)
    counts={'floats':0,'max_absolute':0.,'max_scaled':0.}
    def compare(a,b,path,approx):
        if isinstance(a,float):
            assert type(b) in (int,float),path
            delta=abs(a-b);scaled=delta/max(1.,abs(a),abs(b));counts['floats']+=1;counts['max_absolute']=max(counts['max_absolute'],delta);counts['max_scaled']=max(counts['max_scaled'],scaled)
            assert scaled<=1e-12 if approx else a==b,(path,a,b)
        elif isinstance(a,dict):
            assert isinstance(b,dict) and a.keys()==b.keys(),path
            for k in a:compare(a[k],b[k],path+'.'+k,approx)
        elif isinstance(a,(list,tuple)):
            assert isinstance(b,list) and len(a)==len(b),path
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,f'{path}[{i}]',approx)
        else:assert a==b,(path,a,b)
    assert len(actual)==len(expected)
    for label,request,a,b in zip(labels,requests,expected,actual):
        try:
            if 'error'in a:assert 'error'in b,(label,'unexpected admission')
            else:compare(a,b,label,request['op'] in ['metrics','recheck'])
        except AssertionError as e:result['failures'].append(str(e)[:1000])
    result.update(counts);result['passed']=not result['failures']
except Exception as e:result['failures'].append(str(e));(out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
write('RESULT.json',result);print(json.dumps(result));sys.exit(0 if result['passed'] else 1)
