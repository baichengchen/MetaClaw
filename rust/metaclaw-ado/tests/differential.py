"""Actual original Python decisions vs compiled Rust; software only, no providers."""
from pathlib import Path
import argparse,copy,datetime,json,random,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'python'))
from metaclaw_core.ado.bounded_campaign import selection,scoring,state,evidence

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--driver',type=Path,default=ROOT/'tmp/rust-target/debug/examples/decisions.exe');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    rng=random.Random(1042);cases=[];expected=[];groups={}
    def add(group,request,answer):
        groups[group]=groups.get(group,0)+1;cases.append(request);expected.append(answer)
    for n in range(70):
        items=[dict(experiment_id=f'e{i:03}',diversity_class=f'k{i%5}',summary=f'Physical legal edit {i}',mask_key=f'm1:{i}',heuristic_rank=rng.choice([None,0,1,10,400]),region_ids=[f'r{i%3}'],influence=rng.choice([None,'low','high','unknown'])) for i in range(rng.randrange(1,80))]
        effects={'c0':{},'c1':{},'c2':{}}
        for owner in effects:
            for e in rng.sample(items,min(4,len(items))):effects[owner][e['experiment_id']]={'diversity_class':e['diversity_class'],'delta_objective':rng.choice([-4.1,-1.0,-0.0,0.0,.5,4.4])}
        evaluated={e['mask_key']:f'old{i}' for i,e in enumerate(rng.sample(items,min(3,len(items))))}
        parent={'candidate_id':'c0','mask_key':'m1:0'};st={'edit_effects':effects,'evaluated_masks':evaluated};maximum=rng.randrange(0,26)
        cleaned=selection.validate_experiments(items,maximum=4096)
        legal,excluded=selection.exclude_duplicates(cleaned,st,parent);shown,omitted=selection.shortlist(legal,maximum)
        add('catalogue_selection',dict(op='selection',experiments=items,effects=effects,evaluated=evaluated,parent_id='c0',parent_mask='m1:0',maximum=maximum),dict(legal=legal,excluded=excluded,shown=shown,omitted=omitted,choice=selection.deterministic_choice(st,parent,legal) if legal else None))
    for n in range(70):
        samples=[[f*1000000,rng.randrange(-5000,0)/100] for f in range(2000,2101,2)]
        targets=[{'id':f't{i}','frequency_hz':(2001+12*i)*1000000,'threshold_db':-10-i} for i in range(4)]
        objective={'targets':targets,'sample_tolerance_hz':1000000,'min_improvement_db':.1}
        add('summed_scoring_and_ties',dict(op='score',samples=samples,objective=objective),scoring.score(samples,objective))
    for n in range(50):
        master=rng.randrange(0,2147483648);round_index=rng.randrange(0,4097);attempt=rng.randrange(0,16385)
        add('deterministic_seed',dict(op='seed',master=master,round=round_index,attempt=attempt),selection.attempt_seed(master,round_index,attempt))
    for n in range(35):
        candidates=[dict(candidate_id=f'c{i}',mask_key=f'm{i%7}',status=rng.choice(['evaluated','failed']),objective=rng.choice([0.,2.,2.,4.,5.])) for i in range(15)]
        st={'candidates':{c['candidate_id']:c for c in candidates},'candidate_order':[c['candidate_id'] for c in candidates]};width=rng.randrange(1,5)
        add('beam_duplicate_masks_and_order',dict(op='beam',candidates=candidates,width=width),state.recompute_beam(st,{'search':{'beam_width':width}}))
    ctx={'experiment_ids':['e1','e2'],'ref_ids':['obs:c1','fe:c1:r1:2450000000'],'stale_ids':['old'],'duplicate_ids':['used'],'omitted_ids':['omitted'],'stale_refs':['obs:c0'],'aliases':{'r1':'obs:c1','r2':'fe:c1:r1:2450000000'},'citeable':{'e1':['fe:c1:r1:2450000000000']},'field_required':False}
    # Preserve real canonical field identifier length/meaning rather than invent eligibility.
    ctx['citeable']['e1']=['fe:c1:r1:2450000000']
    base={'experiment_id':'e1','evidence_refs':['r2'],'explanation':'Test measured response at the current parent'}
    variants=[(base,'stop',False),(base,'length',False),(base,'stop',True)]
    for key,values in {'experiment_id':['old','used','omitted','unknown'],'evidence_refs':[[],['r1','obs:c1'],['obs:c0'],['bad'],['r1'],['r1','r2']],'explanation':['','x'*101,' '.join(['word']*13),'bad\nline','bad"quote']}.items():
        for value in values:
            reply=copy.deepcopy(base);reply[key]=value;variants.append((reply,'stop',True if value==['r1'] else False))
    for reply,done,required in variants:
        context={**ctx,'field_required':required};content=json.dumps(reply)
        try:
            refusal=evidence.finish_rejection(done)
            if refusal:raise refusal
            result=evidence.validate_reply(content,**{k:v for k,v in context.items() if k!='stale_refs'},stale_refs=lambda r:r in context['stale_refs'])
            answer={'accepted':result}
        except evidence.ReplyRejected as e:answer={'rejected':e.code}
        add('closed_reply_and_parent_citations',dict(op='reply',content=content,done_reason=done,context=context),answer)
    for extra in ['{"experiment_id":"e1","experiment_id":"e2","evidence_refs":["r1"],"explanation":"ok"}','{"experiment_id":"e1","evidence_refs":["r1"],"explanation":"ok","extra":1}']:
        try:evidence.validate_reply(extra,experiment_ids=ctx['experiment_ids'],ref_ids=ctx['ref_ids'],aliases=ctx['aliases']);raise AssertionError('Original must reject')
        except evidence.ReplyRejected as e:answer={'rejected':e.code}
        add('duplicate_unknown_json_fields',dict(op='reply',content=extra,done_reason='stop',context=ctx),answer)
    (a.output/'inputs.json').write_text(json.dumps(cases),encoding='utf-8')
    (a.output/'original.json').write_text(json.dumps(expected),encoding='utf-8')
    result=subprocess.run([str(a.driver)],input=json.dumps(cases),text=True,capture_output=True,check=True,timeout=30)
    actual=json.loads(result.stdout);(a.output/'rust.json').write_text(result.stdout,encoding='utf-8')
    failure=None
    for i,(got,want) in enumerate(zip(actual,expected,strict=True)):
        if got!={'ok':want}:failure={'index':i,'input':cases[i],'actual':got,'expected':want};break
    receipt={'schema':'metaclaw.ado-pure-differential/1','recorded_at':datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds'),'passed':failure is None,'cases':len(cases),'groups':groups,'failure':failure,'native_jobs':0,'model_calls':0,'oracle':'python/metaclaw_core/ado/bounded_campaign/{selection,scoring,state,evidence}.py'}
    (a.output/'RESULT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2));return int(failure is not None)
if __name__=='__main__':sys.exit(main())
