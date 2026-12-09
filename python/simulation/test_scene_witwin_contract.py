"""Independent browser admission against retained actual Channel/RayD jobs."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT=Path(__file__).resolve().parents[2]
CASES=[('house','b43d8eb4b6eb40bfb6097f8bfe19efd5'),('city','f55dd13063d64320bfc8ee51890d6b99')]
SCRIPT=r"""
const fs=require('fs'),vm=require('vm'),crypto=require('crypto');
const input=JSON.parse(fs.readFileSync(0,'utf8')),context={console,Math,JSON,Number,Array,Object,Set,Map,TextEncoder,TextDecoder,Uint8Array,structuredClone};
context.window=context;context.globalThis=context;vm.createContext(context);
for(const name of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js','scene-witwin-contract.js'])
 vm.runInContext(fs.readFileSync(input.root+'/python/simulation/static/'+name,'utf8'),context);
const raw=fs.readFileSync(input.root+'/python/simulation/static/scenes/retained-v1/'+input.preset+'-reference.json');
context.sourceText=raw.toString();context.hash=crypto.createHash('sha256').update(raw).digest('hex');
context.fixtureText=fs.readFileSync(input.root+'/research/artifacts/witwin-coverage-20260909/'+input.preset+'/'+input.id+'/result.json','utf8');
vm.runInContext(`
const source=JSON.parse(sourceText),fixture=JSON.parse(fixtureText),validate=MetaClawWiTwinContract.validateResult;
const admitted=validate(fixture,fixture.request,source,hash);
if(admitted.best.id!==fixture.best.id)throw Error('Wrong admitted winner');
const mutations=[
 ['wrongengine',d=>d.solverId='sionna'],
 ['false_native_RIS',d=>d.evidence.nativeProgrammableRis=true],
 ['wronggeometry',d=>d.binding.geometrySourceSha256='0'.repeat(64)],
 ['changedplacement',d=>d.scene.houseDefinition.ris.positionM[0]+=.01],
 ['wrongfrequency',d=>d.scene.frequencyHz=77e9],
 ['receiverorder',d=>d.scene.receiversM.reverse()],
 ['native_baseline_coefficient',d=>{const row=d.audit.baselineCoefficients.find(row=>row.length);row[0][0]+=.01;}],
 ['invented_power',d=>d.baseline.receivedPowerDbm[0]+=10],
 ['false_material',d=>d.materials[Object.keys(d.materials)[0]].relativePermittivity+=1],
 ['phase_weights',d=>d.candidates[0].phaseDesign.phaseProfileRad[0][0][0]+=.1],
 ['global_phase',d=>d.candidates[0].phaseOffsetRad+=.1],
 ['leg_coefficients',d=>{const row=d.audit.candidates[0].outgoingCoefficients.find(row=>row.some(v=>v));const c=row.find(v=>v);c[0]+=.01;}],
 ['no_path_mask',d=>{const row=d.audit.candidates[0].outgoingCoefficients.find(row=>row.some(v=>v===null));row[row.indexOf(null)]=[1,0];}],
 ['zone_statistics',d=>d.candidates[0].zoneStatistics.fullGrid.meanDbm+=1],
 ['native_RIS_path_label',d=>d.candidates[0].targetPaths.paths.find(p=>p.type==='ris').native=true],
 ['wrong_display_path',d=>d.candidates[0].targetPaths.paths.find(p=>p.type==='ris').pointsM[1][0]+=.01],
 ['forged_winner',d=>d.best=d.baseline],
 ['fake_improvement',d=>d.improvementDb=1000],
];
for(const [name,mutate]of mutations){let rejected=false;const data=JSON.parse(fixtureText);mutate(data);try{validate(data,data.request,source,hash);}catch(error){rejected=true;}if(!rejected)throw Error('Mutation admitted: '+name);}
console.log(JSON.stringify({accepted:1,rejected:mutations.length,preset:fixture.scene.scenePreset}));
`,context);
"""


@pytest.mark.parametrize('preset,identifier',CASES)
def test_actual_native_fixture_and_mutations(preset,identifier):
    node=shutil.which('node')
    assert node,'Node is required for independent browser admission'
    completed=subprocess.run([node,'-e',SCRIPT],input=json.dumps({'root':str(ROOT),'preset':preset,'id':identifier}),
                             text=True,capture_output=True,timeout=120)
    assert completed.returncode==0,completed.stdout+completed.stderr
    result=json.loads(completed.stdout.strip().splitlines()[-1])
    assert result['accepted']==1 and result['rejected']==18


# --- Penetration-baseline software fixture -----------------------------------
# Derived from the retained native WiTwin house job by replacing its native
# specular baseline with the declared analytical wall-penetration model. This is
# a SOFTWARE fixture for browser admission: the native LOS legs and RIS
# contributions are retained data, the baseline is analytical, and no new native
# execution or measurement is claimed.

def penetration_software_fixture():
    import copy
    import hashlib
    import math
    import numpy as np
    from metaclaw_core import wall_penetration
    from metaclaw_solvers.sionna_ris import house_scene
    from metaclaw_solvers.sionna_ris.house_configuration import effective_definition
    from metaclaw_solvers.witwin_ris.worker import power_summary, request_contract
    retained=json.loads((ROOT/'research/artifacts/witwin-coverage-20260909/house/b43d8eb4b6eb40bfb6097f8bfe19efd5/result.json').read_text(encoding='utf-8'))
    base=json.loads((ROOT/'python/simulation/static/scenes/retained-v1/house-reference.json').read_text(encoding='utf-8'))
    request=request_contract({**retained['request'],'baselineModel':'wall_penetration_v1'})
    source=effective_definition(request,house_scene.validate_source(copy.deepcopy(base)))
    model=house_scene.description(request,source)
    boxes=house_scene.geometry_boxes(source)
    rxs=model['receiversM'];tx=model['transmitter']['positionM'];target=model['targetReceiverIndex']
    assert rxs==retained['scene']['receiversM']
    penetration=wall_penetration.design(source,rxs,boxes=boxes)
    penetration['nativeLosAudit']={'schema':'metaclaw.penetration-native-los-audit/1','comparedReceivers':0,'maxAmplitudeRelativeError':0.,'maxPhaseErrorRad':0.,
        'amplitudeRelativeTolerance':1e-4,'phaseAbsoluteToleranceRad':.002,'scope':'software fixture; no native depth-0 trace was run'}
    channel=np.asarray([complex(*v) for v in penetration['channel']]);counts=(np.abs(channel)>0).astype(int)
    power=model['transmitter']['powerDbm']
    def record(label,values,valid,hybrid,paths,analytical):
        gain=np.abs(values)**2;powers=[float(power+10*math.log10(v)) if v>0 else None for v in gain]
        zone=model['bathroomReceiverIndices']
        status=['analytical_penetration' if c else 'no_analytical_path' for c in valid] if analytical else [('hybrid_path' if v>0 else ('hybrid_zero_power' if c else 'no_native_path')) for v,c in zip(gain,valid)]
        return {'id':label,'channel':[[float(z.real),float(z.imag)] for z in values],'pathGainLinear':gain.tolist(),'receivedPowerDbm':powers,'validPathCounts':[int(c) for c in valid],
                'receiverStatus':status,'objectiveDbm':powers[target],'objectiveGainLinear':float(gain[target]),'objectiveReceiverIndices':[target],'weakReceiverCount':1,'seconds':.5,'targetPaths':paths,
                'zoneStatistics':{'bathroom':power_summary(powers,zone),'weakZone':power_summary(powers,zone),'fullGrid':power_summary(powers,list(range(len(powers))))}}
    path=penetration['paths'][target];coefficient=channel[target]
    displayed=[] if counts[target]==0 else [{'type':'transmission','native':False,'source':'analytical_wall_penetration_v1','pointsM':[tx,rxs[target]],'bounceCount':0,'wallSegments':path['wallSegments'],
        'coefficientComplex':[float(coefficient.real),float(coefficient.imag)],'pathGainLinear':float(abs(coefficient)**2),'delaySeconds':math.dist(tx,rxs[target])/299792458.,
        'excessLossDb':penetration['excessLossDb'][target],'status':path['status']}]
    baseline_paths={'schema':'metaclaw.analytical-penetration-paths/1','source':'analytical_wall_penetration_v1','receiverIndex':target,'totalValidPathCount':int(counts[target]),'displayedPathCount':len(displayed),'truncated':False,'paths':displayed}
    baseline=record('baseline',channel,counts,False,baseline_paths,True)
    old=retained['candidates'][0]
    ris=np.asarray([complex(*v) for v in old['componentChannels']['ris']])
    accepted=np.asarray(old['validPathCounts'])-np.asarray(retained['baseline']['validPathCounts'])
    combined=channel+ris
    ris_paths=[p for p in old['targetPaths']['paths'] if p['type']=='ris']
    evidence={'schema':'metaclaw.witwin-hybrid-paths/1','source':'native_rt_plus_ideal_scalar_aperture','receiverIndex':target,'totalValidPathCount':int(accepted[target]+counts[target]),
              'displayedPathCount':len(displayed)+len(ris_paths),'truncated':bool(accepted[target]>24),'paths':displayed+ris_paths}
    candidate=record('candidate-001',combined,counts+accepted,True,evidence,False)
    candidate.update(status='evaluated',placement=old['placement'],phaseDesign=old['phaseDesign'],risSizeM=old['risSizeM'],phaseOffsetRad=old['phaseOffsetRad'],apertureModel=old['apertureModel'],
                     improvementDb=(candidate['objectiveDbm']-baseline['objectiveDbm']) if candidate['objectiveDbm'] is not None and baseline['objectiveDbm'] is not None else None,
                     componentChannels={'nonRis':baseline['channel'],'ris':old['componentChannels']['ris']})
    # The retained global offset aligned the RIS channel with the native specular baseline; the
    # analytical baseline has a different argument, so realign exactly as the worker would.
    from metaclaw_solvers.witwin_ris import aperture
    raw=ris*np.exp(-1j*old['phaseOffsetRad']);offset=aperture.align_global_phase(channel[target],raw[target]);ris=raw*np.exp(1j*offset)
    combined=channel+ris
    scale=np.exp(1j*(offset-old['phaseOffsetRad']))
    ris_paths=[dict(p,coefficientComplex=[float((complex(*p['coefficientComplex'])*scale).real),float((complex(*p['coefficientComplex'])*scale).imag)]) for p in ris_paths]
    evidence['paths']=displayed+ris_paths
    candidate=record('candidate-001',combined,counts+accepted,True,evidence,False)
    design=dict(old['phaseDesign'],globalOffsetRad=offset,globalAlignment=dict(old['phaseDesign']['globalAlignment'],baselineTargetChannel=[float(channel[target].real),float(channel[target].imag)]))
    candidate.update(status='evaluated',placement=old['placement'],phaseDesign=design,risSizeM=old['risSizeM'],phaseOffsetRad=offset,apertureModel=old['apertureModel'],
                     improvementDb=(candidate['objectiveDbm']-baseline['objectiveDbm']) if candidate['objectiveDbm'] is not None and baseline['objectiveDbm'] is not None else None,
                     componentChannels={'nonRis':baseline['channel'],'ris':[[float(z.real),float(z.imag)] for z in ris]})
    best=candidate if candidate['objectiveGainLinear']>baseline['objectiveGainLinear'] else baseline
    scene=copy.deepcopy(retained['scene']);scene['houseDefinition']=source;scene['solver']={'method':'Analytical straight wall penetration plus WiTwin native LOS legs','maxReflectionDepth':0,'los':True,'reflection':False,'diffraction':False,
        'transmission':'analytical_wall_penetration_v1','scattering':False,'ris':'analytical scalar aperture from native LOS legs','baselineModel':'wall_penetration_v1'}
    audit=copy.deepcopy(retained['audit']);audit['baselineCoefficients']=[[[float(z.real),float(z.imag)]] if c else [] for z,c in zip(channel,counts)];audit['baselineCoefficientsSource']='analytical_wall_penetration_v1'
    result={**copy.deepcopy(retained),'request':request,'evidenceModel':'native_los_plus_analytical_wall_and_ris','scene':scene,'audit':audit,'baseline':baseline,'candidates':[candidate],'best':copy.deepcopy(best),
            'pathEvidence':{'baseline':baseline['targetPaths']['paths'],'metasurface':best['targetPaths']['paths']},
            'improvementDb':(best['objectiveDbm']-baseline['objectiveDbm']) if best['objectiveDbm'] is not None and baseline['objectiveDbm'] is not None else None,
            'receiverImprovementDb':[(b-a) if a is not None and b is not None else None for a,b in zip(baseline['receivedPowerDbm'],best['receivedPowerDbm'])],
            'newlyReachableReceiverIndices':[i for i,(a,b) in enumerate(zip(baseline['receivedPowerDbm'],best['receivedPowerDbm'])) if a is None and b is not None],
            'lostReceiverIndices':[i for i,(a,b) in enumerate(zip(baseline['receivedPowerDbm'],best['receivedPowerDbm'])) if a is not None and b is None],
            'wallPenetration':penetration}
    result['evidence']=dict(retained['evidence'],nativeBaseline=False,analyticalWallPenetration=True,nativeWallTransmission=False,nativeLosVisibility=True)
    result['binding']=dict(retained['binding'],sourceSha256={**retained['binding']['sourceSha256'],'wall_penetration.py':hashlib.sha256(Path(wall_penetration.__file__).read_bytes()).hexdigest()})
    result['limitations']=list(retained['limitations']);result['limitations'][0]='Indoor baseline uses explicit coherent analytical slab transmission; native WiTwin tracing is LOS only, with no ordinary reflections.'
    return result,base,retained['binding']['geometrySourceSha256']


PENETRATION_SCRIPT=r"""
const fs=require('fs'),vm=require('vm');
const input=JSON.parse(fs.readFileSync(0,'utf8')),context={console,Math,JSON,Number,Array,Object,Set,Map,TextEncoder,TextDecoder,Uint8Array,structuredClone};
context.window=context;context.globalThis=context;vm.createContext(context);
for(const name of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js','scene-house-penetration.js','scene-witwin-contract.js'])
 vm.runInContext(fs.readFileSync(input.root+'/python/simulation/static/'+name,'utf8'),context);
context.fixtureText=fs.readFileSync(input.fixture,'utf8');
vm.runInContext(`
const {result:fixture,base,hash}=JSON.parse(fixtureText),validate=MetaClawWiTwinContract.validateResult;
const admitted=validate(fixture,fixture.request,base,hash);
if(admitted.best.id!==fixture.best.id)throw Error('Wrong admitted winner');
if(admitted.baseline.receiverStatus.some(s=>!['analytical_penetration','no_analytical_path'].includes(s)))throw Error('baseline status not analytical');
const mutations=[
 ['native_baseline_claim',d=>{d.evidence.nativeBaseline=true;}],
 ['relabelled_specular_model',d=>{d.evidenceModel='native_rt_plus_ideal_scalar_aperture';}],
 ['request_without_penetration',d=>{delete d.request.baselineModel;}],
 ['invented_penetration_channel',d=>{const i=d.wallPenetration.status.indexOf('penetration');d.wallPenetration.channel[i][0]*=1.01;}],
 ['invented_baseline_coefficient',d=>{const row=d.audit.baselineCoefficients.find(r=>r.length);row[0][0]*=1.01;}],
 ['hidden_blocked_receiver',d=>{const i=d.wallPenetration.status.indexOf('outside_slab_model');d.wallPenetration.status[i]='clear';}],
 ['wrong_wall_segment',d=>{d.baseline.targetPaths.paths[0].wallSegments[0].thicknessM+=.01;}],
 ['native_label_on_analytical_path',d=>{d.baseline.targetPaths.paths[0].native=true;}],
 ['missing_los_audit',d=>{delete d.wallPenetration.nativeLosAudit;}],
 ['loosened_los_audit',d=>{d.wallPenetration.nativeLosAudit.amplitudeRelativeTolerance=1;}],
 ['missing_penetration_source_hash',d=>{delete d.binding.sourceSha256['wall_penetration.py'];}],
 ['reflections_claimed',d=>{d.scene.solver.maxReflectionDepth=2;d.scene.solver.reflection=true;}],
 ['forged_material',d=>{d.wallPenetration.materials.itu_plasterboard.relativePermittivity+=1;}],
 ['forged_winner',d=>{d.best=d.baseline;}],
];
for(const [name,mutate]of mutations){let rejected=false;const data=JSON.parse(JSON.stringify(fixture));mutate(data);try{validate(data,data.request,base,hash);}catch(error){rejected=true;}if(!rejected)throw Error('Mutation admitted: '+name);}
console.log(JSON.stringify({accepted:1,rejected:mutations.length,penetrationTarget:admitted.baseline.receiverStatus[fixture.scene.targetReceiverIndex]}));
`,context);
"""


def test_penetration_baseline_software_fixture_admits_and_rejects_relabelling(tmp_path):
    result,base,digest=penetration_software_fixture()
    assert result['baseline']['receiverStatus'][result['scene']['targetReceiverIndex']]=='analytical_penetration'
    assert result['baseline']['objectiveDbm']<-100  # 0.12 m ITU plasterboard at 60 GHz is strongly attenuating
    fixture=tmp_path/'penetration-fixture.json'
    fixture.write_text(json.dumps({'result':result,'base':base,'hash':digest}),encoding='utf-8')
    completed=subprocess.run([shutil.which('node'),'-e',PENETRATION_SCRIPT],input=json.dumps({'root':str(ROOT),'fixture':str(fixture)}),text=True,capture_output=True,timeout=120)
    assert completed.returncode==0,completed.stdout+completed.stderr
    summary=json.loads(completed.stdout.strip().splitlines()[-1])
    assert summary=={'accepted':1,'rejected':14,'penetrationTarget':'analytical_penetration'}
