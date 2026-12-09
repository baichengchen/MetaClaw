"""Synthetic arithmetic fixtures for closed-form admission, not solver evidence."""
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from metaclaw_core.ris_phase import design
from metaclaw_solvers.sionna_ris.house_worker import power_summary
from metaclaw_solvers.sionna_ris.tests.test_house_browser_admission import synthetic_contract


def closed_form_contract():
    result,base,digest=synthetic_contract(request_options={
        'frequencyHz':60e9,'angleLimitDeg':60,'phaseDesign':'closed_form_focus_v1'})
    result['binding']['sourceSha256']['ris_phase.py']='9'*64
    candidate=result['candidates'][0];source=result['scene']['houseDefinition']
    geometric=design(source, candidate['placement'])
    target=result['scene']['targetReceiverIndex'];baseline=result['baseline']
    zero=[[0.,0.] for _ in baseline['channel']]
    baseline['componentChannels']={'nonRis':copy.deepcopy(baseline['channel']),'ris':copy.deepcopy(zero)}
    specular=copy.deepcopy(baseline['targetPaths']['paths'][0])
    rispath=copy.deepcopy(candidate['targetPaths']['paths'][0])
    rispath['cirSlotIndex']=rispath['nativePathIndex']=1
    rispath['pointsM'][1]=geometric['cellPositionsM'][0][0]
    rispath['delaySeconds']=sum(math.dist(a,b) for a,b in zip(rispath['pointsM'],rispath['pointsM'][1:]))/299792458

    def trial(index,offset):
        r=copy.deepcopy(baseline);r['id']=f'candidate-001-phase-{index}'
        r['seconds']=.25;r['nativePathSlots']=2
        z=complex(math.cos(math.pi/2+offset),math.sin(math.pi/2+offset))*1.5e-6
        ris=[[z.real,z.imag] if i else [0.,0.] for i in range(len(r['channel']))]
        r['componentChannels']={'nonRis':copy.deepcopy(baseline['channel']),'ris':ris}
        r['channel']=[[a+x,b+y] for (a,b),(x,y) in zip(baseline['channel'],ris)]
        r['pathGainLinear']=[a*a+b*b for a,b in r['channel']]
        r['receivedPowerDbm']=[20+10*math.log10(g) if g else None for g in r['pathGainLinear']]
        r['objectiveDbm']=r['receivedPowerDbm'][target];r['objectiveGainLinear']=r['pathGainLinear'][target]
        r['validPathCounts']=[2 if i else 0 for i in range(len(r['channel']))]
        r['zoneStatistics']={'bathroom':power_summary(r['receivedPowerDbm'],result['scene']['bathroomReceiverIndices']),
                             'fullGrid':power_summary(r['receivedPowerDbm'],list(range(len(r['channel']))))}
        path=copy.deepcopy(rispath);path['coefficientComplex']=[z.real,z.imag];path['pathGainLinear']=abs(z)**2
        r['targetPaths'].update(paths=[specular,path],totalValidPathCount=2,displayedPathCount=2,
                                pathCountsByType={'los':0,'specular':1,'diffraction':0,'scattering':0,'ris':1})
        r['phaseOffsetRad']=offset
        r['phaseProfileRad']=[[[struct.unpack('f',struct.pack('f',p+offset))[0] for p in row] for row in geometric['phaseProfileRad'][0]]]
        return r

    first,last=trial(0,0.),trial(1,-math.pi/2)
    b=first['componentChannels']['nonRis'][target];g=first['componentChannels']['ris'][target]
    rotated=complex(*g)*complex(math.cos(-math.pi/2),math.sin(-math.pi/2))
    predicted=complex(*b)+rotated
    residual=abs(complex(*last['channel'][target])-predicted)
    geometric.update(globalOffsetRad=-math.pi/2,globalAlignment={
        'schema':'metaclaw.ris-global-phase-alignment/1','globalOffsetRad':-math.pi/2,
        'referenceTrialId':first['id'],'verificationTrialId':last['id'],
        'referenceNonRisChannel':b,'referenceRisChannel':g,
        'predictedTargetChannel':[predicted.real,predicted.imag],
        'verifiedTargetChannel':last['channel'][target],'degenerateReason':None,'verified':True,
        'coefficientRotationRelativeTolerance':.002,'coefficientRotationAbsoluteTolerance':1e-12,
        'maxCoefficientRotationError':residual,'maxChannelRotationError':residual})
    keep={key:candidate[key] for key in ('id','status','placement','risSizeM')}
    candidate.update(last,**keep,seconds=.5,phaseTrials=[first,last],phaseDesign=geometric,
                     improvementDb=last['objectiveDbm']-baseline['objectiveDbm'])
    result['best']=copy.deepcopy(candidate);result['improvementDb']=candidate['improvementDb']
    result['receiverImprovementDb']=[b-a if a is not None and b is not None else None for a,b in zip(baseline['receivedPowerDbm'],candidate['receivedPowerDbm'])]
    result['pathEvidence']['metasurface']=copy.deepcopy(candidate['targetPaths']['paths'])
    return result,base,digest


def test_closed_form_reference_verification_and_tampering(tmp_path):
    result,base,digest=closed_form_contract()
    fixture=tmp_path/'closed-form-software-fixture.json'
    fixture.write_text(json.dumps({'result':result,'base':base,'digest':digest}),encoding='utf-8')
    static=Path(__file__).resolve().parents[3]/'simulation/static'
    checked=subprocess.run([shutil.which('node'),'-e',r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={window:{},TextEncoder,TextDecoder,Uint8Array,structuredClone};
for(const file of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js','scene-house-contract.js'])vm.runInNewContext(fs.readFileSync(process.argv[1]+'/'+file,'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult,{result:r,base,digest}=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
assert.equal(validate(r,r.request,base,digest).best,r.candidates[0]);
const reject=mutate=>{const x=structuredClone(r);mutate(x);x.best=structuredClone(x.candidates[0]);x.pathEvidence.metasurface=structuredClone(x.best.targetPaths.paths);assert.throws(()=>validate(x,r.request,base,digest));};
reject(x=>delete x.binding.sourceSha256['ris_phase.py']);
reject(x=>x.scene.phaseOffsetsRad=[0,1]);
reject(x=>x.candidates[0].phaseDesign.method='made_up');
reject(x=>x.candidates[0].phaseDesign.phaseConvention='exp(-j*phase)');
reject(x=>x.candidates[0].phaseDesign.phaseProfileRad[0][0][0]+=.01);
reject(x=>x.candidates[0].phaseDesign.phaseWrappedRad[0][0]+=.01);
reject(x=>x.candidates[0].phaseDesign.cellPositionsM[0][0][0]+=.01);
reject(x=>x.candidates[0].phaseDesign.angleLimitDeg=45);
reject(x=>x.candidates[0].phaseDesign.globalOffsetRad=0);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.referenceRisChannel[0]+=1e-6);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.predictedTargetChannel[0]+=1e-6);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.verified=false);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.coefficientRotationRelativeTolerance=.1);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.degenerateReason='no_ris_component');
reject(x=>x.candidates[0].phaseTrials.pop());
reject(x=>x.candidates[0].phaseTrials.reverse());
reject(x=>x.candidates[0].phaseTrials[0].phaseProfileRad[0][0][0]+=.01);
reject(x=>x.candidates[0].phaseTrials[0].componentChannels.ris[1][0]+=1e-6);
reject(x=>x.candidates[0].phaseTrials[1].phaseOffsetRad=0);
reject(x=>x.candidates[0].phaseProfileRad[0][0][0]+=.01);
// Synchronize the verification/candidate aliases to reach geometric admission.
reject(x=>{for(const c of [x.candidates[0],x.candidates[0].phaseTrials[1]])c.targetPaths.paths[1].pointsM[1][0]+=.0007;});
console.log('Closed-form synthetic reference/verification admitted;21 tamper cases rejected');
''',str(static),str(fixture)],capture_output=True,text=True,timeout=30)
    assert checked.returncode==0,checked.stdout+checked.stderr


@pytest.mark.parametrize('fixture_name,source_name,expected_hash',[
    ('native-house-closed-form-60ghz.json','house-reference.json','2418edff6ae7c4ce3dd5b640d45d3ab90804d8a3e17d7e2cc55ebd0c41e24a88'),
    ('native-city-closed-form-900mhz.json','city-reference.json','ad0c77f5b5cb92f60a794f179daa89563a3736dccb4dd239fa234c32bfd4fa67'),
])
def test_actual_closed_form_native_result_and_targeted_mutations(fixture_name,source_name,expected_hash):
    fixture=Path(__file__).with_name('fixtures')/fixture_name
    assert hashlib.sha256(fixture.read_bytes()).hexdigest()==expected_hash
    static=Path(__file__).resolve().parents[3]/'simulation/static'
    checked=subprocess.run([shutil.which('node'),'-e',r'''
const fs=require('node:fs'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict'),sandbox={window:{},TextEncoder,TextDecoder,Uint8Array,structuredClone};
for(const file of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js','scene-house-contract.js'])vm.runInNewContext(fs.readFileSync(process.argv[1]+'/'+file,'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult,r=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const raw=fs.readFileSync(process.argv[3]),base=JSON.parse(raw),digest=crypto.createHash('sha256').update(raw).digest('hex');
const admitted=validate(r,r.request,base,digest),candidate=admitted.metasurface;
assert.equal(candidate.phaseTrials.length,2);assert.equal(candidate.phaseDesign.method,'closed_form_focus_v1');assert.equal(candidate.phaseDesign.angleLimitDeg,60);
assert.equal(candidate.phaseDesign.globalAlignment.verified,true);assert.equal(candidate.phaseProfileRad[0].length,base.ris.rows);
assert.equal(candidate.targetPaths.pathCountsByType.ris,base.ris.rows*base.ris.columns);
const reject=f=>{const x=structuredClone(r);f(x);if(x.best.id!=='baseline')x.best=structuredClone(x.candidates[0]);x.pathEvidence.metasurface=structuredClone(x.best.targetPaths.paths);assert.throws(()=>validate(x,r.request,base,digest));};
reject(x=>delete x.binding.sourceSha256['ris_phase.py']);
reject(x=>x.candidates[0].phaseDesign.phaseProfileRad[0][0][0]+=.002);
reject(x=>x.candidates[0].phaseDesign.phaseWrappedRad[0][0]+=.002);
reject(x=>x.candidates[0].phaseDesign.cellPositionsM[0][0][0]+=.001);
reject(x=>x.candidates[0].phaseDesign.normal[0]+=.001);
reject(x=>x.candidates[0].phaseDesign.reference='first_cell');
reject(x=>x.candidates[0].phaseDesign.globalOffsetRad+=.1);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.globalOffsetRad+=.1);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.predictedTargetChannel[0]+=1e-6);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.referenceNonRisChannel[0]+=1e-6);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.verifiedTargetChannel[0]+=1e-6);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.maxChannelRotationError+=1e-6);
reject(x=>x.candidates[0].phaseDesign.globalAlignment.coefficientRotationAbsoluteTolerance=1);
reject(x=>x.candidates[0].phaseTrials[0].phaseProfileRad[0][0][0]+=.01);
reject(x=>x.candidates[0].phaseTrials[0].componentChannels.ris[1][0]+=1e-6);
reject(x=>x.candidates[0].phaseTrials.reverse());
reject(x=>{for(const c of [x.candidates[0],x.candidates[0].phaseTrials[1]])c.phaseProfileRad[0][0][0]+=.01;});
reject(x=>{for(const c of [x.candidates[0],x.candidates[0].phaseTrials[1]])c.targetPaths.paths.find(p=>p.type==='ris').pointsM[1][2]+=.0005;});
reject(x=>{for(const c of [x.candidates[0],x.candidates[0].phaseTrials[1]])c.targetPaths.paths.find(p=>p.type==='ris').coefficientComplex[0]*=1.1;});
reject(x=>x.scene.houseDefinition.ris.angleLimitDeg=45);
reject(x=>x.scene.houseDefinition.frequencyHz*=2);
assert.throws(()=>validate(r,{...r.request,phaseDesign:undefined},base,digest));
''',str(static),str(fixture),str(static/'scenes/retained-v1'/source_name)],capture_output=True,text=True,timeout=30)
    assert checked.returncode==0,checked.stdout+checked.stderr
