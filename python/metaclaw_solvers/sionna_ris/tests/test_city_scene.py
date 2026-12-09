"""City geometry/configuration invariants and synthetic admission boundaries."""
import copy
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from metaclaw_core.ris_phase import design
from metaclaw_solvers.sionna_ris import city_scene, house_scene
from metaclaw_solvers.sionna_ris.house_configuration import effective_definition
from metaclaw_solvers.sionna_ris.house_worker import power_summary, select_house_focus
from metaclaw_solvers.sionna_ris.scene import request_contract, VERSIONS

STATIC=Path(__file__).resolve().parents[3]/'simulation/static'


def test_city_geometry_is_sixteen_solids_with_open_sky_and_clear_corner():
    source=city_scene.load_source()
    assert house_scene.load_source('city_reference') == source
    assert house_scene.source_sha256('city_reference') == city_scene.source_sha256()
    boxes=city_scene.geometry_boxes(source)
    assert len(boxes)==17 and len([b for b in boxes if b.get('role')=='building'])==16
    assert not any(b['id']=='ceiling' for b in boxes)
    assert next(b for b in boxes if b['id']=='floor')['material']=='city_ground'
    assert {b['material'] for b in boxes}==set(source['materials'])
    assert source['frequencyHz']==900e6 and source['ris']['angleLimitDeg']==60
    assert city_scene.analyze_paths(source)==source['geometricPaths']
    assert source['geometricPaths']['direct']['clear'] is False
    assert source['geometricPaths']['metasurface']['aperture']['clear'] is True
    assert 45<source['geometricPaths']['metasurface']['incidenceAngleDeg']<60
    with pytest.raises(ValueError):house_scene.source_path('../city_reference')


@pytest.mark.parametrize('step',[10,20])
def test_city_grid_has_street_centres_and_explicit_target(step):
    source=city_scene.load_source();receivers=city_scene.receiver_grid(source,step)
    assert len(receivers)==len(set(map(tuple,receivers))) and len(receivers)<=1200
    assert source['receiver']['positionM'] in receivers
    assert receivers[0][:2]==[step/2,step/2]
    for point in receivers:
        assert not any(all(lo<=v<=hi for v,(lo,hi) in zip(point,b['boundsM'])) for b in source['volumes'])
    model=city_scene.description(request_contract({'scenePreset':'city_reference','gridStepM':step}))
    assert model['receiversM']==receivers
    assert model['targetReceiverIndex'] in model['targetZoneReceiverIndices']


def test_city_python_javascript_configuration_and_no_ceiling_parity(tmp_path):
    base=city_scene.load_source();requests=[request_contract({'scenePreset':'city_reference'})]
    requests.append(request_contract({'scenePreset':'city_reference','risPlacement':{'positionM':[201,139,6.2],'yawDeg':43}}))
    path=tmp_path/'city-parity.json'
    path.write_text(json.dumps({'base':base,'cases':[{'request':r,'definition':effective_definition(r,base)} for r in requests]}),encoding='utf-8')
    p=subprocess.run([shutil.which('node'),'-e',r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),sandbox={TextEncoder,TextDecoder,Uint8Array,structuredClone};
vm.runInNewContext(fs.readFileSync(require('node:path').dirname(process.argv[1])+'/yaml-data.js','utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const c=sandbox.MetaClawHouseConfiguration,{base,cases}=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
for(const test of cases){const result=c.deriveDefinition(base,test.request);assert.ok(c.definitionsMatch(result,test.definition));assert.equal(c.geometryBoxes(result).length,17);assert.equal(c.geometryBoxes(result).some(b=>b.id==='ceiling'),false);}
for(const r of [{frequencyHz:60e9},{angleLimitDeg:45}])assert.throws(()=>c.deriveDefinition(base,r));
''',str(STATIC/'scene-house-configuration.js'),str(path)],capture_output=True,text=True,timeout=30)
    assert p.returncode==0,p.stdout+p.stderr


def synthetic_city_result(step=20):
    base=city_scene.load_source();request=request_contract({'scenePreset':'city_reference','gridStepM':step})
    source=effective_definition(request,base);model=city_scene.description(request,source)
    digest=city_scene.source_sha256();target=model['targetReceiverIndex'];n=len(model['receiversM'])
    model.update(houseDefinition=source,geometrySha256=digest,baseGeometrySha256=digest,effectiveDefinitionSha256='e'*64,ueReceiverIndex=target)
    placement,reason=select_house_focus(source,model,model['mountSites'][0]);assert reason is None
    geometric=design(source,placement);points=[source['transmitter']['positionM'],geometric['cellPositionsM'][0][0],source['receiver']['positionM']]
    path={'type':'ris','typeCode':4,'nativePathIndex':0,'cirSlotIndex':0,'pointsM':points,'objectIndices':[0],
          'interactionCount':1,'bounceCount':1,'risInteractionCount':1,'specularReflectionCount':0,
          'coefficientComplex':[1e-7,0.],'pathGainLinear':1e-14,'delaySeconds':sum(math.dist(a,b) for a,b in zip(points,points[1:]))/299792458}
    def record(label,ris):
        channel=[[1e-7,0.] if ris and i else [0.,0.] for i in range(n)]
        gains=[a*a+b*b for a,b in channel];powers=[30+10*math.log10(v) if v else None for v in gains]
        return {'id':label,'channel':channel,'pathGainLinear':gains,'receivedPowerDbm':powers,
            'receiverStatus':['native_path' if v else 'no_native_path' for v in gains],
            'validPathCounts':[1 if v else 0 for v in gains],'nativePathSlots':1,'seconds':.25,
            'objectiveDbm':powers[target],'objectiveGainLinear':gains[target],'weakReceiverCount':1,'objectiveReceiverIndices':[target],
            'componentChannels':{'nonRis':[[0.,0.] for _ in range(n)],'ris':copy.deepcopy(channel)},
            'zoneStatistics':{'targetZone':power_summary(powers,model['targetZoneReceiverIndices']),'fullGrid':power_summary(powers,list(range(n)))},
            'targetPaths':{'schema':'metaclaw.sionna-native-paths/1','source':'Sionna Paths.vertices / objects / cir','receiverIndex':target,
                'positionM':model['receiversM'][target],'paths':[copy.deepcopy(path)] if ris else [],'displayedPathCount':int(ris),
                'totalValidPathCount':int(ris),'truncated':False,'maxDisplayedPerType':12,
                'pathCountsByType':{'los':0,'specular':0,'diffraction':0,'scattering':0,'ris':int(ris)}}}
    baseline=record('baseline',False);first=record('candidate-001-phase-0',True);last=record('candidate-001-phase-1',True)
    applied=[[[struct.unpack('f',struct.pack('f',v))[0] for v in row] for row in geometric['phaseProfileRad'][0]]]
    for r in (first,last):r.update(phaseOffsetRad=0.,phaseProfileRad=copy.deepcopy(applied))
    geometric.update(globalOffsetRad=0.,globalAlignment={'schema':'metaclaw.ris-global-phase-alignment/1','globalOffsetRad':0.,
        'referenceTrialId':first['id'],'verificationTrialId':last['id'],'referenceNonRisChannel':[0.,0.],'referenceRisChannel':[1e-7,0.],
        'predictedTargetChannel':[1e-7,0.],'verifiedTargetChannel':[1e-7,0.],'degenerateReason':'no_non_ris_component','verified':True,
        'coefficientRotationRelativeTolerance':.002,'coefficientRotationAbsoluteTolerance':1e-12,'maxCoefficientRotationError':0.,'maxChannelRotationError':0.})
    candidate=dict(last,id='candidate-001',status='evaluated',placement=placement,risSizeM=source['ris']['sizeM'],seconds=.5,
                   phaseTrials=[first,last],phaseDesign=geometric,improvementDb=None)
    result={'schema':'metaclaw.sionna-ris-result/1','status':'completed','request':request,'scene':model,
        'native':{'versions':VERSIONS,'variant':'llvm_ad_rgb','device':'CPU','nativeModuleSha256':{'sionna':'a'*64,'ris':'b'*64}},
        'binding':{'source_format':house_scene.SOURCE_FORMAT,'geometrySourceSha256':digest,'baseGeometrySha256':digest,'effectiveDefinitionSha256':'e'*64,'inputSha256':'c'*64,
                   'sourceSha256':{name:digest if name.endswith('.yaml') else 'd'*64 for name in ['city-reference.yaml','city_scene.py','house_scene.py','house_configuration.py','house_worker.py','worker.py','scene.py','ris_phase.py']}},
        'materials':source['materials'],'materialsAtFrequencyHz':900e6,'baseline':baseline,'candidates':[candidate],'best':copy.deepcopy(candidate),
        'improvementDb':None,'receiverImprovementDb':[None]*n,'newlyReachableReceiverIndices':list(range(1,n)),'lostReceiverIndices':[],
        'pathEvidence':{'baseline':[],'metasurface':copy.deepcopy(candidate['targetPaths']['paths'])},'timing':{'setupSeconds':.5,'totalSeconds':2.},
        'evidence':{'nativeExecution':True,'nativePathGeometry':True,'unitCellResponseImported':False,'hardwareRISValidation':False,
                    'measuredRoomValidation':False,'reflectionDepthConvergence':False,'spatialGridConvergence':False}}
    return result,base,digest


def test_synthetic_city_admission_is_source_material_zone_and_cell_bound(tmp_path):
    result,base,digest=synthetic_city_result();fixture=tmp_path/'city-software-fixture.json'
    fixture.write_text(json.dumps({'result':result,'base':base,'digest':digest}),encoding='utf-8')
    p=subprocess.run([shutil.which('node'),'-e',r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),sandbox={window:{},TextEncoder,TextDecoder,Uint8Array,structuredClone};
for(const name of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js','scene-house-contract.js'])vm.runInNewContext(fs.readFileSync(process.argv[1]+'/'+name,'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult,{result:r,base,digest}=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
assert.equal(validate(r,r.request,base,digest).best,r.candidates[0]);
const reject=f=>{const x=structuredClone(r);f(x);x.best=structuredClone(x.candidates[0]);x.pathEvidence.metasurface=structuredClone(x.best.targetPaths.paths);assert.throws(()=>validate(x,r.request,base,digest));};
reject(x=>x.scene.scenePreset='house_reference');reject(x=>delete x.binding.sourceSha256['city_scene.py']);
reject(x=>x.binding.sourceSha256['city-reference.yaml']='0'.repeat(64));reject(x=>x.scene.houseDefinition.volumes[0].boundsM[2][1]+=1);
reject(x=>x.scene.houseDefinition.environment='indoor');reject(x=>x.scene.receiversM[0][0]=.5);
reject(x=>x.scene.targetZoneReceiverIndices.pop());reject(x=>x.scene.bathroomReceiverIndices=[]);
reject(x=>x.materials.city_concrete.relativePermittivity=6);reject(x=>delete x.materials.city_ground);
reject(x=>x.materials.itu_concrete={relativePermittivity:5,conductivitySPerM:.01});
reject(x=>x.candidates[0].zoneStatistics.targetZone.reachableSampleCount=0);
reject(x=>x.candidates[0].phaseDesign.frequencyHz=60e9);
reject(x=>x.candidates[0].targetPaths.paths[0].pointsM[1][0]+=.002);
reject(x=>x.candidates[0].targetPaths.paths[0].pointsM[0][0]+=.0005);
// One native float32 coordinate ULP at360m is accepted; a0.5mm change is not.
const rounded=structuredClone(r);for(const rec of [rounded.candidates[0],...rounded.candidates[0].phaseTrials])rec.targetPaths.paths[0].pointsM[0][0]+=2**-15;
rounded.best=structuredClone(rounded.candidates[0]);rounded.pathEvidence.metasurface=structuredClone(rounded.best.targetPaths.paths);
assert.ok(validate(rounded,r.request,base,digest));
''',str(STATIC),str(fixture)],capture_output=True,text=True,timeout=30)
    assert p.returncode==0,p.stdout+p.stderr
