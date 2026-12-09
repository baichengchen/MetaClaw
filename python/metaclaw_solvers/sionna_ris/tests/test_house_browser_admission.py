"""Actual retained native admission plus synthetic no-RIS winner edge cases."""
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import pytest

from metaclaw_solvers.sionna_ris import house_scene
from metaclaw_solvers.sionna_ris.house_worker import power_summary, select_house_focus
from metaclaw_solvers.sionna_ris.scene import VERSIONS


def synthetic_contract(candidate_coefficient=1.5e-6, request_options=None):
    base = house_scene.load_source()
    request = {'scenePreset': 'house_reference', 'gridStepM': 1., 'maxCandidates': 1}
    request.update(request_options or {})
    if request_options:
        from metaclaw_solvers.sionna_ris.house_configuration import effective_definition
        source = effective_definition(request, base)
    else:
        source = base
    model = house_scene.description(request, source=source)
    digest = house_scene.source_sha256()
    model.update(geometrySha256=digest, ueReceiverIndex=model['targetReceiverIndex'], houseDefinition=source)
    target = model['targetReceiverIndex']
    placement, reason = select_house_focus(source, model, model['mountSites'][0])
    assert reason is None

    def record(label, coefficient, is_ris):
        channels = [[coefficient, 0.] for _ in model['receiversM']]
        channels[0] = [0., 0.]
        gains = [a*a+b*b for a, b in channels]
        powers = [20+10*math.log10(value) if value else None for value in gains]
        points = source['geometricPaths']['metasurface' if is_ris else 'baseline']['pointsM']
        interaction = len(points)-2
        path = {'pointsM': points, 'type': 'ris' if is_ris else 'specular', 'typeCode': 4 if is_ris else 1,
                'nativePathIndex': 0, 'cirSlotIndex': 0, 'interactionCount': interaction, 'bounceCount': interaction,
                'specularReflectionCount': 0 if is_ris else interaction, 'risInteractionCount': interaction if is_ris else 0,
                'objectIndices': list(range(interaction)), 'coefficientComplex': [coefficient, 0.],
                'pathGainLinear': coefficient**2, 'delaySeconds': sum(math.dist(a, b) for a, b in zip(points, points[1:]))/299792458}
        counts = {'los': 0, 'specular': 0 if is_ris else 1, 'diffraction': 0, 'scattering': 0, 'ris': 1 if is_ris else 0}
        result = {'id': label, 'channel': channels, 'pathGainLinear': gains, 'receivedPowerDbm': powers,
                  'receiverStatus': ['no_native_path' if value is None else 'native_path' for value in powers],
                  'objectiveDbm': powers[target], 'objectiveGainLinear': gains[target], 'weakReceiverCount': 1,
                  'objectiveReceiverIndices': [target], 'seconds': 1., 'nativePathSlots': 1,
                  'validPathCounts': [0 if value is None else 1 for value in powers],
                  'zoneStatistics': {'bathroom': power_summary(powers, model['bathroomReceiverIndices']),
                                     'fullGrid': power_summary(powers, list(range(len(powers))))},
                  'targetPaths': {'schema': 'metaclaw.sionna-native-paths/1', 'source': 'Sionna Paths.vertices / objects / cir',
                                  'receiverIndex': target, 'positionM': model['receiversM'][target], 'pathCountsByType': counts,
                                  'totalValidPathCount': 1, 'displayedPathCount': 1, 'truncated': False,
                                  'maxDisplayedPerType': 12, 'paths': [path]}}
        return result

    baseline = record('baseline', 1e-6, False)
    candidate = record('candidate-001', candidate_coefficient, True)
    candidate.update(status='evaluated', placement=placement, risSizeM=source['ris']['sizeM'], phaseOffsetRad=0.,
                     phaseProfileRad=[[[0.]*32 for _ in range(32)]],
                     phaseTrials=[{'id': f'candidate-001-phase-{i}', 'phaseOffsetRad': offset,
                                   'objectiveDbm': candidate['objectiveDbm']-i, 'seconds': .25}
                                  for i, offset in enumerate(model['phaseOffsetsRad'])],
                     improvementDb=candidate['objectiveDbm']-baseline['objectiveDbm'])
    best = max([baseline, candidate], key=lambda item: item['objectiveDbm'])
    result = {'schema': 'metaclaw.sionna-ris-result/1', 'status': 'completed', 'request': request, 'scene': model,
              'native': {'versions': VERSIONS, 'variant': 'llvm_ad_rgb', 'device': 'CPU', 'nativeModuleSha256': {'__init__.py': 'a'*64, 'ris.py': 'b'*64}},
              'baseline': baseline, 'candidates': [candidate], 'best': copy.deepcopy(best),
              'pathEvidence': {'baseline': baseline['targetPaths']['paths'], 'metasurface': best['targetPaths']['paths']},
              'improvementDb': best['objectiveDbm']-baseline['objectiveDbm'],
              'receiverImprovementDb': [b-a if a is not None and b is not None else None for a, b in zip(baseline['receivedPowerDbm'], best['receivedPowerDbm'])],
              'newlyReachableReceiverIndices': [], 'lostReceiverIndices': [],
              'timing': {'setupSeconds': .5, 'totalSeconds': 3.},
              'binding': {'source_format':house_scene.SOURCE_FORMAT,'inputSha256': 'c'*64, 'geometrySourceSha256': digest, 'sourceSha256': {name: digest if name.endswith('.yaml') else 'd'*64 for name in ['house-reference.yaml', 'house_scene.py', 'house_worker.py', 'scene.py', 'worker.py']}},
              'evidence': {'nativeExecution': True, 'nativePathGeometry': True, 'unitCellResponseImported': False, 'hardwareRISValidation': False, 'measuredRoomValidation': False, 'reflectionDepthConvergence': False, 'spatialGridConvergence': False}}
    if request_options:
        model.update(baseGeometrySha256=digest, effectiveDefinitionSha256='e'*64)
        result['binding'].update(baseGeometrySha256=digest, effectiveDefinitionSha256='e'*64)
        result['binding']['sourceSha256']['house_configuration.py'] = 'f'*64
        result['materialsAtFrequencyHz'] = source['frequencyHz']
    return result, base, digest


@pytest.mark.parametrize('candidate_coefficient', [1.5e-6, .5e-6])
def test_house_admission_validates_native_arithmetic_geometry_and_winner(tmp_path, candidate_coefficient):
    result, source, digest = synthetic_contract(candidate_coefficient)
    fixture = tmp_path / 'synthetic-contract.json'
    fixture.write_text(json.dumps({'result': result, 'source': source, 'digest': digest}), encoding='utf-8')
    script = Path(__file__).resolve().parents[3] / 'simulation/static/scene-house-contract.js'
    checked = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'), assert=require('node:assert/strict'),vm=require('node:vm');
const sandbox={module:{exports:{}}};sandbox.TextEncoder=TextEncoder;sandbox.TextDecoder=TextDecoder;sandbox.Uint8Array=Uint8Array;sandbox.structuredClone=structuredClone;const fixtureStatic=require('node:path').dirname(process.argv[1]);sandbox.require=name=>{if(name==='./yaml-data.js')return sandbox.MetaClawYaml;if(name==='./scene-coverage-source.js')return (sandbox.window||sandbox).MetaClawCoverageSource;if(name==='./scene-house-configuration.js')return (sandbox.window||sandbox).MetaClawHouseConfiguration;if(name==='./scene-house-phase.js')return (sandbox.window||sandbox).MetaClawHousePhase;throw Error('Unexpected fixture dependency '+name);};for(const dependency of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js'])vm.runInNewContext(fs.readFileSync(fixtureStatic+'/'+dependency,'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const {validateResult}=sandbox.module.exports;
const {result:r,source,digest}=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const admitted=validateResult(r,r.request,source,digest);
assert.equal(admitted.best,r.best.id==='baseline'?r.baseline:r.candidates[0]);
assert.equal(admitted.metasurface,r.candidates[0]);
assert.equal(admitted.baseline,r.baseline);
const reject=mutate=>{const x=structuredClone(r);mutate(x);assert.throws(()=>validateResult(x,r.request,source,digest));};
reject(x=>x.scene.houseDefinition.walls[0].thicknessM=.05);
reject(x=>x.scene.geometrySha256='a'.repeat(64));
reject(x=>x.scene.receiversM[0][0]+=1);
reject(x=>x.baseline.channel[1][0]*=2);
reject(x=>x.baseline.receivedPowerDbm[0]=-140);
reject(x=>x.baseline.zoneStatistics.fullGrid.meanReceivedPowerDbm=-100);
reject(x=>x.candidates[0].placement.normal=[1,0,0]);
reject(x=>x.candidates[0].placement.apertureChecks.maxIncidenceAngleDeg=0);
reject(x=>x.candidates[0].targetPaths.paths[0].pointsM[1][0]+=1);
reject(x=>x.candidates[0].targetPaths.paths[0].coefficientComplex[0]*=2);
reject(x=>x.candidates[0].targetPaths.paths[0].delaySeconds*=2);
reject(x=>x.candidates[0].phaseTrials[1].objectiveDbm+=100);
reject(x=>x.candidates[0].status='occluded');
reject(x=>x.best.receivedPowerDbm[1]+=5);
reject(x=>x.best=x.best.id==='baseline'?x.candidates[0]:x.baseline);
reject(x=>x.pathEvidence.metasurface=[]);
reject(x=>x.newlyReachableReceiverIndices=[0]);
reject(x=>x.native.versions.sionna='2');
const reordered=structuredClone(r);reordered.best=Object.fromEntries(Object.entries(reordered.best).reverse());
assert.equal(validateResult(reordered,r.request,source,digest).best.id,r.best.id);
console.log('synthetic native-contract admission plus19tamper checks passed');
''', str(script), str(fixture)], capture_output=True, text=True, timeout=20)
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_actual_native_house_fixture_and_coefficient_bound_path_tampering():
    script = Path(__file__).resolve().parents[3] / 'simulation/static/scene-house-contract.js'
    fixture = Path(__file__).with_name('fixtures') / 'native-house.json'
    checked = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm');
const sandbox={window:{},module:{exports:{}}};sandbox.TextEncoder=TextEncoder;sandbox.TextDecoder=TextDecoder;sandbox.Uint8Array=Uint8Array;sandbox.structuredClone=structuredClone;const fixtureStatic=require('node:path').dirname(process.argv[1]);sandbox.require=name=>{if(name==='./yaml-data.js')return sandbox.MetaClawYaml;if(name==='./scene-coverage-source.js')return (sandbox.window||sandbox).MetaClawCoverageSource;if(name==='./scene-house-configuration.js')return (sandbox.window||sandbox).MetaClawHouseConfiguration;if(name==='./scene-house-phase.js')return (sandbox.window||sandbox).MetaClawHousePhase;throw Error('Unexpected fixture dependency '+name);};for(const dependency of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js'])vm.runInNewContext(fs.readFileSync(fixtureStatic+'/'+dependency,'utf8'),sandbox);vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult;
assert.equal(validate,sandbox.module.exports.validateResult);
const r=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const source=r.scene.houseDefinition,digest=r.scene.geometrySha256;
const admitted=validate(r,r.request,source,digest);
assert.equal(admitted.baseline,r.baseline);assert.equal(admitted.best,r.candidates[0]);assert.equal(admitted.metasurface,r.candidates[0]);
assert.equal(admitted.baseline.targetPaths.paths[0].specularReflectionCount,2);
assert.equal(admitted.metasurface.targetPaths.pathCountsByType.ris,1024);
assert.equal(admitted.metasurface.targetPaths.paths.length,12);
assert.ok(Math.abs(r.improvementDb-41.04139399881411)<1e-10);
const reject=mutate=>{const x=structuredClone(r);mutate(x);assert.throws(()=>validate(x,r.request,source,digest));};
// Keep the duplicated display winner synchronized so candidate tests exercise
// arithmetic/path admission itself, not only duplicate-record equality.
const rejectCandidate=mutate=>reject(x=>{mutate(x.candidates[0]);x.best=structuredClone(x.candidates[0]);x.pathEvidence.metasurface=structuredClone(x.best.targetPaths.paths);});
rejectCandidate(c=>c.channel[r.scene.ueReceiverIndex][0]*=2);
rejectCandidate(c=>c.receivedPowerDbm[r.scene.ueReceiverIndex]+=10);
rejectCandidate(c=>c.zoneStatistics.bathroom.weakDecileMeanDbm+=5);
rejectCandidate(c=>c.placement.apertureChecks.maxIncidenceAngleDeg=44.99);
rejectCandidate(c=>c.placement.positionM[0]+=.1);
rejectCandidate(c=>c.targetPaths.paths[0].pointsM[0][0]+=.1);
rejectCandidate(c=>c.targetPaths.paths[0].pointsM[1][1]+=.2);
rejectCandidate(c=>c.targetPaths.paths[0].pointsM[1][0]+=1);
rejectCandidate(c=>c.targetPaths.paths[0].delaySeconds*=1.1);
rejectCandidate(c=>c.targetPaths.paths[0].coefficientComplex[0]*=2);
rejectCandidate(c=>c.targetPaths.paths[0].pathGainLinear*=2);
rejectCandidate(c=>c.targetPaths.paths[0].bounceCount=2);
rejectCandidate(c=>c.targetPaths.paths[0].nativePathIndex=c.targetPaths.paths[1].nativePathIndex);
rejectCandidate(c=>c.targetPaths.pathCountsByType.ris=1);
rejectCandidate(c=>c.targetPaths.paths.pop());
rejectCandidate(c=>c.targetPaths.truncated=false);
rejectCandidate(c=>c.phaseTrials[0].objectiveDbm+=100);
rejectCandidate(c=>c.phaseProfileRad[0][0].pop());
reject(x=>x.best.targetPaths.paths[0].delaySeconds*=2);
reject(x=>x.scene.houseDefinition.frequencyHz=60e9);
reject(x=>x.binding.geometrySourceSha256='0'.repeat(64));
reject(x=>x.baseline.targetPaths.paths[0].pointsM[1][0]+=1);
console.log('Actual native house fixture admitted;22tamper cases rejected');
''', str(script), str(fixture)], capture_output=True, text=True, timeout=20)
    assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.parametrize('options', [
    {'frequencyHz': 60e9},
    {'risPlacement': {'positionM': [8.5,.12,1.2], 'yawDeg': 90}},
    {'frequencyHz': 60e9, 'risPlacement': {'positionM': [8.5,.12,1.2], 'yawDeg': 75}},
])
def test_configured_admission_derives_from_base_and_binds_frequency_placement(tmp_path, options):
    result, base, digest = synthetic_contract(request_options=options)
    fixture = tmp_path / 'configured-software-fixture.json'
    fixture.write_text(json.dumps({'result':result,'base':base,'digest':digest}),encoding='utf-8')
    static = Path(__file__).resolve().parents[3] / 'simulation/static'
    checked = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={window:{},module:{exports:{}}};sandbox.TextEncoder=TextEncoder;sandbox.TextDecoder=TextDecoder;sandbox.Uint8Array=Uint8Array;sandbox.structuredClone=structuredClone;const fixtureStatic=require('node:path').dirname(process.argv[1]);sandbox.require=name=>{if(name==='./yaml-data.js')return sandbox.MetaClawYaml;if(name==='./scene-coverage-source.js')return (sandbox.window||sandbox).MetaClawCoverageSource;if(name==='./scene-house-configuration.js')return (sandbox.window||sandbox).MetaClawHouseConfiguration;if(name==='./scene-house-phase.js')return (sandbox.window||sandbox).MetaClawHousePhase;throw Error('Unexpected fixture dependency '+name);};for(const dependency of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js'])vm.runInNewContext(fs.readFileSync(fixtureStatic+'/'+dependency,'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult;
const {result:r,base,digest}=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
assert.equal(validate(r,r.request,base,digest).metasurface,r.candidates[0]);
assert.equal(base.frequencyHz,5.8e9);assert.deepEqual(base.ris.positionM,[8.5,.12,1.2]);
const reject=mutate=>{const x=structuredClone(r);mutate(x);assert.throws(()=>validate(x,r.request,base,digest));};
reject(x=>x.scene.houseDefinition.frequencyHz=99e9);
reject(x=>x.scene.houseDefinition.ris.positionM[0]+=.1);
reject(x=>x.scene.houseDefinition.ris.normal[0]+=.001);
reject(x=>x.scene.houseDefinition.ris.sizeM[0]*=10);
reject(x=>x.scene.houseDefinition.ris.rows=64);
reject(x=>x.scene.houseDefinition.walls[0].thicknessM+=1e-10);
reject(x=>x.scene.houseDefinition.transmitter.positionM[0]+=1e-10);
reject(x=>x.scene.houseDefinition.geometricPaths.metasurface.pointsM[1][0]+=.01);
reject(x=>x.scene.baseGeometrySha256='0'.repeat(64));
reject(x=>x.scene.effectiveDefinitionSha256='bad');
reject(x=>x.binding.effectiveDefinitionSha256='0'.repeat(64));
reject(x=>delete x.binding.sourceSha256['house_configuration.py']);
reject(x=>x.materialsAtFrequencyHz=99e9);
reject(x=>x.scene.receiversM[0][0]+=1e-8);
reject(x=>x.baseline.channel[1][0]*=2);
reject(x=>x.best.receivedPowerDbm[1]+=1);
// Sub-ulp cross-language trigonometric noise is accepted only in derived fields.
const derived=structuredClone(r);derived.scene.houseDefinition.ris.normal[0]+=1e-16;
assert.ok(validate(derived,r.request,base,digest));
console.log('Configured admission +16tamper checks passed');
''',str(static/'scene-house-configuration.js'),str(static/'scene-house-contract.js'),str(fixture)],capture_output=True,text=True,timeout=20)
    assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.parametrize('filename,expected_hash', [
    ('native-house-60ghz.json','c7bafcdc19955e7b0bb586830c92edb2bcacabb0c7c29fa2672fd344878afb3d'),
    ('native-house-moved-60ghz.json','8a6d1cba8a6015ac48fb597de400bfe0db43000927abd29df64f8fc35497abd9'),
])
def test_actual_configured_native_fixture_pose_frequency_hash_and_aperture_admission(filename,expected_hash):
    fixture = Path(__file__).with_name('fixtures')/filename
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == expected_hash
    static = Path(__file__).resolve().parents[3]/'simulation/static'
    checked = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const sandbox={window:{},module:{exports:{}}};sandbox.TextEncoder=TextEncoder;sandbox.TextDecoder=TextDecoder;sandbox.Uint8Array=Uint8Array;sandbox.structuredClone=structuredClone;const fixtureStatic=require('node:path').dirname(process.argv[1]);sandbox.require=name=>{if(name==='./yaml-data.js')return sandbox.MetaClawYaml;if(name==='./scene-coverage-source.js')return (sandbox.window||sandbox).MetaClawCoverageSource;if(name==='./scene-house-configuration.js')return (sandbox.window||sandbox).MetaClawHouseConfiguration;if(name==='./scene-house-phase.js')return (sandbox.window||sandbox).MetaClawHousePhase;throw Error('Unexpected fixture dependency '+name);};for(const dependency of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js'])vm.runInNewContext(fs.readFileSync(fixtureStatic+'/'+dependency,'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult,c=sandbox.window.MetaClawHouseConfiguration;
const r=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),raw=fs.readFileSync(process.argv[4]),base=JSON.parse(raw);
const digest=crypto.createHash('sha256').update(raw).digest('hex');
const effective=c.deriveDefinition(base,r.request),admitted=validate(r,r.request,base,digest);
assert.equal(admitted.best,r.candidates[0]);assert.equal(admitted.metasurface,r.candidates[0]);
assert.equal(r.scene.frequencyHz,60e9);assert.equal(r.scene.receiversM.length,127);
assert.equal(c.definitionsMatch(r.scene.houseDefinition,effective),true);
assert.equal(r.scene.baseGeometrySha256,digest);assert.notEqual(r.scene.effectiveDefinitionSha256,digest);
assert.equal(admitted.metasurface.targetPaths.pathCountsByType.ris,1024);
assert.equal(admitted.metasurface.targetPaths.pathCountsByType.specular,1);
assert.equal(admitted.metasurface.targetPaths.paths.length,13);
assert.ok(Math.abs(effective.ris.sizeM[0]-.07994465546666667)<1e-15);
const reject=mutate=>{const x=structuredClone(r);mutate(x);assert.throws(()=>validate(x,r.request,base,digest));};
const rejectCandidate=mutate=>reject(x=>{mutate(x.candidates[0]);x.best=structuredClone(x.candidates[0]);x.pathEvidence.metasurface=structuredClone(x.best.targetPaths.paths);});
reject(x=>x.scene.houseDefinition.frequencyHz=5.8e9);
reject(x=>x.scene.frequencyHz=5.8e9);
reject(x=>x.materialsAtFrequencyHz=5.8e9);
reject(x=>x.scene.houseDefinition.ris.positionM[0]+=.1);
reject(x=>x.scene.houseDefinition.ris.orientationRad[0]+=.01);
reject(x=>x.scene.houseDefinition.ris.normal[1]+=.01);
reject(x=>x.scene.houseDefinition.ris.sizeM[0]*=10);
reject(x=>x.scene.effectiveDefinitionSha256='0'.repeat(64));
reject(x=>x.binding.effectiveDefinitionSha256='0'.repeat(64));
reject(x=>delete x.scene.effectiveDefinitionSha256);
reject(x=>x.binding.baseGeometrySha256='0'.repeat(64));
reject(x=>x.scene.baseGeometrySha256='0'.repeat(64));
reject(x=>x.binding.geometrySourceSha256='0'.repeat(64));
reject(x=>delete x.binding.sourceSha256['house_configuration.py']);
rejectCandidate(v=>v.placement.positionM[2]+=.1);
rejectCandidate(v=>v.placement.orientationRad[0]+=.1);
rejectCandidate(v=>v.placement.apertureChecks.maxIncidenceAngleDeg=0);
rejectCandidate(v=>v.risSizeM[0]*=10);
rejectCandidate(v=>{const p=v.targetPaths.paths.find(p=>p.type==='ris').pointsM[1];for(let i=0;i<3;i++)p[i]+=.001*v.placement.normal[i];});
rejectCandidate(v=>{const p=v.targetPaths.paths.find(p=>p.type==='ris').pointsM[1],n=v.placement.normal;p[0]-=n[1]*.2;p[1]+=n[0]*.2;});
rejectCandidate(v=>v.targetPaths.paths.find(p=>p.type==='ris').pointsM[1][2]+=.2);
rejectCandidate(v=>v.targetPaths.paths.find(p=>p.type==='ris').pointsM[0][0]+=.01);
rejectCandidate(v=>v.targetPaths.paths.find(p=>p.type==='ris').delaySeconds*=1.1);
rejectCandidate(v=>v.targetPaths.paths.find(p=>p.type==='ris').coefficientComplex[0]*=2);
rejectCandidate(v=>v.channel[r.scene.targetReceiverIndex][0]*=2);
rejectCandidate(v=>v.receivedPowerDbm[r.scene.targetReceiverIndex]+=5);
rejectCandidate(v=>v.phaseTrials[0].objectiveDbm+=100);
reject(x=>x.best.receivedPowerDbm[1]+=5);
const staleRequest=structuredClone(r.request);staleRequest.risPlacement.positionM[0]+=.1;
assert.throws(()=>validate(r,staleRequest,base,digest));
console.log('Actual60GHz configured native fixture admitted;29pose/frequency/hash/geometry tamper cases rejected');
''',str(static/'scene-house-configuration.js'),str(static/'scene-house-contract.js'),str(fixture),str(static/'scenes/retained-v1/house-reference.json')],capture_output=True,text=True,timeout=20)
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_actual_ineligible_configuration_admits_only_native_baseline():
    fixture = Path(__file__).with_name('fixtures')/'native-house-ineligible-60ghz.json'
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == '09e59d6f60552ad229d190957da7c8679a8babd74953048bbe8a6bde6390f57f'
    static = Path(__file__).resolve().parents[3]/'simulation/static'
    checked = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const sandbox={window:{},module:{exports:{}}};sandbox.TextEncoder=TextEncoder;sandbox.TextDecoder=TextDecoder;sandbox.Uint8Array=Uint8Array;sandbox.structuredClone=structuredClone;const fixtureStatic=require('node:path').dirname(process.argv[1]);sandbox.require=name=>{if(name==='./yaml-data.js')return sandbox.MetaClawYaml;if(name==='./scene-coverage-source.js')return (sandbox.window||sandbox).MetaClawCoverageSource;if(name==='./scene-house-configuration.js')return (sandbox.window||sandbox).MetaClawHouseConfiguration;if(name==='./scene-house-phase.js')return (sandbox.window||sandbox).MetaClawHousePhase;throw Error('Unexpected fixture dependency '+name);};for(const dependency of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js'])vm.runInNewContext(fs.readFileSync(fixtureStatic+'/'+dependency,'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult,c=sandbox.window.MetaClawHouseConfiguration;
const r=JSON.parse(fs.readFileSync(process.argv[3],'utf8')),raw=fs.readFileSync(process.argv[4]),base=JSON.parse(raw),digest=crypto.createHash('sha256').update(raw).digest('hex');
const definition=c.deriveDefinition(base,r.request),checks=c.getPlacementChecks(definition);
assert.equal(checks.valid,true);assert.equal(checks.withinAngleLimit,false);assert.equal(checks.eligible,false);
assert.equal(definition.geometricPaths.metasurface.clear,false);
const admitted=validate(r,r.request,base,digest);
assert.equal(admitted.best,r.baseline);assert.equal(admitted.metasurface,null);
assert.equal(r.candidates[0].status,'angle_ineligible');assert.equal(r.improvementDb,0);
assert.equal(r.baseline.targetPaths.pathCountsByType.ris,0);
assert.equal(r.baseline.targetPaths.paths[0].specularReflectionCount,2);
const reject=mutate=>{const x=structuredClone(r);mutate(x);assert.throws(()=>validate(x,r.request,base,digest));};
reject(x=>x.candidates[0].status='occluded');
reject(x=>x.candidates[0].status='evaluated');
reject(x=>x.candidates[0].site.normal=[0,1,0]);
reject(x=>x.candidates[0].site.orientationRad[0]=Math.PI/2);
reject(x=>x.scene.houseDefinition.geometricPaths.metasurface.clear=true);
reject(x=>x.scene.houseDefinition.geometricPaths.metasurface.withinAngleLimit=true);
reject(x=>x.improvementDb=10);
reject(x=>x.binding.effectiveDefinitionSha256='0'.repeat(64));
console.log('Actual ineligible native configuration keeps baseline only;8tamper cases rejected');
''',str(static/'scene-house-configuration.js'),str(static/'scene-house-contract.js'),str(fixture),str(static/'scenes/retained-v1/house-reference.json')],capture_output=True,text=True,timeout=20)
    assert checked.returncode == 0, checked.stdout + checked.stderr
