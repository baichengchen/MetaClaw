"""Browser editing checks and Python/JS configuration parity; no native claims."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from metaclaw_solvers.sionna_ris import house_scene
from metaclaw_solvers.sionna_ris.house_configuration import effective_definition


STATIC = Path(__file__).resolve().parents[3] / 'simulation/static'


def test_browser_frequency_and_physical_editing_boundaries():
    completed = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={window:{},structuredClone,TextEncoder,TextDecoder,Uint8Array};vm.runInNewContext(fs.readFileSync(require('node:path').join(require('node:path').dirname(process.argv[1]),'yaml-data.js'),'utf8'),sandbox);vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const c=sandbox.window.MetaClawHouseConfiguration,base=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const raw=JSON.stringify(base),plain=v=>JSON.parse(JSON.stringify(v));
assert.deepEqual(plain(c.deriveDefinition(base)),base);
assert.equal(c.getPlacementChecks(base).valid,true);assert.equal(c.getPlacementChecks(base).eligible,true);
const high=c.deriveDefinition(base,{frequencyHz:60e9});
assert.equal(high.frequencyHz,60e9);assert.equal(high.ris.rows,32);assert.equal(high.ris.columns,32);
assert.ok(Math.abs(high.ris.sizeM[0]-.07994465546666667)<1e-15);
assert.equal(high.candidateSites.length,12);assert.ok(high.assumptions.some(s=>s.includes('at 60 GHz')));
assert.ok(!high.assumptions.some(s=>s.includes('at 5.8 GHz')));
assert.deepEqual(plain(high.geometricPaths.baseline),base.geometricPaths.baseline);
const edit=(positionM,yawDeg=90,frequencyHz=60e9)=>c.deriveDefinition(base,{frequencyHz,risPlacement:{positionM,yawDeg}});
for(const [yaw,normal] of [[0,[1,0,0]],[90,[0,1,0]],[180,[-1,0,0]],[270,[0,-1,0]]]){
  const d=edit([10,3,1.2],yaw);assert.equal(d.candidateSites.length,1);assert.equal(d.candidateSites[0].id,'custom-ris');
  assert.ok(d.ris.normal.every((n,i)=>Math.abs(n-normal[i])<1e-12));assert.ok(c.getPlacementChecks(d).valid);
}
for(const d of [edit([8.5,.12,.02]),edit([8.5,.12,2.69]),edit([13.99,6,1.2],45),edit([8.1,4.1,1.2],45,5.8e9),edit([12.5,4.6,1.2]),edit([7,4.1,1.2])]){
  const check=c.getPlacementChecks(d);assert.equal(check.valid,false);assert.throws(()=>c.validatePlacement(d));assert.equal(d.geometricPaths.metasurface.clear,false);
}
// A physically valid but ineligible panel can still run a native baseline.
for(const d of [edit([10,3,1.2],0),edit([8.5,.12,1.2],270),edit([8.9,.12,1.2],90,5.8e9)]){
  const check=c.getPlacementChecks(d);assert.equal(check.valid,true);assert.equal(check.eligible,false);assert.ok(c.validatePlacement(d));assert.equal(d.geometricPaths.metasurface.clear,false);
}
assert.equal(c.getPlacementChecks(edit([8.3,.12,1.2],90,5.8e9)).withinAngleLimit,false);
assert.equal(c.getPlacementChecks(edit([8.3,.12,1.2],90,60e9)).withinAngleLimit,true);
const widened=c.deriveDefinition(base,{angleLimitDeg:60,phaseDesign:'closed_form_focus_v1',risPlacement:{positionM:[8.3,.12,1.2],yawDeg:90}});
assert.equal(widened.ris.angleLimitDeg,60);assert.equal(widened.ris.phaseDesign,'closed_form_focus_v1');
assert.equal(c.getPlacementChecks(widened).withinAngleLimit,true);assert.ok(c.getPlacementChecks(widened).reason.includes('60'));
for(const options of [{angleLimitDeg:61},{angleLimitDeg:true},{phaseDesign:'estimated'},{phaseDesign:null}])assert.throws(()=>c.deriveDefinition(base,options));
for(const options of [{frequencyHz:6e9},{frequencyHz:'60000000000'},{frequencyHz:true},{risPlacement:{positionM:[NaN,3,1.2],yawDeg:90}},{risPlacement:{positionM:[10,3,1.2],yawDeg:361}},{risPlacement:{positionM:[10,3,1.2],yawDeg:90,hidden:true}},{notAField:1}])assert.throws(()=>c.deriveDefinition(base,options));
assert.equal(JSON.stringify(base),raw);console.log('Frequency, transform, collision, overlap, bounds and eligibility boundaries passed');
''', str(STATIC/'scene-house-configuration.js'),str(STATIC/'scenes/retained-v1/house-reference.json')],capture_output=True,text=True,timeout=20)
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize('frequency', [5.8e9,60e9])
@pytest.mark.parametrize('phase_options', [{},{'angleLimitDeg':60,'phaseDesign':'closed_form_focus_v1'}])
def test_python_and_javascript_configuration_parity(tmp_path,frequency,phase_options):
    base = house_scene.load_source()
    requests = [{'scenePreset':'house_reference','gridStepM':1.,'maxCandidates':1,'frequencyHz':frequency,
                 'risPlacement':{'positionM':[10,3,1.2],'yawDeg':yaw},**phase_options}
                for yaw in [0,90,35,-125,360]]
    fixtures = [{'request':request,'definition':effective_definition(request,base)} for request in requests]
    fixture = tmp_path/'parity.json'
    fixture.write_text(json.dumps({'base':base,'cases':fixtures}),encoding='utf-8')
    completed = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={window:{},structuredClone,TextEncoder,TextDecoder,Uint8Array};vm.runInNewContext(fs.readFileSync(require('node:path').join(require('node:path').dirname(process.argv[1]),'yaml-data.js'),'utf8'),sandbox);vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const c=sandbox.window.MetaClawHouseConfiguration,{base,cases}=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
for(const test of cases){const d=c.deriveDefinition(base,test.request);assert.equal(c.definitionsMatch(test.definition,d),true,'Python/JS drift for yaw'+test.request.risPlacement.yawDeg);assert.equal(c.getPlacementChecks(d).valid,true);}
console.log('Five cardinal/noncardinal Python/JS definitions agree');
''',str(STATIC/'scene-house-configuration.js'),str(fixture)],capture_output=True,text=True,timeout=20)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _identity(definition):
    import hashlib
    from metaclaw_core.yaml_io import dumps
    return hashlib.sha256(dumps(definition, sort_keys=True).encode('utf-8')).hexdigest()


@pytest.mark.parametrize('preset', ['house_reference', 'city_reference'])
def test_every_submitted_edit_yields_a_distinct_effective_definition_identity_in_python_and_javascript(tmp_path, preset):
    """Frequency, pose, yaw, angle limit, phase design, baseline model and depth each change the effective identity."""
    from metaclaw_solvers.sionna_ris.scene import request_contract
    base = house_scene.load_source(preset)
    city = preset == 'city_reference'
    nominal = {'scenePreset': preset, 'gridStepM': 20. if city else 1., 'maxCandidates': 1,
               'frequencyHz': 900e6 if city else 60e9, 'phaseDesign': 'closed_form_focus_v1', 'angleLimitDeg': 60,
               'risPlacement': {'positionM': [201., 139., 6.] if city else [8.5, .12, 1.2], 'yawDeg': 45. if city else 90.}}
    edits = [{'risPlacement': {'positionM': [201., 139., 6.2] if city else [8.6, .3, 1.35], 'yawDeg': nominal['risPlacement']['yawDeg']}},
             {'risPlacement': {'positionM': nominal['risPlacement']['positionM'], 'yawDeg': 43. if city else 75.}},
             {'maxReflectionDepth': 1}, {'maxReflectionDepth': 3}]
    if not city:
        edits += [{'frequencyHz': 5.8e9}, {'angleLimitDeg': 45}, {'baselineModel': 'wall_penetration_v1'}]
    requests = [request_contract(nominal)] + [request_contract({**nominal, **edit}) for edit in edits]
    definitions = [effective_definition(r, base) for r in requests]
    identities = [_identity(d) for d in definitions]
    assert len(set(identities)) == len(identities), 'an edit did not change the effective definition'
    # An explicit default is the same physics as an implicit default.
    assert _identity(effective_definition(request_contract({**nominal, 'maxReflectionDepth': 2, 'baselineModel': 'native_specular_v1'}), base)) == identities[0]
    depth1 = definitions[3]
    assert depth1['solver']['maxReflectionDepth'] == 1 and definitions[0]['solver']['maxReflectionDepth'] == 2
    if not city:
        assert definitions[-1]['solver']['baselineModel'] == 'wall_penetration_v1' and 'baselineModel' not in definitions[0]['solver']
    fixture = tmp_path / 'identity.json'
    fixture.write_text(json.dumps({'base': base, 'requests': requests, 'definitions': definitions}), encoding='utf-8')
    completed = subprocess.run([shutil.which('node'), '-e', r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={window:{},structuredClone,TextEncoder,TextDecoder,Uint8Array};vm.runInNewContext(fs.readFileSync(require('node:path').join(require('node:path').dirname(process.argv[1]),'yaml-data.js'),'utf8'),sandbox);vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const c=sandbox.window.MetaClawHouseConfiguration,{base,requests,definitions}=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const derived=requests.map(r=>c.deriveDefinition(base,r));
derived.forEach((d,i)=>{assert.equal(c.definitionsMatch(definitions[i],d),true,'Python/JS drift for edit '+i);});
for(let i=0;i<derived.length;i++)for(let j=0;j<derived.length;j++)if(i!==j)assert.equal(c.definitionsMatch(derived[i],derived[j]),false,'edits '+i+' and '+j+' are indistinguishable');
assert.equal(derived[3].solver.maxReflectionDepth,1);
console.log('distinct effective definitions: '+derived.length);
""", str(STATIC / 'scene-house-configuration.js'), str(fixture)], capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_city_rejects_the_penetration_baseline_on_both_sides():
    from metaclaw_solvers.sionna_ris.scene import request_contract
    with pytest.raises(ValueError, match='only for house_reference'):
        request_contract({'scenePreset': 'city_reference', 'baselineModel': 'wall_penetration_v1'})
    for bad in [{'baselineModel': 'estimated'}, {'maxReflectionDepth': 4}, {'maxReflectionDepth': 2.}, {'maxReflectionDepth': True}]:
        with pytest.raises(ValueError):
            request_contract({'scenePreset': 'house_reference', **bad})
    completed = subprocess.run([shutil.which('node'), '-e', r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={window:{},structuredClone,TextEncoder,TextDecoder,Uint8Array};vm.runInNewContext(fs.readFileSync(require('node:path').join(require('node:path').dirname(process.argv[1]),'yaml-data.js'),'utf8'),sandbox);vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const c=sandbox.window.MetaClawHouseConfiguration,city=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),house=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
assert.throws(()=>c.deriveDefinition(city,{baselineModel:'wall_penetration_v1'}));
for(const bad of [{baselineModel:'estimated'},{maxReflectionDepth:4},{maxReflectionDepth:2.5}])assert.throws(()=>c.deriveDefinition(house,bad));
assert.equal(c.deriveDefinition(house,{baselineModel:'wall_penetration_v1'}).solver.baselineModel,'wall_penetration_v1');
assert.equal(c.deriveDefinition(city,{maxReflectionDepth:3}).solver.maxReflectionDepth,3);
""", str(STATIC / 'scene-house-configuration.js'), str(STATIC / 'scenes/retained-v1/city-reference.json'), str(STATIC / 'scenes/retained-v1/house-reference.json')], capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_stale_result_cannot_be_repainted_onto_a_moved_panel():
    """A retained native result is bound to its own pose: a moved draft rejects it on request and on definition."""
    fixture = Path(__file__).with_name('fixtures') / 'native-house-moved-60ghz.json'
    completed = subprocess.run([shutil.which('node'), '-e', r"""
const fs=require('node:fs'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const sandbox={window:{},structuredClone,TextEncoder,TextDecoder,Uint8Array};
for(const name of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js','scene-house-contract.js'])vm.runInNewContext(fs.readFileSync(process.argv[1]+'/'+name,'utf8'),sandbox);
const validate=sandbox.window.MetaClawHouseContract.validateResult,r=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const raw=fs.readFileSync(process.argv[3]),base=JSON.parse(raw),digest=crypto.createHash('sha256').update(raw).digest('hex');
assert.ok(validate(r,r.request,base,digest).metasurface,'retained moved case admits against its own request');
// The draft moved on after the job started: the old result must not be painted onto the new pose.
const moved={...r.request,risPlacement:{positionM:[8.7,.3,1.35],yawDeg:75}};
assert.throws(()=>validate(r,moved,base,digest),/job\/request mismatch/);
const rotated={...r.request,risPlacement:{positionM:r.request.risPlacement.positionM,yawDeg:80}};
assert.throws(()=>validate(r,rotated,base,digest),/job\/request mismatch/);
// Forging the request inside the result is caught by the effective-definition binding.
const forged=structuredClone(r);forged.request=moved;
assert.throws(()=>validate(forged,moved,base,digest),/displayed house differs from requested effective house/);
const deeper={...r.request,maxReflectionDepth:1};
assert.throws(()=>validate(r,deeper,base,digest),/job\/request mismatch/);
console.log('stale repaint rejected');
""", str(STATIC), str(fixture), str(STATIC / 'scenes/retained-v1/house-reference.json')], capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
