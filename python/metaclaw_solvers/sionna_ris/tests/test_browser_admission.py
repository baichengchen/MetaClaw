"""Actual native fixture admission and negative tampering, without a native solve."""
from pathlib import Path
import shutil
import subprocess
import pytest


@pytest.mark.parametrize('name,winner',[('native-conference.json','baseline'),('native-shadow.json','candidate-009')])
def test_browser_recomputes_actual_native_power_objective_geometry_and_best(name,winner):
    root=Path(__file__).resolve().parents[3]
    script=root/'simulation/static/scene-ris.js'
    fixture=Path(__file__).with_name('fixtures')/name
    result=subprocess.run([shutil.which('node'),'-e',r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const context={window:{},document:{getElementById:()=>null},TextEncoder,TextDecoder,Uint8Array,structuredClone};
vm.runInNewContext(fs.readFileSync(require('node:path').join(require('node:path').dirname(process.argv[1]),'yaml-data.js'),'utf8'),context);
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),context);
const validate=context.window.MetaClawNativeRIS.validateResult;
const native=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
assert.equal(validate(native,native.request).best.id,process.argv[3]);
const admitted=validate(native,native.request);
assert.equal(admitted.best,process.argv[3]==='baseline'?native.baseline:native.candidates.find(x=>x.id===process.argv[3]));
// JSON object key order is not part of the native result contract.
const reordered=structuredClone(native);
reordered.best=Object.fromEntries(Object.entries(reordered.best).reverse());
assert.equal(validate(reordered,native.request).best.id,process.argv[3]);
const reject=mutate=>{const x=structuredClone(native);mutate(x);assert.throws(()=>validate(x,native.request));};
reject(x=>x.baseline.channel[0][0]*=2);
reject(x=>x.baseline.pathGainLinear[0]*=2);
reject(x=>x.candidates[0].objectiveDbm+=1);
reject(x=>x.candidates[0].placement.normal=[-1,0,0]);
reject(x=>x.candidates[0].placement.incidenceAngleDeg=0);
reject(x=>x.candidates.pop());
reject(x=>x.best=x.candidates[0]);
reject(x=>x.scene.receiversM[0][2]=.5);
reject(x=>x.request.gridStepM=1);
reject(x=>x.native.versions.sionna='2.0.1');
reject(x=>x.baseline.objectiveReceiverIndices=[0]);
reject(x=>x.request.scenePreset=native.request.scenePreset==='partition_shadow'?'open_room':'partition_shadow');
// A duplicated best record must match the validated winner in all displayed/exported fields.
reject(x=>x.best.receivedPowerDbm[0]+=20);
reject(x=>x.best.objectiveDbm+=20);
reject(x=>x.best.channel[0][0]*=2);
reject(x=>x.best.seconds+=20);
reject(x=>x.best.receivedPowerDbm.pop());
reject(x=>x.best.unverifiedField='extra');
if(native.best.placement){
  reject(x=>x.best.placement.positionM=[1,1,1]);
  reject(x=>x.best.phaseProfileRad[0][0]+=1);
}
console.log('Actual native fixture admission and selected-record tamper cases passed');
''',str(script),str(fixture),winner],capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr
