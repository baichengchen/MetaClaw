"""Execute shipped browser handlers to prove editable sampling reaches requests."""
from pathlib import Path
import shutil
import subprocess


def test_unit_cell_and_filter_submit_the_edited_native_sample_count():
    root = Path(__file__).parent
    code = r'''
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const root=process.argv[1], requests=[];
class Element {
 constructor(value=''){this.value=value;this.disabled=false;this.events={};this.style={};this.clears=0;}
 addEventListener(name,fn){this.events[name]=fn;} append(){} replaceChildren(){this.clears++;}
}
const fields={};
for(const [id,value] of Object.entries({ucFrequency:'77',ucEdge:'.5',ucVoid:'.25',ucPitch:'.6',ucMaterial:'PLA',ucEr:'2.55',ucLoss:'.01',ucSweepPoints:'9'}))fields[id]=new Element(value);
for(const id of ['unitCellPanel','unitCellStatus','runUnitCell','buildUnitCell','unitCellResult'])fields[id]=new Element();
fields.unitCellPanel.querySelectorAll=()=>Object.keys(fields).filter(x=>x.startsWith('uc')).map(x=>fields[x]);
const context={document:{getElementById:id=>fields[id],createElement:()=>new Element()},window:{addEventListener(){},renderGeometryIR(){}},console,TextEncoder,TextDecoder,
 fetch:async(url,options)=>{if(!options?.body)return {ok:true,text:async()=>wire({success:true,samples:[{frequencyHz:1,s11Db:-1},{frequencyHz:2,s11Db:-2}]})};assert.equal(options.headers['Content-Type'],'application/yaml');const request=context.MetaClawYaml.parse(options.body);requests.push({url,request});return {ok:true,text:async()=>wire({success:true,request,geometry_ir:[],dimensions:{edge_mm:1,void_mm:.5,wall_mm:.25,pitch_mm:1.2},compatibility:{compatible:true},assumptions:[]})}}};
vm.runInNewContext(fs.readFileSync(root+'/static/yaml-data.js','utf8'),context);
// Move the mock object into the codec's VM realm before strict plain-data serialization.
const wire=value=>context.MetaClawYaml.serialize(context.MetaClawYaml.parse(JSON.stringify(value)));
vm.runInNewContext(fs.readFileSync(root+'/static/native-design-workflow.js','utf8'),context);
(async()=>{
 await fields.buildUnitCell.events.click();
 assert.equal(fields.runUnitCell.disabled,false,fields.unitCellStatus.textContent);
 const previousClears=fields.unitCellResult.clears;
 fields.ucSweepPoints.value='21';fields.ucSweepPoints.events.input();
 assert.equal(fields.runUnitCell.disabled,true,'Changing sweep invalidates the prepared native request');
 assert(fields.unitCellResult.clears>previousClears,'Old native chart is cleared when the request changes');
 await fields.buildUnitCell.events.click();
 assert.deepEqual(requests.map(x=>x.request.sweep_points),[9,21]);
 await assert.rejects(context.window.MetaClawNativeHfss.trace('old-job',fields.unitCellResult,()=>false),/earlier geometry/,'A late artifact cannot be plotted into changed geometry');
 const html=fs.readFileSync(root+'/templates/filter.html','utf8');
 const body=html.split('async function runValidateHfss() {')[1].split('\n// ---------------------------------------------------------------- events')[0];
 const sent=[];
 for(const count of [9,21]){
  const values={validateBtn:new Element(),designBtn:new Element(),filterEngine:new Element(),hfssSweepPoints:new Element(String(count))};
  const run=new Function('state','document','setBusy','postJson','setStatus','syncHfssButton','isNuhertzSelected','return (async function(){'+body+')();');
  await run({design:{geometry:{id:'real-current-layout'}},hfssJobId:null},{getElementById:id=>values[id]},()=>{},async(url,payload)=>{sent.push({url,payload});return {ok:false,data:{error:'Stop after captured preparation request'}}},()=>{},()=>{},()=>false);
 }
 assert.deepEqual(sent.map(x=>x.payload.sweep_points),[9,21]);
 assert(sent.every(x=>x.url==='/api/filter/canonical-hfss'&&x.payload.geometry.id==='real-current-layout'));
})().catch(e=>{console.error(e);process.exitCode=1});
'''
    result = subprocess.run([shutil.which("node"), "-e", code, str(root)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_unit_cell_missing_material_values_alarm_without_submitting_or_defaulting():
    root = Path(__file__).parent
    code = r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync(process.argv[1]+'/static/native-design-workflow.js','utf8');
class Element {
 constructor(value=''){this.value=value;this.events={};this.style={};this.attributes={};}
 addEventListener(name,fn){this.events[name]=fn;} append(){} replaceChildren(){}
 setAttribute(name,value){this.attributes[name]=value;} removeAttribute(name){delete this.attributes[name];}
 focus(){this.focused=true;}
}
(async()=>{
 for(const [id,bad,label] of [['ucLoss','','loss tangent'],['ucEr','n/a','permittivity'],['ucMaterial','  ','Material name'],['ucFrequency','Infinity','Frequency']]){
  const fields={};let requests=0;
  for(const [key,value] of Object.entries({ucFrequency:'77',ucEdge:'.5',ucVoid:'.25',ucPitch:'.6',ucMaterial:'PLA',ucEr:'2.55',ucLoss:'.01',ucSweepPoints:'9'}))fields[key]=new Element(value);
  for(const key of ['unitCellPanel','unitCellStatus','runUnitCell','buildUnitCell','unitCellResult'])fields[key]=new Element();
  fields.unitCellPanel.querySelectorAll=()=>Object.keys(fields).filter(x=>x.startsWith('uc')).map(x=>fields[x]);
  vm.runInNewContext(source,{document:{getElementById:key=>fields[key]},window:{addEventListener(){}},fetch:()=>{requests++;throw Error('Invalid input reached API');}});
  fields[id].value=bad;
  await fields.buildUnitCell.events.click();
  assert.equal(requests,0);assert.equal(fields[id].value,bad);
  assert.equal(fields[id].attributes['aria-invalid'],'true');assert(fields[id].focused);
  assert.equal(fields.unitCellStatus.attributes.role,'alert');assert(fields.unitCellStatus.textContent.includes(label));
  assert.equal(fields.runUnitCell.disabled,true);
 }
})().catch(e=>{console.error(e);process.exitCode=1});
'''
    result = subprocess.run([shutil.which("node"), "-e", code, str(root)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
