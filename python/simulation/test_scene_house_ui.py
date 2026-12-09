"""Isolated controller lifecycle checks, not browser/native execution evidence.

HTTP, DOM and the viewer are stubs; configuration and admission are real.
The 5.8 GHz fixture is admitted only for explicit legacy requests. Scenarios
named mock_* inject admitted values to test configured presentation/races;
they are not evidence of a configured 60 GHz native solve.
"""
from pathlib import Path
from html.parser import HTMLParser
import json
import shutil
import subprocess

import pytest

from metaclaw_core.scene_coverage import coverage_solver_catalog


HARNESS = r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
// The harness runs from a file; keep the historical argv positions (argv[1..9] are the fixtures).
process.argv.splice(1,1);
const path=require('node:path'),staticDir=path.dirname(process.argv[2]);
vm.runInThisContext(fs.readFileSync(path.join(staticDir,'yaml-data.js'),'utf8'));
const yaml=globalThis.MetaClawYaml;
const legacyRaw=fs.readFileSync(path.join(path.dirname(process.argv[1]),'retained-v1',path.basename(process.argv[1]).replace('.yaml','.json')));
const sourceRaw=fs.readFileSync(process.argv[1]),controller=fs.readFileSync(process.argv[2],'utf8'),contract=fs.readFileSync(process.argv[3],'utf8');
const actual=JSON.parse(fs.readFileSync(process.argv[4],'utf8')),scenario=process.argv[5],configuration=fs.readFileSync(process.argv[6],'utf8');
const solverModule=fs.readFileSync(process.argv[7],'utf8'),catalog=JSON.parse(process.argv[8]),phaseModule=fs.readFileSync(process.argv[9],'utf8');
const hash=crypto.createHash('sha256').update(sourceRaw).digest('hex');
const id='a'.repeat(32),storageKey='metaclaw.house-native-job.v2',draftKey='metaclaw.house-draft.v1';
const requested={scenePreset:'house_reference',gridStepM:1,maxCandidates:1};
const phaseOptions={phaseDesign:'closed_form_focus_v1',angleLimitDeg:60};
const configured={...requested,frequencyHz:60e9,risPlacement:{positionM:[8.5,.12,1.2],yawDeg:90},...phaseOptions};
// A saved legacy draft (no frequency/pose) is submitted explicitly at the base 5.8 GHz and reference pose.
const legacyExplicit={...requested,frequencyHz:5.8e9,risPlacement:{positionM:[8.5,.12,1.2],yawDeg:90},...phaseOptions};
const copy=value=>JSON.parse(JSON.stringify(value));
const equal=(a,b)=>assert.deepEqual(copy(a),copy(b));
const flush=async()=>{for(let i=0;i<16;i++)await new Promise(resolve=>setImmediate(resolve));};
function statusFor(mode){
  const status={schema:'metaclaw.sionna-ris-status/1',ready:true,native:{versions:{sionna:'0.19.2'}},supportedScenePresets:['house_reference','city_reference'],houseGeometrySha256:hash,sceneSourceFormats:{house_reference:'metaclaw.coverage-source/yaml/2',city_reference:'metaclaw.coverage-source/yaml/2'},sceneGeometrySha256:{house_reference:hash,city_reference:hash},activeJobId:null,houseConfiguration:{schema:'metaclaw.house-configuration/1',movableRis:true,frequencyHz:[5.8e9,60e9]}};
  status.sceneConfigurations={house_reference:{schema:'metaclaw.coverage-configuration/1',movableRis:true,frequencyHz:[5.8e9,60e9],gridStepM:[.5,1],phaseDesigns:['closed_form_focus_v1'],angleLimitDeg:[45,60]},city_reference:{schema:'metaclaw.coverage-configuration/1',movableRis:true,frequencyHz:[900e6],gridStepM:[10,20],phaseDesigns:['closed_form_focus_v1'],angleLimitDeg:[60]}};
  if(mode==='legacy')delete status.supportedScenePresets;
  if(mode==='mismatch'){status.houseGeometrySha256='0'.repeat(64);status.sceneGeometrySha256.house_reference='0'.repeat(64);}
  if(mode==='missing'){status.ready=false;status.reason='Native RIS service unavailable: connection refused';}
  if(mode==='no_configuration'){delete status.houseConfiguration;delete status.sceneConfigurations;}
  if(mode==='unsupported_frequency'){status.houseConfiguration.frequencyHz=[5.8e9];status.sceneConfigurations.house_reference.frequencyHz=[5.8e9];}
  if(mode==='wrong_solver')status.solverId='witwin-rayd';
  if(mode==='source_format')delete status.sceneSourceFormats;
  return status;
}
async function boot(options={}){
  const elements=new Map(),calls=[],draws=[],storage=options.storage||new Map(),timeouts=new Map();let nextTimer=1;
  if(['mock_bounded_submission','mock_persisted_resume','null_power_and_coverage','separate_control_winner','legacy_persisted_source_mismatch'].includes(scenario)&&!storage.has(draftKey))storage.set(draftKey,JSON.stringify({source_format:'metaclaw.coverage-source/yaml/2',geometryHash:hash,request:requested}));
  const element=id=>{
    if(!elements.has(id)){
      const item={id,textContent:'',hidden:['houseResults','coverageLegend'].includes(id),disabled:['coverageMode','downloadHouse'].includes(id),dataset:{},checked:true,handlers:{},attributes:{},getContext(){return {fillStyle:'',fillRect(){}};},replaceChildren(...children){this.textContent=children.map(child=>child.textContent).join(' ');},addEventListener(type,handler){this.handlers[type]=handler;},setAttribute(key,value){this.attributes[key]=value;}};
      let value=id==='pathMode'?'both':id==='coverageMode'?'off':'';
      Object.defineProperty(item,'value',{get:()=>value,set:next=>{value=String(next);}});elements.set(id,item);
    }return elements.get(id);
  };
  let viewerOptions,effectiveDefinition;
  const viewer={setPhaseProfile:data=>draws.push({kind:'phase',data:copy(data)}),setPaths:data=>draws.push({kind:'paths',data:copy(data)}),setCoverage:data=>draws.push({kind:'coverage',data:copy(data)}),setVisible(){},focus(){},setView(){},setWallMode(){},setEditing(){},setDefinition(value){effectiveDefinition=copy(value);draws.push({kind:'definition',data:effectiveDefinition});this.setPaths({baseline:[],metasurface:[],native:false});this.setCoverage(null);}};
  let jobReads=0,posts=0,phase=options.running?'running':'completed',serverRequest=copy(options.jobRequest||requested);
  // Persisted drafts/jobs are stored as YAML by the controller; JSON test seeds parse the same way.
  try{serverRequest=copy(options.jobRequest||yaml.parse(storage.get(storageKey)).request);}catch(_){}
  const fetch=async(url,settings={})=>{
    calls.push({url,settings});
    if(options.unpaired&&url.startsWith('/api/'))throw Object.assign(new Error('Needs runtime · pair in Dashboard'),{code:'runtime_unpaired'});
    if(options.unreachable?.(url))throw new TypeError('Failed to fetch');
    if(url.startsWith('/static/scenes/')){const raw=url.includes('/retained-v1/')?legacyRaw:sourceRaw;return {ok:true,status:200,arrayBuffer:async()=>raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength)};}
    let data,status=200;
    if(url==='/api/scene/native-ris/solvers'){
      data=copy(catalog);if(options.badCatalog)data.solvers[1].jobSchema='metaclaw.sionna-ris-job/1';
    }
    else if(url.startsWith('/api/scene/native-ris/solvers/witwin-rayd/')){
      data={schema:'metaclaw.witwin-ris-status/1',solverId:'witwin-rayd',ready:false,code:'witwin_service_unavailable',reason:'Native WiTwin service unavailable: connection refused'};
      if(!url.endsWith('/status')){status=501;data.error=data.reason;}
    }
    else if(url==='/api/scene/native-ris/solvers/sionna/status')data=statusFor(options.statusMode);
    else if(url==='/api/scene/native-ris/solvers/sionna/jobs'&&settings.method==='POST'){
      posts++;serverRequest=yaml.parse(settings.body);data={schema:'metaclaw.sionna-ris-job/1',id,status:'queued',request:serverRequest};status=202;
      if(options.wrongPostSchema)data.schema='metaclaw.witwin-job/1';
    }
    else if(url.endsWith('/jobs/'+id+'/result')){
      data=copy(actual);if(scenario.startsWith('mock_')){data.request=copy(serverRequest);data.scene.source_format=data.binding.source_format='metaclaw.coverage-source/yaml/2';}
      if(options.corruptSource)data.binding.geometrySourceSha256='0'.repeat(64);
      if(options.wrongResultSolver)data.solverId='witwin-rayd';
    }
    else if(url.endsWith('/jobs/'+id)){
      jobReads++;data={schema:'metaclaw.sionna-ris-job/1',id,status:phase,request:copy(serverRequest),progress:{stage:phase==='running'?'baseline_native_solve':phase,elapsedSeconds:2}};
      if(options.wrongJobSolver)data.solverId='witwin-rayd';
      if(options.wrongJobId)data.id='b'.repeat(32);
    }
    else throw new Error('Unexpected software-test HTTP route '+url);
    return {ok:true,status,text:async()=>yaml.serialize(data)};
  };
  const location={href:'http://127.0.0.1:8505/scene'+(options.search||''),search:options.search||'',assign(url){this.href=String(url);this.search=new URL(url).search;calls.push({navigation:this.href});}};
  const sandbox={structuredClone,TextEncoder,window:{location,history:{replaceState(_a,_b,url){location.href=String(url);location.search=new URL(url).search;}},MetaClawHouseViewer:{create:settings=>{viewerOptions=settings;effectiveDefinition=copy(settings.definition);return viewer;}}},document:{getElementById:element,createElement:()=>({textContent:'',style:{}})},fetch,URL,URLSearchParams,
    crypto:{subtle:{digest:async(_,bytes)=>crypto.createHash('sha256').update(new Uint8Array(bytes)).digest()}},TextDecoder,Uint8Array,
    AbortSignal:{timeout:()=>({softwareTestSignal:true})},localStorage:{getItem:key=>storage.get(key)||null,setItem:(key,value)=>storage.set(key,value)},
    setTimeout:(handler,delay)=>{const key=nextTimer++;timeouts.set(key,{handler,delay});return key;},clearTimeout:key=>timeouts.delete(key)};
  vm.runInNewContext(fs.readFileSync(path.join(staticDir,'yaml-data.js'),'utf8'),sandbox);vm.runInNewContext('globalThis.structuredClone = value => MetaClawYaml.parse(MetaClawYaml.serialize(value));',sandbox);vm.runInNewContext(fs.readFileSync(path.join(staticDir,'scene-coverage-source.js'),'utf8'),sandbox);vm.runInNewContext(configuration,sandbox);vm.runInNewContext(phaseModule,sandbox);vm.runInNewContext(contract,sandbox);vm.runInNewContext(solverModule,sandbox);
  if(scenario.startsWith('mock_')){
    // Software presentation seam, explicitly not a native 60 GHz fixture.
    sandbox.window.MetaClawHouseContract.validateResult=(data,expected,_source,geometryHash)=>{
      equal(data.request,expected);assert.equal(geometryHash,hash);
      return {baseline:copy(actual.baseline),metasurface:copy(actual.candidates[0]),best:copy(actual.candidates[0])};
    };
  }
  if(options.presented){sandbox.window.MetaClawHouseContract.validateResult=()=>options.presented;}
  vm.runInNewContext(controller,sandbox);await flush();
  assert.equal(element('sceneLoading').hidden,true,element('sceneLoading').textContent);
  return {elements,calls,draws,storage,viewer,sandbox,element,posts:()=>posts,jobReads:()=>jobReads,definition:()=>effectiveDefinition,
    click:async target=>{await element(target).handlers.click();await flush();},change:async(target,value)=>{element(target).value=value;await element(target).handlers.change();await flush();},
    input:async(target,value)=>{element(target).value=value;await element(target).handlers.input();await flush();},
    move:async(positionM,yawDeg=90)=>{viewer.setPaths({baseline:[],metasurface:[],native:false});viewer.setCoverage(null);const placement=()=>vm.runInContext('({positionM:['+positionM.join(',')+'],yawDeg:'+yawDeg+'})',sandbox);viewerOptions.onRisPreview(placement());viewerOptions.onRisChange(placement());await flush();},
    finish:async()=>{phase='completed';const pending=[...timeouts.values()][0];assert(pending,'expected an owned poll timer');timeouts.clear();await pending.handler();await flush();}};
}
function noNative(app){
  assert.equal(app.element('houseResults').hidden,true);assert.equal(app.sandbox.window.__houseResult,undefined);
  assert.equal(app.element('coverageMode').disabled,true);assert.equal(app.element('downloadHouse').disabled,true);
  assert.equal(app.draws.filter(item=>item.kind==='paths').at(-1).data.native,false);
  assert.equal(app.draws.filter(item=>item.kind==='coverage').at(-1)?.data??null,null);
}
(async()=>{
  if(['legacy','mismatch','missing','no_configuration','unsupported_frequency','source_format'].includes(scenario)){
    const app=await boot({statusMode:scenario});
    assert.equal(app.element('runHouse').disabled,true);
    const expected=scenario==='legacy'?'needs the selected scene update':scenario==='mismatch'?'geometry differs':scenario==='missing'?'connection refused':scenario==='unsupported_frequency'?'closed-form phase and angle-limit update':scenario==='source_format'?'source format':'movable-RIS / frequency update';
    assert.ok(app.element('houseSolverStatus').textContent.includes(expected));
    assert.equal(app.element('houseSolverStatus').dataset.state,'unavailable');
    assert.equal(app.draws.filter(item=>item.kind==='paths').at(-1).data.native,false);
    assert.equal(app.element('houseResults').hidden,true);assert.equal(app.sandbox.window.__houseResult,undefined);
    await app.click('runHouse');assert.equal(app.posts(),0);
  } else if(scenario==='legacy_source_saved_job'){
    const oldHash=crypto.createHash('sha256').update(legacyRaw).digest('hex'),storage=new Map();
    storage.set(draftKey,JSON.stringify({geometryHash:oldHash,request:requested}));
    storage.set(storageKey,JSON.stringify({geometryHash:oldHash,id,request:requested}));
    const oldDraft=storage.get(draftKey),oldJob=storage.get(storageKey);
    const app=await boot({storage});
    assert.equal(app.element('houseResults').hidden,false,app.element('houseProgress').textContent);
    assert.equal(app.sandbox.window.__houseResult.binding.geometrySourceSha256,oldHash);
    assert.equal(storage.get(draftKey),oldDraft);assert.equal(storage.get(storageKey),oldJob);
    assert.equal(app.posts(),0);
  } else if(scenario==='mock_bounded_submission'){
    const app=await boot();assert.equal(app.element('runHouse').disabled,false);
    await app.click('runHouse');assert.equal(app.posts(),1);
    const post=app.calls.find(call=>call.settings.method==='POST');assert.deepEqual(yaml.parse(post.settings.body),legacyExplicit);
    assert.equal(app.element('houseResults').hidden,false);assert.equal(app.element('coverageMode').disabled,false);
    assert.equal(app.element('nativeBaseline').textContent,'-76.38 dBm');assert.equal(app.element('nativeMetasurface').textContent,'-35.34 dBm');
    assert.equal(app.element('nativeGain').textContent,'+41.04 dB');
    assert.equal(app.draws.filter(item=>item.kind==='paths').at(-1).data.native,true);
    const saved=yaml.parse(app.storage.get(storageKey));assert.equal(saved.id,id);assert.equal(saved.geometryHash,hash);assert.deepEqual(saved.request,legacyExplicit);
  } else if(scenario==='mock_persisted_resume'){
    const first=await boot({running:true});await first.click('runHouse');assert.equal(first.posts(),1);assert.equal(first.element('runHouse').disabled,true);
    const resumed=await boot({storage:first.storage});assert.equal(resumed.posts(),0);assert.equal(resumed.jobReads(),2);
    assert.equal(resumed.element('houseResults').hidden,false);assert.ok(resumed.calls.some(call=>call.url.endsWith('/result')));
    await resumed.click('checkHouseSolver');assert.equal(resumed.posts(),0);assert.equal(resumed.jobReads(),3);
  } else if(scenario==='linked_job'){
    const app=await boot({search:'?job='+id});assert.equal(app.posts(),0);assert.equal(app.jobReads(),2);
    equal(app.sandbox.window.__houseDraft,requested);assert.equal(app.element('frequency').textContent,'5.8 GHz');
    assert.equal(app.element('houseResults').hidden,false);assert.equal(app.element('nativeGain').textContent,'+41.04 dB');
  } else if(scenario==='invalid_linked_job'){
    const app=await boot({search:'?job=../invalid'});assert.equal(app.posts(),0);assert.equal(app.jobReads(),0);
    assert.equal(app.element('houseResults').hidden,true);assert.equal(app.element('runHouse').disabled,false);
  } else if(scenario==='mismatched_persisted_job'){
    const storage=new Map([[storageKey,JSON.stringify({id,geometryHash:'0'.repeat(64),request:requested})]]);
    const app=await boot({storage});assert.equal(app.posts(),0);assert.equal(app.jobReads(),0);assert.equal(app.element('runHouse').disabled,false);
  } else if(scenario==='null_power_and_coverage'){
    const baseline=structuredClone(actual.baseline),metasurface=structuredClone(actual.candidates[0]);
    baseline.objectiveDbm=null;baseline.targetPaths.paths=[];baseline.receivedPowerDbm.fill(null);
    baseline.zoneStatistics.fullGrid.meanReachablePowerDbm=null;baseline.zoneStatistics.fullGrid.reachableSampleCount=0;
    const app=await boot({presented:{baseline,metasurface,best:metasurface}});await app.click('runHouse');
    assert.equal(app.element('nativeBaseline').textContent,'No resolved path');assert.equal(app.element('nativeGain').textContent,'Not comparable');
    assert.ok(app.element('nativeGridSummary').textContent.includes('mean No resolved path'));
    assert.equal(app.element('baselineBounces').textContent,'No resolved route');
    await app.change('coverageMode','baseline');
    const data=app.draws.filter(item=>item.kind==='coverage').at(-1).data;
    assert.ok(data.powersDbm.every(value=>value===null));assert.equal(app.element('coverageLegend').hidden,false);
  } else if(scenario==='separate_control_winner'){
    const baseline=structuredClone(actual.baseline),metasurface=structuredClone(actual.candidates[0]);
    metasurface.objectiveDbm=baseline.objectiveDbm-5;
    const app=await boot({presented:{baseline,metasurface,best:baseline}});await app.click('runHouse');
    assert.equal(app.element('nativeGain').textContent,'-5.00 dB');assert.equal(app.element('nativeMetasurface').textContent,'-81.38 dBm');
    assert.equal(app.element('nativeBest').textContent,'Best: without surface');assert.equal(app.element('nativeBest').hidden,false);assert.equal(app.element('nativeGridDetails').hidden,false);assert.ok(!app.element('nativeGridSummary').textContent.includes('remain open'));
    const paths=app.draws.filter(item=>item.kind==='paths').at(-1).data;
    assert.ok(paths.metasurface.length>0&&paths.metasurface.every(path=>path.type==='ris'));
  } else if(scenario==='default_60ghz_draft'){
    const app=await boot();equal(app.sandbox.window.__houseDraft,configured);assert.equal(app.element('operatingFrequency').value,'60000000000');
    assert.equal(app.element('frequency').textContent,'60 GHz');assert(Math.abs(app.definition().ris.sizeM[0]-.07994465546666667)<1e-12);
    assert.equal(app.element('runHouse').disabled,false);assert.equal(app.posts(),0);
    assert.equal(app.sandbox.window.__housePhaseDesign.rows,32);assert.equal(app.sandbox.window.__housePhaseDesign.angleLimitDeg,60);
    assert.equal(app.element('phaseCanvas').width,256);assert.equal(app.element('phaseState').textContent,'Closed-form focus');assert.equal(app.element('phaseRealization').textContent,'Ideal cells');assert.equal(app.element('mechanismSummary').textContent,'1 m receiver grid');
  } else if(scenario==='city_default_draft'){
    const app=await boot({search:'?case=city_reference'}),draft=app.sandbox.window.__houseDraft;
    assert.equal(draft.scenePreset,'city_reference');assert.equal(draft.frequencyHz,900e6);assert.equal(draft.gridStepM,20);assert.equal(draft.maxCandidates,1);
    assert.equal(draft.phaseDesign,'closed_form_focus_v1');assert.equal(draft.angleLimitDeg,60);
    assert.equal(app.definition().environment,'outdoor');assert.equal(app.definition().volumes.length,16);
    assert.equal(app.element('frequency').textContent,'900 MHz');assert.equal(app.element('phaseCanvas').width,app.definition().ris.columns*8);
    assert.equal(app.element('runHouse').disabled,false);assert.equal(app.posts(),0);
  } else if(scenario==='phase_preview_recalculates_after_move'){
    const app=await boot(),before=copy(app.sandbox.window.__housePhaseDesign.phaseProfileRad);
    await app.move([8.6,.3,1.35],75);assert.notDeepEqual(copy(app.sandbox.window.__housePhaseDesign.phaseProfileRad),before);
    equal(app.sandbox.window.__housePhaseDesign.centerM,[8.6,.3,1.35]);assert.equal(app.sandbox.window.__housePhaseDesign.angleLimitDeg,60);
    assert.equal(app.posts(),0);assert(app.draws.filter(x=>x.kind==='phase').length>=2);noNative(app);
  } else if(scenario==='case_switch_preserves_solver_and_clears_job_link'){
    const app=await boot({search:'?job='+id});await app.change('sceneCase','city_reference');
    const url=new URL(app.sandbox.window.location.href);assert.equal(url.searchParams.get('case'),'city_reference');
    assert.equal(url.searchParams.get('solver'),'sionna');assert.equal(url.searchParams.get('job'),null);assert.equal(app.posts(),0);
  } else if(scenario==='mock_configured_submission'){
    const app=await boot();await app.click('runHouse');assert.equal(app.posts(),1);
    equal(yaml.parse(app.calls.find(call=>call.settings.method==='POST').settings.body),configured);
    assert.equal(app.element('houseResults').hidden,false);equal(yaml.parse(app.storage.get(storageKey)).request,configured);
  } else if(scenario==='mock_pending_input_invalidates'){
    const app=await boot();await app.click('runHouse');await app.change('coverageMode','metasurface');
    assert.equal(app.element('houseResults').hidden,false);await app.input('risX','9.1');noNative(app);
    assert.equal(app.element('runHouse').disabled,true);assert.equal(new URL(app.sandbox.window.location.href).searchParams.get('job'),null);await app.click('runHouse');assert.equal(app.posts(),1);
    equal(app.sandbox.window.__houseDraft,configured);assert.equal(app.element('placementValidity').textContent,'Apply position to update');
    // The next step is Apply position, so the progress line does not also ask for a run, and the phase tag is not repeated.
    assert.equal(app.element('houseProgress').textContent,'');assert.equal(app.element('phaseState').textContent,'Closed-form focus');
  } else if(scenario==='mock_frequency_change_marks_result_out_of_date'){
    // A frequency change before any result says nothing; after a shown result it says one short sentence.
    const app=await boot();await app.change('operatingFrequency','5800000000');assert.equal(app.element('houseProgress').textContent,'');
    await app.click('runHouse');assert.equal(app.element('houseResults').hidden,false);
    await app.change('operatingFrequency','60000000000');noNative(app);
    assert.equal(app.element('houseProgress').textContent,'Result out of date · run again');assert.equal(app.element('runHouse').disabled,false);
  } else if(scenario==='mock_paired_unreachable_probe_is_silent'){
    // A stored pairing whose runtime is closed: the load-time probes and saved-job restore fail silently.
    const first=await boot();await first.click('runHouse');assert.equal(first.element('houseResults').hidden,false);
    let down=true;const app=await boot({storage:first.storage,unreachable:url=>down&&url.startsWith('/api/')});
    assert.equal(app.element('houseSolverStatus').textContent,'Runtime not reachable');assert.equal(app.element('houseSolverStatus').dataset.state,undefined);
    assert.equal(app.element('houseProgress').textContent,'');assert.equal(app.jobReads(),0);assert.equal(app.element('runHouse').disabled,true);noNative(app);
    // The visitor's click is answered with the reason beside the control.
    await app.click('checkHouseSolver');assert.equal(app.element('houseSolverStatus').textContent,'Connection error: Failed to fetch');assert.equal(app.element('houseSolverStatus').dataset.state,'unavailable');
    // Once the runtime answers, the same click loads the catalog and restores the saved job.
    down=false;await app.click('checkHouseSolver');assert.equal(app.element('houseSolverStatus').dataset.state,'ready');
    assert(app.jobReads()>=1);assert.equal(app.element('houseResults').hidden,false);assert.equal(app.posts(),0);
    // Catalog reachable but the status probe fails on load: still neutral.
    const status=await boot({unreachable:url=>url.endsWith('/status')});
    assert.equal(status.element('houseSolverStatus').textContent,'Runtime not reachable');assert.equal(status.element('houseSolverStatus').dataset.state,undefined);
    assert.equal(status.element('runHouse').disabled,true);
  } else if(scenario==='mock_apply_exact_configuration'){
    const app=await boot();await app.input('risX','9.125');await app.input('risY','0.2');await app.input('risZ','1.35');await app.input('risYaw','85.5');
    await app.click('applyRis');assert.equal(app.element('runHouse').disabled,false);await app.change('operatingFrequency','5800000000');
    const expected={...requested,frequencyHz:5.8e9,risPlacement:{positionM:[9.125,.2,1.35],yawDeg:85.5},...phaseOptions};
    equal(app.sandbox.window.__houseDraft,expected);equal(app.definition().ris.positionM,expected.risPlacement.positionM);
    assert(Math.abs(app.definition().ris.orientationRad[0]-85.5*Math.PI/180)<1e-12);await app.click('runHouse');
    equal(yaml.parse(app.calls.find(call=>call.settings.method==='POST').settings.body),expected);assert.equal(app.posts(),1);
  } else if(scenario==='invalid_coordinate_blocks_run'){
    const app=await boot();await app.input('risX','');await app.click('applyRis');assert.equal(app.element('runHouse').disabled,true);
    assert(app.element('placementValidity').textContent.includes('all three'));await app.click('runHouse');assert.equal(app.posts(),0);
  } else if(scenario==='mock_drag_invalidates_and_preserves_job'){
    const app=await boot({running:true});await app.click('runHouse');assert.equal(app.element('cancelHouse').disabled,false);
    await app.move([9.15,.2,1.3],88);noNative(app);assert.equal(app.element('runHouse').disabled,true);assert.equal(app.element('cancelHouse').disabled,false);
    equal(app.sandbox.window.__houseDraft.risPlacement,{positionM:[9.15,.2,1.3],yawDeg:88});equal(yaml.parse(app.storage.get(storageKey)).request,configured);assert.equal(app.posts(),1);
    await app.finish();noNative(app);assert(app.element('houseProgress').textContent.includes('Current draft is unsolved'));assert.equal(app.element('runHouse').disabled,false);
    equal(app.sandbox.window.__houseDraft.risPlacement,{positionM:[9.15,.2,1.3],yawDeg:88});assert.equal(new URL(app.sandbox.window.location.href).searchParams.get('job'),null);
  } else if(scenario==='mock_inputs_during_job_reject_late_result'){
    const app=await boot({running:true});await app.click('runHouse');await app.input('risZ','1.4');await app.click('applyRis');
    assert.equal(app.element('cancelHouse').disabled,false);assert.equal(app.posts(),1);await app.finish();noNative(app);
    assert.equal(app.sandbox.window.__houseDraft.risPlacement.positionM[2],1.4);assert(app.element('houseProgress').textContent.includes('Current draft is unsolved'));
  } else if(scenario==='mock_configured_resume'){
    const first=await boot({running:true});await first.input('risX','9.125');await first.input('risY','.2');await first.click('applyRis');await first.click('runHouse');
    const expected=copy(first.sandbox.window.__houseDraft),resumed=await boot({storage:first.storage});
    equal(resumed.sandbox.window.__houseDraft,expected);assert.equal(resumed.posts(),0);assert.equal(resumed.jobReads(),2);assert.equal(resumed.element('houseResults').hidden,false);
  } else if(scenario==='mock_resume_preserves_newer_draft'){
    const first=await boot({running:true});await first.click('runHouse');await first.move([9.15,.2,1.3],88);
    const resumed=await boot({storage:first.storage});noNative(resumed);assert.equal(resumed.posts(),0);
    equal(resumed.sandbox.window.__houseDraft.risPlacement,{positionM:[9.15,.2,1.3],yawDeg:88});assert(resumed.element('houseProgress').textContent.includes('Current draft is unsolved'));
  } else if(scenario==='configured_resume_rejects_legacy_artifact'){
    const storage=new Map([[storageKey,JSON.stringify({source_format:'metaclaw.coverage-source/yaml/2',id,geometryHash:hash,request:configured})]]),app=await boot({storage});
    assert.equal(app.posts(),0);assert.equal(app.element('houseResults').hidden,true);assert.equal(app.sandbox.window.__houseResult,undefined);
    assert(app.element('houseProgress').textContent.includes('job/request mismatch'),app.element('houseProgress').textContent);
  } else if(scenario==='legacy_persisted_source_mismatch'){
    const app=await boot({search:'?job='+id,corruptSource:true});assert.equal(app.element('houseResults').hidden,true);
    assert.equal(app.sandbox.window.__houseResult,undefined);assert(app.element('houseProgress').textContent.includes('geometry/input binding mismatch'));
  } else if(scenario==='solver_catalog_metadata_gate'){
    const app=await boot(),api=app.sandbox.window.MetaClawHouseSolvers,parsed=api.parseCatalog(catalog);
    assert.equal(parsed.defaultSolverId,'sionna');assert.equal(parsed.solvers.length,2);
    assert(Object.isFrozen(parsed)&&Object.isFrozen(parsed.solvers)&&parsed.solvers.every(Object.isFrozen));
    assert.equal(api.get('witwin-rayd').adapterState,'implemented');assert.throws(()=>api.get('witwin'));
    const bad=copy(catalog);bad.solvers[1].resultSchema=bad.solvers[0].resultSchema;assert.throws(()=>api.parseCatalog(bad));
    bad.solvers[1]=copy(bad.solvers[0]);assert.throws(()=>api.parseCatalog(bad));
    assert.throws(()=>api.parseCatalog({...catalog,defaultSolverId:'witwin-rayd'}));
  } else if(scenario==='solver_status_and_result_engine_guards'){
    const app=await boot(),api=app.sandbox.window.MetaClawHouseSolvers,context={geometryHash:hash,source_format:'metaclaw.coverage-source/yaml/2',request:configured,definition:app.definition()};
    equal(api.checkStatus('sionna',statusFor(),context),{ready:true,label:'Sionna 0.19.2 · ready'});
    const busy=statusFor();busy.activeJobId=id;assert.equal(api.checkStatus('sionna',busy,context).ready,false);assert.equal(api.checkStatus('sionna',busy,{...context,jobId:id}).ready,true);
    const witwin={schema:'metaclaw.witwin-ris-status/1',solverId:'witwin-rayd',ready:false,reason:'Native WiTwin service unavailable: connection refused'};
    assert.throws(()=>api.checkStatus('witwin-rayd',witwin,context),/connection refused/);
    assert.throws(()=>api.checkStatus('witwin-rayd',{...witwin,ready:true},context),/selected scene update/);
    assert.throws(()=>api.checkStatus('witwin-rayd',{...witwin,solverId:'sionna'},context),/identity differ/);
    const currentSource=yaml.parse(sourceRaw.toString('utf8'));
    assert.throws(()=>api.validateResult('witwin-rayd',actual,requested,currentSource,hash),/validator could not be loaded/);
    assert.throws(()=>api.validateResult('sionna',{...actual,solverId:'witwin-rayd'},requested,currentSource,hash),/selected Sionna/);
  } else if(scenario==='solver_unavailable_witwin_no_fallback'){
    const app=await boot(),before=app.calls.length;await app.change('coverageSolver','witwin-rayd');
    assert.equal(app.element('coverageSolver').value,'witwin-rayd');assert.equal(app.element('runHouse').disabled,true);assert(app.element('houseSolverStatus').textContent.includes('Native WiTwin service unavailable: connection refused'));
    await app.click('runHouse');assert.equal(app.posts(),0);assert(app.calls.slice(before).every(call=>call.url.includes('/solvers/witwin-rayd/')));
    assert.equal(yaml.parse(app.storage.get(draftKey)).solverId,'witwin-rayd');noNative(app);
  } else if(scenario==='solver_change_clears_legacy_result'){
    const app=await boot({search:'?job='+id});assert.equal(app.element('houseResults').hidden,false);
    await app.change('coverageMode','metasurface');await app.change('coverageSolver','witwin-rayd');noNative(app);
    assert.equal(new URL(app.sandbox.window.location.href).searchParams.get('job'),null);assert.equal(new URL(app.sandbox.window.location.href).searchParams.get('solver'),'witwin-rayd');
    const reads=app.jobReads();await app.click('checkHouseSolver');assert.equal(app.jobReads(),reads);assert.equal(app.posts(),0);
    await app.change('coverageSolver','sionna');noNative(app);assert.equal(app.element('runHouse').disabled,false);
  } else if(scenario==='solver_old_link_overrides_saved_witwin'){
    const storage=new Map([[draftKey,JSON.stringify({source_format:'metaclaw.coverage-source/yaml/2',geometryHash:hash,request:configured,solverId:'witwin-rayd'})]]);
    const app=await boot({storage,search:'?job='+id});assert.equal(app.element('coverageSolver').value,'sionna');assert.equal(app.element('houseResults').hidden,false);
    assert.equal(app.element('frequency').textContent,'5.8 GHz');assert(app.calls.filter(call=>call.url.includes('/solvers/')&&call.url!== '/api/scene/native-ris/solvers').every(call=>call.url.includes('/solvers/sionna/')));
  } else if(scenario==='solver_saved_witwin_does_not_restore_sionna'){
    const storage=new Map([[draftKey,JSON.stringify({source_format:'metaclaw.coverage-source/yaml/2',geometryHash:hash,request:configured,solverId:'witwin-rayd'})],[storageKey,JSON.stringify({id,geometryHash:hash,request:requested,solverId:'sionna'})]]);
    const app=await boot({storage});assert.equal(app.element('coverageSolver').value,'witwin-rayd');assert.equal(app.element('runHouse').disabled,true);assert.equal(app.jobReads(),0);assert.equal(app.posts(),0);
  } else if(scenario==='mock_solver_locked_during_running_job'){
    const app=await boot({running:true});await app.click('runHouse');assert.equal(app.element('coverageSolver').disabled,true);
    const before=app.calls.length;await app.change('coverageSolver','witwin-rayd');assert.equal(app.element('coverageSolver').value,'sionna');assert.equal(app.calls.length,before);
    await app.move([9.15,.2,1.3],88);await app.finish();noNative(app);assert(app.calls.filter(call=>call.url.includes('/jobs/')).every(call=>call.url.includes('/solvers/sionna/')));
    assert.equal(yaml.parse(app.storage.get(storageKey)).solverId,'sionna');
  } else if(scenario==='solver_bad_catalog_blocks_run'){
    const app=await boot({badCatalog:true});assert.equal(app.element('runHouse').disabled,true);assert.equal(app.element('coverageSolver').disabled,true);
    assert(app.element('houseSolverStatus').textContent.includes('catalog unavailable'));await app.click('runHouse');assert.equal(app.posts(),0);
  } else if(scenario==='solver_wrong_status_identity'){
    const app=await boot({statusMode:'wrong_solver'});assert.equal(app.element('runHouse').disabled,true);assert(app.element('houseSolverStatus').textContent.includes('identity differ'));await app.click('runHouse');assert.equal(app.posts(),0);
  } else if(scenario==='mock_solver_wrong_result_identity'){
    const app=await boot({wrongResultSolver:true});await app.click('runHouse');noNative(app);assert(app.element('houseProgress').textContent.includes('selected Sionna'));
  } else if(scenario==='solver_wrong_job_identity'){
    const app=await boot({search:'?job='+id,wrongJobSolver:true});assert.equal(app.element('houseResults').hidden,true);assert.equal(app.jobReads(),1);assert(!app.calls.some(call=>call.url.endsWith('/result')));
    assert(app.element('houseProgress').textContent.includes('job'));
  } else if(scenario==='solver_wrong_restored_job_id'){
    const app=await boot({search:'?job='+id,wrongJobId:true});assert.equal(app.element('houseResults').hidden,true);assert.equal(app.jobReads(),1);assert(!app.calls.some(call=>call.url.endsWith('/result')));
  } else if(scenario==='mock_solver_wrong_post_schema'){
    const app=await boot({wrongPostSchema:true});await app.click('runHouse');noNative(app);assert.equal(app.posts(),1);assert.equal(app.jobReads(),0);assert.equal(app.element('cancelHouse').disabled,true);
  } else if(scenario==='no_runtime_reason_at_run_control'){
    // A failed automatic probe is a short neutral reason beside Run, not an error state; Check connection repeats it there.
    const app=await boot({unpaired:true});assert.equal(app.element('runHouse').disabled,true);
    assert.equal(app.element('houseSolverStatus').textContent,'Needs runtime · pair in Dashboard');assert.equal(app.element('houseSolverStatus').dataset.state,undefined);
    await app.click('checkHouseSolver');assert.equal(app.element('houseSolverStatus').textContent,'Needs runtime · pair in Dashboard');assert.equal(app.element('houseSolverStatus').dataset.state,undefined);
    await app.click('runHouse');assert.equal(app.posts(),0);noNative(app);
  } else throw new Error('Unknown scenario '+scenario);
  console.log('Controller software scenario passed: '+scenario);
})().catch(error=>{console.error(error.stack);process.exitCode=1;});
'''


@pytest.mark.parametrize('scenario', [
    'legacy', 'mismatch', 'missing', 'source_format', 'legacy_source_saved_job', 'mock_bounded_submission', 'mock_persisted_resume',
    'mismatched_persisted_job', 'null_power_and_coverage', 'separate_control_winner', 'linked_job', 'invalid_linked_job',
    'no_configuration', 'unsupported_frequency', 'default_60ghz_draft',
    'city_default_draft', 'phase_preview_recalculates_after_move', 'case_switch_preserves_solver_and_clears_job_link',
    'mock_configured_submission', 'mock_pending_input_invalidates', 'mock_apply_exact_configuration',
    'invalid_coordinate_blocks_run', 'mock_drag_invalidates_and_preserves_job',
    'mock_inputs_during_job_reject_late_result', 'mock_configured_resume', 'mock_resume_preserves_newer_draft',
    'configured_resume_rejects_legacy_artifact', 'legacy_persisted_source_mismatch',
    'solver_catalog_metadata_gate', 'solver_status_and_result_engine_guards',
    'solver_unavailable_witwin_no_fallback', 'solver_change_clears_legacy_result',
    'solver_old_link_overrides_saved_witwin', 'solver_saved_witwin_does_not_restore_sionna',
    'mock_solver_locked_during_running_job', 'solver_bad_catalog_blocks_run',
    'solver_wrong_status_identity', 'mock_solver_wrong_result_identity',
    'solver_wrong_job_identity', 'solver_wrong_restored_job_id', 'mock_solver_wrong_post_schema',
    'no_runtime_reason_at_run_control', 'mock_frequency_change_marks_result_out_of_date',
    'mock_paired_unreachable_probe_is_silent',
])
def test_house_controller_lifecycle_without_real_http_or_renderer(scenario, tmp_path):
    simulation = Path(__file__).parent
    fixture = simulation.parent / 'metaclaw_solvers/sionna_ris/tests/fixtures/native-house.json'
    harness = tmp_path / 'scene-house-harness.js'
    harness.write_text(HARNESS, encoding='utf-8')
    completed = subprocess.run([
        shutil.which('node'), str(harness),
        str(simulation / ('static/scenes/city-reference.yaml' if scenario=='city_default_draft' else 'static/scenes/house-reference.yaml')),
        str(simulation / 'static/scene-house.js'),
        str(simulation / 'static/scene-house-contract.js'), str(fixture), scenario,
        str(simulation / 'static/scene-house-configuration.js'),
        str(simulation / 'static/scene-house-solvers.js'), json.dumps(coverage_solver_catalog()),
        str(simulation / 'static/scene-house-phase.js'),
    ], capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_scene_menu_contains_exactly_the_two_authorized_examples():
    class Menu(HTMLParser):
        inside=False
        values=[]
        def handle_starttag(self,tag,attrs):
            data=dict(attrs)
            if tag=='select' and data.get('id')=='sceneCase':self.inside=True
            elif self.inside and tag=='option':self.values.append(data.get('value'))
        def handle_endtag(self,tag):
            if tag=='select':self.inside=False
    menu=Menu();menu.feed((Path(__file__).parent/'templates/scene.html').read_text(encoding='utf-8'))
    assert menu.values==['house_reference','city_reference']
