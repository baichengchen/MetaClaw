"""Execute the dashboard's shipped release notice and guarded transport."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent


def test_dashboard_release_actions_preserve_drafts_and_existing_job_access() -> None:
    node = shutil.which("node")
    assert node, "Node.js is required to verify the dashboard release UI."
    result = subprocess.run([node, "-e", r"""
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const folder = process.argv[1], html = fs.readFileSync(folder + '/templates/configurator.html', 'utf8');
vm.runInThisContext(fs.readFileSync(folder + '/static/yaml-data.js', 'utf8'));
const shared = {};
for (const name of ['runtime-release.js', 'runtime-compatibility.js']) vm.runInNewContext(fs.readFileSync(folder + '/static/' + name, 'utf8'), shared);
const ui = shared.MetaClawUiRelease, capabilities = Object.values(ui.featureRequirements).flat();
const elements = new Map(), requests = [], stored = new Map([['metaclaw.simulation.brief.v1', 'saved draft']]);
let reloads = 0;
const $ = key => {
  if (!elements.has(key)) elements.set(key, {hidden:false, textContent:'', handlers:{}, addEventListener(event, handler){this.handlers[event]=handler;}});
  return elements.get(key);
};
const window = {...shared, sessionStorage:{getItem:key=>stored.get(key),setItem:(key,value)=>stored.set(key,value)},
  location:{reload(){reloads++;}}, async fetch(url, init){requests.push({url, init});return new Response(globalThis.MetaClawYaml.serialize({success:true}), {headers:{'Content-Type':'application/yaml'}});}};
  const current = () => ({releaseVersion:ui.version, capabilities:[...capabilities]});
  const newerVersion = new Date(Date.parse(ui.version) + 60000).toISOString();
const S = {conn:'connected', hello:current()};
const transport = html.split('// ---- Transport: same-origin when served by the runtime, CORS when hosted ----')[1].split('  // ---- State ----')[0];
const identity = html.split('  // ---- Runtime identity and status contracts ----')[1].split('  async function probeRuntime(')[0];
const notice = html.split('  function renderRelease() {')[1].split('  function llmSummary()')[0];
const runControls = 'function updateRun() {' + html.split('  function updateRun() {')[1].split('  $("#arm").addEventListener')[0];
let nextHello, resolveHello;
const bindings = {window,S,$,TOKEN_KEY:'test.token',TOKEN_HEADER:'X-MetaClaw-Control-Token',detectHosted:()=>true,
  setText:(key,value)=>{$(key).textContent=value;}, hello:()=>nextHello||new Promise(resolve=>{resolveHello=resolve;}),
  renderSetup(){},renderProviders(){},renderStatus(){},renderRail(){},simulationPlanner:null};
const createApi = () => new Function(...Object.keys(bindings), transport+identity+'\nfunction renderRelease() {'+notice+'\n'+runControls+'\nreturn {Runtime,renderRelease,refreshRelease,updateRun};')(...Object.values(bindings));
let api = createApi();
(async()=>{
  api.renderRelease();
  assert.equal($('#release-notice').hidden,true);
  assert($('#release-dates').textContent.includes(ui.version));
  await api.Runtime.request('/api/simulations/plan',{body:{messages:[]}});
  assert.equal(requests.length,1);

  S.hello={...current(),releaseVersion:'2026-09-01T00:00:00Z'};
  api.renderRelease();
  assert.equal($('#release-notice').hidden,false);
  assert.equal($('#release-upgrade').hidden,false);
  assert.equal($('#release-refresh').hidden,true);
  assert.match($('#release-message').textContent,/Upgrade runtime/);
  assert($('#release-dates').textContent.includes('2026-09-01T00:00:00Z'));
  requests.length=0;
  await assert.rejects(api.Runtime.request('/api/simulations/plan',{body:{}}),error=>error.kind==='compatibility');
  assert.equal(requests.length,0,'unsupported actions never reach the runtime');
  await api.Runtime.request('/api/state');
  await api.Runtime.request('/api/antenna/live/jobs/existing');
  await api.Runtime.request('/api/antenna/live/jobs/existing/cancel',{body:{}});
  assert.equal(requests.length,3,'status and cancellation stay accessible across mismatched releases');
  S.armed=true;$('#sim-engine').value=' HFSS_SIMIR ';$('#sim-skill').value='example';
  api.updateRun();assert.equal($('#run').disabled,true);assert.match($('#run-note').textContent,/Upgrade runtime/);
  await assert.rejects(api.Runtime.request('/api/simulations/run',{body:{engine:' HFSS_SIMIR '}}),error=>error.kind==='compatibility');
  assert.equal(requests.length,3,'native simulation dispatch cannot bypass capability/minimum checks');
  $('#sim-engine').value='tmm';api.updateRun();assert.equal($('#run').disabled,false);
  await api.Runtime.request('/api/simulations/run',{body:{engine:'tmm'}});
  assert.equal(requests.length,4,'unrelated simulation engines keep their established dispatch');

  S.hello={...current(),capabilities:capabilities.filter(value=>value!=='simulation.plan')};
  await assert.rejects(api.Runtime.request('/api/simulations/plan',{body:{}}),error=>/simulation.plan/.test(error.message));
  await api.Runtime.request('/api/calc',{body:{}});
  assert.equal(requests.length,5,'a missing feature does not disable unrelated supported functions');
  S.hello={...current(),capabilities:capabilities.filter(value=>value!=='design.native')};
  $('#sim-engine').value='hfss_simir';api.updateRun();assert.equal($('#run').disabled,true);assert.match($('#run-note').textContent,/design.native/);
  await assert.rejects(api.Runtime.request('/api/simulations/run?source=dashboard',{method:'post',body:{engine:'hfss_simir'}}),error=>/design.native/.test(error.message));
  assert.equal(requests.length,5);
  S.hello=current();api.renderRelease();assert.equal($('#run').disabled,false,'fresh release metadata re-enables a supported native dispatch');
  await api.Runtime.request('/api/simulations/run',{body:{engine:'hfss_simir'}});assert.equal(requests.length,6);

  S.hello={...current(),releaseVersion:newerVersion};
  api.renderRelease();
  assert.equal($('#release-notice').hidden,true,'an independently newer compatible runtime does not require a website refresh');
  assert.equal($('#release-refresh').hidden,true);
  window.MetaClawUiRelease={...ui,version:'invalid'};api=createApi();api.renderRelease();
  assert.equal($('#release-refresh').hidden,false);
  assert.equal($('#release-upgrade').hidden,true);
  assert.equal(reloads,0,'a version notice must not automatically refresh away the current work');
  $('#release-refresh').handlers.click();
  assert.equal(reloads,1);
  assert.equal(stored.get('metaclaw.simulation.brief.v1'),'saved draft');
  window.MetaClawUiRelease=ui;api=createApi();

  S.hello={};api.renderRelease();
  assert.equal($('#release-upgrade').hidden,false,'legacy runtimes remain connectable but require an upgrade for new features');
  assert($('#release-dates').textContent.includes('unknown'));
  S.conn='idle';api.renderRelease();assert.equal($('#release-notice').hidden,true);

  S.conn='connected';S.hello=current();nextHello={...current(),releaseVersion:newerVersion};
  await api.refreshRelease();assert.equal(S.hello,nextHello);assert.equal($('#release-refresh').hidden,true);
  nextHello=null;const pending=api.refreshRelease();S.conn='idle';resolveHello(current());await pending;
  assert.equal(S.hello.releaseVersion,newerVersion,'late metadata cannot alter a disconnected session');
})().catch(error=>{console.error(error);process.exitCode=1;});
""", str(HERE)], capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_release_assets_are_loaded_before_the_transport() -> None:
    source = (HERE / "templates/configurator.html").read_text(encoding="utf8")
    assert source.index('src="/static/runtime-release.js"') < source.index("(function configurator()")
    assert source.index('src="/static/runtime-compatibility.js"') < source.index("(function configurator()")
    assert 'id="release-upgrade" data-go="install"' in source
    assert 'https://metahz.ai/dashboard/#install' in source


def test_planner_disables_unsupported_ai_without_discarding_typed_drafts() -> None:
    result = subprocess.run([shutil.which("node"), "-e", r"""
const fs=require('node:fs'),assert=require('node:assert/strict');
require('node:vm').runInThisContext(fs.readFileSync(process.argv[1]+'/static/yaml-data.js','utf8'));
const source=fs.readFileSync(process.argv[1]+'/static/simulation-planner.js','utf8');
const refresh='function refresh(){'+source.split('function refresh(){')[1].split('    async function submit(')[0];
const submitStart='async function submit(useGuide=false){'+source.split('async function submit(useGuide=false){')[1].split('      if(text)')[0]+'return "allowed";}';
const input={value:'Keep my simulation goal',disabled:false},send={},model={},mode={},count={},notice=[];
let connected=true,error='Upgrade runtime.';
const api={connected:()=>connected,runtimeBase:()=>'',skills:()=>[],catalog:()=>[],modelLabel:()=>'test model',featureError:()=>error};
const bindings={api,input,send,model,mode,count,host:{querySelectorAll:()=>[]},document:{getElementById:()=>({})},say:value=>notice.push(value),rebuild(){},readiness(){}};
const apiUnderTest=new Function(...Object.keys(bindings),
 'let runtimeKey="",catalogKey=globalThis.MetaClawYaml.serialize([]),busy=false,revision=0,skills=[],plan=null;'+refresh+submitStart+'return {refresh,submit};')(...Object.values(bindings));
(async()=>{
 apiUnderTest.refresh();assert.equal(send.disabled,true);assert.equal(send.title,error);assert.match(model.textContent,/workflow guide remains available/);
 await apiUnderTest.submit();assert.deepEqual(notice,[error]);assert.equal(input.value,'Keep my simulation goal');
 assert.equal(await apiUnderTest.submit(true),'allowed','the explicit offline guide remains usable');
 error=null;apiUnderTest.refresh();assert.equal(send.disabled,false);assert.equal(send.title,'');
 connected=false;error='Connect runtime';apiUnderTest.refresh();assert.equal(send.disabled,false);assert.equal(send.textContent,'Build workflow plan');
})().catch(error=>{console.error(error);process.exitCode=1;});
""", str(HERE)], capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
