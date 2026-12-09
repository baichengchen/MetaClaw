// Compiled Rust UI -> actual Rust HTTP owner -> owned analytical Rust worker.
// No antenna solve, vendor session or GPU dispatch is used by this lane.
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir,rm} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {spawn,spawnSync} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {createServer} from 'node:net';
import {createServer as httpServer} from 'node:http';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const puppeteer=require('puppeteer');
const [buildArg,runtimeArg,workerArg,fixtureArg,profilesArg,sceneArg,outArg,python]=process.argv.slice(2);
if(!python)throw Error('procedural-runtime-browser BUILD RUNTIME LENS_WORKER FIXTURE PROFILES SCENE NEW_OUTPUT PYTHON');
const [build,runtime,worker,fixture,profiles,out]=[buildArg,runtimeArg,workerArg,fixtureArg,profilesArg,outArg].map(x=>path.resolve(x));
await mkdir(out,{recursive:false});
const probe=createServer();await new Promise(r=>probe.listen(0,'127.0.0.1',r));const port=probe.address().port;await new Promise(r=>probe.close(r));
const origin=`http://127.0.0.1:${port}`,token=randomBytes(32).toString('hex'),profile=path.join(out,'browser-profile');
const config={port,static_root:build,jobs_root:path.join(out,'jobs'),worker:fixture,profiles,kernel:path.join(out,'unused'),token_env:'METACLAW_CAP_BROWSER_TOKEN',worker_arguments:['missing_asset'],lens_worker:worker,lens_source_binding:{source_id:'procedural-source01',installed:false}};
const ado=process.env.METACLAW_TEST_CAP_ADO==='1';let provider=null,modelCalls=0,waitingModel=false,modelEntered=false;const modelRequests=[];
if(ado){
 provider=httpServer(async(req,res)=>{let raw='';for await(const chunk of req)raw+=chunk;
  if(req.url==='/api/tags'){res.end(JSON.stringify({models:[{name:'scripted-browser-test'}]}));return;}
  assert.equal(req.url,'/api/chat');const input=JSON.parse(raw);assert.equal(input.model,'scripted-browser-test');modelRequests.push(input);modelCalls++;
  if(waitingModel){modelEntered=true;return;}
  res.end(JSON.stringify({model:input.model,done:true,done_reason:'stop',message:{content:`values: [${modelCalls%2?0.1:-0.1}, 0, 0, 0]`}}));
 });await new Promise(r=>provider.listen(0,'127.0.0.1',r));
 config.lens_model={provider:'ollama',model:'scripted-browser-test',base_url:`http://127.0.0.1:${provider.address().port}`};
 config.lens_source_binding.source_id='lens-ado-source01';
}
await writeFile(path.join(out,'CONFIG.json'),JSON.stringify(config,null,2));
const started=new Date().toISOString(),checks=[],events=[],errors=[];let browser,host,exitCode,stdout='',stderr='',failure=null,cleanup=null;
const wait=async(fn,ms=30000)=>{const until=Date.now()+ms;while(Date.now()<until){const value=await fn();if(value)return value;await new Promise(r=>setTimeout(r,40));}throw Error('Bounded predicate did not complete');};
const api=async(route,body)=>{const response=await fetch(origin+route,{method:body?'POST':'GET',headers:{Origin:origin,'X-MetaClaw-Control-Token':token,'Content-Type':'application/yaml'},body:body?JSON.stringify(body):undefined});return{status:response.status,body:loads(await response.text())};};
const check=s=>{checks.push(s);console.log(s);};
try {
 host=spawn(runtime,[path.join(out,'CONFIG.json')],{cwd:'C:/Windows/Temp',windowsHide:true,env:{...process.env,METACLAW_CAP_BROWSER_TOKEN:token},stdio:['ignore','pipe','pipe']});
 host.stdout.on('data',v=>stdout+=v);host.stderr.on('data',v=>stderr+=v);host.on('exit',code=>exitCode=code);
 await wait(()=>stdout.includes('listening'));
 browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1440,height:1040}});
 const page=await browser.newPage();page.setDefaultTimeout(40000);page.on('pageerror',e=>errors.push(String(e)));
 page.on('request',r=>{if(new URL(r.url()).pathname.startsWith('/api/'))events.push({method:r.method(),path:new URL(r.url()).pathname});});
 const loaded=()=>page.waitForSelector('[data-rust-mounted="true"][data-lens-loaded="true"]');
 const idle=()=>page.waitForFunction(()=>{const e=document.querySelector('[data-rust-mounted]');return e?.getAttribute('data-planar-busy')==='false'&&e?.getAttribute('data-lens-saving')==='false';});
 const click=async action=>{const selector=`[data-action="${action}"]`;await page.$eval(selector,e=>{for(let a=e.parentElement;a;a=a.parentElement)if(a.tagName==='DETAILS')a.open=true;});await page.click(selector);await idle();};
 const fill=async(id,value)=>{await page.$eval(`#${id}`,(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));},value);};
 const notice=()=>page.$eval('[role=status]',e=>e.textContent);
 const session=()=>page.evaluate(()=>new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(Error('Saved lens read exceeded 5 seconds')),5000);const o=indexedDB.open('metaclaw-rust-studio',1);o.onerror=()=>{clearTimeout(timer);reject(o.error);};o.onsuccess=()=>{const db=o.result,t=db.transaction('workspaces'),r=t.objectStore('workspaces').get('lens');r.onsuccess=()=>{clearTimeout(timer);try{resolve(JSON.parse(r.result));}catch(e){reject(e);}};r.onerror=()=>{clearTimeout(timer);reject(r.error);};t.oncomplete=()=>db.close();};}));
 const posts=()=>events.filter(e=>e.method==='POST'&&e.path==='/api/lens/jobs').length;
 const complete=async()=>wait(async()=>{const s=await session();if(s.procedural.workspace.job?.status==='succeeded')return s;assert.ok(['running','queued'].includes(s.procedural.workspace.job?.status),await notice());await click('cap-refresh');return null;});
 await page.goto(origin,{waitUntil:'networkidle0'});await loaded();await click('page-lens');await click('page-procedural');assert.equal(events.length,0);
 await fill('cap-preset-name','Retained original cap');await click('cap-save-preset');
 const original=(await session()).procedural.workspace.draft;
 assert.deepEqual(original.grid_shape,[10000,10000]);
 assert.equal(original.frequency_Hz,60e9);assert.deepEqual(original.target_m,[0,0,3000]);
 const named=(await session()).procedural.workspace.presets;assert.equal(named.length,1);
 const property=await page.$eval('[data-cap-property="/pitch_m"]',e=>e.id);
 await fill(property,'invalid');await wait(async()=> (await session()).procedural.pending['/pitch_m']==='invalid');
 const before=(await session()).procedural.workspace.draft;
 await click('cap-apply');assert.deepEqual((await session()).procedural.workspace.draft,before);
 await page.reload({waitUntil:'networkidle0'});await loaded();assert.equal((await session()).procedural.pending['/pitch_m'],'invalid');
 await click('cap-discard');assert.deepEqual((await session()).procedural.workspace.presets,named);
 check('Original 100-million-cell preset is compact and selectable; named save and invalid pending properties survive reload without changing physics or dispatching');
 await click('cap-connect');assert.match(await notice(),/Connected/);
 const scene=JSON.parse(await readFile(sceneArg,'utf8'));assert.equal(scene.schema,'metahz.lens-procedural-radome/v1');assert.deepEqual(scene.grid_shape,[32,30]);
 await fill('cap-document',JSON.stringify(scene));await click('cap-open');assert.match(await notice(),/workspace saved/);
 const opened=await session(),hemisphere=opened.hemisphere,committed=opened.procedural.workspace.draft;
 assert.deepEqual(opened.procedural.workspace.presets,named);
 assert.equal(committed.optimization.mode,'ado');
 await click('cap-evaluate');assert.match(await notice(),/accepted/);let s=await complete();const first=s.procedural.workspace.job.run_id;
 assert.equal(s.procedural.workspace.job.process_reaped,true);assert.equal(s.procedural.workspace.job.fresh_solve_count,1);assert.equal(s.procedural.workspace.selected_result.run_id,first);assert.equal(s.procedural.workspace.selected_result.provenance.scientific_validation,false);
 assert.deepEqual(s.procedural.owner.scene,committed);assert.deepEqual(s.hemisphere,hemisphere);assert.equal(posts(),1);
 const input=JSON.parse(await readFile(path.join(out,'jobs/lens',first,'input.json'),'utf8'));assert.equal(s.procedural.owner.client_request_id,input.client_request_id);
 check('Compiled UI executes one fresh analytical solve, keeps exact scene/request/result ownership and preserves the independent hemisphere workspace');
 for(const name of s.procedural.workspace.selected_result.artifacts){await page.select('#cap-artifact',name);await click('cap-artifact');const bytes=Buffer.from(await page.$eval('#lens-download',async e=>Array.from(new Uint8Array(await(await fetch(e.href)).arrayBuffer()))));const expected=await readFile(path.join(out,'jobs/lens',first,'outputs',name));assert.ok(bytes.equals(expected),name);await writeFile(path.join(out,name),bytes);}
 await page.screenshot({path:path.join(out,'actual-cap-result.png')});
 await page.reload({waitUntil:'networkidle0'});await loaded();assert.equal((await session()).procedural.workspace.selected_result.run_id,first);await click('cap-refresh');assert.equal(posts(),1);
 check('Every offered artifact downloads byte-for-byte; reload and result readback do not dispatch another calculation');
 await click('cap-connect');assert.match(await notice(),/Connected/);
 // Lose the response only after the real host accepted the job. Reconcile must
 // use the original saved request, so the actual worker runs once.
 await page.evaluate(()=>{const original=window.fetch;window.fetch=async(...args)=>{const r=await original(...args);if(args[0] instanceof Request&&args[0].method==='POST'&&args[0].url.endsWith('/api/lens/jobs')){window.fetch=original;throw new TypeError('Controlled lost acknowledgement after real acceptance');}return r;};});
 await click(ado?'cap-optimize':'cap-evaluate');assert.ok((await session()).procedural.owner.awaiting_acceptance);assert.match(await notice(),/interrupted|timed out/);const uncertain=(await session()).procedural.owner;
 if(ado)assert.equal(uncertain.action,'optimize');
 await fill('cap-document',JSON.stringify(scene));await click('cap-open');assert.match(await notice(),/Reconcile or finish/);assert.deepEqual((await session()).procedural.owner,uncertain);
 await page.reload({waitUntil:'networkidle0'});await loaded();assert.deepEqual((await session()).procedural.owner,uncertain);await click('cap-connect');await click('cap-reconcile');
 assert.match(await notice(),/accepted/);s=await complete();assert.equal(s.procedural.owner.awaiting_acceptance,false,await notice());assert.equal(s.procedural.owner.client_request_id,uncertain.client_request_id);assert.equal(posts(),3);assert.equal((await api('/api/lens/jobs')).body.dispatch_counter,2);
 check('Lost actual POST acknowledgement survives reload; editing is blocked and explicit reconciliation reuses one accepted worker job');
 const prior=s.procedural.workspace.selected_result;
 // A real CPU calculation with enough observation work to cancel in flight.
 const large=structuredClone(scene);large.revision++;large.grid_shape=[10000,10000];large.pitch_m=.0006245676208333333;large.cap_radius_m=4.68425715625;large.target_m=[0,0,3000];
 await fill('cap-document',JSON.stringify({...s.procedural.workspace,draft:large}));await click('cap-open');assert.match(await notice(),/workspace saved/);await click('cap-evaluate');const cancelled=(await session()).procedural.workspace.job.run_id;
 await wait(async()=>{const r=await api('/api/lens/jobs/'+cancelled);return r.body.fresh_solve_started;},5000);
 {
   const owner=JSON.parse(await readFile(path.join(out,'jobs/lens',cancelled,'worker-started.json'),'utf8'));
   const p=spawnSync(python,['-c','import psutil,sys,time; p=psutil.Process(int(sys.argv[1])); end=time.monotonic()+8\nwhile sum(p.cpu_times()[:2])<.25 and time.monotonic()<end: time.sleep(.02)\nassert sum(p.cpu_times()[:2])>=.25',String(owner.worker_pid)],{encoding:'utf8'});assert.equal(p.status,0,p.stderr);
 }
 const cancelStart=performance.now();await click('cap-cancel');await wait(async()=>{await click('cap-refresh');return (await session()).procedural.workspace.job.status==='cancelled';},15000);s=await session();assert.equal(s.procedural.workspace.job.process_reaped,true);assert.deepEqual(s.procedural.workspace.selected_result,prior);
 check({name:'Actual in-flight analytical work cancels and reaps its process while preserving the previous result',run:cancelled,cancellation_s:(performance.now()-cancelStart)/1000});
 await fill('cap-document',JSON.stringify(scene));await click('cap-open');await click('cap-evaluate');s=await complete();assert.notEqual(s.procedural.workspace.job.run_id,first);assert.equal(s.procedural.workspace.job.fresh_solve_count,1);assert.equal((await api('/api/lens/jobs')).body.dispatch_counter,4);
 check('Fresh evaluation after cancellation succeeds with a new run and a reset solve count');
 if(ado){
  await click('cap-connect');await click('cap-optimize');s=await complete();
  assert.equal(s.procedural.owner.action,'optimize');assert.equal(s.procedural.workspace.selected_result.search.evaluations,6);
  assert.equal(s.procedural.workspace.selected_result.runtime.fresh_evaluation_count,6);assert.equal(modelCalls,4);
  const search=s.procedural.workspace.selected_result;
  for(const name of ['trace.yaml','radome-checkpoint.yaml']){
   await page.select('#cap-artifact',name);await click('cap-artifact');
   const bytes=Buffer.from(await page.$eval('#lens-download',async e=>Array.from(new Uint8Array(await(await fetch(e.href)).arrayBuffer()))));
   assert.ok(bytes.length>0);await writeFile(path.join(out,name),bytes);
  }
  await page.reload({waitUntil:'networkidle0'});await loaded();assert.deepEqual((await session()).procedural.workspace.selected_result,search);
  assert.equal((await api('/api/lens/jobs')).body.dispatch_counter,5);
  check('Compiled ADO controls execute six fresh scalar evaluations, download trace and incomplete checkpoint, and preserve the exact result/action across reload');
  await click('cap-connect');waitingModel=true;await click('cap-optimize');await wait(()=>modelEntered,10000);
  await click('cap-refresh');s=await session();assert.ok(s.procedural.workspace.job.checkpoint_artifacts.includes('radome-checkpoint.yaml'));
  await page.select('#cap-artifact','radome-checkpoint.yaml');await click('cap-artifact');
  const checkpoint=await page.$eval('#lens-download',async e=>await(await fetch(e.href)).text());assert.equal(loads(checkpoint).complete,false);
  const cancelStart=performance.now();await click('cap-cancel');await wait(async()=>{await click('cap-refresh');return (await session()).procedural.workspace.job.status==='cancelled';},15000);
  s=await session();assert.equal(s.procedural.workspace.job.process_reaped,true);assert.deepEqual(s.procedural.workspace.selected_result,search);
  check({name:'ADO checkpoint remains downloadable while the external model is pending; actual worker cancellation reaps and preserves the last completed result',fence_s:(performance.now()-cancelStart)/1000});
  waitingModel=false;await click('cap-evaluate');s=await complete();assert.equal((await api('/api/lens/jobs')).body.dispatch_counter,7);
  check('A fresh complete scalar evaluation succeeds after cancelling model-waiting ADO');
 }
 assert.deepEqual(errors,[]);await writeFile(path.join(out,'SESSION.json'),JSON.stringify(s,null,2));
}catch(e){failure=String(e.stack??e);}finally{
 if(provider){provider.closeAllConnections();await new Promise(r=>provider.close(r));}
 if(browser)await browser.close();
 if(host){try{if(exitCode===undefined)assert.equal((await api('/api/shutdown',{})).status,200);await wait(()=>exitCode!==undefined);const owned=JSON.parse(await readFile(path.join(out,'jobs/WORKER_START.json'),'utf8'));await readFile(path.join(out,'jobs/FIXTURE_CLOSE.json'));const absent=spawnSync(python,['-c','import psutil,sys; assert not psutil.pid_exists(int(sys.argv[1]))',String(owned.pid)],{encoding:'utf8'});assert.equal(absent.status,0,absent.stderr);cleanup={host_pid:host.pid,exit_code:exitCode,fixture_pid:owned.pid,fixture_exited:true};assert.equal(exitCode,0);}catch(e){failure??=String(e.stack??e);}}
 await writeFile(path.join(out,'stdout.log'),stdout);await writeFile(path.join(out,'stderr.log'),stderr);
}
let removed=false;if(!failure){assert.equal(path.dirname(profile),out);await rm(profile,{recursive:true,force:true});removed=true;}
const receipt={schema:'metaclaw.rust-procedural-runtime-desktop/1',started_utc:started,finished_utc:new Date().toISOString(),passed:!failure,checks,failure,build,runtime,worker,events,browser_errors:errors,cleanup,browser_closed:!!browser,browser_profile_removed:removed,native_Maxwell_jobs:0,installed_changed:false,model_inference:ado?'scripted external protocol fixture':'none',modelRequests};await writeFile(path.join(out,'RESULT.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify({passed:!failure,checks:checks.length,failure}));if(failure)process.exitCode=1;
