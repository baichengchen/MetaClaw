// Actual compiled desktop + Rust HTTP. Retained circuit evidence and inert
// version probe only; no circuit calculation or model inference is permitted.
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir,rm,cp} from 'node:fs/promises';
import {appendFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {spawn,spawnSync} from 'node:child_process';
import {randomBytes} from 'node:crypto';
import {createServer as netServer} from 'node:net';
import {createServer} from 'node:http';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url)),puppeteer=require('puppeteer');
const [buildArg,runtimeArg,configArg,retainedArg,outArg,python,replayArg]=process.argv.slice(2);
if(!python)throw Error('circuit-t1-runtime-browser BUILD HOST PROFILE RETAINED NEW_OUTPUT PYTHON');
const [build,runtime,configPath,retainedPath,out]=[buildArg,runtimeArg,configArg,retainedArg,outArg].map(x=>path.resolve(x));
const t1=JSON.parse(await readFile(configPath,'utf8')),retained=JSON.parse(await readFile(retainedPath,'utf8'));
assert.match(t1.native.ngspice_executable,/fixture/i);
await mkdir(out,{recursive:false});const replay=replayArg?path.resolve(replayArg):null;
const previous=replay?JSON.parse(await readFile(path.join(replay,'CONFIG.json'),'utf8')):null;
const reservation=netServer();await new Promise(r=>reservation.listen(previous?.port??0,'127.0.0.1',r));const port=reservation.address().port;await new Promise(r=>reservation.close(r));
const origin=`http://127.0.0.1:${port}`,token=randomBytes(32).toString('hex'),profile=path.join(out,'browser-profile');
if(replay)await cp(path.join(replay,'browser-profile'),profile,{recursive:true,errorOnExist:true,force:false});
const config={port,static_root:build,jobs_root:path.join(out,'jobs'),token_env:'METACLAW_T1_BROWSER_TOKEN',defer_antenna_start:true,t1_profile:t1};
await writeFile(path.join(out,'CONFIG.json'),JSON.stringify(config,null,2));
let browser,host,exitCode,stdout='',stderr='',failure=null,cleanup=null,cleanupBlocked=null,inferenceRequests=0;
const started=new Date().toISOString(),checks=[],events=[],errors=[];
const tags=createServer((req,res)=>{if(req.method==='GET'&&req.url==='/api/tags'){const b=JSON.stringify({models:[{name:'gemma4:e4b'}]});res.writeHead(200,{'Content-Length':Buffer.byteLength(b)});res.end(b);}else{inferenceRequests++;res.writeHead(403);res.end('No inference in this fixture');}});
const wait=async(fn,ms=60000)=>{const until=Date.now()+ms;while(Date.now()<until){if(await fn())return;await new Promise(r=>setTimeout(r,50));}throw Error('Bounded desktop predicate timed out');};
const api=async(route,body)=>{const r=await fetch(origin+route,{method:body?'POST':'GET',headers:{Origin:origin,'X-MetaClaw-Control-Token':token},body:body?JSON.stringify(body):undefined});return {status:r.status,body:loads(await r.text())};};
const event=e=>{events.push(e);appendFileSync(path.join(out,'HTTP.jsonl'),JSON.stringify({at:new Date().toISOString(),...e})+'\n');};
const check=s=>{checks.push(s);appendFileSync(path.join(out,'CHECKS.jsonl'),JSON.stringify({at:new Date().toISOString(),check:s})+'\n');console.log(s);};
try{
 await new Promise((r,j)=>{tags.once('error',j);tags.listen(Number(new URL(t1.model_endpoint).port),'127.0.0.1',r);});
 host=spawn(runtime,[path.join(out,'CONFIG.json')],{cwd:'C:/Windows/Temp',windowsHide:true,env:{...process.env,METACLAW_T1_BROWSER_TOKEN:token},stdio:['ignore','pipe','pipe']});host.stdout.on('data',v=>stdout+=v);host.stderr.on('data',v=>stderr+=v);host.on('exit',c=>exitCode=c);await wait(()=>{if(exitCode!==undefined)throw Error(stderr);return stdout.includes('listening');});
 const identity=spawnSync(python,['-c','import psutil,json,sys;p=psutil.Process(int(sys.argv[1]));print(json.dumps({"pid":p.pid,"created":p.create_time()}))',String(host.pid)],{encoding:'utf8'});assert.equal(identity.status,0);await writeFile(path.join(out,'OWNER.json'),identity.stdout);
 await wait(async()=> (await api('/api/rfic/circuit-t1/readiness')).body.ready);
 browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1440,height:1040},protocolTimeout:90000});const page=await browser.newPage();page.setDefaultTimeout(90000);page.on('pageerror',e=>errors.push(String(e)));
 page.on('request',r=>{if(r.url().startsWith(origin+'/api/'))event({event:'request',method:r.method(),path:new URL(r.url()).pathname,body:r.postData()?loads(r.postData()):null});});
 page.on('response',r=>{if(r.url().startsWith(origin+'/api/'))event({event:'response',status:r.status(),path:new URL(r.url()).pathname});});
 const loaded=async(p=page)=>{await p.waitForSelector('[data-rust-mounted="true"][data-t1-loaded="true"]');await p.waitForSelector('[data-action="t1-check"]');};
 const idle=(p=page)=>p.waitForFunction(()=>{const e=document.querySelector('[data-rust-mounted]');return e?.getAttribute('data-t1-saving')!=='true'&&e?.getAttribute('data-t1-busy')==='false';});
 const click=async(action,id=null,p=page)=>{await p.bringToFront();await idle(p);const q=`[data-action="t1-${action}"]${id?`[data-id="${id}"]`:''}`;event({event:'action',action,id});await p.$eval(q,e=>{for(let a=e.parentElement;a;a=a.parentElement)if(a.tagName==='DETAILS')a.open=true;});assert.equal(await p.$eval(q,e=>e.disabled),false,q);await p.click(q);await idle(p);};
 const fill=async(id,value,p=page)=>{await p.evaluate((id,value)=>{const e=document.getElementById(id);e.value=value;e.dispatchEvent(new Event('input',{bubbles:true}));},id,value);await idle(p);};
 const notice=(p=page)=>p.$eval('[role=status]',e=>e.textContent);
 const rawStore=(p=page)=>p.evaluate(()=>new Promise((resolve,reject)=>{const o=indexedDB.open('metaclaw-rust-studio',1);o.onerror=()=>reject(o.error);o.onsuccess=()=>{const d=o.result,t=d.transaction('workspaces'),q=t.objectStore('workspaces').get('rfic-circuit-t1');q.onsuccess=()=>resolve(q.result);q.onerror=()=>reject(q.error);t.oncomplete=()=>d.close();};}));
 const state=async(p=page)=>JSON.parse(await rawStore(p));
 const isPost=e=>e.event==='request'&&e.method==='POST'&&['/api/rfic/circuit-t1/jobs','/api/rfic/circuit-t1/campaigns'].includes(e.path);
 let inheritedPosts=0;
 const posts=()=>[...Array(inheritedPosts),...events.filter(isPost)];
 const download=async(name)=>{const b=Buffer.from(await page.$eval('#lens-download',async e=>Array.from(new Uint8Array(await(await fetch(e.href)).arrayBuffer()))));await writeFile(path.join(out,name),b);return b;};
 await page.goto(origin+'/rfic/circuit-t1',{waitUntil:'domcontentloaded'});await loaded();await click('check');assert.match(await notice(),/readiness and retained/);
 let pending=(await state()).pending,draft=(await state()).work.draft;
 if(pending){
  assert.ok(replay);assert.deepEqual(previous.t1_profile,t1);const priorEvents=(await readFile(path.join(replay,'HTTP.jsonl'),'utf8')).trim().split('\n').map(JSON.parse).filter(isPost);assert.equal(priorEvents.length,1);assert.deepEqual(priorEvents[0].body,pending.body);inheritedPosts=1;
  await writeFile(path.join(out,'RECOVERED_PRIOR_SUBMISSION.json'),JSON.stringify({replay,pending,previous_post:priorEvents[0]},null,2));
  check('Resume exact retained pending request after the prior harness wording failure; accepted export/draft checks and the original status POST are not repeated');
 }else{
 if(!replay){await click('pair',retained.job.pair_id);await click('open',retained.job.run_id);}else{assert.deepEqual(previous.t1_profile,t1);await click('result');}
 assert.deepEqual((await state()).record,retained);assert.equal(await page.$eval('[data-t1-displayed-run]',e=>e.dataset.t1DisplayedRun),retained.job.run_id);
 assert.equal(await page.$$eval('table',ts=>ts.find(t=>t.caption?.textContent==='Original comparison gates').tBodies[0].rows.length),11);
 await click('export-result');assert.deepEqual(loads((await download('record.yaml')).toString()),retained);await page.screenshot({path:path.join(out,'recorded-comparison.png')});
 await click('draft');await fill('t1-model','next:1');await click('apply-model');assert.equal((await state()).work.draft.model,'next:1');draft=(await state()).work.draft;
 await click('result');assert.deepEqual((await state()).record,retained);await page.reload({waitUntil:'domcontentloaded'});await loaded();assert.deepEqual((await state()).work.draft,draft);assert.deepEqual((await state()).record,retained);assert.equal(posts().length,0);await click('check');
 check('Actual paired host opens exact recorded comparison with 11 gates; changed next-study model, recorded result and pane survive reload without a calculation');
 await page.evaluate(()=>{window.t1Put=IDBObjectStore.prototype.put;IDBObjectStore.prototype.put=function(){throw new DOMException('Controlled before-submit quota','QuotaExceededError');};});await click('status-control');assert.match(await notice(),/not saved/);assert.equal(posts().length,0);assert.equal((await state()).pending,null);await page.evaluate(()=>{IDBObjectStore.prototype.put=window.t1Put;delete window.t1Put;});
 await page.evaluate(()=>{const original=window.fetch;window.fetch=async(...args)=>{const r=await original(...args);if(args[0] instanceof Request&&args[0].method==='POST'&&args[0].url.endsWith('/circuit-t1/jobs')){window.fetch=original;throw new TypeError('Controlled lost T1 response after acceptance');}return r;};});
 await click('status-control');assert.match(await notice(),/(failed|interrupted) or timed out/);pending=(await state()).pending;assert.ok(pending);assert.equal(posts().length,1);
 }
 await page.reload({waitUntil:'domcontentloaded'});await loaded();assert.deepEqual((await state()).pending,pending);assert.equal(posts().length,1);await click('check');
 await page.evaluate(namespace=>{const original=window.fetch;window.fetch=async(...args)=>{const r=await original(...args);if(args[0] instanceof Request&&args[0].url.endsWith('/circuit-t1/capabilities')){window.fetch=original;return new Response((await r.text()).replace(namespace,'f'.repeat(12)),{status:200,headers:{'Content-Type':'application/yaml'}});}return r;};},pending.owner.namespace);
 await click('recover');assert.match(await notice(),/another runtime namespace/);assert.deepEqual((await state()).pending,pending);assert.equal(posts().length,1);
 await click('recover');await wait(async()=>{const s=await state();if(s.job?.status==='completed')return true;await click('refresh');return false;});
 const recovered=await state();assert.equal(recovered.pending,null);assert.equal(recovered.record.job.operation,'status');assert.equal(recovered.record.report.trials.length,38);assert.deepEqual(recovered.input,pending.body);assert.deepEqual(recovered.work.draft,draft);assert.equal(posts().length,1);
 check('Quota failure sends nothing; lost actual status reply survives reload; foreign namespace refuses; exact saved request recovery reads 38 original trials with one POST and no model/native dispatch');
 await click('draft');await fill('t1-model','gemma4:e4b');await click('apply-model');await click('create');assert.equal(posts().length,2);
 await wait(async()=>{const s=await state();if(s.job?.status==='completed')return true;await click('refresh');return false;});
 const initialized=await state();assert.equal(initialized.record.job.operation,'init');assert.notEqual(initialized.work.pair_id,retained.job.pair_id);assert.equal(initialized.pair.model,'gemma4:e4b');assert.equal(initialized.record.report.arms.ado.campaign.budget.native_attempts,38);
 await click('export');const portable=(await download('workspace.yaml')).toString();assert.deepEqual(loads(portable),initialized.work);
 await page.reload({waitUntil:'domcontentloaded'});await loaded();assert.deepEqual((await state()).record,initialized.record);assert.equal(posts().length,2);await click('check');
 check('Actual Create paired study captures two independent original campaign inputs, journals and model selection; portable workspace and initialization result reopen without an evaluation');
 const other=await browser.newPage();await other.goto(origin+'/rfic/circuit-t1',{waitUntil:'domcontentloaded'});await loaded(other);await click('draft');await fill('t1-model','next:2');await click('apply-model');const current=await rawStore();await click('draft',null,other);assert.match(await notice(other),/Another tab changed|not saved/);assert.equal(await rawStore(),current);await other.close();
 await click('export');const recovery=(await download('recovery-workspace.yaml')).toString();const saved=await rawStore();await writeFile(path.join(out,'SESSION.json'),saved);
 await page.evaluate(()=>new Promise((resolve,reject)=>{const o=indexedDB.open('metaclaw-rust-studio',1);o.onsuccess=()=>{const d=o.result,t=d.transaction('workspaces','readwrite');t.objectStore('workspaces').put('retained invalid circuit bytes','rfic-circuit-t1');t.oncomplete=()=>{d.close();resolve();};t.onerror=()=>reject(t.error);};}));
 await page.reload({waitUntil:'domcontentloaded'});await loaded();assert.match(await notice(),/Saved circuit workspace refused/);await click('copy-retained');assert.equal((await download('rejected-saved.txt')).toString(),'retained invalid circuit bytes');await fill('t1-document',recovery);await click('import');assert.match(await notice(),/workspace opened/);assert.deepEqual((await state()).work,loads(recovery));assert.equal(posts().length,2);
 assert.equal(inferenceRequests,0);assert.deepEqual(errors,[]);check('Stale tab cannot overwrite the current owner; malformed saved bytes stay exportable and explicit compatible workspace recovery changes no runtime evidence');
 await writeFile(path.join(out,'PUBLIC.json'),JSON.stringify([retained,recovered.record,initialized.record],null,2));
}catch(e){failure=String(e.stack??e);if(browser){const ps=await browser.pages();try{await writeFile(path.join(out,'FAILURE.html'),await ps.at(-1).content());await ps.at(-1).screenshot({path:path.join(out,'FAILURE.png')});}catch{}}}
finally{
 if(browser)await browser.close();
 if(host){try{await wait(async()=>{if(exitCode!==undefined)return true;try{await api('/api/shutdown',{});}catch(e){event({event:'shutdown_response_closed',message:String(e)});}return exitCode!==undefined;},35000);const closed=JSON.parse(await readFile(path.join(out,'jobs/T1_CLOSE.json'),'utf8'));assert.equal(closed.cleanup_verified,true);assert.equal(exitCode,0);const absent=spawnSync(python,['-c','import psutil,sys;assert not psutil.pid_exists(int(sys.argv[1]))',String(host.pid)],{encoding:'utf8'});assert.equal(absent.status,0);cleanup={host_pid:host.pid,exit_code:exitCode,t1:closed,owned_host_exited:true};}catch(e){cleanup={error:String(e.stack??e),pid:host.pid,exit_code:exitCode};failure??=cleanup.error;}}
 if(tags.listening)await new Promise(r=>tags.close(r));await writeFile(path.join(out,'stdout.log'),stdout);await writeFile(path.join(out,'stderr.log'),stderr);
}
let removed=false;if(!failure){try{assert.equal(path.dirname(profile),out);await rm(profile,{recursive:true,force:true});removed=true;}catch(e){cleanupBlocked=String(e);}}
const receipt={schema:'metaclaw.t1-runtime-desktop/1',started_utc:started,finished_utc:new Date().toISOString(),passed:!failure,replayed_from:replay,checks,failure,build,runtime,browser_errors:errors,cleanup,browser_closed:!!browser,browser_profile_removed:removed,cleanup_blocked:cleanupBlocked,software_fixture:true,fresh_inert_attempts:0,real_ngspice_calls:0,model_calls:inferenceRequests,gpu_calls:0,hfss_calls:0,installed_changed:false};await writeFile(path.join(out,'RESULT.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt));if(failure)process.exitCode=1;
