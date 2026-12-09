// Actual Rust/WASM -> configured Rust HTTP host -> owned Rust scalar worker.
// The caller owns host startup/shutdown and must explicitly authorize this lane.
import assert from 'node:assert/strict';
import {mkdir,readFile,writeFile,rm} from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const puppeteer=require('puppeteer');
const [origin,outArg,sceneArg,jobsArg,mode='reopen',runId='']=process.argv.slice(2);
if(!/^http:\/\/127\.0\.0\.1:\d+$/.test(origin)||!outArg||!sceneArg||!jobsArg||!['reopen','evaluate-cancel'].includes(mode))throw Error('hemisphere-live.mjs LOOPBACK NEW_EVIDENCE SMALL_SCENE_JSON LENS_JOBS_ROOT [reopen|evaluate-cancel] [RUN_ID]');
const out=path.resolve(outArg),jobsRoot=path.resolve(jobsArg);await mkdir(out,{recursive:false});
const profile=path.join(out,'browser-profile');
const checks=[],errors=[],calls=[];const started=new Date().toISOString();let browser,failure=null,run=null,cancelledRun=null;
const check=value=>{checks.push(value);console.log(JSON.stringify(value));};
try {
  browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1440,height:1040}});
  const page=await browser.newPage();page.setDefaultTimeout(30000);page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(new URL(r.url()).pathname.startsWith('/api/'))calls.push({method:r.method(),path:new URL(r.url()).pathname});});
  const loaded=()=>page.waitForSelector('[data-rust-mounted="true"][data-lens-loaded="true"]');
  const idle=()=>page.waitForFunction(()=>{const e=document.querySelector('[data-rust-mounted]');return e?.getAttribute('data-hemisphere-busy')==='false'&&e?.getAttribute('data-lens-saving')==='false';});
  const click=async action=>{const selector=`[data-action="${action}"]`;await page.$eval(selector,e=>{for(let p=e.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;});await page.click(selector);await idle();};
  const fill=async(id,v)=>page.$eval(`#${id}`,(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));},v);
  const session=async()=>JSON.parse(await page.evaluate(()=>new Promise((resolve,reject)=>{const o=indexedDB.open('metaclaw-rust-studio',1);o.onerror=()=>reject(o.error);o.onsuccess=()=>{const d=o.result,t=d.transaction('workspaces'),r=t.objectStore('workspaces').get('lens');r.onsuccess=()=>resolve(r.result??'null');r.onerror=()=>reject(r.error);t.oncomplete=()=>d.close();};})));
  const notice=()=>page.$eval('[role=status]',e=>e.textContent);
  await page.goto(origin,{waitUntil:'networkidle0'});await loaded();await click('page-lens');await click('page-hemisphere');assert.equal(calls.length,0);
  await click('hemisphere-connect');assert.match(await notice(),/Connected/);
  const scene=JSON.parse(await readFile(sceneArg,'utf8'));assert.equal(scene.schema,'metahz.lens-hemisphere/v2');assert.equal(scene.shell.inner_radius_m,.02);assert.equal(scene.shell.nominal_pitch_m,.002);
  await fill('lens-document',JSON.stringify(scene));await click('hemisphere-open');assert.match(await notice(),/document admitted/);
  if(mode==='evaluate-cancel') {await click('hemisphere-evaluate');assert.match(await notice(),/accepted/);}
  else {assert.ok(runId);await fill('hemisphere-run-id',runId);await click('hemisphere-reopen');}
  const deadline=Date.now()+30000;
  while(Date.now()<deadline) {
    const job=(await session()).hemisphere.workspace.job;assert.ok(job,await notice());
    if(job.status==='succeeded')break;
    assert.ok(['running','queued'].includes(job.status),JSON.stringify(job));
    await new Promise(r=>setTimeout(r,100));await click('hemisphere-refresh');
  }
  const completed=(await session()).hemisphere;assert.equal(completed.workspace.job.status,'succeeded',await notice());
  run=completed.workspace.job.run_id;
  assert.equal(completed.workspace.selected_result.run_id,run);assert.equal(completed.workspace.selected_result.evaluation.evaluated_patch_count,639);
  assert.equal(completed.workspace.selected_result.evaluation.full_wave,false);assert.equal(completed.workspace.job.process_reaped,true);
  const sourceInput=JSON.parse(await readFile(path.join(jobsRoot,run,'input.json'),'utf8'));
  assert.deepEqual(completed.owner.scene,sourceInput.scene);assert.equal(completed.owner.client_request_id,sourceInput.client_request_id);
  check({name:'Actual Rust scalar job and exact saved input displayed by compiled Rust UI',run,patches:639,mode});
  for(const name of ['scene.yaml','candidate.yaml','metrics.yaml','fields.npz','fields.csv','result.yaml']) {
    await page.select('#hemisphere-artifact',name);await click('hemisphere-artifact');
    const bytes=Buffer.from(await page.$eval('#lens-download',async e=>Array.from(new Uint8Array(await(await fetch(e.href)).arrayBuffer()))));
    const expected=await readFile(path.join(jobsRoot,run,'outputs',name));assert.ok(bytes.equals(expected),`${name} bytes differ`);
    await writeFile(path.join(out,name),bytes);
  }
  await page.screenshot({path:path.join(out,'actual-scalar-result.png'),fullPage:false});
  const before=calls.filter(c=>c.method==='POST'&&c.path==='/api/lens/jobs').length;
  await page.reload({waitUntil:'networkidle0'});await loaded();assert.equal((await session()).hemisphere.workspace.selected_result.run_id,run);
  await click('hemisphere-refresh');assert.equal(calls.filter(c=>c.method==='POST'&&c.path==='/api/lens/jobs').length,before);
  check({name:'Six exact verified artifact downloads and reload/readback preserve run without fresh dispatch',artifacts:6});
  if(mode==='evaluate-cancel') {
    const workspace=(await session()).hemisphere.workspace;
    workspace.draft.shell.inner_radius_m=2.49;workspace.draft.shell.nominal_pitch_m=299792458/60e9/8;workspace.draft.target_m=[0,0,3000];workspace.draft.revision+=1;
    await fill('lens-document',JSON.stringify(workspace));await click('hemisphere-open');assert.match(await notice(),/document admitted/);
    assert.match(await page.$eval('.model-caption',e=>e.textContent),/99860316 physical patches/);
    assert.equal((await session()).hemisphere.workspace.draft.target_m[2],3000);
    await click('hemisphere-connect');await click('hemisphere-evaluate');assert.match(await notice(),/accepted/);
    let job=(await session()).hemisphere.workspace.job;cancelledRun=job.run_id;assert.notEqual(cancelledRun,run);
    const until=Date.now()+10000;
    while(Date.now()<until && !(Number(job.progress?.patches_completed)>0)) {
      assert.ok(['running','queued'].includes(job.status),JSON.stringify(job));
      await new Promise(r=>setTimeout(r,50));await click('hemisphere-refresh');job=(await session()).hemisphere.workspace.job;
    }
    assert.ok(Number(job.progress?.patches_completed)>0, 'Actual positive worker progress required before cancellation');
    assert.ok(job.progress.patches_completed<job.progress.total_patches);
    await writeFile(path.join(out,'progress-before-cancel.json'),JSON.stringify(job,null,2)+'\n');
    const cancelStarted=performance.now();await click('hemisphere-cancel');
    const cancelDeadline=Date.now()+15000;
    while(Date.now()<cancelDeadline) {job=(await session()).hemisphere.workspace.job;if(job.status==='cancelled')break;assert.ok(['running','cancelling'].includes(job.status));await new Promise(r=>setTimeout(r,50));await click('hemisphere-refresh');}
    assert.equal(job.status,'cancelled');assert.equal(job.process_reaped,true);assert.equal((await session()).hemisphere.workspace.selected_result.run_id,run);
    check({name:'Actual large scalar job cancelled after progress; owned worker completed cleanup and old result retained',run:cancelledRun,cancel_seconds:(performance.now()-cancelStarted)/1000,job});
  }
  assert.deepEqual(errors,[]);
  const dispatches=calls.filter(c=>c.method==='POST'&&c.path==='/api/lens/jobs').length;assert.equal(dispatches,mode==='evaluate-cancel'?2:0);
}catch(e){failure=String(e.stack??e);}
finally{if(browser)await browser.close();}
if(!failure)await rm(profile,{recursive:true,force:true});
const receipt={schema:'metaclaw.rust-hemisphere-live-browser/1',started_utc:started,finished_utc:new Date().toISOString(),passed:!failure,mode,origin,run,cancelled_run:cancelledRun,checks,errors,calls,failure,harp_jobs:0,gpu_calls:0,hfss_calls:0,full_wave_qualification:false,browser_closed:true,browser_profile_removed:!failure,host_cleanup:'Owned by caller; require separate shutdown/child receipt'};
await writeFile(path.join(out,'RESULT.json'),JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify(receipt,null,2));if(failure)process.exitCode=1;
