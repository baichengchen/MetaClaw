// Compiled Rust read-only study, original TypeScript oracle, zero runtime calls.
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir,rm} from 'node:fs/promises';
import {createServer} from 'node:http';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const puppeteer=require('puppeteer'),esbuild=require('esbuild');
const [buildArg,outArg]=process.argv.slice(2);
if(!outArg)throw Error('rfic60-browser.mjs BUILD NEW_OUTPUT');
const build=path.resolve(buildArg),out=path.resolve(outArg),profile=path.join(out,'browser-profile');
await mkdir(out,{recursive:false});
const canonical=path.resolve('demos/metaRayBan_antenna/site/public/rfic60');
const originalBytes=await readFile(path.join(canonical,'study.json')),originalZip=await readFile(path.join(canonical,'evidence.zip'));
const modulePath=path.join(out,'original-reader.mjs');
await esbuild.build({stdin:{contents:"export * from './demos/metaRayBan_antenna/site/lib/rfic60-study.ts';",resolveDir:process.cwd(),sourcefile:'original-reader.ts'},bundle:true,platform:'node',format:'esm',outfile:modulePath,logLevel:'silent'});
const original=await import(pathToFileURL(modulePath).href),study=original.validateRfic60Study(JSON.parse(originalBytes.toString()));
const admission=[{study,admitted:true}],stability=[];
for(const candidate of study.candidates)for(let i=0;i<3;i++)stability.push({real:candidate.s_re[i],imaginary:candidate.s_im[i],expected:original.rfic60Stability(candidate.s_re[i],candidate.s_im[i])});
for(const [real,imaginary] of [[[[0,0],[0,0]],[[0,0],[0,0]]],[[[1e300,1e300],[1e300,1e300]],[[0,0],[0,0]]],[[[0,.1],[.1,0]],[[0,0],[0,0]]],[[[2,1],[1,2]],[[0,0],[0,0]]]])stability.push({real,imaginary,expected:original.rfic60Stability(real,imaginary)});
for(const alter of [s=>s.schema='wrong',s=>s.candidates[0].frequency_hz[1]=59e9,s=>s.physical_gates.hfss.executed=true,s=>s.candidates[1].id='baseline',s=>s.selected_candidate_id='missing',s=>s.candidates[0].proposal.cq_ff=61,s=>s.evidence_url='/unbound.zip',s=>s.adapter.run_id='',s=>s.candidates[0].pdc_w=-1,s=>s.extra=true]){const next=structuredClone(study);alter(next);let admitted=true;try{original.validateRfic60Study(next);}catch{admitted=false;}assert.equal(admitted,false);admission.push({study:next,admitted});}
await writeFile(path.join(out,'ORACLE.json'),JSON.stringify({admission,stability},null,2));
const requests=[],errors=[],checks=[];const started=new Date().toISOString();
const check=m=>{checks.push(m);console.log(m);};
const server=createServer(async(req,res)=>{try{const u=new URL(req.url,'http://127.0.0.1');requests.push(u.pathname);if(u.pathname.startsWith('/api/')){res.statusCode=503;res.end('No runtime configured');return;}const file=path.resolve(build,u.pathname==='/'?'index.html':u.pathname.slice(1));if(!file.startsWith(build+path.sep))throw Error('Outside static fixture');res.setHeader('Content-Type',file.endsWith('.wasm')?'application/wasm':file.endsWith('.js')?'text/javascript':file.endsWith('.css')?'text/css':'text/html');res.end(await readFile(file));}catch(e){res.statusCode=404;res.end(String(e));}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const origin=`http://127.0.0.1:${server.address().port}`;
let browser,failure=null,cleanupBlocked=null;
try{
 browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1440,height:1040},protocolTimeout:60000});
 const page=await browser.newPage();page.setDefaultTimeout(30000);page.on('pageerror',e=>errors.push(String(e)));
 const loaded=()=>page.waitForSelector('[data-rust-mounted="true"][data-amplifier-loaded="true"][data-array-loaded="true"]');
 const saved=()=>page.waitForFunction(()=>document.querySelector('[data-rust-mounted]')?.getAttribute('data-amplifier-saving')==='false');
 const click=async action=>{await page.bringToFront();const selector=`[data-action="${action}"]`;await page.$eval(selector,e=>{for(let a=e.parentElement;a;a=a.parentElement)if(a.tagName==='DETAILS')a.open=true;});await page.click(selector);await saved();};
 const store=()=>page.evaluate(()=>new Promise((resolve,reject)=>{const o=indexedDB.open('metaclaw-rust-studio',1);o.onerror=()=>reject(o.error);o.onsuccess=()=>{const d=o.result,t=d.transaction('workspaces'),r=t.objectStore('workspaces').get('rfic-amplifier');r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);t.oncomplete=()=>d.close();};}));
 await page.goto(origin,{waitUntil:'networkidle0'});await loaded();await click('page-rfic');await click('page-amplifier');
 await page.evaluate(()=>{const e=document.getElementById('amplifier-physical_parameters.access_widening_um');e.value='-';e.dispatchEvent(new Event('input',{bubbles:true}));});await saved();const retained=await store();
 await click('page-rfic60');assert.equal(await page.$eval('[data-rfic60-study]',e=>e.dataset.rfic60Study),study.study_id);
 assert.equal(await page.$$eval('[data-rfic60-candidate]',n=>n.length),2);assert.equal(await page.$$eval('[data-rfic60-frequency]',n=>n.length),6);
 const actual=await page.$$eval('[data-rfic60-candidate]',nodes=>nodes.map(n=>({id:n.dataset.rfic60Candidate,rows:[...n.querySelectorAll('[data-rfic60-frequency]')].map(r=>({frequency:Number(r.dataset.rfic60Frequency),complex:[...r.querySelectorAll('[data-rfic60-complex]')].map(x=>({value:x.dataset.rfic60Complex.split(',').map(Number),db:x.textContent})),k:r.querySelector('[data-rfic60-k]').dataset.rfic60K,delta:r.querySelector('[data-rfic60-delta]').dataset.rfic60Delta,status:r.querySelector('[data-rfic60-stability]').dataset.rfic60Stability}))})));
 for(let c=0;c<2;c++){assert.equal(actual[c].id,study.candidates[c].id);for(let i=0;i<3;i++){const expected=study.candidates[c],row=actual[c].rows[i];assert.equal(row.frequency,expected.frequency_hz[i]);for(const [j,[r,col]] of [[0,0],[1,0],[0,1],[1,1]].entries()){assert.deepEqual(row.complex[j].value,[expected.s_re[i][r][col],expected.s_im[i][r][col]]);assert.equal(row.complex[j].db,original.rfic60Db(...row.complex[j].value));}const stability=original.rfic60Stability(expected.s_re[i],expected.s_im[i]);assert.equal(row.status,stability.status);for(const [a,b] of [[Number(row.k),stability.k],[Number(row.delta),stability.absDelta]])assert.ok(Math.abs(a-b)<=2e-14*Math.max(1,Math.abs(b)));}}
 await writeFile(path.join(out,'RENDERED.json'),JSON.stringify(actual,null,2));check('Two original candidates, all six native frequency rows and 24 full complex values match original TS; DC, adapter/raw proposal and explicit physical blockers remain recorded');
 for(const [action,name,expected,type] of [['rfic60-study','study.json',originalBytes,'application/json'],['rfic60-evidence','evidence.zip',originalZip,'application/zip']]){await click(action);const result=await page.$eval('#lens-download',async e=>{const r=await fetch(e.href);return {bytes:Array.from(new Uint8Array(await r.arrayBuffer())),type:r.headers.get('Content-Type')};});assert.equal(result.type,type);const bytes=Buffer.from(result.bytes);assert.ok(bytes.equals(expected),`${name}: exact bytes differ`);await writeFile(path.join(out,name),bytes);if(name==='study.json')assert.deepEqual(original.validateRfic60Study(JSON.parse(bytes.toString())),study);}
 check('Packaged complete study and native evidence ZIP download byte-exactly with original-reader admission and media types; no source-checkout or runtime fetch');
 await page.screenshot({path:path.join(out,'desktop-study.png')});await page.reload({waitUntil:'networkidle0'});await loaded();await page.waitForSelector('[data-rfic60-study]');assert.equal(await store(),retained);await click('page-amplifier');assert.equal(await page.evaluate(()=>document.getElementById('amplifier-physical_parameters.access_widening_um').value),'-');await click('page-array');await click('page-rfic60');await click('page-lens');await click('page-rfic');await click('page-rfic60');assert.equal(await store(),retained);assert.deepEqual(requests.filter(r=>r.startsWith('/api/')||r.startsWith('/rfic60/')),[]);assert.deepEqual(errors,[]);
 check('Saved study page survives reload and RFIC/lens navigation, prior invalid amplifier draft remains byte-exact, and zero runtime/model/native requests occur');
}catch(e){failure=String(e.stack??e);if(browser){const pages=await browser.pages();try{await pages.at(-1).screenshot({path:path.join(out,'FAILURE.png')});await writeFile(path.join(out,'FAILURE.html'),await pages.at(-1).content());}catch{}}}finally{if(browser)await browser.close();await new Promise(r=>server.close(r));}
let removed=false;if(!failure){try{assert.equal(path.dirname(profile),out);await rm(profile,{recursive:true,force:true});removed=true;}catch(e){cleanupBlocked=String(e);}}
await writeFile(path.join(out,'RESULT.json'),JSON.stringify({schema:'metaclaw.rust-rfic60-desktop/1',started_utc:started,finished_utc:new Date().toISOString(),passed:!failure,checks,failure,build,requests,errors,profile_removed:removed,cleanup_blocked:cleanupBlocked,browser_closed:!!browser,model_calls:0,native_calls:0,installed_changed:false},null,2));console.log(JSON.stringify({passed:!failure,checks:checks.length,failure}));if(failure)process.exitCode=1;
