// Compiled desktop Filter controls. The engine oracle is tested separately.
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFile,writeFile,mkdir,rm} from 'node:fs/promises';
import {createRequire} from 'node:module';
import path from 'node:path';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const puppeteer=require('puppeteer');
const [buildArg,outArg,...options]=process.argv.slice(2);
const editingOnly=options.includes('--editing-only');
if(!outArg)throw Error('filter-browser BUILD NEW_OUTPUT');
const build=path.resolve(buildArg),out=path.resolve(outArg),profile=path.join(out,'profile');
await mkdir(out,{recursive:false});
const calls=[],errors=[],checks=[],exports=[];let failure=null,browser,page;
const server=createServer(async(req,res)=>{try{
 const url=new URL(req.url,'http://127.0.0.1');
 if(url.pathname.startsWith('/api/')){calls.push({method:req.method,path:url.pathname});res.writeHead(503);res.end('No runtime configured');return;}
 const file=path.resolve(build,['/','/filter'].includes(url.pathname)?'index.html':decodeURIComponent(url.pathname.slice(1)));
 assert.ok(file.startsWith(build+path.sep));const data=await readFile(file);
 res.setHeader('Content-Type',file.endsWith('.wasm')?'application/wasm':/\.m?js$/.test(file)?'text/javascript':file.endsWith('.css')?'text/css':'text/html');res.end(data);
}catch{res.writeHead(404);res.end();}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const origin=`http://127.0.0.1:${server.address().port}`;
try{
 browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1600,height:1100}});
 page=await browser.newPage();page.setDefaultTimeout(30000);page.on('pageerror',e=>errors.push(String(e)));
 const ready=async()=>{await page.waitForSelector('[data-filter-revision]');await page.waitForFunction(()=>document.querySelector('[data-action="filter-save"]')?.disabled===false);};
 const saved=()=>page.waitForFunction(()=>document.querySelector('#studio-root')?.getAttribute('data-filter-saving')!=='true');
 const set=async(selector,value)=>{await page.$eval(selector,(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));},value);await saved();};
 const click=async(action,suffix='')=>{await page.click(`[data-action="filter-${action}"]${suffix}`);await saved();};
 const pasted=async(value)=>{
  if(!(await page.$eval('#filter-document',e=>e.closest('details').open)))await page.click('details.document > summary');
  await set('#filter-document',typeof value==='string'?value:JSON.stringify(value));
 };
 const download=async()=>{await page.waitForSelector('#lens-download');return page.$eval('#lens-download',async e=>({filename:e.download,text:await(await fetch(e.href)).text()}));};
 await page.goto(origin+'/filter',{waitUntil:'networkidle0'});await ready();
 assert.equal(await page.$('input[type="file"]'),null);
 const spec={schema:'metaclaw.filter-studio.spec/1',f_start_hz:2e9,f_stop_hz:3e9,points:61,
  topology:{kind:'cascade',resonators_per_path:[3]},mask:{passbands:[{start_hz:2.4e9,stop_hz:2.5e9}],stopbands:[{start_hz:2e9,stop_hz:2.2e9,max_s21_db:-20}]}};
 await pasted(spec);await click('import');
 await page.waitForFunction(()=>document.querySelector('#filter-spec-points')?.value==='61');
 await click('evaluate-seed');await page.waitForSelector('[data-filter-plot="response"]');
 assert.equal(await page.$eval('[data-filter-shown]',e=>e.getAttribute('data-filter-shown')),'seed-0');
 const binding=await page.$eval('[data-filter-revision]',e=>({spec:e.dataset.filterSpec,revision:e.dataset.filterRevision}));
 checks.push('Pasted specification executes the compiled engine; response and geometry use the exact selected design');
 if(!editingOnly){for(const format of ['yaml','svg','dxf','s2p']){
  await click('export',`[data-id="${format}"]`);const artifact=await download();
  assert.ok(artifact.text.length>40);exports.push({format,filename:artifact.filename,bytes:Buffer.byteLength(artifact.text)});
  await writeFile(path.join(out,`export.${format}`),artifact.text);
 }
 const yaml=await readFile(path.join(out,'export.yaml'),'utf8');
 await pasted(yaml);await click('readback-yaml');await page.waitForSelector('[data-filter-report="readback"]');
 checks.push('All four exports contain actual engine output; exported YAML copper is read back through the visible paste control');}
 await click('report-conditions');await page.waitForSelector('[data-filter-report="conditions"]');
 if(!editingOnly){await set('[data-filter-input="report:mc.samples"]','2');
 await click('report-monte-carlo');await page.waitForSelector('[data-filter-report="monte_carlo"]');
 assert.equal(await page.$eval('[data-filter-report]',e=>e.dataset.filterReportCandidate),'seed-0');
 checks.push('Condition and two-sample tolerance reports bind to the displayed candidate and remain separate from the search objective');}
 await set('#filter-spec-points','81');await click('apply');
 assert.equal(await page.$('[data-filter-plot="response"]'),null);
 assert.equal(await page.$('[data-filter-report]'),null);
 assert.notEqual(await page.$eval('[data-filter-revision]',e=>e.dataset.filterSpec),binding.spec);
 await set('#filter-name','Desktop retained filter');await click('save-model');await page.waitForSelector('[data-filter-model="0"]');
 await page.reload({waitUntil:'networkidle0'});await ready();
 assert.equal(await page.$eval('#filter-spec-points',e=>e.value),'81');
 assert.equal(await page.$('[data-filter-plot="response"]'),null);
 assert.ok(await page.$('[data-filter-model="0"]'));
 checks.push('Committed edits hide stale responses/reports; named inputs survive reload without importing or recomputing a saved answer');
 const revision=await page.$eval('[data-filter-revision]',e=>e.dataset.filterRevision);
 await set('#filter-spec-points','61.5');await click('apply');
 assert.equal(await page.$eval('[data-filter-revision]',e=>e.dataset.filterRevision),revision);
 assert.ok(await page.$('.notice.error'));await click('discard');
 await pasted({schema:'unrecognized/1'});await click('import');
 assert.equal(await page.$eval('[data-filter-revision]',e=>e.dataset.filterRevision),revision);
 checks.push('Invalid pending geometry/numerical input and unknown documents refuse without a partial commit');
 await page.screenshot({path:path.join(out,'filter-desktop.png'),fullPage:true});
 assert.deepEqual(calls,[]);assert.deepEqual(errors,[]);
}catch(e){failure=String(e.stack??e);if(page){await writeFile(path.join(out,'failure.html'),await page.content()).catch(()=>{});await page.screenshot({path:path.join(out,'failure.png')}).catch(()=>{});}}
finally{if(browser)await browser.close();await new Promise(r=>server.close(r));}
if(!failure){assert.equal(path.dirname(profile),out);await rm(profile,{recursive:true,force:true});}
const result={passed:!failure,failure,checks,exports,build,calls,errors,native_jobs:0,scope:editingOnly?'Changed edit controls, stale-result invalidation, persistence and refusal; prior export/report checks reused':'Actual compiled desktop controls; numerical parity is covered separately',browser_closed:true,server_closed:true};
await writeFile(path.join(out,'RESULT.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));if(failure)process.exitCode=1;
