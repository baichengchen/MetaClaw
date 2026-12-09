// Compiled desktop editor integration only; unchanged twelve-method math is not replayed.
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFile,writeFile,mkdir,rm} from 'node:fs/promises';
import {createRequire} from 'node:module';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url)),puppeteer=require('puppeteer');
const [buildArg,outArg]=process.argv.slice(2);if(!outArg)throw Error('BUILD NEW_OUTPUT required');
const build=path.resolve(buildArg),out=path.resolve(outArg),profile=path.join(out,'profile');await mkdir(out,{recursive:false});
const calls=[],errors=[],checks=[];let browser,failure=null;
const server=createServer(async(req,res)=>{try{const url=new URL(req.url,'http://127.0.0.1');if(url.pathname.startsWith('/api/')){calls.push({method:req.method,path:url.pathname});res.writeHead(503);res.end('error: No runtime');return;}const file=path.resolve(build,url.pathname==='/learning'?'index.html':decodeURIComponent(url.pathname.slice(1)));assert.ok(file.startsWith(build+path.sep));const data=await readFile(file);res.setHeader('Content-Type',file.endsWith('.wasm')?'application/wasm':/\.m?js$/.test(file)?'text/javascript':file.endsWith('.css')?'text/css':/\.woff2?$/.test(file)?'font/woff2':'text/html');res.end(data);}catch{res.writeHead(404);res.end();}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const origin=`http://127.0.0.1:${server.address().port}`;
try{
 browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1536,height:1050}});
 const page=await browser.newPage();page.setDefaultTimeout(20000);page.on('pageerror',e=>errors.push(String(e)));
 const ready=()=>page.waitForSelector('[data-learning-loaded="true"]');
 const saved=()=>page.waitForFunction(()=>document.querySelector('[data-learning-storage-status]')?.textContent==='Method draft storage is current.');
 const edit=async(selector,value)=>{await page.$eval(selector,(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));},value);await saved();};
 const click=action=>page.click(`[data-action="${action}"]`);
 const exportText=async(kind)=>{await click('learning-'+kind);await page.waitForSelector('#lens-download');return page.$eval('#lens-download',async e=>({filename:e.download,text:await(await fetch(e.href)).text()}));};
 await page.goto(origin+'/learning',{waitUntil:'networkidle0'});await ready();await saved();
 await edit('[data-learning-parameter="f1Hz"]','1.25');await click('learning-calculate');await page.waitForSelector('[data-learning-result]');
 const component=await page.$eval('[data-learning-component-value]',e=>({id:e.dataset.learningComponentValue,value:Number(e.value)}));
 const changed=component.value*1.25;await edit(`[data-learning-component-value="${component.id}"]`,String(changed));
 assert.match(await page.$eval('[data-learning-result]',e=>e.textContent),/Inputs changed/);
 await click('learning-calculate');await page.waitForSelector('[data-learning-result]');assert.equal(await page.$('[data-learning-error]'),null);
 const exactInputs=await exportText('export-inputs');await writeFile(path.join(out,'edited-input.yaml'),exactInputs.text);
 assert.equal(loads(exactInputs.text).component_values[component.id],changed);
 const result=await exportText('export-result');await writeFile(path.join(out,'edited-result.yaml'),result.text);
 assert.equal(loads(result.text).component_values[component.id],changed);checks.push('Actual component edit reaches calculation and exact inputs/result exports');
 await edit('[data-learning-sweep="low"]','0.2');await edit('[data-learning-sweep="high"]','3');await edit('[data-learning-sweep="count"]','11');
 await click('learning-sweep');await page.waitForSelector('[data-learning-sweep-result] [data-sample-count="11"]');
 const csv=await exportText('csv');await writeFile(path.join(out,'sweep.csv'),csv.text);const rows=csv.text.trim().split('\n');assert.equal(rows.length,12);assert.equal(Number(rows[1].split(',')[0]),2e8);assert.ok(Math.abs(Number(rows.at(-1).split(',')[0])-3e9)<1e-5);
 const physical=await exportText('export-physical');await writeFile(path.join(out,'physical-seed.yaml'),physical.text);assert.equal(loads(physical.text).physical_qualified,false);checks.push('Configured eleven-point sweep and physical seed export retain analytical scope');
 await page.select('#learning-method','matching.l-network');await saved();await edit('[data-learning-parameter="sourceR"]','75');
 await page.select('#learning-method','filter.ladder');await saved();assert.equal(await page.$eval('[data-learning-parameter="f1Hz"]',e=>e.value),'1.25');assert.equal(await page.$eval('[data-learning-sweep="count"]',e=>e.value),'11');assert.equal(await page.$eval(`[data-learning-component-value="${component.id}"]`,e=>Number(e.value)),changed);
 await page.reload({waitUntil:'networkidle0'});await ready();await saved();assert.equal(await page.$('[data-learning-result]'),null);assert.equal(await page.$eval('[data-learning-parameter="f1Hz"]',e=>e.value),'1.25');
 await page.select('#learning-method','matching.l-network');await saved();assert.equal(await page.$eval('[data-learning-parameter="sourceR"]',e=>e.value),'75');assert.equal(await page.$('[data-learning-result]'),null);checks.push('Independent method inputs/components/sweeps survive switches and reload without recalculating');
 const workspace=await exportText('export-workspace');const decoded=JSON.parse(workspace.text);assert.ok(decoded.methods['filter.ladder']);assert.ok(decoded.methods['matching.l-network']);await writeFile(path.join(out,'workspace.json'),workspace.text);
 await page.select('#learning-method','filter.ladder');await saved();await click('learning-calculate');await page.waitForSelector('[data-learning-result]');
 await exportText('export-result');await edit('[data-learning-parameter="order"]','invalid');assert.equal(await page.$('#lens-download'),null);await click('learning-calculate');await page.waitForSelector('[data-learning-error]');assert.equal(await page.$('.rf-response'),null);checks.push('Invalid edits remove old result/download and produce visible refusal');
 // A real second tab writes the same IndexedDB document; stale tab must not overwrite it.
 await edit('[data-learning-parameter="order"]','5');await saved();
 const other=await browser.newPage();await other.goto(origin+'/learning',{waitUntil:'networkidle0'});await other.waitForSelector('[data-learning-loaded="true"]');
 await edit('[data-learning-parameter="order"]','7');await saved();
 await other.$eval('[data-learning-parameter="order"]',e=>{e.value='3';e.dispatchEvent(new Event('input',{bubbles:true}));});
 await other.waitForFunction(()=>document.querySelector('[data-learning-storage-status]')?.textContent.includes('blocked'));
 await other.reload({waitUntil:'networkidle0'});await other.waitForSelector('[data-learning-loaded="true"]');assert.equal(await other.$eval('[data-learning-parameter="order"]',e=>e.value),'7');await other.close();checks.push('Cross-tab stale CAS refuses overwrite and reload reads the actual winning draft');
 await page.screenshot({path:path.join(out,'workspace.png')});assert.deepEqual(calls,[]);assert.deepEqual(errors,[]);
}catch(e){failure=String(e.stack??e);}finally{if(browser)await browser.close();await new Promise(r=>server.close(r));}
if(!failure){assert.equal(path.dirname(profile),out);await rm(profile,{recursive:true,force:true});}
const result={passed:!failure,failure,build,checks,calls,errors,numerical_jobs:0,model_calls:0,browser_closed:true,server_closed:true};await writeFile(path.join(out,'RESULT.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));if(failure)process.exitCode=1;
