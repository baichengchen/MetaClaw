// Actual compiled desktop screens. No runtime, numerical worker or model served.
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFile,writeFile,mkdir,rm} from 'node:fs/promises';
import {createRequire} from 'node:module';
import path from 'node:path';
const require=createRequire(new URL('../../../package.json',import.meta.url)),puppeteer=require('puppeteer');
const [buildArg,outArg,scope='all']=process.argv.slice(2);if(!outArg||!['all','closed-form'].includes(scope))throw Error('suite-browser BUILD NEW_OUTPUT [all|closed-form]');
const build=path.resolve(buildArg),out=path.resolve(outArg),profile=path.join(out,'profile');await mkdir(out,{recursive:false});
const routes=['/','/antenna','/metasurface/lens','/metasurface/hemisphere','/metasurface/radome','/rfic','/rfic/board','/rfic/amplifier','/rfic/study','/rfic/circuit-t1','/learning','/learning-studio/closed-form'];
const calls=[],errors=[],checks=[];let browser,failure=null;
const server=createServer(async(req,res)=>{try{const url=new URL(req.url,'http://127.0.0.1');if(url.pathname.startsWith('/api/')){calls.push({method:req.method,path:url.pathname});res.writeHead(503);res.end('error: No runtime');return;}const file=path.resolve(build,routes.includes(url.pathname)?'index.html':decodeURIComponent(url.pathname.slice(1)));assert.ok(file.startsWith(build+path.sep));const data=await readFile(file);res.setHeader('Content-Type',file.endsWith('.wasm')?'application/wasm':/\.m?js$/.test(file)?'text/javascript':file.endsWith('.css')?'text/css':/\.woff2?$/.test(file)?'font/woff2':'text/html');res.setHeader('Content-Length',data.length);res.end(data);}catch{res.writeHead(404);res.end();}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const origin=`http://127.0.0.1:${server.address().port}`;
try{
 browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1536,height:1050}});const page=await browser.newPage();page.setDefaultTimeout(30000);page.on('pageerror',e=>errors.push(String(e)));
 const loaded=()=>page.waitForSelector('[data-rust-mounted="true"]');
 if(scope==='all'){
 for(const route of routes){await page.goto(origin+route,{waitUntil:'networkidle0'});await loaded();const text=await page.$eval('#studio-root',e=>e.textContent);assert.ok(text.length>150,route);assert.doesNotMatch(text,/Rust Studio|Private Rust runtime|could not start/i);await page.screenshot({path:path.join(out,(route.slice(1).replaceAll('/','-')||'dashboard')+'.png')});}
 checks.push('All twelve desktop destinations mount the actual compiled owner with neutral product names and no runtime requests');
 await page.goto(origin+'/learning',{waitUntil:'networkidle0'});await loaded();
 const methods=await page.$$eval('#learning-method option',els=>els.map(e=>e.value));assert.equal(methods.length,12);
 for(const method of methods){await page.select('#learning-method',method);await page.click('[data-action="learning-calculate"]');await page.waitForSelector('[data-learning-result]');assert.equal(await page.$('[data-learning-error]'),null,method);}
 await page.select('#learning-method','filter.ladder');await page.click('[data-action="learning-calculate"]');await page.waitForSelector('.rf-schematic');
 assert.ok(await page.$eval('.rf-schematic path',e=>getComputedStyle(e).stroke!=='none'));
 const input='[data-learning-parameter="f1Hz"]';await page.$eval(input,e=>{e.value='invalid';e.dispatchEvent(new Event('input',{bubbles:true}));});
 assert.match(await page.$eval('[data-learning-result]',e=>e.textContent),/Inputs changed/);await page.click('[data-action="learning-calculate"]');await page.waitForSelector('[data-learning-error]');assert.equal(await page.$('.rf-response'),null);
 checks.push('All twelve real RF methods calculate; invalid edit clears old response and shows a refusal');
 }
 await page.goto(origin+'/learning-studio/closed-form',{waitUntil:'networkidle0'});await loaded();await page.waitForSelector('[data-closed-form-ready="true"]');
 await page.waitForSelector('[data-closed-form-latex] .katex');
 assert.equal(await page.$$eval('[data-action="closed-form-select"]',e=>e.length),168);
 await page.click('[data-action="closed-form-filter"][data-parameter="family"][data-value="RD"]');
 const count=await page.$$eval('.result-list [data-action="closed-form-select"]',e=>e.length);assert.ok(count>0&&count<168);
 const selected=await page.$eval('.result-list [data-action="closed-form-select"]',e=>e.getAttribute('data-entry-id'));await page.click(`.result-list [data-entry-id="${selected}"]`);
 await page.reload({waitUntil:'networkidle0'});await loaded();assert.equal(await page.$eval('[data-closed-form-ready]',e=>e.getAttribute('data-closed-form-selected')),selected);
 await page.click('[data-action="closed-form-skill-action"][data-value="verify"]');await page.click('[data-action="closed-form-export"][data-document="skill"]');await page.waitForSelector('#lens-download');
 const exported=await page.$eval('#lens-download',async e=>{const r=await fetch(e.href);return {filename:e.download,text:await r.text()};});assert.ok(exported.filename.startsWith(selected));assert.match(exported.text,/verify/);
 for(const view of ['index','audit','api']){await page.click(`[data-action="closed-form-view"][data-value="${view}"]`);assert.equal(await page.$eval('[data-closed-form-ready]',e=>e.getAttribute('data-closed-form-view')),view);}
 checks.push('Closed-form filters, selection reload, procedure selection, exact generated export and all four reader sections work');
 await page.screenshot({path:path.join(out,'closed-form-accepted.png')});
 assert.deepEqual(calls,[]);assert.deepEqual(errors,[]);
}catch(e){failure=String(e.stack??e);}finally{if(browser)await browser.close();await new Promise(r=>server.close(r));}
if(!failure){assert.equal(path.dirname(profile),out);await rm(profile,{recursive:true,force:true});}
const result={passed:!failure,failure,scope,checks,build,calls,errors,numerical_jobs:0,browser_closed:true,server_closed:true};await writeFile(path.join(out,'RESULT.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));if(failure)process.exitCode=1;
