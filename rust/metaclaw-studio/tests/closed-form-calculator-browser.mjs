// New seven evaluator forms only; does not replay the 168-entry reader or arithmetic oracle.
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFile,writeFile,mkdir,rm} from 'node:fs/promises';
import {createRequire} from 'node:module';
import path from 'node:path';
const require=createRequire(new URL('../../../package.json',import.meta.url)),puppeteer=require('puppeteer');
const [buildArg,outArg]=process.argv.slice(2);if(!outArg)throw Error('BUILD NEW_OUTPUT required');
const build=path.resolve(buildArg),out=path.resolve(outArg),profile=path.join(out,'profile');await mkdir(out,{recursive:false});
const calls=[],errors=[],checks=[];let browser,failure=null;
const server=createServer(async(req,res)=>{try{const url=new URL(req.url,'http://127.0.0.1');if(url.pathname.startsWith('/api/')){calls.push({method:req.method,path:url.pathname});res.writeHead(503);res.end('error: No runtime');return;}const file=path.resolve(build,url.pathname==='/learning-studio/closed-form'?'index.html':decodeURIComponent(url.pathname.slice(1)));assert.ok(file.startsWith(build+path.sep));const data=await readFile(file);res.setHeader('Content-Type',file.endsWith('.wasm')?'application/wasm':/\.m?js$/.test(file)?'text/javascript':file.endsWith('.css')?'text/css':'text/html');res.end(data);}catch{res.writeHead(404);res.end();}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const origin=`http://127.0.0.1:${server.address().port}`;
try{
 browser=await puppeteer.launch({headless:true,userDataDir:profile,defaultViewport:{width:1536,height:1050}});const page=await browser.newPage();page.setDefaultTimeout(20000);page.on('pageerror',e=>errors.push(String(e)));
 await page.goto(origin+'/learning-studio/closed-form',{waitUntil:'networkidle0'});await page.waitForSelector('#cf-numeric-formula');
 const ids=await page.$$eval('#cf-numeric-formula option',es=>es.map(e=>e.value).filter(Boolean));assert.equal(ids.length,7);
 const results=[];
 for(const id of ids){await page.select('#cf-numeric-formula',id);await page.click('[data-action="closed-calculate"]');await page.waitForSelector('[data-cf-numeric-output] pre');const actual=JSON.parse(await page.$eval('[data-cf-numeric-output] pre',e=>e.textContent));await page.click('[data-action="closed-export-calculation"]');await page.waitForSelector('#lens-download');const exported=await page.$eval('#lens-download',async e=>({filename:e.download,text:await(await fetch(e.href)).text()}));assert.deepEqual(JSON.parse(exported.text),actual);results.push({id,actual,filename:exported.filename});}
 checks.push('All seven actual formula controls compute and export the exact displayed result');
 await page.select('#cf-numeric-formula','coax_tem');await page.click('[data-action="closed-calculate"]');await page.$eval('[data-cf-numeric="inner_radius_m"]',e=>{e.value='invalid';e.dispatchEvent(new Event('input',{bubbles:true}));});assert.equal(await page.$('[data-cf-numeric-output] pre'),null);await page.click('[data-action="closed-calculate"]');await page.waitForSelector('[data-cf-numeric-output] [role="alert"]');await page.select('#cf-numeric-formula','fresnel_normal');await page.select('#cf-numeric-formula','coax_tem');assert.equal(await page.$eval('[data-cf-numeric="inner_radius_m"]',e=>e.value),'invalid');checks.push('Formula edits clear displayed result, reject invalid SI input, and retain independent session drafts');
 await writeFile(path.join(out,'RESULTS.json'),JSON.stringify(results,null,2));await page.screenshot({path:path.join(out,'calculator.png')});assert.deepEqual(calls,[]);assert.deepEqual(errors,[]);
}catch(e){failure=String(e.stack??e);}finally{if(browser)await browser.close();await new Promise(r=>server.close(r));}
if(!failure){assert.equal(path.dirname(profile),out);await rm(profile,{recursive:true,force:true});}
const result={passed:!failure,failure,build,checks,calls,errors,numerical_jobs:0,model_calls:0,browser_closed:true,server_closed:true};await writeFile(path.join(out,'RESULT.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));if(failure)process.exitCode=1;
