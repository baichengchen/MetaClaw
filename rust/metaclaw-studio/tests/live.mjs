// Real desktop WASM -> Rust HTTP runtime. No mocked solver responses.
import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const puppeteer=require('puppeteer');
const [origin,outArg,mode='admission']=process.argv.slice(2);
if(!/^http:\/\/127\.0\.0\.1:\d+$/.test(origin)||!outArg)throw Error('live.mjs LOOPBACK NEW_EVIDENCE [solve|admission]');
const out=path.resolve(outArg);await mkdir(out,{recursive:false});
let browser;const checks=[],errors=[],calls=[];let failure=null;
try{
  browser=await puppeteer.launch({headless:true,userDataDir:path.join(out,'browser-profile'),defaultViewport:{width:1440,height:1040}});
  const page=await browser.newPage();page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(r.url().includes('/api/'))calls.push({method:r.method(),path:new URL(r.url()).pathname});});
  await page.goto(origin,{waitUntil:'networkidle0'});await page.waitForSelector('[data-rust-mounted="true"]');
  assert.equal(calls.length,0);
  const click=a=>page.click(`[data-action="${a}"]`);
  const settle=()=>page.waitForFunction(()=>!document.querySelector('[role="status"]').textContent.includes('awaiting the paired runtime'));
  const notice=()=>page.$eval('[role="status"]',e=>e.textContent);
  await click('connect');await settle();assert.match(await notice(),/catalog read/);
  await page.select('#profile-scene','0:D0');await click('load-profile');
  await click('readiness');await settle();assert.equal(await page.$eval('[data-action="evaluate"]',e=>e.disabled),false);
  checks.push('Explicit same-origin pairing; real Rust catalog, exact D0 profile and native readiness');
  await page.screenshot({path:path.join(out,'desktop-D0-ready.png'),fullPage:true});
  if(mode==='solve'){
    const t=performance.now();await click('evaluate');await settle();
    const deadline=Date.now()+180000;
    while(Date.now()<deadline){
      await click('refresh');await settle();
      const status=await page.$eval('.results',e=>e.textContent);
      if(status.includes('succeeded'))break;
      if(/interrupted|failed|cancelled/.test(status))throw Error(status);
      await new Promise(r=>setTimeout(r,300));
    }
    assert.match(await page.$eval('.results',e=>e.textContent),/succeeded/);
    checks.push({check:'Real native result through browser',observed_browser_s:(performance.now()-t)/1000});
    await click('fields');await settle();
    assert.equal(await page.$$eval('svg[aria-label="Recorded E samples"] circle',a=>a.length),1681);
    assert.equal(await page.$$eval('svg[aria-label="Recorded H samples"] circle',a=>a.length),1681);
    checks.push('Owned E/H field samples rendered from native artifact; no additional solve');
    await page.screenshot({path:path.join(out,'desktop-D0-result.png'),fullPage:true});
    const before=calls.filter(c=>c.path.endsWith('/evaluations')).length;
    await click('save');await page.reload({waitUntil:'networkidle0'});await click('results');
    assert.match(await page.$eval('.results',e=>e.textContent),/succeeded/);
    assert.equal(calls.filter(c=>c.path.endsWith('/evaluations')).length,before);
    checks.push('Saved result restored after reload without another solve');
  }
  assert.deepEqual(errors,[]);
}catch(e){failure=String(e.stack??e);}
finally{if(browser)await browser.close();await writeFile(path.join(out,'RESULT.json'),JSON.stringify({ok:!failure,mode,origin,checks,errors,calls,failure},null,2));}
if(failure)throw Error(failure);
console.log(JSON.stringify({ok:true,out,checks}));
