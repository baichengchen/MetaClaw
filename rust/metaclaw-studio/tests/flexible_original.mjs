// Read-only differential against original production browser contracts.
import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url)),esbuild=require('esbuild');
const out=path.resolve(process.argv[2]),module=path.join(out,'original-flexible.mjs');
await esbuild.build({stdin:{contents:"export * from './demos/metaRayBan_antenna/site/lib/flexible-antenna';export * from './demos/metaRayBan_antenna/site/lib/flexible-harp-scene';export * from './demos/metaRayBan_antenna/site/lib/flexible-antenna-field-sample';export * from './demos/metaRayBan_antenna/site/lib/flexible-antenna-current';export * from './demos/metaRayBan_antenna/site/lib/flexible-antenna-surface-qualification';",resolveDir:process.cwd(),sourcefile:'original-flexible.ts'},bundle:true,platform:'node',format:'esm',outfile:module,loader:{'.yaml':'text'},logLevel:'silent'});
const original=await import(pathToFileURL(module).href),json=async file=>JSON.parse(await readFile(file,'utf8'));
assert.deepEqual(await json(path.join(out,'scene.json')),original.flexibleHarpScene(original.flexibleProject('printed'),15));
assert.deepEqual(await json('rust/metaclaw-studio/src/flexible/frame/printed-policy.json'),original.PRINTED_QUALIFICATION_POLICY);
let numbers=0,maxRelative=0;
function compare(a,b,label) {
 if(typeof b==='number'){assert(Number.isFinite(a)&&Number.isFinite(b),label);const error=Math.abs(a-b)/Math.max(1,Math.abs(b));maxRelative=Math.max(maxRelative,error);assert(error<=64*Number.EPSILON,label);numbers++;}
 else if(Array.isArray(b)){assert(Array.isArray(a)&&a.length===b.length,label);b.forEach((v,i)=>compare(a[i],v,`${label}[${i}]`));}
 else if(b&&typeof b==='object'){for(const [k,v]of Object.entries(b))if(k!=='exclusionRule')compare(a[k],v,`${label}.${k}`);}
 else assert.equal(a,b,label);
}
const records=await json(path.join(out,'RETAINED.json'));
for(const record of records){
 const frame=loads(await readFile(record.path,'utf8'),{maxBytes:128*1024*1024,maxNodes:4500000});
 const d=original.admitFlexibleFrame(frame,frame.project,frame.state_index,frame.run_id);
 for(const sample of record.samples)compare(sample,original.flexibleFieldSample(d,sample.xIndex,sample.zIndex,sample.field,sample.phase,sample.instantaneous),`${record.model}/${record.state}/field`);
 for(const [layer,c]of Object.entries(record.currents)){const s=original.flexibleCurrentSamples(d,layer),rms=original.currentMagnitudes(s),instant=original.currentMagnitudes(s,60,true);compare(c,{indices:c.indices,components:s.components,units:s.units,rms_max:Math.max(...rms),rms:c.indices.map(i=>rms[i]),instantaneous:c.indices.map(i=>instant[i])},`${record.model}/${record.state}/${layer}`);}
}
await writeFile(path.join(out,'ORIGINAL_TS.json'),JSON.stringify({passed:true,frames:records.length,numerical_values:numbers,max_normalized_difference:maxRelative,bound:64*Number.EPSILON,checks:['exact flat HARP scene and original qualification policy','original production native frame admission','exact saved field-node and physical-current display parity'],native_jobs:0,model_calls:0},null,2)+'\n');
console.log(JSON.stringify({passed:true,frames:records.length,numbers,maxRelative}));
