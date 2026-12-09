import assert from 'node:assert/strict';
import {readFile,writeFile,access} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const out=path.resolve(process.argv[2]),bundle=path.join(out,'original-t1-application-readers.mjs');
await require('esbuild').build({stdin:{contents:"export {parseCircuitT1Work,validateCircuitT1Readiness,validateCircuitT1Pair,validateCircuitT1Job,validateCircuitT1Record,validateCircuitT1ComparisonRecord} from './demos/metaRayBan_antenna/site/lib/rfic-circuit-t1.ts';",resolveDir:process.cwd(),sourcefile:'original-t1-app.ts'},bundle:true,platform:'node',format:'esm',outfile:bundle,plugins:[{name:'yaml',setup(b){b.onLoad({filter:/\.yaml$/},async a=>({contents:JSON.stringify(loads(await readFile(a.path,'utf8'))),loader:'json'}));}}],logLevel:'silent'});
const r=await import(pathToFileURL(bundle).href);const values=JSON.parse(await readFile(path.join(out,'PUBLIC.json'),'utf8'));
const counts={};for(const v of values){
 const key=v.schema;counts[key]=(counts[key]??0)+1;
 if(key==='metahz.rfic-circuit-t1-runtime-readiness/1')r.validateCircuitT1Readiness(v);
 else if(key==='metahz.rfic-circuit-t1-pair/1')r.validateCircuitT1Pair(v);
 else if(key==='metahz.rfic-circuit-t1-job/1')r.validateCircuitT1Job(v);
 else if(key==='metahz.rfic-circuit-t1-job-record/1')r.validateCircuitT1Record(v,{run_id:v.job.run_id,pair_id:v.job.pair_id,operation:v.job.operation,arm:v.job.arm});
 else if(key==='metahz.rfic-circuit-t1-comparison-record/1')r.validateCircuitT1ComparisonRecord(v,v.pair_id);
 else assert.fail('Unexpected original public schema '+key);
}
assert.ok(counts['metahz.rfic-circuit-t1-job-record/1']>=3);
const workspaces=[];
for(const name of ['workspace.yaml','recovery-workspace.yaml']) {
 const file=path.join(out,name);if(!await access(file).then(()=>true,()=>false))continue;
 const raw=await readFile(file,'utf8');assert.deepEqual(r.parseCircuitT1Work(raw),loads(raw));workspaces.push(name);
}
await writeFile(path.join(out,'ORIGINAL_TS.json'),JSON.stringify({passed:true,counts,workspaces,real_native_calls:0,real_model_calls:0},null,2));console.log('Original T1 production reader accepted Rust application documents.');
