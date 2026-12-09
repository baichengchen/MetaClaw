// Actual original frontend consumers, using retained real Rust service replies.
import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const esbuild=require('esbuild');
const out=path.resolve(process.argv[2]);
const module=path.join(out,'original-readers.mjs');
await esbuild.build({stdin:{contents:"export {parseArrayBundle,admitArrayReadiness,admitArrayEnvelope,createArray4x4Client} from './demos/metaRayBan_antenna/site/lib/rfic-array4x4';",resolveDir:process.cwd(),sourcefile:'original-rfic.ts'},bundle:true,platform:'node',format:'esm',outfile:module,plugins:[{name:'canonical-yaml',setup(b){b.onLoad({filter:/\.yaml$/},async args=>({contents:JSON.stringify(loads(await readFile(args.path,'utf8'))),loader:'json'}));}}],logLevel:'silent'});
const original=await import(pathToFileURL(module).href);
const json=async name=>JSON.parse(await readFile(path.join(out,name),'utf8'));
const readiness=original.admitArrayReadiness(await json('readiness.json'));
assert.equal(readiness.designs.length,2);
const checks=[];
for(const [name,architecture] of [['die','monolithic_on_die'],['aip','single_die_aip']]) {
 const id=`design_${architecture}`;
 const bundle=original.parseArrayBundle(await readFile(path.join(out,`${name}-bundle.json`),'utf8'));
 assert.equal(bundle.envelope.design.revision.design_revision_id,'rev_0002');
 const envelope=original.admitArrayEnvelope(await json(`${name}-design.json`),id);
 assert.equal(envelope.design.revision.design_revision_id,'rev_0002');
 const history=original.admitArrayEnvelope(await json(`${name}-revision.json`),id,'rev_0001');
 assert.equal(history.design.revision.design_revision_id,'rev_0001');
 const reply=await json(`${name}-reply.json`),request=await json(`${name}-request.json`);
 const client=original.createArray4x4Client(async(url,init)=>{
  assert.equal(url,`/api/rfic/array4x4/designs/${id}/transactions`);
  // requestRfic uses canonical YAML on this original route.
  assert.deepEqual(loads(init.body),request);
  return new Response(JSON.stringify(reply),{status:200,headers:{'content-type':'application/json'}});
 });
 const outcome=await client.transact(id,request);assert.equal(outcome.status,'committed');
 checks.push(`${architecture}: original bundle, current/historical design and transaction consumer accepts complete Rust geometry/revision`);
}
await writeFile(path.join(out,'ORIGINAL_TS.json'),JSON.stringify({passed:true,checks,live_http_requests:0,native_jobs:0},null,2)+'\n');
console.log(JSON.stringify({passed:true,checks:checks.length}));
