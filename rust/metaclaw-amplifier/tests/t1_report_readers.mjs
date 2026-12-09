// Original public T1 report reader on Rust projections. No browser or execution.
import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const out=path.resolve(process.argv[2]), bundle=path.join(out,'original-t1-readers.mjs');
await require('esbuild').build({stdin:{contents:"export {validateCircuitT1ArmReport,validateCircuitT1Trial} from './demos/metaRayBan_antenna/site/lib/rfic-circuit-t1.ts';",resolveDir:process.cwd(),sourcefile:'original-t1.ts'},bundle:true,platform:'node',format:'esm',outfile:bundle,plugins:[{name:'yaml',setup(b){b.onLoad({filter:/\.yaml$/},async a=>({contents:JSON.stringify(loads(await readFile(a.path,'utf8'))),loader:'json'}));}}],logLevel:'silent'});
const reader=await import(pathToFileURL(bundle).href);
const replies=JSON.parse(await readFile(path.join(out,'RUST.json'),'utf8'));
let arms=0,trials=0;
for(const {ok} of replies){
  if(ok.schema==='metahz.rfic-circuit-t1-arm-report/1'){reader.validateCircuitT1ArmReport(ok);arms++;}
  else if('charged_index' in ok){reader.validateCircuitT1Trial(ok);trials++;}
}
assert.equal(arms,16);assert.equal(trials,76);
await writeFile(path.join(out,'ORIGINAL_TS.json'),JSON.stringify({passed:true,arm_reports:arms,trial_views:trials,real_native_calls:0,model_calls:0},null,2));
console.log(`Original TS reader accepted ${arms} arm reports and ${trials} trial views.`);
