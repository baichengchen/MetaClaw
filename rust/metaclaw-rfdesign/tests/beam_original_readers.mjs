// Original frontend admission/export against retained analytical UI records.
import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const esbuild=require('esbuild'),out=path.resolve(process.argv[2]),module=path.join(out,'original-beam-reader.mjs');
await esbuild.build({stdin:{contents:"export {admitArrayDesign,admitArrayResult,codebookDocument,patternCutCsv} from './demos/metaRayBan_antenna/site/lib/rfic-array4x4';",resolveDir:process.cwd(),sourcefile:'original-beam.ts'},bundle:true,platform:'node',format:'esm',outfile:module,plugins:[{name:'canonical-yaml',setup(b){b.onLoad({filter:/\.yaml$/},async args=>({contents:JSON.stringify(loads(await readFile(args.path,'utf8'))),loader:'json'}));}}],logLevel:'silent'});
const original=await import(pathToFileURL(module).href),json=async name=>JSON.parse(await readFile(path.join(out,name),'utf8'));
const design=original.admitArrayDesign(await json('project.json'),await json('physical.json'));
const result=original.admitArrayResult(await json('result.json'));
assert.deepEqual(await json('codebook.json'),original.codebookDocument(design,[result]));
const actual=(await readFile(path.join(out,'cut.csv'),'utf8')).trim().split(/\r?\n/),expected=original.patternCutCsv(design,result,result.beam.cuts[0].id).trim().split(/\r?\n/);
assert.equal(actual.length,expected.length);
for(let i=0;i<actual.length;i++) {if(i<5) assert.equal(actual[i],expected[i]);else assert.deepEqual(actual[i].split(',').map(Number),expected[i].split(',').map(Number));}
await writeFile(path.join(out,'ORIGINAL_TS.json'),JSON.stringify({passed:true,checks:['original design/result admission','exact evaluated-word codebook','exact CSV metadata and numerical values'],qualification:'analytical isotropic array factor only',native_jobs:0,live_http_requests:0},null,2)+'\n');
console.log('Original analytical beam readers and exports passed.');
