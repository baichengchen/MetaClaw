// Actual production TS and Python consumers. Software replay is explicitly
// labelled; this does not start a browser, model, solver or native calculation.
import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
import path from 'node:path';
import {loads} from '../../../src/utils/yaml-codec.mjs';
const require=createRequire(new URL('../../../package.json',import.meta.url));const esbuild=require('esbuild');
const [directory,python]=process.argv.slice(2);if(!python)throw Error('Usage: original_consumers.mjs FIXTURE_PACKET PYTHON_3_11');
const out=path.resolve(directory),reader=path.join(out,'original-readers.mjs');
await esbuild.build({stdin:{contents:"export {validateAmplifierReadiness,validateAmplifierModel,validateAmplifierJob,validateAmplifierResult} from './demos/metaRayBan_antenna/site/lib/rfic-amplifier.ts';",resolveDir:process.cwd(),sourcefile:'original-amplifier.ts'},bundle:true,platform:'node',format:'esm',outfile:reader,plugins:[{name:'yaml',setup(b){b.onLoad({filter:/\.yaml$/},async a=>({contents:JSON.stringify(loads(await readFile(a.path,'utf8'))),loader:'json'}));}}],logLevel:'silent'});
const original=await import(pathToFileURL(reader).href);
const fixture=JSON.parse(await readFile(path.join(out,'FIXTURE.json'),'utf8'));
const result=loads(await readFile(path.join(out,'result.yaml'),'utf8'));
original.validateAmplifierReadiness(fixture.readiness);original.validateAmplifierModel(fixture.model);original.validateAmplifierJob(fixture.job);
original.validateAmplifierResult(result,{run_id:fixture.job.run_id,input_id:fixture.job.input_id});
original.validateAmplifierModel(loads(await readFile(path.join(out,'model-snapshot.yaml'),'utf8')));
assert.deepEqual(result.project,fixture.model.project);
const source=`import sys,json\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()/'python'))\nfrom metaclaw_core import yaml_io\nfrom metaclaw_core.rfic_amplifier_contract import validate_result,validate_project\np=Path(sys.argv[1])\nr=yaml_io.read_yaml(p/'result.yaml',max_bytes=16*1024*1024)\nm=yaml_io.read_yaml(p/'model-snapshot.yaml',max_bytes=16*1024*1024)\ni=yaml_io.read_yaml(p/'input.yaml')\nvalidate_project(i,m)\nvalidate_result(r,i,r['run_id'],r['input_id'])\nassert m['project']==i\nprint(json.dumps({'passed':True,'readers':['original yaml_io','original project/result contract'],'new_native_calculations':0}))\n`;
await writeFile(path.join(out,'original_readback.py'),source);
const pythonReceipt=JSON.parse(execFileSync(python,[path.join(out,'original_readback.py'),out],{encoding:'utf8'}));
await writeFile(path.join(out,'ORIGINAL_CONSUMERS.json'),JSON.stringify({passed:true,typescript:['readiness','model','job','result','model-snapshot'],python:pythonReceipt,software_fixture:true,new_native_calculations:0},null,2));
console.log('Original TS and Python readers pass; native calculations: 0');
