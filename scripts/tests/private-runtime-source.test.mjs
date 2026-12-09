import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { preparePrivateRuntimeSource } from '../prepare_private_runtime_source.mjs';

const parent=path.resolve('tmp/private-runtime-source-tests');
fs.mkdirSync(parent,{recursive:true});
function fixture(t) {
  const run=fs.mkdtempSync(path.join(parent,'case-'));
  t.after(()=>{if(path.dirname(run)!==parent)throw Error('Unexpected test cleanup');fs.rmSync(run,{recursive:true,force:true});});
  const source=path.join(run,'source');fs.mkdirSync(source);
  for(const dir of ['src','scripts','sites/metahz','shared','node_modules'])fs.mkdirSync(path.join(source,dir),{recursive:true});
  const files={
    'scripts/python-runtime-files.js':`export const PYTHON_RUNTIME_FILES=['simulation/a.py']; export const AGENT_SKILL_RUNTIME_FILES=[]; export const REPOSITORY_CONTRACT_RUNTIME_FILES=[];`,
    'python/simulation/a.py':'# retained source', 'python/simulation/whatsapp_helper_bundled.cjs':'// helper',
    'python/metaclaw_solvers/aedt_templates/native_worker.py':'# generator input',
    'python/metaclaw_hfss/runtime/com_import_probe.py':'# generator input',
    'imgs/Logo_NoText.ico':'icon','papers/references.yaml':'papers: []',
    'package.json':'{"type":"module"}','package-lock.json':'{}','tsconfig.json':'{}','LICENSE':'fixture',
    'src/app.ts':'export const fixture=1;'
  };
  for(const name of ['LICENSE-IHP-DATA','PROVENANCE.md']) {
    const member=`rust/metaclaw-circuit/src/devices/vbic/${name}`;
    files[member]=fs.readFileSync(path.resolve(member),'utf8');
  }
  for(const [name,data]of Object.entries(files)){const p=path.join(source,name);fs.mkdirSync(path.dirname(p),{recursive:true});fs.writeFileSync(p,data,'utf8');}
  return {run,source,files};
}
test('captures selected bytes and records only build dependency link',async t=>{
  const {run,source,files}=fixture(t),output=path.join(run,'captured');
  const result=await preparePrivateRuntimeSource(source,output);
  assert.equal(result.status,'captured_not_built_not_installed');
  for(const [name,data]of Object.entries(files))assert.equal(fs.readFileSync(path.join(output,name),'utf8'),data);
  assert.equal(fs.realpathSync(path.join(output,'node_modules')),fs.realpathSync(path.join(source,'node_modules')));
  await assert.rejects(preparePrivateRuntimeSource(source,output),/new retained/);
});
test('rejects a linked input before capture',async t=>{
  const {run,source}=fixture(t),linked=path.join(run,'linked');
  fs.symlinkSync(source,linked,process.platform==='win32'?'junction':'dir');
  await assert.rejects(preparePrivateRuntimeSource(linked,path.join(run,'captured')),/links/);
  assert.equal(fs.existsSync(path.join(run,'captured')),false);
});
