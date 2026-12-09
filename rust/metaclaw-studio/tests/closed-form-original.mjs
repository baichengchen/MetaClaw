// Original closed-form reader/contract oracle for Rust parity. Read-only: no model,
// solver, evaluator or network use. From the repository root:
//   node rust/metaclaw-studio/tests/closed-form-original.mjs NEW_OUTPUT_DIR
//   METACLAW_CLOSED_FORM_ORACLE=NEW_OUTPUT_DIR/ORACLE.json cargo test -p metaclaw-studio --test closed_form -- --ignored
// Requires root esbuild and the site's katex install (read by the original projection).
import assert from 'node:assert/strict';
import {mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const require=createRequire(new URL('../../../package.json',import.meta.url));
const esbuild=require('esbuild');
const [outArg]=process.argv.slice(2);
if(!outArg)throw Error('closed-form-original.mjs NEW_OUTPUT_DIR');
const out=path.resolve(outArg),root=fileURLToPath(new URL('../../../',import.meta.url));
await mkdir(out,{recursive:false});
const source='demos/metaRayBan_antenna/site/lib/closed-form';
const {loads}=await import(pathToFileURL(path.join(root,'src/utils/yaml-codec.mjs')).href);
// Same projection as the site's yamlDataPlugin: owned YAML compiled to plain data.
const yaml={name:'closed-form-yaml',setup(build){build.onLoad({filter:/\.ya?ml$/},async args=>({contents:`export default ${JSON.stringify(loads(await readFile(args.path,'utf8')))};`,loader:'js'}));}};
const modulePath=path.join(out,'original-closed-form.mjs');
await esbuild.build({stdin:{contents:[
  `export {catalog,filterCatalog,crossIndex} from './${source}/catalog.ts';`,
  `export {FAMILIES,CLASSES} from './${source}/types.ts';`,
  `export {API_BASE,ACTIONS,createSkill,validateCatalog} from './${source}/contracts.mjs';`,
  `export {ENTRY_SCHEMA,SKILL_SCHEMA} from './${source}/schemas.mjs';`,
  `export {COORDINATES,coordinateMatrix} from './${source}/coordinates.mjs';`,
].join('\n'),resolveDir:root,sourcefile:'original-closed-form.ts'},bundle:true,platform:'node',format:'esm',outfile:modulePath,plugins:[yaml],logLevel:'silent'});
const original=await import(pathToFileURL(modulePath).href);
const {prepareClosedForm,readClosedFormCatalog}=await import(pathToFileURL(path.join(root,'sites/metahz/prepare-closed-form.mjs')).href);
const catalog=original.catalog,fileEntries=readClosedFormCatalog(),familyKeys=Object.keys(original.FAMILIES);
const attempt=run=>{try{return {result:run()};}catch(error){return {error:{name:error.name,message:error.message}};}};

const domains=[...new Set(catalog.flatMap(e=>e.applications.map(a=>a.domain)))].sort();
const filterCases=[{},{query:'bessel'},{query:'  Maxwell   CURL  '},{query:'σ'},{query:'"name":"'},{query:'zz-no-such-solution'},
  {family:'RD'},{family:'XX'},{exactness:'E1'},{exactness:'A',family:'SC'},{application:domains[0]},
  {application:domains[domains.length-1],query:'limit'},{query:'fresnel',exactness:'E0'},{query:'\\frac'},
  {query:'mie scattering',family:'SC'},{application:'not a domain'},{query:'İ'},{query:' green　function'}];
const filters=filterCases.map(f=>({filters:f,ids:original.filterCatalog(catalog,f.query??'',f.family??'',f.exactness??'',f.application??'').map(e=>e.id)}));
const crossIndices={
  method:original.crossIndex(catalog,e=>e.facets.method),
  application:original.crossIndex(catalog,e=>e.applications.map(a=>a.domain)),
  specialFunction:original.crossIndex(catalog,e=>e.facets.specialFunctions),
  geometry:original.crossIndex(catalog,e=>[e.geometry]),
  coordinates:original.coordinateMatrix(catalog,familyKeys),
};
const skills={};
for(const entry of catalog)for(const action of original.ACTIONS)skills[`${entry.id}.${action}`]=original.createSkill(entry,action);

// Failure semantics on small, internally consistent inputs.
const base=fileEntries.slice(0,2).map(e=>({...structuredClone(e),related:[]}));
const mutate=fn=>{const entries=structuredClone(base);fn(entries);return entries;};
const url=value=>mutate(e=>{e[0].references[0].url=value;});
const catalogCases=[['valid',mutate(()=>{})],['empty',[]],['not-array',{}],['duplicate',mutate(e=>e.push(structuredClone(e[0])))],
  ['broken-related',mutate(e=>{e[0].related=['QS-999'];})],['family-id-mismatch',mutate(e=>{e[0].family=e[0].family==='QS'?'ST':'QS';})],
  ['missing-name',mutate(e=>{delete e[0].name;})],['extra-property',mutate(e=>{e[0].extra='x';})],['blank-history',mutate(e=>{e[0].history='   ';})],
  ['nbsp-name',mutate(e=>{e[0].name=' ';})],['bom-name',mutate(e=>{e[0].name='﻿';})],['nel-name',mutate(e=>{e[0].name='\u0085';})],
  ['empty-validity',mutate(e=>{e[0].validity=[];})],['bad-class',mutate(e=>{e[0].class='E9';})],
  ['http-reference',url('http://example.com/a')],['space-reference',url('https://exa mple.com')],['unterminated-ipv6',url('https://[::1/x')],
  ['bad-port',url('https://example.com:99999/x')],['bad-ipv4',url('https://1.2.3.256/x')],['forbidden-host',url('https://exa<mple.com/')],
  ['empty-host',url('https://:443/x')],['userinfo-host',url('https://user:@example.com/x')],
  ['duplicate-seed',mutate(e=>{e[0].seedCoverage=['a','a'];})],['bad-extension-class',mutate(e=>{e[0].extensions[0].changesClassTo='X';})],
  ['missing-units',mutate(e=>{delete e[0].results[0].units;})],['bad-confidence',mutate(e=>{e[0].confidence='certain';})],
  ['number-name',mutate(e=>{e[0].name=5;})],['null-id',mutate(e=>{e[0].id=null;})],['null-entry',mutate(e=>{e[0]=null;})],
  ['missing-facet',mutate(e=>{delete e[0].facets.outputs;})],['duplicate-related',mutate(e=>{e[0].related=[e[1].id,e[1].id];})],
  ['bad-related-id',mutate(e=>{e[0].related=['st-1'];})],['benchmark-extra',mutate(e=>{e[0].benchmark.extra='x';})]];
const catalogFailures=catalogCases.map(([name,entries])=>({name,entries,...attempt(()=>original.validateCatalog(entries))}));
const good=structuredClone(catalog[0]),omit=(o,k)=>{const c=structuredClone(o);delete c[k];return c;};
const skillCases=[['unknown-action',good,'run'],['capitalized-action',good,'Describe'],['numeric-problem',{...good,problem:5},'describe'],
  ['string-validity',{...good,validity:'ab'},'describe'],['missing-proof',omit(good,'proof'),'describe'],
  ['string-pitfalls',{...good,benchmark:{...good.benchmark,pitfalls:'p'}},'verify'],['missing-references',omit(good,'references'),'derive'],
  ['array-name',{...good,name:['a','b']},'extend'],['null-entry',null,'describe'],['foreign-id',{...good,id:'XX-001'},'describe'],
  ['empty-results',{...good,results:[]},'verify'],['null-extension-class',{...good,extensions:[{title:'t',steps:['s'],changesClassTo:null}]},'extend'],
  ['extra-entry-field',{...good,extra:'kept out of skills'},'derive'],['numeric-pitfall',{...good,benchmark:{...good.benchmark,pitfalls:[1.5e-7,null,true,1e21]}},'verify']];
const skillFailures=skillCases.map(([name,entry,action])=>({name,entry,action,...attempt(()=>original.createSkill(entry,action))}));

// The original public projection, regenerated into a temporary project and read back.
const project=await mkdtemp(path.join(os.tmpdir(),'closed-form-projection-'));
let projection;
try{
  prepareClosedForm(project);
  const api=path.join(project,'public/api/closed-form/v1'),read=async name=>loads(await readFile(path.join(api,name),'utf8'));
  projection={catalog:await read('catalog.yaml'),skills:await read('skills.yaml'),audit:await read('audit.yaml'),openapi:await read('openapi.yaml'),evaluators:await read('evaluators.yaml'),entries:{}};
  for(const entry of fileEntries){
    projection.entries[entry.id]=await read(`entries/${entry.id}.yaml`);
    for(const action of original.ACTIONS)assert.deepEqual(await read(`skills/${entry.id}.${action}.yaml`),skills[`${entry.id}.${action}`]);
  }
}finally{await rm(project,{recursive:true,force:true});}

const oracle={schema:'metaclaw.closed-form-original-oracle/1',
  contracts:{apiBase:original.API_BASE,actions:original.ACTIONS,families:original.FAMILIES,classes:original.CLASSES,
    coordinates:original.COORDINATES.map(([name,pattern])=>[name,pattern.source,pattern.flags]),entrySchema:original.ENTRY_SCHEMA,skillSchema:original.SKILL_SCHEMA},
  readerIds:catalog.map(e=>e.id),reader:catalog,validation:original.validateCatalog(fileEntries),applicationDomains:domains,
  review:catalog.filter(e=>e.verificationNotes.some(n=>n.includes('[VERIFY]'))).map(e=>e.id),
  filters,crossIndices,skills,catalogFailures,skillFailures,projection};
await writeFile(path.join(out,'ORACLE.json'),JSON.stringify(oracle)+'\n');
console.log(JSON.stringify({passed:true,entries:catalog.length,skills:Object.keys(skills).length,filters:filters.length,catalogFailures:catalogFailures.length,skillFailures:skillFailures.length,oracle:path.join(out,'ORACLE.json'),native_launches:0}));
