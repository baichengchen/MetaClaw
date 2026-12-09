/** Local runtime bridge to the exact browser/HARP method implementation. */
import fs from 'node:fs';
import {invokeMethod,physicalSeed} from './rf-methods.mjs';

function canonical(value) {
  if(value===null||typeof value!=='object')return JSON.stringify(value);
  if(Array.isArray(value))return '['+value.map(canonical).join(',')+']';
  return '{'+Object.keys(value).sort().map(k=>JSON.stringify(k)+':'+canonical(value[k])).join(',')+'}';
}
export function validateSeed(seed) {
  if(!seed||seed.schema!=='metahz.learning-physical-seed/1')throw new Error('Unsupported physical seed');
  const expected=physicalSeed(invokeMethod(seed.invocation));
  if(canonical(seed)!==canonical(expected))throw new Error('Physical seed differs from its authoritative method invocation');
  return expected;
}
const [command,input,output,...rest]=process.argv.slice(2);
if(rest.length||!input||!output||!['validate-seed','calculate','physical-seed'].includes(command)) {
  throw new Error('Usage: node cli.mjs validate-seed|calculate|physical-seed INPUT.json OUTPUT.json');
}
if(fs.statSync(input).size>1024*1024)throw new Error('Method request exceeds 1 MiB');
const request=JSON.parse(fs.readFileSync(input,'utf8'));
const result=command==='validate-seed'?validateSeed(request):command==='calculate'?invokeMethod(request):physicalSeed(invokeMethod(request));
fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n',{flag:'wx'});
