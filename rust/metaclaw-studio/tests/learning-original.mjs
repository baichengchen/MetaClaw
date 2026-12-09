// Original RF learning oracle for Rust differential comparison.
// Prints {cases:[{method,input,result}],refusals:[{method,input,error}],invocations:[{request,result}]}
// directly from shared/rf-learning/rf-methods.mjs invokeMethod. Bounded fixed case list; no writes.
// Usage: node rust/metaclaw-studio/tests/learning-original.mjs > learning-oracle.json
import {METHOD_REGISTRY,invokeMethod} from '../../../shared/rf-learning/rf-methods.mjs';

const twoPortGeneral={s11Re:0.3,s11Im:-0.4,s21Re:1.5,s21Im:0.7,s12Re:0.05,s12Im:0.02,s22Re:-0.2,s22Im:0.1,
  gammaSourceRe:0.2,gammaSourceIm:0.1,gammaLoadRe:-0.1,gammaLoadIm:0.3};
export const CASES=[
  ['filter.ladder',{}],['filter.ladder',{family:'chebyshev1',order:4}],['filter.ladder',{type:'hp',order:3}],
  ['filter.ladder',{type:'bp'}],['filter.ladder',{type:'bs'}],['filter.ladder',{type:'bp',q:50}],
  ['filter.ladder',{family:'chebyshev1',type:'bs',order:3,rippleDb:1}],['filter.ladder',{order:9,rOhm:75,f1Hz:2.4e9}],
  ['filter.lowpass-mask',{}],['filter.lowpass-mask',{family:'chebyshev1'}],['filter.lowpass-mask',{q:30}],
  ['matching.l-network',{}],['matching.l-network',{sourceR:200,loadR:50,kind:'highpass'}],['matching.l-network',{loadR:50}],
  ['line.lossless',{}],['line.lossless',{lengthM:0}],['line.lossless',{loadIm:-35,epsilonEff:2.2}],
  ['resonator.lc',{}],['resonator.lc',{inductanceH:2.2e-9,capacitanceF:0.5e-12}],
  ['attenuator.matched-resistive',{}],['attenuator.matched-resistive',{topology:'pi',attenuationDb:3}],
  ['attenuator.matched-resistive',{attenuationDb:0}],['attenuator.matched-resistive',{attenuationDb:120}],
  ['active.two-port-sample',{}],['active.two-port-sample',{s11Re:0.9,s22Re:0.9,s12Re:0.5}],
  ['active.two-port-sample',{s12Re:0}],['active.two-port-sample',twoPortGeneral],
  ['phase.two-state-sample',{}],['phase.two-state-sample',{h0Re:0}],['phase.two-state-sample',{h0Re:0.3,h0Im:0.4,h1Re:-0.2,h1Im:-0.5}],
  ['matching.pi-t-reactive',{}],['matching.pi-t-reactive',{topology:'t',virtualRatio:3}],['matching.pi-t-reactive',{sourceR:200,loadR:50}],
  ['matching.single-shunt-stub',{}],['matching.single-shunt-stub',{termination:'open'}],
  ['matching.single-shunt-stub',{loadReOhm:50,loadImOhm:0}],['matching.single-shunt-stub',{loadReOhm:0}],
  ['matching.single-shunt-stub',{loadReOhm:20,loadImOhm:-60}],
  ['active.power-accounting',{}],['active.power-accounting',{poutW:0.05}],['active.power-accounting',{pinW:0}],['active.power-accounting',{poutW:0}],
  ['divider.equal-wilkinson',{}],['divider.equal-wilkinson',{fHz:90e9}],['divider.equal-wilkinson',{fHz:120e9}],['divider.equal-wilkinson',{fHz:240e9}],
];
export const REFUSALS=[
  ['filter.ladder',{order:10}],['filter.ladder',{order:2.5}],['filter.ladder',{family:'chebyshev1',rippleDb:7}],
  ['filter.ladder',{q:0.5}],['filter.ladder',{type:'bp',f2Hz:1e9}],['filter.ladder',{rOhm:'abc'}],['filter.ladder',{rOhm:null}],
  ['filter.ladder',{bogus:1}],['filter.ladder',{type:'notch'}],['filter.ladder',{rOhm:-50}],['filter.ladder',{rOhm:1e308}],
  ['filter.lowpass-mask',{fsHz:0.62e9}],['filter.lowpass-mask',{fsHz:0.5e9}],['matching.l-network',{loadR:0}],
  ['matching.pi-t-reactive',{virtualRatio:1}],['attenuator.matched-resistive',{attenuationDb:121}],
  ['attenuator.matched-resistive',{attenuationDb:-1}],['active.two-port-sample',{gammaSourceRe:1}],
  ['phase.two-state-sample',{referencePlanes:'different_or_unknown'}],['active.power-accounting',{pinW:-0.001}],
  ['active.power-accounting',{pdcW:0}],['active.power-accounting',{powerConvention:'unresolved'}],
  ['active.power-accounting',{energyBoundary:'unresolved'}],['matching.single-shunt-stub',{loadReOhm:-1}],
  ['line.lossless',{lengthM:-0.001}],['line.lossless',{loadRe:0}],['resonator.lc',{inductanceH:0}],
  ['divider.equal-wilkinson',{fHz:300e9}],['divider.equal-wilkinson',{referencePlanes:'unresolved'}],
];
const version=id=>METHOD_REGISTRY.find(m=>m.id===id).version;
const request=(method,inputs,component_values)=>({method_id:method,method_version:version(method),inputs,...(component_values?{component_values}:{})});
const cases=CASES.map(([method,input])=>({method,input,result:invokeMethod(request(method,input))}));
const refusals=REFUSALS.map(([method,input])=>{
  try{invokeMethod(request(method,input));}catch(error){return {method,input,error:error.message};}
  throw new Error('Original evaluator accepted refusal case '+method+' '+JSON.stringify(input));
});
const invocations=[
  request('filter.ladder',{},{L1:17e-9}),request('matching.l-network',{},{C1:2e-12}),
  request('attenuator.matched-resistive',{},{R2:40}),request('filter.ladder',{type:'bp',q:40},{C2:1e-12}),
].map(r=>({request:r,result:invokeMethod(r)}));
process.stdout.write(JSON.stringify({schema:'metaclaw.learning-original-oracle/1',cases,refusals,invocations})+'\n');
