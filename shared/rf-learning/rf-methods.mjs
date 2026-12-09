/** Authoritative executable method registry, shared by Studio and Node/HARP.
 * Sources are supplied v6 references; numerical outputs are analytical only.
 */
import * as RF from './rf-engine.mjs';
export { RF };
export const METHOD_VERSION = RF.VERSION;
// Existing seven methods/saved circuits retain 6.0.0 byte semantics. New
// method identities carry their own reviewed version rather than invalidating
// every historical physical seed when an independent lesson is added.
export const PHASE_METHOD_VERSION = '6.1.0';
export const REACTIVE_MATCH_METHOD_VERSION = '6.2.0';
export const STUB_METHOD_VERSION = '6.3.0';
export const POWER_METHOD_VERSION = '6.4.0';
export const DIVIDER_METHOD_VERSION = '6.5.0';
export const COPLANAR_METHOD_VERSION = '6.6.0';
const source = (title, url) => ({title, url});
const sources = {
  ladder: source('Qucs technical manual: ladder synthesis', 'https://qucs.sourceforge.net/tech/node96.html'),
  chebyshev: source('SciPy: Chebyshev-I analog prototype', 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.cheb1ap.html'),
  mask: source('SciPy: Butterworth order selection', 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.buttord.html'),
  match: source('MIT 6.013, §14.6: impedance matching', 'https://web.mit.edu/6.013_book/www/chapter14/14.6.html'),
  line: source('MIT 6.013, §14.1: distributed lines', 'https://web.mit.edu/6.013_book/www/chapter14/14.1.html'),
  circuit: source('ngspice manual: linear circuit elements', 'https://ngspice.sourceforge.io/docs.html'),
  attenuator: source('Lessons in Electric Circuits: matched T and π attenuators', 'https://www.allaboutcircuits.com/textbook/semiconductors/chpt-1/attenuators/'),
  gain: source('Michael Steer: Microwave and RF Design V, §2.3 Amplifier Gain Definitions', 'https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/Microwave_and_RF_Design_V:_Amplifiers_and_Oscillators_(Steer)/02:_Linear_Amplifiers/2.03:_Amplifier_Gain_Definitions'),
  stability: source('Michael Steer: Microwave and RF Design V, §2.6 Amplifier Stability', 'https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/Microwave_and_RF_Design_V:_Amplifiers_and_Oscillators_(Steer)/02:_Linear_Amplifiers/2.06:_Amplifier_Stability'),
  power: source('Keysight 5989-7293: Making Power-Added Efficiency Measurements', 'https://www.keysight.com/us/en/assets/7018-01656/application-notes/5989-7293.pdf'),
  divider: source('Jim Stiles, KU EECS723: Wilkinson Divider Even and Odd Mode Analysis (2009)', 'https://www.ittc.ku.edu/~jstiles/723/handouts/Wilkinson%20Divider%20Even%20and%20Odd%20Mode%20Analysis.pdf'),
};
// Coplanar waveguide: each title names the paper; each URL is the page where the form was read.
const CPW_PAGE = 'https://www.everythingrf.com/rf-calculators/coplanar-waveguide-calculator';
const cpwSources = {
  mapping: source('Wen 1969; Ghione and Naldi 1984 — as shown by the everythingRF coplanar waveguide calculator', CPW_PAGE),
  grounded: source('Ghione and Naldi 1983, 1987 — as shown by the everythingRF coplanar waveguide calculator', CPW_PAGE),
  wadell: source('Wadell, Transmission Line Design Handbook (1991), p. 79 — as shown by the Chemandy coplanar waveguide with ground calculator', 'https://chemandy.com/calculators/coplanar-waveguide-with-ground-calculator.htm'),
  finiteGround: source('Ghione and Naldi 1987 — as shown by the everythingRF coplanar waveguide calculator', CPW_PAGE),
  gupta: source('Gupta, Garg, Bahl and Bhartia, Microstrip Lines and Slotlines (1996) — as shown by the everythingRF coplanar waveguide calculator', CPW_PAGE),
  dispersion: source('Gevorgian et al. 1997; Frankel et al. 1991 — Qucs technical documentation, coplanar waveguides, eq. 12.19', 'https://qucs.sourceforge.net/tech/node86.html'),
  roughness: source('Hammerstad and Jensen 1980 — as shown by the everythingRF coplanar waveguide calculator', CPW_PAGE),
  agm: source('NIST Digital Library of Mathematical Functions, section 19.8(i): Gauss arithmetic-geometric mean, eq. 19.8.5', 'https://dlmf.nist.gov/19.8'),
  derived: source('everythingRF coplanar waveguide calculator: derived line quantities', CPW_PAGE),
};
const number = (key, label, unit, dimension, initial, displayScale=1, displayUnit=unit, extra={}) => ({key,label,unit,dimension,initial,displayScale,displayUnit,...extra});
const choice = (key,label,initial,options,extra={}) => ({key,label,initial,options,unit:'1',dimension:'enumeration',...extra});
const family = choice('family','Response family','butterworth',[['butterworth','Butterworth'],['chebyshev1','Chebyshev I']]);
const resistance = number('rOhm','Source resistance','ohm','resistance',50);
const freq = (key,label,initial) => number(key,label,'Hz','frequency',initial,1e9,'GHz');
const q = number('q','Fixed ESR Q (blank = ideal)','1','dimensionless',null,1,'1',{nullable:true});
const equations = [
  {id:'prototype.butterworth',text:'gₖ = 2 sin[(2k − 1)π / (2N)]',source:sources.ladder},
  {id:'prototype.chebyshev',text:'ε = √(10^(Rp/10) − 1); η = asinh(1/ε); γ = sinh(η/N); aₖ = sin[(2k−1)π/(2N)]; g₁ = 2a₁/γ; gₖ = 4aₖ₋₁aₖ / [(γ² + sin²((k−1)π/N))gₖ₋₁]. Even N: Rload/Rsource = coth²(η/2).',source:sources.chebyshev},
  {id:'transform.lp',text:'ωc = 2πfc; series L = Rg/ωc; shunt C = g/(Rωc).',source:sources.ladder},
  {id:'transform.hp',text:'sLP = ωc/s; series C = 1/(Rgωc); shunt L = R/(gωc).',source:source('SciPy: low-pass to high-pass','https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lp2hp.html')},
  {id:'transform.bp',text:'B = ω₂ − ω₁; ω₀ = √(ω₁ω₂). Series LC: L = Rg/B, C = B/(Rgω₀²). Shunt parallel LC: L = RB/(gω₀²), C = g/(RB).',source:source('SciPy: low-pass to band-pass','https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lp2bp.html')},
  {id:'transform.bs',text:'Series parallel LC: L = RgB/ω₀², C = 1/(RgB). Shunt series LC: L = R/(gB), C = gB/(Rω₀²).',source:source('SciPy: low-pass to band-stop','https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lp2bs.html')},
  {id:'network.power-waves',text:'Dₙ = A Rload + B + C Rsource Rload + D Rsource; S21 = 2√(Rsource Rload)/Dₙ. Series Z: [1 Z; 0 1]; shunt Y: [1 0; Y 1]. Matrices multiply in circuit order.',source:source('scikit-rf: network conventions','https://scikit-rf.readthedocs.io/en/latest/tutorials/Networks.html')},
  {id:'loss.fixed-esr',text:'ZL = rL + jωL; ZC = rC − j/(ωC); rL = ωref L/Q; rC = 1/(ωref C Q). These resistances stay constant during the sweep.',source:sources.circuit},
];
function definition(id,title,category,inputs,formulas,domain,version=METHOD_VERSION){return {id,version,title,category,inputs,equations:formulas,domain,implementation_level:'EXECUTABLE_ANALYTICAL',calculation_binding:'invokeMethod',physical_qualified:false};}
const complexFields=(key,label,re,im=0)=>[number(key+'Re',label+' real','1','dimensionless',re),number(key+'Im',label+' imaginary','1','dimensionless',im)];
const phaseDefinition = definition('phase.two-state-sample','Two-state phase comparison','Phase control',[
    freq('fHz','Common sample frequency',60e9),number('z0Ohm','Common real reference impedance','ohm','resistance',50),
    ...complexFields('h0','State 0 transmission H0',0.5),...complexFields('h1','State 1 transmission H1',-0.5),
    choice('referencePlanes','Reference-plane agreement','same_declared_planes',[
      ['same_declared_planes','Both states use the same declared planes'],['different_or_unknown','Different or unknown planes — unsupported']]),
  ],[
    {id:'phase.relative',text:'Relative phase = arg[H1 conj(H0)]. Binary error = wrap(relative phase − π), equivalently arg[−H1 conj(H0)], in (−π,π]. H is S21 at the same frequency, planes and real power-wave reference.',source:sources.gain},
    {id:'phase.validity',text:'If either |H| < 10⁻⁹, paired phase/error/amplitude imbalance are undefined. This fixed project evaluator threshold is not an error bound. Amplitude imbalance = 20(log10|H1| − log10|H0|); state insertion loss = −20log10|H|.',source:source('Supplied EQ15 and production phase_cell.phase_error / TRANSMISSION_FLOOR; power-wave network convention','https://scikit-rf.readthedocs.io/en/latest/tutorials/Networks.html')},
  ],['Manual analytical H0/H1 samples; defaults illustrate a minus-sign relation and are not device results.',
    'One frequency and positive real reference; shared planes are declared by the user, not established by this calculator.',
    'A disconnected or below-floor state has no usable paired phase; zero error is never inferred from missing transmission.',
    'No circuit, process geometry, group delay, switching timing, native provenance, physical phase or RF qualification.'],PHASE_METHOD_VERSION);
export const METHOD_REGISTRY = Object.freeze([
  definition('filter.ladder','LC ladder synthesis','Filters',[family,choice('type','Transformation','lp',[['lp','Low-pass'],['hp','High-pass'],['bp','Band-pass'],['bs','Band-stop']]),number('order','Prototype order','1','integer',5),resistance,freq('f1Hz','Cutoff / lower band edge',1e9),freq('f2Hz','Upper band edge (band types)',2e9),number('rippleDb','Chebyshev passband ripple','dB','power_ratio_db',0.5),q],equations,['Orders 1–9; Butterworth or Chebyshev I.','Series-first ladder, real positive terminations. Even Chebyshev retains its unequal load.','Ideal lumped elements or explicitly constant ESR; no process binding.']),
  definition('filter.lowpass-mask','Order from a low-pass mask','Filters',[family,resistance,freq('fpHz','Passband check frequency',0.6e9),freq('fsHz','Stopband check frequency',2e9),number('apDb','Maximum pass loss','dB','power_ratio_db',1),number('asDb','Minimum stop loss','dB','power_ratio_db',25),q],[{id:'mask.order',text:'Qm = (10^(As/10)−1)/(10^(Ap/10)−1). Butterworth N = ceil[ln Qm/(2 ln(fs/fp))], fc = fp/(10^(Ap/10)−1)^(1/(2N)). Chebyshev N = ceil[acosh(√Qm)/acosh(fs/fp)], fc = fp, Rp = Ap.',source:sources.mask},...equations],['fs > fp > 0; As > Ap > 0. Unsupported orders are rejected, never clamped.','Verdict covers two specified frequencies with 1e−9 dB arithmetic tolerance, not a continuous-band certificate.']),
  definition('matching.l-network','Real-resistance L match','Matching',[number('sourceR','Source resistance','ohm','resistance',50),number('loadR','Load resistance','ohm','resistance',200),freq('fHz','Match frequency',1e9),choice('kind','Topology','lowpass',[['lowpass','Low-pass'],['highpass','High-pass']])],[{id:'matching.l',text:'Q = √(Rhigh/Rlow−1); |Xs| = Q Rlow; |Bp| = Q/Rhigh. Put the shunt at the high-resistance side. Low-pass: L = Xs/ω, C = Bp/ω. High-pass: C = −1/(ωXs), L = −1/(ωBp).',source:sources.match},equations[6]],['Real positive source and load only; single-frequency ideal match.','Equal source and load need no added reactive elements.']),
  definition('line.lossless','Lossless transmission line','Lines',[number('z0','Characteristic impedance','ohm','resistance',50),number('loadRe','Load resistance','ohm','resistance',75),number('loadIm','Load reactance','ohm','reactance',20),number('lengthM','Line length','m','length',0.001,0.001,'mm'),number('epsilonEff','Assumed effective permittivity','1','dimensionless',4),freq('fHz','Frequency',60e9),number('sourceR','Source resistance','ohm','resistance',50)],[{id:'line.input',text:'β = 2πf√εeff/c; θ = βℓ. A = D = cos θ, B = jZ₀ sin θ, C = j sin θ/Z₀; Zin = (A Zload+B)/(C Zload+D); Γ = (Zin−Rsource)/(Zin+Rsource).',source:sources.line},{id:'line.delay',text:'λg = c/(f√εeff); delay = ℓ√εeff/c; electrical length = θ × 180/π degrees.',source:sources.line}],['Lossless uniform quasi-TEM assumption; effective permittivity is user-supplied, not an admitted material stack.','Nonnegative length and positive load resistance; finite complex reactance.']),
  definition('resonator.lc','Ideal LC resonance','Resonators',[number('inductanceH','Inductance','H','inductance',1e-9,1e-9,'nH'),number('capacitanceF','Capacitance','F','capacitance',1e-12,1e-12,'pF')],[{id:'resonance.lc',text:'ω₀ = 1/√(LC); f₀ = ω₀/(2π).',source:sources.circuit}],['Positive finite L and C; ideal lumped resonance. No substrate, loss or self-resonance model.']),
  definition('attenuator.matched-resistive','Matched resistive attenuator','Attenuators',[choice('topology','Resistor topology','t',[['t','T'],['pi','π']]),number('attenuationDb','Nominal matched attenuation','dB','power_ratio_db',10),number('rOhm','Equal source and load resistance','ohm','resistance',50),freq('fHz','Reference frequency',1e9)],[{id:'attenuator.ratio',text:'K = 10^(A/20), a = ln K. T: each series R = Z₀(K−1)/(K+1) = Z₀ tanh(a/2); shunt R = 2Z₀K/(K²−1) = Z₀/sinh(a).',source:sources.attenuator},{id:'attenuator.pi',text:'π: each shunt R = Z₀(K+1)/(K−1) = Z₀/tanh(a/2); series R = Z₀(K²−1)/(2K) = Z₀ sinh(a). A = 0 uses an explicit through circuit.',source:sources.attenuator},equations[6]],['Equal real positive source and load resistances; attenuation 0–120 dB.','Ideal frequency-independent resistors; the frequency axis is an analytical assumption, not a broadband process qualification.','No resistor parasitics, process mapping, noise, temperature or power rating. Edits can change both attenuation and matching.']),
  definition('active.two-port-sample','Two-port gain and stability','Active networks',[
    freq('fHz','Sample frequency',1e9),number('z0Ohm','Common real reference impedance','ohm','resistance',50),
    ...complexFields('s11','S11',0),...complexFields('s21','S21',2),...complexFields('s12','S12',0.1),...complexFields('s22','S22',0),
    ...complexFields('gammaSource','Source reflection ΓS',0),...complexFields('gammaLoad','Load reflection ΓL',0),
  ],[
    {id:'active.transducer-gain',text:'GT = (1−|ΓS|²)|S21|²(1−|ΓL|²) / |(1−S11ΓS)(1−S22ΓL)−S12S21ΓSΓL|²; GT,dB = 10 log10 GT.',source:sources.gain},
    {id:'active.rollett',text:'Δ = S11S22−S12S21; K = (1−|S11|²−|S22|²+|Δ|²)/(2|S12S21|). Unconditional criterion requires both K > 1 and |Δ| < 1. K alone is insufficient.',source:sources.stability},
    {id:'active.mu',text:'μ = (1−|S11|²)/(|S22−conj(S11)Δ|+|S12S21|); μ′ = (1−|S22|²)/(|S11−conj(S22)Δ|+|S12S21|). Values > 1 satisfy the two-port unconditional criterion. At exactly zero coupling use |S11| < 1 and |S22| < 1.',source:sources.stability},
    {id:'active.reference',text:'Zsource/load = Z₀(1+Γsource/load)/(1−Γsource/load). Sij maps incident wave j to outgoing wave i. Real-reference RMS power waves, exp(+jωt); all complex inputs must share this reference and frequency. Changing Z₀ does not renormalize the entered S matrix.',source:sources.gain},
  ],['Manual single-frequency small-signal S sample; defaults are an illustrative algebraic example, not measured or simulated device evidence.',
    'One common positive real Z₀; finite complex S values; strictly passive source and load with |Γ| < 1. No complex-reference or unequal-reference renormalization.',
    'Potentially unstable means the unconditional criterion failed, not observed oscillation. Broadband, internal, bias-point and large-signal stability are not established.',
    'Near singular denominators and stability boundaries are explicitly unresolved with 64 × machine-epsilon arithmetic tolerance; this is not model uncertainty.',
    'No physical circuit topology, SPICE model, process mapping, RF qualification or model frequency-domain validity is inferred.']),
  phaseDefinition,
  definition('matching.pi-t-reactive','Reactive π / T matching','Matching',[
    choice('topology','Low-pass topology','pi',[['pi','π: shunt C / series L / shunt C'],['t','T: series L / shunt C / series L']]),
    number('sourceR','Source resistance','ohm','resistance',50),number('loadR','Load resistance','ohm','resistance',200),
    freq('fHz','Match frequency',1e9),number('virtualRatio','Virtual resistance ratio (> 1)','1','dimensionless',2),
  ],[
    {id:'matching.virtual-resistance',text:'Choose k > 1. π: Rv = min(RS,RL)/k; qS = √(RS/Rv−1), qL = √(RL/Rv−1). T: Rv = max(RS,RL)k; qS = √(Rv/RS−1), qL = √(Rv/RL−1). Rv is a calculation plane, not a resistor in the circuit.',source:source('Analog Devices: RF impedance matching, back-to-back L networks and virtual resistance','https://www.analog.com/en/resources/technical-articles/radio-frequency-impedance-matching-calculations-and-simulations.html')},
    {id:'matching.pi-t-lowpass',text:'ω = 2πf. π: CS = qS/(ωRS), L = Rv(qS+qL)/ω, CL = qL/(ωRL). T: LS = qS RS/ω, C = (qS+qL)/(ωRv), LL = qL RL/ω. These combine two real-resistance L matches; the emitted network is evaluated directly.',source:sources.match},equations[6],
  ],['Real positive source/load, finite positive frequency, strict k > 1; low-pass three-element π or T only.',
    'k specifies the virtual resistance. Section q values are transformation ratios, not component Q or a certified overall bandwidth.',
    'Equal terminations retain this chosen reactive network; the separate L method provides a through circuit when no matching network is needed.',
    'Ideal lossless lumped circuit only. Edits recompute actual response and can break the match. No complex-load synthesis, high-pass branch, stub, physical seed or process mapping.'],REACTIVE_MATCH_METHOD_VERSION),
  definition('matching.single-shunt-stub','Single shunt-stub match','Matching',[
    freq('fHz','Match frequency',60e9),number('z0Ohm','Common line / stub / source impedance','ohm','resistance',50),
    number('loadReOhm','Load resistance','ohm','resistance',100),number('loadImOhm','Load reactance','ohm','reactance',25),
    choice('termination','Stub termination','short',[['short','Ideal short circuit'],['open','Ideal open circuit']]),
  ],[
    {id:'stub.circle',text:'zL = ZL/Z0; ΓL = (zL−1)/(zL+1), ρ = |ΓL|. At a unit-conductance junction Re Γ = −ρ²; α = ±acos(−ρ), θ = (arg ΓL−α)/2 modulo π, measured from load toward source.',source:sources.match},
    {id:'stub.admittance',text:'yline = (cos θ + j zL sin θ)/(zL cos θ + j sin θ). Add stub susceptance b = −Im yline: open b = tan θs; short b = −cot θs. Evaluate actual sin/cos admittances again and require yin ≈ 1 + j0.',source:sources.match},
  ],['Manual passive complex load, positive real common Z0 and frequency; lossless uniform feed/stub with ideal open or short end.',
    'Both electrical-length branches in [0,π); lengths repeat every half wavelength. Frequency identifies the load sample; no propagation velocity or physical length is invented.',
    'Matched load needs no stub; purely reactive load has no finite lossless match to a real source. Numerically unresolved near-unit reflection and singular cases reject.',
    'Arithmetic residual tolerance is not a process tolerance, bandwidth, uncertainty certificate or RF requirement.',
    'Existing RLC graph/export cannot represent distributed stubs and a complex load: no circuit export, physical seed, process generator or native qualification.'],STUB_METHOD_VERSION),
  definition('active.power-accounting','Active power accounting','Active networks',[
    freq('fHz','Fundamental sample frequency',60e9),
    number('pinW','Accepted input fundamental power','W','power',.001,.001,'mW'),
    number('poutW','Delivered output fundamental power','W','power',.01,.001,'mW'),
    number('pdcW','Total absorbed DC power (all supplies)','W','power',.02,.001,'mW'),
    choice('powerConvention','RF power and reference-plane declaration','accepted_fundamental_dut_boundary',[
      ['accepted_fundamental_dut_boundary','Accepted input / delivered output, fundamental at DUT boundary'],
      ['unresolved','Available/incident powers or reference planes unresolved']]),
    choice('energyBoundary','Energy-boundary declaration','steady_state_no_other_power_inputs',[
      ['steady_state_no_other_power_inputs','Steady state, all DC supplies, no other power inputs'],
      ['unresolved','Other inputs, supply total or steady state unresolved']]),
  ],[
    {id:'active.operating-power-gain',text:'GP = Pout,1/Pin,1; GP,dB = 10 log10(Pout,1/Pin,1). Pin is accepted fundamental power at the DUT input, not source available or forward incident power.',source:sources.gain},
    {id:'active.power-efficiency',text:'ηDC = Pout,1/PDC; PAE = (Pout,1−Pin,1)/PDC. All powers are average watts; PDC sums absorbed power from all DC supplies. Multiply ratios by 100 for percent. Negative PAE is retained.',source:sources.power},
    {id:'active.energy-accounting',text:'Under declared steady state and no other power inputs, Pout,1 ≤ Pin,1 + PDC is necessary, not sufficient. The remainder includes unreported harmonic/other output and dissipation; it is not measured heat.',source:sources.power},
  ],['Manual analytical powers at one fundamental frequency and declared DUT input/output/DC boundaries; illustrative defaults are not measured or simulated evidence.',
    'Pin and Pout are nonnegative SI watts, PDC is strictly positive. Zero Pin leaves gain undefined; zero Pout has contextual null dB for negative infinity. Signed negative PAE is not clipped.',
    'Uses accepted fundamental input, delivered fundamental output and total absorbed DC. Available/incident input, mismatched planes, omitted supplies or unresolved steady state reject.',
    'The necessary energy inequality reports inconsistent inputs without guessing their cause. Efficiency above unity relative to DC alone is not sufficient to diagnose energy creation.',
    'No harmonic spectrum, nonlinear model, compression curve, P1dB, saturation, circuit generator, physical seed, measurement authentication or RF qualification.'],POWER_METHOD_VERSION),
  definition('divider.equal-wilkinson','Ideal equal Wilkinson three-port','Dividers and combiners',[
    freq('designFrequencyHz','Quarter-wave design frequency',60e9),freq('fHz','Evaluation frequency',60e9),
    number('z0Ohm','Common real port reference','ohm','resistance',50),
    choice('referencePlanes','Ideal reference-plane declaration','ideal_junction_and_branch_ends',[
      ['ideal_junction_and_branch_ends','Combined junction and the two branch ends'],
      ['unresolved','Other or unknown reference planes — unsupported']]),
  ],[
    {id:'divider.topology',text:'Two equal lossless branches: Zb = sqrt(2) Z0; θ(f) = (π/2) f/f0. R23 = 2 Z0 bridges the output ends. No assumed physical length or process stack.',source:sources.divider},
    {id:'divider.modal',text:'With c=cosθ, s=sinθ, d=3c/sqrt(2)+j2s: S11=−c/(sqrt(2)d), S1e=2/d, See=c/(sqrt(2)d); Soo=−c/(c+j2sqrt(2)s). Then S12=S13=S1e/sqrt(2), S22=S33=(See+Soo)/2, S23=S32=(See−Soo)/2; reciprocal entries equal.',source:sources.divider},
    {id:'divider.power',text:'RMS waves: V_i = sqrt(Z0)(a_i+b_i), b=S a. Resistor loss = |V2−V3|²/(2Z0). At f0: S12=S13=−j/sqrt(2), all reflection/output-isolation terms zero. The ideal lines are lossless; unequal output excitations dissipate power in R23.',source:sources.divider},
  ],['Equal ideal Wilkinson topology only, three common positive real port references and explicitly declared junction/end reference planes.',
    'Positive f0 and f with 0 < f/f0 <= 4; identical nondispersive lossless branches. This is a lesson evaluation interval, not a physical device bandwidth.',
    'Full reciprocal three-port and reverse/output coupling are evaluated at the declared sample. Unit incident and coherent even/odd excitations are normalization examples, not measured powers or a resistor rating.',
    'All unused excitation ports are matched. Other loads require a separate multiport termination calculation; equal splitting does not mean the entire three-port is lossless.',
    'Explicit distributed topology is retained separately. Existing RLC circuit export and physicalSeed cannot represent it; no physical generator, RFIC substitution, native data, process loss, bandwidth or qualification.'],DIVIDER_METHOD_VERSION),
  definition('line.coplanar-waveguide','Coplanar waveguide','Lines',[
    choice('task','Find','impedance',[['impedance','Find impedance'],['dimensions','Find dimensions']],{control:'radio'}),
    choice('structure','Structure','gcpw',[['gcpw','Grounded CPW (plane underneath)'],['cpw','CPW (no plane underneath)']],{control:'radio'}),
    choice('solveFor','Solve for','width',[['width','Trace width W'],['gap','Gap S']],{control:'radio',when:[{key:'task',in:['dimensions']}]}),
    number('targetOhm','Target impedance','ohm','resistance',50,1,'ohm',{when:[{key:'task',in:['dimensions']}]}),
    number('epsilonR','Relative permittivity εr','1','dimensionless',4.4),
    number('widthM','Trace width W','m','length',0.001,0.001,'mm',{unless:[{key:'task',in:['dimensions']},{key:'solveFor',in:['width']}]}),
    number('gapM','Gap S (each side)','m','length',0.0003,0.001,'mm',{unless:[{key:'task',in:['dimensions']},{key:'solveFor',in:['gap']}]}),
    number('heightM','Substrate height h','m','length',0.0016,0.001,'mm'),
    number('thicknessM','Metal thickness t (0 = ideal)','m','length',34.79e-6,1e-6,'µm'),
    number('groundWidthM','Lateral ground width Wg (blank = infinitely wide)','m','length',null,0.001,'mm',{nullable:true}),
    number('fHz','Frequency (blank = geometry only)','Hz','frequency',5e9,1e9,'GHz',{nullable:true}),
    number('tanDelta','Loss tangent (blank = no dielectric loss)','1','dimensionless',0.02,1,'1',{nullable:true}),
    number('resistivityOhmM','Conductor resistivity (blank = no conductor loss)','ohm m','resistivity',1.72e-8,1e-8,'µΩ·cm',{nullable:true}),
    number('roughnessM','RMS roughness (0 = smooth)','m','length',0.4e-6,1e-6,'µm'),
    number('searchMinM','Search range minimum','m','length',1e-6,0.001,'mm',{when:[{key:'task',in:['dimensions']}]}),
    number('searchMaxM','Search range maximum','m','length',0.1,0.001,'mm',{when:[{key:'task',in:['dimensions']}]}),
  ],[
    {id:'cpw.moduli',text:'a = W/2, b = W/2 + S. k₁ = a/b = W/(W + 2S); k₂ = sinh(πa/2h)/sinh(πb/2h) for the dielectric interface; k₃ = tanh(πa/2h)/tanh(πb/2h) for a conducting lower plane. k′ = √(1 − k²) and R(k) = K(k)/K′(k), where K is the complete elliptic integral of the first kind and K′(k) = K(k′).',source:cpwSources.mapping},
    {id:'cpw.conventional',text:'No plane underneath: εeff = 1 + (εr − 1)/2 · R(k₂)/R(k₁); Z₀ = η₀/(4 √εeff R(k₁)), with η₀ = μ₀c₀ = 376.730 Ω.',source:cpwSources.mapping},
    {id:'cpw.grounded',text:'Ground plane underneath: q = R(k₃)/(R(k₁) + R(k₃)); εeff = 1 + q(εr − 1); Z₀ = η₀/(2 √εeff (R(k₁) + R(k₃))). Reads high once S/h > 1, because the mapping does not reduce to microstrip.',source:cpwSources.grounded},
    {id:'cpw.wadell-60pi',text:'εeff = (1 + εr R(k₃)/R(k₁))/(1 + R(k₃)/R(k₁)); Z₀ = 60π/(√εeff (R(k₁) + R(k₃))). The same mapping as cpw.grounded for infinite grounds and zero thickness; 60π in place of η₀/2 reads 0.0692 % higher. Asks for h much greater than W + 2S and top grounds wider than W + 2S.',source:cpwSources.wadell},
    {id:'cpw.finite-ground',text:'Lateral grounds of width Wg: c = b + Wg, F = √((c² − b²)/(c² − a²)). k₁ becomes k₁F, and k₂ takes the same transformation with sinh(πa/2h), sinh(πb/2h), sinh(πc/2h). For grounded CPW k₃ is scaled by F: an approximation of the source page, not a published result, so it is reported as indicative. Since 1 − (F k₃)² = (1 − F²) + F² k₃′², a wide trace close to the plane has its lower-plane term set by F and not by h: Z₀ then stops falling with W, and that range carries its own warning.',source:cpwSources.finiteGround},
    {id:'cpw.thickness',text:'Δ = (1.25 t/π)(1 + ln(4πW/t)); Wₑ = W + Δ, Sₑ = S − Δ; kₜ = k₁ evaluated with Wₑ and Sₑ. εₜ = ε₀ − 0.7(ε₀ − 1)(t/S)/(R(k₁) + 0.7 t/S); Zₜ uses R(kₜ) in place of R(k₁) with εₜ. First order in t and for t well below W: a bracket above Δ = 0.35 S, not trustworthy from Δ = 0.9 S, refused at Δ ≥ S, and flagged where it raises Z₀ above the zero-thickness value.',source:cpwSources.gupta},
    {id:'cpw.dispersion',text:'√ε(f) = √εₜ + (√εr − √εₜ)/(1 + G (f/f_TE)^−1.8); f_TE = c₀/(4h √(εr − 1)); G = exp(u ln(W/S) + v), p = ln(W/h), u = 0.54 − 0.64p + 0.015p², v = 0.43 − 0.86p + 0.54p². Z₀(f) = Zₜ √(εₜ/ε(f)). Stated better than 5 % for 0.1 ≤ W/h ≤ 5, 0.1 ≤ W/S ≤ 5, 1.5 ≤ εr ≤ 50, f/f_TE ≤ 10.',source:cpwSources.dispersion},
    {id:'cpw.loss-conductor',text:'Rs = √(π f μ₀ ρ); αc = Rs √ε(f) / (4 η₀ K(kₜ) K′(kₜ) (1 − kₜ²)) · [(π + ln(n a))/a + (π + ln(n b))/b] · K_rough, with n = 8π(1 − kₜ)/(t(1 + kₜ)) and the drawn a, b. Nepers per metre; × 8.686 for dB. Assumes metal thicker than about three skin depths. Where it reads below the DC-resistance bound R_dc/(2 Z₀(f)), with R_dc = ρ/(t W) + ρ/(2 t Wg) and Wg = 3(W + 2S) for infinitely wide grounds, the bound is reported and flagged.',source:cpwSources.gupta},
    {id:'cpw.loss-dielectric',text:'αd = (π tan δ/λ₀) (εr/√ε(f)) (ε(f) − 1)/(εr − 1), λ₀ = c₀/f. Nepers per metre; × 8.686 for dB.',source:cpwSources.gupta},
    {id:'cpw.loss-roughness',text:'Skin depth δs = √(ρ/(π f μ₀)); K_rough = 1 + (2/π) atan(1.4 (Δrms/δs)²). Saturates at 2 and under-reads rough foils above about 20 GHz.',source:cpwSources.roughness},
    {id:'cpw.elliptic-agm',text:'K(k) = π/(2 AGM(1, k′)), so R(k) = AGM(1, k)/AGM(1, k′). Each modulus is carried as (ln k, ln k′): no complement is formed by subtraction and no sinh is evaluated, so wide grounds and thin substrates do not overflow.',source:cpwSources.agm},
    {id:'cpw.derived',text:'Velocity factor = 1/√ε(f); λg = c₀/(f √ε(f)); quarter wave = λg/4; delay = √ε(f)/c₀ per length; L′ = Z₀(f) √ε(f)/c₀; C′ = √ε(f)/(c₀ Z₀(f)).',source:cpwSources.derived},
  ],['Coplanar waveguide (CPW) and grounded coplanar waveguide (GCPW): quasi-static conformal-mapping closed forms, analytical only.',
    'Symmetric gaps on one homogeneous substrate. W, S, h and Wg from 1e-6 to 1000 mm, εr from 1 to 1000, t from 0 to 10 mm, frequency up to 3000 GHz. A loss input that cannot be used (no frequency, t = 0, or roughness without a usable resistivity) is listed under Not evaluated and never blocks the impedance.',
    'Metal thickness is a first-order correction: above Δ = 0.35 S the zero-thickness and corrected values are a bracket, from Δ = 0.9 S the corrected value is not trustworthy, and Δ ≥ S is refused. Zero-thickness values are always shown beside the corrected ones.',
    'Grounded CPW reads high when S/h > 1 (use a microstrip model). The finite-ground correction is a published result for CPW without a lower plane only; for grounded CPW it is indicative, and for wide traces close to the plane it is flagged as capped. CPW without a plane on a substrate thinner than W + 2S is flagged too.',
    'Dispersion is a fitted expression with a stated range; above f_TE the quasi-TEM picture is incomplete. Conductor loss assumes metal thicker than about three skin depths and is never reported below the DC-resistance bound. Every such condition is reported as a warning with its source, never applied silently.',
    'Find dimensions solves the width or the gap for a target quasi-static impedance (with metal when t > 0) inside the search range. The range is scanned and every crossing is bisected: where the impedance is not monotone, every solution is listed and the smallest is returned. Unreachable targets are refused with the range actually found, never clipped.',
    'Not modelled: metal lid above, solder mask, manufacturing tolerance, radiation limit as a frequency, via-fence placement, discontinuities. Not a field solve and not validated against a manufactured stackup; no circuit export or physical seed.',
    'The runtime Rust kernel owns these formulas (calculator ids coplanar_waveguide and coplanar_waveguide_synthesis). This lesson is a transcription of it, bound by a shared reference file to 1e-10 relative, so it also works without a runtime.'],COPLANAR_METHOD_VERSION),
]);
function object(value,label){if(!value||typeof value!=='object'||Array.isArray(value))throw new Error(label+' must be an object');return value;}
function exactKeys(value,keys,label){object(value,label);for(const key of Object.keys(value))if(!keys.includes(key))throw new Error(label+': unsupported field '+key);}
function finiteTree(value){if(typeof value==='number'&&!Number.isFinite(value))throw new Error('Calculation overflow: use a finite supported domain');if(Array.isArray(value))value.forEach(finiteTree);else if(value&&typeof value==='object')Object.values(value).forEach(finiteTree);}
function normalizedInputs(method,raw){exactKeys(raw,method.inputs.map(v=>v.key),'inputs');const inputs={};for(const field of method.inputs){const v=raw[field.key]===undefined?field.initial:raw[field.key];if(field.options){if(!field.options.some(([id])=>id===v))throw new Error('Unsupported '+field.label);}else if(!(field.nullable&&v===null)&&!(typeof v==='number'&&Number.isFinite(v)))throw new Error(field.label+' must be finite in '+field.unit);inputs[field.key]=v;}return inputs;}
export function invokeMethod(request){
  exactKeys(request,['method_id','method_version','inputs','component_values'],'method request');
  const method=METHOD_REGISTRY.find(v=>v.id===request.method_id);if(!method)throw new Error('Unknown registered method');
  if(request.method_version!==method.version)throw new Error('Unsupported method version');
  const inputs=normalizedInputs(method,request.inputs);let circuit=null,result={},intermediates={};
  if(method.id==='line.coplanar-waveguide'){
    const sample=RF.coplanar(inputs);({intermediates,...result}=sample);
  } else if(method.id==='divider.equal-wilkinson'){
    const sample=RF.equalWilkinson(inputs);({intermediates,...result}=sample);
  } else if(method.id==='active.power-accounting'){
    const sample=RF.activePowerAccounting(inputs);({intermediates,...result}=sample);
  } else if(method.id==='matching.single-shunt-stub'){
    const sample=RF.singleShuntStub(inputs);({intermediates,...result}=sample);
  } else if(method.id==='phase.two-state-sample'){
    const sample=RF.phaseStateSample(inputs);({intermediates,...result}=sample);
  } else if(method.id==='active.two-port-sample'){
    const sample=RF.twoPortSample(inputs);({intermediates,...result}=sample);
  } else if(method.id==='matching.pi-t-reactive'){
    circuit=RF.reactivePiT(inputs);intermediates={synthesis:circuit.synthesis};
  } else if(method.id==='attenuator.matched-resistive'){
    circuit=RF.attenuator(inputs);
    intermediates={nominal_voltage_ratio:10**(inputs.attenuationDb/20),nominal_matched_power_fraction:10**(-inputs.attenuationDb/10),attenuation_nepers:inputs.attenuationDb*Math.LN10/20};
  } else if(method.id==='filter.ladder')circuit=RF.filter(inputs);
  else if(method.id==='filter.lowpass-mask'){
    const selection=RF.orderForMask(inputs.family,inputs.fpHz,inputs.fsHz,inputs.apDb,inputs.asDb);
    if(!selection.supported)throw new Error('Mask requires order '+selection.order+'; implemented range is 1–9');
    circuit=RF.filter({family:inputs.family,type:'lp',order:selection.order,rOhm:inputs.rOhm,f1Hz:selection.f1Hz,rippleDb:selection.rippleDb,q:inputs.q});intermediates.order_selection=selection;
  } else if(method.id==='matching.l-network')circuit=RF.matching(inputs.sourceR,inputs.loadR,inputs.fHz,inputs.kind);
  else if(method.id==='line.lossless'){result=RF.line(inputs);intermediates={angular_frequency_rad_s:2*Math.PI*inputs.fHz,phase_rad:result.phaseDeg*Math.PI/180};}
  else if(method.id==='resonator.lc'){result=RF.resonator(inputs.inductanceH,inputs.capacitanceF);intermediates={lc_product_s2:inputs.inductanceH*inputs.capacitanceF,angular_frequency_rad_s:2*Math.PI*result.fHz};}
  const values=request.component_values??{};object(values,'component_values');
  for(const [id,value] of Object.entries(values)){
    const part=circuit?.parts.find(p=>p.id===id);if(!part)throw new Error('Unknown circuit component '+id);
    if(typeof value!=='number'||!Number.isFinite(value)||value<=0)throw new Error(id+' must be positive and finite in '+(part.kind==='C'?'F':part.kind==='L'?'H':'ohm'));
    // Parts and sections share actual objects in the generator; do not retain a separate curve-only edit.
    part.value=value;
  }
  if(circuit){
    result={reference_response:RF.response(circuit,circuit.fRefHz)};
    if(method.id==='filter.lowpass-mask')result.mask=RF.lowpassMask(circuit,inputs.fpHz,inputs.fsHz,inputs.apDb,inputs.asDb);
    intermediates={...intermediates,reference_frequency_hz:circuit.fRefHz,angular_reference_frequency_rad_s:2*Math.PI*circuit.fRefHz,source_resistance_ohm:circuit.rs,load_resistance_ohm:circuit.rl,load_ratio:circuit.rl/circuit.rs};
    if(circuit.prototype){intermediates.prototype=circuit.prototype;intermediates.prototype_order=circuit.prototype.g.length;intermediates.realized_reactive_order=circuit.parts.length;intermediates.angular_bandwidth_rad_s=2*Math.PI*(circuit.spec.f2Hz-circuit.spec.f1Hz);}
    if(circuit.q!==undefined)intermediates.matching_q=circuit.q;
  }
  const calculation={schema:'metahz.learning-calculation/1',method_id:method.id,method_version:method.version,inputs,component_values:{...values},intermediates,circuit,result,evidence_class:circuit?.evidenceClass??result.scope??'IDEAL_CIRCUIT_ANALYSIS',physical_qualified:false,limitations:method.domain};
  finiteTree(calculation);return calculation;
}
export function invocationOf(calculation){return {method_id:calculation.method_id,method_version:calculation.method_version,inputs:calculation.inputs,component_values:calculation.component_values};}
export function physicalSeed(calculation){
  const current=invokeMethod(invocationOf(calculation));if(!current.circuit||current.method_id==='matching.pi-t-reactive')throw new Error('This method has no implemented physical circuit seed');
  return {schema:'metahz.learning-physical-seed/1',method_id:current.method_id,method_version:current.method_version,invocation:invocationOf(current),circuit:current.circuit,targets:current.circuit.parts.map(p=>({component_id:p.id,kind:p.kind,requested_value:p.value,unit:p.kind==='C'?'F':p.kind==='L'?'H':'ohm'})),process_binding:null,physical_status:'BLOCKED_MISSING_PROCESS_BINDING',physical_qualified:false};
}
function checkedRevision(value){if(!Number.isSafeInteger(value)||value<1)throw new Error('Session revision must be a positive integer');return value;}
export function saveSession(request,{baseline=null,revision=1,sessionId='learning-local'}={}){
  if(typeof sessionId!=='string'||!/^[-a-zA-Z0-9_]{1,100}$/.test(sessionId))throw new Error('Invalid session identity');
  const current=invokeMethod(request),base=baseline===null?null:invokeMethod(baseline);
  return {schema:'metahz.learning-session/1',session_id:sessionId,revision:checkedRevision(revision),current:invocationOf(current),baseline:base?invocationOf(base):null,circuit:current.circuit,physical_qualified:false};
}
function stable(value){if(value===null||typeof value!=='object')return JSON.stringify(value);if(Array.isArray(value))return '['+value.map(stable).join(',')+']';return '{'+Object.keys(value).sort().map(k=>JSON.stringify(k)+':'+stable(value[k])).join(',')+'}';}
export function reopenSession(serialized){
  if(typeof serialized!=='string'||serialized.length>1024*1024)throw new Error('Session must be JSON under 1 MiB');
  const saved=JSON.parse(serialized);exactKeys(saved,['schema','session_id','revision','current','baseline','circuit','physical_qualified'],'session');
  if(saved.schema!=='metahz.learning-session/1'||saved.physical_qualified!==false)throw new Error('Unsupported or misqualified analytical session');
  const regenerated=saveSession(saved.current,{baseline:saved.baseline,revision:saved.revision,sessionId:saved.session_id});
  if(stable(regenerated.circuit)!==stable(saved.circuit))throw new Error('Saved circuit differs from its authoritative method and component edits');
  return {session:regenerated,calculation:invokeMethod(regenerated.current),baseline:regenerated.baseline?invokeMethod(regenerated.baseline):null};
}
