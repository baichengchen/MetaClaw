if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Shared, inert simulation planning rules. This module cannot dispatch a solver. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.MetaClawSimulationPlan = api;
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';
  const families = {
    antenna: {
      label: 'Antenna radiation', destination: 'modeler', engine: 'hfss',
      reason: 'Resolve the feed, conductor currents, dielectric losses and open radiation boundary in a full-wave device model.',
      alternative: 'WiTwin FDTD is useful for differentiable optimization of supported planar antenna definitions. Use EM Studio for that route; confirm geometry, source and GPU support first.',
      scope: 'Device-scale fields, port response and radiation. Engine readiness is checked separately.',
      geometry: ['Define the radiator, ground, feed gap, substrate and surrounding enclosure in one coordinate system.', 'Record dimensions, conductor thickness, dielectric permittivity and loss versus frequency; identify signal and reference conductors.'],
      sources: ['Choose lumped or wave ports from the physical feed cross-section; record impedance, mode, reference conductor and integration direction.', 'Size the enclosing open region from the lowest frequency and object extent; choose and verify radiation/PML clearance.'],
      study: ['Define the operating band, actual field frequencies and the objective: S11, bandwidth, gain, efficiency or pattern.', 'Refine mesh at feeds, gaps and material interfaces; verify adaptive convergence and power balance.'],
      outputs: ['Complex E/H at declared points and frequencies', 'Complex port S matrix with reference impedance', 'Gain, realized gain, efficiency and radiation cuts where supported'],
      questions: ['What is the frequency band and numerical performance target?', 'What are the board/enclosure dimensions, stackup and feed location?'],
      skills: ['hfss_far_field_realized_gain', 'hfss_simir'],
      toolScope: 'The current 3D page includes a unit-cell builder and geometry chat. Antenna-specific feed and radiation setup require a matching native recipe; the brief does not create them automatically.'
    },
    periodic: {
      label: 'Periodic unit cell', destination: 'modeler', engine: 'hfss',
      reason: 'A periodic full-wave unit-cell model resolves material and geometry changes with explicit lattice and Floquet mode definitions.',
      alternative: 'Use a finite-array radiation model when edge effects matter. A periodic cell response alone does not predict room coverage.',
      scope: 'Infinite-periodic cell response under the declared incidence and mode basis.',
      geometry: ['Specify the cell geometry, layer stack, lattice periods and common length units.', 'Record plastic/ceramic permittivity, loss, conductor model and any backing plane; preserve source dimensions.'],
      sources: ['Pair corresponding lattice faces with consistent translations and phase.', 'Place Floquet ports on the propagation faces; specify incidence, polarization, modes, reference planes and deembedding.'],
      study: ['Set the frequency and angular sweep, resolving resonances with actual solved points.', 'Check mesh refinement, port mode convergence and reflected/transmitted power including higher orders.'],
      outputs: ['Complex Floquet S parameters, mode labels and reference planes', 'Reflection/transmission amplitude and phase', 'Complex unit-cell E/H and material/geometry description'],
      questions: ['What are the cell shape, lattice periods and layer dimensions?', 'What frequency band, incidence angle and polarization should be used?'],
      skills: ['millimirror', 'automs', 'metasight', 'hfss_simir'],
      toolScope: 'The Unit Cell Designer has a structured grounded hollow-cube workflow. Other topologies need a supported geometry recipe or a reviewed imported model.'
    },
    network: {
      label: 'PCB / guided network', destination: 'modeler', engine: 'hfss',
      reason: 'A full-wave device model captures conductor coupling, substrate loss, discontinuities and port-to-port response.',
      alternative: 'Use circuit or transmission-line models for initial sizing, then validate physical discontinuities with the full-wave model.',
      scope: 'Physical interconnects, filters and multiport devices; circuit-only records do not provide volume fields.',
      geometry: ['Specify the PCB stack, traces, ground returns, vias, connectors and enclosure.', 'Record conductor conductivity/roughness, dielectric thickness, permittivity and loss with units.'],
      sources: ['Define every port cross-section, signal/reference conductors and mode count.', 'Declare port impedance, reference plane, deembedding and any enclosing shield or open boundary.'],
      study: ['Set the band, passband/stopband or matching targets and actual field frequencies.', 'Refine conductor edges, gaps and vias; check convergence and port normalization.'],
      outputs: ['Complex multiport S matrix and impedance references', 'Insertion/return loss, isolation and phase', 'Complex E/H and current distributions where supported'],
      questions: ['What are the stackup, physical layout and port locations?', 'Which band and S-parameter targets define success?'],
      skills: ['hfss_simir'],
      toolScope: 'Use the Filter Designer for its supported structured filter families; a custom PCB still needs a complete physical model.'
    },
    propagation: {
      label: 'Scene / radio propagation', destination: 'scene', engine: 'sionna_rt',
      reason: 'Ray tracing evaluates transmitter-to-receiver propagation across rooms or larger scenes without meshing the entire scene at the wavelength scale.',
      alternative: 'Use HFSS for the antenna or unit-cell response, then pass its normalized pattern or surface response into the scene model when that coupling is supported.',
      scope: 'Scene-scale paths and received power. Ray tracing is not a substitute for detailed near fields at a feed or subwavelength structure.',
      geometry: ['Provide room/site dimensions, walls, openings, obstacles, material assignments and a common coordinate frame.', 'Record antenna/TX/RX locations, orientations, height and receiver sampling region; identify any imported scene assets.'],
      sources: ['Declare frequency, transmit power, antenna pattern and polarization for each transmitter.', 'For a RIS, provide its physical aperture, pose and validated element/phase response; declare reflection, diffraction and transmission assumptions.'],
      study: ['Define coverage, path loss, channel response or weakest-user improvement as a numerical objective.', 'Compare against a no-RIS baseline where relevant; check sampling density, ray settings and model applicability.'],
      outputs: ['Received power/path loss at explicit receiver coordinates', 'Available path/channel data with source and antenna settings', 'Baseline comparison, scene description and propagation assumptions'],
      questions: ['What scene dimensions, materials and transmitter/receiver positions should be used?', 'What frequency, transmit power and coverage metric define the objective?'],
      skills: ['rffocus', 'mmwall', 'millimirror'],
      toolScope: 'The current Scene Agent opens the native RIS coverage workspace with two conference-room presets. Arbitrary scene reconstruction and device-to-scene response import are separate capabilities; this handoff preserves the requested scene without pretending it was loaded.'
    },
    scattering: {
      label: 'Scattering / near field', destination: 'modeler', engine: 'hfss',
      reason: 'A full-wave model resolves induced fields and scattering from finite objects, including material boundaries and wavelength-scale geometry.',
      alternative: 'Use a ray-based high-frequency approximation only when object size and requested observables justify it.',
      scope: 'Finite-object fields under explicitly defined incident illumination.',
      geometry: ['Define the finite object, surrounding medium, dimensions, coordinate system and material properties.', 'Identify fine features and material interfaces that need local mesh and field sampling.'],
      sources: ['Specify incident direction, polarization, amplitude and phase reference.', 'Define the open boundary and observation region; distinguish total from scattered fields.'],
      study: ['Set solved frequencies, incidence cases and target near-/far-field quantities.', 'Check boundary clearance, mesh refinement and source normalization.'],
      outputs: ['Complex total/scattered E/H with coordinates', 'Configured scattering or far-field observables', 'Source conditioning, mesh/convergence and material data'],
      questions: ['What object/materials and incident wave should be modeled?', 'Do you need near fields, scattering cross-section or far-field patterns?'],
      skills: ['hfss_near_field_explicit_grid', 'hfss_canonical_nearfield'],
      toolScope: 'Build or import the object in the 3D workflow, then use a compatible incident-field and export recipe.'
    },
    multiphysics: {
      label: 'Coupled physics', destination: 'modeler', engine: 'comsol',
      reason: 'A coupled-physics model is appropriate when the requested output depends on electromagnetic losses, temperature, structural response or their feedback.',
      alternative: 'A one-way loss-to-thermal transfer may suffice if feedback is negligible; establish that assumption before choosing sequential or fully coupled solving.',
      scope: 'Requires compatible physics interfaces and a supported coupling/transfer adapter; a generic EM skill is insufficient.',
      geometry: ['Define solids, fluid/ambient domains, contact interfaces and units.', 'Supply the EM and thermal/structural material properties needed by each coupled equation.'],
      sources: ['Define electrical/EM excitation and the resulting loss quantity to transfer.', 'Define thermal/environmental conditions, contacts, constraints and initial conditions as applicable.'],
      study: ['Choose steady or transient operation, coupling direction and convergence criteria.', 'Check transfer consistency, energy balance, mesh/time refinement and feedback sensitivity.'],
      outputs: ['Fields and deposited loss with physical units', 'Temperature or other requested coupled observables', 'Coupling assumptions, convergence and scene/material definitions'],
      questions: ['Which physics must be coupled, and what operating conditions apply?', 'What material properties, contacts and environmental conditions are known?'],
      skills: ['comsol_multiphysics'],
      toolScope: 'Use the 3D workspace to prepare geometry and the brief. Execution requires the matching COMSOL coupling workflow, rather than the unit-cell solve button.'
    },
    unspecified: {
      label: 'Define the simulation', destination: 'modeler', engine: null,
      reason: 'First identify the physical scale, excitation and quantity to predict. Those determine the engine and modeling workflow.',
      alternative: '', scope: 'No engine has been selected.',
      geometry: ['Describe the object or scene, its dimensions and materials.'],
      sources: ['Describe what excites the system and its surrounding conditions.'],
      study: ['State the quantity to predict, operating range and a numerical acceptance target.'],
      outputs: ['Requested physical quantity with units and sampling'],
      questions: ['What are you simulating, and what result do you want to predict?'], skills: [],
      toolScope: 'A destination can be selected after the physical problem is clear.'
    }
  };
  const engines = {hfss: 'HFSS · full-wave FEM', sionna_rt: 'Sionna RT · scene ray tracing', comsol: 'COMSOL · coupled physics'};
  const categoryLabels = {geometry:'Geometry & materials', sources:'Sources & boundaries', study:'Study & acceptance', outputs:'Requested outputs'};
  function clean(value, limit=4000) { return typeof value === 'string' ? value.trim().slice(0,limit) : ''; }
  function classify(text) {
    const t=text.toLowerCase();
    if (/thermal|temperature|heating|multiphysics|thermo|structural/.test(t)) return 'multiphysics';
    if (/room|coverage|receiver|transmitter|ray.trac|scene|path.loss|\bris\b/.test(t)) return 'propagation';
    if (/floquet|periodic|unit.cell|metamaterial|metasurface|hollow.cube/.test(t)) return 'periodic';
    if (/antenna|radiat|\bgain\b|\bwitwin\b/.test(t)) return 'antenna';
    if (/\bpcb\b|filter|microstrip|waveguide|transmission.line|interconnect/.test(t)) return 'network';
    if (/scatter|near.field|plane.wave|\brcs\b/.test(t)) return 'scattering';
    return 'unspecified';
  }
  function guide(messages) {
    const text=messages.filter(m=>m.role==='user').map(m=>clean(m.content)).join('\n');
    const latest=messages.filter(m=>m.role==='user').at(-1)?.content || '';
    const latestFamily=classify(latest);
    return {family:latestFamily==='unspecified'?classify(text):latestFamily,goal:clean(latest,600),facts:[],questions:[],assumptions:[],
      explanation:'This is a workflow-template plan. Connect a configured runtime to get an AI interpretation of your requirements.',mode:'workflow_guide'};
  }
  function skillMatches(text, family, skills) {
    const desired=families[family].skills;
    return skills.filter(s=>s && typeof (s.key||s.skill_key)==='string').map(s=>{
      const key=s.key||s.skill_key;
      const explicit=new RegExp('(^|[^a-z0-9_])'+key.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')+'([^a-z0-9_]|$)','i').test(text);
      return {...s,key,match:explicit?'named':'related',score:explicit?100:desired.includes(key)?50-desired.indexOf(key):0};
    }).filter(s=>s.score>0).sort((a,b)=>b.score-a.score).slice(0,3);
  }
  function compose(interpretation, messages, skills=[]) {
    const family=Object.hasOwn(families,interpretation.family)?interpretation.family:'unspecified';
    const recipe=families[family];
    const requests=messages.filter(m=>m.role==='user').map(m=>clean(m.content));
    const facts=(Array.isArray(interpretation.facts)?interpretation.facts:[]).filter(f=>f && Object.hasOwn(categoryLabels,f.category) && requests.some(r=>r.includes(f.source_quote)) && clean(f.source_quote)).map(f=>({...f,text:f.source_quote}));
    const sections=Object.entries(categoryLabels).map(([id,title])=>({id,title,requirements:recipe[id],facts:facts.filter(f=>f.category===id)}));
    return {schema:'metaclaw.simulation-plan/1',family,title:recipe.label,goal:clean(interpretation.goal,600)||clean(requests.at(-1),600),
      requests,engine:{id:recipe.engine,label:engines[recipe.engine]||'More information needed',reason:recipe.reason,alternative:recipe.alternative,scope:recipe.scope},
      destination:recipe.destination,toolScope:recipe.toolScope,sections,
      questions:[...new Set(interpretation.mode==='workflow_guide'?recipe.questions:(interpretation.questions||[]))].slice(0,6),
      assumptions:(interpretation.assumptions||[]).slice(0,6),
      skills:skillMatches(requests.join('\n'),family,skills),mode:interpretation.mode||'ai',explanation:clean(interpretation.explanation),
      execution:{dispatched:false,model_created:false,fields_available:false}};
  }
  function brief(plan,destination=plan.destination) {
    const lines=['SIMULATION BRIEF',plan.goal,'','Destination: '+(destination==='scene'?'Scene Agent':'3D Modeler'),
      'Physics: '+plan.title,'Recommended engine: '+plan.engine.label,plan.engine.reason,'','USER REQUESTS',...plan.requests.map(x=>'- '+x)];
    for(const section of plan.sections){lines.push('',section.title.toUpperCase());
      for(const fact of section.facts)lines.push('- User-supplied: '+fact.text+' (source: '+fact.source_quote+')');
      for(const requirement of section.requirements)lines.push('- '+requirement);
    }
    lines.push('','SKILL REUSE',...(plan.skills.length?plan.skills.map(s=>'- '+s.key+' — '+(s.match==='named'?'Named in the request; verify parameter compatibility.':'Related template; adapt and review before reuse.')):['No matching existing skill identified. Prepare a complete new definition.']),
      '','QUESTIONS TO RESOLVE',...plan.questions.map(x=>'- '+x),'','PROPOSED ASSUMPTIONS',...(plan.assumptions.length?plan.assumptions.map(x=>'- '+x):['None adopted. Record any required assumptions explicitly.']),
      '','WORKFLOW SCOPE',plan.toolScope,'Review the brief and supplied values before constructing geometry. No model or solve has been created by this handoff.');
    return lines.join('\n');
  }
  function packet(plan,destination) {
    if(!['modeler','scene'].includes(destination))throw new Error('Unknown handoff destination');
    return {schema:'metaclaw.simulation-handoff/1',destination,goal:clean(plan.goal),family:plan.family,
      engine:plan.engine.id,brief:brief(plan,destination),created_at:new Date().toISOString(),execution_authorized:false};
  }
  function encode(packet) {
    const bytes=new TextEncoder().encode(globalThis.MetaClawYaml.serialize(packet));
    if(bytes.length>24000)throw new Error('This brief is too large for a direct handoff. Download the YAML or copy the brief instead.');
    let raw='';bytes.forEach(b=>raw+=String.fromCharCode(b));
    return btoa(raw).replace(/\+/g,'-').replace(/\//g,'_').replace(/=+$/,'');
  }
  return {families,engines,categoryLabels,classify,guide,compose,brief,packet,encode};
});
