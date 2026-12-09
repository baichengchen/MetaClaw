if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Editable house workspace. Every native result is bound to a submitted draft. */
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  if (!$('houseCanvas')) return;
  const api = '/api/scene/native-ris';
  const cases = Object.freeze({
    house_reference: {frequencyHz:60e9, gridStepM:1, grids:[.5,1], title:'Three-bedroom home', zone:'bathroom'},
    city_reference: {frequencyHz:900e6, gridStepM:20, grids:[10,20], title:'City corner · 4 × 4 blocks', zone:'target street'},
  });
  const caseId = new URLSearchParams(window.location.search).get('case') || 'house_reference';
  const selectedCase = Object.prototype.hasOwnProperty.call(cases,caseId) ? cases[caseId] : null;
  const outdoor = caseId === 'city_reference';
  const storageKey = 'metaclaw.house-native-job.v2'+(outdoor?'.city':''), draftKey = 'metaclaw.house-draft.v1'+(outdoor?'.city':'');
  const clone = value => structuredClone(value);
  const same = globalThis.MetaClawYaml.equal;
  const sources = window.MetaClawCoverageSource;
  const fmt = value => value === null ? 'No resolved path' : value.toFixed(2)+' dBm';
  const delta = (a,b) => a === null || b === null ? 'Not comparable' : (b-a >= 0 ? '+' : '')+(b-a).toFixed(2)+' dB';
  const coordinate = point => point.map(v=>v.toFixed(2)).join(', ');
  let baseDefinition, definition, geometryHash, viewer, request, checks;
  let retainedSourcePromise;
  async function loadSource(format) {
    const response=await fetch('/static/scenes/'+sources.file(caseId,format),{cache:'no-store'});
    if(!response.ok)throw new Error('Source geometry could not be loaded');
    const bytes=await response.arrayBuffer();
    return {definition:globalThis.MetaClawYaml.parse(new TextDecoder().decode(bytes)),
      hash:Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('')};
  }
  const retainedSource = () => retainedSourcePromise ||= loadSource(sources.LEGACY);
  async function storedSourceMatches(saved) {
    if(!saved?.geometryHash)return false;
    if(saved.source_format===sources.YAML)return saved.geometryHash===geometryHash;
    if(Object.prototype.hasOwnProperty.call(saved,'source_format'))return false;
    const retained=await retainedSource();
    return saved.geometryHash===retained.hash && same(retained.definition,baseDefinition);
  }
  let job = null, jobRequest = null, jobRevision = -1, result = null, admitted = null;
  let revision = 0, fieldsDirty = false, submitting = false, ready = false, timer = null, editing = false, availability = null;
  let solverId = 'sionna', jobSolverId = null, solverCatalog = null, connectionRevision = 0, deferredRestore = null;
  const solvers = () => window.MetaClawHouseSolvers;
  const solverLabel = () => solvers().get(solverId).label;
  const active = () => job && ['queued','running'].includes(job.status);
  const config = () => window.MetaClawHouseConfiguration;
  const pose = () => ({positionM: definition.ris.positionM.slice(),yawDeg: definition.ris.orientationRad[0]*180/Math.PI});
  const frequencyLabel = value => value < 1e9 ? value/1e6+' MHz' : value/1e9+' GHz';
  const defaultPose = () => ({positionM:baseDefinition.ris.positionM.slice(),yawDeg:baseDefinition.ris.orientationRad[0]*180/Math.PI});
  // Solver mechanism selections. Defaults stay implicit (absent keys) so the
  // request identity of an unchanged configuration is unchanged; a selection
  // away from the default is explicit and changes the effective definition.
  function mechanisms() {
    const selected={};
    const baseline=$('baselineModel')?.value||'native_specular_v1';
    if(baseline!=='native_specular_v1')selected.baselineModel=baseline;
    const depth=Number($('reflectionDepth')?.value||2);
    if(depth!==2)selected.maxReflectionDepth=depth;
    return selected;
  }
  const newRequest = (frequencyHz=selectedCase.frequencyHz,placement=defaultPose(),selected=mechanisms()) => ({scenePreset:caseId,gridStepM:selectedCase.gridStepM,maxCandidates:1,frequencyHz,risPlacement:placement,phaseDesign:'closed_form_focus_v1',angleLimitDeg:60,...selected});
  function normalizedRequest(value) {
    if (!selectedCase || !value || value.scenePreset !== caseId || !selectedCase.grids.includes(value.gridStepM) || !Number.isInteger(value.maxCandidates) || value.maxCandidates<1 || value.maxCandidates>12) throw new Error('Unsupported coverage case request');
    if (Object.keys(value).some(key=>!['scenePreset','gridStepM','maxCandidates','frequencyHz','risPlacement','phaseDesign','angleLimitDeg','baselineModel','maxReflectionDepth'].includes(key))) throw new Error('Unsupported coverage configuration field');
    config().deriveDefinition(baseDefinition,value);
    return clone(value);
  }
  const baselineLabel = value => value==='wall_penetration_v1'?'analytical wall-penetration baseline':'native specular baseline';
  function storageSet(key,value) { try { localStorage.setItem(key,globalThis.MetaClawYaml.serialize(value)); } catch (_) {} }
  function updateUrl(id) {
    try {const url=new URL(window.location.href);if(id)url.searchParams.set('job',id);else url.searchParams.delete('job');url.searchParams.set('solver',solverId);url.searchParams.set('case',caseId);window.history.replaceState(null,'',url);} catch (_) {}
  }
  function saveDraft() {storageSet(draftKey,{source_format:sources.YAML,geometryHash,request,solverId});}
  function saveJob() {storageSet(storageKey,{source_format:sources.YAML,id:job.id,geometryHash,request:jobRequest,solverId:jobSolverId});if(jobRevision===revision&&jobSolverId===solverId)updateUrl(job.id);}
  async function json(path,options={},backend=solverId) {
    if(backend!==null)solvers().get(backend);
    const prefix=backend===null?'':'/solvers/'+encodeURIComponent(backend);
    let response;
    try {response=await fetch(api+prefix+path,{...options,headers:{'Content-Type':'application/yaml'},signal:AbortSignal.timeout(15000)});}
    catch(error) {if(!error.code)error.code='runtime_unreachable';throw error;}
    let data;
    try {data=globalThis.MetaClawYaml.parse(await response.text());} catch (_) {throw new Error('Solver connection returned invalid YAML (HTTP '+response.status+')');}
    if (!response.ok) throw new Error(data.error || 'Solver connection failed (HTTP '+response.status+')');
    return data;
  }
  function checkedJob(value,backend,expectedId=null) {
    const descriptor=solvers().get(backend);
    if(!descriptor.jobSchema || !value || value.schema!==descriptor.jobSchema ||
       (value.solverId!==undefined&&value.solverId!==backend) || !/^[a-f0-9]{32}$/.test(value.id||'') ||
       (expectedId!==null&&value.id!==expectedId))throw new Error('Job response does not belong to the selected solver and requested job.');
    return value;
  }
  function buttons() {
    $('runHouse').disabled=!solverCatalog || !ready || submitting || Boolean(active()) || fieldsDirty || !checks?.valid;
    $('cancelHouse').disabled=!active();
    $('coverageSolver').disabled=submitting || Boolean(active()) || !solverCatalog;
    $('sceneCase').disabled=submitting || Boolean(active());
    $('runHouse').textContent=active() || submitting ? solverLabel()+' is running…' : 'Run '+solverLabel()+' comparison';
  }
  function renderAvailability() {
    ready=false;
    try {
      const status=availability;
      if (!status) {buttons();return;}
      const connection=solvers().checkStatus(solverId,status,{geometryHash,source_format:sources.YAML,request,definition,jobId:jobSolverId===solverId?job?.id:null});
      ready=connection.ready;
      $('houseSolverStatus').textContent=connection.label;
      $('houseSolverStatus').dataset.state=ready?'ready':'unavailable';
    } catch(error) {$('houseSolverStatus').textContent=(solvers().get(solverId).adapterState==='implemented'?'Connection error: ':'Solver unavailable: ')+error.message;$('houseSolverStatus').dataset.state='unavailable';}
    buttons();
  }
  // A probe the page makes on load fails silently with a neutral short state;
  // a visitor's click or solver change gets the reason beside the control.
  function probeFailed(error,automatic) {
    const node=$('houseSolverStatus');
    if(error.code==='runtime_unpaired'||automatic){node.textContent=error.code==='runtime_unpaired'?error.message:'Runtime not reachable';delete node.dataset.state;}
    else {node.textContent='Connection error: '+error.message;node.dataset.state='unavailable';}
  }
  async function loadCatalog(automatic) {
    let raw;
    try {raw=await json('/solvers',{},null);} catch(error){ready=false;buttons();probeFailed(error,automatic);return false;}
    try {
      solverCatalog=solvers().parseCatalog(raw);
      $('coverageSolver').replaceChildren(...solverCatalog.solvers.map(item=>{const option=document.createElement('option');option.value=item.id;option.textContent=item.label+(item.adapterState==='implemented'?'':' · adapter pending');return option;}));
      $('coverageSolver').value=solverId;buttons();return true;
    } catch(error){ready=false;buttons();$('houseSolverStatus').textContent='Solver catalog unavailable: '+error.message;return false;}
  }
  async function checkConnection(automatic=false) {
    const backend=solverId, attempt=++connectionRevision;
    ready=false;availability=null;buttons();
    $('houseSolverStatus').textContent='Checking '+solverLabel()+'…';
    try {const status=await json('/status',{},backend);if(attempt!==connectionRevision||backend!==solverId)return;availability=status;renderAvailability();}
    catch(error) {if(attempt!==connectionRevision||backend!==solverId)return;availability=null;probeFailed(error,automatic);buttons();}
  }
  async function selectSolver() {
    if(submitting||active()){$('coverageSolver').value=solverId;return;}
    const selected=$('coverageSolver').value;
    solvers().get(selected);
    if(selected===solverId)return;
    clearTimeout(timer);connectionRevision++;solverId=selected;availability=null;ready=false;deferredRestore=null;
    job=null;jobRequest=null;jobSolverId=null;jobRevision=-1;
    invalidate('Solver changed · run again');preview();saveDraft();
    await checkConnection();
  }
  function routeVisibility() {
    const mode=$('pathMode').value;
    viewer.setVisible('baseline',mode==='both'||mode==='baseline');
    viewer.setVisible('metasurface',mode==='both'||mode==='metasurface');
  }
  function preview() {
    const paths=definition.geometricPaths, baseline=paths.baseline;
    const surface=paths.metasurface;
    const eligible=checks?.eligible===true;
    viewer.setPaths({baseline:baseline?.clear?[baseline]:[],metasurface:eligible&&surface?.clear?[surface]:[],native:false});
    $('baselineBounces').textContent=baseline?.clear?baseline.bounceCount+' wall reflections':'No illustrated route';
    $('baselineDetail').textContent=baseline?.clear?baseline.lengthM.toFixed(2)+' m route · direct path blocked':'';
    $('metasurfaceBounces').textContent=eligible&&surface?.clear?'1 surface reflection':'No eligible surface route';
    $('metasurfaceDetail').textContent=eligible&&surface?.clear?surface.lengthM.toFixed(2)+' m route '+(outdoor?'around the corner':'through the open door'):'Check placement, visibility and the ±'+definition.ris.angleLimitDeg+'° limit';
    $('pathEvidenceLabel').textContent='Geometry preview · not solved';
    routeVisibility();
  }
  function clearResult(message) {
    result=null;admitted=null;delete window.__houseResult;
    $('houseResults').hidden=true;$('downloadHouse').disabled=true;$('coverageMode').disabled=true;$('coverageMode').value='off';
    $('nativeGridSummary').textContent='';$('nativeBest').textContent='';$('nativeBest').hidden=true;$('nativeGridDetails').hidden=true;$('coverageLegend').hidden=true;viewer.setCoverage(null);
    if(message)$('houseProgress').textContent=message;
  }
  // The default note appears only when a shown result was cleared; a running job keeps its progress line.
  function invalidate(message) {
    const stale=Boolean(result);
    revision++;clearResult();
    const text=message??(stale?'Result out of date · run again':'');
    if(text||!active())$('houseProgress').textContent=text;
    if(stale)renderPhase();
    updateUrl(null);buttons();
  }
  function updateFields() {
    const current=pose();
    ['risX','risY','risZ'].forEach((id,i)=>{$(id).value=Number(current.positionM[i].toFixed(4));});
    $('risYaw').value=Number(current.yawDeg.toFixed(4));
    $('operatingFrequency').value=String(definition.frequencyHz);
    $('risPosition').textContent=coordinate(current.positionM);
    $('frequency').textContent=frequencyLabel(definition.frequencyHz);
    $('arrayDimensions').textContent=definition.ris.rows+' × '+definition.ris.columns+' cells';
    $('arraySize').textContent=definition.ris.sizeM.map(v=>v.toFixed(3)).join(' × ')+' m panel';
    $('arraySpacing').textContent=(299792458/definition.frequencyHz/2*1000).toFixed(3)+' mm spacing (λ/2)';
    $('sceneAssumptions').replaceChildren(...definition.assumptions.map(text=>{const item=document.createElement('li');item.textContent=text;return item;}));
    $('selectedObject').textContent='Metasurface · ('+coordinate(current.positionM)+') m · facing '+current.yawDeg.toFixed(1)+'°';
    if($('baselineModel'))$('baselineModel').value=request.baselineModel||'native_specular_v1';
    if($('reflectionDepth'))$('reflectionDepth').value=String(request.maxReflectionDepth??2);
    if($('mechanismSummary'))$('mechanismSummary').textContent=request.gridStepM+' m receiver grid';
  }
  function placementMessage() {
    const node=$('placementValidity');
    node.dataset.state=!checks.valid?'invalid':checks.eligible?'valid':'ineligible';
    node.textContent=!checks.valid?'Invalid placement: '+checks.reason:
      checks.eligible?'Placement OK (±'+definition.ris.angleLimitDeg+'°)':
      'No focused route: '+checks.reason;
  }
  function renderPhase() {
    const design=window.MetaClawHousePhase.design(definition);
    window.__housePhaseDesign=design;viewer.setPhaseProfile(design);
    const canvas=$('phaseCanvas'),ctx=canvas.getContext('2d');
    canvas.width=design.cols*8;canvas.height=design.rows*8;
    design.phaseWrappedRad.forEach((row,r)=>row.forEach((phase,c)=>{
      ctx.fillStyle='hsl('+(phase/(2*Math.PI)*360)+', 75%, 53%)';ctx.fillRect(c*8,r*8,8,8);
    }));
    $('phaseAngles').textContent='Incidence '+design.incidentAngleDeg.toFixed(1)+'° · reflection '+design.reflectionAngleDeg.toFixed(1)+'°';
    $('phaseState').textContent=request.phaseDesign==='closed_form_focus_v1'?'Closed-form focus':'Retained job · older phase method';
    // No qualified unit-cell library is linked to this scene: the realization is
    // explicitly ideal. A quantized or measured state is never implied here.
    const realization=window.MetaClawHousePhase.realize(design);
    window.__housePhaseRealization=realization;
    if($('phaseRealization')){$('phaseRealization').textContent=realization.state===window.MetaClawHousePhase.IDEAL_STATE?'Ideal cells':realization.label;$('phaseRealization').dataset.state=realization.state;}
  }
  function configureCase() {
    $('sceneCase').value=caseId;$('caseTitle').textContent=selectedCase.title;document.title='MetaClaw · '+selectedCase.title;
    if(!outdoor)return;
    $('caseSubtitle').textContent='Sixteen city blocks. A low-band transmitter. A corner-mounted metasurface redirects the signal into a side street.';
    $('sceneHeading').textContent='The city';$('sceneDescription').textContent='';$('sceneDescription').hidden=true;
    $('geometryFact').textContent='16 solid buildings · 80 × 40 m blocks · 20 m streets';$('layoutAssumptions').textContent='Building envelopes are solid RF obstacles.';
    $('operatingFrequency').replaceChildren(Object.assign(document.createElement('option'),{value:'900000000',textContent:'900 MHz · low band'}));
    if($('baselineModel'))$('baselineModel').replaceChildren(Object.assign(document.createElement('option'),{value:'native_specular_v1',textContent:'Native specular reflections'}));
    $('legendTx').textContent='Low-band TX';$('legendUe').textContent='Street UE';$('txName').textContent='Low-band transmitter';$('txLocation').textContent='East–west street · height 8 m';$('ueLocation').textContent='Side street · height 1.5 m';
    $('viewPlan').textContent='Street plan';$('sceneLoading').textContent='Building the city…';
    $('houseCanvas').setAttribute('aria-label','3D city with16 blocks, transmitter, street UE and corner metasurface. Drag to rotate, scroll to zoom, right-drag to pan.');
    $('wallMode').value='full';
  }
  function setDraft(next,{dirty=true,updateViewer=true}={}) {
    const normalized=normalizedRequest(next), effective=config().deriveDefinition(baseDefinition,normalized);
    if(dirty)invalidate();
    request=normalized;definition=effective;checks=config().getPlacementChecks(effective);fieldsDirty=false;
    if(updateViewer)viewer.setDefinition(definition);
    updateFields();placementMessage();preview();renderPhase();saveDraft();renderAvailability();
    window.__houseDraft=clone(request);
  }
  function inputPose() {
    const raw=['risX','risY','risZ','risYaw'].map(id=>$(id).value.trim());
    if(raw.some(value=>value===''))throw new Error('Enter all three coordinates and a facing angle.');
    const values=raw.map(Number);if(!values.every(Number.isFinite))throw new Error('Coordinates and facing angle must be finite numbers.');
    return {positionM:values.slice(0,3),yawDeg:values[3]};
  }
  function applyInputs() {
    try {setDraft(newRequest(Number($('operatingFrequency').value),inputPose()));}
    catch(error){fieldsDirty=true;$('placementValidity').dataset.state='invalid';$('placementValidity').textContent=error.message;buttons();}
  }
  function movePreview(placement) {
    try {setDraft(newRequest(definition.frequencyHz,placement),{updateViewer:false});}
    catch(error){invalidate('Invalid RIS position: '+error.message);fieldsDirty=true;buttons();}
  }
  function coverage() {
    const mode=$('coverageMode').value;
    if(!admitted||mode==='off'){viewer.setCoverage(null);$('coverageLegend').hidden=true;return;}
    const record=mode==='baseline'?admitted.baseline:admitted.metasurface;
    if(!record){viewer.setCoverage(null);$('coverageLegend').hidden=true;return;}
    const powers=[admitted.baseline,admitted.metasurface].filter(Boolean).flatMap(item=>item.receivedPowerDbm).filter(Number.isFinite);
    const minDbm=powers.length?Math.min(...powers):-100, maxDbm=powers.length?Math.max(minDbm+.01,...powers):-35;
    viewer.setCoverage({positionsM:result.scene.receiversM,powersDbm:record.receivedPowerDbm,minDbm,maxDbm});
    $('coverageRange').textContent=powers.length?'Shared scale: '+minDbm.toFixed(1)+' to '+maxDbm.toFixed(1)+' dBm':'No resolved native paths';$('coverageLegend').hidden=false;
  }
  function nativeSummary(record,type) {
    const paths=record.targetPaths.paths.filter(path=>type==='ris'?path.type==='ris':path.type!=='ris');
    if(type!=='ris'&&paths.length&&paths.every(path=>path.type==='transmission')){
      const walls=paths[0].wallSegments?.length||0;
      return {paths,label:walls+' wall penetration'+(walls===1?'':'s')+' (analytical)'};
    }
    const counts=[...new Set(paths.map(path=>path.bounceCount))].sort((a,b)=>a-b);
    return {paths,label:counts.length?counts.join(' / ')+' '+(type==='ris'?'surface':'wall')+' reflection'+(counts.length!==1||counts[0]!==1?'s':''):'No resolved route'};
  }
  async function showResult(data,expectedRequest=jobRequest) {
    const expectedJob=job?.id, expectedSolver=jobSolverId, expectedRevision=jobRevision;
    const sourceFormat=sources.resultFormat(data);
    const source=sourceFormat===sources.YAML?{definition:baseDefinition,hash:geometryHash}:await retainedSource();
    if(job?.id!==expectedJob || jobSolverId!==expectedSolver || jobRevision!==expectedRevision)return false;
    if(!same(source.definition,baseDefinition))throw new Error('Historical result geometry differs from the current editable source.');
    const verified=solvers().validateResult(jobSolverId,data,expectedRequest,source.definition,source.hash,sourceFormat);
    if(jobSolverId!==solverId || jobRevision!==revision || fieldsDirty || !same(expectedRequest,request)) {
      $('houseProgress').textContent='Solve completed for a previous configuration. Current draft is unsolved; run a new comparison.';
      return false;
    }
    admitted=verified;result=data;
    const before=admitted.baseline,after=admitted.metasurface;
    if(after?.phaseDesign?.method==='closed_form_focus_v1') {
      window.__housePhaseDesign=clone(after.phaseDesign);
      $('phaseState').textContent='Solved focus · global offset '+after.phaseDesign.globalOffsetRad.toFixed(4)+' rad (in download)';
    }
    const a=nativeSummary(before,'specular'),b=after?nativeSummary(after,'ris'):{paths:[],label:'No eligible surface candidate'};
    viewer.setPaths({baseline:a.paths,metasurface:b.paths,native:true});
    $('baselineBounces').textContent=a.label;$('metasurfaceBounces').textContent=b.label;
    const penetration=data.evidenceModel==='native_los_plus_analytical_wall_and_ris';
    const hybrid=penetration||data.evidenceModel==='native_rt_plus_ideal_scalar_aperture';
    $('baselineDetail').textContent=penetration?a.paths.length+' analytical wall-penetration path'+(a.paths.length===1?'':'s')+' to '+selectedCase.zone+' UE (no native reflections)':a.paths.length+' displayed native paths to '+selectedCase.zone+' UE';
    $('metasurfaceDetail').textContent=after?b.paths.length+' displayed '+(hybrid?'analytical aperture contributions':'native cell contributions'):(data.candidates[0]?.status||'Placement not evaluated').replaceAll('_',' ');
    $('pathEvidenceLabel').textContent='Solved · '+solverLabel()+(penetration?' · analytical walls and surface':hybrid?' · analytical surface':'')+' · '+frequencyLabel(definition.frequencyHz);
    $('houseResults').hidden=false;$('nativeBaseline').textContent=fmt(before.objectiveDbm);
    $('nativeMetasurface').textContent=after?fmt(after.objectiveDbm):'Placement ineligible';$('nativeGain').textContent=after?delta(before.objectiveDbm,after.objectiveDbm):'Not comparable';
    const summary=(name,record)=>{
      const bath=record.zoneStatistics.targetZone||record.zoneStatistics.bathroom,grid=record.zoneStatistics.fullGrid;
      return name+': '+selectedCase.zone+' '+bath.reachableSampleCount+'/'+bath.sampleCount+' reachable, reachable mean '+fmt(bath.meanReachablePowerDbm)+'. Full grid '+grid.reachableSampleCount+'/'+grid.sampleCount+' reachable, reachable mean '+fmt(grid.meanReachablePowerDbm)+'.';
    };
    const statistics=[summary('Without surface',before)];
    if(after){
      statistics.push(summary('With surface',after));
      const common=before.receivedPowerDbm.flatMap((power,i)=>power!==null&&after.receivedPowerDbm[i]!==null?[after.receivedPowerDbm[i]-power]:[]);
      const newly=before.receivedPowerDbm.filter((power,i)=>power===null&&after.receivedPowerDbm[i]!==null).length,lost=before.receivedPowerDbm.filter((power,i)=>power!==null&&after.receivedPowerDbm[i]===null).length;
      statistics.push('Across '+common.length+' common reachable samples: mean change '+(common.length?delta(0,common.reduce((a,b)=>a+b,0)/common.length):'unavailable')+'. '+newly+' newly reachable; '+lost+' lost.');
    }
    $('nativeBest').textContent=admitted.best.id==='baseline'?'Best: without surface':'Best: with surface';$('nativeBest').hidden=false;
    const solvedDepth=data.scene?.solver?.maxReflectionDepth;
    statistics.push('Solved mechanisms: '+baselineLabel(expectedRequest.baselineModel)+(penetration?' (analytical slab model, native LOS visibility audited)':'')+' · reflection depth '+solvedDepth+' · '+expectedRequest.gridStepM+' m grid · '+(window.__housePhaseRealization?.state==='ideal_continuous_phase_unit_amplitude'?'ideal continuous-phase, unit-amplitude array':window.__housePhaseRealization?.label||'ideal array')+'.');
    $('nativeGridSummary').replaceChildren(...statistics.map(text=>{const p=document.createElement('span');p.textContent=text;p.style.display='block';p.style.marginBottom='8px';return p;}));$('nativeGridDetails').hidden=false;
    $('coverageMode').disabled=false;$('downloadHouse').disabled=false;routeVisibility();coverage();window.__houseResult=result;updateUrl(job.id);return true;
  }
  async function poll(identifier=job?.id) {
    clearTimeout(timer);if(!identifier)return;const backend=jobSolverId;
    try{
      const returned=await json('/jobs/'+encodeURIComponent(identifier),{},backend);
      if(job?.id!==identifier||jobSolverId!==backend)return;
      job=checkedJob(returned,backend,identifier);const progress=job.progress||{};
      $('houseProgress').textContent=(progress.stage||job.status).replaceAll('_',' ')+' · '+(progress.elapsedSeconds||0).toFixed(1)+' s'+(jobRevision!==revision?' · solving previous placement':'');
      if(job.status==='completed'){
        const data=await json('/jobs/'+encodeURIComponent(identifier)+'/result',{},backend);
        if(job?.id!==identifier||jobSolverId!==backend)return;
        if(await showResult(data))$('houseProgress').textContent='Done in '+result.timing.totalSeconds.toFixed(1)+' s';
      }else if(job.status==='failed')throw new Error(job.error||'Native house job failed');
      buttons();if(active())timer=setTimeout(()=>poll(identifier),1200);else await checkConnection();
    }catch(error){if(job?.id!==identifier||jobSolverId!==backend)return;ready=false;buttons();$('houseProgress').textContent='Native result unavailable: '+error.message;}
  }
  async function start() {
    if(!solverCatalog||!ready||active()||submitting||fieldsDirty||!checks.valid)return;
    if(request.phaseDesign!=='closed_form_focus_v1'||request.angleLimitDeg!==60)setDraft(newRequest(definition.frequencyHz,pose()));
    if(!ready)return;
    submitting=true;ready=false;buttons();clearTimeout(timer);
    clearResult();preview();$('houseProgress').textContent='Submitting current placement at '+frequencyLabel(definition.frequencyHz)+'…';
    const submitted=clone(request),submittedRevision=revision,backend=solverId;
    try {
      const returned=await json('/jobs',{method:'POST',body:globalThis.MetaClawYaml.serialize(submitted)},backend);
      job=checkedJob(returned,backend);jobRequest=submitted;jobRevision=submittedRevision;jobSolverId=backend;saveJob();submitting=false;buttons();await poll();
    }catch(error){submitting=false;$('houseProgress').textContent='Job submission failed: '+error.message;await checkConnection();}
  }
  async function restoreJob(id,{adopt=false,savedRequest=null,backend=solverId}={}) {
    try {
      const restored=checkedJob(await json('/jobs/'+encodeURIComponent(id),{},backend),backend,id);
      const restoredRequest=normalizedRequest(restored.request||savedRequest);
      job=restored;jobRequest=restoredRequest;jobSolverId=backend;
      if(adopt)setDraft(restoredRequest,{dirty:false});
      jobRevision=backend===solverId&&same(restoredRequest,request)?revision:-1;
      await poll(id);
    }catch(error){$('houseProgress').textContent='Previous native result unavailable: '+error.message;}
  }
  async function init() {
    if(!selectedCase)throw new Error('Unknown coverage case. Choose house_reference or city_reference.');
    configureCase();
    const currentSource=await loadSource(sources.YAML);
    geometryHash=currentSource.hash;baseDefinition=currentSource.definition;
    request=newRequest();
    let restoredDraft=false;
    // A saved draft or linked job below takes precedence over the runtime default.
    try {
      const savedJob=globalThis.MetaClawYaml.parse(localStorage.getItem(storageKey));
      if(savedJob?.id && await storedSourceMatches(savedJob))solverId=solvers().get(savedJob.solverId||'sionna').id;
      else {
      const defaultsResponse=await fetch('/api/runtime/setup',{signal:AbortSignal.timeout(5000)});
      if(defaultsResponse.ok){const defaults=globalThis.MetaClawYaml.parse(await defaultsResponse.text());const configured=defaults.tools?.find(tool=>tool.id==='ris')?.solver;if(configured)solverId=solvers().get(configured).id;}
      }
    } catch (_) { /* Older runtimes retain the existing Sionna default. */ }
    try {const saved=globalThis.MetaClawYaml.parse(localStorage.getItem(draftKey));if(await storedSourceMatches(saved)){request=normalizedRequest(saved.request);solverId=solvers().get(saved.solverId||'sionna').id;restoredDraft=true;}} catch (_) {}
    const linkedParams=new URLSearchParams(window.location.search),linked=linkedParams.get('job');
    if(!linked&&!restoredDraft)request={...request,phaseDesign:'closed_form_focus_v1',angleLimitDeg:60};
    if(linked||linkedParams.has('solver'))solverId=solvers().get(linkedParams.get('solver')||'sionna').id;
    definition=config().deriveDefinition(baseDefinition,request);checks=config().getPlacementChecks(definition);
    viewer=window.MetaClawHouseViewer.create({canvas:$('houseCanvas'),container:$('houseViewport'),definition,
      onSelect:selected=>{$('selectedObject').textContent=selected.label+' · ('+coordinate(selected.positionM)+') m';},
      onRisPreview:movePreview,onRisChange:placement=>{movePreview(placement);saveDraft();}});
    window.__houseViewer=viewer;window.__houseDraft=clone(request);$('sceneLoading').hidden=true;
    $('houseDimensions').textContent=definition.roomSizeM[0]+' × '+definition.roomSizeM[1]+' m';$('houseHeight').textContent=outdoor?'24–51 m buildings':definition.roomSizeM[2]+' m full wall height';
    $('floorArea').textContent=(definition.roomSizeM[0]*definition.roomSizeM[1]).toFixed(1)+' m²';
    $('routerPosition').textContent=coordinate(definition.transmitter.positionM);$('uePosition').textContent=coordinate(definition.receiver.positionM);
    updateFields();placementMessage();preview();renderPhase();
    if(outdoor)viewer.setWallMode('full');
    $('sceneCase').addEventListener('change',()=>{if(active()||submitting){$('sceneCase').value=caseId;return;}saveDraft();const url=new URL(window.location.href);url.searchParams.set('case',$('sceneCase').value);url.searchParams.set('solver',solverId);url.searchParams.delete('job');window.location.assign(url.href);});
    for(const [id,kind] of [['focusRouter','router'],['focusUe','ue'],['focusRis','metasurface']])$(id).addEventListener('click',()=>viewer.focus(kind));
    function view(mode){viewer.setView(mode);$('viewPerspective').setAttribute('aria-pressed',String(mode==='perspective'));$('viewPlan').setAttribute('aria-pressed',String(mode==='plan'));}
    $('viewPerspective').addEventListener('click',()=>view('perspective'));$('viewPlan').addEventListener('click',()=>view('plan'));$('resetCamera').addEventListener('click',()=>view('perspective'));
    $('wallMode').addEventListener('change',()=>{viewer.setWallMode($('wallMode').value);});
    $('showLabels').addEventListener('change',()=>viewer.setVisible('labels',$('showLabels').checked));
    $('pathMode').addEventListener('change',routeVisibility);$('coverageMode').addEventListener('change',coverage);
    $('editRis').addEventListener('click',()=>{editing=!editing;viewer.setEditing(editing);$('editRis').setAttribute('aria-pressed',String(editing));$('editRis').textContent=editing?'Finish moving RIS':'Move RIS in 3D';$('risDragHint').hidden=!editing;});
    $('applyRis').addEventListener('click',applyInputs);
    for(const id of ['risX','risY','risZ','risYaw'])$(id).addEventListener('input',()=>{fieldsDirty=true;invalidate('');preview();$('placementValidity').textContent='Apply position to update';});
    $('operatingFrequency').addEventListener('change',applyInputs);
    $('resetRis').addEventListener('click',()=>setDraft(newRequest(Number($('operatingFrequency').value))));
    $('downloadPhase').addEventListener('click',()=>{if(fieldsDirty||!window.__housePhaseDesign)return;const url=URL.createObjectURL(new Blob([globalThis.MetaClawYaml.serialize({...window.__housePhaseDesign,realization:window.__housePhaseRealization||null},null,2)],{type:'application/yaml'}));const anchor=document.createElement('a');anchor.href=url;anchor.download=caseId+'-phase-design.yaml';anchor.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
    for(const id of ['baselineModel','reflectionDepth'])if($(id))$(id).addEventListener('change',()=>{try{setDraft(newRequest(definition.frequencyHz,pose()));}catch(error){invalidate('Unsupported mechanism selection: '+error.message);buttons();}});
    $('checkHouseSolver').addEventListener('click',async()=>{
      if(!solverCatalog&&!await loadCatalog(false))return;
      await checkConnection();
      if(job)await poll();
      else if(deferredRestore&&availability){const restore=deferredRestore;deferredRestore=null;await restore();}
    });
    $('runHouse').addEventListener('click',start);
    $('coverageSolver').addEventListener('change',selectSolver);
    $('cancelHouse').addEventListener('click',async()=>{if(!active())return;try{await json('/jobs/'+encodeURIComponent(job.id)+'/cancel',{method:'POST',body:'{}'},jobSolverId);await poll();}catch(error){$('houseProgress').textContent=error.message;}});
    $('downloadHouse').addEventListener('click',()=>{
      if(!result)return;const url=URL.createObjectURL(new Blob([globalThis.MetaClawYaml.serialize(result,null,2)],{type:'application/yaml'}));
      const anchor=document.createElement('a');anchor.href=url;anchor.download='house-native-'+job.id+'.yaml';document.body.append(anchor);anchor.click();anchor.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
    async function restoreInitial() {
      if(linked&&/^[a-f0-9]{32}$/.test(linked))await restoreJob(linked,{adopt:true});
      else {
        try {const saved=globalThis.MetaClawYaml.parse(localStorage.getItem(storageKey));if(await storedSourceMatches(saved)&&(saved.solverId||'sionna')===solverId&&/^[a-f0-9]{32}$/.test(saved.id))await restoreJob(saved.id,{savedRequest:saved.request,backend:solverId});} catch (_) {}
      }
    }
    // Opening the page is not a visitor action: an unreachable runtime defers the
    // saved-job restore to the next Check connection instead of reporting an error.
    deferredRestore=restoreInitial;
    if(!await loadCatalog(true))return;
    await checkConnection(true);
    if(!availability)return;
    deferredRestore=null;await restoreInitial();
  }
  init().catch(error=>{$('sceneLoading').hidden=false;$('sceneLoading').textContent='3D scene could not start: '+error.message;$('houseSolverStatus').textContent='Scene geometry must load before a solve';});
})();
