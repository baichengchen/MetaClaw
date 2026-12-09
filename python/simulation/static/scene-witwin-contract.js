/* Independent admission for native Channel paths + analytical ideal aperture. */
(function(root){
  'use strict';
  const C=299792458,HASH=/^[0-9a-f]{64}$/;
  const fail=m=>{throw new Error('WiTwin coverage result rejected: '+m);};
  const check=(ok,m)=>{if(!ok)fail(m);};
  const finite=v=>typeof v==='number'&&Number.isFinite(v);
  const same = globalThis.MetaClawYaml.equal;
  const near=(a,b,absolute=1e-8,relative=1e-7)=>finite(a)&&finite(b)&&Math.abs(a-b)<=absolute+relative*Math.max(Math.abs(a),Math.abs(b));
  const nullable=(a,b)=>a===null||b===null?a===b:near(a,b);
  const vector=v=>Array.isArray(v)&&v.length===3&&v.every(finite);
  const complex=v=>Array.isArray(v)&&v.length===2&&v.every(finite);
  const add=(a,b)=>[a[0]+b[0],a[1]+b[1]];
  const mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]];
  const scale=(a,s)=>[a[0]*s,a[1]*s];
  const magnitude=a=>Math.hypot(...a);
  const sum=values=>values.reduce(add,[0,0]);
  const phase=p=>[Math.cos(p),Math.sin(p)];
  const closeComplex=(a,b)=>complex(a)&&complex(b)&&a.every((v,i)=>near(v,b[i],1e-15,2e-6));
  const distance=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
  const closePoint=(a,b,tolerance=3e-5)=>vector(a)&&vector(b)&&distance(a,b)<=tolerance;
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  const cosine=(cell,n,p)=>dot(p.map((v,i)=>v-cell[i]),n)/distance(cell,p);
  const difference=(a,b)=>a===null||b===null?null:b-a;
  const recursiveNear=(a,b)=>Array.isArray(a)||Array.isArray(b)?Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((v,i)=>recursiveNear(v,b[i])):finite(a)||finite(b)?near(a,b,1e-6,1e-10):a&&typeof a==='object'||b&&typeof b==='object'?a&&b&&same(Object.keys(a).sort(),Object.keys(b).sort())&&Object.keys(a).every(k=>recursiveNear(a[k],b[k])):a===b;

  function validateResult(result,request,base,geometryHash,sourceFormat){
    const configuration=root.MetaClawHouseConfiguration,phaseModule=root.MetaClawHousePhase;
    check(configuration&&phaseModule,'missing shared geometry/phase contract');
    const outdoor=base?.environment==='outdoor',preset=outdoor?'city_reference':'house_reference';
    check(base&&(outdoor?base.schema==='metaclaw.coverage-scene/1':base.schema==='metaclaw.house-scene/1'),'unknown scene source');
    check(HASH.test(geometryHash)&&request?.scenePreset===preset&&request.maxCandidates===1&&request.phaseDesign==='closed_form_focus_v1','invalid scene/phase request');
    check((outdoor?[10,20]:[.5,1]).includes(request.gridStepM),'receiver spacing');
    check((outdoor?[900e6]:[5.8e9,60e9]).includes(request.frequencyHz)&&(outdoor?[60]:[45,60]).includes(request.angleLimitDeg),'frequency/angle domain');
    check(Object.keys(request).every(k=>['scenePreset','gridStepM','maxCandidates','frequencyHz','risPlacement','angleLimitDeg','phaseDesign','baselineModel','maxReflectionDepth'].includes(k)),'unknown request field');
    const baselineModel=request.baselineModel??'native_specular_v1',reflectionDepth=request.maxReflectionDepth??2;
    check(['native_specular_v1','wall_penetration_v1'].includes(baselineModel)&&[1,2,3].includes(reflectionDepth)&&!(outdoor&&baselineModel==='wall_penetration_v1'),'baseline model / depth domain');
    const penetration=baselineModel==='wall_penetration_v1';
    const penetrationModule=root.MetaClawWallPenetration||(typeof require==='function'?require('./scene-house-penetration.js'):null);
    check(!penetration||penetrationModule,'missing wall-penetration contract');
    const definition=configuration.deriveDefinition(base,request),boxes=configuration.geometryBoxes(definition);
    const flatBoxes=boxes.map(box=>box.boundsM.flat());
    function clear(a,b){
      const dx=b[0]-a[0],dy=b[1]-a[1],dz=b[2]-a[2],length=Math.hypot(dx,dy,dz),epsilon=1e-6/length;
      if(length<=2e-6)return false;
      const deltas=[dx,dy,dz];
      for(const box of flatBoxes){
        let low=epsilon,high=1-epsilon,miss=false;
        for(let axis=0;axis<3;axis++){
          const delta=deltas[axis],minimum=box[2*axis],maximum=box[2*axis+1],origin=a[axis];
          if(Math.abs(delta)<1e-14){if(origin<minimum||origin>maximum){miss=true;break;}}
          else{const first=(minimum-origin)/delta,second=(maximum-origin)/delta;low=Math.max(low,Math.min(first,second));high=Math.min(high,Math.max(first,second));if(high<low){miss=true;break;}}
        }
        if(!miss&&high>=low)return false;
      }
      return true;
    }
    check(result?.schema==='metaclaw.witwin-ris-result/1'&&result.solverId==='witwin-rayd'&&result.status==='completed'&&same(result.request,request),'job/engine identity');
    check(result.evidenceModel===(penetration?'native_los_plus_analytical_wall_and_ris':'native_rt_plus_ideal_scalar_aperture'),'unsupported evidence model');
    const evidence=result.evidence;
    check(evidence?.nativeExecution===true&&evidence.nativeLegTracing===true&&evidence.nativeProgrammableRis===false&&evidence.idealAnalyticalRis===true,'native/hybrid evidence boundary');
    if(penetration)check(evidence.nativeBaseline===false&&evidence.analyticalWallPenetration===true&&evidence.nativeWallTransmission===false&&evidence.nativeLosVisibility===true,'penetration evidence boundary');
    else check(evidence.nativeBaseline===true&&evidence.analyticalWallPenetration===undefined,'native baseline evidence boundary');
    for(const key of ['hardwareRISValidation','unitCellResponseImported','reflectionDepthConvergence','spatialGridConvergence','measuredRoomValidation'])check(evidence[key]===false,'unsupported validation claim');
    const solver=result.scene?.solver;
    // Retained 2026-09-09 results predate the explicit baselineModel key; absent means the native specular baseline.
    check(solver&&(solver.baselineModel??'native_specular_v1')===baselineModel&&solver.los===true&&solver.diffraction===false&&solver.scattering===false,'declared solver mechanisms');
    check(penetration?(solver.maxReflectionDepth===0&&solver.reflection===false&&solver.transmission==='analytical_wall_penetration_v1'):(solver.maxReflectionDepth===reflectionDepth&&solver.reflection===true&&solver.transmission===false),'declared reflection depth / transmission');
    const identity=result.native;
    check(identity?.solverId==='witwin-rayd'&&identity.engine==='WiTwin Channel / RayD'&&same(identity.versions,{'witwin-channel':'0.5.0','witwin':'0.4.0','rayd-torch':'0.8.0'})&&/^2\.10\.0(?:\+|$)/.test(identity.torch)&&identity.cuda==='12.8','native package identity');
    check(identity.nativeExtensionSha256&&Object.keys(identity.nativeExtensionSha256).length>=2&&Object.values(identity.nativeExtensionSha256).every(v=>HASH.test(v)),'missing native extension hashes');
    const sources=root.MetaClawCoverageSource || (typeof require==='function' ? require('./scene-coverage-source.js') : null);
    check(sources,'missing coverage source contract');
    const binding=result.binding,sourceName=sources.boundFile(result,preset,sourceFormat);
    check(binding&&['inputSha256','effectiveDefinitionSha256'].every(k=>HASH.test(binding[k]))&&binding.geometrySourceSha256===geometryHash&&binding.baseGeometrySha256===geometryHash&&binding.sourceSha256?.[sourceName]===geometryHash,'source/input binding');
    for(const name of ['native.py','worker.py','aperture.py','house_scene.py','house_configuration.py','ris_phase.py',...(penetration?['wall_penetration.py']:[])])check(HASH.test(binding.sourceSha256[name]),'missing solver source hash '+name);
    const scene=result.scene;
    check(scene?.schema==='metaclaw.witwin-coverage-scene/1'&&scene.scenePreset===preset&&scene.sourceSchema===definition.schema&&scene.sourceSha256===geometryHash&&scene.geometrySha256===geometryHash&&scene.baseGeometrySha256===geometryHash&&scene.effectiveDefinitionSha256===binding.effectiveDefinitionSha256,'scene binding');
    check(configuration.definitionsMatch(scene.houseDefinition,definition),'effective geometry differs from requested source');
    check(scene.frequencyHz===definition.frequencyHz&&same(scene.transmitter,definition.transmitter)&&same(scene.receiver,definition.receiver),'frequency or endpoint mismatch');
    const tx=definition.transmitter.positionM,ue=definition.receiver.positionM,receivers=[];
    const step=request.gridStepM,[width,depth]=definition.roomSizeM,origin=outdoor?step/2:.5;
    const cols=outdoor?Math.floor(width/step):Math.floor((width-1)/step)+1,rows=outdoor?Math.floor(depth/step):Math.floor((depth-1)/step)+1;
    for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
      const p=[origin+x*step,origin+y*step,ue[2]];
      if(!boxes.some(box=>p.every((v,i)=>box.boundsM[i][0]-1e-6<=v&&v<=box.boundsM[i][1]+1e-6)))receivers.push(p);
    }
    if(!receivers.some(p=>same(p,ue)))receivers.push(ue.slice());
    const target=receivers.findIndex(p=>same(p,ue));
    check(same(scene.receiversM,receivers)&&scene.targetReceiverIndex===target&&scene.ueReceiverIndex===target&&same(scene.objectiveReceiverIndices,[target]),'receiver order or objective mismatch');
    const zoneBounds=outdoor?definition.targetZone.boundsM:definition.rooms.find(r=>r.id==='bathroom').boundsM;
    const zone=receivers.flatMap((p,i)=>zoneBounds.every(([lo,hi],axis)=>lo<p[axis]&&p[axis]<hi)?[i]:[]);
    check(same(scene.bathroomReceiverIndices,zone),'zone receiver membership');
    check(result.materialsAtFrequencyHz===definition.frequencyHz,'material frequency');
    const materialNames=[...new Set([...definition.walls,...definition.volumes].filter(v=>v.rfGeometry!==false).map(v=>v.material).concat(outdoor?['city_ground']:['itu_concrete','itu_plasterboard']))].sort();
    check(same(Object.keys(result.materials||{}).sort(),materialNames),'material inventory');
    for(const name of materialNames){
      let expected=definition.materials?.[name];
      if(!expected){const table={itu_concrete:[5.24,.0462,.7822],itu_plasterboard:[2.73,.0085,.9395],itu_wood:[1.99,.0047,1.0718]},v=table[name];check(v,'unknown material');expected={relativePermittivity:v[0],conductivitySPerM:v[1]*(definition.frequencyHz/1e9)**v[2]};}
      check(near(result.materials[name].relativePermittivity,expected.relativePermittivity)&&near(result.materials[name].conductivitySPerM,expected.conductivitySPerM),'material response mismatch');
    }
    const audit=result.audit;
    check(audit?.schema==='metaclaw.witwin-aperture-audit/1'&&audit.coefficientSemantics==='unit_excitation_dimensionless_receiver_projection'&&audit.nativeLosPolarization==='vertical','missing coefficient audit');
    check(Array.isArray(audit.baselineCoefficients)&&audit.baselineCoefficients.length===receivers.length,'baseline audit dimensions');
    check(penetration?audit.baselineCoefficientsSource==='analytical_wall_penetration_v1':audit.baselineCoefficientsSource===undefined,'baseline coefficient provenance');
    let expectedPenetration=null;
    if(penetration){
      // Recompute the declared analytical baseline from the effective definition;
      // the result may only echo it, never a different or invented channel.
      expectedPenetration=penetrationModule.design(definition,receivers,{boxes});
      const wp=result.wallPenetration;
      check(wp?.schema===penetrationModule.SCHEMA&&wp.model===penetrationModule.MODEL&&wp.frequencyHz===definition.frequencyHz&&same(wp.transmitterM,tx)&&wp.receiverCount===receivers.length,'wall-penetration record identity');
      check(Array.isArray(wp.channel)&&wp.channel.length===receivers.length&&Array.isArray(wp.status)&&same(wp.status,expectedPenetration.status)&&Array.isArray(wp.excessLossDb)&&wp.excessLossDb.length===receivers.length,'wall-penetration status/dimensions');
      wp.channel.forEach((c,i)=>{check(closeComplex(c,expectedPenetration.channel[i])&&closeComplex(wp.freeSpaceChannel?.[i],expectedPenetration.freeSpaceChannel[i])&&nullable(wp.excessLossDb[i],expectedPenetration.excessLossDb[i]),'wall-penetration channel differs from the declared model at receiver '+i);});
      audit.baselineCoefficients.forEach((row,i)=>{check(expectedPenetration.status[i]==='clear'||expectedPenetration.status[i]==='penetration'?row.length===1&&closeComplex(row[0],expectedPenetration.channel[i]):row.length===0,'penetration baseline coefficient audit at receiver '+i);});
      check(same(Object.keys(wp.materials||{}).sort(),Object.keys(expectedPenetration.materials).sort())&&Object.keys(expectedPenetration.materials).every(name=>near(wp.materials[name].relativePermittivity,expectedPenetration.materials[name].relativePermittivity)&&near(wp.materials[name].conductivitySPerM,expectedPenetration.materials[name].conductivitySPerM)),'wall-penetration materials');
      const losAudit=wp.nativeLosAudit;
      check(losAudit?.schema==='metaclaw.penetration-native-los-audit/1'&&Number.isInteger(losAudit.comparedReceivers)&&losAudit.comparedReceivers>=0&&finite(losAudit.maxAmplitudeRelativeError)&&losAudit.maxAmplitudeRelativeError<=losAudit.amplitudeRelativeTolerance&&finite(losAudit.maxPhaseErrorRad)&&losAudit.amplitudeRelativeTolerance===1e-4&&losAudit.phaseAbsoluteToleranceRad===.002,'native LOS visibility audit');
    }
    const baselineChannels=audit.baselineCoefficients.map(row=>{check(Array.isArray(row)&&row.length<=20000&&row.every(complex),'invalid native baseline coefficient');return sum(row);});
    const baselineCounts=audit.baselineCoefficients.map(row=>row.length);
    function summary(powers,indices){const values=indices.map(i=>powers[i]).filter(v=>v!==null);return {receiverCount:indices.length,reachableReceiverCount:values.length,noPathReceiverCount:indices.length-values.length,minimumDbm:values.length?Math.min(...values):null,meanDbm:values.length?values.reduce((a,b)=>a+b,0)/values.length:null,maximumDbm:values.length?Math.max(...values):null};}
    function validateRecord(record,channels,counts,hybrid,analytical=false){
      check(record&&same(record.objectiveReceiverIndices,[target])&&record.weakReceiverCount===1&&finite(record.seconds)&&record.seconds>=0,'record identity');
      for(const field of ['channel','pathGainLinear','receivedPowerDbm','receiverStatus','validPathCounts'])check(Array.isArray(record[field])&&record[field].length===receivers.length,'record grid dimension');
      const powers=[];
      channels.forEach((channel,i)=>{
        const gain=magnitude(channel)**2,power=gain>0?definition.transmitter.powerDbm+10*Math.log10(gain):null;powers.push(power);
        check(closeComplex(record.channel[i],channel)&&near(record.pathGainLinear[i],gain,1e-24,3e-6)&&nullable(record.receivedPowerDbm[i],power)&&record.validPathCounts[i]===counts[i],'coefficient/power/count mismatch at receiver '+i);
        const expected=analytical?(counts[i]?'analytical_penetration':'no_analytical_path'):gain>0?(hybrid?'hybrid_path':'native_path'):counts[i]?(hybrid?'hybrid_zero_power':'native_zero_power'):'no_native_path';check(record.receiverStatus[i]===expected,'no-path status mismatch');
      });
      check(nullable(record.objectiveDbm,powers[target])&&near(record.objectiveGainLinear,magnitude(channels[target])**2,1e-24,3e-6),'target objective mismatch');
      for(const name of ['bathroom','weakZone','fullGrid'])check(recursiveNear(record.zoneStatistics?.[name],summary(powers,name==='fullGrid'?receivers.map((_,i)=>i):zone)),'zone statistics mismatch');
      return powers;
    }
    const baseline=result.baseline;check(baseline?.id==='baseline','baseline absent');validateRecord(baseline,baselineChannels,baselineCounts,false,penetration);
    function penetrationPaths(){
      const info=baseline.targetPaths,expected=expectedPenetration.paths[target];
      check(info?.schema==='metaclaw.analytical-penetration-paths/1'&&info.source==='analytical_wall_penetration_v1'&&info.receiverIndex===target&&info.totalValidPathCount===baselineCounts[target]&&info.displayedPathCount===baselineCounts[target]&&info.truncated===false&&Array.isArray(info.paths)&&info.paths.length===baselineCounts[target],'analytical path evidence count');
      for(const path of info.paths){
        check(path.type==='transmission'&&path.native===false&&path.source==='analytical_wall_penetration_v1'&&path.bounceCount===0&&same(path.pointsM,[tx,ue])&&path.status===expected.status,'analytical path identity');
        check(closeComplex(path.coefficientComplex,expectedPenetration.channel[target])&&near(path.pathGainLinear,magnitude(expectedPenetration.channel[target])**2,1e-24,3e-6)&&near(path.delaySeconds,distance(tx,ue)/C,1e-14,1e-7)&&nullable(path.excessLossDb,expected.excessLossDb),'analytical path coefficient/delay');
        check(Array.isArray(path.wallSegments)&&path.wallSegments.length===expected.wallSegments.length&&path.wallSegments.every((segment,k)=>segment.boxId===expected.wallSegments[k].boxId&&segment.material===expected.wallSegments[k].material&&near(segment.thicknessM,expected.wallSegments[k].thicknessM,1e-12,1e-12)&&near(segment.incidenceAngleDeg,expected.wallSegments[k].incidenceAngleDeg,1e-9,1e-9)&&closeComplex(segment.transmissionTeComplex,expected.wallSegments[k].transmissionTeComplex)&&closeComplex(segment.transmissionTmComplex,expected.wallSegments[k].transmissionTmComplex)),'analytical wall segments differ from the declared model');
      }
    }
    function baselinePaths(){
      if(penetration)return penetrationPaths();
      const info=baseline.targetPaths;check(info?.schema==='metaclaw.witwin-native-paths/1'&&info.source==='WiTwin Channel / RayD native'&&info.receiverIndex===target&&info.totalValidPathCount===baselineCounts[target]&&info.displayedPathCount===Math.min(24,baselineCounts[target])&&info.truncated===(baselineCounts[target]>24)&&info.paths.length===info.displayedPathCount,'native path evidence count');
      const remaining=audit.baselineCoefficients[target].slice();
      for(const path of info.paths){
        check(path.native===true&&path.source==='WiTwin Channel / RayD native'&&['los','reflection'].includes(path.type)&&Number.isInteger(path.nativePathIndex)&&path.nativePathIndex>=0,'native path identity');
        check(Array.isArray(path.pointsM)&&path.pointsM.length===path.bounceCount+2&&path.bounceCount<=2&&closePoint(path.pointsM[0],tx)&&closePoint(path.pointsM.at(-1),ue),'native path endpoints');
        const match=remaining.findIndex(c=>closeComplex(c,path.coefficientComplex));check(match>=0,'native path coefficient not in target audit');remaining.splice(match,1);
        const length=path.pointsM.slice(1).reduce((s,p,i)=>s+distance(path.pointsM[i],p),0);
        check(near(path.delaySeconds,length/C,2e-12,2e-6)&&near(path.pathGainLinear,magnitude(path.coefficientComplex)**2,1e-24,2e-6),'path delay or gain');
        check(Array.isArray(path.objectIndices)&&path.objectIndices.length===path.bounceCount&&path.objectIndices.every(v=>Number.isInteger(v)&&v>=0)&&same(path.interactionTypes,Array(path.bounceCount).fill(1)),'native interaction identity');
        for(let i=1;i<path.pointsM.length;i++){
          const a=path.pointsM[i-1],b=path.pointsM[i],fraction=3e-5/distance(a,b);
          check(configuration.clearSegment(definition,a.map((v,k)=>v+(b[k]-v)*fraction),b.map((v,k)=>v+(a[k]-v)*fraction),boxes),'native path crosses solid geometry');
        }
        for(let i=1;i<path.pointsM.length-1;i++){
          const p=path.pointsM[i],prev=path.pointsM[i-1],next=path.pointsM[i+1];
          const incoming=p.map((v,a)=>(v-prev[a])/distance(p,prev)),outgoing=next.map((v,a)=>(v-p[a])/distance(p,next));
          check(boxes.some(box=>box.boundsM.some(([lo,hi],axis)=>(Math.abs(p[axis]-lo)<3e-5||Math.abs(p[axis]-hi)<3e-5)&&p.every((v,a)=>a===axis||box.boundsM[a][0]-3e-5<=v&&v<=box.boundsM[a][1]+3e-5)&&incoming.every((v,a)=>near(outgoing[a],a===axis?-v:v,2e-5,1e-6)))),'reflection law or surface mismatch');
        }
      }
    }
    baselinePaths();
    check(Array.isArray(result.candidates)&&result.candidates.length===1&&Array.isArray(audit.candidates),'candidate count');
    const candidate=result.candidates[0],site=definition.candidateSites[0];check(candidate.id==='candidate-001','candidate id');
    const checks=configuration.getPlacementChecks(definition,site),expectedPhase=phaseModule.design(definition,site),evaluated=[];
    if(candidate.status!=='evaluated'){
      check(['occluded','angle_ineligible'].includes(candidate.status)&&audit.candidates.length===0,'unsupported candidate rejection');
      check(candidate.status==='angle_ineligible'?!checks.withinAngleLimit:!checks.clear,'candidate rejection differs from geometry');
      check(Object.keys(expectedPhase).every(k=>recursiveNear(candidate.phaseDesign?.[k],expectedPhase[k])),'rejected phase design mismatch');
    }else{
      check(checks.clear&&checks.withinAngleLimit&&candidate.apertureModel==='ideal_reciprocal_projected_scalar_aperture_v1'&&same(candidate.risSizeM,definition.ris.sizeM),'candidate physical eligibility');
      check(closePoint(candidate.placement?.positionM,site.positionM,1e-10)&&recursiveNear(candidate.placement.normal,site.normal)&&recursiveNear(candidate.placement.orientationRad,site.orientationRad),'placement mismatch');
      check(Object.keys(expectedPhase).every(k=>recursiveNear(candidate.phaseDesign?.[k],expectedPhase[k])),'closed-form phase design differs');
      check(audit.candidates.length===1&&audit.candidates[0].candidateId===candidate.id&&audit.candidates[0].source==='native_channel_los_coefficients','native leg audit identity');
      const legs=audit.candidates[0],cells=expectedPhase.cellPositionsM.flat(),phases=expectedPhase.phaseProfileRad[0].flat(),normal=site.normal,cutoff=Math.cos(definition.ris.angleLimitDeg*Math.PI/180);
      check(legs.incidentCoefficients.length===cells.length&&legs.outgoingCoefficients.length===receivers.length&&legs.incidentCoefficients.every(c=>c===null||complex(c)),'incident audit dimensions');
      const incidentCos=cells.map(cell=>cosine(cell,normal,tx));
      function validateLos(value,a,b){
        if(value===null)return;
        const r=distance(a,b),wavelength=C/definition.frequencyHz,vertical=(b[2]-a[2])/r;
        const expected=wavelength/(4*Math.PI*r)*(1-vertical*vertical);
        check(near(magnitude(value),expected,1e-12,1e-4),'native LOS coefficient normalization');
        if(expected>1e-12){const angle=-2*Math.PI*r/wavelength,delta=Math.atan2(value[1],value[0])-angle;
          // Native kernels store metre geometry and phase in float32. The
          // bound covers eight distance ulps propagated through k*r.
          const tolerance=.002+2*Math.PI*r/wavelength*8*2**-23;
          check(Math.abs(Math.atan2(Math.sin(delta),Math.cos(delta)))<=tolerance,'native LOS carrier phase');}
      }
      legs.incidentCoefficients.forEach((value,i)=>validateLos(value,tx,cells[i]));
      const rawChannels=[],counts=[],targetContributions=[];
      receivers.forEach((rx,r)=>{
        const row=legs.outgoingCoefficients[r];check(Array.isArray(row)&&row.length===cells.length&&row.every(c=>c===null||complex(c)),'outgoing audit dimensions');
        let channel=[0,0],count=baselineCounts[r];
        cells.forEach((cell,c)=>{
          const incoming=legs.incidentCoefficients[c],outgoing=row[c],co=cosine(cell,normal,rx);
          validateLos(outgoing,cell,rx);
          // Null is the actual native LOS no-path marker. Geometric consistency
          // is checked independently; no ray or coefficient is invented here.
          if(r===0)check((incoming!==null)===clear(tx,cell),'incident native visibility differs');
          check((outgoing!==null)===clear(cell,rx),'outgoing native visibility differs');
          const accepted=incoming!==null&&outgoing!==null&&magnitude(incoming)>0&&magnitude(outgoing)>0&&incidentCos[c]>=cutoff-1e-12&&co>=cutoff-1e-12;
          let value=[0,0];
          if(accepted){
            check(distance(cell,tx)>=C/definition.frequencyHz/2&&distance(cell,rx)>=C/definition.frequencyHz/2,'cell near-field exclusion');
            // A_cell=(lambda/2)^2 so 4*pi*A_cell/lambda^2 = pi.
            value=scale(mul(mul(incoming,outgoing),phase(phases[c])),Math.PI*Math.sqrt(Math.max(0,Math.min(1,incidentCos[c]*co))));
            channel=add(channel,value);count++;
          }
          if(r===target)targetContributions.push({cell:c,value,accepted});
        });
        rawChannels.push(channel);counts.push(count);
      });
      const a=baselineChannels[target],b=rawChannels[target],offset=magnitude(a)===0||magnitude(b)===0?0:Math.atan2(a[1],a[0])-Math.atan2(b[1],b[0]);
      check(near(candidate.phaseOffsetRad,offset,1e-6)&&near(candidate.phaseDesign.globalOffsetRad,offset,1e-6),'global phase is not target-aligned');
      const risChannels=rawChannels.map(c=>mul(c,phase(offset))),channels=risChannels.map((c,i)=>add(c,baselineChannels[i]));
      check(candidate.componentChannels?.nonRis?.every((c,i)=>closeComplex(c,baselineChannels[i]))&&candidate.componentChannels.nonRis.length===receivers.length&&candidate.componentChannels.ris?.length===receivers.length&&candidate.componentChannels.ris.every((c,i)=>closeComplex(c,risChannels[i])),'component channel mismatch');
      validateRecord(candidate,channels,counts,true);
      const info=candidate.targetPaths,risPaths=info?.paths?.filter(p=>p.type==='ris'),expectedCells=targetContributions.filter(v=>v.accepted).sort((a,b)=>magnitude(b.value)-magnitude(a.value));
      check(info?.schema==='metaclaw.witwin-hybrid-paths/1'&&info.source==='native_rt_plus_ideal_scalar_aperture'&&info.receiverIndex===target&&info.totalValidPathCount===counts[target]&&info.displayedPathCount===baseline.targetPaths.paths.length+Math.min(24,expectedCells.length)&&info.paths.length===info.displayedPathCount,'hybrid path count');
      check(same(info.paths.filter(p=>p.type!=='ris'),baseline.targetPaths.paths)&&risPaths.length===Math.min(24,expectedCells.length),'hybrid baseline preserved');
      const seen=new Set();
      for(const path of risPaths){
        const c=path.cellIndex,entry=targetContributions[c];check(Number.isInteger(c)&&entry?.accepted&&!seen.has(c),'RIS cell identity');seen.add(c);
        const value=mul(entry.value,phase(offset));
        check(path.native===false&&path.source==='ideal_aperture_composition_of_native_los_legs'&&path.incidentNativeReceiverIndex===c&&path.outgoingNativeTransmitterIndex===c&&path.bounceCount===1,'hybrid evidence mislabeled');
        check(same(path.pointsM,[tx,cells[c],ue])&&closeComplex(path.coefficientComplex,value)&&near(path.pathGainLinear,magnitude(value)**2,1e-24,3e-6)&&near(path.delaySeconds,(distance(tx,cells[c])+distance(cells[c],ue))/C,1e-14,1e-7),'RIS path coefficient/geometry binding');
      }
      check(nullable(candidate.improvementDb,difference(baseline.objectiveDbm,candidate.objectiveDbm)),'candidate improvement');evaluated.push(candidate);
    }
    const best=evaluated.length&&evaluated[0].objectiveGainLinear>baseline.objectiveGainLinear?evaluated[0]:baseline;
    check(same(result.best,best)&&nullable(result.improvementDb,difference(baseline.objectiveDbm,best.objectiveDbm)),'winner/control mismatch');
    check(same(result.pathEvidence?.baseline,baseline.targetPaths.paths)&&same(result.pathEvidence?.metasurface,best.targetPaths.paths),'display path mismatch');
    check(result.receiverImprovementDb?.length===receivers.length&&result.receiverImprovementDb.every((v,i)=>nullable(v,difference(baseline.receivedPowerDbm[i],best.receivedPowerDbm[i]))),'grid improvement mismatch');
    const newly=[],lost=[];receivers.forEach((_,i)=>{if(baseline.receivedPowerDbm[i]===null&&best.receivedPowerDbm[i]!==null)newly.push(i);if(baseline.receivedPowerDbm[i]!==null&&best.receivedPowerDbm[i]===null)lost.push(i);});
    check(same(result.newlyReachableReceiverIndices,newly)&&same(result.lostReceiverIndices,lost),'reachability mismatch');
    check(finite(result.timing?.totalSeconds)&&result.timing.totalSeconds>=0,'timing absent');
    return {baseline,best,metasurface:evaluated[0]||null};
  }
  const api={validateResult};root.MetaClawWiTwinContract=api;
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
})(typeof window!=='undefined'?window:globalThis);
