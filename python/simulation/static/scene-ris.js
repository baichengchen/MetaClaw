if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Native-only conference-room RIS UI; receiver powers are recomputed from complex channels. */
(function () {
  'use strict';
  const api='/api/scene/native-ris';
  const $=id=>document.getElementById(id);
  const node=(tag,text)=>{const n=document.createElement(tag);n.textContent=String(text);return n;};
  const finite=x=>typeof x==='number'&&Number.isFinite(x);
  function close(a,b,tolerance=1e-7){return finite(a)&&finite(b)&&Math.abs(a-b)<=tolerance*Math.max(1,Math.abs(a),Math.abs(b));}
  function sameJsonData(a,b){
    if(a===b)return true;
    if(!a||!b||typeof a!=='object'||typeof b!=='object'||Array.isArray(a)!==Array.isArray(b))return false;
    const keys=Object.keys(a);
    return keys.length===Object.keys(b).length&&keys.every(key=>Object.hasOwn(b,key)&&sameJsonData(a[key],b[key]));
  }
  function sampledGeometry(request){
    const positions=[];for(let y=.5;y<=7.5;y+=request.gridStepM)for(let x=.5;x<=5.5;x+=request.gridStepM)positions.push([x,y,1]);
    const blocked=target=>{let lo=0,hi=1;const tx=[3,4,2.8],bounds=[[4.15,4.25],[1,7],[0,2.2]];for(let axis=0;axis<3;axis++){const d=target[axis]-tx[axis],[a,b]=bounds[axis];if(d===0){if(tx[axis]<a||tx[axis]>b)return false;}else{const pair=[(a-tx[axis])/d,(b-tx[axis])/d].sort((x,y)=>x-y);lo=Math.max(lo,pair[0]);hi=Math.min(hi,pair[1]);}}return lo<hi&&hi>0&&lo<1;};
    const indices=positions.map((_,i)=>i).filter(i=>request.scenePreset!=='partition_shadow'||blocked(positions[i]));
    return {positions,indices};
  }
  function validateRecord(record,count,expectedIndices) {
    if (!record || record.channel?.length!==count || record.pathGainLinear?.length!==count || record.receivedPowerDbm?.length!==count) throw new Error('Incomplete native receiver arrays');
    const dbm=record.channel.map((z,i)=>{
      if(!Array.isArray(z)||z.length!==2||!z.every(finite))throw new Error('Nonfinite native complex channel');
      const gain=z[0]*z[0]+z[1]*z[1];
      if(!(gain>0)||!finite(record.pathGainLinear[i])||Math.abs(gain-record.pathGainLinear[i])>1e-10*gain||!close(20+10*Math.log10(gain),record.receivedPowerDbm[i]))throw new Error('Native channel/power mismatch');
      return 20+10*Math.log10(gain);
    });
    const indices=record.objectiveReceiverIndices??Array.from({length:count},(_,i)=>i);
    if(!Array.isArray(indices)||!indices.length||new Set(indices).size!==indices.length||indices.some(i=>!Number.isInteger(i)||i<0||i>=count)||(expectedIndices&&globalThis.MetaClawYaml.serialize(indices)!==globalThis.MetaClawYaml.serialize(expectedIndices)))throw new Error('Native objective receiver region changed');
    const weak=Math.max(1,Math.ceil(indices.length*.1)),objective=indices.map(i=>dbm[i]).sort((a,b)=>a-b).slice(0,weak).reduce((a,b)=>a+b,0)/weak;
    if(record.weakReceiverCount!==weak||!close(objective,record.objectiveDbm))throw new Error('Native coverage objective mismatch');
    if(record.placement) {
      const p=record.placement;
      function angle(target){
        if(![p.positionM,p.normal,target].every(v=>Array.isArray(v)&&v.length===3&&v.every(finite)))throw new Error('Invalid RIS direction geometry');
        const d=target.map((v,i)=>v-p.positionM[i]),norm=Math.hypot(...p.normal);
        if(!close(norm,1)||Math.hypot(...d)===0)throw new Error('Invalid RIS surface normal');
        return Math.acos(Math.max(-1,Math.min(1,d.reduce((s,v,i)=>s+v*p.normal[i],0)/Math.hypot(...d))))*180/Math.PI;
      }
      const incidence=angle([3,4,2.8]),outgoing=angle(p.focusM);
      if(incidence>45||outgoing>45||!close(incidence,p.incidenceAngleDeg)||!close(outgoing,p.outgoingFocusAngleDeg))throw new Error('RIS steering angle outside the declared limit or inconsistent with geometry');
    }
    return record;
  }
  function validateResult(result,request) {
    if(result?.schema!=='metaclaw.sionna-ris-result/1'||result.status!=='completed'||result.native?.variant!=='llvm_ad_rgb'||result.native?.versions?.sionna!=='0.19.2'||result.evidence?.nativeExecution!==true)throw new Error('Missing native Sionna RIS evidence');
    if(result.scene?.frequencyHz!==60e9||result.request?.gridStepM!==request.gridStepM||result.request?.maxCandidates!==request.maxCandidates)throw new Error('Native result belongs to a different request');
    if((result.request.scenePreset??'open_room')!==(request.scenePreset??'open_room'))throw new Error('Native room preset changed');
    if(!Array.isArray(result.candidates)||result.candidates.length!==request.maxCandidates||new Set(result.candidates.map(x=>x.id)).size!==request.maxCandidates)throw new Error('Incomplete native candidate enumeration');
    const count=result.scene.receiversM.length;
    const expected=sampledGeometry(request);
    if(globalThis.MetaClawYaml.serialize(result.scene.receiversM)!==globalThis.MetaClawYaml.serialize(expected.positions))throw new Error('Native result receiver geometry changed');
    const records=[validateRecord(result.baseline,count,expected.indices),...result.candidates.filter(x=>x.status==='evaluated').map(x=>validateRecord(x,count,expected.indices))];
    const best=records.reduce((a,b)=>b.objectiveDbm>a.objectiveDbm?b:a);
    if(!sameJsonData(best,result.best)||!close(best.objectiveDbm-result.baseline.objectiveDbm,result.improvementDb))throw new Error('Best placement is not the best evaluated result');
    // Render and download the validated winning record, including its channels and placement.
    return {...result,best};
  }
  window.MetaClawNativeRIS=Object.freeze({validateRecord,validateResult});
  if(!$('risStart'))return;
  let current=null,timer=null,request=null,result=null;
  const active=()=>current&&['queued','running'].includes(current.status);
  async function json(path,options={}){
    const response=await fetch(api+path,{...options,headers:{'Content-Type':'application/yaml'},signal:AbortSignal.timeout(15000)});
    const data=globalThis.MetaClawYaml.parse(await response.text());if(!response.ok)throw new Error(data.error||`Runtime returned ${response.status}`);return data;
  }
  function svg(tag,attributes,text){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attributes))n.setAttribute(k,String(v));if(text!==undefined)n.textContent=text;return n;}
  function draw(record,positions,step,chartId='risMap',scaleBounds=null){
    const chart=$(chartId);chart.replaceChildren();const px=x=>40+x*75,py=y=>645-y*75;
    chart.append(svg('rect',{x:40,y:45,width:450,height:600,fill:'#f1f5f9',stroke:'#64748b','stroke-width':3}));
    chart.append(svg('rect',{x:px(1),y:py(5),width:300,height:150,fill:'#b78b60','fill-opacity':.35,stroke:'#8d663f'}));
    chart.append(svg('text',{x:px(3),y:py(4),'text-anchor':'middle',fill:'#5c422b','font-size':14},'4 × 2 m table'));
    if(request?.scenePreset==='partition_shadow'||(!request&&$('risPreset').value==='partition_shadow'))chart.append(svg('rect',{x:px(4.15),y:py(7),width:7.5,height:450,fill:'#475569',stroke:'#111827'}));
    if(record){
      const values=record.receivedPowerDbm,low=scaleBounds?.[0]??Math.min(...values),high=scaleBounds?.[1]??Math.max(...values);
      for(let i=0;i<positions.length;i++){
        const v=values[i],fraction=(v-low)/Math.max(.001,high-low),p=positions[i];
        const mark=svg('circle',{cx:px(p[0]),cy:py(p[1]),r:Math.min(16,step*18),fill:`hsl(${230-210*fraction} 75% 49%)`,stroke:'white','stroke-width':1});
        mark.append(svg('title',{},`Receiver ${i}: (${p[0]}, ${p[1]}, ${p[2]}) m · ${v.toFixed(3)} dBm`));chart.append(mark);
      }
      $('risScale').textContent=`Both maps use ${low.toFixed(2)} to ${high.toFixed(2)} dBm. Blue is weaker, red stronger. No interpolation between receiver samples.`;
      if(record.placement){const p=record.placement.positionM,f=record.placement.focusM;chart.append(svg('line',{x1:px(p[0]),y1:py(p[1]),x2:px(f[0]),y2:py(f[1]),stroke:'#08916f','stroke-dasharray':'5 4'}));chart.append(svg('rect',{x:px(p[0])-6,y:py(p[1])-6,width:12,height:12,fill:'#08916f'}));chart.append(svg('text',{x:px(p[0])+10,y:py(p[1])-10,'font-size':13,fill:'#065f46'},'RIS'));}
    }else $('risScale').textContent='Scene geometry only. Start the native solve to obtain receiver powers.';
    chart.append(svg('circle',{cx:px(3),cy:py(4),r:7,fill:'#111827',stroke:'white','stroke-width':2}));
    chart.append(svg('text',{x:px(3)+12,y:py(4)+20,'font-size':13},'TX · height 2.8 m'));
    chart.append(svg('text',{x:265,y:680,'text-anchor':'middle','font-size':14},'6 m · x'));
    chart.append(svg('text',{x:15,y:350,transform:'rotate(-90 15 350)','text-anchor':'middle','font-size':14},'8 m · y'));
  }
  function table(data){
    const tbody=$('risCandidates');tbody.replaceChildren();
    for(const r of [data.baseline,...data.candidates.filter(x=>x.status==='evaluated')]){
      const row=document.createElement('tr');
      const placement=r.placement;
      [r.id===data.best.id?'✓ '+r.id:r.id,placement?placement.positionM.map(x=>x.toFixed(2)).join(', '):'No RIS',placement?`${placement.incidenceAngleDeg.toFixed(1)}° / ${placement.outgoingFocusAngleDeg.toFixed(1)}°`:'—',r.objectiveDbm.toFixed(4),(r.objectiveDbm-data.baseline.objectiveDbm).toFixed(4),r.seconds.toFixed(3)].forEach(x=>row.append(node('td',x)));tbody.append(row);
    }
  }
  function comparison(before,after,positions,step){const all=[...before.receivedPowerDbm,...after.receivedPowerDbm],scale=[Math.min(...all),Math.max(...all)];draw(before,positions,step,'risBefore',scale);draw(after,positions,step,'risMap',scale);}
  async function refreshStatus(){
    try {const s=await json('/status');if(s.schema!=='metaclaw.sionna-ris-status/1')throw new Error('Unrecognized native RIS runtime');
      $('risAvailability').textContent=s.ready?`Native CPU solver ready · Sionna ${s.native.versions.sionna} · ${s.native.variant}`:(s.reason||'Native RIS runtime unavailable');
      $('risStart').disabled=!s.ready||Boolean(s.activeJobId)||active();
    }catch(e){$('risAvailability').textContent=e.message;$('risStart').disabled=true;}
  }
  async function poll(){
    try{
      current=await json('/jobs/'+current.id);const p=current.progress||{};
      $('risProgress').textContent=`${(p.stage||current.status).replaceAll('_',' ')} · ${(p.elapsedSeconds||0).toFixed(1)} s${p.candidateCount!==undefined?` · ${p.candidateCount}/${request.maxCandidates} candidates`:''}`;
      if(current.preview){const expected=sampledGeometry(request);validateRecord(current.preview.best,expected.positions.length,expected.indices);validateRecord(current.preview.baseline,expected.positions.length,expected.indices);
        comparison(current.preview.baseline,current.preview.best,expected.positions,request.gridStepM);$('risObjective').textContent=`Best received-power objective ${current.preview.best.objectiveDbm.toFixed(4)} dBm`;
      }
      if(current.status==='completed'){
        result=validateResult(await json('/jobs/'+current.id+'/result'),request);comparison(result.baseline,result.best,result.scene.receiversM,request.gridStepM);table(result);
        $('risObjective').textContent=`${result.best.id==='baseline'?'No RIS was better':'Best evaluated placement'} · ${request.scenePreset==='partition_shadow'?'shadow-zone ':''}weakest-decile mean ${result.best.objectiveDbm.toFixed(4)} dBm · improvement ${result.improvementDb.toFixed(4)} dB`;
        $('risDownload').disabled=false;
      }else if(current.status==='failed')throw new Error(current.error||'Native job failed');
      if(active())timer=setTimeout(poll,500);else{$('risCancel').disabled=true;refreshStatus();}
    }catch(e){$('risProgress').textContent=e.message;$('risCancel').disabled=true;$('risStart').disabled=false;}
  }
  $('risStart').addEventListener('click',async()=>{
    $('risStart').disabled=true;$('risDownload').disabled=true;result=null;clearTimeout(timer);
    request={gridStepM:Number($('risGrid').value),maxCandidates:Number($('risCount').value),scenePreset:$('risPreset').value};
    try{current=await json('/jobs',{method:'POST',body:globalThis.MetaClawYaml.serialize(request)});$('risCancel').disabled=false;await poll();}catch(e){$('risProgress').textContent=e.message;refreshStatus();}
  });
  $('risCancel').addEventListener('click',async()=>{if(!current)return;try{current=await json('/jobs/'+current.id+'/cancel',{method:'POST',body:'{}'});clearTimeout(timer);await poll();}catch(e){$('risProgress').textContent=e.message;}});
  $('risRefresh').addEventListener('click',refreshStatus);
  $('risDownload').addEventListener('click',()=>{if(!result)return;const u=URL.createObjectURL(new Blob([globalThis.MetaClawYaml.serialize(result,null,2)],{type:'application/yaml'}));const a=node('a','');a.href=u;a.download='native-ris-'+current.id+'.yaml';a.click();URL.revokeObjectURL(u);});
  $('risPreset').addEventListener('change',()=>{if(!active()){request=null;draw(null,[],1);draw(null,[],1,'risBefore');}});
  draw(null,[],1);draw(null,[],1,'risBefore');refreshStatus();
})();
