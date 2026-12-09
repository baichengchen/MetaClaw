if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Canonical HFSS jobs and native sampled traces; no analytical fallback. */
(function () {
  'use strict';
  async function json(url, body) {
    if (url === '/api/designs/unit-cell' && window.MetaClawUnitCellTransport) return window.MetaClawUnitCellTransport.build(body);
    if (url === '/api/simulations/run' && window.MetaClawUnitCellTransport) return window.MetaClawUnitCellTransport.native(body);
    const response = await fetch(url, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/yaml'}, body: globalThis.MetaClawYaml.serialize(body)});
    const data = globalThis.MetaClawYaml.parse(await response.text());
    if (!response.ok || data.success === false) throw new Error(data.error || data.message || `Request failed (${response.status})`);
    return data;
  }
  function showResult(host, result, label = 'Native job evidence') {
    const details = document.createElement('details');
    const summary = document.createElement('summary'); summary.textContent = label; details.append(summary);
    const pre = document.createElement('pre'); pre.style.cssText = 'white-space:pre-wrap;max-height:240px;overflow:auto';
    pre.textContent = globalThis.MetaClawYaml.serialize(result, null, 2); details.append(pre); host.append(details);
    evidenceBoxes.set(host, details);
  }
  const evidenceBoxes = new WeakMap();
  function plot(host, evidence) {
    const samples = evidence.samples;
    if (!Array.isArray(samples) || samples.length < 2 || samples.some(p => !Number.isFinite(p.frequencyHz) || !Number.isFinite(p.s11Db))) throw new Error('Native sampled trace is invalid');
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg'); svg.setAttribute('viewBox', '0 0 440 260'); svg.style.width = '100%'; svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Native HFSS sampled S11 in dB versus GHz');
    const x0 = samples[0].frequencyHz, x1 = samples.at(-1).frequencyHz;
    const y0 = Math.floor(Math.min(...samples.map(p => p.s11Db)) / 5) * 5 - 5, y1 = Math.max(0, Math.ceil(Math.max(...samples.map(p => p.s11Db)) / 5) * 5);
    function line(xa, ya, xb, yb, color) { const n = document.createElementNS(ns, 'line'); for (const [k,v] of Object.entries({x1:xa,y1:ya,x2:xb,y2:yb,stroke:color})) n.setAttribute(k,String(v)); svg.append(n); }
    function text(x,y,value) { const n=document.createElementNS(ns,'text');n.setAttribute('x',x);n.setAttribute('y',y);n.setAttribute('fill','currentColor');n.setAttribute('font-size','12');n.textContent=value;svg.append(n); }
    line(48,20,48,210,'currentColor'); line(48,210,425,210,'currentColor');
    text(4,25,`${y1} dB`); text(4,210,`${y0} dB`); text(45,235,`${(x0/1e9).toFixed(3)} GHz`); text(330,235,`${(x1/1e9).toFixed(3)} GHz`);
    const path=document.createElementNS(ns,'polyline');path.setAttribute('points',samples.map(p=>`${48+377*(p.frequencyHz-x0)/(x1-x0)},${210-190*(p.s11Db-y0)/(y1-y0)}`).join(' '));path.setAttribute('fill','none');path.setAttribute('stroke','#39a9ff');path.setAttribute('stroke-width','2');svg.append(path);host.append(svg);
    for (const p of samples) {const dot=document.createElementNS(ns,'circle');dot.setAttribute('cx',String(48+377*(p.frequencyHz-x0)/(x1-x0)));dot.setAttribute('cy',String(210-190*(p.s11Db-y0)/(y1-y0)));dot.setAttribute('r','2.5');dot.setAttribute('fill','#39a9ff');svg.append(dot);}
    const note=document.createElement('p');note.textContent=`${samples.length} HFSS samples`;host.append(note);
    // Convergence, validation and artifact identity stay one click away in the job evidence disclosure.
    const record=document.createElement('p');record.textContent=`Adaptive convergence verified: ${evidence.convergenceVerified}. Scientific specification validation: false. CSV SHA-256 ${evidence.provenance.artifact.sha256}`;record.style.overflowWrap='anywhere';
    let box=evidenceBoxes.get(host);
    if(!box || box.parentNode!==host){box=document.createElement('details');const summary=document.createElement('summary');summary.textContent='Native job evidence';box.append(summary);host.append(box);}
    box.append(record);
  }
  async function trace(jobId, host, isCurrent=()=>true) { const evidence=await json('/api/designs/native-s11/'+encodeURIComponent(jobId)); if(!isCurrent())throw new Error('Result is for an earlier geometry · rebuild to run again');plot(host,evidence);return evidence; }
  window.MetaClawNativeHfss = {showResult, trace};
  const panel=document.getElementById('unitCellPanel'); if (!panel) return;
  const status=document.getElementById('unitCellStatus'), run=document.getElementById('runUnitCell'), build=document.getElementById('buildUnitCell'), result=document.getElementById('unitCellResult');
  const runReason=document.getElementById('runUnitCellReason'), explain=text=>{if(runReason)runReason.textContent=text;};
  let prepared=null, running=false, generation=0;
  function invalidate() { prepared=null; generation++; run.disabled=true; explain(''); result.replaceChildren(); }
  panel.querySelectorAll('input').forEach(input=>input.addEventListener('input',()=>{input.removeAttribute?.('aria-invalid');invalidate();}));
  window.addEventListener('metaclaw:geometry-changed',invalidate);
  build.addEventListener('click',async()=>{
    if(running)return;
    invalidate();const token=generation;build.disabled=true;status.style.color='';status.setAttribute?.('role','status');status.textContent='Building…';
    const value=(id,label,numeric=true)=>{
      const input=document.getElementById(id), raw=input.value.trim();
      if(!raw || (numeric && !Number.isFinite(Number(raw)))) {
        input.setAttribute?.('aria-invalid','true');input.focus?.();
        throw new Error(`${label} is required${numeric?' and must be a finite number':''}. Correct the highlighted input.`);
      }
      return numeric?Number(raw):raw;
    };
    try{
      const data=await json('/api/designs/unit-cell',{frequency_ghz:value('ucFrequency','Frequency'),edge_lambda:value('ucEdge','Outer edge'),void_lambda:value('ucVoid','Void edge'),pitch_lambda:value('ucPitch','Period'),material_name:value('ucMaterial','Material name',false),eps_r:value('ucEr','Material permittivity'),loss_tangent:value('ucLoss','Material loss tangent'),sweep_points:value('ucSweepPoints','Sweep points')});
      if(token!==generation)return;
      window.renderGeometryIR(data.geometry_ir); prepared=data;
      const d=data.dimensions;
      status.textContent=`Outer ${d.edge_mm.toFixed(3)} · void ${d.void_mm.toFixed(3)} · wall ${d.wall_mm.toFixed(3)} · period ${d.pitch_mm.toFixed(3)} mm · ${data.request.sweep_points} frequencies` + (data.preview_only === true
        || !data.compatibility.compatible ? '' : ' · HFSS-compatible');
      run.disabled=!data.compatibility.compatible || Boolean(window.MetaClawUnitCellTransport && data.native_readiness?.native_ready !== true);
      const readiness=window.MetaClawUnitCellTransport && data.native_readiness?.native_ready !== true ? (data.native_readiness?.reasons || ['Native HFSS execution is not enabled']).join('; ') : '';
      explain(run.disabled ? readiness || data.compatibility.reason || 'Not HFSS-compatible' : '');
      result.replaceChildren();if(data.preview_only !== true)showResult(result,{request:data.request,dimensions:d,assumptions:data.assumptions,compatibility:data.compatibility},'Native preparation details');
    }catch(e){status.setAttribute?.('role','alert');status.style.color='#ff8b8b';status.textContent=e.message;}finally{build.disabled=false;}
  });
  run.addEventListener('click',async()=>{
    if(!prepared||running)return; const request=prepared.native_request, token=generation; running=true;run.disabled=true;explain('');build.disabled=true;result.replaceChildren();
    try{
      const queued=await json('/api/simulations/run',request);status.textContent='HFSS job queued';
      for(let i=0;i<1500;i++){
        await new Promise(resolve=>setTimeout(resolve,3000));const job=await json('/api/job/'+encodeURIComponent(queued.job_id));
        status.textContent=`HFSS ${job.status}: ${job.phase||''} ${job.phase_detail||''}`;
        if(['completed','success','succeeded','error','failed','cancelled'].includes(job.status)){
          window.MetaClawUnitCellTransport?.finished(queued.job_id,job.status);
          if(token!==generation){status.textContent='Result is for an earlier geometry · rebuild to run again';return;}
          showResult(result,job.result||job);try{const evidence=await trace(queued.job_id,result,()=>token===generation);status.textContent=`Native HFSS S11 · converged: ${evidence.convergenceVerified===true?'yes':'no'}`;}catch(e){status.textContent=`${job.error||job.result?.message||job.status}. ${e.message}`;}return;
        }
      }
      status.textContent='Stopped polling after 75 minutes; the native job is not automatically cancelled.';
    }catch(e){status.textContent=e.message;}finally{running=false;build.disabled=false;run.disabled=!prepared || Boolean(window.MetaClawUnitCellTransport && prepared.native_readiness?.native_ready !== true);}
  });
})();
