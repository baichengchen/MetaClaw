if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Deterministic RF results: display units and stated inputs; no generated RF. */
(function () {
  'use strict';
  const element = (tag, text) => { const node = document.createElement(tag); node.textContent = text; return node; };
  const pretty = value => typeof value === 'number' ? Number(value.toPrecision(7)).toLocaleString('en-US', {maximumFractionDigits:8}) : String(value);
  function resultView(result) {
    const box = document.createElement('div');
    if (result.status === 'needs_input') {
      box.append(element('p', result.message));
      if (result.example) box.append(element('p', 'Example: ' + result.example));
      return box;
    }
    if (result.calculator === 'grounded_coplanar_waveguide') {
      box.append(element('h3', `${pretty(result.Z0_ohm)} Ω · effective εr ${pretty(result.eps_eff)}`));
      const i = result.inputs;
      box.append(element('p', `Trace ${pretty(i.width_mm)} mm; gap ${pretty(i.gap_mm)} mm on each side; dielectric ${pretty(i.height_mm)} mm; εr ${pretty(i.eps_r)}.`));
      if (result.synthesis) box.append(element('p', `Solved ${result.synthesis.solve_for} for ${pretty(result.synthesis.target_ohm)} Ω. Impedance residual ${result.synthesis.residual_ohm.toExponential(2)} Ω.`));
      box.append(element('p', result.model));
    } else {
      const table = document.createElement('dl'); table.className = 'rf-results';
      for (const [key,value] of Object.entries(result)) {
        if (value === null || typeof value === 'object') continue;
        table.append(element('dt', key.replace(/_/g,' ')), element('dd', pretty(value)));
      }
      box.append(table);
    }
    const details=document.createElement('details');
    details.append(element('summary','Inputs, model limits, and full result'), element('pre',globalThis.MetaClawYaml.serialize(result,null,2)));
    box.append(details);
    return box;
  }
  window.MetaClawCalculator = Object.freeze({resultView});
  const form=document.getElementById('gcpwForm');
  if (!form) return;
  const mode=form.elements.mode, result=document.getElementById('gcpwResult');
  const button=form.querySelector('button[type=submit]');
  let revision=0;
  function invalidateResult() {
    revision++;
    result.replaceChildren();
    button.disabled=false;
  }
  function updateMode() {
    form.elements.width.disabled=mode.value==='width';
    form.elements.gap.disabled=mode.value==='gap';
    form.elements.target.disabled=mode.value==='analyze';
  }
  mode.addEventListener('change',updateMode); updateMode();
  form.addEventListener('input',invalidateResult);
  form.addEventListener('change',invalidateResult);
  form.addEventListener('submit',async event => {
    event.preventDefault();
    if (!form.reportValidity()) return;
    const requestRevision=++revision, requestMode=mode.value;
    const factor=form.elements.unit.value==='mil' ? .0254 : 1;
    const params={height_mm:Number(form.elements.height.value)*factor,eps_r:Number(form.elements.er.value)};
    if (!form.elements.width.disabled) params.width_mm=Number(form.elements.width.value)*factor;
    if (!form.elements.gap.disabled) params.gap_mm=Number(form.elements.gap.value)*factor;
    const synthesis=requestMode!=='analyze';
    if (synthesis) Object.assign(params,{target_ohm:Number(form.elements.target.value),solve_for:requestMode});
    button.disabled=true;
    result.replaceChildren(element('p','Calculating…'));
    try {
      const response=await fetch('/api/calc',{method:'POST',headers:{'Content-Type':'application/yaml'},body:globalThis.MetaClawYaml.serialize({calculator:synthesis?'grounded_coplanar_synthesis':'grounded_coplanar_waveguide',params})});
      const data=globalThis.MetaClawYaml.parse(await response.text());
      if (requestRevision!==revision) return;
      if (!response.ok || !data.success || !data.result) throw new Error(data.error || 'Calculation failed');
      result.replaceChildren(resultView(data.result));
      if (synthesis) form.elements[requestMode].value=(data.result.inputs[requestMode+'_mm']/factor).toPrecision(8);
    } catch (error) { if (requestRevision===revision) result.replaceChildren(element('p',error.message)); }
    finally { if (requestRevision===revision) button.disabled=false; }
  });
})();
