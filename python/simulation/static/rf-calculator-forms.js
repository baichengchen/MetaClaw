if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Typed calculator inputs from the runtime catalogue; model-assisted chat is optional. */
(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  const node = (tag, text = '') => { const el = document.createElement(tag); el.textContent = text; return el; };
  const form = byId('rfFixedForm');
  if (!form) return;
  const picker = byId('rfCalculatorSelect'), fields = byId('rfFields'), output = byId('rfFixedResult');
  const calculate = byId('rfFixedSubmit'), status = byId('rfCatalogueStatus'), refresh = byId('rfCatalogueRefresh');
  const noModel = 'Chat needs a local model or connected LM service. You can still use fixed input forms.';
  let definitions = [], readers = {}, revision = 0, catalogueRevision = 0, chatRevision = 0, chatPending = null;
  let chatContext = [];
  let lmConfigured = false;

  function invalidate() {
    revision++;
    output.replaceChildren();
    calculate.disabled = !picker.value;
    document.dispatchEvent(new CustomEvent('metaclaw:rf-clear'));
  }
  function labelFor(key, schema) { return (schema.title || key.replace(/_/g, ' ')) + (schema.unit ? ' (' + schema.unit + ')' : ''); }
  function field(key, schema, required, value, path) {
    const title = labelFor(key, schema);
    let enabled = true, needed = required;
    const type = Array.isArray(schema.type) ? schema.type.find(item => item !== 'null') : schema.type;
    value = value === undefined ? schema.default : value;
    let container, read, controls = [], outer;
    if (type === 'object') {
      container = node('fieldset'); container.append(node('legend', title));
      const group = node('div'); group.className = 'gcpw-fields';
      const children = Object.entries(schema.properties || {}).map(([name, child]) => {
        const built = field(name, child, (schema.required || []).includes(name), value && value[name], path + '.' + name);
        group.append(built.element); return [name, built];
      });
      container.append(group);
      read = () => Object.fromEntries(children.map(([name, child]) => [name, child.read()]).filter(([, result]) => result !== undefined));
      controls = [container];
    } else if (type === 'array') {
      container = node('fieldset'); container.append(node('legend', title));
      const rows = node('div'), add = node('button', 'Add ' + (key === 'stages' ? 'stage' : 'value'));
      add.type = 'button'; const entries = [];
      const update = () => {
        add.disabled = entries.length >= (schema.maxItems ?? 1000);
        entries.forEach(entry => { entry.remove.disabled = entries.length <= (schema.minItems || 0); });
      };
      const addRow = initial => {
        if (entries.length >= (schema.maxItems ?? 1000)) return;
        const row = node('div'); row.className = 'rf-array-row';
        const built = field(key === 'stages' ? 'Stage' : 'Value', schema.items || {}, true, initial, path + '[' + entries.length + ']');
        const remove = node('button', 'Remove'); remove.type = 'button';
        remove.setAttribute('aria-label', 'Remove ' + (key === 'stages' ? 'stage' : 'value'));
        const entry = {built, row, remove}; entries.push(entry);
        remove.addEventListener('click', () => {
          if (entries.length <= (schema.minItems || 0)) return;
          entries.splice(entries.indexOf(entry), 1); row.remove(); update(); invalidate();
        });
        row.append(built.element, remove); rows.append(row); update();
      };
      (Array.isArray(value) ? value : Array.from({length: schema.minItems || (required ? 1 : 0)}, () => undefined)).forEach(addRow);
      add.addEventListener('click', () => { addRow(undefined); invalidate(); });
      container.append(rows, add); controls = [container];
      if (Array.isArray(value) && value.length > 8) {
        outer = node('details'); outer.append(node('summary', title + ' · ' + value.length + ' values'), container);
      }
      read = () => {
        if (!entries.length && !needed) return undefined;
        if (entries.length < (schema.minItems || (needed ? 1 : 0))) throw new Error(title + ': add at least one row.');
        return entries.map(entry => entry.built.read());
      };
    } else {
      container = node('label'); container.append(node('span', title));
      const input = node(schema.enum ? 'select' : 'input');
      input.name = path; input.required = needed;
      if (schema.enum) {
        if (!needed && value === undefined) { const blank = node('option', 'Choose…'); blank.value = ''; input.append(blank); }
        schema.enum.forEach(item => { const option = node('option', String(item)); option.value = String(item); input.append(option); });
      } else {
        input.type = type === 'number' || type === 'integer' ? 'number' : 'text';
        if (input.type === 'number') {
          input.step = type === 'integer' ? '1' : 'any';
          if (schema.minimum !== undefined) input.min = String(schema.minimum);
          if (schema.maximum !== undefined) input.max = String(schema.maximum);
        }
      }
      if (value !== undefined && value !== null) input.value = String(value);
      if (schema.maxLength !== undefined) input.maxLength = schema.maxLength;
      if (!needed) input.setAttribute('data-optional', 'true');
      container.append(input); controls = [input];
      read = () => {
        const raw = input.value.trim();
        if (!raw) { if (needed) throw new Error(title + ' is required.'); return undefined; }
        const result = type === 'number' || type === 'integer' ? Number(raw) : raw;
        if ((type === 'number' || type === 'integer') && (!Number.isFinite(result) || (type === 'integer' && !Number.isInteger(result)))) throw new Error(title + ' must be a finite ' + type + '.');
        if (schema.minimum !== undefined && result < schema.minimum) throw new Error(title + ' must be at least ' + schema.minimum + '.');
        if (schema.maximum !== undefined && result > schema.maximum) throw new Error(title + ' must be at most ' + schema.maximum + '.');
        if (schema.exclusiveMinimum !== undefined && result <= schema.exclusiveMinimum) throw new Error(title + ' must be greater than ' + schema.exclusiveMinimum + '.');
        if (schema.exclusiveMaximum !== undefined && result >= schema.exclusiveMaximum) throw new Error(title + ' must be less than ' + schema.exclusiveMaximum + '.');
        if (schema.enum && !schema.enum.some(item => String(item) === raw)) throw new Error(title + ': choose a listed value.');
        return result;
      };
    }
    if (schema.description) { const hint = node('small', schema.description); container.append(hint); }
    return {element: outer || container, read: () => enabled ? read() : undefined, enable(on, requiredNow = required) {
      enabled = on; needed = requiredNow;
      controls.forEach(control => { control.disabled = !on; if (control.tagName !== 'FIELDSET') control.required = on && needed; });
    }};
  }
  function choose(id, useExample = false) {
    const definition = definitions.find(item => item.id === id);
    if (!definition) return;
    picker.value = id; invalidate(); fields.replaceChildren(); readers = {};
    byId('rfFixedTitle').textContent = definition.title;
    byId('rfFixedDescription').textContent = definition.description || '';
    const schema = definition.parameters;
    Object.entries(schema.properties || {}).forEach(([key, spec]) => {
      readers[key] = field(key, spec, (schema.required || []).includes(key), useExample ? definition.example?.[key] : undefined, key);
      fields.append(readers[key].element);
    });
    // Conversion calculators explicitly select one source quantity.
    if (schema.oneOf && schema.oneOf.every(branch => branch.required && branch.required.length === 1)) {
      const choices = schema.oneOf.map(branch => branch.required[0]).filter(key => readers[key]);
      if (choices.length === schema.oneOf.length) {
        const label = node('label', 'Input to convert'), select = node('select'); select.name = 'conversion_input';
        choices.forEach(key => { const option = node('option', labelFor(key, schema.properties[key])); option.value = key; select.append(option); });
        select.value = choices.find(key => schema.properties[key].default !== undefined) || choices[0];
        const update = () => { choices.forEach(key => readers[key].enable(key === select.value, true)); invalidate(); };
        select.addEventListener('change', update); label.append(select); fields.prepend(label); update();
      }
    }
    calculate.disabled = false;
  }
  picker.addEventListener('change', () => choose(picker.value));
  byId('rfLoadExample').addEventListener('click', () => choose(picker.value, true));
  form.addEventListener('input', invalidate); form.addEventListener('change', invalidate);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!picker.value || !form.reportValidity()) return;
    const requestRevision = ++revision, calculator = picker.value;
    let params;
    try { params = Object.fromEntries(Object.entries(readers).map(([key, reader]) => [key, reader.read()]).filter(([, value]) => value !== undefined)); }
    catch (error) { output.replaceChildren(node('p', error.message)); return; }
    calculate.disabled = true; output.replaceChildren(node('p', 'Calculating…'));
    try {
      const response = await fetch('/api/calc', {method: 'POST', headers: {'Content-Type': 'application/yaml'}, body: globalThis.MetaClawYaml.serialize({calculator, params})});
      const data = globalThis.MetaClawYaml.parse(await response.text());
      if (requestRevision !== revision) return;
      if (!response.ok || !data.success || !data.result) throw new Error(data.error || 'Calculation failed.');
      if (data.result.error) throw new Error(data.result.error);
      output.replaceChildren(window.MetaClawCalculator.resultView(data.result));
      document.dispatchEvent(new CustomEvent('metaclaw:rf-result', {detail: data.result}));
    } catch (error) { if (requestRevision === revision) output.replaceChildren(node('p', error.message)); }
    finally { if (requestRevision === revision) calculate.disabled = false; }
  });

  async function loadCatalogue() {
    const request = ++catalogueRevision; refresh.disabled = true; status.textContent = 'Loading calculators…';
    try {
      const response = await fetch('/api/calc', {method: 'POST', headers: {'Content-Type': 'application/yaml'}, body: '{}'});
      const data = globalThis.MetaClawYaml.parse(await response.text()), catalogue = data.definitions ? data : data.result;
      if (request !== catalogueRevision) return;
      if (!response.ok || !data.success || !Array.isArray(catalogue?.definitions)) throw new Error(data.error || 'The runtime did not provide its calculator forms. Refresh after updating the runtime.');
      definitions = catalogue.definitions.filter(item => !['grounded_coplanar_waveguide', 'grounded_coplanar_synthesis'].includes(item.id));
      const previous = picker.value; picker.replaceChildren(); byId('calcGrid').replaceChildren();
      definitions.forEach(definition => {
        const option = node('option', definition.title); option.value = definition.id; picker.append(option);
        const card = node('button'); card.type = 'button'; card.className = 'calc-card'; card.dataset.calculator = definition.id;
        card.append(node('h3', definition.title), node('p', definition.description || ''));
        card.addEventListener('click', () => { choose(definition.id); byId('rfFixedPanel').scrollIntoView({behavior: 'smooth', block: 'start'}); picker.focus(); });
        byId('calcGrid').append(card);
      });
      picker.disabled = !definitions.length;
      if (definitions.length) choose(definitions.some(item => item.id === previous) ? previous : definitions[0].id);
      status.textContent = definitions.length + ' fixed input calculators ready. No model is needed for these forms.';
      const lm = catalogue.lm || data.lm || {};
      lmConfigured = lm.configured === true;
      byId('rfChatStatus').textContent = lmConfigured ? 'Chat uses ' + (lm.model || lm.provider || 'your configured model') + ' to choose a calculator and interpret inputs.' : noModel;
    } catch (error) { if (request === catalogueRevision) { status.textContent = error.message; byId('rfChatStatus').textContent = noModel; } }
    finally { if (request === catalogueRevision) refresh.disabled = false; }
  }
  refresh.addEventListener('click', loadCatalogue);
  function addMessage(type, content) {
    const message = node('div'); message.className = 'msg ' + type;
    if (content && typeof content === 'object' && content.nodeType) message.append(content); else message.textContent = String(content || '');
    const messages = byId('chatMessages'); messages.append(message); messages.scrollTop = messages.scrollHeight; return message;
  }
  const chatInput = byId('chatInput'), send = byId('sendBtn');
  chatInput.maxLength = 2000;
  byId('rfChatClear').addEventListener('click', () => {
    chatRevision++; chatContext = []; chatPending = null; send.disabled = false; chatInput.value = '';
    byId('chatMessages').replaceChildren(); addMessage('bot', lmConfigured ? 'Enter a new calculation with quantities and units.' : noModel);
  });
  chatInput.addEventListener('input', () => {
    chatRevision++; send.disabled = false;
    if (chatPending) { chatPending.textContent = 'Input changed. Send the updated request when ready.'; chatPending = null; }
  });
  async function sendChat() {
    const query = chatInput.value.trim(); if (!query) return;
    if (!lmConfigured) { chatContext = []; addMessage('bot', noModel); return; }
    const request = ++chatRevision; addMessage('user', query);
    const pending = addMessage('bot', 'Interpreting inputs…'); chatPending = pending; send.disabled = true;
    try {
      const response = await fetch('/api/calc', {method:'POST', headers:{'Content-Type':'application/yaml'}, body:globalThis.MetaClawYaml.serialize({query, context: chatContext})});
      const data = globalThis.MetaClawYaml.parse(await response.text()); if (request !== chatRevision) return;
      if (!response.ok || !data.success || !data.result) throw new Error(data.error || 'Chat request failed.');
      const result = data.result;
      if (result.status === 'needs_model') { chatContext = []; lmConfigured = false; byId('rfChatStatus').textContent = noModel; pending.textContent = result.message || noModel; }
      else if (result.status === 'needs_input') {
        pending.textContent = result.message || 'Provide the missing quantities with their units.';
        chatContext = [...chatContext, {role: 'user', content: query.slice(0, 1000)}, {role: 'assistant', content: pending.textContent.slice(0, 1000)}].slice(-6);
        while (chatContext.reduce((total, message) => total + message.content.length, 0) > 2000) chatContext.shift();
      }
      else { chatContext = []; pending.replaceChildren(window.MetaClawCalculator.resultView(result)); document.dispatchEvent(new CustomEvent('metaclaw:rf-result', {detail: result})); }
    } catch (error) { if (request === chatRevision) { pending.textContent = error.message; pending.className = 'msg err'; } }
    finally { if (request === chatRevision) { send.disabled = false; chatPending = null; } }
  }
  send.addEventListener('click', sendChat);
  chatInput.addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendChat(); } });
  byId('quickExamples').addEventListener('click', event => {
    const button = event.target.closest('button[data-q]'); if (!button) return;
    chatInput.value = button.dataset.q; chatInput.dispatchEvent(new Event('input', {bubbles: true})); chatInput.focus();
  });
  loadCatalogue();
})();
