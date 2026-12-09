const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const html = fs.readFileSync(path.join(__dirname, '../templates/smith_chart.html'), 'utf8');
const handling = html.split('// ---- File handling ----')[1].split('// ---- Hover tooltips ----')[0];

function fixture() {
  const elements = new Map();
  const readers = [], pending = [], plotted = [];
  function element(id) {
    if (!elements.has(id)) elements.set(id, { handlers: {}, textContent: '', clicks: 0,
      addEventListener(name, fn) { this.handlers[name] = fn; }, click() { this.clicks++; },
      classList: { add() {}, remove() {} }, replaceChildren() {} });
    return elements.get(id);
  }
  const context = vm.createContext({ document: {getElementById: element}, AbortController,
    FileReader: class { constructor() {readers.push(this);} readAsText() {} },
    fetch(url, options) { return new Promise(resolve => pending.push({url, options, resolve})); },
    drawSmithGrid() {}, plotSmithData(svg, value) {plotted.push(value);}, plotSParam() {}, updateInfo() {}, smithDataGlobal: {} });
  vm.runInContext(handling, context);
  function select(name) { vm.runInContext(`handleFile({name:${JSON.stringify(name)}})`, context); }
  return {element, readers, pending, plotted, select};
}
const tick = () => new Promise(resolve => setImmediate(resolve));

test('upload control has an accessible name and Enter/Space activation', () => {
  assert.match(html, /id="uploadArea"[^>]*role="button"[^>]*tabindex="0"[^>]*aria-label="Open Touchstone file"/);
  const f = fixture(); let prevented = 0;
  for (const key of ['Enter', ' ', 'Escape']) f.element('uploadArea').handlers.keydown({key, preventDefault() {prevented++;}});
  assert.equal(f.element('fileInput').clicks, 2);
  assert.equal(prevented, 2);
});

test('late parsing response cannot replace the newly selected file result', async () => {
  const f = fixture();
  f.select('first.s1p'); f.readers[0].result='first'; f.readers[0].onload();
  f.select('second.s1p'); f.readers[1].result='second'; f.readers[1].onload();
  assert.equal(f.pending[0].options.signal.aborted, true);
  f.pending[1].resolve({json: async () => ({success:true,result:{file:'second',summary:{}}})});
  await tick();
  f.pending[0].resolve({json: async () => ({success:true,result:{file:'first',summary:{}}})});
  await tick();
  assert.deepEqual(f.plotted.map(x => x.file), ['second']);
  assert.equal(f.element('uploadStatus').textContent, 'Loaded second.s1p');
});

test('superseded reads are ignored and current parse failures remain visible', async () => {
  const f = fixture();
  f.select('first.s1p'); f.select('second.s1p');
  f.readers[0].result='first'; f.readers[0].onload(); assert.equal(f.pending.length, 0);
  f.readers[1].result='second'; f.readers[1].onload();
  f.pending[0].resolve({json: async () => ({success:false,error:'Invalid header'})});
  await tick();
  assert.match(f.element('uploadStatus').textContent, /Parse error: Invalid header/);
  assert.equal(f.plotted.length, 0);
});
