"""Run shipped calculator JS against DOM primitives; API transport is controlled.

These tests check request/result ownership, not layout or RF numerical accuracy.
"""
from pathlib import Path
import shutil
import subprocess

import pytest


HERE = Path(__file__).resolve().parent


HARNESS = r"""
const fs = require('node:fs');
const assert = require('node:assert/strict');
const codecPath = require('node:path').join(require('node:path').dirname(process.argv[1]),'yaml-data.js');
new Function('module',fs.readFileSync(codecPath,'utf8'))(undefined);
const Yaml = globalThis.MetaClawYaml;
class Element extends EventTarget {
  constructor(value='') { super(); this.value=value; this.disabled=false; this.children=[]; this._text=''; }
  set textContent(value) { this._text=String(value); this.children=[]; }
  get textContent() { return this._text + this.children.map(child=>child.textContent).join(''); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text=''; this.children=children; }
}
const form=new Element(), output=new Element(), button=new Element();
form.elements=Object.fromEntries(Object.entries({mode:'analyze',unit:'mm',width:'1.5',gap:'0.3',height:'1.6',er:'4.4',target:'50'}).map(([name,value])=>[name,new Element(value)]));
form.querySelector=()=>button;
form.reportValidity=()=>true;
const document={createElement:()=>new Element(),getElementById:id=>id==='gcpwForm'?form:output};
const calls=[], pending=[];
const fetch=async(url,options)=>{assert.equal(options.headers['Content-Type'],'application/yaml');calls.push(Yaml.parse(options.body));return new Promise((resolve,reject)=>pending.push({resolve,reject}));};
new Function('window','document','fetch','module',fs.readFileSync(process.argv[1],'utf8'))({},document,fetch,undefined);
const edit=(name,value,event='input')=>{form.elements[name].value=String(value);if(name==='mode')form.elements.mode.dispatchEvent(new Event('change'));form.dispatchEvent(new Event(event));};
const submit=()=>form.dispatchEvent(new Event('submit',{cancelable:true}));
const response=(inputs,mode)=>({success:true,result:{calculator:'grounded_coplanar_waveguide',Z0_ohm:51.25,eps_eff:2.8,inputs,model:'quasi-static',...(mode?{synthesis:{solve_for:mode,target_ohm:50,residual_ohm:1e-7}}:{})}});
const resolve=async(index,data,ok=true)=>{pending[index].resolve({ok,text:async()=>Yaml.serialize(data)});await new Promise(setImmediate);};
(async()=>{
"""


def run_ui(body: str) -> None:
    node = shutil.which('node')
    assert node, 'Node.js is required to verify the shipped calculator UI.'
    completed = subprocess.run(
        [node, '-e', HARNESS + body + '\n})().catch(error=>{console.error(error);process.exitCode=1;});',
         str(HERE / 'static' / 'rf-calculator.js')],
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_edit_invalidates_result_and_resubmission_uses_current_inputs():
    run_ui("""
submit();await resolve(0,response(calls[0].params));
assert.match(output.textContent,/51.25 Ω/);
edit('width',2);assert.equal(output.textContent,'');
submit();assert.equal(calls[1].params.width_mm,2);
await resolve(1,response(calls[1].params));
assert.match(output.textContent,/Trace 2 mm/);
assert.equal(button.disabled,false);
""")


@pytest.mark.parametrize('name,value', [('width', '2'), ('mode', 'gap'), ('unit', 'mil')])
def test_pending_synthesis_cannot_overwrite_edited_inputs_or_results(name, value):
    import json
    run_ui("""
edit('mode','width','change');submit();
edit(NAME,VALUE,'change');
const before={width:form.elements.width.value,gap:form.elements.gap.value};
assert.equal(button.disabled,false);
await resolve(0,response({height_mm:1.6,eps_r:4.4,width_mm:1.4,gap_mm:.31},'width'));
assert.equal(form.elements.width.value,before.width);
assert.equal(form.elements.gap.value,before.gap);
assert.equal(output.textContent,'');
""".replace('NAME', json.dumps(name)).replace('VALUE', json.dumps(value)))


def test_older_response_cannot_overwrite_newer_result_or_enable_pending_submit():
    run_ui("""
submit();edit('width',2);submit();
await resolve(0,response(calls[0].params));
assert.equal(button.disabled,true);assert.match(output.textContent,/Calculating/);
await resolve(1,response(calls[1].params));
assert.equal(button.disabled,false);assert.match(output.textContent,/Trace 2 mm/);
submit();edit('width',3);submit();
await resolve(3,response(calls[3].params));
await resolve(2,response(calls[2].params));
assert.match(output.textContent,/Trace 3 mm/);
""")


def test_stale_error_is_discarded_and_current_error_allows_retry():
    run_ui("""
submit();edit('width',2);submit();
await resolve(0,{success:false,error:'obsolete error'},false);
assert.match(output.textContent,/Calculating/);assert.equal(button.disabled,true);
await resolve(1,{success:false,error:'Target is not reachable'},false);
assert.equal(output.textContent,'Target is not reachable');assert.equal(button.disabled,false);
submit();await resolve(2,response(calls[2].params));
assert.match(output.textContent,/51.25 Ω/);assert.equal(button.disabled,false);
""")


@pytest.mark.parametrize('mode,expected', [('width', 50), ('gap', 10)])
def test_inverse_response_uses_submitted_mode_and_mil_units(mode, expected):
    import json
    run_ui("""
edit('mode',MODE,'change');edit('unit','mil','change');
edit('width',50);edit('gap',10);edit('height',60);submit();
assert.equal(calls[0].params.solve_for,MODE);
assert.equal(calls[0].params[MODE+'_mm'],undefined);
assert.equal(calls[0].params.height_mm,1.524);
await resolve(0,response({height_mm:1.524,eps_r:4.4,width_mm:1.27,gap_mm:.254},MODE));
assert.equal(Number(form.elements[MODE].value),EXPECTED);
assert.match(output.textContent,new RegExp('Solved '+MODE));
""".replace('MODE', json.dumps(mode)).replace('EXPECTED', str(expected)))
